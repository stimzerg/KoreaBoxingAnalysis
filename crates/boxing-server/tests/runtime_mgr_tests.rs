use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use boxing_coach::RoleModelCatalog;
use boxing_domain::JobStage;
use boxing_server::runtime_mgr::{
    default_http_client, default_manifest, download_with_resume_and_verify,
    load_manifest_from_path, validate_managed_dest_rel_path, validate_redirect_url,
    RuntimeArtifact, RuntimeManifest,
};
use boxing_server::{build_router, AppState};
use boxing_storage::{MemorySecretStore, StorageRepo};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tower::ServiceExt;

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

async fn make_test_state(manifest: RuntimeManifest) -> (TempDir, AppState) {
    let tmp = TempDir::new().expect("tempdir");
    let repo = StorageRepo::open_sqlite(Path::new(":memory:"))
        .await
        .expect("sqlite");
    let secrets = Arc::new(MemorySecretStore::new());
    let catalog = Arc::new(RoleModelCatalog::from_entries(vec![]));
    let state = AppState::new(repo, secrets, tmp.path().to_path_buf(), catalog)
        .with_runtime_manifest(manifest);
    (tmp, state)
}

async fn send_json_request(
    app: axum::Router,
    method: &str,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    let req_body = if let Some(val) = body {
        builder = builder.header(header::CONTENT_TYPE, "application/json");
        Body::from(serde_json::to_vec(&val).expect("serialize body"))
    } else {
        Body::empty()
    };
    let resp = app
        .oneshot(builder.body(req_body).expect("build request"))
        .await
        .expect("send request");
    let status = resp.status();
    let bytes = resp.into_body().collect().await.expect("read body").to_bytes();
    let json = serde_json::from_slice(&bytes).unwrap_or_else(|e| {
        panic!(
            "expected JSON response (status {status}): {e}; raw={}",
            String::from_utf8_lossy(&bytes)
        )
    });
    (status, json)
}

async fn read_http_headers(stream: &mut tokio::net::TcpStream) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    loop {
        let n = stream.read(&mut chunk).await.expect("read request");
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

fn extract_range_header(raw_req: &str) -> Option<String> {
    raw_req.lines().find_map(|line| {
        let (name, val) = line.split_once(':')?;
        if name.trim().eq_ignore_ascii_case("range") {
            Some(val.trim().to_string())
        } else {
            None
        }
    })
}

async fn spawn_range_server(
    payload: Vec<u8>,
    force_200: bool,
    forced_content_range: Option<String>,
    force_416: bool,
) -> (String, Arc<Mutex<Vec<Option<String>>>>, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let seen_ranges = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = seen_ranges.clone();

    let handle = tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let raw_req = read_http_headers(&mut stream).await;
            let range_hdr = extract_range_header(&raw_req);
            seen_clone.lock().unwrap().push(range_hdr.clone());

            if force_416 {
                let total = payload.len();
                let resp_hdr = format!(
                    "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{total}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = stream.write_all(resp_hdr.as_bytes()).await;
                let _ = stream.shutdown().await;
                return;
            }

            if !force_200 {
                if let Some(range) = range_hdr.and_then(|r| r.strip_prefix("bytes=").map(str::to_string)) {
                    let start_str = range.split('-').next().unwrap_or("0");
                    if let Ok(start) = start_str.parse::<usize>() {
                        if start < payload.len() {
                            let body = &payload[start..];
                            let end = payload.len() - 1;
                            let content_range = forced_content_range.unwrap_or_else(|| {
                                format!("bytes {start}-{end}/{}", payload.len())
                            });
                            let hdr = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: {content_range}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes()).await;
                            let _ = stream.write_all(body).await;
                            let _ = stream.shutdown().await;
                            return;
                        }
                    }
                }
            }

            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            let _ = stream.write_all(hdr.as_bytes()).await;
            let _ = stream.write_all(&payload).await;
            let _ = stream.shutdown().await;
        }
    });

    (format!("http://{addr}/artifact.bin"), seen_ranges, handle)
}

#[tokio::test]
async fn resume_download_appends_part_and_verifies_sha256() {
    // Strictly larger than HASH_BUF_SIZE (64 KiB) so streaming hash reads multiple chunks.
    let payload: Vec<u8> = (0..150_000).map(|i| (i % 251) as u8).collect();
    let expected_sha = sha256_hex(&payload);
    let prefix_len = 50_000;

    let (url, seen_ranges, server) = spawn_range_server(payload.clone(), false, None, false).await;

    let tmp = TempDir::new().expect("tempdir");
    let part_path = tmp.path().join("models/yolo-test.onnx.part");
    tokio::fs::create_dir_all(part_path.parent().unwrap())
        .await
        .expect("mkdir");
    tokio::fs::write(&part_path, &payload[..prefix_len])
        .await
        .expect("write part");

    let artifact = RuntimeArtifact {
        id: "yolo-test".to_string(),
        kind: "pose_model".to_string(),
        version: "1.0.0".to_string(),
        url,
        sha256: expected_sha,
        size_bytes: payload.len() as u64,
        dest_rel_path: "models/yolo-test.onnx".to_string(),
        license_note: "Apache-2.0".to_string(),
        status: Some("pinned".to_string()),
        notes: None,
        archive_extract: Vec::new(),
        extract_root_dlls_to: None,
    };

    let progress_calls = Arc::new(Mutex::new(Vec::<(u64, u64)>::new()));
    let p_clone = progress_calls.clone();
    let client = default_http_client().expect("default http client");

    let final_path = download_with_resume_and_verify(&client, &artifact, tmp.path(), move |got, tot| {
        p_clone.lock().unwrap().push((got, tot));
    })
    .await
    .expect("resume download should succeed");

    server.await.expect("server join");

    let ranges = seen_ranges.lock().unwrap().clone();
    assert_eq!(ranges, vec![Some(format!("bytes={prefix_len}-"))]);
    assert_eq!(final_path, tmp.path().join("models/yolo-test.onnx"));
    assert_eq!(tokio::fs::read(&final_path).await.unwrap(), payload);
    assert!(!part_path.exists(), ".part should be moved to final path");
    assert!(
        !tmp.path().join("models/yolo-test.onnx.quarantine").exists(),
        ".quarantine must not exist on valid hash"
    );
    let calls = progress_calls.lock().unwrap();
    assert!(!calls.is_empty());
    assert_eq!(calls.last().copied(), Some((payload.len() as u64, payload.len() as u64)));
}

#[tokio::test]
async fn server_200_fallback_restarts_part_cleanly() {
    let payload: Vec<u8> = b"HELLO-FRESH-MODEL-BYTES-0123456789".repeat(64);
    let expected_sha = sha256_hex(&payload);
    let (url, seen_ranges, server) = spawn_range_server(payload.clone(), true, None, false).await;

    let tmp = TempDir::new().expect("tempdir");
    let part_path = tmp.path().join("models/fallback.onnx.part");
    tokio::fs::create_dir_all(part_path.parent().unwrap())
        .await
        .expect("mkdir");
    tokio::fs::write(&part_path, b"STALE-CORRUPT-PREFIX")
        .await
        .expect("write stale part");

    let artifact = RuntimeArtifact {
        id: "fallback".to_string(),
        kind: "pose_model".to_string(),
        version: "1.0.0".to_string(),
        url,
        sha256: expected_sha,
        size_bytes: payload.len() as u64,
        dest_rel_path: "models/fallback.onnx".to_string(),
        license_note: "Apache-2.0".to_string(),
        status: Some("pinned".to_string()),
        notes: None,
        archive_extract: Vec::new(),
        extract_root_dlls_to: None,
    };

    let client = reqwest::Client::new();
    let final_path = download_with_resume_and_verify(&client, &artifact, tmp.path(), |_, _| {})
        .await
        .expect("200 fallback should restart .part cleanly and succeed");

    server.await.expect("server join");

    assert_eq!(
        seen_ranges.lock().unwrap().clone(),
        vec![Some("bytes=20-".to_string())]
    );
    assert_eq!(tokio::fs::read(&final_path).await.unwrap(), payload);
    assert!(!part_path.exists());
}

#[tokio::test]
async fn server_206_mismatched_content_range_start_is_rejected() {
    let payload: Vec<u8> = b"0123456789abcdef0123456789abcdef".to_vec();
    let expected_sha = sha256_hex(&payload);
    let wrong_range = format!("bytes 0-{}/{}", payload.len() - 1, payload.len());
    let (url, _seen, server) =
        spawn_range_server(payload.clone(), false, Some(wrong_range), false).await;

    let tmp = TempDir::new().expect("tempdir");
    let part_path = tmp.path().join("models/bad-range.onnx.part");
    tokio::fs::create_dir_all(part_path.parent().unwrap())
        .await
        .expect("mkdir");
    tokio::fs::write(&part_path, &payload[..8])
        .await
        .expect("write part");

    let artifact = RuntimeArtifact {
        id: "bad-range".to_string(),
        kind: "pose_model".to_string(),
        version: "1.0.0".to_string(),
        url,
        sha256: expected_sha,
        size_bytes: payload.len() as u64,
        dest_rel_path: "models/bad-range.onnx".to_string(),
        license_note: "Apache-2.0".to_string(),
        status: Some("pinned".to_string()),
        notes: None,
        archive_extract: Vec::new(),
        extract_root_dlls_to: None,
    };

    let client = reqwest::Client::new();
    let err = download_with_resume_and_verify(&client, &artifact, tmp.path(), |_, _| {})
        .await
        .expect_err("mismatched Content-Range start must fail");
    server.await.expect("server join");

    assert!(
        err.to_string().to_lowercase().contains("range"),
        "expected range mismatch error, got: {err}"
    );
    assert!(!tmp.path().join("models/bad-range.onnx").exists());
}

#[tokio::test]
async fn server_416_matching_total_verifies_existing_part() {
    let payload: Vec<u8> = b"COMPLETE-PART-READY-FOR-HASH".to_vec();
    let expected_sha = sha256_hex(&payload);
    let (url, seen_ranges, server) = spawn_range_server(payload.clone(), false, None, true).await;

    let tmp = TempDir::new().expect("tempdir");
    let part_path = tmp.path().join("models/already-full.onnx.part");
    tokio::fs::create_dir_all(part_path.parent().unwrap())
        .await
        .expect("mkdir");
    tokio::fs::write(&part_path, &payload)
        .await
        .expect("write part");

    let artifact = RuntimeArtifact {
        id: "already-full".to_string(),
        kind: "pose_model".to_string(),
        version: "1.0.0".to_string(),
        url,
        sha256: expected_sha,
        size_bytes: 0, // Unknown size forces Range check against server.
        dest_rel_path: "models/already-full.onnx".to_string(),
        license_note: "Apache-2.0".to_string(),
        status: Some("pinned".to_string()),
        notes: None,
        archive_extract: Vec::new(),
        extract_root_dlls_to: None,
    };

    let client = reqwest::Client::new();
    let final_path = download_with_resume_and_verify(&client, &artifact, tmp.path(), |_, _| {})
        .await
        .expect("416 matching total should verify and promote .part");
    server.await.expect("server join");

    assert_eq!(
        seen_ranges.lock().unwrap().clone(),
        vec![Some(format!("bytes={}-", payload.len()))]
    );
    assert_eq!(tokio::fs::read(&final_path).await.unwrap(), payload);
    assert!(!part_path.exists());
}

#[tokio::test]
async fn sha256_mismatch_quarantines_corrupted_file() {
    let payload: Vec<u8> = b"corrupted payload bytes that fail digest check".repeat(32);
    let wrong_sha = sha256_hex(b"expected completely different content");
    let (url, _seen, server) = spawn_range_server(payload.clone(), false, None, false).await;

    let tmp = TempDir::new().expect("tempdir");
    let artifact = RuntimeArtifact {
        id: "corrupt-test".to_string(),
        kind: "llm_model".to_string(),
        version: "1.0.0".to_string(),
        url,
        sha256: wrong_sha,
        size_bytes: payload.len() as u64,
        dest_rel_path: "models/corrupt-test.gguf".to_string(),
        license_note: "Apache-2.0".to_string(),
        status: Some("pinned".to_string()),
        notes: None,
        archive_extract: Vec::new(),
        extract_root_dlls_to: None,
    };

    let client = reqwest::Client::new();
    let err = download_with_resume_and_verify(&client, &artifact, tmp.path(), |_, _| {})
        .await
        .expect_err("hash mismatch must return error");
    server.await.expect("server join");

    assert!(
        err.to_string().to_lowercase().contains("sha-256")
            || err.to_string().to_lowercase().contains("sha256")
            || err.to_string().to_lowercase().contains("mismatch"),
        "expected sha256 mismatch error, got: {err}"
    );
    let final_path = tmp.path().join("models/corrupt-test.gguf");
    let part_path = tmp.path().join("models/corrupt-test.gguf.part");
    let quarantine_path = tmp.path().join("models/corrupt-test.gguf.quarantine");
    assert!(!final_path.exists(), "final path must not exist on mismatch");
    assert!(!part_path.exists(), ".part should be renamed to .quarantine");
    assert!(quarantine_path.exists(), ".quarantine file must exist");
    assert_eq!(tokio::fs::read(&quarantine_path).await.unwrap(), payload);
}

#[tokio::test]
async fn rejects_unsafe_artifact_id_dest_path_and_url() {
    let tmp = TempDir::new().expect("tempdir");
    let client = reqwest::Client::new();
    let valid_sha = sha256_hex(b"ok");

    let base = RuntimeArtifact {
        id: "safe-id".to_string(),
        kind: "pose_model".to_string(),
        version: "1.0.0".to_string(),
        url: "http://127.0.0.1:9/file.bin".to_string(),
        sha256: valid_sha.clone(),
        size_bytes: 2,
        dest_rel_path: "models/safe.onnx".to_string(),
        license_note: "Apache-2.0".to_string(),
        status: Some("pinned".to_string()),
        notes: None,
        archive_extract: Vec::new(),
        extract_root_dlls_to: None,
    };

    for bad_id in ["", "../evil", "a/b", "a\\b", ".hidden", "foo..bar", "bad id", "a\0b"] {
        let mut art = base.clone();
        art.id = bad_id.to_string();
        assert!(
            download_with_resume_and_verify(&client, &art, tmp.path(), |_, _| {})
                .await
                .is_err(),
            "bad id '{bad_id}' must be rejected"
        );
    }

    for bad_path in [
        "",
        "../escape.bin",
        "models/../../escape.bin",
        "/etc/passwd",
        "models\\win.bin",
        "C:evil.bin",
        "models/./a.bin",
        "models/a.part",
        "models/a.quarantine",
        "models/a\0b.bin",
    ] {
        let mut art = base.clone();
        art.dest_rel_path = bad_path.to_string();
        assert!(
            download_with_resume_and_verify(&client, &art, tmp.path(), |_, _| {})
                .await
                .is_err(),
            "bad dest_rel_path '{bad_path}' must be rejected"
        );
    }

    for bad_url in [
        "",
        "file:///etc/passwd",
        "ftp://example.com/a.bin",
        "data:text/plain,hello",
        "https://user:pass@example.com/a.bin",
        "not-a-url",
    ] {
        let mut art = base.clone();
        art.url = bad_url.to_string();
        assert!(
            download_with_resume_and_verify(&client, &art, tmp.path(), |_, _| {})
                .await
                .is_err(),
            "bad url '{bad_url}' must be rejected"
        );
    }

    for bad_sha in ["", "abcd", "zzzz".repeat(16).as_str()] {
        let mut art = base.clone();
        art.sha256 = bad_sha.to_string();
        assert!(
            download_with_resume_and_verify(&client, &art, tmp.path(), |_, _| {})
                .await
                .is_err(),
            "bad sha256 '{bad_sha}' must be rejected"
        );
    }

    #[cfg(unix)]
    {
        let target = tmp.path().join("outside.bin");
        tokio::fs::write(&target, b"secret").await.unwrap();
        let models_dir = tmp.path().join("models");
        tokio::fs::create_dir_all(&models_dir).await.unwrap();
        std::os::unix::fs::symlink(&target, models_dir.join("sym.onnx.part")).unwrap();
        let mut art = base.clone();
        art.dest_rel_path = "models/sym.onnx".to_string();
        assert!(
            download_with_resume_and_verify(&client, &art, tmp.path(), |_, _| {})
                .await
                .is_err(),
            "symlink .part must be rejected"
        );
    }
}

#[tokio::test]
async fn routes_status_and_download_end_to_end_and_ws_progress() {
    let payload: Vec<u8> = b"REAL-PINNED-ARTIFACT-BYTES".repeat(128);
    let expected_sha = sha256_hex(&payload);
    let (url, _seen, server) = spawn_range_server(payload.clone(), false, None, false).await;

    let manifest = RuntimeManifest {
        schema_version: 1,
        artifacts: vec![
            RuntimeArtifact {
                id: "test-pinned".to_string(),
                kind: "pose_model".to_string(),
                version: "1.0.0".to_string(),
                url,
                sha256: expected_sha,
                size_bytes: payload.len() as u64,
                dest_rel_path: "models/pose/test-pinned.onnx".to_string(),
                license_note: "Apache-2.0".to_string(),
                status: Some("pinned".to_string()),
                notes: None,
                archive_extract: Vec::new(),
                extract_root_dlls_to: None,
            },
            RuntimeArtifact {
                id: "test-placeholder".to_string(),
                kind: "llm_model".to_string(),
                version: "unpinned".to_string(),
                url: String::new(),
                sha256: String::new(),
                size_bytes: 0,
                dest_rel_path: "models/llm/placeholder.gguf".to_string(),
                license_note: "Apache-2.0".to_string(),
                status: Some("placeholder".to_string()),
                notes: Some("Unpinned template".to_string()),
                archive_extract: Vec::new(),
                extract_root_dlls_to: None,
            },
            RuntimeArtifact {
                id: "test-manual".to_string(),
                kind: "llm_runtime".to_string(),
                version: "manual".to_string(),
                url: String::new(),
                sha256: String::new(),
                size_bytes: 0,
                dest_rel_path: "runtime/llama/custom.exe".to_string(),
                license_note: "OpenMDW-1.1".to_string(),
                status: Some("manual_only".to_string()),
                notes: Some("User-supplied binary".to_string()),
                archive_extract: Vec::new(),
                extract_root_dlls_to: None,
            },
        ],
    };

    let (tmp, state) = make_test_state(manifest).await;
    let mut rx = state.scheduler.subscribe();
    let app = build_router(state.clone());

    // Initial status lists all three artifacts cleanly.
    let (status, body) = send_json_request(app.clone(), "GET", "/api/runtime/status", None).await;
    assert_eq!(status, StatusCode::OK);
    let artifacts = body["artifacts"].as_array().expect("artifacts array");
    assert_eq!(artifacts.len(), 3);
    assert_eq!(artifacts[0]["id"], "test-pinned");
    assert_eq!(artifacts[0]["installed"], false);
    assert_eq!(artifacts[0]["downloadable"], true);
    assert_eq!(artifacts[1]["manifest_status"], "placeholder");
    assert_eq!(artifacts[1]["downloadable"], false);
    assert_eq!(artifacts[2]["manifest_status"], "manual_only");
    assert_eq!(artifacts[2]["downloadable"], false);

    // Reject unlisted, unsafe, placeholder, manual, and extra caller-supplied URL field.
    let (st, err) = send_json_request(
        app.clone(),
        "POST",
        "/api/runtime/download",
        Some(json!({ "artifact_id": "nonexistent" })),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_eq!(err["code"], "ARTIFACT_NOT_FOUND");

    let (st, err) = send_json_request(
        app.clone(),
        "POST",
        "/api/runtime/download",
        Some(json!({ "artifact_id": "../escape" })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(err["code"], "INVALID_ARTIFACT_ID");

    let (st, err) = send_json_request(
        app.clone(),
        "POST",
        "/api/runtime/download",
        Some(json!({ "artifact_id": "test-placeholder" })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(err["code"], "ARTIFACT_NOT_PINNED");

    let (st, err) = send_json_request(
        app.clone(),
        "POST",
        "/api/runtime/download",
        Some(json!({ "artifact_id": "test-manual" })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(err["code"], "ARTIFACT_MANUAL_ONLY");

    let (st, err) = send_json_request(
        app.clone(),
        "POST",
        "/api/runtime/download",
        Some(json!({ "artifact_id": "test-pinned", "url": "http://127.0.0.1:1/evil" })),
    )
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(err["code"], "INVALID_JSON");

    // Start valid pinned download.
    let (st, resp) = send_json_request(
        app.clone(),
        "POST",
        "/api/runtime/download",
        Some(json!({ "artifact_id": "test-pinned" })),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);
    assert_eq!(resp["artifact_id"], "test-pinned");
    let job_id = resp["job_id"].as_str().expect("job_id").to_string();

    // Wait for WS completion event.
    let mut saw_completed = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tokio::time::Instant::now() < deadline {
        match tokio::time::timeout(Duration::from_millis(500), rx.recv()).await {
            Ok(Ok(ev)) if ev.job_id == job_id => {
                if ev.stage == JobStage::Completed {
                    saw_completed = true;
                    break;
                }
                assert_ne!(ev.stage, JobStage::Failed, "unexpected download failure: {}", ev.message);
            }
            Ok(Ok(_)) => continue,
            _ => break,
        }
    }
    assert!(saw_completed, "expected Completed JobEvent for runtime download");
    server.await.expect("server join");

    // Status now reports installed.
    let (status, body) = send_json_request(app, "GET", "/api/runtime/status", None).await;
    assert_eq!(status, StatusCode::OK);
    let art = body["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["id"] == "test-pinned")
        .expect("test-pinned");
    assert_eq!(art["installed"], true);
    assert_eq!(art["state"], "installed");
    assert_eq!(art["progress_pct"].as_f64().unwrap(), 100.0);
    assert_eq!(
        tokio::fs::read(tmp.path().join("models/pose/test-pinned.onnx"))
            .await
            .unwrap(),
        payload
    );
}

#[test]
fn checked_in_manifest_is_valid_and_honest() {
    let manifest_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../manifest/manifest.json");
    let raw = std::fs::read_to_string(&manifest_path).expect("read manifest/manifest.json");
    let parsed: RuntimeManifest = serde_json::from_str(&raw).expect("parse manifest.json");
    let embedded = default_manifest();

    assert_eq!(parsed, embedded, "embedded manifest must match manifest/manifest.json");
    assert_eq!(parsed.schema_version, 1);

    let mut ids = std::collections::HashSet::new();
    for art in &parsed.artifacts {
        assert!(ids.insert(art.id.as_str()), "duplicate manifest id: {}", art.id);
        assert!(
            art.dest_rel_path.starts_with("runtime/") || art.dest_rel_path.starts_with("models/"),
            "artifact {} must live under runtime/ or models/: {}",
            art.id,
            art.dest_rel_path
        );
        let st = art.status.as_deref().unwrap_or("placeholder");
        if st == "placeholder" || st == "manual_only" {
            assert!(
                art.sha256.is_empty(),
                "unpinned artifact {} must NOT fabricate a sha256 hash",
                art.id
            );
            assert!(
                art.url.is_empty(),
                "unpinned artifact {} must NOT fabricate a live upstream url",
                art.id
            );
        } else if st == "pinned" {
            assert!(
                art.url.starts_with("https://"),
                "pinned artifact {} must use https:// URL, got {}",
                art.id,
                art.url
            );
            assert_eq!(
                art.sha256.len(),
                64,
                "pinned artifact {} must have 64-hex sha256",
                art.id
            );
            assert!(
                art.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                "pinned artifact {} sha256 must be hex",
                art.id
            );
            assert!(
                art.size_bytes > 0,
                "pinned artifact {} must have positive size_bytes",
                art.id
            );
            assert!(
                art.is_downloadable(),
                "pinned artifact {} must report is_downloadable() == true",
                art.id
            );
        }
    }

    for required_id in [
        "ffmpeg-win-x64",
        "onnxruntime-cpu",
        "onnxruntime-directml",
        "onnxruntime-cuda",
        "yolo26n-pose",
        "yolo26s-pose",
        "yolo26m-pose",
        "yolo11n-pose",
        "rtmpose-m",
        "yolox-s-person",
        "rtmdet-m-person",
        "llama-server-vulkan-cpu",
        "llama-server-cuda",
        "gemma4-e4b",
        "gemma4-e4b-mmproj",
        "gemma4-12b",
        "gemma4-12b-mmproj",
        "dory2.0-4b",
    ] {
        assert!(ids.contains(required_id), "missing required manifest id: {required_id}");
    }

    for core_pinned_id in [
        "ffmpeg-win-x64",
        "onnxruntime-cpu",
        "onnxruntime-directml",
        "yolo26n-pose",
        "yolo26s-pose",
        "yolo26m-pose",
        "yolo11n-pose",
        "rtmpose-m",
        "yolox-s-person",
        "llama-server-vulkan-cpu",
        "gemma4-e4b",
        "gemma4-e4b-mmproj",
        "gemma4-12b",
        "gemma4-12b-mmproj",
    ] {
        let art = parsed
            .artifacts
            .iter()
            .find(|a| a.id == core_pinned_id)
            .unwrap();
        assert_eq!(
            art.manifest_status(),
            "pinned",
            "expected core 1-click artifact '{core_pinned_id}' to be pinned"
        );
    }

    let dory = parsed.artifacts.iter().find(|a| a.id == "dory2.0-4b").unwrap();
    assert!(dory.license_note.contains("OpenMDW-1.1"));
    assert!(dory.notes.as_deref().unwrap_or("").contains("llama.cpp#32766+"));
}

#[tokio::test]
async fn concurrent_download_returns_409_conflict() {
    let payload: Vec<u8> = b"SLOW-DOWNLOAD-BODY".repeat(64);
    let expected_sha = sha256_hex(&payload);
    let gate = Arc::new(tokio::sync::Notify::new());
    let gate_srv = gate.clone();
    let started = Arc::new(tokio::sync::Notify::new());
    let started_srv = started.clone();

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let payload_srv = payload.clone();
    let server = tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let _ = read_http_headers(&mut stream).await;
            started_srv.notify_one();
            gate_srv.notified().await;
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload_srv.len()
            );
            let _ = stream.write_all(hdr.as_bytes()).await;
            let _ = stream.write_all(&payload_srv).await;
            let _ = stream.shutdown().await;
        }
    });

    let manifest = RuntimeManifest {
        schema_version: 1,
        artifacts: vec![RuntimeArtifact {
            id: "slow-art".to_string(),
            kind: "pose_model".to_string(),
            version: "1.0.0".to_string(),
            url: format!("http://{addr}/slow.onnx"),
            sha256: expected_sha,
            size_bytes: payload.len() as u64,
            dest_rel_path: "models/pose/slow.onnx".to_string(),
            license_note: "Apache-2.0".to_string(),
            status: Some("pinned".to_string()),
            notes: None,
            archive_extract: Vec::new(),
            extract_root_dlls_to: None,
        }],
    };

    let (_tmp, state) = make_test_state(manifest).await;
    let mut rx = state.scheduler.subscribe();
    let app = build_router(state.clone());

    let (st1, resp1) = send_json_request(
        app.clone(),
        "POST",
        "/api/runtime/download",
        Some(json!({ "artifact_id": "slow-art" })),
    )
    .await;
    assert_eq!(st1, StatusCode::ACCEPTED);
    let job_id = resp1["job_id"].as_str().unwrap().to_string();

    tokio::time::timeout(Duration::from_secs(3), started.notified())
        .await
        .expect("server should receive first request");

    let (st2, err2) = send_json_request(
        app.clone(),
        "POST",
        "/api/runtime/download",
        Some(json!({ "artifact_id": "slow-art" })),
    )
    .await;
    assert_eq!(st2, StatusCode::CONFLICT);
    assert_eq!(err2["code"], "DOWNLOAD_IN_PROGRESS");

    gate.notify_one();

    let mut saw_completed = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tokio::time::Instant::now() < deadline {
        match tokio::time::timeout(Duration::from_millis(500), rx.recv()).await {
            Ok(Ok(ev)) if ev.job_id == job_id => {
                if ev.stage == JobStage::Completed {
                    saw_completed = true;
                    break;
                }
            }
            Ok(Ok(_)) => continue,
            _ => break,
        }
    }
    assert!(saw_completed, "first download must finish after gate release");
    server.await.expect("server join");
}

#[tokio::test]
async fn route_sha256_mismatch_updates_status_to_quarantined_and_emits_failed() {
    let payload: Vec<u8> = b"CORRUPTED-VIA-ROUTE-BYTES".repeat(64);
    let wrong_sha = sha256_hex(b"completely different expected bytes");
    let (url, _seen, server) = spawn_range_server(payload.clone(), false, None, false).await;

    let manifest = RuntimeManifest {
        schema_version: 1,
        artifacts: vec![RuntimeArtifact {
            id: "route-corrupt".to_string(),
            kind: "llm_model".to_string(),
            version: "1.0.0".to_string(),
            url,
            sha256: wrong_sha,
            size_bytes: payload.len() as u64,
            dest_rel_path: "models/llm/corrupt.gguf".to_string(),
            license_note: "Apache-2.0".to_string(),
            status: Some("pinned".to_string()),
            notes: None,
            archive_extract: Vec::new(),
            extract_root_dlls_to: None,
        }],
    };

    let (tmp, state) = make_test_state(manifest).await;
    let mut rx = state.scheduler.subscribe();
    let app = build_router(state.clone());

    let (st, resp) = send_json_request(
        app.clone(),
        "POST",
        "/api/runtime/download",
        Some(json!({ "artifact_id": "route-corrupt" })),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);
    let job_id = resp["job_id"].as_str().unwrap().to_string();

    let mut saw_failed = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tokio::time::Instant::now() < deadline {
        match tokio::time::timeout(Duration::from_millis(500), rx.recv()).await {
            Ok(Ok(ev)) if ev.job_id == job_id => {
                if ev.stage == JobStage::Failed {
                    saw_failed = true;
                    break;
                }
            }
            Ok(Ok(_)) => continue,
            _ => break,
        }
    }
    assert!(saw_failed, "expected Failed JobEvent on SHA-256 mismatch");
    server.await.expect("server join");

    let (st, body) = send_json_request(app, "GET", "/api/runtime/status", None).await;
    assert_eq!(st, StatusCode::OK);
    let art = body["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["id"] == "route-corrupt")
        .expect("route-corrupt status");
    assert_eq!(art["installed"], false);
    assert_eq!(art["quarantined"], true);
    assert_eq!(art["state"], "quarantined");
    assert!(art["last_error"].as_str().is_some());
    assert!(!tmp.path().join("models/llm/corrupt.gguf").exists());
    assert!(tmp.path().join("models/llm/corrupt.gguf.quarantine").exists());
}

#[tokio::test]
async fn incomplete_download_preserves_part_file() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let partial_body = vec![0xABu8; 500];
    let body_srv = partial_body.clone();
    let server = tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let _ = read_http_headers(&mut stream).await;
            let hdr = "HTTP/1.1 200 OK\r\nContent-Length: 2000\r\nConnection: close\r\n\r\n";
            let mut payload = hdr.as_bytes().to_vec();
            payload.extend_from_slice(&body_srv);
            let _ = stream.write_all(&payload).await;
            let _ = stream.flush().await;
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            let _ = stream.shutdown().await;
        }
    });

    let tmp = TempDir::new().expect("tempdir");
    let artifact = RuntimeArtifact {
        id: "truncated".to_string(),
        kind: "pose_model".to_string(),
        version: "1.0.0".to_string(),
        url: format!("http://{addr}/truncated.onnx"),
        sha256: sha256_hex(&vec![0xABu8; 2000]),
        size_bytes: 2000,
        dest_rel_path: "models/truncated.onnx".to_string(),
        license_note: "Apache-2.0".to_string(),
        status: Some("pinned".to_string()),
        notes: None,
        archive_extract: Vec::new(),
        extract_root_dlls_to: None,
    };

    let client = default_http_client().expect("client");
    let err = download_with_resume_and_verify(&client, &artifact, tmp.path(), |_, _| {})
        .await
        .expect_err("truncated download must error");
    server.await.expect("server join");

    let part_path = tmp.path().join("models/truncated.onnx.part");
    assert!(part_path.exists(), "partial file must remain for resume");
    assert_eq!(tokio::fs::read(&part_path).await.unwrap(), partial_body);
    assert!(!tmp.path().join("models/truncated.onnx").exists());
    assert!(!tmp.path().join("models/truncated.onnx.quarantine").exists());
    assert!(
        err.to_string().to_lowercase().contains("incomplete")
            || err.to_string().to_lowercase().contains("eof")
            || err.to_string().to_lowercase().contains("stream"),
        "expected incomplete/stream error, got: {err}"
    );
}

#[tokio::test]
async fn overrun_download_quarantines_part_file() {
    let declared_size = 1000u64;
    let oversized_body = vec![0x42u8; 1500];
    let (url, _seen, server) = spawn_range_server(oversized_body.clone(), true, None, false).await;

    let tmp = TempDir::new().expect("tempdir");
    let artifact = RuntimeArtifact {
        id: "overrun".to_string(),
        kind: "pose_model".to_string(),
        version: "1.0.0".to_string(),
        url,
        sha256: sha256_hex(&vec![0x42u8; declared_size as usize]),
        size_bytes: declared_size,
        dest_rel_path: "models/overrun.onnx".to_string(),
        license_note: "Apache-2.0".to_string(),
        status: Some("pinned".to_string()),
        notes: None,
        archive_extract: Vec::new(),
        extract_root_dlls_to: None,
    };

    let client = default_http_client().expect("client");
    let err = download_with_resume_and_verify(&client, &artifact, tmp.path(), |_, _| {})
        .await
        .expect_err("oversized response must error and quarantine");
    server.await.expect("server join");

    assert!(err.to_string().to_lowercase().contains("size mismatch"));
    assert!(!tmp.path().join("models/overrun.onnx").exists());
    assert!(!tmp.path().join("models/overrun.onnx.part").exists());
    assert!(tmp.path().join("models/overrun.onnx.quarantine").exists());
}

#[tokio::test]
async fn server_416_mismatched_total_restarts_from_zero() {
    let payload: Vec<u8> = b"FRESH-PAYLOAD-AFTER-416-RESTART".repeat(40);
    let expected_sha = sha256_hex(&payload);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let seen_ranges = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
    let seen_srv = seen_ranges.clone();
    let payload_srv = payload.clone();

    let server = tokio::spawn(async move {
        for req_idx in 0..2 {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let raw_req = read_http_headers(&mut stream).await;
            seen_srv.lock().unwrap().push(extract_range_header(&raw_req));
            if req_idx == 0 {
                let hdr = format!(
                    "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    payload_srv.len()
                );
                let _ = stream.write_all(hdr.as_bytes()).await;
            } else {
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    payload_srv.len()
                );
                let _ = stream.write_all(hdr.as_bytes()).await;
                let _ = stream.write_all(&payload_srv).await;
            }
            let _ = stream.shutdown().await;
        }
    });

    let tmp = TempDir::new().expect("tempdir");
    let part_path = tmp.path().join("models/restart416.onnx.part");
    tokio::fs::create_dir_all(part_path.parent().unwrap())
        .await
        .unwrap();
    tokio::fs::write(&part_path, b"STALE-PART-OF-WRONG-LEN!!")
        .await
        .unwrap();

    let artifact = RuntimeArtifact {
        id: "restart416".to_string(),
        kind: "pose_model".to_string(),
        version: "1.0.0".to_string(),
        url: format!("http://{addr}/restart.onnx"),
        sha256: expected_sha,
        size_bytes: 0, // Unknown size forces initial Range request.
        dest_rel_path: "models/restart416.onnx".to_string(),
        license_note: "Apache-2.0".to_string(),
        status: Some("pinned".to_string()),
        notes: None,
        archive_extract: Vec::new(),
        extract_root_dlls_to: None,
    };

    let client = default_http_client().expect("client");
    let final_path = download_with_resume_and_verify(&client, &artifact, tmp.path(), |_, _| {})
        .await
        .expect("416 mismatched total should restart from offset 0");
    server.await.expect("server join");

    assert_eq!(
        seen_ranges.lock().unwrap().clone(),
        vec![Some("bytes=25-".to_string()), None]
    );
    assert_eq!(tokio::fs::read(&final_path).await.unwrap(), payload);
    assert!(!part_path.exists());
}

#[tokio::test]
async fn server_206_missing_or_malformed_content_range_rejected() {
    let payload: Vec<u8> = b"0123456789abcdef0123456789abcdef".to_vec();
    let expected_sha = sha256_hex(&payload);
    let client = default_http_client().expect("client");

    for (label, extra_header) in [
        ("missing", String::new()),
        ("malformed", "Content-Range: bytes nope/32\r\n".to_string()),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let body_srv = payload[8..].to_vec();
        let hdr_extra = extra_header.clone();
        let server = tokio::spawn(async move {
            if let Ok((mut stream, _)) = listener.accept().await {
                let _ = read_http_headers(&mut stream).await;
                let hdr = format!(
                    "HTTP/1.1 206 Partial Content\r\n{hdr_extra}Content-Length: {}\r\nConnection: close\r\n\r\n",
                    body_srv.len()
                );
                let _ = stream.write_all(hdr.as_bytes()).await;
                let _ = stream.write_all(&body_srv).await;
                let _ = stream.shutdown().await;
            }
        });

        let tmp = TempDir::new().expect("tempdir");
        let part_path = tmp.path().join("models/bad206.onnx.part");
        tokio::fs::create_dir_all(part_path.parent().unwrap())
            .await
            .unwrap();
        tokio::fs::write(&part_path, &payload[..8]).await.unwrap();

        let artifact = RuntimeArtifact {
            id: format!("bad206-{label}"),
            kind: "pose_model".to_string(),
            version: "1.0.0".to_string(),
            url: format!("http://{addr}/bad206.onnx"),
            sha256: expected_sha.clone(),
            size_bytes: payload.len() as u64,
            dest_rel_path: "models/bad206.onnx".to_string(),
            license_note: "Apache-2.0".to_string(),
            status: Some("pinned".to_string()),
            notes: None,
            archive_extract: Vec::new(),
            extract_root_dlls_to: None,
        };

        let err = download_with_resume_and_verify(&client, &artifact, tmp.path(), |_, _| {})
            .await
            .expect_err("206 missing/malformed Content-Range must fail");
        server.await.expect("server join");
        assert!(
            err.to_string().to_lowercase().contains("content-range"),
            "case {label}: expected Content-Range error, got: {err}"
        );
        assert!(!tmp.path().join("models/bad206.onnx").exists());
    }
}

#[tokio::test]
async fn redirect_policy_rejects_downgrade_non_http_credentials_and_excess_hops() {
    let https_a = reqwest::Url::parse("https://example.com/a").unwrap();
    let https_b = reqwest::Url::parse("https://cdn.example.com/b").unwrap();
    let http_b = reqwest::Url::parse("http://cdn.example.com/b").unwrap();
    let file_u = reqwest::Url::parse("file:///etc/passwd").unwrap();
    let creds_u = reqwest::Url::parse("https://user:pass@example.com/b").unwrap();

    assert!(validate_redirect_url(std::slice::from_ref(&https_a), &https_b).is_ok());
    assert!(validate_redirect_url(std::slice::from_ref(&https_a), &http_b).is_err());
    assert!(validate_redirect_url(&[https_a.clone(), https_b.clone()], &http_b).is_err());
    assert!(validate_redirect_url(std::slice::from_ref(&https_a), &file_u).is_err());
    assert!(validate_redirect_url(std::slice::from_ref(&https_a), &creds_u).is_err());
    assert!(validate_redirect_url(&vec![https_a; 10], &https_b).is_err());

    // Live check through default_http_client(): redirect to credential-bearing URL is blocked.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let server = tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let _ = read_http_headers(&mut stream).await;
            let hdr = "HTTP/1.1 302 Found\r\nLocation: http://user:pass@127.0.0.1:9/evil\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(hdr.as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });

    let tmp = TempDir::new().expect("tempdir");
    let artifact = RuntimeArtifact {
        id: "redir-creds".to_string(),
        kind: "pose_model".to_string(),
        version: "1.0.0".to_string(),
        url: format!("http://{addr}/start"),
        sha256: sha256_hex(b"ok"),
        size_bytes: 2,
        dest_rel_path: "models/redir.onnx".to_string(),
        license_note: "Apache-2.0".to_string(),
        status: Some("pinned".to_string()),
        notes: None,
        archive_extract: Vec::new(),
        extract_root_dlls_to: None,
    };

    let client = default_http_client().expect("default http client");
    let err = download_with_resume_and_verify(&client, &artifact, tmp.path(), |_, _| {})
        .await
        .expect_err("redirect with embedded credentials must be rejected");
    server.await.expect("server join");
    assert!(
        err.to_string().to_lowercase().contains("redirect")
            || err.to_string().to_lowercase().contains("credential"),
        "expected redirect rejection error, got: {err}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn rejects_parent_final_and_quarantine_symlinks() {
    let client = default_http_client().expect("default http client");
    let valid_sha = sha256_hex(b"ok");
    let base = RuntimeArtifact {
        id: "sym-test".to_string(),
        kind: "pose_model".to_string(),
        version: "1.0.0".to_string(),
        url: "http://127.0.0.1:9/file.bin".to_string(),
        sha256: valid_sha,
        size_bytes: 2,
        dest_rel_path: "models/sub/file.onnx".to_string(),
        license_note: "Apache-2.0".to_string(),
        status: Some("pinned".to_string()),
        notes: None,
        archive_extract: Vec::new(),
        extract_root_dlls_to: None,
    };

    // Parent directory symlink
    {
        let tmp = TempDir::new().expect("tempdir");
        let outside = TempDir::new().expect("outside");
        tokio::fs::create_dir_all(tmp.path().join("models"))
            .await
            .unwrap();
        std::os::unix::fs::symlink(outside.path(), tmp.path().join("models/sub")).unwrap();
        let err = download_with_resume_and_verify(&client, &base, tmp.path(), |_, _| {})
            .await
            .expect_err("symlink parent directory must be rejected");
        assert!(err.to_string().to_lowercase().contains("symlink"));
    }

    // Final path symlink
    {
        let tmp = TempDir::new().expect("tempdir");
        let target = tmp.path().join("target.bin");
        tokio::fs::write(&target, b"no").await.unwrap();
        tokio::fs::create_dir_all(tmp.path().join("models/sub"))
            .await
            .unwrap();
        std::os::unix::fs::symlink(&target, tmp.path().join("models/sub/file.onnx")).unwrap();
        let err = download_with_resume_and_verify(&client, &base, tmp.path(), |_, _| {})
            .await
            .expect_err("symlink final_path must be rejected");
        assert!(err.to_string().to_lowercase().contains("symlink"));
    }

    // Quarantine path symlink
    {
        let tmp = TempDir::new().expect("tempdir");
        let target = tmp.path().join("target.bin");
        tokio::fs::write(&target, b"no").await.unwrap();
        tokio::fs::create_dir_all(tmp.path().join("models/sub"))
            .await
            .unwrap();
        std::os::unix::fs::symlink(&target, tmp.path().join("models/sub/file.onnx.quarantine"))
            .unwrap();
        let err = download_with_resume_and_verify(&client, &base, tmp.path(), |_, _| {})
            .await
            .expect_err("symlink quarantine_path must be rejected");
        assert!(err.to_string().to_lowercase().contains("symlink"));
    }
}

#[tokio::test]
async fn load_manifest_from_path_validates_prefix_duplicates_and_schema() {
    let tmp = TempDir::new().expect("tempdir");
    let manifest_path = tmp.path().join("manifest.json");

    assert!(validate_managed_dest_rel_path("boxing.sqlite").is_err());
    assert!(validate_managed_dest_rel_path("runtime/ok.dll").is_ok());
    assert!(validate_managed_dest_rel_path("models/ok.onnx").is_ok());

    // Non-runtime/models destination path
    let bad_prefix = json!({
        "schema_version": 1,
        "artifacts": [{
            "id": "bad-dest",
            "kind": "pose_model",
            "version": "1.0.0",
            "url": "",
            "sha256": "",
            "size_bytes": 0,
            "dest_rel_path": "boxing.sqlite",
            "license_note": "Apache-2.0",
            "status": "placeholder"
        }]
    });
    tokio::fs::write(&manifest_path, serde_json::to_vec(&bad_prefix).unwrap())
        .await
        .unwrap();
    assert!(load_manifest_from_path(&manifest_path).is_err());

    // Duplicate artifact IDs
    let dup_ids = json!({
        "schema_version": 1,
        "artifacts": [
            {
                "id": "dup",
                "kind": "pose_model",
                "version": "1.0.0",
                "url": "",
                "sha256": "",
                "size_bytes": 0,
                "dest_rel_path": "models/a.onnx",
                "license_note": "Apache-2.0",
                "status": "placeholder"
            },
            {
                "id": "dup",
                "kind": "pose_model",
                "version": "1.0.0",
                "url": "",
                "sha256": "",
                "size_bytes": 0,
                "dest_rel_path": "models/b.onnx",
                "license_note": "Apache-2.0",
                "status": "placeholder"
            }
        ]
    });
    tokio::fs::write(&manifest_path, serde_json::to_vec(&dup_ids).unwrap())
        .await
        .unwrap();
    assert!(load_manifest_from_path(&manifest_path).is_err());

    // Unexpected schema_version
    let bad_schema = json!({
        "schema_version": 99,
        "artifacts": []
    });
    tokio::fs::write(&manifest_path, serde_json::to_vec(&bad_schema).unwrap())
        .await
        .unwrap();
    assert!(load_manifest_from_path(&manifest_path).is_err());

    // start_download also enforces runtime/ or models/ prefix even on programmatic RuntimeManifest
    let manifest = RuntimeManifest {
        schema_version: 1,
        artifacts: vec![RuntimeArtifact {
            id: "escape-db".to_string(),
            kind: "pose_model".to_string(),
            version: "1.0.0".to_string(),
            url: "http://127.0.0.1:9/x".to_string(),
            sha256: sha256_hex(b"ok"),
            size_bytes: 2,
            dest_rel_path: "boxing.sqlite".to_string(),
            license_note: "Apache-2.0".to_string(),
            status: Some("pinned".to_string()),
            notes: None,
            archive_extract: Vec::new(),
            extract_root_dlls_to: None,
        }],
    };
    let (_d, state) = make_test_state(manifest).await;
    let app = build_router(state);
    let (st, err) = send_json_request(
        app,
        "POST",
        "/api/runtime/download",
        Some(json!({ "artifact_id": "escape-db" })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(err["code"], "INVALID_DEST_PATH");
}

fn build_test_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    use std::io::Write;
    let cursor = std::io::Cursor::new(Vec::new());
    let mut writer = zip::ZipWriter::new(cursor);
    let opts = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    for (name, bytes) in entries {
        writer.start_file(*name, opts).expect("start zip entry");
        writer.write_all(bytes).expect("write zip entry");
    }
    writer.finish().expect("finish zip").into_inner()
}

#[tokio::test]
async fn zip_archive_extracts_verified_entries_and_root_dlls_only() {
    let zip_bytes = build_test_zip(&[
        ("bin/app.exe", b"EXE-PAYLOAD"),
        ("bin/helper.exe", b"HELPER-PAYLOAD"),
        ("root.dll", b"ROOT-DLL-1"),
        ("SECOND.DLL", b"ROOT-DLL-2"),
        ("nested/skip.dll", b"SHOULD-SKIP"),
        ("README.txt", b"IGNORE-ME"),
    ]);
    let sha = sha256_hex(&zip_bytes);
    let (url, _seen, srv) = spawn_range_server(zip_bytes.clone(), true, None, false).await;

    let tmp = TempDir::new().expect("tempdir");
    let artifact = RuntimeArtifact {
        id: "test-zip-bundle".to_string(),
        kind: "llm_runtime".to_string(),
        version: "1.0.0".to_string(),
        url,
        sha256: sha,
        size_bytes: zip_bytes.len() as u64,
        dest_rel_path: "runtime/llama/app.exe".to_string(),
        license_note: "MIT".to_string(),
        status: Some("pinned".to_string()),
        notes: None,
        archive_extract: vec![
            boxing_server::runtime_mgr::ArchiveExtractEntry {
                archive_path: "bin/app.exe".to_string(),
                dest_rel_path: "runtime/llama/app.exe".to_string(),
            },
            boxing_server::runtime_mgr::ArchiveExtractEntry {
                archive_path: "bin/helper.exe".to_string(),
                dest_rel_path: "runtime/llama/helper.exe".to_string(),
            },
        ],
        extract_root_dlls_to: Some("runtime/llama".to_string()),
    };

    let client = default_http_client().expect("client");
    let out = download_with_resume_and_verify(&client, &artifact, tmp.path(), |_, _| {})
        .await
        .expect("zip download and extract");
    srv.await.expect("server join");

    assert_eq!(out, tmp.path().join("runtime/llama/app.exe"));
    assert_eq!(std::fs::read(&out).unwrap(), b"EXE-PAYLOAD");
    assert_eq!(
        std::fs::read(tmp.path().join("runtime/llama/helper.exe")).unwrap(),
        b"HELPER-PAYLOAD"
    );
    assert_eq!(
        std::fs::read(tmp.path().join("runtime/llama/root.dll")).unwrap(),
        b"ROOT-DLL-1"
    );
    assert_eq!(
        std::fs::read(tmp.path().join("runtime/llama/SECOND.DLL")).unwrap(),
        b"ROOT-DLL-2"
    );
    assert!(!tmp.path().join("runtime/llama/skip.dll").exists());
    assert!(!tmp.path().join("runtime/llama/README.txt").exists());
    assert!(!tmp.path().join("runtime/llama/app.exe.part").exists());

    // status() must mark installed only when ALL archive_extract targets exist
    let manifest = RuntimeManifest {
        schema_version: 1,
        artifacts: vec![artifact],
    };
    let repo = StorageRepo::open_sqlite(Path::new(":memory:")).await.unwrap();
    let secrets = Arc::new(MemorySecretStore::new());
    let catalog = Arc::new(RoleModelCatalog::from_entries(vec![]));
    let state = AppState::new(repo, secrets, tmp.path().to_path_buf(), catalog)
        .with_runtime_manifest(manifest);
    let st_ok = state
        .runtime
        .status(Path::new("ffmpeg"), Path::new("ffprobe"))
        .await;
    assert!(st_ok.artifacts[0].installed);

    std::fs::remove_file(tmp.path().join("runtime/llama/helper.exe")).unwrap();
    let st_partial = state
        .runtime
        .status(Path::new("ffmpeg"), Path::new("ffprobe"))
        .await;
    assert!(!st_partial.artifacts[0].installed);
}

#[tokio::test]
async fn zip_archive_sha256_mismatch_quarantines_without_extracting() {
    let zip_bytes = build_test_zip(&[("bin/app.exe", b"BAD-PAYLOAD")]);
    let wrong_sha = sha256_hex(b"expected-something-else");
    let (url, _seen, srv) = spawn_range_server(zip_bytes.clone(), true, None, false).await;

    let tmp = TempDir::new().expect("tempdir");
    let artifact = RuntimeArtifact {
        id: "test-zip-bad".to_string(),
        kind: "media_tool".to_string(),
        version: "1.0.0".to_string(),
        url,
        sha256: wrong_sha,
        size_bytes: zip_bytes.len() as u64,
        dest_rel_path: "runtime/ffmpeg/app.exe".to_string(),
        license_note: "MIT".to_string(),
        status: Some("pinned".to_string()),
        notes: None,
        archive_extract: vec![boxing_server::runtime_mgr::ArchiveExtractEntry {
            archive_path: "bin/app.exe".to_string(),
            dest_rel_path: "runtime/ffmpeg/app.exe".to_string(),
        }],
        extract_root_dlls_to: None,
    };

    let client = default_http_client().expect("client");
    let err = download_with_resume_and_verify(&client, &artifact, tmp.path(), |_, _| {})
        .await
        .expect_err("bad sha256 must fail");
    srv.await.expect("server join");

    assert!(err.to_string().contains("SHA-256 mismatch"), "got: {err}");
    assert!(!tmp.path().join("runtime/ffmpeg/app.exe").exists());
    assert!(tmp.path().join("runtime/ffmpeg/app.exe.quarantine").exists());
}

#[tokio::test]
async fn manifest_rejects_unsafe_archive_extract_paths() {
    let tmp = TempDir::new().expect("tempdir");
    let manifest_path = tmp.path().join("bad_archive.json");
    let bad = json!({
        "schema_version": 1,
        "artifacts": [{
            "id": "bad-zip",
            "kind": "media_tool",
            "version": "1.0.0",
            "url": "",
            "sha256": "",
            "size_bytes": 0,
            "dest_rel_path": "runtime/ffmpeg/ffmpeg.exe",
            "license_note": "MIT",
            "status": "placeholder",
            "archive_extract": [{
                "archive_path": "../escape.exe",
                "dest_rel_path": "runtime/ffmpeg/ffmpeg.exe"
            }]
        }]
    });
    tokio::fs::write(&manifest_path, serde_json::to_vec(&bad).unwrap())
        .await
        .unwrap();
    assert!(load_manifest_from_path(&manifest_path).is_err());

    let bad_dest = json!({
        "schema_version": 1,
        "artifacts": [{
            "id": "bad-zip-dest",
            "kind": "media_tool",
            "version": "1.0.0",
            "url": "",
            "sha256": "",
            "size_bytes": 0,
            "dest_rel_path": "runtime/ffmpeg/ffmpeg.exe",
            "license_note": "MIT",
            "status": "placeholder",
            "archive_extract": [{
                "archive_path": "bin/ffmpeg.exe",
                "dest_rel_path": "outside/ffmpeg.exe"
            }]
        }]
    });
    tokio::fs::write(&manifest_path, serde_json::to_vec(&bad_dest).unwrap())
        .await
        .unwrap();
    assert!(load_manifest_from_path(&manifest_path).is_err());
}
