use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use boxing_coach::RoleModelCatalog;
use boxing_domain::JobStage;
use boxing_server::runtime_mgr::{
    default_manifest, download_with_resume_and_verify, RuntimeArtifact, RuntimeManifest,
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
    let payload: Vec<u8> = (0..10_000).map(|i| (i % 251) as u8).collect();
    let expected_sha = sha256_hex(&payload);
    let prefix_len = 3_456;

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
    };

    let progress_calls = Arc::new(Mutex::new(Vec::<(u64, u64)>::new()));
    let p_clone = progress_calls.clone();
    let client = reqwest::Client::new();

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

    let dory = parsed.artifacts.iter().find(|a| a.id == "dory2.0-4b").unwrap();
    assert!(dory.license_note.contains("OpenMDW-1.1"));
    assert!(dory.notes.as_deref().unwrap_or("").contains("llama.cpp#32766+"));
}
