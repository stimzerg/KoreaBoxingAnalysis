use std::net::{IpAddr, Ipv4Addr};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use boxing_app::{
    bind_addr, bind_local_listener, build_app_icon_rgba, build_app_router, is_allowed_external_url,
    load_catalog, load_runtime_manifest, parse_args, resolve_data_dir,
    should_show_native_error_dialog, AppConfig, AppMode, CliOutcome, DEFAULT_PORT,
};
use boxing_audio::{detect_buzzers, segment_rounds};
use boxing_domain::DateSource;
use boxing_media::{extract_audio_pcm_16k, probe_video, resolve_recorded_date};
use boxing_server::AppState;
use boxing_storage::{MemorySecretStore, StorageRepo};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

async fn setup_app() -> (tempfile::TempDir, axum::Router) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("app.db");
    let repo = StorageRepo::open_sqlite(&db_path).await.expect("open db");
    let secrets = Arc::new(MemorySecretStore::new());
    let catalog = Arc::new(load_catalog(dir.path(), None).expect("load embedded catalog"));
    let manifest = load_runtime_manifest(dir.path(), None).expect("load embedded manifest");
    let state = AppState::new(repo, secrets, dir.path().to_path_buf(), catalog)
        .with_runtime_manifest(manifest);
    let router = build_app_router(state);
    (dir, router)
}

#[tokio::test]
async fn embedded_index_html_and_health_api_respond() {
    let (_dir, app) = setup_app().await;

    // 1. GET / serves embedded index.html with HTML content type
    let root_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/")
                .method(Method::GET)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(root_resp.status(), StatusCode::OK);
    let ct = root_resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(ct.contains("text/html"), "expected text/html, got {ct}");
    let root_body = root_resp.into_body().collect().await.unwrap().to_bytes();
    let root_html = String::from_utf8(root_body.to_vec()).expect("utf8 html");
    assert!(root_html.contains("<!doctype html>") || root_html.contains("<!DOCTYPE html>"));
    assert!(root_html.contains("<div id=\"root\">"));

    // 2. Embedded asset referenced by index.html serves with proper MIME type
    let asset_path = root_html
        .split('"')
        .find(|s| s.starts_with("/assets/") && s.ends_with(".js"))
        .expect("bundled JS asset path in index.html");
    let asset_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(asset_path)
                .method(Method::GET)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(asset_resp.status(), StatusCode::OK);
    let asset_ct = asset_resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        asset_ct.contains("javascript"),
        "expected javascript MIME for {asset_path}, got {asset_ct}"
    );
    let asset_bytes = asset_resp.into_body().collect().await.unwrap().to_bytes();
    assert!(!asset_bytes.is_empty());

    // 3. Existing API route responds with JSON
    let api_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/calendar?month=2026-12")
                .method(Method::GET)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(api_resp.status(), StatusCode::OK);
    let api_ct = api_resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        api_ct.contains("application/json"),
        "expected application/json, got {api_ct}"
    );
    let api_bytes = api_resp.into_body().collect().await.unwrap().to_bytes();
    let api_json: Value = serde_json::from_slice(&api_bytes).expect("valid json");
    assert!(api_json.is_array(), "expected JSON array, got {api_json}");

    // 4. Non-/api/ client-side route falls back to SPA index.html
    let spa_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/sessions/abc-123")
                .method(Method::GET)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(spa_resp.status(), StatusCode::OK);
    let spa_ct = spa_resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        spa_ct.contains("text/html"),
        "expected SPA index.html fallback, got {spa_ct}"
    );

    // 5. Unknown /api/* route MUST return unified JSON 404 ROUTE_NOT_FOUND (never index.html)
    let api_404 = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/does-not-exist")
                .method(Method::GET)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(api_404.status(), StatusCode::NOT_FOUND);
    let api_404_ct = api_404
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(api_404_ct.contains("application/json"));
    let api_404_bytes = api_404.into_body().collect().await.unwrap().to_bytes();
    let api_404_json: Value = serde_json::from_slice(&api_404_bytes).expect("json 404");
    assert_eq!(api_404_json["code"], "ROUTE_NOT_FOUND");
    assert!(api_404_json["error"].is_string());

    // 6. HEAD / returns 200 text/html with empty body
    let head_resp = app
        .oneshot(
            Request::builder()
                .uri("/")
                .method(Method::HEAD)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(head_resp.status(), StatusCode::OK);
    let head_body = head_resp.into_body().collect().await.unwrap().to_bytes();
    assert!(head_body.is_empty());
}

#[test]
fn cli_flags_and_portable_data_dir_rules() {
    let defaults = parse_args(Vec::<&str>::new()).expect("default args");
    assert_eq!(
        defaults,
        CliOutcome::Run(AppConfig {
            mode: AppMode::Local,
            portable: false,
            port: DEFAULT_PORT,
            port_explicit: false,
            browser: false,
            no_browser: false,
            data_dir_override: None,
        })
    );

    let parsed = parse_args([
        "--mode",
        "local",
        "--portable",
        "--port",
        "0",
        "--browser",
        "--no-browser",
    ])
    .expect("portable args");
    assert_eq!(
        parsed,
        CliOutcome::Run(AppConfig {
            mode: AppMode::Local,
            portable: true,
            port: 0,
            port_explicit: true,
            browser: true,
            no_browser: true,
            data_dir_override: None,
        })
    );

    let custom_dir = parse_args(["--data-dir=/tmp/kba-custom", "--port=9001"]).expect("eq args");
    assert_eq!(
        custom_dir,
        CliOutcome::Run(AppConfig {
            mode: AppMode::Local,
            portable: false,
            port: 9001,
            port_explicit: true,
            browser: false,
            no_browser: false,
            data_dir_override: Some(PathBuf::from("/tmp/kba-custom")),
        })
    );

    let server_err = parse_args(["--mode", "server"]).expect_err("server mode deferred");
    assert!(
        server_err.message.to_lowercase().contains("phase 2"),
        "expected Phase 2 message, got: {}",
        server_err.message
    );

    assert!(parse_args(["--unknown-flag"]).is_err());
    assert!(parse_args(["--port", "99999"]).is_err());

    let help = parse_args(["--help"]).expect("help");
    match help {
        CliOutcome::Help(text) => {
            assert!(text.contains("--browser"), "expected --browser in help text");
        }
        other => panic!("expected help outcome, got {other:?}"),
    }

    // Bind strictly to 127.0.0.1 loopback in local mode
    let addr = bind_addr(8765);
    assert_eq!(addr.ip(), IpAddr::V4(Ipv4Addr::LOCALHOST));
    assert_eq!(addr.port(), 8765);

    // Portable mode uses <exe_dir>/data
    let portable_cfg = AppConfig {
        mode: AppMode::Local,
        portable: true,
        port: DEFAULT_PORT,
        port_explicit: false,
        browser: false,
        no_browser: true,
        data_dir_override: None,
    };
    let exe_dir = Path::new("/opt/kba");
    assert_eq!(
        resolve_data_dir(
            &portable_cfg,
            Some(exe_dir),
            Some(Path::new("/win/localappdata")),
            None,
            None
        ),
        PathBuf::from("/opt/kba/data")
    );

    // Explicit --data-dir overrides --portable and env dirs
    let override_cfg = AppConfig {
        data_dir_override: Some(PathBuf::from("/custom/data")),
        ..portable_cfg.clone()
    };
    assert_eq!(
        resolve_data_dir(&override_cfg, Some(exe_dir), None, None, None),
        PathBuf::from("/custom/data")
    );

    // Default uses %LOCALAPPDATA%\KoreaBoxingAnalysis when present
    let normal_cfg = AppConfig {
        portable: false,
        data_dir_override: None,
        ..portable_cfg
    };
    assert_eq!(
        resolve_data_dir(
            &normal_cfg,
            Some(exe_dir),
            Some(Path::new("/win/localappdata")),
            None,
            None
        ),
        PathBuf::from("/win/localappdata").join("KoreaBoxingAnalysis")
    );
    // Otherwise XDG_DATA_HOME/KoreaBoxingAnalysis, then HOME/.local/share/KoreaBoxingAnalysis
    assert_eq!(
        resolve_data_dir(
            &normal_cfg,
            Some(exe_dir),
            None,
            Some(Path::new("/xdg/data")),
            Some(Path::new("/home/u"))
        ),
        PathBuf::from("/xdg/data").join("KoreaBoxingAnalysis")
    );
    assert_eq!(
        resolve_data_dir(
            &normal_cfg,
            Some(exe_dir),
            None,
            None,
            Some(Path::new("/home/u"))
        ),
        PathBuf::from("/home/u")
            .join(".local")
            .join("share")
            .join("KoreaBoxingAnalysis")
    );
}

#[test]
fn embedded_manifest_and_catalog_load_from_empty_dir() {
    let dir = tempfile::tempdir().expect("tempdir");
    let catalog = load_catalog(dir.path(), Some(dir.path())).expect("embedded catalog");
    assert!(
        !catalog.entries().is_empty(),
        "embedded role model catalog must not be empty"
    );
    let manifest = load_runtime_manifest(dir.path(), Some(dir.path())).expect("embedded manifest");
    assert!(
        !manifest.artifacts.is_empty(),
        "embedded runtime manifest must not be empty"
    );
}

#[tokio::test]
async fn bind_local_listener_falls_back_only_when_port_is_implicit() {
    let occupied = bind_local_listener(0, true)
        .await
        .expect("bind occupied ephemeral port");
    let occupied_port = occupied.local_addr().expect("local addr").port();

    let fallback = bind_local_listener(occupied_port, false)
        .await
        .expect("implicit port should fall back when occupied");
    let fallback_port = fallback.local_addr().expect("fallback addr").port();
    assert_ne!(fallback_port, occupied_port);
    assert_eq!(
        fallback.local_addr().expect("fallback ip").ip(),
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    );

    let err = bind_local_listener(occupied_port, true)
        .await
        .expect_err("explicit occupied port must fail");
    assert_eq!(err.kind(), std::io::ErrorKind::AddrInUse);
}

#[test]
fn desktop_external_url_icon_and_dialog_helpers() {
    assert!(is_allowed_external_url("http://127.0.0.1:8765"));
    assert!(is_allowed_external_url("https://www.youtube.com/watch?v=abc123"));
    assert!(!is_allowed_external_url(""));
    assert!(!is_allowed_external_url("javascript:alert(1)"));
    assert!(!is_allowed_external_url("file:///C:/Windows/System32/cmd.exe"));
    assert!(!is_allowed_external_url("https://example.com/a b"));
    assert!(!is_allowed_external_url("https://example.com/\nline"));

    let (rgba, width, height) = build_app_icon_rgba();
    assert_eq!((width, height), (32, 32));
    assert_eq!(rgba.len(), 32 * 32 * 4);
    let (pixels, rem) = rgba.as_chunks::<4>();
    assert!(rem.is_empty());
    let has_red = pixels.contains(&[239, 68, 68, 255]);
    let has_blue = pixels.contains(&[59, 130, 246, 255]);
    assert!(has_red && has_blue, "icon must include red and blue corner pixels");

    assert!(should_show_native_error_dialog(false, false, false));
    assert!(!should_show_native_error_dialog(true, false, false));
    assert!(!should_show_native_error_dialog(false, true, false));
    assert!(!should_show_native_error_dialog(false, false, true));
    assert!(!should_show_native_error_dialog(true, true, true));
}

fn compute_1hz_motion_energy(video_path: &Path) -> Vec<f32> {
    let w = 160usize;
    let h = 90usize;
    let frame_len = w * h;
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(video_path)
        .args([
            "-vf",
            "fps=1,scale=160:90,format=gray",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ])
        .output()
        .expect("ffmpeg motion extract");
    assert!(
        out.status.success(),
        "ffmpeg motion failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let raw = out.stdout;
    let n_frames = raw.len() / frame_len;
    let mut energy = Vec::with_capacity(n_frames);
    for idx in 0..n_frames {
        if idx == 0 {
            energy.push(0.0);
            continue;
        }
        let prev = &raw[(idx - 1) * frame_len..idx * frame_len];
        let curr = &raw[idx * frame_len..(idx + 1) * frame_len];
        let mad: f32 = prev
            .iter()
            .zip(curr.iter())
            .map(|(&a, &b)| (a as f32 - b as f32).abs() / 255.0)
            .sum::<f32>()
            / frame_len as f32;
        energy.push(mad);
    }
    energy
}

#[tokio::test]
#[ignore = "Requires BOXING_SMOKE_VIDEO pointing to real sparring video and ffmpeg/ffprobe installed"]
async fn real_video_metadata_and_audio_round_smoke() {
    let video_path = PathBuf::from(
        std::env::var("BOXING_SMOKE_VIDEO").expect("set BOXING_SMOKE_VIDEO env var"),
    );
    let probe = probe_video(Path::new("ffprobe"), &video_path)
        .await
        .expect("probe_video");
    let mtime_unix = std::fs::metadata(&video_path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .and_then(|d| i64::try_from(d.as_secs()).ok());
    let (recorded_date, date_source) = resolve_recorded_date(
        probe.creation_time_iso.as_deref(),
        &video_path,
        mtime_unix.or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .ok()
                .and_then(|d| i64::try_from(d.as_secs()).ok())
        }),
    );

    println!("PROBE: {probe:?}");
    println!("DATE: {recorded_date} ({date_source:?})");

    let pcm = extract_audio_pcm_16k(Path::new("ffmpeg"), &video_path)
        .await
        .expect("extract_audio_pcm_16k");
    println!(
        "PCM: {} samples ({:.2} s)",
        pcm.len(),
        pcm.len() as f64 / 16000.0
    );

    let buzzers = detect_buzzers(&pcm, 16_000, None);
    println!("BUZZERS ({}):", buzzers.len());
    for b in &buzzers {
        println!(
            "  {:.2}s..{:.2}s freq={:.1}Hz snr={:.2}",
            b.start_ms as f64 / 1000.0,
            b.end_ms as f64 / 1000.0,
            b.peak_freq_hz,
            b.snr
        );
    }

    let rounds_no_motion = segment_rounds(&buzzers, &[], probe.duration_ms);
    println!("ROUNDS (empty motion): {rounds_no_motion:#?}");

    let motion_1hz = compute_1hz_motion_energy(&video_path);
    println!("MOTION_1HZ len={}", motion_1hz.len());
    let rounds_with_motion = segment_rounds(&buzzers, &motion_1hz, probe.duration_ms);
    println!("ROUNDS (with 1Hz motion): {rounds_with_motion:#?}");

    if let Ok(expected_date) = std::env::var("BOXING_SMOKE_EXPECTED_DATE") {
        assert_eq!(recorded_date, expected_date);
    } else {
        assert_eq!(recorded_date.len(), 10, "expected YYYY-MM-DD date, got {recorded_date}");
        assert_eq!(&recorded_date[4..5], "-");
        assert_eq!(&recorded_date[7..8], "-");
    }
    assert_eq!(date_source, DateSource::Filename);
    assert_eq!(probe.width, 1920);
    assert_eq!(probe.height, 1080);
    assert!((probe.fps - 60.0).abs() < 0.1, "fps={}", probe.fps);
    assert!(!probe.is_vfr);
    assert!(!probe.needs_proxy);

    for (label, rounds) in [
        ("empty motion", &rounds_no_motion),
        ("1Hz motion", &rounds_with_motion),
    ] {
        assert!(!rounds.is_empty(), "{label}: expected non-empty rounds");
        for win in rounds.windows(2) {
            assert!(
                win[0].end_ms <= win[1].start_ms,
                "{label}: overlapping rounds: {:?}",
                win
            );
        }
        for round in rounds {
            assert!(
                round.start_ms < round.end_ms && round.end_ms <= probe.duration_ms,
                "{label}: invalid round bounds: {round:?}"
            );
        }
    }
}

struct SmokeTwoFighterDetector;

impl boxing_vision::PoseDetector for SmokeTwoFighterDetector {
    fn model_id(&self) -> &str {
        "smoke-two-fighter"
    }

    fn detect(
        &mut self,
        _rgb: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<boxing_domain::DetectedPerson>, boxing_vision::VisionError> {
        let make = |cx: f32, cy: f32| {
            let mut kpts = [boxing_domain::Keypoint {
                x: cx,
                y: cy,
                conf: 0.9,
            }; 17];
            kpts[0] = boxing_domain::Keypoint { x: cx, y: cy - 60.0, conf: 0.95 };
            kpts[5] = boxing_domain::Keypoint { x: cx - 20.0, y: cy - 35.0, conf: 0.95 };
            kpts[6] = boxing_domain::Keypoint { x: cx + 20.0, y: cy - 35.0, conf: 0.95 };
            kpts[9] = boxing_domain::Keypoint { x: cx - 15.0, y: cy - 50.0, conf: 0.95 };
            kpts[10] = boxing_domain::Keypoint { x: cx + 15.0, y: cy - 50.0, conf: 0.95 };
            kpts[15] = boxing_domain::Keypoint { x: cx - 15.0, y: cy + 80.0, conf: 0.95 };
            kpts[16] = boxing_domain::Keypoint { x: cx + 15.0, y: cy + 80.0, conf: 0.95 };
            boxing_domain::DetectedPerson {
                corner: None,
                track_id: 0,
                bbox: [cx - 35.0, cy - 75.0, cx + 35.0, cy + 90.0],
                conf: 0.95,
                kpts,
                smooth_kpts: kpts,
            }
        };
        let w = width as f32;
        let h = height as f32;
        Ok(vec![make(w * 0.25, h * 0.5), make(w * 0.75, h * 0.5)])
    }
}

struct SmokeDetectorFactory;

impl boxing_server::jobs::PoseDetectorFactory for SmokeDetectorFactory {
    fn create(
        &self,
        _session: &boxing_storage::SessionRow,
        _opts: &boxing_server::jobs::AnalyzeOptions,
    ) -> Result<Box<dyn boxing_vision::PoseDetector>, String> {
        Ok(Box::new(SmokeTwoFighterDetector))
    }
}

#[tokio::test]
async fn upload_and_analyze_silent_video_end_to_end_with_real_ffmpeg() {
    let has_ffmpeg = Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success());
    let has_ffprobe = Command::new("ffprobe")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !has_ffmpeg || !has_ffprobe {
        eprintln!("skipping E2E smoke test: ffmpeg/ffprobe not on PATH");
        return;
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let video_src = dir.path().join("synthetic_silent.mp4");
    let gen = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=640x360:rate=10",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&video_src)
        .output()
        .expect("spawn ffmpeg");
    assert!(
        gen.status.success(),
        "ffmpeg synthetic generation failed: {}",
        String::from_utf8_lossy(&gen.stderr)
    );
    let video_bytes = std::fs::read(&video_src).expect("read synthetic mp4");

    let db_path = dir.path().join("app.db");
    let repo = StorageRepo::open_sqlite(&db_path).await.expect("open db");
    let secrets = Arc::new(MemorySecretStore::new());
    let catalog = Arc::new(load_catalog(dir.path(), None).expect("catalog"));
    let manifest = load_runtime_manifest(dir.path(), None).expect("manifest");
    let scheduler = boxing_server::JobScheduler::new(
        repo.clone(),
        secrets.clone(),
        dir.path().to_path_buf(),
        catalog.clone(),
    )
    .with_detector_factory(Arc::new(SmokeDetectorFactory));

    let state = AppState::new(repo, secrets, dir.path().to_path_buf(), catalog)
        .with_runtime_manifest(manifest)
        .with_scheduler(scheduler);
    let mut rx = state.scheduler.subscribe();
    let app = build_app_router(state);

    // 1. Multipart upload with NO ring preset
    let boundary = "kba-smoke-boundary";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sparring_silent.mp4\"\r\nContent-Type: video/mp4\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(&video_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let upload_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/sessions/upload")
                .method(Method::POST)
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(upload_resp.status(), StatusCode::CREATED);
    let upload_json: Value = serde_json::from_slice(
        &upload_resp.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    let session_id = upload_json["id"].as_str().expect("session id").to_string();

    // 2. Trigger analyze
    let analyze_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/sessions/{session_id}/analyze"))
                .method(Method::POST)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(analyze_resp.status(), StatusCode::ACCEPTED);
    let analyze_json: Value = serde_json::from_slice(
        &analyze_resp.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    let job_id = analyze_json["job_id"].as_str().expect("job_id").to_string();

    // 3. Wait for job completion
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("E2E analyze timeout")
            .expect("recv job event");
        if ev.job_id == job_id
            && matches!(
                ev.stage,
                boxing_domain::JobStage::Completed | boxing_domain::JobStage::Failed
            )
        {
            assert_eq!(
                ev.stage,
                boxing_domain::JobStage::Completed,
                "E2E analyze failed: {}",
                ev.message
            );
            break;
        }
    }

    // 4. Fetch session detail and verify full result payload
    let detail_resp = app
        .oneshot(
            Request::builder()
                .uri(format!("/api/sessions/{session_id}"))
                .method(Method::GET)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(detail_resp.status(), StatusCode::OK);
    let detail: Value = serde_json::from_slice(
        &detail_resp.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    assert_eq!(detail["session"]["status"], "completed");
    assert!(
        detail["rounds"].as_array().is_some_and(|r| !r.is_empty()),
        "expected >= 1 round"
    );
    let metrics = detail["round_metrics"].as_array().expect("round_metrics array");
    assert!(
        metrics.iter().any(|m| m["corner"] == "Red"),
        "expected Red metrics, got {metrics:?}"
    );
    assert!(
        metrics.iter().any(|m| m["corner"] == "Blue"),
        "expected Blue metrics, got {metrics:?}"
    );
    assert!(
        detail["active_report"].is_object(),
        "expected active coaching report"
    );
}
