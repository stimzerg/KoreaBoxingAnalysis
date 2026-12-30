use std::path::Path;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use boxing_coach::RoleModelCatalog;
use boxing_domain::{
    Corner, DateSource, DetectedPerson, Keypoint, Point2D, PoseFrame, RingCalibration,
    RoundSegment,
};
use boxing_metrics::compute_session_metrics;
use boxing_server::{build_router, AppState};
use boxing_storage::{
    read_bpose, write_bpose, BposeFile, BposeHeader, MemorySecretStore, NewBoxerProfile, NewSession,
    SecretStore, StorageRepo, BPOSE_VERSION,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tempfile::TempDir;
use tower::ServiceExt;

#[cfg(unix)]
fn write_exec_script(path: &Path, content: &[u8]) {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut child = Command::new("/bin/sh")
        .args(["-c", "umask 022 && cat > \"$1\" && chmod 0755 \"$1\"", "sh"])
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn /bin/sh to write executable test script");
    {
        let mut stdin = child.stdin.take().expect("piped stdin");
        stdin.write_all(content).expect("write script bytes");
    }
    let status = child.wait().expect("wait for script writer");
    assert!(
        status.success(),
        "failed to write executable script '{}': {status}",
        path.display()
    );
}

async fn setup_test_app() -> (
    axum::Router,
    AppState,
    Arc<MemorySecretStore>,
    TempDir,
) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = StorageRepo::open_sqlite(Path::new(":memory:"))
        .await
        .expect("open sqlite");
    let secrets = Arc::new(MemorySecretStore::new());
    let secrets_dyn: Arc<dyn SecretStore> = secrets.clone();
    let catalog_json = include_str!("../../../catalog/role_models.seed.json");
    let catalog = Arc::new(RoleModelCatalog::from_json_str(catalog_json).expect("catalog"));
    let mut state = AppState::new(repo, secrets_dyn, tmp.path().to_path_buf(), catalog);
    // Point ffprobe/ffmpeg at non-existent binaries so tests deterministically exercise fallbacks.
    state.ffprobe_bin = tmp.path().join("missing-ffprobe");
    state.ffmpeg_bin = tmp.path().join("missing-ffmpeg");
    let router = build_router(state.clone());
    (router, state, secrets, tmp)
}

async fn json_body(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.expect("collect body").to_bytes();
    serde_json::from_slice(&bytes).unwrap_or_else(|e| {
        panic!(
            "expected JSON body, parse error: {e}; raw={}",
            String::from_utf8_lossy(&bytes)
        )
    })
}

fn kpt(x: f32, y: f32) -> Keypoint {
    Keypoint { x, y, conf: 0.95 }
}

fn make_boxer(
    corner: Corner,
    track_id: u32,
    base_x: f32,
    foot_y: f32,
    left_wrist: (f32, f32),
    right_wrist: (f32, f32),
) -> DetectedPerson {
    let sh_y = foot_y - 310.0;
    let hip_y = foot_y - 190.0;
    let knee_y = foot_y - 95.0;
    let left_sh = (base_x + 25.0, sh_y);
    let right_sh = (base_x - 25.0, sh_y);
    let left_el = (
        (left_sh.0 + left_wrist.0) * 0.5,
        (left_sh.1 + left_wrist.1) * 0.5 + 8.0,
    );
    let right_el = (
        (right_sh.0 + right_wrist.0) * 0.5,
        (right_sh.1 + right_wrist.1) * 0.5 + 8.0,
    );
    let nose = (base_x + 12.0, foot_y - 355.0);
    let kpts = [
        kpt(nose.0, nose.1),
        kpt(nose.0 - 8.0, nose.1 - 10.0),
        kpt(nose.0 + 8.0, nose.1 - 10.0),
        kpt(nose.0 - 18.0, nose.1 - 6.0),
        kpt(nose.0 + 18.0, nose.1 - 6.0),
        kpt(left_sh.0, left_sh.1),
        kpt(right_sh.0, right_sh.1),
        kpt(left_el.0, left_el.1),
        kpt(right_el.0, right_el.1),
        kpt(left_wrist.0, left_wrist.1),
        kpt(right_wrist.0, right_wrist.1),
        kpt(base_x + 18.0, hip_y),
        kpt(base_x - 18.0, hip_y),
        kpt(base_x + 30.0, knee_y),
        kpt(base_x - 30.0, knee_y),
        kpt(base_x + 42.0, foot_y),
        kpt(base_x - 42.0, foot_y),
    ];
    DetectedPerson {
        corner: Some(corner),
        track_id,
        bbox: [base_x - 60.0, foot_y - 400.0, base_x + 60.0, foot_y],
        conf: 0.95,
        kpts,
        smooth_kpts: kpts,
    }
}

fn build_asymmetric_frames() -> Vec<PoseFrame> {
    let mut frames = Vec::new();
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0;
    for i in 0..40u32 {
        let pts_ms = u64::from(i) * 100;
        // Red throws clean jabs every 600ms; Blue stays stationary with guard up.
        let red_ext = match i % 6 {
            2 => 155.0,
            _ => 12.0,
        };
        let red = make_boxer(
            Corner::Red,
            1,
            300.0,
            foot_y,
            (325.0 + red_ext, sh_y),
            (285.0, sh_y - 25.0),
        );
        let blue = make_boxer(
            Corner::Blue,
            2,
            560.0,
            foot_y,
            (595.0, sh_y - 25.0),
            (545.0, sh_y - 25.0),
        );
        frames.push(PoseFrame {
            frame_idx: i,
            pts_ms,
            persons: vec![red, blue],
        });
    }
    frames
}

#[tokio::test]
async fn video_stream_supports_range_blocks_traversal_and_reports_missing() {
    let (app, state, _secrets, tmp) = setup_test_app().await;
    let video_path = tmp.path().join("spar_2026-12-28.mp4");
    let content: Vec<u8> = (0..100u8).collect();
    std::fs::write(&video_path, &content).expect("write dummy video");

    let session = state
        .repo
        .create_session(&NewSession {
            id: "sess-video-1".to_string(),
            video_path: video_path.to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-28".to_string(),
            date_source: DateSource::Filename,
            duration_ms: 1000,
            fps: 30.0,
            width: 1280,
            height: 720,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: None,
            blue_display_name: None,
            primary_corner: None,
            ring_preset_id: None,
            calibration_json: None,
            pose_cache_path: None,
            pose_model_id: None,
            status: "registered".to_string(),
        })
        .await
        .expect("create session");

    // 1. Valid Range: bytes=0-15 -> 206 Partial Content
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/sessions/{}/video", session.id))
                .header(header::RANGE, "bytes=0-15")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::PARTIAL_CONTENT);
    assert_eq!(
        resp.headers().get(header::CONTENT_RANGE).unwrap(),
        "bytes 0-15/100"
    );
    assert_eq!(resp.headers().get(header::ACCEPT_RANGES).unwrap(), "bytes");
    assert_eq!(resp.headers().get(header::CONTENT_LENGTH).unwrap(), "16");
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(&body[..], &content[0..16]);

    // 2. Traversal query override ?path=../../etc/passwd -> 403 Forbidden
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!(
                    "/api/sessions/{}/video?path=../../etc/passwd",
                    session.id
                ))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);

    // 3. Unregistered path stored in DB containing '..' -> 403 Forbidden
    let bad_session = state
        .repo
        .create_session(&NewSession {
            id: "sess-traversal".to_string(),
            video_path: "../../etc/passwd".to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-28".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 0,
            fps: 0.0,
            width: 0,
            height: 0,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: None,
            blue_display_name: None,
            primary_corner: None,
            ring_preset_id: None,
            calibration_json: None,
            pose_cache_path: None,
            pose_model_id: None,
            status: "registered".to_string(),
        })
        .await
        .expect("create bad session");
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/sessions/{}/video", bad_session.id))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);

    // 4. Out-of-bounds Range -> 416 Range Not Satisfiable
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/sessions/{}/video", session.id))
                .header(header::RANGE, "bytes=200-300")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::RANGE_NOT_SATISFIABLE);

    // 5. Missing file on disk -> 404 VIDEO_MISSING
    std::fs::remove_file(&video_path).expect("remove dummy video");
    let resp = app
        .oneshot(
            Request::builder()
                .uri(format!("/api/sessions/{}/video", session.id))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let err = json_body(resp).await;
    assert_eq!(err["code"], "VIDEO_MISSING");
}

#[tokio::test]
async fn swap_corners_endpoint_flips_metrics_without_pose_reinference() {
    let (app, state, _secrets, tmp) = setup_test_app().await;
    let bpose_path = tmp.path().join("poses").join("sess-swap.bpose");
    let frames = build_asymmetric_frames();
    let round = RoundSegment {
        id: "r1".to_string(),
        round_number: 1,
        label: "1R".to_string(),
        start_ms: 0,
        end_ms: 4000,
        is_partial: false,
        detect_source: "manual".to_string(),
        confidence: 1.0,
        corner_swapped: false,
    };
    let calib = RingCalibration::default();
    let bpose = BposeFile {
        header: BposeHeader {
            version: BPOSE_VERSION,
            fps: 10.0,
            width: 1280,
            height: 720,
            model_id: "test-mock".to_string(),
            frame_count: frames.len() as u32,
            ring_json: serde_json::to_string(&calib).unwrap(),
        },
        frames: frames.clone(),
    };
    write_bpose(&bpose_path, &bpose).expect("write bpose");

    let scaled_calib = calib.to_pixel_space(1280, 720);
    let initial = compute_session_metrics(&frames, std::slice::from_ref(&round), Some(&scaled_calib));
    let before_red = initial
        .round_metrics
        .iter()
        .find(|m| m.corner == Corner::Red)
        .unwrap()
        .clone();
    let before_blue = initial
        .round_metrics
        .iter()
        .find(|m| m.corner == Corner::Blue)
        .unwrap()
        .clone();
    assert!(
        before_red.punch_total > before_blue.punch_total,
        "expected red punch_total ({}) > blue ({})",
        before_red.punch_total,
        before_blue.punch_total
    );
    assert!(
        (before_red.offense_score - before_blue.offense_score).abs() > 1.0,
        "expected distinct offense scores before swap"
    );

    let video_path = tmp.path().join("swap.mp4");
    std::fs::write(&video_path, b"dummy").unwrap();
    state
        .repo
        .create_session(&NewSession {
            id: "sess-swap".to_string(),
            video_path: video_path.to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-28".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 4000,
            fps: 10.0,
            width: 1280,
            height: 720,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: None,
            blue_display_name: None,
            primary_corner: None,
            ring_preset_id: None,
            calibration_json: Some(serde_json::to_string(&calib).unwrap()),
            pose_cache_path: Some(bpose_path.to_string_lossy().to_string()),
            pose_model_id: Some("test-mock".to_string()),
            status: "completed".to_string(),
        })
        .await
        .unwrap();
    state
        .repo
        .replace_rounds("sess-swap", &[round])
        .await
        .unwrap();
    state
        .repo
        .replace_round_metrics_and_events(
            "sess-swap",
            &initial.round_metrics,
            &initial.key_events,
        )
        .await
        .unwrap();

    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/sess-swap/swap-corners")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "from_ms": 0 }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["rounds"][0]["corner_swapped"], true);

    let after_metrics = state.repo.list_round_metrics("sess-swap").await.unwrap();
    let after_red = after_metrics
        .iter()
        .find(|m| m.corner == Corner::Red)
        .unwrap();
    let after_blue = after_metrics
        .iter()
        .find(|m| m.corner == Corner::Blue)
        .unwrap();

    assert!((after_red.offense_score - before_blue.offense_score).abs() < 1e-4);
    assert!((after_blue.offense_score - before_red.offense_score).abs() < 1e-4);
    assert_eq!(after_red.punch_total, before_blue.punch_total);
    assert_eq!(after_blue.punch_total, before_red.punch_total);

    let reloaded = read_bpose(&bpose_path).expect("reload bpose");
    assert_eq!(reloaded.frames[0].persons[0].corner, Some(Corner::Blue));
    assert_eq!(reloaded.frames[0].persons[1].corner, Some(Corner::Red));
}

#[tokio::test]
async fn ai_provider_put_stores_api_key_only_in_secret_store() {
    let (app, state, secrets, _tmp) = setup_test_app().await;
    let fake_secret = "sk-ant-super-secret-value-12345";

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri("/api/ai/providers/anthropic")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "provider_type": "Anthropic",
                        "display_name": "Anthropic Claude",
                        "default_model": "claude-sonnet-4-20250514",
                        "supports_vision": true,
                        "api_key": fake_secret,
                        "enabled": true,
                        "priority": 10
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let put_json = json_body(resp).await;
    assert_eq!(put_json["has_api_key"], true);
    assert!(
        !put_json.to_string().contains(fake_secret),
        "PUT response must never leak raw api_key"
    );

    // Check SecretStore holds the key.
    assert_eq!(
        secrets.get_secret("anthropic").unwrap().as_deref(),
        Some(fake_secret)
    );

    // Check SQLite row holds only secret_ref, never plaintext key.
    let configs = state.repo.list_ai_provider_configs().await.unwrap();
    let cfg = configs.iter().find(|c| c.id == "anthropic").unwrap();
    assert_eq!(cfg.secret_ref.as_deref(), Some("anthropic"));
    let serialized = serde_json::to_string(cfg).unwrap();
    assert!(!serialized.contains(fake_secret));

    // Check GET /api/ai/providers masks secret.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/ai/providers")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let get_json = json_body(resp).await;
    assert!(!get_json.to_string().contains(fake_secret));
    let found = get_json["configs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"] == "anthropic")
        .unwrap();
    assert_eq!(found["has_api_key"], true);

    // Check POST /api/ai/providers/test reports configured for anthropic and ok for rule.
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/ai/providers/test")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "provider_id": "anthropic" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let test_json = json_body(resp).await;
    assert_eq!(test_json["ok"], true);
    assert!(!test_json.to_string().contains(fake_secret));
}

#[tokio::test]
async fn create_session_defaults_names_to_hongpro_cheongpro() {
    let (app, _state, _secrets, tmp) = setup_test_app().await;
    let video_path = tmp.path().join("sparring_2026-12-20.mp4");
    std::fs::write(&video_path, b"mp4-stub").unwrap();

    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "video_path": video_path.to_string_lossy()
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED);
    let body = json_body(resp).await;
    assert_eq!(body["red_display_name"], "홍프로");
    assert_eq!(body["blue_display_name"], "청프로");
    assert_eq!(body["recorded_date"], "2026-12-20");
    assert_eq!(body["date_source"], "Filename");
}

#[tokio::test]
async fn upload_sanitizes_filename_and_streams_into_data_dir_videos() {
    let (app, _state, _secrets, tmp) = setup_test_app().await;
    let boundary = "----BoxingBoundary123";
    let payload = format!(
        "--{boundary}\r\n\
         Content-Disposition: form-data; name=\"file\"; filename=\"../../evil_2026-11-05.mp4\"\r\n\
         Content-Type: video/mp4\r\n\r\n\
         FAKEVIDEO123456\r\n\
         --{boundary}--\r\n"
    );

    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/upload")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED);
    let body = json_body(resp).await;
    let saved_path = Path::new(body["video_path"].as_str().unwrap());
    assert!(saved_path.starts_with(tmp.path().join("videos")));
    assert!(saved_path.exists());
    let file_name = saved_path.file_name().unwrap().to_string_lossy();
    assert!(!file_name.contains(".."));
    assert!(file_name.ends_with("evil_2026-11-05.mp4"));
    assert_eq!(std::fs::read(saved_path).unwrap(), b"FAKEVIDEO123456");
    assert_eq!(body["red_display_name"], "홍프로");
    assert_eq!(body["blue_display_name"], "청프로");
}

#[cfg(not(target_os = "windows"))]
#[tokio::test]
async fn pick_video_dialog_returns_501_on_non_windows() {
    let (app, _state, _secrets, _tmp) = setup_test_app().await;
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/dialog/pick-video")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
    let body = json_body(resp).await;
    assert_eq!(body["code"], "NATIVE_DIALOG_UNSUPPORTED");
}

#[tokio::test]
async fn patch_rounds_and_get_poses_work_with_bpose_cache() {
    let (app, state, _secrets, tmp) = setup_test_app().await;
    let bpose_path = tmp.path().join("poses").join("sess-patch.bpose");
    let frames = build_asymmetric_frames();
    let calib = RingCalibration::default();
    write_bpose(
        &bpose_path,
        &BposeFile {
            header: BposeHeader {
                version: BPOSE_VERSION,
                fps: 10.0,
                width: 1280,
                height: 720,
                model_id: "test-mock".to_string(),
                frame_count: frames.len() as u32,
                ring_json: serde_json::to_string(&calib).unwrap(),
            },
            frames,
        },
    )
    .unwrap();

    state
        .repo
        .create_session(&NewSession {
            id: "sess-patch".to_string(),
            video_path: tmp.path().join("p.mp4").to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-10".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 4000,
            fps: 10.0,
            width: 1280,
            height: 720,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: None,
            blue_display_name: None,
            primary_corner: None,
            ring_preset_id: None,
            calibration_json: Some(serde_json::to_string(&calib).unwrap()),
            pose_cache_path: Some(bpose_path.to_string_lossy().to_string()),
            pose_model_id: Some("test-mock".to_string()),
            status: "completed".to_string(),
        })
        .await
        .unwrap();

    let rounds = vec![
        RoundSegment {
            id: "r1".to_string(),
            round_number: 1,
            label: "1R".to_string(),
            start_ms: 0,
            end_ms: 2000,
            is_partial: false,
            detect_source: "manual".to_string(),
            confidence: 1.0,
            corner_swapped: false,
        },
        RoundSegment {
            id: "r2".to_string(),
            round_number: 2,
            label: "2R".to_string(),
            start_ms: 2000,
            end_ms: 3900,
            is_partial: false,
            detect_source: "manual".to_string(),
            confidence: 1.0,
            corner_swapped: false,
        },
    ];
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PATCH)
                .uri("/api/sessions/sess-patch/rounds")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "rounds": rounds }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let patched = json_body(resp).await;
    assert_eq!(patched["round_metrics"].as_array().unwrap().len(), 4);

    let resp = app
        .oneshot(
            Request::builder()
                .uri("/api/sessions/sess-patch/poses?round_id=r1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let poses = json_body(resp).await;
    let returned_frames = poses["frames"].as_array().unwrap();
    assert!(!returned_frames.is_empty());
    assert!(returned_frames
        .iter()
        .all(|f| f["pts_ms"].as_u64().unwrap() <= 2000));
}

#[tokio::test]
async fn ring_presets_calendar_trends_and_role_models_work() {
    let (app, state, _secrets, _tmp) = setup_test_app().await;

    // Ring presets POST -> GET -> PATCH
    let calib = RingCalibration {
        corners: [
            Point2D { x: 10.0, y: 10.0 },
            Point2D { x: 500.0, y: 10.0 },
            Point2D { x: 500.0, y: 500.0 },
            Point2D { x: 10.0, y: 500.0 },
        ],
        width_m: 6.0,
        height_m: 6.0,
        red_post: Point2D { x: 10.0, y: 10.0 },
        blue_post: Point2D { x: 500.0, y: 500.0 },
    };
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/ring-presets")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "name": "A링", "calibration": calib }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED);
    let created = json_body(resp).await;
    let preset_id = created["id"].as_str().unwrap().to_string();

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PATCH)
                .uri("/api/ring-presets")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "id": preset_id, "name": "A링 수정" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(json_body(resp).await["name"], "A링 수정");

    // Seed boxer profile + session + round metrics for calendar & trends
    state
        .repo
        .upsert_boxer_profile(&NewBoxerProfile {
            id: "kim".to_string(),
            name: "김철수".to_string(),
            stance: "orthodox".to_string(),
            weight_class: Some("welter".to_string()),
            notes: None,
            is_anonymous: false,
        })
        .await
        .unwrap();
    let round = RoundSegment {
        id: "tr-r1".to_string(),
        round_number: 1,
        label: "1R".to_string(),
        start_ms: 0,
        end_ms: 3000,
        is_partial: false,
        detect_source: "manual".to_string(),
        confidence: 1.0,
        corner_swapped: false,
    };
    state
        .repo
        .create_session(&NewSession {
            id: "tr-s1".to_string(),
            video_path: "/tmp/nonexistent.mp4".to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-15".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 3000,
            fps: 10.0,
            width: 1280,
            height: 720,
            red_profile_id: Some("kim".to_string()),
            blue_profile_id: None,
            red_display_name: Some("김철수".to_string()),
            blue_display_name: None,
            primary_corner: Some(Corner::Red),
            ring_preset_id: None,
            calibration_json: None,
            pose_cache_path: None,
            pose_model_id: None,
            status: "completed".to_string(),
        })
        .await
        .unwrap();
    state
        .repo
        .replace_rounds("tr-s1", std::slice::from_ref(&round))
        .await
        .unwrap();
    let out = compute_session_metrics(&build_asymmetric_frames(), &[round], None);
    state
        .repo
        .replace_round_metrics_and_events("tr-s1", &out.round_metrics, &out.key_events)
        .await
        .unwrap();

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/calendar?month=2026-12")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let cal = json_body(resp).await;
    assert_eq!(cal.as_array().unwrap().len(), 1);
    assert_eq!(cal[0]["date"], "2026-12-15");

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/trends?profile_id=kim&from=2026-12-01&to=2026-12-31")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let trends = json_body(resp).await;
    assert_eq!(trends["points"].as_array().unwrap().len(), 1);
    assert_eq!(trends["points"][0]["corner"], "Red");

    let resp = app
        .oneshot(
            Request::builder()
                .uri("/api/role-models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let rm = json_body(resp).await;
    assert!(!rm.as_array().unwrap().is_empty());
}

#[tokio::test]
async fn video_stream_blocks_symlinks_and_handles_range_edge_cases() {
    let (app, state, _secrets, tmp) = setup_test_app().await;
    let videos_dir = tmp.path().join("videos");
    std::fs::create_dir_all(&videos_dir).unwrap();
    let video_path = videos_dir.join("range_edge.mp4");
    let content: Vec<u8> = (0..100u8).collect();
    std::fs::write(&video_path, &content).unwrap();

    state
        .repo
        .create_session(&NewSession {
            id: "sess-edge".to_string(),
            video_path: video_path.to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-28".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 1000,
            fps: 30.0,
            width: 1280,
            height: 720,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: None,
            blue_display_name: None,
            primary_corner: None,
            ring_preset_id: None,
            calibration_json: None,
            pose_cache_path: None,
            pose_model_id: None,
            status: "registered".to_string(),
        })
        .await
        .unwrap();

    // Suffix range bytes=-10
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/sessions/sess-edge/video")
                .header(header::RANGE, "bytes=-10")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::PARTIAL_CONTENT);
    assert_eq!(
        resp.headers().get(header::CONTENT_RANGE).unwrap(),
        "bytes 90-99/100"
    );
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(&body[..], &content[90..100]);

    // Open-ended range bytes=90-
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/sessions/sess-edge/video")
                .header(header::RANGE, "bytes=90-")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::PARTIAL_CONTENT);
    assert_eq!(
        resp.headers().get(header::CONTENT_RANGE).unwrap(),
        "bytes 90-99/100"
    );

    // Non-digit sign in Range header -> 416
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/sessions/sess-edge/video")
                .header(header::RANGE, "bytes=+0-+5")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::RANGE_NOT_SATISFIABLE);

    // Case-insensitive query path override -> 403
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/sessions/sess-edge/video?PATH=../../etc/passwd")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);

    // Symlink inside managed videos directory pointing outside -> 403
    #[cfg(unix)]
    {
        let secret_file = tmp.path().join("outside_secret.txt");
        std::fs::write(&secret_file, b"TOP_SECRET").unwrap();
        let symlink_path = videos_dir.join("escape.mp4");
        std::os::unix::fs::symlink(&secret_file, &symlink_path).unwrap();

        state
            .repo
            .create_session(&NewSession {
                id: "sess-symlink".to_string(),
                video_path: symlink_path.to_string_lossy().to_string(),
                proxy_path: None,
                video_hash: None,
                recorded_date: "2026-12-28".to_string(),
                date_source: DateSource::Manual,
                duration_ms: 1000,
                fps: 30.0,
                width: 1280,
                height: 720,
                red_profile_id: None,
                blue_profile_id: None,
                red_display_name: None,
                blue_display_name: None,
                primary_corner: None,
                ring_preset_id: None,
                calibration_json: None,
                pose_cache_path: None,
                pose_model_id: None,
                status: "registered".to_string(),
            })
            .await
            .unwrap();

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/sessions/sess-symlink/video")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        let err = json_body(resp).await;
        assert_eq!(err["code"], "INVALID_VIDEO_PATH");
    }

    // Missing file even with Range header -> 404 VIDEO_MISSING
    std::fs::remove_file(&video_path).unwrap();
    let resp = app
        .oneshot(
            Request::builder()
                .uri("/api/sessions/sess-edge/video")
                .header(header::RANGE, "bytes=0-15")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    assert_eq!(json_body(resp).await["code"], "VIDEO_MISSING");
}

#[tokio::test]
async fn list_and_get_session_detail_and_clip_export_work() {
    let (_app, mut state, _secrets, tmp) = setup_test_app().await;
    let video_path = tmp.path().join("clip_src.mp4");
    std::fs::write(&video_path, b"VIDEO").unwrap();

    #[cfg(unix)]
    let app = {
        let fake_ffmpeg = tmp.path().join("fake-ffmpeg.sh");
        // Write the output file passed as the final argument by export_highlight_clip_mp4.
        write_exec_script(
            &fake_ffmpeg,
            b"#!/bin/sh\nout=\"\"\nfor arg in \"$@\"; do out=\"$arg\"; done\nprintf 'MP4CLIP' > \"$out\"\n",
        );
        state.ffmpeg_bin = fake_ffmpeg;
        build_router(state.clone())
    };
    #[cfg(not(unix))]
    let app = {
        let _ = &mut state;
        _app
    };

    state
        .repo
        .upsert_boxer_profile(&NewBoxerProfile {
            id: "p-red".to_string(),
            name: "이영희".to_string(),
            stance: "orthodox".to_string(),
            weight_class: Some("light".to_string()),
            notes: None,
            is_anonymous: false,
        })
        .await
        .unwrap();

    state
        .repo
        .create_session(&NewSession {
            id: "sess-list-1".to_string(),
            video_path: video_path.to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-18".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 5000,
            fps: 30.0,
            width: 1280,
            height: 720,
            red_profile_id: Some("p-red".to_string()),
            blue_profile_id: None,
            red_display_name: Some("이영희".to_string()),
            blue_display_name: None,
            primary_corner: Some(Corner::Red),
            ring_preset_id: None,
            calibration_json: None,
            pose_cache_path: None,
            pose_model_id: None,
            status: "registered".to_string(),
        })
        .await
        .unwrap();

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/sessions?from=2026-12-01&to=2026-12-31&name=%EC%9D%B4%EC%98%81%ED%9D%AC&profile_id=p-red")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let list = json_body(resp).await;
    assert_eq!(list.as_array().unwrap().len(), 1);
    assert_eq!(list[0]["id"], "sess-list-1");

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/sessions?from=bad-date")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(json_body(resp).await["code"], "INVALID_DATE");

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/sessions/sess-list-1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let detail = json_body(resp).await;
    assert_eq!(detail["session"]["id"], "sess-list-1");
    assert!(detail["missions"].as_array().unwrap().is_empty());

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/sessions/nonexistent")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    assert_eq!(json_body(resp).await["code"], "SESSION_NOT_FOUND");

    // Invalid clip range -> 400
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/sess-list-1/clips")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "start_ms": 2000, "end_ms": 1000 }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(json_body(resp).await["code"], "INVALID_CLIP_RANGE");

    // Happy-path clip export using fake ffmpeg on Unix
    #[cfg(unix)]
    {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/sessions/sess-list-1/clips")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({ "start_ms": 500, "end_ms": 2500, "label": "잽 하이라이트" })
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);
        let clip = json_body(resp).await;
        let clip_path = Path::new(clip["clip_path"].as_str().unwrap());
        assert!(clip_path.starts_with(tmp.path().join("clips")));
        assert_eq!(std::fs::read(clip_path).unwrap(), b"MP4CLIP");
        assert_eq!(clip["label"], "잽 하이라이트");
    }

    // Missing source video -> 404 VIDEO_MISSING
    std::fs::remove_file(&video_path).unwrap();
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/sess-list-1/clips")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "start_ms": 500, "end_ms": 1500 }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    assert_eq!(json_body(resp).await["code"], "VIDEO_MISSING");
}

#[tokio::test]
async fn upload_rejects_multiple_files_invalid_corner_and_caps_long_names() {
    let (app, _state, _secrets, tmp) = setup_test_app().await;
    let boundary = "----EdgeUploadBoundary";

    // Overlong filename (>240 bytes) is capped safely and preserves .mp4 extension.
    let long_name = format!("{}.mp4", "a".repeat(240));
    let payload = format!(
        "--{boundary}\r\n\
         Content-Disposition: form-data; name=\"file\"; filename=\"{long_name}\"\r\n\
         Content-Type: video/mp4\r\n\r\nDATA\r\n\
         --{boundary}--\r\n"
    );
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/upload")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED);
    let created = json_body(resp).await;
    let saved = Path::new(created["video_path"].as_str().unwrap());
    let name = saved.file_name().unwrap().to_string_lossy();
    assert!(name.len() <= 200, "expected capped filename, got len={}", name.len());
    assert!(name.ends_with(".mp4"));
    std::fs::remove_file(saved).unwrap();

    // Duplicate file field -> 400 and cleans up first file.
    let payload = format!(
        "--{boundary}\r\n\
         Content-Disposition: form-data; name=\"file\"; filename=\"one.mp4\"\r\n\r\nONE\r\n\
         --{boundary}\r\n\
         Content-Disposition: form-data; name=\"video\"; filename=\"two.mp4\"\r\n\r\nTWO\r\n\
         --{boundary}--\r\n"
    );
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/upload")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(json_body(resp).await["code"], "MULTIPLE_FILES_NOT_ALLOWED");
    assert_eq!(std::fs::read_dir(tmp.path().join("videos")).unwrap().count(), 0);

    // Invalid primary_corner -> 400 and cleans up uploaded file.
    let payload = format!(
        "--{boundary}\r\n\
         Content-Disposition: form-data; name=\"file\"; filename=\"ok.mp4\"\r\n\r\nDATA\r\n\
         --{boundary}\r\n\
         Content-Disposition: form-data; name=\"primary_corner\"\r\n\r\ngreen\r\n\
         --{boundary}--\r\n"
    );
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/upload")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(json_body(resp).await["code"], "INVALID_PRIMARY_CORNER");
    assert_eq!(std::fs::read_dir(tmp.path().join("videos")).unwrap().count(), 0);
}

#[tokio::test]
async fn patch_rounds_preserves_existing_rounds_when_pose_cache_missing() {
    let (app, state, _secrets, tmp) = setup_test_app().await;
    state
        .repo
        .create_session(&NewSession {
            id: "sess-atomic".to_string(),
            video_path: tmp.path().join("v.mp4").to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-10".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 4000,
            fps: 10.0,
            width: 1280,
            height: 720,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: None,
            blue_display_name: None,
            primary_corner: None,
            ring_preset_id: None,
            calibration_json: None,
            pose_cache_path: Some(tmp.path().join("missing.bpose").to_string_lossy().to_string()),
            pose_model_id: None,
            status: "completed".to_string(),
        })
        .await
        .unwrap();

    let original_round = RoundSegment {
        id: "r-orig".to_string(),
        round_number: 1,
        label: "1R".to_string(),
        start_ms: 0,
        end_ms: 2000,
        is_partial: false,
        detect_source: "manual".to_string(),
        confidence: 1.0,
        corner_swapped: false,
    };
    state
        .repo
        .replace_rounds("sess-atomic", &[original_round])
        .await
        .unwrap();

    let replacement = RoundSegment {
        id: "r-new".to_string(),
        round_number: 1,
        label: "1R".to_string(),
        start_ms: 0,
        end_ms: 3000,
        is_partial: false,
        detect_source: "manual".to_string(),
        confidence: 1.0,
        corner_swapped: false,
    };
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::PATCH)
                .uri("/api/sessions/sess-atomic/rounds")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "rounds": [replacement] }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    assert_eq!(json_body(resp).await["code"], "POSE_CACHE_MISSING");

    let persisted = state.repo.list_rounds("sess-atomic").await.unwrap();
    assert_eq!(persisted.len(), 1);
    assert_eq!(persisted[0].id, "r-orig");
}

#[tokio::test]
async fn ai_provider_rejects_nested_secret_in_params_and_supports_key_clear() {
    let (app, _state, secrets, _tmp) = setup_test_app().await;

    // Nested secret key in default_params_json -> 400
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri("/api/ai/providers/openai")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "provider_type": "OpenAi",
                        "default_params_json": r#"{"nested":{"API_KEY":"sk-leak"}}"#
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(json_body(resp).await["code"], "SECRET_IN_PARAMS_FORBIDDEN");

    // Store then clear key via empty string.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri("/api/ai/providers/openai")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "provider_type": "OpenAi",
                        "api_key": "sk-openai-temp",
                        "default_params_json": r#"{"max_tokens":512}"#
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(json_body(resp).await["has_api_key"], true);
    assert_eq!(
        secrets.get_secret("openai").unwrap().as_deref(),
        Some("sk-openai-temp")
    );

    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri("/api/ai/providers/openai")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "api_key": "" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(json_body(resp).await["has_api_key"], false);
    assert_eq!(secrets.get_secret("openai").unwrap(), None);
}

#[tokio::test]
async fn trends_validates_date_params_and_ring_preset_patch_by_id() {
    let (app, _state, _secrets, _tmp) = setup_test_app().await;

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/trends?from=not-a-date")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(json_body(resp).await["code"], "INVALID_DATE");

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/ring-presets")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "name": "B링", "calibration": RingCalibration::default() }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED);
    let preset_id = json_body(resp).await["id"].as_str().unwrap().to_string();

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PATCH)
                .uri(format!("/api/ring-presets/{preset_id}"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "name": "B링 변경" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(json_body(resp).await["name"], "B링 변경");

    let resp = app
        .oneshot(
            Request::builder()
                .uri("/api/ring-presets")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let list = json_body(resp).await;
    assert_eq!(list.as_array().unwrap().len(), 1);
    assert_eq!(list[0]["name"], "B링 변경");
}

#[tokio::test]
async fn custom_cloud_provider_id_does_not_collide_with_canonical_secret_ref() {
    let (app, _state, secrets, _tmp) = setup_test_app().await;

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri("/api/ai/providers/anthropic")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "provider_type": "Anthropic",
                        "api_key": "sk-canonical"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let canon = json_body(resp).await;
    assert_eq!(canon["secret_ref"], "anthropic");

    // Custom ID with same provider_type must use provider:<id>, never overwrite canonical key.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri("/api/ai/providers/anthropic-work")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "provider_type": "Anthropic",
                        "api_key": "sk-work"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let work = json_body(resp).await;
    assert_eq!(work["secret_ref"], "provider:anthropic-work");
    assert_eq!(
        secrets.get_secret("anthropic").unwrap().as_deref(),
        Some("sk-canonical")
    );
    assert_eq!(
        secrets
            .get_secret("provider:anthropic-work")
            .unwrap()
            .as_deref(),
        Some("sk-work")
    );

    // Clearing custom key must not delete canonical key.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri("/api/ai/providers/anthropic-work")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "api_key": "" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        secrets.get_secret("anthropic").unwrap().as_deref(),
        Some("sk-canonical")
    );
    assert_eq!(secrets.get_secret("provider:anthropic-work").unwrap(), None);

    // Testing canonical provider by provider_type still resolves SECRET_REF_ANTHROPIC.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/ai/providers/test")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "provider_type": "Anthropic" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(json_body(resp).await["ok"], true);

    // Testing cleared custom provider reports key_missing.
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/ai/providers/test")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "provider_id": "anthropic-work" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let test_work = json_body(resp).await;
    assert_eq!(test_work["ok"], false);
    assert_eq!(test_work["status"], "key_missing");
}

struct FailingSecretStore;

impl SecretStore for FailingSecretStore {
    fn get_secret(&self, _key: &str) -> boxing_storage::Result<Option<String>> {
        Ok(None)
    }

    fn set_secret(&self, _key: &str, _value: &str) -> boxing_storage::Result<()> {
        Err(boxing_storage::StorageError::InvalidData(
            "simulated keyring write failure".to_string(),
        ))
    }

    fn delete_secret(&self, _key: &str) -> boxing_storage::Result<()> {
        Err(boxing_storage::StorageError::InvalidData(
            "simulated keyring delete failure".to_string(),
        ))
    }
}

#[tokio::test]
async fn upsert_ai_provider_rolls_back_db_when_secret_store_fails() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = StorageRepo::open_sqlite(Path::new(":memory:")).await.unwrap();
    let catalog = Arc::new(
        RoleModelCatalog::from_json_str(include_str!("../../../catalog/role_models.seed.json"))
            .unwrap(),
    );
    let state = AppState::new(
        repo.clone(),
        Arc::new(FailingSecretStore),
        tmp.path().to_path_buf(),
        catalog,
    );
    let app = build_router(state);

    // Insert path rollback: DB row must not remain after set_secret fails.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri("/api/ai/providers/anthropic")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "provider_type": "Anthropic",
                        "api_key": "sk-never-persisted"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let err = json_body(resp).await;
    assert_eq!(err["code"], "INTERNAL_ERROR");
    assert!(repo.list_ai_provider_configs().await.unwrap().is_empty());

    // Update/clear path rollback: existing DB row must be restored if delete_secret fails.
    repo.upsert_ai_provider_config(&boxing_storage::NewAiProviderConfig {
        id: "openai".to_string(),
        provider_type: boxing_domain::AiProviderType::OpenAi,
        display_name: "OpenAI Original".to_string(),
        base_url: None,
        default_model: Some("gpt-4o".to_string()),
        supports_vision: true,
        default_params_json: "{}".to_string(),
        secret_ref: Some("openai".to_string()),
        enabled: true,
        priority: 20,
    })
    .await
    .unwrap();

    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri("/api/ai/providers/openai")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "display_name": "Should Roll Back",
                        "api_key": ""
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let restored = repo.list_ai_provider_configs().await.unwrap();
    assert_eq!(restored.len(), 1);
    assert_eq!(restored[0].display_name, "OpenAI Original");
    assert_eq!(restored[0].secret_ref.as_deref(), Some("openai"));
}

#[tokio::test]
async fn upload_rejects_oversized_non_file_field_and_cleans_up_uploaded_file() {
    let (app, _state, _secrets, tmp) = setup_test_app().await;
    let boundary = "----OversizedFieldBoundary";
    let huge_text = "x".repeat(64 * 1024 + 1);
    let payload = format!(
        "--{boundary}\r\n\
         Content-Disposition: form-data; name=\"file\"; filename=\"spar.mp4\"\r\n\
         Content-Type: video/mp4\r\n\r\nFAKEBYTES\r\n\
         --{boundary}\r\n\
         Content-Disposition: form-data; name=\"red_display_name\"\r\n\r\n{huge_text}\r\n\
         --{boundary}--\r\n"
    );

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/upload")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let err = json_body(resp).await;
    assert_eq!(err["code"], "MULTIPART_FIELD_TOO_LARGE");
    assert!(err["error"].is_string());
    assert_eq!(std::fs::read_dir(tmp.path().join("videos")).unwrap().count(), 0);

    // Invalid multipart Content-Type must return unified JSON error.
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/upload")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let err = json_body(resp).await;
    assert_eq!(err["code"], "INVALID_MULTIPART");
    assert!(err["error"].is_string());
}

#[tokio::test]
async fn atomic_round_metrics_replace_and_bpose_rollback_and_concurrent_swap() {
    let (app, state, _secrets, tmp) = setup_test_app().await;
    let frames = build_asymmetric_frames();
    let calib = RingCalibration::default();
    let round = RoundSegment {
        id: "at-r1".to_string(),
        round_number: 1,
        label: "1R".to_string(),
        start_ms: 0,
        end_ms: 4000,
        is_partial: false,
        detect_source: "manual".to_string(),
        confidence: 1.0,
        corner_swapped: false,
    };
    let bpose_path = tmp.path().join("poses").join("sess-atomic-swap.bpose");
    write_bpose(
        &bpose_path,
        &BposeFile {
            header: BposeHeader {
                version: BPOSE_VERSION,
                fps: 10.0,
                width: 1280,
                height: 720,
                model_id: "test-mock".to_string(),
                frame_count: frames.len() as u32,
                ring_json: serde_json::to_string(&calib).unwrap(),
            },
            frames: frames.clone(),
        },
    )
    .unwrap();
    let orig_bpose_bytes = std::fs::read(&bpose_path).unwrap();

    state
        .repo
        .create_session(&NewSession {
            id: "sess-atomic-swap".to_string(),
            video_path: tmp.path().join("a.mp4").to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-28".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 4000,
            fps: 10.0,
            width: 1280,
            height: 720,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: None,
            blue_display_name: None,
            primary_corner: None,
            ring_preset_id: None,
            calibration_json: Some(serde_json::to_string(&calib).unwrap()),
            pose_cache_path: Some(bpose_path.to_string_lossy().to_string()),
            pose_model_id: Some("test-mock".to_string()),
            status: "completed".to_string(),
        })
        .await
        .unwrap();

    let initial = compute_session_metrics(&frames, std::slice::from_ref(&round), Some(&calib));
    state
        .repo
        .replace_rounds_and_metrics_and_events(
            "sess-atomic-swap",
            std::slice::from_ref(&round),
            &initial.round_metrics,
            &initial.key_events,
        )
        .await
        .unwrap();

    // 1. Single-tx rollback: bad round_id in metrics leaves original round + metrics untouched.
    let bad_round = RoundSegment {
        id: "at-r2".to_string(),
        ..round.clone()
    };
    let mut bad_metrics = initial.round_metrics.clone();
    bad_metrics[0].round_id = "does-not-exist".to_string();
    let res = state
        .repo
        .replace_rounds_and_metrics_and_events(
            "sess-atomic-swap",
            &[bad_round],
            &bad_metrics,
            &[],
        )
        .await;
    assert!(res.is_err());
    assert_eq!(state.repo.list_rounds("sess-atomic-swap").await.unwrap()[0].id, "at-r1");
    assert_eq!(
        state
            .repo
            .list_round_metrics("sess-atomic-swap")
            .await
            .unwrap()
            .len(),
        initial.round_metrics.len()
    );

    // 2. .bpose rollback when DB update fails during swap-corners.
    sqlx::query(
        "CREATE TRIGGER fail_swap_rounds BEFORE INSERT ON rounds WHEN NEW.corner_swapped = 1 \
         BEGIN SELECT RAISE(ABORT, 'simulated db write failure'); END;",
    )
    .execute(state.repo.pool())
    .await
    .unwrap();

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/sess-atomic-swap/swap-corners")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "from_ms": 0 }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(json_body(resp).await["code"], "INTERNAL_ERROR");
    assert_eq!(std::fs::read(&bpose_path).unwrap(), orig_bpose_bytes);
    assert!(!state.repo.list_rounds("sess-atomic-swap").await.unwrap()[0].corner_swapped);

    sqlx::query("DROP TRIGGER fail_swap_rounds")
        .execute(state.repo.pool())
        .await
        .unwrap();

    // 3. Two concurrent swap-corners calls serialize cleanly (two swaps restore original state).
    let req1 = Request::builder()
        .method(Method::POST)
        .uri("/api/sessions/sess-atomic-swap/swap-corners")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(json!({ "from_ms": 0 }).to_string()))
        .unwrap();
    let req2 = Request::builder()
        .method(Method::POST)
        .uri("/api/sessions/sess-atomic-swap/swap-corners")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(json!({ "from_ms": 0 }).to_string()))
        .unwrap();
    let (r1, r2) = tokio::join!(app.clone().oneshot(req1), app.oneshot(req2));
    assert_eq!(r1.unwrap().status(), StatusCode::OK);
    assert_eq!(r2.unwrap().status(), StatusCode::OK);

    let reloaded = read_bpose(&bpose_path).unwrap();
    assert_eq!(reloaded.frames[0].persons[0].corner, Some(Corner::Red));
    assert_eq!(reloaded.frames[0].persons[1].corner, Some(Corner::Blue));
    assert!(!state.repo.list_rounds("sess-atomic-swap").await.unwrap()[0].corner_swapped);
}

#[tokio::test]
async fn extractors_and_fallbacks_return_unified_json_errors() {
    let (app, _state, _secrets, _tmp) = setup_test_app().await;

    // Malformed JSON
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{bad"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body = json_body(resp).await;
    assert_eq!(body["code"], "INVALID_JSON");
    assert!(body["error"].is_string());

    // Missing required ?month= query param
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/calendar")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body = json_body(resp).await;
    assert_eq!(body["code"], "INVALID_QUERY");
    assert!(body["error"].is_string());

    // Invalid enum casing (must be PascalCase "Red"/"Blue")
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "video_path": "/tmp/a.mp4", "primary_corner": "red" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let body = json_body(resp).await;
    assert_eq!(body["code"], "INVALID_JSON");
    assert!(body["error"].is_string());

    // Unknown route -> 404 JSON
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/does-not-exist")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let body = json_body(resp).await;
    assert_eq!(body["code"], "ROUTE_NOT_FOUND");
    assert!(body["error"].is_string());

    // Wrong HTTP method -> 405 JSON
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri("/api/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
    let body = json_body(resp).await;
    assert_eq!(body["code"], "METHOD_NOT_ALLOWED");
    assert!(body["error"].is_string());
}

#[tokio::test]
async fn test_ai_provider_dory_probes_base_url_without_binary() {
    use axum::routing::get;
    use tokio::net::TcpListener;

    let (app, _state, _secrets, _tmp) = setup_test_app().await;

    // 1. Mock llama-server exposing /health
    let mock_health = axum::Router::new().route("/health", get(|| async { axum::http::StatusCode::OK }));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
    let addr = listener.local_addr().expect("local_addr");
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, mock_health).await;
    });

    let base_url = format!("http://{addr}");
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/ai/providers/test")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "provider_id": "dory",
                        "provider_type": "LocalGguf",
                        "base_url": base_url
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["ok"], true);
    assert_eq!(body["status"], "running");

    // 2. Stop server and test saved.base_url + /v1/models fallback on a second mock server
    server.abort();
    let mock_models = axum::Router::new().route(
        "/v1/models",
        get(|| async { axum::Json(json!({ "data": [{ "id": "dory2.0-4b" }] })) }),
    );
    let listener2 = TcpListener::bind("127.0.0.1:0").await.expect("bind mock 2");
    let addr2 = listener2.local_addr().expect("local_addr 2");
    let server2 = tokio::spawn(async move {
        let _ = axum::serve(listener2, mock_models).await;
    });

    let put_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri("/api/ai/providers/dory")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "provider_type": "LocalGguf",
                        "base_url": format!("http://{addr2}")
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(put_resp.status(), StatusCode::OK);

    let resp_models = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/ai/providers/test")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "provider_id": "dory",
                        "provider_type": "LocalGguf"
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_models.status(), StatusCode::OK);
    let body_models = json_body(resp_models).await;
    assert_eq!(body_models["ok"], true);
    assert_eq!(body_models["status"], "running");
    server2.abort();

    // 3. Unreachable endpoint returns ok=false, status=unreachable cleanly
    let closed_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind closed");
    let closed_addr = closed_listener.local_addr().expect("closed local_addr");
    drop(closed_listener);
    let resp_down = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/ai/providers/test")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "provider_id": "dory",
                        "provider_type": "LocalGguf",
                        "base_url": format!("http://{closed_addr}")
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_down.status(), StatusCode::OK);
    let body_down = json_body(resp_down).await;
    assert_eq!(body_down["ok"], false);
    assert_eq!(body_down["status"], "unreachable");

    // 4. Invalid scheme rejected cleanly
    let resp_bad = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/ai/providers/test")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "provider_id": "dory",
                        "provider_type": "LocalGguf",
                        "base_url": "file:///etc/passwd"
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_bad.status(), StatusCode::OK);
    let body_bad = json_body(resp_bad).await;
    assert_eq!(body_bad["ok"], false);
    assert_eq!(body_bad["status"], "invalid_url");
}

#[tokio::test]
async fn mutating_api_enforces_loopback_origin_guard() {
    let (app, _state, _secrets, _tmp) = setup_test_app().await;

    // Cross-origin POST -> 403 FORBIDDEN_ORIGIN
    let resp_evil = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/jobs/test/cancel")
                .header(header::ORIGIN, "https://evil.example")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_evil.status(), StatusCode::FORBIDDEN);
    assert_eq!(json_body(resp_evil).await["code"], "FORBIDDEN_ORIGIN");

    // Loopback origin passes through Origin guard (reaches handler -> 404/200, not 403)
    let resp_local = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/jobs/test/cancel")
                .header(header::ORIGIN, "http://127.0.0.1:5173")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_ne!(resp_local.status(), StatusCode::FORBIDDEN);

    // Tauri loopback origin also passes through Origin guard
    let resp_tauri = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/jobs/test/cancel")
                .header(header::ORIGIN, "tauri://localhost")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_ne!(resp_tauri.status(), StatusCode::FORBIDDEN);

    // Missing Origin (native/curl/tests) passes through Origin guard
    let resp_none = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/jobs/test/cancel")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_ne!(resp_none.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn upsert_ai_provider_clears_base_url_and_default_model_on_empty_string() {
    let (app, _state, _secrets, _tmp) = setup_test_app().await;

    let set_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri("/api/ai/providers/dory")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "provider_type": "LocalGguf",
                        "base_url": "http://127.0.0.1:8080",
                        "default_model": "dory2.0-4b"
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(set_resp.status(), StatusCode::OK);
    let set_body = json_body(set_resp).await;
    assert_eq!(set_body["base_url"], "http://127.0.0.1:8080");
    assert_eq!(set_body["default_model"], "dory2.0-4b");

    // Omitting base_url and default_model preserves them.
    let keep_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri("/api/ai/providers/dory")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "provider_type": "LocalGguf",
                        "priority": 42
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(keep_resp.status(), StatusCode::OK);
    let keep_body = json_body(keep_resp).await;
    assert_eq!(keep_body["base_url"], "http://127.0.0.1:8080");
    assert_eq!(keep_body["default_model"], "dory2.0-4b");

    // Sending "" clears both DB columns to null.
    let clear_resp = app
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri("/api/ai/providers/dory")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "provider_type": "LocalGguf",
                        "base_url": "",
                        "default_model": "   "
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(clear_resp.status(), StatusCode::OK);
    let clear_body = json_body(clear_resp).await;
    assert!(clear_body["base_url"].is_null());
    assert!(clear_body["default_model"].is_null());
}

#[tokio::test]
async fn mid_round_swap_corners_only_toggles_rounds_starting_at_or_after_from_ms() {
    let (app, state, _secrets, tmp) = setup_test_app().await;
    let poses_dir = tmp.path().join("poses");
    std::fs::create_dir_all(&poses_dir).unwrap();
    let bpose_path = poses_dir.join("sess-mid-swap.bpose");

    let kpts = [Keypoint {
        x: 0.3,
        y: 0.4,
        conf: 0.9,
    }; 17];
    let mk_frame = |idx: u32, pts_ms: u64| PoseFrame {
        frame_idx: idx,
        pts_ms,
        persons: vec![DetectedPerson {
            corner: Some(Corner::Red),
            track_id: 1,
            bbox: [0.2, 0.2, 0.4, 0.8],
            conf: 0.9,
            kpts,
            smooth_kpts: kpts,
        }],
    };
    let calib = RingCalibration::default();
    let bpose = BposeFile {
        header: BposeHeader {
            version: BPOSE_VERSION,
            fps: 10.0,
            frame_count: 2,
            width: 1000,
            height: 800,
            model_id: "mock".to_string(),
            ring_json: serde_json::to_string(&calib).unwrap(),
        },
        frames: vec![mk_frame(0, 1_000), mk_frame(1, 5_000)],
    };
    write_bpose(&bpose_path, &bpose).unwrap();

    state
        .repo
        .create_session(&NewSession {
            id: "sess-mid-swap".to_string(),
            video_path: tmp.path().join("videos/v.mp4").to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-28".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 8_000,
            fps: 10.0,
            width: 1000,
            height: 800,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: Some("홍".to_string()),
            blue_display_name: Some("청".to_string()),
            primary_corner: None,
            ring_preset_id: None,
            calibration_json: Some(serde_json::to_string(&calib).unwrap()),
            pose_cache_path: Some(bpose_path.to_string_lossy().to_string()),
            pose_model_id: Some("mock".to_string()),
            status: "completed".to_string(),
        })
        .await
        .unwrap();

    let rounds = vec![
        RoundSegment {
            id: "ms-r1".to_string(),
            round_number: 1,
            label: "R1".to_string(),
            start_ms: 0,
            end_ms: 4_000,
            is_partial: false,
            detect_source: "manual".to_string(),
            confidence: 1.0,
            corner_swapped: false,
        },
        RoundSegment {
            id: "ms-r2".to_string(),
            round_number: 2,
            label: "R2".to_string(),
            start_ms: 4_000,
            end_ms: 8_000,
            is_partial: false,
            detect_source: "manual".to_string(),
            confidence: 1.0,
            corner_swapped: false,
        },
    ];
    state
        .repo
        .replace_rounds_and_metrics_and_events("sess-mid-swap", &rounds, &[], &[])
        .await
        .unwrap();

    // Swap mid-round at 2000ms: R1 (start 0 < 2000) stays false; R2 (start 4000 >= 2000) toggles true.
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/sess-mid-swap/swap-corners")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "from_ms": 2_000 }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let saved_rounds = state.repo.list_rounds("sess-mid-swap").await.unwrap();
    assert!(!saved_rounds[0].corner_swapped, "mid-round R1 flag must not flip");
    assert!(saved_rounds[1].corner_swapped, "R2 starting >= from_ms must flip");
}

#[cfg(unix)]
#[tokio::test]
async fn export_session_clip_prefers_original_video_over_proxy_unless_requested() {
    let (_app, state, _secrets, tmp) = setup_test_app().await;
    let videos_dir = tmp.path().join("videos");
    std::fs::create_dir_all(&videos_dir).unwrap();
    let orig_path = videos_dir.join("orig.mp4");
    let proxy_path = videos_dir.join("proxy.mp4");
    std::fs::write(&orig_path, b"orig").unwrap();
    std::fs::write(&proxy_path, b"proxy").unwrap();

    // Record the source path passed after `-i` by using a tiny fake ffmpeg script on Unix.
    let marker = tmp.path().join("ffmpeg_src.txt");
    let fake_ffmpeg = tmp.path().join("fake-ffmpeg.sh");
    let script = format!(
        "#!/bin/sh\nprev=''\nfor arg in \"$@\"; do\n  if [ \"$prev\" = '-i' ]; then printf '%s' \"$arg\" > '{}'; fi\n  prev=\"$arg\"\ndone\nlast=''\nfor arg in \"$@\"; do last=\"$arg\"; done\nprintf 'clip' > \"$last\"\n",
        marker.display()
    );
    write_exec_script(&fake_ffmpeg, script.as_bytes());

    let mut custom_state = state.clone();
    custom_state.ffmpeg_bin = fake_ffmpeg;
    let custom_app = build_router(custom_state);

    state
        .repo
        .create_session(&NewSession {
            id: "sess-clip-pref".to_string(),
            video_path: orig_path.to_string_lossy().to_string(),
            proxy_path: Some(proxy_path.to_string_lossy().to_string()),
            video_hash: None,
            recorded_date: "2026-12-28".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 4_000,
            fps: 30.0,
            width: 1280,
            height: 720,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: Some("홍".to_string()),
            blue_display_name: Some("청".to_string()),
            primary_corner: None,
            ring_preset_id: None,
            calibration_json: None,
            pose_cache_path: None,
            pose_model_id: None,
            status: "completed".to_string(),
        })
        .await
        .unwrap();

    // Default prefers original
    let r1 = custom_app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/sess-clip-pref/clips")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "start_ms": 0, "end_ms": 1000 }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::CREATED);
    assert_eq!(
        std::fs::read_to_string(&marker).unwrap(),
        orig_path.to_string_lossy()
    );

    // ?variant=proxy selects proxy
    let r2 = custom_app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/sess-clip-pref/clips?variant=proxy")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "start_ms": 0, "end_ms": 1000 }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::CREATED);
    assert_eq!(
        std::fs::read_to_string(&marker).unwrap(),
        proxy_path.to_string_lossy()
    );
}

#[tokio::test]
async fn normalized_calibration_scales_on_patch_rounds_and_swap_corners() {
    let (app, state, _secrets, tmp) = setup_test_app().await;
    let bpose_path = tmp.path().join("poses").join("sess-norm-rest.bpose");

    let norm_calib = RingCalibration {
        corners: [
            Point2D { x: 0.05, y: 0.10 },
            Point2D { x: 0.95, y: 0.10 },
            Point2D { x: 0.95, y: 0.95 },
            Point2D { x: 0.05, y: 0.95 },
        ],
        width_m: 5.5,
        height_m: 5.5,
        red_post: Point2D { x: 0.10, y: 0.85 },
        blue_post: Point2D { x: 0.90, y: 0.85 },
    };

    // Moving boxers inside 1280x720 pixel coordinates so homography yields non-zero distance.
    let mut frames = Vec::new();
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0;
    for i in 0..20u32 {
        let shift = (i as f32) * 8.0;
        let red_x = 260.0 + shift;
        let blue_x = 980.0 - shift * 0.5;
        let red = make_boxer(
            Corner::Red,
            1,
            red_x,
            foot_y,
            (red_x + 30.0, sh_y),
            (red_x - 20.0, sh_y - 20.0),
        );
        let blue = make_boxer(
            Corner::Blue,
            2,
            blue_x,
            foot_y,
            (blue_x - 30.0, sh_y),
            (blue_x + 20.0, sh_y - 20.0),
        );
        frames.push(PoseFrame {
            frame_idx: i,
            pts_ms: u64::from(i) * 100,
            persons: vec![red, blue],
        });
    }

    write_bpose(
        &bpose_path,
        &BposeFile {
            header: BposeHeader {
                version: BPOSE_VERSION,
                fps: 10.0,
                width: 1280,
                height: 720,
                model_id: "test-mock".to_string(),
                frame_count: frames.len() as u32,
                ring_json: serde_json::to_string(&norm_calib).unwrap(),
            },
            frames: frames.clone(),
        },
    )
    .unwrap();

    state
        .repo
        .create_session(&NewSession {
            id: "sess-norm-rest".to_string(),
            video_path: tmp.path().join("norm.mp4").to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-28".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 2_000,
            fps: 10.0,
            width: 1920, // Deliberately differs from bpose header 1280x720.
            height: 1080,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: Some("홍".to_string()),
            blue_display_name: Some("청".to_string()),
            primary_corner: None,
            ring_preset_id: None,
            calibration_json: Some(serde_json::to_string(&norm_calib).unwrap()),
            pose_cache_path: Some(bpose_path.to_string_lossy().to_string()),
            pose_model_id: Some("test-mock".to_string()),
            status: "completed".to_string(),
        })
        .await
        .unwrap();

    let round = RoundSegment {
        id: "nr1".to_string(),
        round_number: 1,
        label: "1R".to_string(),
        start_ms: 0,
        end_ms: 1_900,
        is_partial: false,
        detect_source: "manual".to_string(),
        confidence: 1.0,
        corner_swapped: false,
    };
    let expected_scaled = norm_calib.to_pixel_space(1280, 720);
    let expected = compute_session_metrics(&frames, std::slice::from_ref(&round), Some(&expected_scaled));
    let exp_red = expected.round_metrics.iter().find(|m| m.corner == Corner::Red).unwrap();
    let exp_blue = expected.round_metrics.iter().find(|m| m.corner == Corner::Blue).unwrap();
    assert!(exp_red.distance_moved_m > exp_blue.distance_moved_m + 0.1);

    // 1. PATCH /rounds must match 1280x720-scaled calibration (not unscaled [0,1] or 1920x1080).
    let patch_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PATCH)
                .uri("/api/sessions/sess-norm-rest/rounds")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "rounds": [round] }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(patch_resp.status(), StatusCode::OK);
    let patch_metrics = state.repo.list_round_metrics("sess-norm-rest").await.unwrap();
    let p_red = patch_metrics.iter().find(|m| m.corner == Corner::Red).unwrap();
    let p_blue = patch_metrics.iter().find(|m| m.corner == Corner::Blue).unwrap();
    assert!((p_red.distance_moved_m - exp_red.distance_moved_m).abs() < 1e-4);
    assert!((p_blue.distance_moved_m - exp_blue.distance_moved_m).abs() < 1e-4);

    // 2. POST /swap-corners must also use 1280x720-scaled calibration and flip distances cleanly.
    let swap_resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/sess-norm-rest/swap-corners")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "from_ms": 0 }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(swap_resp.status(), StatusCode::OK);
    let swap_metrics = state.repo.list_round_metrics("sess-norm-rest").await.unwrap();
    let s_red = swap_metrics.iter().find(|m| m.corner == Corner::Red).unwrap();
    let s_blue = swap_metrics.iter().find(|m| m.corner == Corner::Blue).unwrap();
    assert!((s_red.distance_moved_m - exp_blue.distance_moved_m).abs() < 1e-4);
    assert!((s_blue.distance_moved_m - exp_red.distance_moved_m).abs() < 1e-4);
}

#[tokio::test]
async fn gzip_compresses_poses_and_leaves_video_range_uncompressed() {
    let (app, state, _secrets, tmp) = setup_test_app().await;
    let videos_dir = tmp.path().join("videos");
    let poses_dir = tmp.path().join("poses");
    std::fs::create_dir_all(&videos_dir).unwrap();
    std::fs::create_dir_all(&poses_dir).unwrap();

    let video_path = videos_dir.join("gzip-check.mp4");
    std::fs::write(&video_path, vec![0x42u8; 4096]).unwrap();

    let kpts = [Keypoint {
        x: 320.0,
        y: 240.0,
        conf: 0.9,
    }; 17];
    let frames: Vec<PoseFrame> = (0..120u32)
        .map(|i| PoseFrame {
            frame_idx: i,
            pts_ms: u64::from(i) * 200,
            persons: vec![DetectedPerson {
                corner: Some(Corner::Red),
                track_id: 1,
                bbox: [200.0, 100.0, 400.0, 600.0],
                conf: 0.95,
                kpts,
                smooth_kpts: kpts,
            }],
        })
        .collect();
    let bpose_path = poses_dir.join("sess-gzip.bpose");
    write_bpose(
        &bpose_path,
        &BposeFile {
            header: BposeHeader {
                version: BPOSE_VERSION,
                fps: 30.0,
                width: 1280,
                height: 720,
                model_id: "mock".to_string(),
                frame_count: frames.len() as u32,
                ring_json: "{}".to_string(),
            },
            frames,
        },
    )
    .unwrap();

    state
        .repo
        .create_session(&NewSession {
            id: "sess-gzip".to_string(),
            video_path: video_path.to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-30".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 24_000,
            fps: 30.0,
            width: 1280,
            height: 720,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: Some("홍".to_string()),
            blue_display_name: Some("청".to_string()),
            primary_corner: None,
            ring_preset_id: None,
            calibration_json: None,
            pose_cache_path: Some(bpose_path.to_string_lossy().to_string()),
            pose_model_id: Some("mock".to_string()),
            status: "completed".to_string(),
        })
        .await
        .unwrap();

    // 1. /poses with Accept-Encoding: gzip returns gzip-compressed body smaller than raw JSON.
    let raw_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/sessions/sess-gzip/poses")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(raw_resp.status(), StatusCode::OK);
    let raw_bytes = raw_resp.into_body().collect().await.unwrap().to_bytes();

    let gz_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/sessions/sess-gzip/poses")
                .header(header::ACCEPT_ENCODING, "gzip")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(gz_resp.status(), StatusCode::OK);
    assert_eq!(
        gz_resp
            .headers()
            .get(header::CONTENT_ENCODING)
            .and_then(|v| v.to_str().ok()),
        Some("gzip")
    );
    let gz_bytes = gz_resp.into_body().collect().await.unwrap().to_bytes();
    assert!(gz_bytes.len() >= 2 && gz_bytes[0] == 0x1f && gz_bytes[1] == 0x8b);
    assert!(
        gz_bytes.len() < raw_bytes.len() / 2,
        "expected gzip payload ({}) << raw ({})",
        gz_bytes.len(),
        raw_bytes.len()
    );

    // 2. /video Range request with Accept-Encoding: gzip remains 206 uncompressed.
    let video_resp = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/sessions/sess-gzip/video")
                .header(header::ACCEPT_ENCODING, "gzip")
                .header(header::RANGE, "bytes=0-1023")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(video_resp.status(), StatusCode::PARTIAL_CONTENT);
    assert!(video_resp.headers().get(header::CONTENT_ENCODING).is_none());
    let video_bytes = video_resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(video_bytes.len(), 1024);
    assert!(video_bytes.iter().all(|&b| b == 0x42));
}

#[tokio::test]
async fn poses_etag_304_pregzip_and_invalidation_on_swap() {
    let (app, state, _secrets, tmp) = setup_test_app().await;
    let videos_dir = tmp.path().join("videos");
    let poses_dir = tmp.path().join("poses");
    std::fs::create_dir_all(&videos_dir).unwrap();
    std::fs::create_dir_all(&poses_dir).unwrap();

    let video_path = videos_dir.join("etag-check.mp4");
    std::fs::write(&video_path, vec![0x11u8; 512]).unwrap();

    let kpts = [Keypoint {
        x: 300.0,
        y: 220.0,
        conf: 0.9,
    }; 17];
    let frames: Vec<PoseFrame> = (0..10u32)
        .map(|i| PoseFrame {
            frame_idx: i,
            pts_ms: u64::from(i) * 200,
            persons: vec![DetectedPerson {
                corner: Some(Corner::Red),
                track_id: 1,
                bbox: [200.0, 100.0, 400.0, 600.0],
                conf: 0.95,
                kpts,
                smooth_kpts: kpts,
            }],
        })
        .collect();
    let bpose_path = poses_dir.join("sess-etag.bpose");
    write_bpose(
        &bpose_path,
        &BposeFile {
            header: BposeHeader {
                version: BPOSE_VERSION,
                fps: 30.0,
                width: 640,
                height: 360,
                model_id: "mock".to_string(),
                frame_count: frames.len() as u32,
                ring_json: "{}".to_string(),
            },
            frames,
        },
    )
    .unwrap();

    state
        .repo
        .create_session(&NewSession {
            id: "sess-etag".to_string(),
            video_path: video_path.to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-30".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 2_000,
            fps: 30.0,
            width: 640,
            height: 360,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: Some("홍".to_string()),
            blue_display_name: Some("청".to_string()),
            primary_corner: None,
            ring_preset_id: None,
            calibration_json: None,
            pose_cache_path: Some(bpose_path.to_string_lossy().to_string()),
            pose_model_id: Some("mock".to_string()),
            status: "completed".to_string(),
        })
        .await
        .unwrap();

    // 1. First gzipped request returns 200, ETag, gzip header, and Vary.
    let first = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/sessions/sess-etag/poses")
                .header(header::ACCEPT_ENCODING, "gzip")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(first.status(), StatusCode::OK);
    let etag_1 = first
        .headers()
        .get(header::ETAG)
        .and_then(|v| v.to_str().ok())
        .expect("ETag header missing")
        .to_string();
    assert_eq!(
        first
            .headers()
            .get(header::CONTENT_ENCODING)
            .and_then(|v| v.to_str().ok()),
        Some("gzip")
    );
    let gz_body = first.into_body().collect().await.unwrap().to_bytes();
    assert!(gz_body.len() >= 2 && gz_body[0] == 0x1f && gz_body[1] == 0x8b);

    // 2. If-None-Match matching ETag returns 304 with empty body.
    let not_mod = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/sessions/sess-etag/poses")
                .header(header::IF_NONE_MATCH, &etag_1)
                .header(header::ACCEPT_ENCODING, "gzip")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(not_mod.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(
        not_mod
            .headers()
            .get(header::ETAG)
            .and_then(|v| v.to_str().ok()),
        Some(etag_1.as_str())
    );
    let empty_body = not_mod.into_body().collect().await.unwrap().to_bytes();
    assert!(empty_body.is_empty());

    // 3. Uncompressed fallback returns plain JSON with identical ETag.
    let plain = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/sessions/sess-etag/poses")
                .header(header::ACCEPT_ENCODING, "gzip;q=0")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(plain.status(), StatusCode::OK);
    assert!(plain.headers().get(header::CONTENT_ENCODING).is_none());
    let plain_json: Value = serde_json::from_slice(
        &plain.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    assert_eq!(plain_json["frames"][0]["persons"][0]["corner"], "Red");

    // 4. swap-corners invalidates cache and serves updated Blue corner (sleep briefly if fs mtime coarse).
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let swap = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/sess-etag/swap-corners")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "from_ms": 0 }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(swap.status(), StatusCode::OK);

    let after = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/sessions/sess-etag/poses")
                .header(header::IF_NONE_MATCH, &etag_1)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(after.status(), StatusCode::OK);
    let after_json: Value = serde_json::from_slice(
        &after.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    assert_eq!(after_json["frames"][0]["persons"][0]["corner"], "Blue");
}

