use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use boxing_coach::{CoachProvider, CornerCoachRequest, RoleModelCatalog};
use boxing_domain::{
    AiProviderType, CoachingReportV1, ConfidenceLevel, Corner, CornerCoachingReport, DateSource,
    DetectedPerson, DrillPrescription, JobStage, Keypoint, MissionOperator, MissionSpec, Point2D,
    PoseFrame, PunchType, RingCalibration, RoundMetrics, RoundSegment,
};
use boxing_media::VideoProbeInfo;
use boxing_metrics::compute_session_metrics;
use boxing_server::jobs::{
    evaluate_mission, grade_previous_missions_for_session, AnalyzeOptions, CoachProviderFactory,
    DecodedVideoFrame, JobEvent, JobScheduler, MediaPipeline, PoseDetectorFactory,
};
use boxing_server::{build_router, AppState};
use boxing_storage::{
    write_bpose, AiProviderConfigRow, BposeFile, BposeHeader, MemorySecretStore,
    NewBoxerProfile, NewCoachingReport, NewMission, NewSession, SecretStore, SessionRow,
    StorageRepo, BPOSE_VERSION, DEFAULT_RED_PROFILE_ID,
};
use boxing_vision::PoseDetector;
use futures_util::StreamExt;
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Notify;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;
use tower::ServiceExt;

fn kpt(x: f32, y: f32) -> Keypoint {
    Keypoint { x, y, conf: 0.95 }
}

fn make_boxer(
    corner: Option<Corner>,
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
        corner,
        track_id,
        bbox: [base_x - 60.0, foot_y - 400.0, base_x + 60.0, foot_y],
        conf: 0.95,
        kpts,
        smooth_kpts: kpts,
    }
}

fn sample_calibration() -> RingCalibration {
    RingCalibration {
        corners: [
            Point2D { x: 0.0, y: 0.0 },
            Point2D { x: 1000.0, y: 0.0 },
            Point2D { x: 1000.0, y: 800.0 },
            Point2D { x: 0.0, y: 800.0 },
        ],
        width_m: 5.5,
        height_m: 5.5,
        red_post: Point2D { x: 150.0, y: 500.0 },
        blue_post: Point2D { x: 850.0, y: 500.0 },
    }
}

fn build_synthetic_detections(frame_count: usize) -> Vec<Vec<DetectedPerson>> {
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0;
    (0..frame_count)
        .map(|i| {
            let red_ext = if i % 6 == 2 { 155.0 } else { 12.0 };
            let blue_ext = if i % 6 == 4 { 155.0 } else { 12.0 };
            let red = make_boxer(
                None,
                1,
                220.0,
                foot_y,
                (245.0 + red_ext, sh_y),
                (205.0, sh_y - 25.0),
            );
            let blue = make_boxer(
                None,
                2,
                780.0,
                foot_y,
                (755.0 - blue_ext, sh_y),
                (795.0, sh_y - 25.0),
            );
            vec![red, blue]
        })
        .collect()
}

fn build_synthetic_video_frames(frame_count: usize) -> Vec<DecodedVideoFrame> {
    let w = 160u32;
    let h = 120u32;
    (0..frame_count)
        .map(|i| DecodedVideoFrame {
            pts_ms: (i as u64) * 100,
            width: w,
            height: h,
            rgb: vec![40u8; (w * h * 3) as usize],
        })
        .collect()
}

fn valid_corner_json(req: &CornerCoachRequest) -> String {
    let label = match req.corner {
        Corner::Red => "Red",
        Corner::Blue => "Blue",
    };
    let ev_id = req
        .events
        .first()
        .map(|e| e.id.as_str())
        .expect("corner request should include at least one key event");
    json!({
        "corner": label,
        "summary_ko": "라운드 전반에 걸쳐 리듬감 있는 잽과 거리 조절이 돋보였습니다.",
        "offense_review_ko": "공격 시도 횟수가 안정적이며 원투 연결 후 중심 유지가 양호합니다.",
        "defense_review_ko": "가드 복귀 속도를 조금 더 높여 근접 교환 시 턱 노출을 줄여야 합니다.",
        "strengths": [
            {
                "title_ko": "일정한 잽 리듬",
                "detail_ko": "거리 탐색과 공격 연결이 꾸준하게 이어졌습니다.",
                "solution_ko": "잽 이후 측면 스텝을 더해 주도권을 유지하세요.",
                "event_ids": [ev_id]
            }
        ],
        "weaknesses": [
            {
                "title_ko": "교환 직후 가드 복귀 점검",
                "detail_ko": "펀치 마무리 직후 손 위치가 잠시 흔들렸습니다.",
                "solution_ko": "타격 직후 반대손을 턱 옆에 빠르게 고정하세요.",
                "event_ids": [ev_id]
            }
        ],
        "drills": [
            {
                "category": "방어",
                "name_ko": "하이 가드 복귀 쉐도우",
                "sets_rounds": "3라운드 × 2분",
                "focus_ko": "펀치 회수 직후 반대손을 턱 옆에 붙입니다."
            }
        ],
        "missions": [
            {
                "title_ko": "가드 드롭률 줄이기",
                "metric_key": "guard_drop_rate",
                "operator": "Lte",
                "target_value": 18.0,
                "baseline_value": 30.0
            }
        ],
        "role_model_ids": []
    })
    .to_string()
}

fn sample_round_metrics(
    round_id: &str,
    corner: Corner,
    punch_total: u32,
    guard_drop_count: u32,
) -> RoundMetrics {
    let mut breakdown = BTreeMap::new();
    breakdown.insert(PunchType::Jab, punch_total);
    RoundMetrics {
        round_id: round_id.to_string(),
        corner,
        punch_total,
        punches_per_min: punch_total as f32 / 3.0,
        punch_breakdown: breakdown,
        wrist_speed_avg_mps: 5.5,
        wrist_speed_max_mps: 8.2,
        speed_unit: "m/s".to_string(),
        distance_moved_m: 45.0,
        center_control_pct: 52.0,
        range_dist_pct: [20.0, 50.0, 30.0],
        guard_keep_pct: 80.0,
        guard_drop_count,
        recoil_avg_ms: 210.0,
        slip_weave_count: 4,
        near_exchange_rate: 45.0,
        fatigue_delta_pct: None,
        offense_score: 75.0,
        defense_score: 70.0,
        total_score: 72.5,
        score_breakdown: json!({}),
        confidence: ConfidenceLevel::High,
    }
}

struct CountingDropDetector {
    frames: Vec<Vec<DetectedPerson>>,
    idx: usize,
    detect_calls: Arc<AtomicUsize>,
    drop_count: Arc<AtomicUsize>,
    active_in_gpu: Arc<AtomicUsize>,
    max_concurrent: Arc<AtomicUsize>,
}

impl PoseDetector for CountingDropDetector {
    fn model_id(&self) -> &str {
        "mock-pose-v1"
    }

    fn detect(&mut self, _rgb: &[u8], _width: u32, _height: u32) -> boxing_vision::Result<Vec<DetectedPerson>> {
        let now = self.active_in_gpu.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_concurrent.fetch_max(now, Ordering::SeqCst);
        self.detect_calls.fetch_add(1, Ordering::SeqCst);
        let out = self.frames.get(self.idx).cloned().unwrap_or_default();
        self.idx += 1;
        self.active_in_gpu.fetch_sub(1, Ordering::SeqCst);
        Ok(out)
    }
}

impl Drop for CountingDropDetector {
    fn drop(&mut self) {
        self.drop_count.fetch_add(1, Ordering::SeqCst);
    }
}

struct MockDetectorFactory {
    frames: Vec<Vec<DetectedPerson>>,
    create_calls: Arc<AtomicUsize>,
    detect_calls: Arc<AtomicUsize>,
    drop_count: Arc<AtomicUsize>,
    active_in_gpu: Arc<AtomicUsize>,
    max_concurrent: Arc<AtomicUsize>,
}

impl PoseDetectorFactory for MockDetectorFactory {
    fn create(
        &self,
        _session: &SessionRow,
        _opts: &AnalyzeOptions,
    ) -> Result<Box<dyn PoseDetector>, String> {
        self.create_calls.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(CountingDropDetector {
            frames: self.frames.clone(),
            idx: 0,
            detect_calls: self.detect_calls.clone(),
            drop_count: self.drop_count.clone(),
            active_in_gpu: self.active_in_gpu.clone(),
            max_concurrent: self.max_concurrent.clone(),
        }))
    }
}

struct DropAssertingCoachProvider {
    id: String,
    model: String,
    drop_count: Arc<AtomicUsize>,
    drops_seen_on_call: Arc<tokio::sync::Mutex<Vec<usize>>>,
    active_in_gpu: Arc<AtomicUsize>,
    max_concurrent: Arc<AtomicUsize>,
    delay: Duration,
    entered: Option<Arc<Notify>>,
}

#[async_trait]
impl CoachProvider for DropAssertingCoachProvider {
    fn id(&self) -> &str {
        &self.id
    }

    fn provider_type(&self) -> AiProviderType {
        AiProviderType::Ollama
    }

    fn supports_vision(&self) -> bool {
        true
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    async fn generate_corner(
        &self,
        req: &CornerCoachRequest,
        _temperature: f32,
    ) -> boxing_coach::Result<String> {
        let now = self.active_in_gpu.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_concurrent.fetch_max(now, Ordering::SeqCst);
        let seen = self.drop_count.load(Ordering::SeqCst);
        self.drops_seen_on_call.lock().await.push(seen);
        if let Some(notify) = &self.entered {
            notify.notify_waiters();
        }
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        self.active_in_gpu.fetch_sub(1, Ordering::SeqCst);
        Ok(valid_corner_json(req))
    }
}

struct MockCoachFactory {
    drop_count: Arc<AtomicUsize>,
    drops_seen_on_call: Arc<tokio::sync::Mutex<Vec<usize>>>,
    active_in_gpu: Arc<AtomicUsize>,
    max_concurrent: Arc<AtomicUsize>,
    delay: Duration,
    entered: Option<Arc<Notify>>,
}

#[async_trait]
impl CoachProviderFactory for MockCoachFactory {
    async fn create(
        &self,
        provider_id: Option<&str>,
        model_name: Option<&str>,
        _inference_params: Option<&Value>,
        _cloud_consent_granted: bool,
        _configs: &[AiProviderConfigRow],
        _secrets: &Arc<dyn SecretStore>,
        _custom_dory_llama_bin: Option<&Path>,
    ) -> Result<Option<Box<dyn CoachProvider>>, String> {
        Ok(Some(Box::new(DropAssertingCoachProvider {
            id: provider_id.unwrap_or("mock-coach").to_string(),
            model: model_name.unwrap_or("mock-model-v1").to_string(),
            drop_count: self.drop_count.clone(),
            drops_seen_on_call: self.drops_seen_on_call.clone(),
            active_in_gpu: self.active_in_gpu.clone(),
            max_concurrent: self.max_concurrent.clone(),
            delay: self.delay,
            entered: self.entered.clone(),
        })))
    }
}

struct MockMediaPipeline {
    frames: Vec<DecodedVideoFrame>,
    duration_ms: u64,
}

#[async_trait]
impl MediaPipeline for MockMediaPipeline {
    async fn probe(
        &self,
        _ffprobe_bin: &Path,
        _video_path: &Path,
    ) -> Result<VideoProbeInfo, String> {
        Ok(VideoProbeInfo {
            duration_ms: self.duration_ms,
            fps: 10.0,
            is_vfr: false,
            width: 1000,
            height: 800,
            video_codec: "h264".to_string(),
            audio_codec: Some("aac".to_string()),
            creation_time_iso: None,
            needs_proxy: false,
        })
    }

    async fn transcode_proxy(
        &self,
        _ffmpeg_bin: &Path,
        _input: &Path,
        _output: &Path,
    ) -> Result<(), String> {
        Ok(())
    }

    async fn extract_audio_pcm(
        &self,
        _ffmpeg_bin: &Path,
        _video_path: &Path,
    ) -> Result<Vec<f32>, String> {
        Ok(vec![0.0; 16_000])
    }

    async fn stream_frames(
        &self,
        _ffmpeg_bin: &Path,
        _ffprobe_bin: &Path,
        _video_path: &Path,
        _sample_fps: f32,
        cancel_token: tokio_util::sync::CancellationToken,
        tx: tokio::sync::mpsc::Sender<DecodedVideoFrame>,
    ) -> Result<(), String> {
        for frame in &self.frames {
            if cancel_token.is_cancelled() {
                break;
            }
            if tx.send(frame.clone()).await.is_err() {
                break;
            }
        }
        Ok(())
    }

    async fn decode_single_frame(
        &self,
        _ffmpeg_bin: &Path,
        _ffprobe_bin: &Path,
        _video_path: &Path,
        pts_ms: u64,
    ) -> Result<Option<DecodedVideoFrame>, String> {
        Ok(self
            .frames
            .iter()
            .min_by_key(|f| f.pts_ms.abs_diff(pts_ms))
            .cloned())
    }
}

async fn setup_scheduler_app(
    delay: Duration,
    entered: Option<Arc<Notify>>,
) -> (
    axum::Router,
    AppState,
    TempDir,
    Arc<AtomicUsize>,
    Arc<AtomicUsize>,
    Arc<AtomicUsize>,
    Arc<tokio::sync::Mutex<Vec<usize>>>,
    Arc<AtomicUsize>,
) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = StorageRepo::open_sqlite(Path::new(":memory:"))
        .await
        .expect("open sqlite");
    let secrets: Arc<dyn SecretStore> = Arc::new(MemorySecretStore::new());
    let catalog = Arc::new(
        RoleModelCatalog::from_json_str(include_str!("../../../catalog/role_models.seed.json"))
            .expect("catalog"),
    );

    let create_calls = Arc::new(AtomicUsize::new(0));
    let detect_calls = Arc::new(AtomicUsize::new(0));
    let drop_count = Arc::new(AtomicUsize::new(0));
    let active_in_gpu = Arc::new(AtomicUsize::new(0));
    let max_concurrent = Arc::new(AtomicUsize::new(0));
    let drops_seen = Arc::new(tokio::sync::Mutex::new(Vec::new()));

    let scheduler = JobScheduler::new(
        repo.clone(),
        secrets.clone(),
        tmp.path().to_path_buf(),
        catalog.clone(),
    )
    .with_detector_factory(Arc::new(MockDetectorFactory {
        frames: build_synthetic_detections(24),
        create_calls: create_calls.clone(),
        detect_calls: detect_calls.clone(),
        drop_count: drop_count.clone(),
        active_in_gpu: active_in_gpu.clone(),
        max_concurrent: max_concurrent.clone(),
    }))
    .with_coach_factory(Arc::new(MockCoachFactory {
        drop_count: drop_count.clone(),
        drops_seen_on_call: drops_seen.clone(),
        active_in_gpu: active_in_gpu.clone(),
        max_concurrent: max_concurrent.clone(),
        delay,
        entered,
    }))
    .with_media_pipeline(Arc::new(MockMediaPipeline {
        frames: build_synthetic_video_frames(24),
        duration_ms: 2_400,
    }));

    let state = AppState::new(repo, secrets, tmp.path().to_path_buf(), catalog)
        .with_scheduler(scheduler);
    let router = build_router(state.clone());
    (
        router,
        state,
        tmp,
        create_calls,
        detect_calls,
        drop_count,
        drops_seen,
        max_concurrent,
    )
}

async fn json_body(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.expect("body").to_bytes();
    serde_json::from_slice(&bytes).expect("valid json")
}

async fn create_dummy_session(state: &AppState, tmp: &TempDir, id: &str) -> SessionRow {
    let video_path = tmp.path().join("videos").join(format!("{id}.mp4"));
    tokio::fs::create_dir_all(video_path.parent().unwrap())
        .await
        .expect("mkdir videos");
    tokio::fs::write(&video_path, b"fake-mp4").await.expect("write video");

    state
        .repo
        .create_session(&NewSession {
            id: id.to_string(),
            video_path: video_path.to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-28".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 2_400,
            fps: 10.0,
            width: 1000,
            height: 800,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: Some("홍프로".to_string()),
            blue_display_name: Some("청프로".to_string()),
            primary_corner: Some(Corner::Red),
            ring_preset_id: None,
            calibration_json: Some(serde_json::to_string(&sample_calibration()).unwrap()),
            pose_cache_path: None,
            pose_model_id: None,
            status: "registered".to_string(),
        })
        .await
        .expect("create session")
}

#[tokio::test]
async fn scheduler_enforces_drop_before_llm_and_streams_ws_stages() {
    let (router, state, tmp, create_calls, detect_calls, drop_count, drops_seen, max_concurrent) =
        setup_scheduler_app(Duration::ZERO, None).await;
    let session = create_dummy_session(&state, &tmp, "sess-ws-1").await;

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let server_router = router.clone();
    let server = tokio::spawn(async move {
        axum::serve(listener, server_router).await.expect("serve");
    });

    let ws_url = format!("ws://{addr}/api/ws/jobs?session_id={}", session.id);
    let (mut ws, _) = connect_async(&ws_url).await.expect("ws connect");

    // Send real HTTP POST /api/sessions/{id}/analyze over TCP to exercise full router + extractor + WS path.
    let req_body = json!({ "provider_id": "mock-coach" }).to_string();
    let http_req = format!(
        "POST /api/sessions/{}/analyze HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req_body}",
        session.id,
        req_body.len()
    );
    let mut stream = TcpStream::connect(addr).await.expect("tcp connect");
    stream.write_all(http_req.as_bytes()).await.expect("write http");
    let mut raw_resp = String::new();
    stream.read_to_string(&mut raw_resp).await.expect("read http");
    assert!(
        raw_resp.starts_with("HTTP/1.1 202 Accepted"),
        "expected 202 Accepted, got: {raw_resp}"
    );
    let (_, resp_body) = raw_resp.split_once("\r\n\r\n").expect("http body");
    let enqueued: Value = serde_json::from_str(resp_body).expect("parse 202 JSON");
    let job_id = enqueued["job_id"].as_str().expect("job_id").to_string();
    assert_eq!(enqueued["stage"], "Queued");

    // Verify 404 error envelope for missing session and missing .bpose recoach.
    let missing_analyze = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/no-such-session/analyze")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_analyze.status(), StatusCode::NOT_FOUND);
    let missing_err = json_body(missing_analyze).await;
    assert_eq!(missing_err["code"], "SESSION_NOT_FOUND");

    let missing_bpose = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/api/sessions/{}/recoach", session.id))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_bpose.status(), StatusCode::NOT_FOUND);
    assert_eq!(json_body(missing_bpose).await["code"], "POSE_CACHE_MISSING");

    let mut events = Vec::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let msg = tokio::time::timeout_at(deadline, ws.next())
            .await
            .expect("ws timeout")
            .expect("ws stream open")
            .expect("ws frame ok");
        if let Message::Text(text) = msg {
            let ev: JobEvent = serde_json::from_str(&text).expect("parse JobEvent");
            if ev.job_id == job_id {
                let done = matches!(
                    ev.stage,
                    JobStage::Completed | JobStage::Failed | JobStage::Cancelled
                );
                events.push(ev);
                if done {
                    break;
                }
            }
        }
    }

    let stages: Vec<JobStage> = events.iter().map(|e| e.stage).collect();
    assert_eq!(
        stages,
        vec![
            JobStage::Queued,
            JobStage::ExtractingAudio,
            JobStage::DetectingRounds,
            JobStage::TrackingPose,
            JobStage::ComputingMetrics,
            JobStage::ExtractingKeyframes,
            JobStage::GeneratingCoach,
            JobStage::Completed,
        ],
        "unexpected stage order: {events:?}"
    );

    // Crucial VRAM invariant: PoseDetector MUST be dropped before CoachProvider::generate_corner runs.
    assert_eq!(create_calls.load(Ordering::SeqCst), 1);
    assert!(detect_calls.load(Ordering::SeqCst) > 0);
    assert_eq!(drop_count.load(Ordering::SeqCst), 1);
    let seen = drops_seen.lock().await;
    assert_eq!(seen.len(), 2, "expected 2-pass [Red, Blue] coach calls");
    assert!(
        seen.iter().all(|&count| count >= 1),
        "detector was not dropped before LLM call: {seen:?}"
    );
    assert_eq!(max_concurrent.load(Ordering::SeqCst), 1);

    let updated = state.repo.get_session("sess-ws-1").await.unwrap().unwrap();
    assert_eq!(updated.status, "completed");
    assert!(updated.pose_cache_path.is_some());
    assert!(Path::new(updated.pose_cache_path.as_deref().unwrap()).is_file());
    assert!(!state.repo.list_round_metrics("sess-ws-1").await.unwrap().is_empty());
    let report = state
        .repo
        .get_active_coaching_report("sess-ws-1")
        .await
        .unwrap()
        .expect("active report saved");
    assert_eq!(report.provider_id, "mock-coach");

    server.abort();
}

#[tokio::test]
async fn mission_auto_grading_follows_named_boxer_across_corner_swap() {
    assert_eq!(
        evaluate_mission(MissionOperator::Lte, 18.0, 30.0, 16.0),
        "achieved"
    );
    assert_eq!(
        evaluate_mission(MissionOperator::Lte, 18.0, 30.0, 22.0),
        "partial"
    );
    assert_eq!(
        evaluate_mission(MissionOperator::Lte, 18.0, 30.0, 31.0),
        "missed"
    );
    assert_eq!(
        evaluate_mission(MissionOperator::Gte, 60.0, 45.0, 62.0),
        "achieved"
    );
    assert_eq!(
        evaluate_mission(MissionOperator::Gte, 60.0, 45.0, 52.0),
        "partial"
    );
    assert_eq!(
        evaluate_mission(MissionOperator::Gte, 60.0, 45.0, 44.0),
        "missed"
    );
    assert_eq!(
        evaluate_mission(MissionOperator::Lte, 18.0, 30.0, f32::NAN),
        "missed"
    );

    let repo = StorageRepo::open_sqlite(Path::new(":memory:"))
        .await
        .expect("open sqlite");

    repo.upsert_boxer_profile(&NewBoxerProfile {
        id: "kim".to_string(),
        name: "김복서".to_string(),
        stance: "orthodox".to_string(),
        weight_class: Some("웰터급".to_string()),
        notes: None,
        is_anonymous: false,
    })
    .await
    .expect("upsert kim");

    let make_session = |id: &str, date: &str, red: Option<&str>, blue: Option<&str>| NewSession {
        id: id.to_string(),
        video_path: format!("/tmp/{id}.mp4"),
        proxy_path: None,
        video_hash: None,
        recorded_date: date.to_string(),
        date_source: DateSource::Manual,
        duration_ms: 180_000,
        fps: 30.0,
        width: 1920,
        height: 1080,
        red_profile_id: red.map(str::to_string),
        blue_profile_id: blue.map(str::to_string),
        red_display_name: None,
        blue_display_name: None,
        primary_corner: Some(Corner::Red),
        ring_preset_id: None,
        calibration_json: None,
        pose_cache_path: None,
        pose_model_id: None,
        status: "completed".to_string(),
    };

    // Session 1: 김복서 in RED corner receives guard_drop_rate <= 18.0 (baseline 30.0).
    repo.create_session(&make_session("s1", "2026-12-01", Some("kim"), None))
        .await
        .unwrap();

    for (mission_id, eval_session_id, eval_date, blue_drops, expected_status, expected_val) in [
        ("m-achieved", "s2-achieved", "2026-12-02", 16, "achieved", 16.0_f32),
        ("m-partial", "s2-partial", "2026-12-03", 22, "partial", 22.0_f32),
        ("m-missed", "s2-missed", "2026-12-04", 31, "missed", 31.0_f32),
    ] {
        repo.insert_missions(&[NewMission {
            id: mission_id.to_string(),
            session_id: "s1".to_string(),
            profile_id: "kim".to_string(),
            corner: Corner::Red,
            title: "가드 드롭률 줄이기".to_string(),
            metric_key: "guard_drop_rate".to_string(),
            operator: MissionOperator::Lte,
            target_value: 18.0,
            baseline_value: 30.0,
        }])
        .await
        .unwrap();

        // Session 2: 김복서 switches to BLUE corner!
        repo.create_session(&make_session(eval_session_id, eval_date, None, Some("kim")))
            .await
            .unwrap();
        let round_id = format!("{eval_session_id}-r1");
        let round = RoundSegment {
            id: round_id.clone(),
            round_number: 1,
            label: "1라운드".to_string(),
            start_ms: 0,
            end_ms: 180_000,
            is_partial: false,
            detect_source: "manual".to_string(),
            confidence: 1.0,
            corner_swapped: false,
        };
        let red_m = sample_round_metrics(&round_id, Corner::Red, 100, 50);
        let blue_m = sample_round_metrics(&round_id, Corner::Blue, 100, blue_drops);
        repo.replace_rounds_and_metrics_and_events(eval_session_id, &[round], &[red_m, blue_m], &[])
            .await
            .unwrap();

        let graded = grade_previous_missions_for_session(&repo, eval_session_id)
            .await
            .expect("grade missions");
        assert_eq!(graded, 1);

        let status: (String, Option<String>, Option<f64>) = sqlx::query_as(
            "SELECT status, eval_session_id, eval_value FROM training_missions WHERE id = ?",
        )
        .bind(mission_id)
        .fetch_one(repo.pool())
        .await
        .unwrap();
        assert_eq!(status.0, expected_status);
        assert_eq!(status.1.as_deref(), Some(eval_session_id));
        assert!((status.2.unwrap() as f32 - expected_val).abs() < 1e-3);
    }

    // Anonymous profile (홍프로, is_anonymous = 1) MUST NOT be graded across sessions.
    repo.create_session(&make_session(
        "anon-s1",
        "2026-12-05",
        Some(DEFAULT_RED_PROFILE_ID),
        None,
    ))
    .await
    .unwrap();
    repo.insert_missions(&[NewMission {
        id: "m-anon".to_string(),
        session_id: "anon-s1".to_string(),
        profile_id: DEFAULT_RED_PROFILE_ID.to_string(),
        corner: Corner::Red,
        title: "익명 테스트 미션".to_string(),
        metric_key: "guard_drop_rate".to_string(),
        operator: MissionOperator::Lte,
        target_value: 18.0,
        baseline_value: 30.0,
    }])
    .await
    .unwrap();

    repo.create_session(&make_session(
        "anon-s2",
        "2026-12-06",
        Some(DEFAULT_RED_PROFILE_ID),
        None,
    ))
    .await
    .unwrap();
    let anon_round = RoundSegment {
        id: "anon-s2-r1".to_string(),
        round_number: 1,
        label: "1라운드".to_string(),
        start_ms: 0,
        end_ms: 180_000,
        is_partial: false,
        detect_source: "manual".to_string(),
        confidence: 1.0,
        corner_swapped: false,
    };
    repo.replace_rounds_and_metrics_and_events(
        "anon-s2",
        &[anon_round],
        &[sample_round_metrics("anon-s2-r1", Corner::Red, 100, 10)],
        &[],
    )
    .await
    .unwrap();

    let anon_graded = grade_previous_missions_for_session(&repo, "anon-s2")
        .await
        .expect("anon grade");
    assert_eq!(anon_graded, 0);

    let anon_status: String =
        sqlx::query_scalar("SELECT status FROM training_missions WHERE id = 'm-anon'")
            .fetch_one(repo.pool())
            .await
            .unwrap();
    assert_eq!(anon_status, "pending");
}

#[tokio::test]
async fn recoach_reuses_bpose_without_running_pose_detector() {
    let (router, state, tmp, create_calls, detect_calls, _drop_count, _drops_seen, _max_conc) =
        setup_scheduler_app(Duration::ZERO, None).await;
    let session = create_dummy_session(&state, &tmp, "sess-recoach-1").await;

    let calib = sample_calibration();
    let rounds = vec![RoundSegment {
        id: "round-1".to_string(),
        round_number: 1,
        label: "1라운드".to_string(),
        start_ms: 0,
        end_ms: 2_400,
        is_partial: false,
        detect_source: "manual".to_string(),
        confidence: 1.0,
        corner_swapped: false,
    }];
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0;
    let pose_frames: Vec<PoseFrame> = (0..24u32)
        .map(|i| {
            let red_ext = if i % 6 == 2 { 155.0 } else { 12.0 };
            let blue_ext = if i % 6 == 4 { 155.0 } else { 12.0 };
            PoseFrame {
                pts_ms: u64::from(i) * 100,
                frame_idx: i,
                persons: vec![
                    make_boxer(
                        Some(Corner::Red),
                        1,
                        250.0,
                        foot_y,
                        (275.0 + red_ext, sh_y),
                        (235.0, sh_y - 25.0),
                    ),
                    make_boxer(
                        Some(Corner::Blue),
                        2,
                        750.0,
                        foot_y,
                        (725.0 - blue_ext, sh_y),
                        (765.0, sh_y - 25.0),
                    ),
                ],
            }
        })
        .collect();

    let poses_dir = tmp.path().join("poses");
    tokio::fs::create_dir_all(&poses_dir).await.unwrap();
    let bpose_path = poses_dir.join("sess-recoach-1.bpose");
    write_bpose(
        &bpose_path,
        &BposeFile {
            header: BposeHeader {
                version: BPOSE_VERSION,
                fps: 10.0,
                width: 1000,
                height: 800,
                model_id: "cached-pose".to_string(),
                frame_count: pose_frames.len() as u32,
                ring_json: serde_json::to_string(&calib).unwrap(),
            },
            frames: pose_frames.clone(),
        },
    )
    .expect("write bpose");

    sqlx::query("UPDATE sparring_sessions SET pose_cache_path = ? WHERE id = ?")
        .bind(bpose_path.to_string_lossy().to_string())
        .bind(&session.id)
        .execute(state.repo.pool())
        .await
        .unwrap();

    let metrics = compute_session_metrics(&pose_frames, &rounds, Some(&calib));
    state
        .repo
        .replace_rounds_and_metrics_and_events(
            &session.id,
            &rounds,
            &metrics.round_metrics,
            &metrics.key_events,
        )
        .await
        .unwrap();

    let dummy_corner = |corner: Corner| CornerCoachingReport {
        corner,
        summary_ko: "초기 요약".to_string(),
        offense_review_ko: "초기 공격".to_string(),
        defense_review_ko: "초기 방어".to_string(),
        strengths: Vec::new(),
        weaknesses: Vec::new(),
        drills: vec![DrillPrescription {
            category: "방어".to_string(),
            name_ko: "기본 드릴".to_string(),
            sets_rounds: "3라운드".to_string(),
            focus_ko: "가드".to_string(),
        }],
        missions: vec![MissionSpec {
            title_ko: "미션".to_string(),
            metric_key: "guard_drop_rate".to_string(),
            operator: MissionOperator::Lte,
            target_value: 15.0,
            baseline_value: 25.0,
        }],
        role_model_ids: Vec::new(),
        tactical_plan: None,
        round_notes: Vec::new(),
    };
    state
        .repo
        .insert_coaching_report(&NewCoachingReport {
            id: "old-report".to_string(),
            session_id: session.id.clone(),
            provider_id: "old-provider".to_string(),
            model_name: "old-model".to_string(),
            inference_params_json: "{}".to_string(),
            raw_think_excerpt: None,
            report: CoachingReportV1 {
                schema_version: 1,
                red: dummy_corner(Corner::Red),
                blue: dummy_corner(Corner::Blue),
            },
            language_check_passed: true,
            is_active: true,
        })
        .await
        .unwrap();

    let mut rx = state.scheduler.subscribe();
    let resp = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/api/sessions/{}/recoach", session.id))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "provider_id": "new-coach",
                        "model_name": "gemma4:12b",
                        "inference_params": { "temperature": 0.2 }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::ACCEPTED);
    let body = json_body(resp).await;
    let job_id = body["job_id"].as_str().unwrap().to_string();

    let mut seen_stages = Vec::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("recoach timeout")
            .expect("recv ok");
        if ev.job_id == job_id {
            assert!(
                !matches!(
                    ev.stage,
                    JobStage::ExtractingAudio
                        | JobStage::DetectingRounds
                        | JobStage::TrackingPose
                        | JobStage::ComputingMetrics
                        | JobStage::ExtractingKeyframes
                ),
                "recoach must skip stage {:?}",
                ev.stage
            );
            let done = ev.stage == JobStage::Completed;
            seen_stages.push(ev.stage);
            if done {
                break;
            }
        }
    }
    assert_eq!(
        seen_stages,
        vec![
            JobStage::Queued,
            JobStage::GeneratingCoach,
            JobStage::Completed,
        ]
    );

    assert_eq!(create_calls.load(Ordering::SeqCst), 0);
    assert_eq!(detect_calls.load(Ordering::SeqCst), 0);

    let reports = state.repo.list_coaching_reports(&session.id).await.unwrap();
    assert_eq!(reports.len(), 2);
    let active = state
        .repo
        .get_active_coaching_report(&session.id)
        .await
        .unwrap()
        .expect("new active report");
    assert_eq!(active.provider_id, "new-coach");
    assert_eq!(active.model_name, "gemma4:12b");
    let old = reports.iter().find(|r| r.id == "old-report").unwrap();
    assert!(!old.is_active);
}

#[tokio::test]
async fn cancel_job_and_sequential_gpu_lock() {
    let entered = Arc::new(Notify::new());
    let (router, state, tmp, _create, _detect, _drop, _drops_seen, max_concurrent) =
        setup_scheduler_app(Duration::from_millis(300), Some(entered.clone())).await;
    create_dummy_session(&state, &tmp, "s-cancel-1").await;
    create_dummy_session(&state, &tmp, "s-cancel-2").await;

    let mut rx = state.scheduler.subscribe();

    let resp1 = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/s-cancel-1/analyze")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp1.status(), StatusCode::ACCEPTED);
    let job1 = json_body(resp1).await["job_id"].as_str().unwrap().to_string();

    let resp2 = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/s-cancel-2/analyze")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::ACCEPTED);
    let job2 = json_body(resp2).await["job_id"].as_str().unwrap().to_string();

    // Wait until job 1 enters GeneratingCoach so job 2 is queued on the Semaphore(1).
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("job1 entered coach");

    let cancel_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/api/jobs/{job2}/cancel"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cancel_resp.status(), StatusCode::OK);
    assert_eq!(json_body(cancel_resp).await["cancelled"], true);

    let cancel_dup = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/api/jobs/{job2}/cancel"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cancel_dup.status(), StatusCode::OK);
    assert_eq!(json_body(cancel_dup).await["cancelled"], false);

    let cancel_missing = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/jobs/nonexistent/cancel")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cancel_missing.status(), StatusCode::NOT_FOUND);

    let mut saw_job1_done = false;
    let mut saw_job2_cancelled = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !(saw_job1_done && saw_job2_cancelled) {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("cancel events timeout")
            .expect("recv ok");
        if ev.job_id == job1 && ev.stage == JobStage::Completed {
            saw_job1_done = true;
        }
        if ev.job_id == job2 && ev.stage == JobStage::Cancelled {
            saw_job2_cancelled = true;
        }
    }

    assert_eq!(max_concurrent.load(Ordering::SeqCst), 1);
    assert_eq!(
        state.repo.get_session("s-cancel-1").await.unwrap().unwrap().status,
        "completed"
    );
    assert_eq!(
        state.repo.get_session("s-cancel-2").await.unwrap().unwrap().status,
        "cancelled"
    );
}

#[tokio::test]
async fn multiple_sessions_analyze_sequentially_with_scoped_round_ids_and_named_missions() {
    let (router, state, tmp, _create, _detect, _drop, _drops_seen, max_concurrent) =
        setup_scheduler_app(Duration::from_millis(50), None).await;

    state
        .repo
        .upsert_boxer_profile(&NewBoxerProfile {
            id: "kim".to_string(),
            name: "김복서".to_string(),
            stance: "orthodox".to_string(),
            weight_class: Some("웰터급".to_string()),
            notes: None,
            is_anonymous: false,
        })
        .await
        .expect("upsert kim");

    let video_dir = tmp.path().join("videos");
    tokio::fs::create_dir_all(&video_dir).await.unwrap();
    let v1 = video_dir.join("multi-1.mp4");
    let v2 = video_dir.join("multi-2.mp4");
    tokio::fs::write(&v1, b"fake-mp4-1").await.unwrap();
    tokio::fs::write(&v2, b"fake-mp4-2").await.unwrap();

    // Session 1: named profile in Red, anonymous default in Blue.
    state
        .repo
        .create_session(&NewSession {
            id: "multi-1".to_string(),
            video_path: v1.to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-10".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 2_400,
            fps: 10.0,
            width: 1000,
            height: 800,
            red_profile_id: Some("kim".to_string()),
            blue_profile_id: Some(DEFAULT_RED_PROFILE_ID.to_string()),
            red_display_name: Some("김복서".to_string()),
            blue_display_name: Some("청프로".to_string()),
            primary_corner: Some(Corner::Red),
            ring_preset_id: None,
            calibration_json: Some(serde_json::to_string(&sample_calibration()).unwrap()),
            pose_cache_path: None,
            pose_model_id: None,
            status: "registered".to_string(),
        })
        .await
        .unwrap();

    // Session 2: anonymous profiles only.
    create_dummy_session(&state, &tmp, "multi-2").await;

    let mut rx = state.scheduler.subscribe();
    let r1 = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/multi-1/analyze")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::ACCEPTED);
    let job1 = json_body(r1).await["job_id"].as_str().unwrap().to_string();

    let r2 = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/multi-2/analyze")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::ACCEPTED);
    let job2 = json_body(r2).await["job_id"].as_str().unwrap().to_string();

    let mut done1 = false;
    let mut done2 = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !(done1 && done2) {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("multi analyze timeout")
            .expect("recv ok");
        assert_ne!(ev.stage, JobStage::Failed, "unexpected failure: {ev:?}");
        if ev.job_id == job1 && ev.stage == JobStage::Completed {
            done1 = true;
        }
        if ev.job_id == job2 && ev.stage == JobStage::Completed {
            done2 = true;
        }
    }

    assert_eq!(max_concurrent.load(Ordering::SeqCst), 1);
    let rounds1 = state.repo.list_rounds("multi-1").await.unwrap();
    let rounds2 = state.repo.list_rounds("multi-2").await.unwrap();
    assert_eq!(rounds1.len(), 1);
    assert_eq!(rounds2.len(), 1);
    assert_ne!(rounds1[0].id, rounds2[0].id);
    assert!(rounds1[0].id.starts_with("multi-1-round-"));
    assert!(rounds2[0].id.starts_with("multi-2-round-"));

    let m1_profiles: Vec<String> =
        sqlx::query_scalar("SELECT profile_id FROM training_missions WHERE session_id = 'multi-1'")
            .fetch_all(state.repo.pool())
            .await
            .unwrap();
    assert_eq!(m1_profiles, vec!["kim".to_string()]);

    let m2_count: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM training_missions WHERE session_id = 'multi-2'")
            .fetch_one(state.repo.pool())
            .await
            .unwrap();
    assert_eq!(m2_count, 0);
}

#[tokio::test]
async fn cancel_inflight_job_and_recoach_does_not_clobber_completed_status() {
    let entered = Arc::new(Notify::new());
    let (router, state, tmp, _create, _detect, _drop, _drops_seen, _max_conc) =
        setup_scheduler_app(Duration::from_secs(5), Some(entered.clone())).await;
    create_dummy_session(&state, &tmp, "inflight-1").await;

    let mut rx = state.scheduler.subscribe();
    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/inflight-1/analyze")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::ACCEPTED);
    let job_id = json_body(resp).await["job_id"].as_str().unwrap().to_string();

    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("entered GeneratingCoach");

    let cancel_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/api/jobs/{job_id}/cancel"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cancel_resp.status(), StatusCode::OK);
    assert_eq!(json_body(cancel_resp).await["cancelled"], true);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("inflight cancel timeout")
            .expect("recv ok");
        if ev.job_id == job_id && ev.stage == JobStage::Cancelled {
            break;
        }
    }

    assert_eq!(
        state
            .repo
            .get_session("inflight-1")
            .await
            .unwrap()
            .unwrap()
            .status,
        "cancelled"
    );
    assert!(
        state
            .repo
            .get_active_coaching_report("inflight-1")
            .await
            .unwrap()
            .is_none(),
        "cancelled in-flight job must not persist coaching report"
    );

    // Mark session as completed and verify cancelling an in-flight recoach preserves "completed".
    sqlx::query("UPDATE sparring_sessions SET status = 'completed' WHERE id = 'inflight-1'")
        .execute(state.repo.pool())
        .await
        .unwrap();
    let rec_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/inflight-1/recoach")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rec_resp.status(), StatusCode::ACCEPTED);
    let rec_job_id = json_body(rec_resp).await["job_id"]
        .as_str()
        .unwrap()
        .to_string();

    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("recoach entered GeneratingCoach");

    let rec_cancel = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/api/jobs/{rec_job_id}/cancel"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rec_cancel.status(), StatusCode::OK);
    assert_eq!(json_body(rec_cancel).await["cancelled"], true);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("recoach cancel timeout")
            .expect("recv ok");
        if ev.job_id == rec_job_id && ev.stage == JobStage::Cancelled {
            break;
        }
    }

    assert_eq!(
        state
            .repo
            .get_session("inflight-1")
            .await
            .unwrap()
            .unwrap()
            .status,
        "completed",
        "cancelled recoach must not clobber completed session status"
    );
}

#[tokio::test]
async fn analyze_and_recoach_accept_empty_post_body_and_reject_bad_json() {
    let (router, state, tmp, _create, _detect, _drop, _drops_seen, _max_conc) =
        setup_scheduler_app(Duration::ZERO, None).await;
    create_dummy_session(&state, &tmp, "empty-body-1").await;

    let bad_json = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/empty-body-1/analyze")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{not-json"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_json.status(), StatusCode::BAD_REQUEST);
    assert_eq!(json_body(bad_json).await["code"], "INVALID_JSON");

    let bad_ct = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/empty-body-1/recoach")
                .header(header::CONTENT_TYPE, "text/plain")
                .body(Body::from("hello"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_ct.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(json_body(bad_ct).await["code"], "UNSUPPORTED_MEDIA_TYPE");

    let mut rx = state.scheduler.subscribe();
    let empty_analyze = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/empty-body-1/analyze")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(empty_analyze.status(), StatusCode::ACCEPTED);
    let job_id = json_body(empty_analyze).await["job_id"]
        .as_str()
        .unwrap()
        .to_string();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("empty analyze timeout")
            .expect("recv ok");
        if ev.job_id == job_id && ev.stage == JobStage::Completed {
            break;
        }
    }

    let empty_recoach = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/sessions/empty-body-1/recoach")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(empty_recoach.status(), StatusCode::ACCEPTED);
}

#[tokio::test]
async fn recoach_persists_recomputed_metrics_and_events_when_round_metrics_empty() {
    let (router, state, tmp, _create, _detect, _drop, _drops_seen, _max_conc) =
        setup_scheduler_app(Duration::ZERO, None).await;
    let session = create_dummy_session(&state, &tmp, "recoach-persist-1").await;

    let frames: Vec<PoseFrame> = build_synthetic_detections(24)
        .into_iter()
        .enumerate()
        .map(|(i, mut persons)| {
            persons[0].corner = Some(Corner::Red);
            persons[1].corner = Some(Corner::Blue);
            PoseFrame {
                frame_idx: i as u32,
                pts_ms: (i as u64) * 100,
                persons,
            }
        })
        .collect();
    let calib = sample_calibration();
    let poses_dir = tmp.path().join("poses");
    tokio::fs::create_dir_all(&poses_dir).await.unwrap();
    let bpose_path = poses_dir.join("recoach-persist-1.bpose");
    write_bpose(
        &bpose_path,
        &BposeFile {
            header: BposeHeader {
                version: BPOSE_VERSION,
                fps: 10.0,
                width: 1000,
                height: 800,
                model_id: "mock".to_string(),
                frame_count: frames.len() as u32,
                ring_json: serde_json::to_string(&calib).unwrap(),
            },
            frames,
        },
    )
    .unwrap();

    sqlx::query("UPDATE sparring_sessions SET pose_cache_path = ?, status = 'completed' WHERE id = ?")
        .bind(bpose_path.to_string_lossy().to_string())
        .bind(&session.id)
        .execute(state.repo.pool())
        .await
        .unwrap();

    let round = RoundSegment {
        id: "rp-r1".to_string(),
        round_number: 1,
        label: "1R".to_string(),
        start_ms: 0,
        end_ms: 2_400,
        is_partial: false,
        detect_source: "manual".to_string(),
        confidence: 1.0,
        corner_swapped: false,
    };
    // Insert round WITHOUT round_metrics or key_events in SQLite.
    state
        .repo
        .replace_rounds_and_metrics_and_events(&session.id, &[round], &[], &[])
        .await
        .unwrap();
    assert!(state.repo.list_round_metrics(&session.id).await.unwrap().is_empty());

    let mut rx = state.scheduler.subscribe();
    let resp = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/api/sessions/{}/recoach", session.id))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "provider_id": "rule" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::ACCEPTED);
    let job_id = json_body(resp).await["job_id"].as_str().unwrap().to_string();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("recoach timeout")
            .expect("recv ok");
        if ev.job_id == job_id && matches!(ev.stage, JobStage::Completed | JobStage::Failed) {
            assert_eq!(ev.stage, JobStage::Completed, "recoach failed: {}", ev.message);
            break;
        }
    }

    let persisted_metrics = state.repo.list_round_metrics(&session.id).await.unwrap();
    assert!(!persisted_metrics.is_empty(), "recoach must persist recomputed round_metrics");
    let persisted_events: std::collections::HashSet<String> = state
        .repo
        .list_key_events(&session.id)
        .await
        .unwrap()
        .into_iter()
        .map(|e| e.id)
        .collect();
    let active_report = state
        .repo
        .get_active_coaching_report(&session.id)
        .await
        .unwrap()
        .expect("active coaching report must exist");
    for point in active_report
        .report
        .red
        .strengths
        .iter()
        .chain(active_report.report.red.weaknesses.iter())
        .chain(active_report.report.blue.strengths.iter())
        .chain(active_report.report.blue.weaknesses.iter())
    {
        for eid in &point.event_ids {
            assert!(
                persisted_events.contains(eid),
                "coaching report cites dangling event_id '{eid}'"
            );
        }
    }
}

#[tokio::test]
async fn reanalyzing_same_session_replaces_pending_missions_without_duplicates() {
    let (router, state, tmp, _create, _detect, _drop, _drops_seen, _max_conc) =
        setup_scheduler_app(Duration::ZERO, None).await;

    state
        .repo
        .upsert_boxer_profile(&NewBoxerProfile {
            id: "dedup-boxer".to_string(),
            name: "중복검증".to_string(),
            stance: "orthodox".to_string(),
            weight_class: None,
            notes: None,
            is_anonymous: false,
        })
        .await
        .unwrap();

    let video_dir = tmp.path().join("videos");
    tokio::fs::create_dir_all(&video_dir).await.unwrap();
    let vpath = video_dir.join("dedup-1.mp4");
    tokio::fs::write(&vpath, b"fake-mp4").await.unwrap();

    state
        .repo
        .create_session(&NewSession {
            id: "dedup-1".to_string(),
            video_path: vpath.to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-28".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 2_400,
            fps: 10.0,
            width: 1000,
            height: 800,
            red_profile_id: Some("dedup-boxer".to_string()),
            blue_profile_id: None,
            red_display_name: Some("중복검증".to_string()),
            blue_display_name: Some("상대".to_string()),
            primary_corner: Some(Corner::Red),
            ring_preset_id: None,
            calibration_json: Some(serde_json::to_string(&sample_calibration()).unwrap()),
            pose_cache_path: None,
            pose_model_id: None,
            status: "registered".to_string(),
        })
        .await
        .unwrap();

    let mut rx = state.scheduler.subscribe();
    let mut expected_pending = 0i64;
    for attempt in 1..=3 {
        let resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/sessions/dedup-1/analyze")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({ "provider_id": "mock-coach" }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::ACCEPTED);
        let job_id = json_body(resp).await["job_id"].as_str().unwrap().to_string();

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let ev = tokio::time::timeout_at(deadline, rx.recv())
                .await
                .expect("analyze timeout")
                .expect("recv ok");
            if ev.job_id == job_id && matches!(ev.stage, JobStage::Completed | JobStage::Failed) {
                assert_eq!(ev.stage, JobStage::Completed, "attempt {attempt} failed: {}", ev.message);
                break;
            }
        }

        if attempt == 1 {
            expected_pending = sqlx::query_scalar(
                "SELECT COUNT(*) FROM training_missions WHERE session_id = 'dedup-1' AND status = 'pending'",
            )
            .fetch_one(state.repo.pool())
            .await
            .unwrap();
            assert!(expected_pending > 0, "expected at least 1 mission from first analyze");
            // Mark one mission as already achieved before re-analyzing to ensure non-pending rows stay intact.
            sqlx::query(
                "UPDATE training_missions SET status = 'achieved' WHERE id = (SELECT id FROM training_missions WHERE session_id = 'dedup-1' LIMIT 1)",
            )
            .execute(state.repo.pool())
            .await
            .unwrap();
        }
    }

    let pending_count: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM training_missions WHERE session_id = 'dedup-1' AND status = 'pending'",
    )
    .fetch_one(state.repo.pool())
    .await
    .unwrap();
    let achieved_count: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM training_missions WHERE session_id = 'dedup-1' AND status = 'achieved'",
    )
    .fetch_one(state.repo.pool())
    .await
    .unwrap();

    assert_eq!(
        pending_count, expected_pending,
        "re-analyzing must replace prior pending missions without duplicating"
    );
    assert_eq!(achieved_count, 1, "already-evaluated missions must not be deleted");
}

struct CustomProbeMediaPipeline {
    frames: Vec<DecodedVideoFrame>,
    duration_ms: u64,
    probe_width: u32,
    probe_height: u32,
    pcm: Vec<f32>,
}

#[async_trait]
impl MediaPipeline for CustomProbeMediaPipeline {
    async fn probe(
        &self,
        _ffprobe_bin: &Path,
        _video_path: &Path,
    ) -> Result<VideoProbeInfo, String> {
        Ok(VideoProbeInfo {
            duration_ms: self.duration_ms,
            fps: 10.0,
            is_vfr: false,
            width: self.probe_width,
            height: self.probe_height,
            video_codec: "h264".to_string(),
            audio_codec: Some("aac".to_string()),
            creation_time_iso: None,
            needs_proxy: false,
        })
    }

    async fn transcode_proxy(
        &self,
        _ffmpeg_bin: &Path,
        _input: &Path,
        _output: &Path,
    ) -> Result<(), String> {
        Ok(())
    }

    async fn extract_audio_pcm(
        &self,
        _ffmpeg_bin: &Path,
        _video_path: &Path,
    ) -> Result<Vec<f32>, String> {
        Ok(self.pcm.clone())
    }

    async fn stream_frames(
        &self,
        _ffmpeg_bin: &Path,
        _ffprobe_bin: &Path,
        _video_path: &Path,
        _sample_fps: f32,
        cancel_token: tokio_util::sync::CancellationToken,
        tx: tokio::sync::mpsc::Sender<DecodedVideoFrame>,
    ) -> Result<(), String> {
        for frame in &self.frames {
            if cancel_token.is_cancelled() {
                break;
            }
            if tx.send(frame.clone()).await.is_err() {
                break;
            }
        }
        Ok(())
    }

    async fn decode_single_frame(
        &self,
        _ffmpeg_bin: &Path,
        _ffprobe_bin: &Path,
        _video_path: &Path,
        pts_ms: u64,
    ) -> Result<Option<DecodedVideoFrame>, String> {
        Ok(self
            .frames
            .iter()
            .min_by_key(|f| f.pts_ms.abs_diff(pts_ms))
            .cloned())
    }
}

#[tokio::test]
async fn normalized_calibration_scales_to_decoded_pose_dims_and_filters_spectator() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = StorageRepo::open_sqlite(Path::new(":memory:"))
        .await
        .expect("open sqlite");
    let secrets: Arc<dyn SecretStore> = Arc::new(MemorySecretStore::new());
    let catalog = Arc::new(
        RoleModelCatalog::from_json_str(include_str!("../../../catalog/role_models.seed.json"))
            .expect("catalog"),
    );

    // Normalized [0, 1] ring polygon inside 1280x720 frame: x in [128, 1152], y in [108, 648].
    let norm_calib = RingCalibration {
        corners: [
            Point2D { x: 0.10, y: 0.15 },
            Point2D { x: 0.90, y: 0.15 },
            Point2D { x: 0.90, y: 0.90 },
            Point2D { x: 0.10, y: 0.90 },
        ],
        width_m: 5.5,
        height_m: 5.5,
        red_post: Point2D { x: 0.15, y: 0.80 },
        blue_post: Point2D { x: 0.85, y: 0.80 },
    };

    let frame_count = 16usize;
    let decoded_w = 1280u32;
    let decoded_h = 720u32;
    let video_frames: Vec<DecodedVideoFrame> = (0..frame_count)
        .map(|i| DecodedVideoFrame {
            pts_ms: (i as u64) * 200,
            width: decoded_w,
            height: decoded_h,
            rgb: vec![80u8; (decoded_w * decoded_h * 3) as usize],
        })
        .collect();

    // Two boxers moving horizontally inside [128..1152, 108..648] plus an apron spectator at y=700.
    let detections: Vec<Vec<DetectedPerson>> = (0..frame_count)
        .map(|i| {
            let shift = (i as f32) * 10.0;
            let foot_y = 580.0;
            let sh_y = foot_y - 310.0;
            let red_x = 220.0 + shift;
            let blue_x = 1040.0 - shift;
            let red = make_boxer(
                None,
                1,
                red_x,
                foot_y,
                (red_x + 30.0, sh_y),
                (red_x - 20.0, sh_y - 20.0),
            );
            let blue = make_boxer(
                None,
                2,
                blue_x,
                foot_y,
                (blue_x - 30.0, sh_y),
                (blue_x + 20.0, sh_y - 20.0),
            );
            let spectator = make_boxer(
                None,
                3,
                640.0,
                705.0, // Below y=0.90*720=648 -> outside ring canvas apron!
                (660.0, 395.0),
                (620.0, 395.0),
            );
            vec![red, blue, spectator]
        })
        .collect();

    let create_calls = Arc::new(AtomicUsize::new(0));
    let detect_calls = Arc::new(AtomicUsize::new(0));
    let drop_count = Arc::new(AtomicUsize::new(0));
    let active_in_gpu = Arc::new(AtomicUsize::new(0));
    let max_concurrent = Arc::new(AtomicUsize::new(0));
    let drops_seen = Arc::new(tokio::sync::Mutex::new(Vec::new()));

    let scheduler = JobScheduler::new(
        repo.clone(),
        secrets.clone(),
        tmp.path().to_path_buf(),
        catalog.clone(),
    )
    .with_detector_factory(Arc::new(MockDetectorFactory {
        frames: detections,
        create_calls,
        detect_calls,
        drop_count: drop_count.clone(),
        active_in_gpu: active_in_gpu.clone(),
        max_concurrent: max_concurrent.clone(),
    }))
    .with_coach_factory(Arc::new(MockCoachFactory {
        drop_count,
        drops_seen_on_call: drops_seen,
        active_in_gpu,
        max_concurrent,
        delay: Duration::ZERO,
        entered: None,
    }))
    .with_media_pipeline(Arc::new(CustomProbeMediaPipeline {
        frames: video_frames,
        duration_ms: 3_200,
        probe_width: 1920,
        probe_height: 1080,
        pcm: vec![0.0; 16_000],
    }));

    let video_dir = tmp.path().join("videos");
    tokio::fs::create_dir_all(&video_dir).await.unwrap();
    let vpath = video_dir.join("norm-scale.mp4");
    tokio::fs::write(&vpath, b"fake-mp4").await.unwrap();

    repo.create_session(&NewSession {
        id: "sess-norm-scale".to_string(),
        video_path: vpath.to_string_lossy().to_string(),
        proxy_path: None,
        video_hash: None,
        recorded_date: "2026-12-28".to_string(),
        date_source: DateSource::Manual,
        duration_ms: 3_200,
        fps: 10.0,
        width: 1920,
        height: 1080,
        red_profile_id: None,
        blue_profile_id: None,
        red_display_name: Some("홍프로".to_string()),
        blue_display_name: Some("청프로".to_string()),
        primary_corner: Some(Corner::Red),
        ring_preset_id: None,
        calibration_json: Some(serde_json::to_string(&norm_calib).unwrap()),
        pose_cache_path: None,
        pose_model_id: None,
        status: "registered".to_string(),
    })
    .await
    .unwrap();

    let mut rx = scheduler.subscribe();
    let job_id = scheduler.enqueue_analyze(
        "sess-norm-scale".to_string(),
        AnalyzeOptions {
            provider_id: Some("mock-coach".to_string()),
            ..Default::default()
        },
    );

    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("analyze timeout")
            .expect("recv ok");
        if ev.job_id == job_id && matches!(ev.stage, JobStage::Completed | JobStage::Failed) {
            assert_eq!(ev.stage, JobStage::Completed, "job failed: {}", ev.message);
            break;
        }
    }

    let updated = repo.get_session("sess-norm-scale").await.unwrap().unwrap();
    let bpose_path = updated.pose_cache_path.expect("bpose path set");
    let bpose = boxing_storage::read_bpose(Path::new(&bpose_path)).expect("read bpose");

    // Must record actual decoded dimensions (1280x720), not raw probe (1920x1080).
    assert_eq!(bpose.header.width, 1280);
    assert_eq!(bpose.header.height, 720);
    assert_eq!(bpose.frames.len(), frame_count);

    for frame in &bpose.frames {
        assert_eq!(
            frame.persons.len(),
            2,
            "apron spectator at y=705 must be dropped while keeping 2 boxers (frame {})",
            frame.frame_idx
        );
        let mut corners: Vec<Corner> = frame.persons.iter().filter_map(|p| p.corner).collect();
        corners.sort_by_key(|c| matches!(c, Corner::Blue));
        assert_eq!(
            corners,
            vec![Corner::Red, Corner::Blue],
            "both boxers must receive corner-post assignments on frame {}",
            frame.frame_idx
        );
    }

    let metrics = repo.list_round_metrics("sess-norm-scale").await.unwrap();
    assert_eq!(metrics.len(), 2);
    for m in &metrics {
        assert!(
            m.distance_moved_m > 0.2 && m.distance_moved_m < 5.0,
            "expected realistic non-zero floor distance for {:?}, got {}m",
            m.corner,
            m.distance_moved_m
        );
    }
}

#[tokio::test]
async fn recoach_with_lm_studio_via_default_factory_falls_back_from_json_schema() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = StorageRepo::open_sqlite(Path::new(":memory:"))
        .await
        .expect("open sqlite");
    let secrets: Arc<dyn SecretStore> = Arc::new(MemorySecretStore::new());
    let catalog = Arc::new(
        RoleModelCatalog::from_json_str(include_str!("../../../catalog/role_models.seed.json"))
            .expect("catalog"),
    );

    // Seed mock LM Studio server that rejects json_schema with HTTP 400 and succeeds with json_object.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let lm_addr = listener.local_addr().unwrap();
    let req_formats = Arc::new(tokio::sync::Mutex::new(Vec::<String>::new()));
    let req_formats_clone = req_formats.clone();
    let server = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let header_end = loop {
                let Ok(n) = stream.read(&mut chunk).await else {
                    break None;
                };
                if n == 0 {
                    break None;
                }
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break Some(pos + 4);
                }
            };
            let Some(hend) = header_end else { continue };
            let head = String::from_utf8_lossy(&buf[..hend]);
            let content_len = head
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            while buf.len() < hend + content_len {
                let Ok(n) = stream.read(&mut chunk).await else {
                    break;
                };
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            let body: Value =
                serde_json::from_slice(&buf[hend..(hend + content_len).min(buf.len())])
                    .unwrap_or(Value::Null);
            let fmt = body
                .pointer("/response_format/type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            req_formats_clone.lock().await.push(fmt.clone());
            if fmt == "json_schema" {
                let err_body = r#"{"error":"json_schema unsupported"}"#;
                let resp = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    err_body.len(),
                    err_body
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                continue;
            }
            let msg_str = body["messages"].to_string();
            let (corner, ev_id) = if msg_str.contains("ev-blue-lm") {
                ("Blue", "ev-blue-lm")
            } else {
                ("Red", "ev-red-lm")
            };
            let report = json!({
                "corner": corner,
                "summary_ko": "전반적으로 잽 운영은 안정적이었으나 근접 교환 직후 가드 복귀가 늦었습니다.",
                "offense_review_ko": "거리 탐색용 잽과 스트레이트 연결이 안정적이었습니다.",
                "defense_review_ko": "중거리 가드는 무난하지만 훅 대응 시 턱이 들렸습니다.",
                "strengths": [{
                    "title_ko": "안정적인 잽",
                    "detail_ko": "앞손 잽으로 거리를 꾸준히 조절했습니다.",
                    "solution_ko": "투잽 이후 측면 스텝을 추가하세요.",
                    "event_ids": [ev_id]
                }],
                "weaknesses": [{
                    "title_ko": "가드 드롭",
                    "detail_ko": "스트레이트 후 반대손이 내려갔습니다.",
                    "solution_ko": "반대손을 볼에 고정하세요.",
                    "event_ids": [ev_id]
                }],
                "drills": [{
                    "category": "방어",
                    "name_ko": "거울 앞 가드 고정 드릴",
                    "sets_rounds": "3라운드 × 2분",
                    "focus_ko": "펀치 순간 반대손 위치를 확인합니다."
                }],
                "missions": [{
                    "title_ko": "가드 드롭률 줄이기",
                    "metric_key": "guard_drop_rate",
                    "operator": "Lte",
                    "target_value": 10.0,
                    "baseline_value": 20.0
                }],
                "role_model_ids": []
            });
            let resp_body = json!({
                "choices": [{
                    "message": { "role": "assistant", "content": report.to_string() }
                }]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            let _ = stream.write_all(resp.as_bytes()).await;
        }
    });

    repo.upsert_ai_provider_config(&boxing_storage::NewAiProviderConfig {
        id: "lmstudio".to_string(),
        provider_type: AiProviderType::LmStudio,
        display_name: "LM Studio".to_string(),
        base_url: Some(format!("http://{lm_addr}")),
        default_model: Some("qwen3.5-9b".to_string()),
        supports_vision: true,
        default_params_json: "{}".to_string(),
        secret_ref: None,
        enabled: true,
        priority: 20,
    })
    .await
    .unwrap();

    // Write valid .bpose cache and seed round metrics + key events.
    let cache_dir = tmp.path().join("cache");
    tokio::fs::create_dir_all(&cache_dir).await.unwrap();
    let bpose_path = cache_dir.join("sess-lm.bpose");
    write_bpose(
        &bpose_path,
        &BposeFile {
            header: BposeHeader {
                version: BPOSE_VERSION,
                fps: 10.0,
                width: 1000,
                height: 800,
                model_id: "mock-pose".to_string(),
                frame_count: 1,
                ring_json: "{}".to_string(),
            },
            frames: vec![PoseFrame {
                frame_idx: 0,
                pts_ms: 0,
                persons: vec![],
            }],
        },
    )
    .unwrap();

    let vpath = tmp.path().join("videos").join("sess-lm.mp4");
    tokio::fs::create_dir_all(vpath.parent().unwrap()).await.unwrap();
    tokio::fs::write(&vpath, b"fake").await.unwrap();

    repo.create_session(&NewSession {
        id: "sess-lm".to_string(),
        video_path: vpath.to_string_lossy().to_string(),
        proxy_path: None,
        video_hash: None,
        recorded_date: "2026-12-28".to_string(),
        date_source: DateSource::Manual,
        duration_ms: 10_000,
        fps: 10.0,
        width: 1000,
        height: 800,
        red_profile_id: None,
        blue_profile_id: None,
        red_display_name: Some("홍프로".to_string()),
        blue_display_name: Some("청프로".to_string()),
        primary_corner: Some(Corner::Red),
        ring_preset_id: None,
        calibration_json: None,
        pose_cache_path: Some(bpose_path.to_string_lossy().to_string()),
        pose_model_id: None,
        status: "completed".to_string(),
    })
    .await
    .unwrap();

    let rounds = vec![RoundSegment {
        id: "r1".to_string(),
        round_number: 1,
        label: "R1".to_string(),
        start_ms: 0,
        end_ms: 10_000,
        is_partial: false,
        detect_source: "manual".to_string(),
        confidence: 1.0,
        corner_swapped: false,
    }];
    let metrics = vec![
        sample_round_metrics("r1", Corner::Red, 10, 2),
        sample_round_metrics("r1", Corner::Blue, 10, 2),
    ];
    let events = vec![
        boxing_domain::KeyEvent {
            id: "ev-red-lm".to_string(),
            round_id: "r1".to_string(),
            corner: Corner::Red,
            event_type: "guard_drop".to_string(),
            start_ms: 1000,
            end_ms: 2000,
            peak_ms: 1400,
            metric_value: 200.0,
            severity: "high".to_string(),
            summary_hint: "가드 드롭".to_string(),
            keyframe_path: None,
        },
        boxing_domain::KeyEvent {
            id: "ev-blue-lm".to_string(),
            round_id: "r1".to_string(),
            corner: Corner::Blue,
            event_type: "guard_drop".to_string(),
            start_ms: 3000,
            end_ms: 4000,
            peak_ms: 3400,
            metric_value: 200.0,
            severity: "high".to_string(),
            summary_hint: "가드 드롭".to_string(),
            keyframe_path: None,
        },
    ];
    repo.replace_rounds_and_metrics_and_events("sess-lm", &rounds, &metrics, &events)
        .await
        .unwrap();

    let scheduler = JobScheduler::new(repo.clone(), secrets, tmp.path().to_path_buf(), catalog);
    let mut rx = scheduler.subscribe();
    let job_id = scheduler.enqueue_recoach("sess-lm", Some("lmstudio".to_string()), None, None);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("recoach timeout")
            .expect("recv ok");
        if ev.job_id == job_id && matches!(ev.stage, JobStage::Completed | JobStage::Failed) {
            assert_eq!(ev.stage, JobStage::Completed, "recoach failed: {}", ev.message);
            break;
        }
    }
    server.abort();

    let formats = req_formats.lock().await.clone();
    assert_eq!(
        formats,
        vec!["json_schema", "json_object", "json_schema", "json_object"]
    );
    let active = repo
        .get_active_coaching_report("sess-lm")
        .await
        .unwrap()
        .expect("lmstudio report persisted");
    assert_eq!(active.provider_id, "lmstudio");
    assert_eq!(active.model_name, "qwen3.5-9b");
    assert!(active.language_check_passed);
}

struct SilentOrMissingAudioPipeline {
    audio_codec: Option<String>,
    extract_calls: Arc<AtomicUsize>,
    frames: Vec<DecodedVideoFrame>,
    duration_ms: u64,
}

#[async_trait]
impl MediaPipeline for SilentOrMissingAudioPipeline {
    async fn probe(
        &self,
        _ffprobe_bin: &Path,
        _video_path: &Path,
    ) -> Result<VideoProbeInfo, String> {
        Ok(VideoProbeInfo {
            duration_ms: self.duration_ms,
            fps: 10.0,
            is_vfr: false,
            width: 1280,
            height: 720,
            video_codec: "h264".to_string(),
            audio_codec: self.audio_codec.clone(),
            creation_time_iso: None,
            needs_proxy: false,
        })
    }

    async fn transcode_proxy(
        &self,
        _ffmpeg_bin: &Path,
        _input: &Path,
        _output: &Path,
    ) -> Result<(), String> {
        Ok(())
    }

    async fn extract_audio_pcm(
        &self,
        _ffmpeg_bin: &Path,
        _video_path: &Path,
    ) -> Result<Vec<f32>, String> {
        self.extract_calls.fetch_add(1, Ordering::SeqCst);
        Err("Output file #0 does not contain any stream".to_string())
    }

    async fn stream_frames(
        &self,
        _ffmpeg_bin: &Path,
        _ffprobe_bin: &Path,
        _video_path: &Path,
        _sample_fps: f32,
        _cancel_token: tokio_util::sync::CancellationToken,
        tx: tokio::sync::mpsc::Sender<DecodedVideoFrame>,
    ) -> Result<(), String> {
        for frame in &self.frames {
            if tx.send(frame.clone()).await.is_err() {
                break;
            }
        }
        Ok(())
    }

    async fn decode_single_frame(
        &self,
        _ffmpeg_bin: &Path,
        _ffprobe_bin: &Path,
        _video_path: &Path,
        _pts_ms: u64,
    ) -> Result<Option<DecodedVideoFrame>, String> {
        Ok(None)
    }
}

struct FailingCoachFactory;

#[async_trait]
impl CoachProviderFactory for FailingCoachFactory {
    async fn create(
        &self,
        _provider_id: Option<&str>,
        _model_name: Option<&str>,
        _inference_params: Option<&Value>,
        _cloud_consent_granted: bool,
        _configs: &[AiProviderConfigRow],
        _secrets: &Arc<dyn SecretStore>,
        _custom_dory_llama_bin: Option<&Path>,
    ) -> Result<Option<Box<dyn CoachProvider>>, String> {
        Err("simulated local LLM startup failure".to_string())
    }
}

fn make_boxer_det(cx: f32, cy: f32) -> DetectedPerson {
    let mut kpts = [Keypoint {
        x: cx,
        y: cy,
        conf: 0.9,
    }; 17];
    kpts[0] = Keypoint { x: cx, y: cy - 120.0, conf: 0.95 };
    kpts[5] = Keypoint { x: cx - 35.0, y: cy - 70.0, conf: 0.95 };
    kpts[6] = Keypoint { x: cx + 35.0, y: cy - 70.0, conf: 0.95 };
    kpts[7] = Keypoint { x: cx - 45.0, y: cy - 10.0, conf: 0.95 };
    kpts[8] = Keypoint { x: cx + 45.0, y: cy - 10.0, conf: 0.95 };
    kpts[9] = Keypoint { x: cx - 25.0, y: cy - 90.0, conf: 0.95 };
    kpts[10] = Keypoint { x: cx + 25.0, y: cy - 90.0, conf: 0.95 };
    kpts[11] = Keypoint { x: cx - 30.0, y: cy + 30.0, conf: 0.95 };
    kpts[12] = Keypoint { x: cx + 30.0, y: cy + 30.0, conf: 0.95 };
    kpts[13] = Keypoint { x: cx - 35.0, y: cy + 110.0, conf: 0.95 };
    kpts[14] = Keypoint { x: cx + 35.0, y: cy + 110.0, conf: 0.95 };
    kpts[15] = Keypoint { x: cx - 35.0, y: cy + 185.0, conf: 0.95 };
    kpts[16] = Keypoint { x: cx + 35.0, y: cy + 185.0, conf: 0.95 };
    DetectedPerson {
        corner: None,
        track_id: 0,
        bbox: [cx - 60.0, cy - 140.0, cx + 60.0, cy + 200.0],
        conf: 0.95,
        kpts,
        smooth_kpts: kpts,
    }
}

#[tokio::test]
async fn silent_uncalibrated_upload_completes_with_red_blue_metrics_and_rule_fallback() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = StorageRepo::open_sqlite(Path::new(":memory:")).await.unwrap();
    let secrets: Arc<dyn SecretStore> = Arc::new(MemorySecretStore::new());
    let catalog = Arc::new(
        RoleModelCatalog::from_json_str(include_str!("../../../catalog/role_models.seed.json"))
            .unwrap(),
    );

    let extract_calls = Arc::new(AtomicUsize::new(0));
    let frame_count = 6usize;
    let video_frames: Vec<DecodedVideoFrame> = (0..frame_count)
        .map(|i| DecodedVideoFrame {
            pts_ms: (i as u64) * 500,
            width: 1280,
            height: 720,
            rgb: vec![20u8; 1280 * 720 * 3],
        })
        .collect();
    let detections: Vec<Vec<DetectedPerson>> = (0..frame_count)
        .map(|i| {
            let drift = (i as f32) * 4.0;
            vec![
                make_boxer_det(240.0 + drift, 360.0),
                make_boxer_det(1020.0 - drift, 360.0),
            ]
        })
        .collect();

    let scheduler = JobScheduler::new(repo.clone(), secrets, tmp.path().to_path_buf(), catalog)
        .with_detector_factory(Arc::new(MockDetectorFactory {
            frames: detections,
            create_calls: Arc::new(AtomicUsize::new(0)),
            detect_calls: Arc::new(AtomicUsize::new(0)),
            drop_count: Arc::new(AtomicUsize::new(0)),
            active_in_gpu: Arc::new(AtomicUsize::new(0)),
            max_concurrent: Arc::new(AtomicUsize::new(0)),
        }))
        .with_coach_factory(Arc::new(FailingCoachFactory))
        .with_media_pipeline(Arc::new(SilentOrMissingAudioPipeline {
            audio_codec: None,
            extract_calls: extract_calls.clone(),
            frames: video_frames,
            duration_ms: 3_000,
        }));

    let video_dir = tmp.path().join("videos");
    tokio::fs::create_dir_all(&video_dir).await.unwrap();
    let vpath = video_dir.join("silent-uncalib.mp4");
    tokio::fs::write(&vpath, b"fake").await.unwrap();

    repo.create_session(&NewSession {
        id: "sess-silent".to_string(),
        video_path: vpath.to_string_lossy().to_string(),
        proxy_path: None,
        video_hash: None,
        recorded_date: "2026-12-29".to_string(),
        date_source: DateSource::Manual,
        duration_ms: 3_000,
        fps: 10.0,
        width: 1280,
        height: 720,
        red_profile_id: None,
        blue_profile_id: None,
        red_display_name: Some("홍프로".to_string()),
        blue_display_name: Some("청프로".to_string()),
        primary_corner: None,
        ring_preset_id: None,
        calibration_json: None,
        pose_cache_path: None,
        pose_model_id: None,
        status: "registered".to_string(),
    })
    .await
    .unwrap();

    let mut rx = scheduler.subscribe();
    let job_id = scheduler.enqueue_analyze("sess-silent".to_string(), AnalyzeOptions::default());

    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("timeout")
            .expect("recv");
        if ev.job_id == job_id && matches!(ev.stage, JobStage::Completed | JobStage::Failed) {
            assert_eq!(ev.stage, JobStage::Completed, "unexpected failure: {}", ev.message);
            break;
        }
    }

    assert_eq!(
        extract_calls.load(Ordering::SeqCst),
        0,
        "silent video must skip extract_audio_pcm"
    );
    let metrics = repo.list_round_metrics("sess-silent").await.unwrap();
    assert!(metrics.iter().any(|m| m.corner == Corner::Red), "Red metrics missing");
    assert!(metrics.iter().any(|m| m.corner == Corner::Blue), "Blue metrics missing");
    let report = repo
        .get_active_coaching_report("sess-silent")
        .await
        .unwrap()
        .expect("rule coach fallback report must be persisted");
    assert_eq!(report.provider_id, "rule_coach");
}

#[tokio::test]
async fn default_provider_honors_persisted_consent_while_explicit_provider_requires_request_consent() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = StorageRepo::open_sqlite(Path::new(":memory:")).await.unwrap();
    let secrets: Arc<dyn SecretStore> = Arc::new(MemorySecretStore::new());
    secrets.set_secret("anthropic", "sk-test-secret").unwrap();
    let catalog = Arc::new(
        RoleModelCatalog::from_json_str(include_str!("../../../catalog/role_models.seed.json"))
            .unwrap(),
    );

    // Seed enabled default cloud provider with persisted cloud_consent_granted=true.
    let cloud_hits = Arc::new(AtomicUsize::new(0));
    let cloud_hits_srv = cloud_hits.clone();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let hits = cloud_hits_srv.clone();
            tokio::spawn(async move {
                use tokio::io::{AsyncReadExt, AsyncWriteExt};
                hits.fetch_add(1, Ordering::SeqCst);
                let mut buf = vec![0u8; 65536];
                let _ = stream.read(&mut buf).await;
                let resp_json = serde_json::json!({
                    "content": [{ "type": "text", "text": "{\"corner\":\"red\"}" }]
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_json.len(),
                    resp_json
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            });
        }
    });

    repo.upsert_ai_provider_config(&boxing_storage::NewAiProviderConfig {
        id: "anthropic".to_string(),
        provider_type: boxing_domain::AiProviderType::Anthropic,
        display_name: "Anthropic API".to_string(),
        base_url: Some(format!("http://{addr}")),
        default_model: Some("claude-sonnet-4-20250514".to_string()),
        supports_vision: false,
        default_params_json: r#"{"cloud_consent_granted":true}"#.to_string(),
        secret_ref: Some("anthropic".to_string()),
        enabled: true,
        priority: 1,
    })
    .await
    .unwrap();

    // Prepare a minimal session with .bpose so recoach runs.
    let pose_dir = tmp.path().join("poses");
    tokio::fs::create_dir_all(&pose_dir).await.unwrap();
    let bpose_path = pose_dir.join("sess-consent.bpose");
    boxing_storage::write_bpose(
        &bpose_path,
        &boxing_storage::BposeFile {
            header: boxing_storage::BposeHeader {
                version: boxing_storage::BPOSE_VERSION,
                fps: 10.0,
                width: 1280,
                height: 720,
                model_id: "test".to_string(),
                frame_count: 0,
                ring_json: "{}".to_string(),
            },
            frames: Vec::new(),
        },
    )
    .unwrap();
    repo.create_session(&NewSession {
        id: "sess-consent".to_string(),
        video_path: tmp.path().join("v.mp4").to_string_lossy().to_string(),
        proxy_path: None,
        video_hash: None,
        recorded_date: "2026-12-29".to_string(),
        date_source: DateSource::Manual,
        duration_ms: 3_000,
        fps: 10.0,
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
        pose_model_id: None,
        status: "completed".to_string(),
    })
    .await
    .unwrap();

    let scheduler = JobScheduler::new(repo.clone(), secrets, tmp.path().to_path_buf(), catalog);
    let mut rx = scheduler.subscribe();

    // Test 1: Explicit provider_id with cloud_consent_granted=false MUST NOT reuse saved default consent.
    let job_explicit = scheduler.enqueue_recoach(
        "sess-consent".to_string(),
        Some("anthropic".to_string()),
        None,
        None,
    );
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("timeout")
            .expect("recv");
        if ev.job_id == job_explicit && matches!(ev.stage, JobStage::Completed | JobStage::Failed) {
            assert_eq!(ev.stage, JobStage::Completed);
            let active = repo.get_active_coaching_report("sess-consent").await.unwrap().unwrap();
            assert_eq!(active.provider_id, "rule_coach", "explicit request without consent must not send to cloud");
            assert_eq!(cloud_hits.load(Ordering::SeqCst), 0, "explicit unconsented call must not hit server");
            break;
        }
    }

    // Test 2: Auto-selected default provider (provider_id=None) honors persisted default consent.
    let job_default = scheduler.enqueue_recoach("sess-consent".to_string(), None, None, None);
    let deadline_def = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let ev = tokio::time::timeout_at(deadline_def, rx.recv())
            .await
            .expect("timeout")
            .expect("recv");
        if ev.job_id == job_default && matches!(ev.stage, JobStage::Completed | JobStage::Failed) {
            assert_eq!(ev.stage, JobStage::Completed);
            assert!(
                cloud_hits.load(Ordering::SeqCst) >= 1,
                "default provider with persisted consent must invoke cloud endpoint"
            );
            break;
        }
    }

    // Test 3: Missing-audio stream fallback on extract_audio_pcm when audio_codec was Some.
    let extract_calls = Arc::new(AtomicUsize::new(0));
    let scheduler2 = JobScheduler::new(
        repo.clone(),
        Arc::new(MemorySecretStore::new()),
        tmp.path().to_path_buf(),
        Arc::new(
            RoleModelCatalog::from_json_str(include_str!("../../../catalog/role_models.seed.json"))
                .unwrap(),
        ),
    )
    .with_detector_factory(Arc::new(MockDetectorFactory {
        frames: vec![vec![make_boxer_det(240.0, 360.0), make_boxer_det(1020.0, 360.0)]],
        create_calls: Arc::new(AtomicUsize::new(0)),
        detect_calls: Arc::new(AtomicUsize::new(0)),
        drop_count: Arc::new(AtomicUsize::new(0)),
        active_in_gpu: Arc::new(AtomicUsize::new(0)),
        max_concurrent: Arc::new(AtomicUsize::new(0)),
    }))
    .with_coach_factory(Arc::new(FailingCoachFactory))
    .with_media_pipeline(Arc::new(SilentOrMissingAudioPipeline {
        audio_codec: Some("aac".to_string()),
        extract_calls: extract_calls.clone(),
        frames: vec![DecodedVideoFrame {
            pts_ms: 0,
            width: 1280,
            height: 720,
            rgb: vec![0u8; 1280 * 720 * 3],
        }],
        duration_ms: 2_000,
    }));

    let vpath2 = tmp.path().join("videos").join("missing-stream.mp4");
    tokio::fs::create_dir_all(vpath2.parent().unwrap()).await.unwrap();
    tokio::fs::write(&vpath2, b"fake").await.unwrap();
    repo.create_session(&NewSession {
        id: "sess-missing-stream".to_string(),
        video_path: vpath2.to_string_lossy().to_string(),
        proxy_path: None,
        video_hash: None,
        recorded_date: "2026-12-29".to_string(),
        date_source: DateSource::Manual,
        duration_ms: 2_000,
        fps: 10.0,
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
        status: "registered".to_string(),
    })
    .await
    .unwrap();

    let mut rx2 = scheduler2.subscribe();
    let job_stream = scheduler2.enqueue_analyze("sess-missing-stream".to_string(), AnalyzeOptions::default());
    let deadline2 = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let ev = tokio::time::timeout_at(deadline2, rx2.recv())
            .await
            .expect("timeout")
            .expect("recv");
        if ev.job_id == job_stream && matches!(ev.stage, JobStage::Completed | JobStage::Failed) {
            assert_eq!(ev.stage, JobStage::Completed, "missing stream must fall back cleanly: {}", ev.message);
            break;
        }
    }
    assert_eq!(extract_calls.load(Ordering::SeqCst), 1);

    server.abort();
}

#[tokio::test]
async fn list_jobs_and_ws_snapshot_replay_preserve_inflight_and_completed_progress() {
    let tmp = TempDir::new().unwrap();
    let repo = StorageRepo::open_sqlite(Path::new(":memory:")).await.unwrap();
    let secrets: Arc<dyn SecretStore> = Arc::new(MemorySecretStore::new());
    let catalog = Arc::new(RoleModelCatalog::default());

    let scheduler = JobScheduler::new(repo.clone(), secrets.clone(), tmp.path().to_path_buf(), catalog.clone())
        .with_detector_factory(Arc::new(MockDetectorFactory {
            frames: vec![vec![make_boxer_det(240.0, 360.0), make_boxer_det(1020.0, 360.0)]],
            create_calls: Arc::new(AtomicUsize::new(0)),
            detect_calls: Arc::new(AtomicUsize::new(0)),
            drop_count: Arc::new(AtomicUsize::new(0)),
            active_in_gpu: Arc::new(AtomicUsize::new(0)),
            max_concurrent: Arc::new(AtomicUsize::new(0)),
        }))
        .with_coach_factory(Arc::new(FailingCoachFactory))
        .with_media_pipeline(Arc::new(SilentOrMissingAudioPipeline {
            audio_codec: None,
            extract_calls: Arc::new(AtomicUsize::new(0)),
            frames: vec![DecodedVideoFrame {
                pts_ms: 0,
                width: 1280,
                height: 720,
                rgb: vec![0u8; 1280 * 720 * 3],
            }],
            duration_ms: 2_000,
        }));
    let state = AppState::new(repo.clone(), secrets, tmp.path().to_path_buf(), catalog)
        .with_scheduler(scheduler.clone());
    let router = build_router(state);

    let vpath = tmp.path().join("videos").join("replay.mp4");
    tokio::fs::create_dir_all(vpath.parent().unwrap()).await.unwrap();
    tokio::fs::write(&vpath, b"fake").await.unwrap();
    let session = repo
        .create_session(&NewSession {
            id: "sess-replay".to_string(),
            video_path: vpath.to_string_lossy().to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-30".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 2_000,
            fps: 10.0,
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
            status: "registered".to_string(),
        })
        .await
        .unwrap();

    // Start real HTTP/WS server.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_router = router.clone();
    let server = tokio::spawn(async move {
        axum::serve(listener, srv_router).await.unwrap();
    });

    // Enqueue analysis job.
    let mut rx = scheduler.subscribe();
    let job_id = scheduler.enqueue_analyze(session.id.clone(), AnalyzeOptions::default());

    // Immediately verify GET /api/jobs and GET /api/jobs/{job_id}.
    let list_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/jobs?session_id=sess-replay")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(list_resp.status(), StatusCode::OK);
    let list_json = json_body(list_resp).await;
    let arr = list_json.as_array().expect("jobs array");
    assert_eq!(arr.len(), 1);
    assert_eq!(arr[0]["job_id"], job_id);

    let get_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/api/jobs/{job_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(get_resp.status(), StatusCode::OK);
    let get_json = json_body(get_resp).await;
    assert_eq!(get_json["session_id"], "sess-replay");

    let missing_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/jobs/nonexistent")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_resp.status(), StatusCode::NOT_FOUND);

    // Wait for completion, then verify active_only=true excludes completed jobs.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("timeout")
            .expect("recv");
        if ev.job_id == job_id && ev.stage == JobStage::Completed {
            break;
        }
    }

    let active_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/jobs?active_only=true")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(active_resp.status(), StatusCode::OK);
    let active_json = json_body(active_resp).await;
    assert_eq!(active_json.as_array().unwrap().len(), 0);

    // Connect WebSocket AFTER completion -> snapshot replay immediately sends Completed event.
    let ws_url = format!("ws://{addr}/api/ws/jobs?job_id={job_id}");
    let (mut ws, _) = connect_async(&ws_url).await.expect("ws connect");
    let first_msg = tokio::time::timeout(Duration::from_secs(3), ws.next())
        .await
        .expect("snapshot replay timeout")
        .expect("ws stream item")
        .expect("ws frame");
    let ev: Value = serde_json::from_str(first_msg.to_text().expect("text frame")).unwrap();
    assert_eq!(ev["job_id"], job_id);
    assert_eq!(ev["stage"], "Completed");
    assert_eq!(ev["progress_pct"].as_f64().unwrap(), 100.0);

    server.abort();
}

