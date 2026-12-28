use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine;
use boxing_coach::{
    build_llama_server_args, discover_providers_with_endpoints, recommend_default_local_model,
    CliCoachProvider, CliTool, CloudApiProvider, CoachError, CoachOrchestrator, CoachProvider,
    CornerCoachRequest, DeterministicRuleCoach, HardwareInfo, LlamaServerSpawnConfig,
    ManagedLlamaServerProvider, OllamaProvider, RoleModelEntry,
};
use boxing_domain::{
    validate_report_refs, AiProviderType, ConfidenceLevel, Corner, KeyEvent, PunchType,
    RoundMetrics,
};
use boxing_storage::{MemorySecretStore, SecretStore, StorageError};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

fn sample_metrics(corner: Corner) -> RoundMetrics {
    let mut punch_breakdown = BTreeMap::new();
    punch_breakdown.insert(PunchType::Jab, 12);
    punch_breakdown.insert(PunchType::Cross, 8);
    punch_breakdown.insert(PunchType::Hook, 4);
    punch_breakdown.insert(PunchType::Body, 2);
    RoundMetrics {
        round_id: "r1".to_string(),
        corner,
        punch_total: 26,
        punches_per_min: 8.7,
        punch_breakdown,
        wrist_speed_avg_mps: 6.2,
        wrist_speed_max_mps: 9.5,
        speed_unit: "m/s".to_string(),
        distance_moved_m: 38.0,
        center_control_pct: 46.0,
        range_dist_pct: [30.0, 45.0, 25.0],
        guard_keep_pct: 71.0,
        guard_drop_count: 4,
        recoil_avg_ms: 280.0,
        slip_weave_count: 3,
        near_exchange_rate: 48.0,
        fatigue_delta_pct: Some(-12.0),
        offense_score: 67.0,
        defense_score: 61.0,
        total_score: 64.0,
        score_breakdown: serde_json::json!({}),
        confidence: ConfidenceLevel::High,
    }
}

fn sample_event(id: &str, corner: Corner, event_type: &str, severity: &str) -> KeyEvent {
    KeyEvent {
        id: id.to_string(),
        round_id: "r1".to_string(),
        corner,
        event_type: event_type.to_string(),
        start_ms: 10_000,
        end_ms: 11_000,
        peak_ms: 10_400,
        metric_value: 280.0,
        severity: severity.to_string(),
        summary_hint: "반대손 가드 드롭".to_string(),
        keyframe_path: None,
    }
}

fn sample_catalog() -> Vec<RoleModelEntry> {
    vec![RoleModelEntry {
        id: "high_guard".to_string(),
        boxer_name: "하이 가드 시드".to_string(),
        style_tags: vec!["pressure".to_string()],
        skill_tags: vec!["guard_drop".to_string(), "high_guard".to_string()],
        youtube_video_id: String::new(),
        title: "[시드] 하이 가드 유지".to_string(),
        start_sec: 0,
        coaching_focus_ko: "펀치 직후 반대손을 턱 옆으로 복귀시킵니다.".to_string(),
        embed_allowed: false,
    }]
}

fn sample_request(corner: Corner, event_id: &str, with_image: bool) -> CornerCoachRequest {
    let (display, opponent, opp_corner) = match corner {
        Corner::Red => ("홍프로", "청프로", Corner::Blue),
        Corner::Blue => ("청프로", "홍프로", Corner::Red),
    };
    CornerCoachRequest {
        corner,
        display_name: display.to_string(),
        opponent_name: opponent.to_string(),
        metrics: vec![sample_metrics(corner)],
        opponent_metrics: vec![sample_metrics(opp_corner)],
        events: vec![sample_event(event_id, corner, "guard_drop", "high")],
        catalog_candidates: sample_catalog(),
        keyframe_jpegs: if with_image {
            vec![vec![0xFF, 0xD8, 0xFF, 0xE0, 0x01, 0x02, 0x03]]
        } else {
            vec![]
        },
        use_english_glossary: false,
    }
}

fn valid_korean_json(corner: &str, event_id: &str) -> String {
    format!(
        r#"{{
  "corner": "{corner}",
  "summary_ko": "전반적으로 잽 운영은 안정적이었으나 근접 교환 직후 반대손 가드 복귀가 늦었습니다.",
  "offense_review_ko": "거리 탐색용 잽과 스트레이트 연결이 좋았으며 연타 후 팔 회수 속도를 더 끌어올릴 필요가 있습니다.",
  "defense_review_ko": "중거리 가드 유지율은 무난하지만 훅 대응 직전 턱 높이가 올라가는 경향이 보였습니다.",
  "strengths": [
    {{
      "title_ko": "안정적인 잽 리듬",
      "detail_ko": "초반 구간에서 앞손 잽으로 거리를 꾸준히 조절하며 주도권을 잡았습니다.",
      "solution_ko": "현재 리듬을 유지하며 투잽 이후 측면 스텝을 덧붙여 보세요.",
      "event_ids": ["{event_id}"]
    }}
  ],
  "weaknesses": [
    {{
      "title_ko": "반대손 가드 드롭",
      "detail_ko": "스트레이트를 뻗은 직후 반대손이 턱 아래로 내려가 안면 노출이 발생했습니다.",
      "solution_ko": "미트 훈련 시 반대손을 볼에 고정하고 직선 회수를 반복하세요.",
      "event_ids": ["{event_id}"]
    }}
  ],
  "drills": [
    {{
      "category": "방어",
      "name_ko": "거울 앞 반대손 가드 고정 드릴",
      "sets_rounds": "3라운드 × 2분",
      "focus_ko": "펀치 순간 반대손 위치를 확인하고 턱 높이를 낮게 유지합니다."
    }}
  ],
  "missions": [
    {{
      "title_ko": "가드 드롭률 줄이기",
      "metric_key": "guard_drop_rate",
      "operator": "Lte",
      "target_value": 10.0,
      "baseline_value": 15.4
    }}
  ],
  "role_model_ids": ["high_guard"]
}}"#
    )
}

fn english_drift_json(corner: &str, event_id: &str) -> String {
    format!(
        r#"{{
  "corner": "{corner}",
  "summary_ko": "Fighter kept a steady jab pace but dropped the rear hand repeatedly during close exchanges.",
  "offense_review_ko": "Offense stayed predictable on straight punches without pivoting off the centerline.",
  "defense_review_ko": "Defense slipped whenever the opponent closed distance with hooks.",
  "strengths": [{{ "title_ko": "Steady jab", "detail_ko": "Measured distance well early.", "solution_ko": "Double the jab more.", "event_ids": ["{event_id}"] }}],
  "weaknesses": [{{ "title_ko": "Guard drop", "detail_ko": "Rear hand dropped low.", "solution_ko": "Glue glove to cheek.", "event_ids": ["{event_id}"] }}],
  "drills": [{{ "category": "defense", "name_ko": "Mirror drill", "sets_rounds": "3x2m", "focus_ko": "Keep hands up." }}],
  "missions": [{{ "title_ko": "Reduce guard drops", "metric_key": "guard_drop_rate", "operator": "Lte", "target_value": 10.0, "baseline_value": 15.0 }}],
  "role_model_ids": ["high_guard"]
}}"#
    )
}

#[derive(Debug, Clone)]
struct RecordedHttpRequest {
    method: String,
    target: String,
    headers: BTreeMap<String, String>,
    body: String,
}

async fn read_http_request(stream: &mut tokio::net::TcpStream) -> Option<RecordedHttpRequest> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end;
    loop {
        let n = stream.read(&mut chunk).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
    }

    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.split("\r\n");
    let request_line = lines.next()?;
    let mut rl_parts = request_line.split_whitespace();
    let method = rl_parts.next()?.to_string();
    let target = rl_parts.next()?.to_string();

    let mut headers = BTreeMap::new();
    let mut content_length = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                content_length = val.parse().unwrap_or(0);
            }
            headers.insert(key, val);
        }
    }

    while buf.len() < header_end + content_length {
        let n = stream.read(&mut chunk).await.ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let body_end = (header_end + content_length).min(buf.len());
    let body = String::from_utf8_lossy(&buf[header_end..body_end]).to_string();

    Some(RecordedHttpRequest {
        method,
        target,
        headers,
        body,
    })
}

async fn start_mock_http_server(
    responses: Vec<(u16, String)>,
) -> (
    String,
    Arc<Mutex<Vec<RecordedHttpRequest>>>,
    oneshot::Sender<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let recorded_clone = Arc::clone(&recorded);
    let queue = Arc::new(Mutex::new(VecDeque::from(responses)));
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel();

    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut shutdown_rx => break,
                accepted = listener.accept() => {
                    let Ok((mut stream, _)) = accepted else { break };
                    if let Some(req) = read_http_request(&mut stream).await {
                        recorded_clone.lock().unwrap().push(req);
                        let (status, body) = queue
                            .lock()
                            .unwrap()
                            .pop_front()
                            .unwrap_or((200, "{}".to_string()));
                        let reason = match status {
                            200 => "OK",
                            400 => "Bad Request",
                            401 => "Unauthorized",
                            500 => "Internal Server Error",
                            _ => "Status",
                        };
                        let resp = format!(
                            "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes()).await;
                    }
                }
            }
        }
    });

    (format!("http://{addr}"), recorded, shutdown_tx)
}

struct MockProvider {
    id: String,
    model: String,
    initial_temp: f32,
    calls: Arc<Mutex<Vec<(Corner, f32)>>>,
    outputs: Mutex<VecDeque<Result<String, CoachError>>>,
}

impl MockProvider {
    fn new(id: &str, outputs: Vec<Result<String, CoachError>>) -> Self {
        Self {
            id: id.to_string(),
            model: "mock-model".to_string(),
            initial_temp: 0.4,
            calls: Arc::new(Mutex::new(Vec::new())),
            outputs: Mutex::new(VecDeque::from(outputs)),
        }
    }

    fn with_initial_temp(mut self, temp: f32) -> Self {
        self.initial_temp = temp;
        self
    }

    fn recorded_calls(&self) -> Vec<(Corner, f32)> {
        self.calls.lock().unwrap().clone()
    }
}

#[async_trait]
impl CoachProvider for MockProvider {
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

    fn preferred_initial_temperature(&self) -> f32 {
        self.initial_temp
    }

    async fn generate_corner(&self, req: &CornerCoachRequest, temperature: f32) -> boxing_coach::Result<String> {
        self.calls.lock().unwrap().push((req.corner, temperature));
        self.outputs
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| Err(CoachError::Provider("no more mock outputs".to_string())))
    }
}

struct SpySecretStore {
    inner: MemorySecretStore,
    reads: AtomicUsize,
}

impl SpySecretStore {
    fn new(key: &str, value: &str) -> Self {
        let inner = MemorySecretStore::new();
        inner.set_secret(key, value).unwrap();
        Self {
            inner,
            reads: AtomicUsize::new(0),
        }
    }

    fn read_count(&self) -> usize {
        self.reads.load(Ordering::SeqCst)
    }
}

impl SecretStore for SpySecretStore {
    fn set_secret(&self, secret_ref: &str, value: &str) -> Result<(), StorageError> {
        self.inner.set_secret(secret_ref, value)
    }

    fn get_secret(&self, secret_ref: &str) -> Result<Option<String>, StorageError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.get_secret(secret_ref)
    }

    fn delete_secret(&self, secret_ref: &str) -> Result<(), StorageError> {
        self.inner.delete_secret(secret_ref)
    }
}

#[test]
fn hardware_tier_selects_e4b_vs_12b() {
    assert_eq!(
        recommend_default_local_model(&HardwareInfo {
            total_ram_gb: 16.0,
            gpu_name: None,
            vram_gb: None,
        }),
        "gemma4:e4b"
    );
    assert_eq!(
        recommend_default_local_model(&HardwareInfo {
            total_ram_gb: 16.0,
            gpu_name: Some("RTX 4070 Ti".to_string()),
            vram_gb: Some(12.0),
        }),
        "gemma4:12b"
    );
    assert_eq!(
        recommend_default_local_model(&HardwareInfo {
            total_ram_gb: 8.0,
            gpu_name: Some("RTX 3060".to_string()),
            vram_gb: Some(12.0),
        }),
        "gemma4:e4b"
    );
    assert_eq!(
        recommend_default_local_model(&HardwareInfo {
            total_ram_gb: 32.0,
            gpu_name: Some("RTX 4060".to_string()),
            vram_gb: Some(8.0),
        }),
        "gemma4:e4b"
    );
}

#[tokio::test]
async fn orchestrator_retries_twice_then_falls_back_to_rule_coach() {
    let red = sample_request(Corner::Red, "ev-red-1", false);
    let blue = sample_request(Corner::Blue, "ev-blue-1", false);

    // 3 consecutive failures for Red (broken JSON, broken JSON, English drift)
    // and 3 consecutive failures for Blue (broken JSON, broken JSON, broken JSON).
    let mock = MockProvider::new(
        "mock-dory",
        vec![
            Ok("not json at all".to_string()),
            Ok("{broken".to_string()),
            Ok(english_drift_json("Red", "ev-red-1")),
            Ok("not json".to_string()),
            Ok("{}".to_string()),
            Ok("still invalid".to_string()),
        ],
    )
    .with_initial_temp(1.0);

    let orchestrator = CoachOrchestrator::default();
    let result = orchestrator
        .generate_dual_corner(&mock, &red, &blue, &DeterministicRuleCoach)
        .await;

    let calls = mock.recorded_calls();
    assert_eq!(calls.len(), 6);
    assert_eq!(
        calls,
        vec![
            (Corner::Red, 1.0),
            (Corner::Red, 0.4),
            (Corner::Red, 0.4),
            (Corner::Blue, 1.0),
            (Corner::Blue, 0.4),
            (Corner::Blue, 0.4),
        ]
    );
    assert!(result.fell_back_to_rule);
    assert!(!result.language_check_passed);
    assert_eq!(result.used_provider_id, "rule_coach");
    assert_eq!(result.report.red.corner, Corner::Red);
    assert_eq!(result.report.blue.corner, Corner::Blue);

    let valid_events: HashSet<String> = ["ev-red-1", "ev-blue-1"]
        .into_iter()
        .map(String::from)
        .collect();
    let valid_catalog: HashSet<String> = ["high_guard"].into_iter().map(String::from).collect();
    validate_report_refs(&result.report, &valid_events, &valid_catalog)
        .expect("fallback report must pass validate_report_refs");
}

#[tokio::test]
async fn orchestrator_runs_two_separate_passes_for_red_and_blue() {
    let red = sample_request(Corner::Red, "ev-red-1", true);
    let blue = sample_request(Corner::Blue, "ev-blue-1", true);

    let red_out = format!(
        "<think>\n홍코너 분석 중\n</think>\n{}",
        valid_korean_json("Red", "ev-red-1")
    );
    let blue_out = format!(
        "<think>\n청코너 분석 중\n</think>\n{}",
        valid_korean_json("Blue", "ev-blue-1")
    );

    let mock = MockProvider::new("mock-ollama", vec![Ok(red_out), Ok(blue_out)]);
    let orchestrator = CoachOrchestrator::default();
    let result = orchestrator
        .generate_dual_corner(&mock, &red, &blue, &DeterministicRuleCoach)
        .await;

    let calls: Vec<Corner> = mock.recorded_calls().into_iter().map(|(c, _)| c).collect();
    assert_eq!(calls, vec![Corner::Red, Corner::Blue]);
    assert!(!result.fell_back_to_rule);
    assert!(result.language_check_passed);
    assert_eq!(result.used_provider_id, "mock-ollama");
    assert_eq!(result.used_model, "mock-model");
    assert_eq!(result.report.red.corner, Corner::Red);
    assert_eq!(result.report.blue.corner, Corner::Blue);
    assert!(!result.report.red.summary_ko.is_empty());
    assert!(!result.report.blue.summary_ko.is_empty());
    let think = result.think_excerpt.expect("think excerpt must be kept");
    assert!(think.contains("홍코너 분석 중"));
    assert!(think.contains("청코너 분석 중"));

    let valid_events: HashSet<String> = ["ev-red-1", "ev-blue-1"]
        .into_iter()
        .map(String::from)
        .collect();
    let valid_catalog: HashSet<String> = ["high_guard"].into_iter().map(String::from).collect();
    validate_report_refs(&result.report, &valid_events, &valid_catalog)
        .expect("dual-corner report must pass validate_report_refs");
}

#[tokio::test]
async fn orchestrator_partial_fallback_preserves_passing_corner() {
    let red = sample_request(Corner::Red, "ev-red-1", false);
    let blue = sample_request(Corner::Blue, "ev-blue-1", false);

    let mock = MockProvider::new(
        "mock-partial",
        vec![
            Ok("bad".to_string()),
            Ok("bad".to_string()),
            Ok("bad".to_string()),
            Ok(valid_korean_json("Blue", "ev-blue-1")),
        ],
    );
    let result = CoachOrchestrator::default()
        .generate_dual_corner(&mock, &red, &blue, &DeterministicRuleCoach)
        .await;

    assert!(result.fell_back_to_rule);
    assert!(result.language_check_passed);
    assert_eq!(result.used_provider_id, "mock-partial");
    assert_eq!(result.report.red.corner, Corner::Red);
    assert_eq!(result.report.blue.corner, Corner::Blue);
    assert!(result.report.blue.summary_ko.contains("잽 운영은 안정적"));
    assert_eq!(mock.recorded_calls().len(), 4);
}

#[tokio::test]
async fn cli_and_cloud_require_explicit_consent() {
    let req = sample_request(Corner::Red, "ev-red-1", true);

    // CLI consent gate: points to a non-existent binary so any spawn would fail with Provider error.
    for tool in [CliTool::Claude, CliTool::Codex, CliTool::Gemini] {
        let cli = CliCoachProvider::new(
            format!("cli-{}", tool.binary_name()),
            tool,
            Some("/nonexistent/should-never-run".into()),
            None,
            false,
        );
        let err = cli.generate_corner(&req, 0.4).await.unwrap_err();
        assert!(
            matches!(err, CoachError::ConsentRequired(_)),
            "expected ConsentRequired for {tool:?}, got {err:?}"
        );
        assert!(!cli.supports_vision());
    }

    // Cloud consent gate: mock HTTP server receives 0 requests and secret store receives 0 reads.
    let (base_url, recorded, shutdown) = start_mock_http_server(vec![]).await;
    let spy = Arc::new(SpySecretStore::new("cloud-key", "sk-secret-do-not-read"));

    for ptype in [
        AiProviderType::Anthropic,
        AiProviderType::OpenAi,
        AiProviderType::Gemini,
        AiProviderType::OpenAiCompat,
    ] {
        let provider = CloudApiProvider::new(
            format!("cloud-{ptype:?}"),
            ptype,
            Some(base_url.clone()),
            "test-model".to_string(),
            "cloud-key".to_string(),
            Arc::clone(&spy) as Arc<dyn SecretStore>,
            false,
        )
        .unwrap()
        .with_vision(true);

        let err = provider.generate_corner(&req, 0.4).await.unwrap_err();
        assert!(
            matches!(err, CoachError::ConsentRequired(_)),
            "expected ConsentRequired for {ptype:?}, got {err:?}"
        );
    }

    let _ = shutdown.send(());
    assert_eq!(spy.read_count(), 0, "must not read secret store without consent");
    assert!(
        recorded.lock().unwrap().is_empty(),
        "must not perform HTTP request without consent"
    );
}

#[tokio::test]
async fn ollama_provider_sends_images_and_json_schema() {
    let content = valid_korean_json("Red", "ev-red-1");
    let response_body = serde_json::json!({
        "model": "gemma4:e4b",
        "message": {
            "role": "assistant",
            "content": content
        },
        "done": true
    })
    .to_string();

    let (base_url, recorded, shutdown) =
        start_mock_http_server(vec![(200, response_body)]).await;
    let req = sample_request(Corner::Red, "ev-red-1", true);
    let expected_b64 = BASE64_STANDARD.encode(&req.keyframe_jpegs[0]);

    let provider = OllamaProvider::new("ollama-local", base_url, "gemma4:e4b", true).unwrap();
    let out = provider.generate_corner(&req, 0.35).await.unwrap();
    let _ = shutdown.send(());

    assert!(out.contains("\"corner\": \"Red\""));
    let requests = recorded.lock().unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "POST");
    assert_eq!(requests[0].target, "/api/chat");

    let payload: Value = serde_json::from_str(&requests[0].body).unwrap();
    assert_eq!(payload["model"], "gemma4:e4b");
    assert_eq!(payload["stream"], false);
    assert!(payload["format"].is_object(), "format must contain JSON schema object");
    assert!(payload["format"]["properties"]["corner"].is_object());
    assert_eq!(payload["options"]["num_ctx"], 16384);
    assert!((payload["options"]["temperature"].as_f64().unwrap() - 0.35).abs() < 1e-4);

    let images = payload["messages"][1]["images"]
        .as_array()
        .expect("user message must include base64 images");
    assert_eq!(images.len(), 1);
    assert_eq!(images[0], expected_b64);
}

#[tokio::test]
async fn managed_llama_server_supports_standard_and_dory_modes() {
    // 1. Validate spawn args for standard vision mode and experimental Dory mode.
    let std_args = build_llama_server_args(&LlamaServerSpawnConfig {
        llama_bin: "/bin/llama-server".into(),
        model_path: "/models/gemma4-e4b.gguf".into(),
        mmproj_path: Some("/models/gemma4-mmproj.gguf".into()),
        host: "127.0.0.1".to_string(),
        port: 18080,
        ctx_size: 16384,
        dory_loop_count: None,
    })
    .unwrap();
    assert!(std_args.windows(2).any(|w| w == ["--ctx-size", "16384"]));
    assert!(std_args.windows(2).any(|w| w == ["--mmproj", "/models/gemma4-mmproj.gguf"]));

    let dory_args = build_llama_server_args(&LlamaServerSpawnConfig {
        llama_bin: "/custom/dory-llama-server".into(),
        model_path: "/models/dory2-4b.gguf".into(),
        mmproj_path: Some("/ignored/mmproj.gguf".into()),
        host: "127.0.0.1".to_string(),
        port: 18081,
        ctx_size: 16384,
        dory_loop_count: Some(4),
    })
    .unwrap();
    assert!(dory_args.windows(2).any(|w| w == ["--loop-count", "4"]));
    assert!(!dory_args.contains(&"--mmproj".to_string()));

    assert!(build_llama_server_args(&LlamaServerSpawnConfig {
        llama_bin: "/custom/dory-llama-server".into(),
        model_path: "/models/dory2-4b.gguf".into(),
        mmproj_path: None,
        host: "127.0.0.1".to_string(),
        port: 18081,
        ctx_size: 16384,
        dory_loop_count: Some(3),
    })
    .is_err());

    // 2. Validate Dory HTTP request payload: text-only, loop_count, initial temp=1.0 & top_p=0.95, retry temp=0.4.
    let ok_resp = serde_json::json!({
        "choices": [{
            "message": { "role": "assistant", "content": valid_korean_json("Red", "ev-red-1") }
        }]
    })
    .to_string();
    let (base_url, recorded, shutdown) =
        start_mock_http_server(vec![(200, ok_resp.clone()), (200, ok_resp)]).await;

    let dory = ManagedLlamaServerProvider::from_base_url(
        "dory-exp",
        base_url,
        "dory2.0-4b",
        false,
        Some(2),
    )
    .unwrap();
    assert!(!dory.supports_vision());
    assert!((dory.preferred_initial_temperature() - 1.0).abs() < 1e-6);

    let req = sample_request(Corner::Red, "ev-red-1", true);
    let _ = dory
        .generate_corner(&req, dory.preferred_initial_temperature())
        .await
        .unwrap();
    let _ = dory.generate_corner(&req, 0.4).await.unwrap();
    let _ = shutdown.send(());

    let requests = recorded.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].target, "/v1/chat/completions");

    let first: Value = serde_json::from_str(&requests[0].body).unwrap();
    assert_eq!(first["loop_count"], 2);
    assert!((first["temperature"].as_f64().unwrap() - 1.0).abs() < 1e-4);
    assert!((first["top_p"].as_f64().unwrap() - 0.95).abs() < 1e-4);
    assert!(first["messages"][1]["content"].is_string(), "Dory must send text-only string content");
    assert!(
        first["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains("jab→잽"),
        "Dory mode must auto-enable Korean boxing glossary"
    );

    let second: Value = serde_json::from_str(&requests[1].body).unwrap();
    assert!((second["temperature"].as_f64().unwrap() - 0.4).abs() < 1e-4);
}

#[tokio::test]
async fn cloud_api_provider_sends_multimodal_payload_and_uses_secret_store() {
    let content = valid_korean_json("Red", "ev-red-1");
    let anthropic_resp = serde_json::json!({
        "content": [{ "type": "text", "text": content }]
    })
    .to_string();
    let openai_resp = serde_json::json!({
        "choices": [{ "message": { "content": content } }]
    })
    .to_string();
    let gemini_resp = serde_json::json!({
        "candidates": [{ "content": { "parts": [{ "text": content }] } }]
    })
    .to_string();

    let (base_url, recorded, shutdown) = start_mock_http_server(vec![
        (200, anthropic_resp),
        (200, openai_resp),
        (200, gemini_resp),
    ])
    .await;

    let store = Arc::new(MemorySecretStore::new());
    store.set_secret("anthropic", "sk-ant-test").unwrap();
    store.set_secret("openai", "sk-oai-test").unwrap();
    store.set_secret("gemini", "sk-gem-test").unwrap();

    let req = sample_request(Corner::Red, "ev-red-1", true);
    let expected_b64 = BASE64_STANDARD.encode(&req.keyframe_jpegs[0]);

    let ant = CloudApiProvider::new(
        "ant",
        AiProviderType::Anthropic,
        Some(base_url.clone()),
        "claude-sonnet".to_string(),
        "anthropic".to_string(),
        Arc::clone(&store) as Arc<dyn SecretStore>,
        true,
    )
    .unwrap()
    .with_vision(true);
    ant.generate_corner(&req, 0.3).await.unwrap();

    let oai = CloudApiProvider::new(
        "oai",
        AiProviderType::OpenAi,
        Some(base_url.clone()),
        "gpt-4o".to_string(),
        "openai".to_string(),
        Arc::clone(&store) as Arc<dyn SecretStore>,
        true,
    )
    .unwrap()
    .with_vision(true);
    oai.generate_corner(&req, 0.3).await.unwrap();

    let gem = CloudApiProvider::new(
        "gem",
        AiProviderType::Gemini,
        Some(base_url),
        "gemini-2.5-flash".to_string(),
        "gemini".to_string(),
        Arc::clone(&store) as Arc<dyn SecretStore>,
        true,
    )
    .unwrap()
    .with_vision(true);
    gem.generate_corner(&req, 0.3).await.unwrap();
    let _ = shutdown.send(());

    let requests = recorded.lock().unwrap();
    assert_eq!(requests.len(), 3);

    // Anthropic
    assert_eq!(requests[0].target, "/v1/messages");
    assert_eq!(requests[0].headers.get("x-api-key").map(String::as_str), Some("sk-ant-test"));
    let ant_body: Value = serde_json::from_str(&requests[0].body).unwrap();
    assert_eq!(ant_body["messages"][0]["content"][0]["source"]["data"], expected_b64);

    // OpenAI
    assert_eq!(requests[1].target, "/v1/chat/completions");
    assert_eq!(
        requests[1].headers.get("authorization").map(String::as_str),
        Some("Bearer sk-oai-test")
    );
    let oai_body: Value = serde_json::from_str(&requests[1].body).unwrap();
    assert!(oai_body["response_format"]["json_schema"]["schema"].is_object());
    assert!(oai_body["messages"][1]["content"][1]["image_url"]["url"]
        .as_str()
        .unwrap()
        .ends_with(&expected_b64));

    // Gemini (API key via header, never in URL query string)
    assert_eq!(
        requests[2].target,
        "/v1beta/models/gemini-2.5-flash:generateContent"
    );
    assert!(!requests[2].target.contains("sk-gem-test"));
    assert_eq!(
        requests[2].headers.get("x-goog-api-key").map(String::as_str),
        Some("sk-gem-test")
    );
    let gem_body: Value = serde_json::from_str(&requests[2].body).unwrap();
    assert_eq!(gem_body["contents"][0]["parts"][1]["inlineData"]["data"], expected_b64);
}

#[tokio::test]
async fn discover_providers_includes_rule_coach_and_detects_local_and_secrets() {
    let ollama_tags = serde_json::json!({
        "models": [{ "name": "gemma4:e4b" }]
    })
    .to_string();
    let lm_models = serde_json::json!({
        "data": [{ "id": "qwen3-vl-8b" }]
    })
    .to_string();

    let (ollama_url, _, ollama_stop) = start_mock_http_server(vec![(200, ollama_tags)]).await;
    let (lm_url, _, lm_stop) = start_mock_http_server(vec![(200, lm_models)]).await;

    let store = MemorySecretStore::new();
    store.set_secret("anthropic", "sk-configured").unwrap();

    let temp = tempfile::NamedTempFile::new().unwrap();
    let discovered = discover_providers_with_endpoints(
        &store,
        Some(temp.path()),
        &ollama_url,
        &lm_url,
    )
    .await;

    let _ = ollama_stop.send(());
    let _ = lm_stop.send(());

    let ollama = discovered
        .iter()
        .find(|p| p.provider_type == AiProviderType::Ollama)
        .expect("ollama entry expected");
    assert_eq!(ollama.status, "running");
    assert!(ollama.supports_vision);
    assert_eq!(ollama.models, vec!["gemma4:e4b"]);

    let lm = discovered
        .iter()
        .find(|p| p.provider_type == AiProviderType::LmStudio)
        .expect("lm studio entry expected");
    assert_eq!(lm.status, "running");
    assert!(lm.supports_vision);
    assert_eq!(lm.models, vec!["qwen3-vl-8b"]);

    let dory = discovered
        .iter()
        .find(|p| p.provider_type == AiProviderType::LocalGguf)
        .expect("dory entry expected");
    assert!(dory.experimental);
    assert!(!dory.supports_vision);
    assert_eq!(dory.status, "configured");

    let anthropic = discovered
        .iter()
        .find(|p| p.provider_type == AiProviderType::Anthropic)
        .expect("anthropic entry expected");
    assert_eq!(anthropic.status, "configured");

    let openai = discovered
        .iter()
        .find(|p| p.provider_type == AiProviderType::OpenAi)
        .expect("openai entry expected");
    assert_eq!(openai.status, "key_missing");

    assert!(discovered
        .iter()
        .any(|p| p.provider_type == AiProviderType::Rule && p.status == "available"));
}

#[tokio::test]
async fn orchestrator_short_circuits_fatal_provider_error() {
    let red = sample_request(Corner::Red, "ev-red-1", false);
    let blue = sample_request(Corner::Blue, "ev-blue-1", false);
    let valid_events: HashSet<String> = ["ev-red-1", "ev-blue-1"]
        .into_iter()
        .map(String::from)
        .collect();
    let valid_catalog: HashSet<String> = ["high_guard"].into_iter().map(String::from).collect();

    for err_label in ["provider", "consent"] {
        let err = if err_label == "provider" {
            CoachError::Provider("HTTP 401 unauthorized".to_string())
        } else {
            CoachError::ConsentRequired("cloud-test".to_string())
        };
        let mock = MockProvider::new(
            "mock-fatal",
            vec![
                Err(err),
                Err(CoachError::Provider("must not be called again".to_string())),
            ],
        );

        let result = CoachOrchestrator::default()
            .generate_dual_corner(&mock, &red, &blue, &DeterministicRuleCoach)
            .await;

        assert_eq!(
            mock.recorded_calls().len(),
            1,
            "{err_label} fatal error must short-circuit immediately on first attempt"
        );
        assert!(result.fell_back_to_rule);
        assert!(result.language_check_passed);
        assert_eq!(result.used_provider_id, "rule_coach");
        assert_eq!(result.report.red.corner, Corner::Red);
        assert_eq!(result.report.blue.corner, Corner::Blue);
        validate_report_refs(&result.report, &valid_events, &valid_catalog)
            .expect("fatal fallback report must pass validate_report_refs");
    }
}

#[tokio::test]
async fn cli_args_have_no_newlines_and_pipe_prompt_via_stdin() {
    for tool in [CliTool::Claude, CliTool::Codex, CliTool::Gemini] {
        for model in [None, Some("test-model".to_string())] {
            let cli = CliCoachProvider::new("cli-test", tool, None, model, true);
            let args = cli.build_cli_args();
            for arg in &args {
                assert!(
                    !arg.contains('\n') && !arg.contains('\r'),
                    "arg {arg:?} for {tool:?} must not contain newlines"
                );
            }
        }
    }

    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::TempDir::new().unwrap();
        let script_path = dir.path().join("fake-cli.sh");
        {
            let mut file = std::fs::File::create(&script_path).unwrap();
            writeln!(
                file,
                "#!/bin/sh\nprintf 'ARGS=[%s]\\n' \"$*\"\ncat\n"
            )
            .unwrap();
            file.sync_all().unwrap();
        }
        let mut perms = std::fs::metadata(&script_path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms).unwrap();

        let cli = CliCoachProvider::new(
            "cli-fake",
            CliTool::Claude,
            Some(script_path),
            None,
            true,
        );
        let req = sample_request(Corner::Red, "ev-red-1", true);
        let out = cli.generate_corner(&req, 0.4).await.unwrap();

        assert!(out.contains("ARGS=[-p --output-format text]"), "unexpected stdout: {out}");
        assert!(out.contains("ev-red-1"), "stdin prompt must contain event ID");
        assert!(
            out.contains("첨부된 키프레임 이미지는 없으므로"),
            "CLI prompt must reflect text-only mode"
        );
    }
}

#[tokio::test]
async fn cli_rejects_malicious_model_names_and_handles_large_stdout_without_deadlock() {
    let req = sample_request(Corner::Red, "ev-red-1", false);
    for bad in ["", "   ", "--dangerously-skip-permissions", "-m", "foo;rm -rf /", "a b", "bad\narg", "a&b", "a|b", "$(id)"] {
        let cli = CliCoachProvider::new(
            "cli-bad",
            CliTool::Claude,
            Some(std::path::PathBuf::from("nonexistent-cli-bin")),
            Some(bad.to_string()),
            true,
        );
        let err = cli.generate_corner(&req, 0.3).await.unwrap_err();
        assert!(
            err.to_string().contains("CLI model name"),
            "expected model validation error for {bad:?}, got: {err}"
        );
    }

    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::TempDir::new().unwrap();

        // 1. Child writes >128KB to stdout while also reading stdin (would deadlock if stdin wait precedes stdout drain).
        let big_script = dir.path().join("big-stdout.sh");
        {
            let mut file = std::fs::File::create(&big_script).unwrap();
            writeln!(
                file,
                "#!/bin/sh\nawk 'BEGIN{{for(i=0;i<20000;i++) printf \"0123456789\"}}'\ncat >/dev/null\n"
            )
            .unwrap();
            file.sync_all().unwrap();
        }
        let mut perms = std::fs::metadata(&big_script).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&big_script, perms).unwrap();

        let cli_big = CliCoachProvider::new(
            "cli-big",
            CliTool::Claude,
            Some(big_script),
            Some("claude-sonnet-4".to_string()),
            true,
        )
        .with_timeout(std::time::Duration::from_secs(5));
        let out = cli_big.generate_corner(&req, 0.3).await.unwrap();
        assert_eq!(out.len(), 200_000);

        // 2. Large stderr is truncated in the returned error message.
        let err_script = dir.path().join("big-stderr.sh");
        {
            let mut file = std::fs::File::create(&err_script).unwrap();
            writeln!(
                file,
                "#!/bin/sh\nawk 'BEGIN{{for(i=0;i<100;i++) printf \"ERR-123456\"}}' >&2\nexit 1\n"
            )
            .unwrap();
            file.sync_all().unwrap();
        }
        let mut perms2 = std::fs::metadata(&err_script).unwrap().permissions();
        perms2.set_mode(0o755);
        std::fs::set_permissions(&err_script, perms2).unwrap();

        let cli_err = CliCoachProvider::new(
            "cli-err",
            CliTool::Claude,
            Some(err_script),
            None,
            true,
        );
        let err = cli_err.generate_corner(&req, 0.3).await.unwrap_err();
        let msg = err.to_string();
        assert!(msg.ends_with("..."), "expected truncated stderr error, got len={}: {msg}", msg.len());
        assert!(msg.len() < 400, "expected bounded stderr error, got len={}", msg.len());
    }
}

#[tokio::test]
async fn ollama_model_matrix_end_to_end_through_orchestrator() {
    let models = [
        ("gemma4:e4b", true, None, false),
        ("gemma4:12b", true, None, false),
        ("qwen3.5:9b", true, None, false),
        ("qwen3-vl:8b", true, None, false),
        (
            "nemotron-3.5-bolt:4b",
            false,
            Some("네모트론 사고 과정"),
            true,
        ),
    ];

    for (model, vision, thinking_field, inline_think) in models {
        let mut red_content = valid_korean_json("Red", "ev-red-1");
        let mut blue_content = valid_korean_json("Blue", "ev-blue-1");
        if inline_think {
            red_content = format!("<think>\n홍코너 추론\n</think>\n{red_content}");
            blue_content = format!("<think>\n청코너 추론\n</think>\n{blue_content}");
        }
        let make_resp = |content: String| {
            let mut msg = serde_json::json!({
                "role": "assistant",
                "content": content,
            });
            if let Some(t) = thinking_field {
                msg["thinking"] = serde_json::json!(t);
            }
            serde_json::json!({
                "model": model,
                "message": msg,
                "done": true
            })
            .to_string()
        };

        let (base_url, recorded, shutdown) =
            start_mock_http_server(vec![(200, make_resp(red_content)), (200, make_resp(blue_content))])
                .await;
        let provider = OllamaProvider::new("ollama-matrix", base_url, model, vision).unwrap();
        let red = sample_request(Corner::Red, "ev-red-1", true);
        let blue = sample_request(Corner::Blue, "ev-blue-1", true);

        let result = CoachOrchestrator::default()
            .generate_dual_corner(&provider, &red, &blue, &DeterministicRuleCoach)
            .await;
        let _ = shutdown.send(());

        assert!(!result.fell_back_to_rule, "model {model} fell back to rule");
        assert!(result.language_check_passed, "model {model} failed Hangul check");
        assert_eq!(result.used_model, model);

        let valid_events: HashSet<String> = ["ev-red-1", "ev-blue-1"]
            .into_iter()
            .map(String::from)
            .collect();
        let valid_catalog: HashSet<String> = ["high_guard"].into_iter().map(String::from).collect();
        validate_report_refs(&result.report, &valid_events, &valid_catalog)
            .unwrap_or_else(|e| panic!("model {model} invalid refs: {e:?}"));

        let requests = recorded.lock().unwrap();
        assert_eq!(requests.len(), 2, "model {model} should run 2 corner passes");
        for req in requests.iter() {
            let payload: Value = serde_json::from_str(&req.body).unwrap();
            assert_eq!(payload["model"], model);
            assert_eq!(
                payload["messages"][1].get("images").is_some(),
                vision,
                "model {model} vision mismatch"
            );
        }

        if inline_think {
            let think = result.think_excerpt.expect("nemotron think_excerpt expected");
            assert!(think.contains("홍코너 추론"));
            assert!(think.contains("청코너 추론"));
        }
    }

    // Also verify message.thinking field alone is captured when content has no <think> tags.
    let (base_url, _, shutdown) = start_mock_http_server(vec![
        (
            200,
            serde_json::json!({
                "model": "nemotron-3.5-bolt:4b",
                "message": {
                    "role": "assistant",
                    "thinking": "별도 필드 사고 홍코너",
                    "content": valid_korean_json("Red", "ev-red-1")
                },
                "done": true
            })
            .to_string(),
        ),
        (
            200,
            serde_json::json!({
                "model": "nemotron-3.5-bolt:4b",
                "message": {
                    "role": "assistant",
                    "thinking": "별도 필드 사고 청코너",
                    "content": valid_korean_json("Blue", "ev-blue-1")
                },
                "done": true
            })
            .to_string(),
        ),
    ])
    .await;
    let provider =
        OllamaProvider::new("ollama-nemotron", base_url, "nemotron-3.5-bolt:4b", false).unwrap();
    let res = CoachOrchestrator::default()
        .generate_dual_corner(
            &provider,
            &sample_request(Corner::Red, "ev-red-1", false),
            &sample_request(Corner::Blue, "ev-blue-1", false),
            &DeterministicRuleCoach,
        )
        .await;
    let _ = shutdown.send(());
    assert!(!res.fell_back_to_rule);
    let excerpt = res.think_excerpt.expect("thinking field must populate think_excerpt");
    assert!(excerpt.contains("별도 필드 사고 홍코너"));
    assert!(excerpt.contains("별도 필드 사고 청코너"));
}

#[tokio::test]
async fn lm_studio_provider_vision_and_json_schema_fallback() {
    let red_ok = serde_json::json!({
        "choices": [{ "message": { "content": valid_korean_json("Red", "ev-red-1") } }]
    })
    .to_string();
    let blue_ok = serde_json::json!({
        "choices": [{ "message": { "content": valid_korean_json("Blue", "ev-blue-1") } }]
    })
    .to_string();

    let (base_url, recorded, shutdown) = start_mock_http_server(vec![
        (400, r#"{"error":"response_format json_schema unsupported"}"#.to_string()),
        (200, red_ok),
        (422, r#"{"error":"schema rejected"}"#.to_string()),
        (200, blue_ok),
    ])
    .await;

    let provider =
        boxing_coach::LmStudioProvider::new("lm-local", base_url, "qwen3.5-9b", false)
            .unwrap()
            .with_vision(true);
    assert_eq!(provider.provider_type(), AiProviderType::LmStudio);
    assert!(provider.supports_vision());

    let red = sample_request(Corner::Red, "ev-red-1", true);
    let blue = sample_request(Corner::Blue, "ev-blue-1", true);
    let expected_b64 = BASE64_STANDARD.encode(&red.keyframe_jpegs[0]);

    let result = CoachOrchestrator::default()
        .generate_dual_corner(&provider, &red, &blue, &DeterministicRuleCoach)
        .await;
    let _ = shutdown.send(());

    assert!(!result.fell_back_to_rule);
    assert!(result.language_check_passed);
    assert_eq!(result.used_provider_id, "lm-local");
    assert_eq!(result.used_model, "qwen3.5-9b");
    let valid_events: HashSet<String> = ["ev-red-1", "ev-blue-1"]
        .into_iter()
        .map(String::from)
        .collect();
    let valid_catalog: HashSet<String> = ["high_guard"].into_iter().map(String::from).collect();
    validate_report_refs(&result.report, &valid_events, &valid_catalog).unwrap();

    let requests = recorded.lock().unwrap();
    assert_eq!(requests.len(), 4);
    for req in requests.iter() {
        assert_eq!(req.target, "/v1/chat/completions");
        assert!(
            !req.headers.contains_key("authorization"),
            "LM Studio must remain keyless"
        );
    }
    let r0: Value = serde_json::from_str(&requests[0].body).unwrap();
    let r1: Value = serde_json::from_str(&requests[1].body).unwrap();
    let r2: Value = serde_json::from_str(&requests[2].body).unwrap();
    let r3: Value = serde_json::from_str(&requests[3].body).unwrap();
    assert_eq!(r0["response_format"]["type"], "json_schema");
    assert_eq!(r1["response_format"]["type"], "json_object");
    assert_eq!(r2["response_format"]["type"], "json_schema");
    assert_eq!(r3["response_format"]["type"], "json_object");
    assert!(r0["messages"][1]["content"][1]["image_url"]["url"]
        .as_str()
        .unwrap()
        .ends_with(&expected_b64));
}

#[cfg(unix)]
fn write_mock_llama_server_script(dir: &std::path::Path) -> std::path::PathBuf {
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;

    let script = dir.join("mock-llama-server.py");
    let code = r#"#!/usr/bin/env python3
import http.server
import json
import os
import sys

args = sys.argv[1:]
def opt(flag, default=None):
    if flag in args:
        return args[args.index(flag) + 1]
    return default

host = opt("--host", "127.0.0.1")
port = int(opt("--port", "18080"))
log_path = os.environ.get("MOCK_LLAMA_LOG")
pid_path = os.environ.get("MOCK_LLAMA_PID")

if pid_path:
    with open(pid_path, "w") as f:
        f.write(str(os.getpid()))
if log_path:
    with open(log_path, "a") as f:
        f.write(json.dumps({"event": "start", "args": args}) + "\n")

def make_report(corner, ev_id):
    return {
        "corner": corner,
        "summary_ko": "전반적으로 잽 운영은 안정적이었으나 근접 교환 직후 반대손 가드 복귀가 늦었습니다.",
        "offense_review_ko": "거리 탐색용 잽과 스트레이트 연결이 좋았으며 연타 후 팔 회수 속도를 더 끌어올릴 필요가 있습니다.",
        "defense_review_ko": "중거리 가드 유지율은 무난하지만 훅 대응 직전 턱 높이가 올라가는 경향이 보였습니다.",
        "strengths": [{
            "title_ko": "안정적인 잽 리듬",
            "detail_ko": "초반 구간에서 앞손 잽으로 거리를 꾸준히 조절하며 주도권을 잡았습니다.",
            "solution_ko": "현재 리듬을 유지하며 투잽 이후 측면 스텝을 덧붙여 보세요.",
            "event_ids": [ev_id],
        }],
        "weaknesses": [{
            "title_ko": "반대손 가드 드롭",
            "detail_ko": "스트레이트를 뻗은 직후 반대손이 턱 아래로 내려가 안면 노출이 발생했습니다.",
            "solution_ko": "미트 훈련 시 반대손을 볼에 고정하고 직선 회수를 반복하세요.",
            "event_ids": [ev_id],
        }],
        "drills": [{
            "category": "방어",
            "name_ko": "거울 앞 반대손 가드 고정 드릴",
            "sets_rounds": "3라운드 × 2분",
            "focus_ko": "펀치 순간 반대손 위치를 확인하고 턱 높이를 낮게 유지합니다.",
        }],
        "missions": [{
            "title_ko": "가드 드롭률 줄이기",
            "metric_key": "guard_drop_rate",
            "operator": "Lte",
            "target_value": 10.0,
            "baseline_value": 15.4,
        }],
        "role_model_ids": ["high_guard"],
    }

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *a):
        pass
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
        else:
            self.send_response(404)
            self.end_headers()
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        body = json.loads(raw)
        if log_path:
            with open(log_path, "a") as f:
                f.write(json.dumps({"event": "chat", "body": body}) + "\n")
        if body.get("response_format", {}).get("type") == "json_schema":
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"json_schema unsupported"}')
            return
        msg_str = json.dumps(body.get("messages", []), ensure_ascii=False)
        if "ev-blue-1" in msg_str:
            report = make_report("Blue", "ev-blue-1")
        else:
            report = make_report("Red", "ev-red-1")
        resp = json.dumps({
            "choices": [{
                "message": {"role": "assistant", "content": json.dumps(report, ensure_ascii=False)}
            }]
        }, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

server = http.server.HTTPServer((host, port), Handler)
server.serve_forever()
"#;
    let mut f = std::fs::File::create(&script).unwrap();
    f.write_all(code.as_bytes()).unwrap();
    f.sync_all().unwrap();
    let mut perms = std::fs::metadata(&script).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&script, perms).unwrap();
    script
}

#[cfg(unix)]
fn pick_free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

#[cfg(unix)]
async fn wait_for_pid_exit(pid: i32) -> bool {
    for _ in 0..40 {
        let status = std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        let alive = status.is_ok_and(|s| s.success());
        if !alive {
            return true;
        }
        // Check zombie state on Linux: /proc/<pid>/stat state 'Z' counts as exited.
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            if let Some(after_comm) = stat.rsplit_once(") ").map(|(_, rest)| rest) {
                if after_comm.starts_with('Z') {
                    return true;
                }
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    false
}

#[cfg(unix)]
#[tokio::test]
async fn managed_llama_server_spawn_lifecycle_gemma_and_dory_loops() {
    let dir = tempfile::TempDir::new().unwrap();
    let script = write_mock_llama_server_script(dir.path());
    let model_file = dir.path().join("model.gguf");
    let mmproj_file = dir.path().join("mmproj.gguf");
    std::fs::write(&model_file, b"gguf").unwrap();
    std::fs::write(&mmproj_file, b"mmproj").unwrap();

    // Wrapper scripts inject unique log/pid paths so no process-wide env mutation is needed.
    let cases: Vec<(Option<u8>, Option<std::path::PathBuf>, &str)> = vec![
        (None, Some(mmproj_file.clone()), "gemma4-e4b"),
        (Some(1), None, "dory2.0-4b"),
        (Some(2), None, "dory2.0-4b"),
        (Some(4), None, "dory2.0-4b"),
    ];

    let valid_events: HashSet<String> = ["ev-red-1", "ev-blue-1"]
        .into_iter()
        .map(String::from)
        .collect();
    let valid_catalog: HashSet<String> = ["high_guard"].into_iter().map(String::from).collect();

    for (idx, (loop_count, mmproj, model_name)) in cases.into_iter().enumerate() {
        use std::io::Write;
        use std::os::unix::fs::PermissionsExt;

        let log_path = dir.path().join(format!("llama-{idx}.jsonl"));
        let pid_path = dir.path().join(format!("llama-{idx}.pid"));
        let wrapper = dir.path().join(format!("wrap-{idx}.sh"));
        {
            let mut f = std::fs::File::create(&wrapper).unwrap();
            writeln!(
                f,
                "#!/bin/sh\nMOCK_LLAMA_LOG='{}' MOCK_LLAMA_PID='{}' exec python3 '{}' \"$@\"",
                log_path.display(),
                pid_path.display(),
                script.display()
            )
            .unwrap();
            f.sync_all().unwrap();
        }
        let mut perms = std::fs::metadata(&wrapper).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&wrapper, perms).unwrap();

        let port = pick_free_port();
        let provider = ManagedLlamaServerProvider::spawn(
            format!("managed-{idx}"),
            model_name,
            LlamaServerSpawnConfig {
                llama_bin: wrapper,
                model_path: model_file.clone(),
                mmproj_path: mmproj,
                host: "127.0.0.1".to_string(),
                port,
                ctx_size: 16384,
                dory_loop_count: loop_count,
            },
        )
        .await
        .expect("spawn mock llama-server");

        assert_eq!(provider.supports_vision(), loop_count.is_none());
        let red = sample_request(Corner::Red, "ev-red-1", true);
        let blue = sample_request(Corner::Blue, "ev-blue-1", true);
        let result = CoachOrchestrator::default()
            .generate_dual_corner(&provider, &red, &blue, &DeterministicRuleCoach)
            .await;

        assert!(!result.fell_back_to_rule, "case loop={loop_count:?} fell back");
        assert!(result.language_check_passed);
        validate_report_refs(&result.report, &valid_events, &valid_catalog).unwrap();

        let pid: i32 = std::fs::read_to_string(&pid_path)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        drop(provider);
        assert!(
            wait_for_pid_exit(pid).await,
            "mock llama-server pid {pid} (loop={loop_count:?}) leaked after drop"
        );

        let lines: Vec<Value> = std::fs::read_to_string(&log_path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let start_args: Vec<String> = lines[0]["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let chat_bodies: Vec<&Value> = lines
            .iter()
            .filter(|l| l["event"] == "chat")
            .map(|l| &l["body"])
            .collect();
        assert_eq!(
            chat_bodies.len(),
            4,
            "expected 4 requests (2 corners x json_schema 400 -> json_object fallback)"
        );
        assert_eq!(chat_bodies[0]["response_format"]["type"], "json_schema");
        assert_eq!(chat_bodies[1]["response_format"]["type"], "json_object");

        if let Some(lc) = loop_count {
            assert!(
                start_args
                    .windows(2)
                    .any(|w| w == ["--loop-count", &lc.to_string()]),
                "missing --loop-count {lc}: {start_args:?}"
            );
            assert!(!start_args.contains(&"--mmproj".to_string()));
            assert_eq!(chat_bodies[1]["loop_count"], lc);
            assert!((chat_bodies[1]["temperature"].as_f64().unwrap() - 1.0).abs() < 1e-4);
            assert!((chat_bodies[1]["top_p"].as_f64().unwrap() - 0.95).abs() < 1e-4);
            assert!(chat_bodies[1]["messages"][1]["content"].is_string());
        } else {
            assert!(start_args
                .windows(2)
                .any(|w| w == ["--mmproj", mmproj_file.to_str().unwrap()]));
            assert!(!start_args.contains(&"--loop-count".to_string()));
            assert!(chat_bodies[1]["messages"][1]["content"].is_array());
        }
    }
}

#[tokio::test]
async fn cli_all_three_tools_end_to_end_and_extra_model_chars_rejected() {
    let req = sample_request(Corner::Red, "ev-red-1", false);
    for bad in [
        "foo\"bar",
        "foo'bar",
        "foo!bar",
        "foo(bar",
        "foo)bar",
    ] {
        assert!(
            boxing_coach::validate_cli_model_name(bad).is_err(),
            "validate_cli_model_name must reject {bad:?}"
        );
        let cli = CliCoachProvider::new(
            "cli-bad",
            CliTool::Claude,
            Some(std::path::PathBuf::from("nonexistent-cli-bin")),
            Some(bad.to_string()),
            true,
        );
        let err = cli.generate_corner(&req, 0.3).await.unwrap_err();
        assert!(err.to_string().contains("CLI model name"));
    }

    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::TempDir::new().unwrap();
        let script = dir.path().join("mock-cli.py");
        let code = r#"#!/usr/bin/env python3
import json
import os
import sys

prompt = sys.stdin.read()
log_path = os.environ["MOCK_CLI_LOG"]
with open(log_path, "a") as f:
    f.write(json.dumps({"args": sys.argv[1:], "prompt": prompt}, ensure_ascii=False) + "\n")

if "ev-blue-1" in prompt:
    corner, ev_id = "Blue", "ev-blue-1"
else:
    corner, ev_id = "Red", "ev-red-1"

report = {
    "corner": corner,
    "summary_ko": "전반적으로 잽 운영은 안정적이었으나 근접 교환 직후 반대손 가드 복귀가 늦었습니다.",
    "offense_review_ko": "거리 탐색용 잽과 스트레이트 연결이 좋았으며 연타 후 팔 회수 속도를 더 끌어올릴 필요가 있습니다.",
    "defense_review_ko": "중거리 가드 유지율은 무난하지만 훅 대응 직전 턱 높이가 올라가는 경향이 보였습니다.",
    "strengths": [{
        "title_ko": "안정적인 잽 리듬",
        "detail_ko": "초반 구간에서 앞손 잽으로 거리를 꾸준히 조절하며 주도권을 잡았습니다.",
        "solution_ko": "현재 리듬을 유지하며 투잽 이후 측면 스텝을 덧붙여 보세요.",
        "event_ids": [ev_id],
    }],
    "weaknesses": [{
        "title_ko": "반대손 가드 드롭",
        "detail_ko": "스트레이트를 뻗은 직후 반대손이 턱 아래로 내려가 안면 노출이 발생했습니다.",
        "solution_ko": "미트 훈련 시 반대손을 볼에 고정하고 직선 회수를 반복하세요.",
        "event_ids": [ev_id],
    }],
    "drills": [{
        "category": "방어",
        "name_ko": "거울 앞 반대손 가드 고정 드릴",
        "sets_rounds": "3라운드 × 2분",
        "focus_ko": "펀치 순간 반대손 위치를 확인하고 턱 높이를 낮게 유지합니다.",
    }],
    "missions": [{
        "title_ko": "가드 드롭률 줄이기",
        "metric_key": "guard_drop_rate",
        "operator": "Lte",
        "target_value": 10.0,
        "baseline_value": 15.4,
    }],
    "role_model_ids": ["high_guard"],
}
print(json.dumps(report, ensure_ascii=False))
"#;
        {
            let mut f = std::fs::File::create(&script).unwrap();
            f.write_all(code.as_bytes()).unwrap();
            f.sync_all().unwrap();
        }
        let mut perms = std::fs::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script, perms).unwrap();

        let valid_events: HashSet<String> = ["ev-red-1", "ev-blue-1"]
            .into_iter()
            .map(String::from)
            .collect();
        let valid_catalog: HashSet<String> = ["high_guard"].into_iter().map(String::from).collect();

        for (tool, model, expected_args) in [
            (
                CliTool::Claude,
                "claude-sonnet-4",
                vec!["-p", "--output-format", "text", "--model", "claude-sonnet-4"],
            ),
            (
                CliTool::Codex,
                "o3",
                vec!["exec", "--skip-git-repo-check", "-m", "o3", "-"],
            ),
            (
                CliTool::Gemini,
                "gemini-2.5-pro",
                vec!["-m", "gemini-2.5-pro", "-p", "", "--output-format", "text"],
            ),
        ] {
            let log_path = dir.path().join(format!("cli-{}.jsonl", tool.binary_name()));
            let wrapper = dir.path().join(format!("wrap-{}.sh", tool.binary_name()));
            {
                let mut f = std::fs::File::create(&wrapper).unwrap();
                writeln!(
                    f,
                    "#!/bin/sh\nMOCK_CLI_LOG='{}' exec python3 '{}' \"$@\"",
                    log_path.display(),
                    script.display()
                )
                .unwrap();
                f.sync_all().unwrap();
            }
            let mut wp = std::fs::metadata(&wrapper).unwrap().permissions();
            wp.set_mode(0o755);
            std::fs::set_permissions(&wrapper, wp).unwrap();

            let cli = CliCoachProvider::new(
                format!("cli-{}", tool.binary_name()),
                tool,
                Some(wrapper),
                Some(model.to_string()),
                true,
            );
            let result = CoachOrchestrator::default()
                .generate_dual_corner(
                    &cli,
                    &sample_request(Corner::Red, "ev-red-1", true),
                    &sample_request(Corner::Blue, "ev-blue-1", true),
                    &DeterministicRuleCoach,
                )
                .await;

            assert!(!result.fell_back_to_rule, "{tool:?} fell back to rule");
            assert!(result.language_check_passed);
            validate_report_refs(&result.report, &valid_events, &valid_catalog).unwrap();

            let entries: Vec<Value> = std::fs::read_to_string(&log_path)
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
            assert_eq!(entries.len(), 2);
            let got_args: Vec<&str> = entries[0]["args"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect();
            assert_eq!(got_args, expected_args);
            assert!(entries[0]["prompt"].as_str().unwrap().contains("ev-red-1"));
            assert!(entries[1]["prompt"].as_str().unwrap().contains("ev-blue-1"));
        }
    }
}

#[tokio::test]
async fn cloud_api_reasoning_thinking_gemini_v1beta_and_compat_fallback() {
    let valid_events: HashSet<String> = ["ev-red-1", "ev-blue-1"]
        .into_iter()
        .map(String::from)
        .collect();
    let valid_catalog: HashSet<String> = ["high_guard"].into_iter().map(String::from).collect();
    let red = sample_request(Corner::Red, "ev-red-1", true);
    let blue = sample_request(Corner::Blue, "ev-blue-1", true);

    let store = Arc::new(MemorySecretStore::new());
    store.set_secret("anthropic", "sk-ant").unwrap();
    store.set_secret("openai", "sk-oai").unwrap();
    store.set_secret("gemini", "sk-gem").unwrap();
    store.set_secret("compat", "sk-compat").unwrap();

    // 1. Anthropic thinking blocks
    let ant_resp = |c: &str, ev: &str| {
        serde_json::json!({
            "content": [
                { "type": "thinking", "thinking": format!("앤트로픽 사고 {c}") },
                { "type": "text", "text": valid_korean_json(c, ev) }
            ]
        })
        .to_string()
    };
    let (ant_url, _, ant_stop) = start_mock_http_server(vec![
        (200, ant_resp("Red", "ev-red-1")),
        (200, ant_resp("Blue", "ev-blue-1")),
    ])
    .await;
    let ant = CloudApiProvider::new(
        "ant",
        AiProviderType::Anthropic,
        Some(ant_url),
        "claude-sonnet-4",
        "anthropic",
        Arc::clone(&store) as Arc<dyn SecretStore>,
        true,
    )
    .unwrap();
    let ant_res = CoachOrchestrator::default()
        .generate_dual_corner(&ant, &red, &blue, &DeterministicRuleCoach)
        .await;
    let _ = ant_stop.send(());
    assert!(!ant_res.fell_back_to_rule);
    validate_report_refs(&ant_res.report, &valid_events, &valid_catalog).unwrap();
    let ant_think = ant_res.think_excerpt.expect("anthropic thinking expected");
    assert!(ant_think.contains("앤트로픽 사고 Red"));
    assert!(ant_think.contains("앤트로픽 사고 Blue"));

    // 2. OpenAI reasoning_content
    let oai_resp = |c: &str, ev: &str| {
        serde_json::json!({
            "choices": [{
                "message": {
                    "reasoning_content": format!("오픈에이아이 추론 {c}"),
                    "content": valid_korean_json(c, ev)
                }
            }]
        })
        .to_string()
    };
    let (oai_url, _, oai_stop) = start_mock_http_server(vec![
        (200, oai_resp("Red", "ev-red-1")),
        (200, oai_resp("Blue", "ev-blue-1")),
    ])
    .await;
    let oai = CloudApiProvider::new(
        "oai",
        AiProviderType::OpenAi,
        Some(oai_url),
        "gpt-4o",
        "openai",
        Arc::clone(&store) as Arc<dyn SecretStore>,
        true,
    )
    .unwrap();
    let oai_res = CoachOrchestrator::default()
        .generate_dual_corner(&oai, &red, &blue, &DeterministicRuleCoach)
        .await;
    let _ = oai_stop.send(());
    assert!(!oai_res.fell_back_to_rule);
    validate_report_refs(&oai_res.report, &valid_events, &valid_catalog).unwrap();
    let oai_think = oai_res.think_excerpt.expect("openai reasoning expected");
    assert!(oai_think.contains("오픈에이아이 추론 Red"));
    assert!(oai_think.contains("오픈에이아이 추론 Blue"));

    // 3. Gemini with /v1beta base_url (no double /v1beta/v1beta) + thought:true + bad model_id rejection
    let gem_resp = |c: &str, ev: &str| {
        serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        { "text": format!("제미나이 사고 {c}"), "thought": true },
                        { "text": valid_korean_json(c, ev) }
                    ]
                }
            }]
        })
        .to_string()
    };
    let (gem_url, gem_rec, gem_stop) = start_mock_http_server(vec![
        (200, gem_resp("Red", "ev-red-1")),
        (200, gem_resp("Blue", "ev-blue-1")),
    ])
    .await;
    let gem = CloudApiProvider::new(
        "gem",
        AiProviderType::Gemini,
        Some(format!("{gem_url}/v1beta/")),
        "models/gemini-2.5-flash",
        "gemini",
        Arc::clone(&store) as Arc<dyn SecretStore>,
        true,
    )
    .unwrap();
    let gem_res = CoachOrchestrator::default()
        .generate_dual_corner(&gem, &red, &blue, &DeterministicRuleCoach)
        .await;
    let _ = gem_stop.send(());
    assert!(!gem_res.fell_back_to_rule);
    validate_report_refs(&gem_res.report, &valid_events, &valid_catalog).unwrap();
    let gem_think = gem_res.think_excerpt.expect("gemini thought expected");
    assert!(gem_think.contains("제미나이 사고 Red"));
    assert!(gem_think.contains("제미나이 사고 Blue"));
    for r in gem_rec.lock().unwrap().iter() {
        assert_eq!(r.target, "/v1beta/models/gemini-2.5-flash:generateContent");
        assert!(!r.target.contains("/v1beta/v1beta"));
    }

    for bad_id in [
        "",
        ".",
        "..",
        "models/",
        "a/b",
        "a\\b",
        "a%2fb",
        "a:b",
        "gemini:batchGenerateContent",
        "a?x=1",
        "a#frag",
        "a b",
        "a\nb",
        "a\x07b",
    ] {
        let bad_gem = CloudApiProvider::new(
            "gem-bad",
            AiProviderType::Gemini,
            Some("http://127.0.0.1:1".to_string()),
            bad_id,
            "gemini",
            Arc::clone(&store) as Arc<dyn SecretStore>,
            true,
        )
        .unwrap();
        let err = bad_gem.generate_corner(&red, 0.3).await.unwrap_err();
        assert!(
            err.to_string().contains("model_id"),
            "expected model_id error for {bad_id:?}, got: {err}"
        );
    }

    // 4. OpenAiCompat HTTP 400 json_schema -> json_object fallback
    let (compat_url, compat_rec, compat_stop) = start_mock_http_server(vec![
        (400, r#"{"error":"json_schema not supported"}"#.to_string()),
        (
            200,
            serde_json::json!({
                "choices": [{ "message": { "content": valid_korean_json("Red", "ev-red-1") } }]
            })
            .to_string(),
        ),
        (422, r#"{"error":"unsupported schema"}"#.to_string()),
        (
            200,
            serde_json::json!({
                "choices": [{ "message": { "content": valid_korean_json("Blue", "ev-blue-1") } }]
            })
            .to_string(),
        ),
    ])
    .await;
    let compat = CloudApiProvider::new(
        "compat",
        AiProviderType::OpenAiCompat,
        Some(compat_url),
        "local-compat-model",
        "compat",
        store,
        true,
    )
    .unwrap();
    let compat_res = CoachOrchestrator::default()
        .generate_dual_corner(&compat, &red, &blue, &DeterministicRuleCoach)
        .await;
    let _ = compat_stop.send(());
    assert!(!compat_res.fell_back_to_rule);
    validate_report_refs(&compat_res.report, &valid_events, &valid_catalog).unwrap();
    let creqs = compat_rec.lock().unwrap();
    assert_eq!(creqs.len(), 4);
    assert_eq!(
        serde_json::from_str::<Value>(&creqs[0].body).unwrap()["response_format"]["type"],
        "json_schema"
    );
    assert_eq!(
        serde_json::from_str::<Value>(&creqs[1].body).unwrap()["response_format"]["type"],
        "json_object"
    );
}

#[tokio::test]
async fn discovery_rejects_non_json_html_and_detects_qwen35_vision() {
    let store = MemorySecretStore::new();

    // Non-JSON 200 OK HTML and JSON without models/data keys -> unreachable
    let (html_ollama, _, stop1) =
        start_mock_http_server(vec![(200, "<html><body>not ollama</body></html>".to_string())])
            .await;
    let (html_lm, _, stop2) =
        start_mock_http_server(vec![(200, r#"{"status":"ok"}"#.to_string())]).await;
    let bad = discover_providers_with_endpoints(&store, None, &html_ollama, &html_lm).await;
    let _ = stop1.send(());
    let _ = stop2.send(());
    assert_eq!(
        bad.iter()
            .find(|p| p.provider_type == AiProviderType::Ollama)
            .unwrap()
            .status,
        "unreachable"
    );
    assert_eq!(
        bad.iter()
            .find(|p| p.provider_type == AiProviderType::LmStudio)
            .unwrap()
            .status,
        "unreachable"
    );

    // qwen3.5 and qwen-3.5 vision detection
    let (qwen_ollama, _, stop3) = start_mock_http_server(vec![(
        200,
        serde_json::json!({ "models": [{ "name": "qwen3.5:9b" }] }).to_string(),
    )])
    .await;
    let (qwen_lm, _, stop4) = start_mock_http_server(vec![(
        200,
        serde_json::json!({ "data": [{ "id": "qwen-3.5-9b" }] }).to_string(),
    )])
    .await;
    let good = discover_providers_with_endpoints(&store, None, &qwen_ollama, &qwen_lm).await;
    let _ = stop3.send(());
    let _ = stop4.send(());
    let o = good
        .iter()
        .find(|p| p.provider_type == AiProviderType::Ollama)
        .unwrap();
    let l = good
        .iter()
        .find(|p| p.provider_type == AiProviderType::LmStudio)
        .unwrap();
    assert_eq!(o.status, "running");
    assert!(o.supports_vision);
    assert_eq!(l.status, "running");
    assert!(l.supports_vision);
}

#[tokio::test]
async fn schema_fallback_skips_non_schema_400_and_preserves_initial_error() {
    let red = sample_request(Corner::Red, "ev-red-1", false);

    // Non-schema HTTP 400 must NOT retry and must return original body intact.
    let (url1, rec1, stop1) =
        start_mock_http_server(vec![(400, r#"{"error":"context length exceeded"}"#.to_string())])
            .await;
    let p1 = boxing_coach::LmStudioProvider::new("lm", url1, "qwen3.5-9b", false).unwrap();
    let err1 = p1.generate_corner(&red, 0.3).await.unwrap_err().to_string();
    let _ = stop1.send(());
    assert!(
        err1.contains("context length exceeded"),
        "expected original error intact, got: {err1}"
    );
    assert_eq!(
        rec1.lock().unwrap().len(),
        1,
        "non-schema 400 must not trigger json_object retry"
    );

    // Schema HTTP 400 followed by retry HTTP 500 must preserve initial error alongside retry error.
    let (url2, rec2, stop2) = start_mock_http_server(vec![
        (400, r#"{"error":"response_format json_schema unsupported"}"#.to_string()),
        (500, r#"{"error":"backend exploded"}"#.to_string()),
    ])
    .await;
    let p2 = boxing_coach::LmStudioProvider::new("lm", url2, "qwen3.5-9b", false).unwrap();
    let err2 = p2.generate_corner(&red, 0.3).await.unwrap_err().to_string();
    let _ = stop2.send(());
    assert_eq!(rec2.lock().unwrap().len(), 2, "schema 400 must retry once");
    assert!(err2.contains("backend exploded"), "missing retry error: {err2}");
    assert!(
        err2.contains("json_schema unsupported"),
        "missing initial error summary: {err2}"
    );
}

#[test]
fn is_loopback_http_url_allows_only_plain_http_loopback_hosts() {
    for allowed in [
        "http://127.0.0.1",
        "http://127.0.0.1:1234",
        "http://127.0.0.1:11434/v1",
        "http://localhost",
        "http://localhost:1234",
        "http://LOCALHOST:11434",
        "http://[::1]",
        "http://[::1]:1234",
    ] {
        assert!(
            boxing_coach::is_loopback_http_url(allowed),
            "expected loopback: {allowed}"
        );
    }

    for rejected in [
        "",
        "not-a-url",
        "https://127.0.0.1:1234",
        "https://localhost:1234",
        "http://192.168.1.50:1234",
        "http://example.com:1234",
        "http://127.0.0.1.evil.com:1234",
        "http://localhost.evil.com:1234",
        "http://127.0.0.1@evil.com:1234",
        "http://0.0.0.0:1234",
    ] {
        assert!(
            !boxing_coach::is_loopback_http_url(rejected),
            "expected non-loopback: {rejected}"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn managed_llama_spawn_rejects_port_conflict_when_child_exits() {
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.gguf");
    std::fs::write(&model, b"gguf").unwrap();

    // Occupy a port with a competing HTTP server returning valid JSON /health.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel::<()>();
    let srv = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                accepted = listener.accept() => {
                    if let Ok((mut stream, _)) = accepted {
                        let _ = read_http_request(&mut stream).await;
                        let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}";
                        let _ = tokio::io::AsyncWriteExt::write_all(&mut stream, resp.as_bytes()).await;
                    }
                }
            }
        }
    });

    // Simulate llama-server exiting after brief delay (e.g., bind failure).
    let bin = dir.path().join("llama-server");
    {
        let mut f = std::fs::File::create(&bin).unwrap();
        writeln!(f, "#!/bin/sh\nsleep 0.05\nexit 1").unwrap();
        f.sync_all().unwrap();
    }
    let mut perms = std::fs::metadata(&bin).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&bin, perms).unwrap();

    let res = ManagedLlamaServerProvider::spawn(
        "dory-test",
        "dory2.0-4b",
        LlamaServerSpawnConfig {
            llama_bin: bin,
            model_path: model,
            mmproj_path: None,
            host: "127.0.0.1".to_string(),
            port,
            ctx_size: 4096,
            dory_loop_count: Some(1),
        },
    )
    .await;
    let _ = stop_tx.send(());
    let _ = srv.await;

    let err = res.err().expect("port conflict exit must fail spawn").to_string();
    assert!(
        err.contains("exited"),
        "expected exit/port-conflict error, got: {err}"
    );
}

