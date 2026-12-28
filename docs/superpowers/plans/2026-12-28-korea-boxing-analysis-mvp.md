# KoreaBoxingAnalysis Phase 1 MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Windows x64 단일 포터블 실행 파일(`KoreaBoxingAnalysis.exe ≤ 40 MB`)로 동작하는 1:1 고정 카메라 스파링 영상 스켈레톤 정밀 분석·이중 코너 AI 코칭·자동 촬영일 캘린더 애플리케이션(Phase 1 MVP, M1–M4)을 구축한다.

**Architecture:** `rust-embed`로 React+TypeScript Web UI를 내장한 단일 Rust Axum 로컬 서버(`127.0.0.1`) 위에, 9개 Workspace 크레이트(`domain`, `storage`, `media`, `audio`, `vision`, `metrics`, `coach`, `server`, `app`)를 계층화한다. 오디오 타이머 검출 → `ort` 2.x(`load-dynamic`) YOLO-Pose + 발목 접지점 폴리곤 필터 + 코너 기둥 배정/역전파 + `.bpose` 캐시 → 생체역학/공수 0~100 점수 → `Google Gemma 4 E4B/12B` 기본 2패스 코너별 멀티모달 AI 코칭(실패 시 내장 룰 코치 폴백)을 직렬 GPU 스케줄러로 실행하며, Phase 2 서버 확장을 고려해 모든 DB 테이블에 `tenant_id`를 포함한다.

**Tech Stack:** Rust (`rustc 1.100+`, `cargo`), `axum`, `tokio`, `sqlx` (SQLite `WAL`), `ort` 2.x (`load-dynamic`), `rustfft`, `rmp-serde`, `zstd`, `rust-embed`, `keyring`, `rfd`, `reqwest`, `sha2`, `image`, 외부 `ffmpeg`/`ffprobe`, Node `v22` / `pnpm` (React + TypeScript + Vite).

**Spec:** [`docs/superpowers/specs/2026-12-28-korea-boxing-analysis-design.md`](../specs/2026-12-28-korea-boxing-analysis-design.md)

**Scope Check:** 본 계획은 Phase 1 MVP(`M1–M4`, `FR-01`~`FR-13`, `NFR-01`~`NFR-07`, MVP 부가 기능 4종)를 완결한다. Phase 2(`M5`: `V1.1` Before/After 분할 비교·드릴 타이머 음성 큐, `FR-14` `--mode server` PostgreSQL/S3/JWT/분산 워커/Apache-2.0 `RTMPose` 전환 및 Windows 코드 서명)는 1차 개인 검증 후 별도 계획서로 작성한다.

## Global Constraints

- 1:1 고정 카메라 스파링 영상 전용이며 홍/청 이름 미입력 시 기본값은 각각 `홍프로` / `청프로`이다.
- Google Drive 실측 5편 기준(`1920×1080 60fps CFR H.264/AAC`, OBS Studio, 컨테이너 `creation_time` 없음) 파일명 날짜(`YYYY-MM-DD HH-MM-SS`, `YYYYMMDD`, `YYYY.MM.DD`)가 `mtime`보다 우선하며 `creation_time` 존재 시 최우선이다.
- 링 안 심판/세컨드 없음; 로프 밖 에이프런 관원은 **발목 중점(바닥 접지점)이 4코너 내부 캔버스 폴리곤 내부에 있는지**로 제거하고, 월별 화각 편차 대응 세션별 4코너 꼭짓점 드래그 미세보정을 지원한다.
- 홍/청 코너 소속은 헤드기어·글러브 색이 아니라 **홍/청 코너 기둥 근접도**로만 배정하며, 1라운드 중간 시작(`PARTIAL_R1`) 시 첫 휴식기 배정을 `t=0`까지 역전파한다.
- 동일 검정 복장 대응을 위해 Re-ID는 헤드기어(머리)·종아리/양말/복싱화(하체 하단)·글러브(손목) LAB 히스토그램에 높은 가중치를 두고, 클린치(`IoU > 0.45`) 시 외관 업데이트를 동결하며, 재추론 없는 1클릭 홍/청 스왑은 `≤ 3초` 내 완료한다.
- 오디오 타이머 검출은 `1800~4500 Hz` 협대역 인접 대역 SNR / Goertzel 피크(실측 `2250 Hz` 순음 + `3359 Hz` 배음, `1.8 kHz` 이하 배경음악 차단), 최소 불응기 `15초`, 직후 교전/코너 복귀 교차 검증 및 `PARTIAL_R1 → REST → R2 ...` 상태 머신을 사용한다.
- 링 기본 물리 규격 `5.5m × 5.5m`(미보정 시 `체고/s`), One-Euro Filter(`min_cutoff=1.2, beta=0.05`), 반대손 가드 드롭 `> 0.12초`, 리코일 지연 `> 0.35초`, 공격 점수(교전율 30 / 다양성 20 / 활동량 20 / 속도·리코일 15 / 링 컨트롤 15), 방어 점수(가드 유지 30 / 회피 25 / 피격 노출 25 / 탈출·거리 20), 종합 점수 `0.5×공격 + 0.5×방어`.
- 홍팀·청팀 **양쪽 모두** 상세 리뷰·장단점·해결책·드릴·3대 미션·롤모델을 생성하되, **코너별 2패스 LLM 호출** 후 `CoachingReportV1`으로 병합하며 모든 장단점은 유효 `event_id`를, 롤모델은 검증 카탈로그 `catalog_id`만 참조한다(자유 URL 0%).
- 교차 세션 자동 미션 채점 및 성장 추이 차트는 명시적으로 연결된 `boxer_profile` 기준으로만 집계하며 익명 기본값(`홍프로`/`청프로`) 세션은 혼합하지 않는다.
- AI 4계층 체인: (1) 로컬 `Google Gemma 4`(`E4B` 기본 / VRAM≥12GB & RAM≥16GB 시 `12B` 자동 권장, Apache 2.0, `Ollama` 또는 표준 `llama-server`+`mmproj`, `--ctx-size 16384`, 코너당 512~640px 키프레임 3~4장), (2) 기타 로컬(`Ollama`/`LM Studio`/로컬 GGUF — `Qwen 3.5`, `Qwen3-VL`, `Nemotron 3.5 Bolt`, 실험 `NVIDIA Dory2.0 4B` 사용자 로컬 `llama-server` 경로 + Loop 1/2/4 + 영문 텔레메트리/한글 용어 사전), (3) 공식 CLI(`claude`, `codex`, `gemini` — 텍스트 전용 JSON + `NFR-04` 외부 전송 사전 동의 + `Command::new` 인자 배열), (4) Cloud API 키(OS Keyring `secret_ref`만 DB 저장, 평문 금지), (0) 결정론적 Rust 내장 룰 코치.
- 단일 실행 파일 `KoreaBoxingAnalysis.exe ≤ 40 MB`(`ort` `load-dynamic`), 기본 데이터 경로 `%LOCALAPPDATA%\KoreaBoxingAnalysis\`(`--portable` 시 `./data`), 기본 바인딩 `127.0.0.1`, 로컬 작업 큐 GPU 순차 점유(YOLO-Pose 해제 후 LLM 추론), `ffmpeg`/`ffprobe` 외부 서브프로세스 전용, `manifest.json` + SHA-256 이어받기 다운로드, SQLite `WAL` + 모든 주요 테이블 `tenant_id` 컬럼 포함.
- 1차 기준선 하드웨어: Windows 10/11 16GB RAM (CPU / DirectML 내장 GPU) — 개발 환경(Linux 4 vCPU / 15GB RAM / CPU)에서 단위·통합 검증하며 Windows 배포 시 DirectML/CUDA DLL을 별도 캐시한다.

## Review Focus

1. **1라운드 중간 시작(`PARTIAL_R1`) + 동일 검정 복장 + 헤드기어 색과 코너 기둥 불일치** — 청/백 헤드기어가 홍코너에 서 있어도 코너 기둥 근접도로 배정되고 첫 휴식기 결과가 `t=0`까지 역전파되어야 함 (Task 3, Task 4 테스트로 고정).
2. **에이프런 관원이 로프와 상체가 겹침 & 전경 흰색 로프 가로지름** — 발목 접지점이 폴리곤 밖인 관원은 제거되고, 두 선수는 로프 횡단 프레임에서 ID가 끊기거나 뒤바뀌지 않아야 함 (Task 4 테스트로 고정).
3. **LLM의 `<think>...</think>` 사고 블록 혼입, 깨진 JSON, 존재하지 않는 `event_id`/`catalog_id`, 영문 드리프트** — 파서가 `<think>`를 분리하고, 참조 오류를 거부/보정하며, 한글 비율 `< 40%` 시 재시도 후 2회 실패하면 룰 코치로 무중단 폴백해야 함 (Task 6, Task 7 테스트로 고정).
4. **익명 `홍프로`/`청프로` 세션과 실명 `boxer_profile` 세션의 혼재 및 코너 교대** — 익명 세션은 자동 채점·추이에서 제외되고, 실명 프로필은 다음 스파링에서 홍→청으로 코너를 바꿔도 정확히 추적·채점되어야 함 (Task 2, Task 9 테스트로 고정).
5. **비브라우저 호환/VFR 영상(`HEVC`/`MKV`/VFR), 원본 영상 이동/삭제(`VIDEO_MISSING`), 경로 순회(`..`) 요청** — 비호환/VFR은 프록시 변환·`pts_ms` 이진 탐색 싱크를 타고, 누락 파일은 재연결 가능한 404 코드(`VIDEO_MISSING`)를, 미등록 경로 요청은 403을 반환해야 함 (Task 3, Task 8 테스트로 고정).

## File Structure

```text
KoreaBoxingAnalysis/
├── Cargo.toml
├── crates/
│   ├── boxing-domain/src/{lib.rs, session.rs, pose.rs, metrics.rs, report.rs, ai.rs}
│   ├── boxing-storage/src/{lib.rs, db.rs, bpose.rs, secrets.rs}
│   ├── boxing-storage/migrations/0001_init.sql
│   ├── boxing-media/src/{lib.rs, probe.rs, date.rs, proxy.rs, keyframe.rs, clip.rs}
│   ├── boxing-audio/src/{lib.rs, stft.rs, detector.rs, rounds.rs}
│   ├── boxing-vision/src/{lib.rs, detector.rs, yolo_ort.rs, filter.rs, tracker.rs, reid.rs, corner.rs}
│   ├── boxing-metrics/src/{lib.rs, homography.rs, one_euro.rs, stance.rs, events.rs, scoring.rs, fatigue.rs}
│   ├── boxing-coach/src/{lib.rs, catalog.rs, provider.rs, prompt.rs, parser.rs, rule_coach.rs,
│   │                       discovery.rs, ollama.rs, llama_server.rs, cli.rs, cloud.rs, orchestrator.rs}
│   ├── boxing-server/src/{lib.rs, state.rs, routes/{mod.rs, sessions.rs, presets.rs, calendar.rs,
│   │                        ai.rs, runtime.rs, ws.rs}, jobs.rs, runtime_mgr.rs}
│   └── boxing-app/src/main.rs
├── catalog/role_models.seed.json
├── manifest/manifest.json
├── tools/{export_onnx.py, verify_youtube_catalog.py}
├── scripts/build-windows-portable.ps1
└── web/
    ├── package.json
    └── src/{main.tsx, App.tsx, api/client.ts, types/api.ts,
             pages/{CalendarPage.tsx, UploadCalibratePage.tsx, AnalysisPage.tsx, SettingsPage.tsx},
             components/{SkeletonPlayer.tsx, RoundTimeline.tsx, MetricsPanel.tsx,
                         CoachingPanel.tsx, RoleModelEmbed.tsx, JobProgressBar.tsx}}
```

---

### Task 1: Rust Workspace & `boxing-domain`

**Files:**
- Create: `Cargo.toml`
- Create: `crates/boxing-domain/Cargo.toml`
- Create: `crates/boxing-domain/src/{lib.rs, session.rs, pose.rs, metrics.rs, report.rs, ai.rs}`

**Interfaces:**
- Consumes: 없음 (루트 크레이트).
- Produces:
  - `pub enum Corner { Red, Blue }`
  - `pub const DEFAULT_RED_NAME: &str = "홍프로"; pub const DEFAULT_BLUE_NAME: &str = "청프로";`
  - `pub fn normalize_corner_name(input: Option<&str>, corner: Corner) -> String`
  - `pub enum DateSource { Metadata, Filename, Mtime, Manual }`
  - `pub struct Point2D { pub x: f32, pub y: f32 }`
  - `pub struct RingCalibration { pub corners: [Point2D; 4], pub width_m: f32, pub height_m: f32, pub red_post: Point2D, pub blue_post: Point2D }` (`Default`: `width_m=5.5, height_m=5.5`)
  - `pub struct RoundSegment { pub id: String, pub round_number: u32, pub label: String, pub start_ms: u64, pub end_ms: u64, pub is_partial: bool, pub detect_source: String, pub confidence: f32, pub corner_swapped: bool }`
  - `pub struct Keypoint { pub x: f32, pub y: f32, pub conf: f32 }`
  - `pub struct DetectedPerson { pub corner: Option<Corner>, pub track_id: u32, pub bbox: [f32; 4], pub conf: f32, pub kpts: [Keypoint; 17], pub smooth_kpts: [Keypoint; 17] }`
  - `pub struct PoseFrame { pub frame_idx: u32, pub pts_ms: u64, pub persons: Vec<DetectedPerson> }`
  - `pub enum ConfidenceLevel { High, Medium, Low }`
  - `pub enum PunchType { Jab, Cross, Hook, Uppercut, Body }`
  - `pub struct RoundMetrics { pub round_id: String, pub corner: Corner, pub punch_total: u32, pub punches_per_min: f32, pub punch_breakdown: BTreeMap<PunchType, u32>, pub wrist_speed_avg_mps: f32, pub wrist_speed_max_mps: f32, pub speed_unit: String, pub distance_moved_m: f32, pub center_control_pct: f32, pub range_dist_pct: [f32; 3], pub guard_keep_pct: f32, pub guard_drop_count: u32, pub recoil_avg_ms: f32, pub slip_weave_count: u32, pub near_exchange_rate: f32, pub fatigue_delta_pct: Option<f32>, pub offense_score: f32, pub defense_score: f32, pub total_score: f32, pub score_breakdown: serde_json::Value, pub confidence: ConfidenceLevel }`
  - `pub struct KeyEvent { pub id: String, pub round_id: String, pub corner: Corner, pub event_type: String, pub start_ms: u64, pub end_ms: u64, pub peak_ms: u64, pub metric_value: f32, pub severity: String, pub summary_hint: String, pub keyframe_path: Option<String> }`
  - `pub enum MissionOperator { Lte, Gte }`
  - `pub struct CornerCoachingReport { pub corner: Corner, pub summary_ko: String, pub offense_review_ko: String, pub defense_review_ko: String, pub strengths: Vec<EvidencedPoint>, pub weaknesses: Vec<EvidencedPoint>, pub drills: Vec<DrillPrescription>, pub missions: Vec<MissionSpec>, pub role_model_ids: Vec<String> }`
  - `pub struct EvidencedPoint { pub title_ko: String, pub detail_ko: String, pub solution_ko: String, pub event_ids: Vec<String> }`
  - `pub struct DrillPrescription { pub category: String, pub name_ko: String, pub sets_rounds: String, pub focus_ko: String }`
  - `pub struct MissionSpec { pub title_ko: String, pub metric_key: String, pub operator: MissionOperator, pub target_value: f32, pub baseline_value: f32 }`
  - `pub struct CoachingReportV1 { pub schema_version: u16, pub red: CornerCoachingReport, pub blue: CornerCoachingReport }`
  - `pub fn validate_report_refs(report: &CoachingReportV1, valid_event_ids: &HashSet<String>, valid_catalog_ids: &HashSet<String>) -> Result<(), Vec<String>>`
  - `pub enum JobStage { Queued, ExtractingAudio, DetectingRounds, TrackingPose, ComputingMetrics, ExtractingKeyframes, GeneratingCoach, Completed, Failed, Cancelled }`
  - `pub enum AiProviderType { Ollama, ManagedLlama, LmStudio, LocalGguf, Cli, Anthropic, OpenAi, Gemini, OpenAiCompat, Rule }`

- [ ] **Step 1: 실패 테스트 작성 (`crates/boxing-domain/tests/domain_tests.rs`)**
  - `normalize_corner_name_defaults`: `None`/`Some("")`/`Some("   ")` → `"홍프로"`/`"청프로"`, `Some(" 김복서 ")` → `"김복서"`.
  - `ring_calibration_default_size`: `width_m == 5.5 && height_m == 5.5`.
  - `validate_report_refs_rejects_hallucinated_ids`: 존재하지 않는 `event_id` 또는 `catalog_id` 포함 시 `Err(errors)`에 해당 ID 문자열 포함, 유효 ID만 포함 시 `Ok(())`.
- [ ] **Step 2: 테스트 실패 확인** — Run: `cargo test -p boxing-domain` → Expected: FAIL (크레이트/심볼 미정의).
- [ ] **Step 3: Workspace `Cargo.toml` 및 `boxing-domain` 모듈 구현** — `serde` derive, `validator` 규칙, `RingCalibration::default()` 포함.
- [ ] **Step 4: 테스트 통과 확인** — Run: `cargo test -p boxing-domain` → Expected: PASS (3 passed).
- [ ] **Step 5: 커밋** — `git add Cargo.toml crates/boxing-domain && git commit -m "feat(domain): scaffold workspace and core domain models"`

---

### Task 2: `boxing-storage` (SQLite WAL, `.bpose` 캐시, OS Keyring)

**Files:**
- Create: `crates/boxing-storage/Cargo.toml`
- Create: `crates/boxing-storage/migrations/0001_init.sql`
- Create: `crates/boxing-storage/src/{lib.rs, db.rs, bpose.rs, secrets.rs}`
- Test: `crates/boxing-storage/tests/storage_tests.rs`

**Interfaces:**
- Consumes: `boxing_domain::*`
- Produces:
  - `pub struct BposeHeader { pub version: u16, pub fps: f32, pub width: u16, pub height: u16, pub model_id: String, pub frame_count: u32, pub ring_json: String }`
  - `pub struct BposeFile { pub header: BposeHeader, pub frames: Vec<PoseFrame> }`
  - `pub fn write_bpose(path: &Path, file: &BposeFile) -> Result<()>` (4바이트 magic `b"BPOS"` + version `u16` LE + `u32` header length + MessagePack header + Zstd compressed MessagePack frames)
  - `pub fn read_bpose(path: &Path) -> Result<BposeFile>`
  - `pub fn lookup_frame_by_pts(frames: &[PoseFrame], pts_ms: u64) -> Option<&PoseFrame>` (`pts_ms` 이진 탐색, 최근접 프레임 반환)
  - `pub trait SecretStore: Send + Sync { fn set_secret(&self, secret_ref: &str, value: &str) -> Result<()>; fn get_secret(&self, secret_ref: &str) -> Result<Option<String>>; fn delete_secret(&self, secret_ref: &str) -> Result<()>; }`
  - `pub struct KeyringSecretStore;` + `pub struct MemorySecretStore` (테스트용)
  - `pub struct StorageRepo { pool: SqlitePool }` with `async fn open_sqlite(db_path: &Path) -> Result<Self>` (`PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;`, 자동 마이그레이션, `tenant_id='local'` 기본 유저 및 `홍프로`/`청프로` 프로필 시드)
  - `StorageRepo` 메서드: `create_session`, `get_session`, `list_sessions_by_date_range`, `update_session_video_path`, `upsert_ring_preset`, `list_ring_presets`, `replace_rounds`, `replace_round_metrics_and_events`, `insert_coaching_report`, `get_active_coaching_report`, `list_coaching_reports`, `insert_missions`, `find_pending_missions_for_profile(profile_id: &str, before_date: &str, exclude_session_id: &str) -> Result<Vec<MissionRow>>`, `update_mission_eval`, `upsert_ai_provider_config`, `list_ai_provider_configs`, `get_calendar_month(ym: &str)`.
  - `0001_init.sql` 테이블 11종: `users`, `boxer_profiles`(is_anonymous 플래그 포함), `ring_presets`, `sparring_sessions`(`primary_corner` 포함), `rounds`(`is_partial` 포함), `round_metrics`, `key_events`, `coaching_reports`, `training_missions`, `role_model_catalog`, `ai_provider_configs`(`secret_ref`만 저장, API 키 컬럼 없음).

- [ ] **Step 1: 실패 테스트 작성 (`storage_tests.rs`)**
  - `bpose_roundtrip_and_pts_binary_search`: `100`개 프레임(비균일 VFR `pts_ms`: `0, 17, 50, 66, ...`) 저장→재로드 후 `lookup_frame_by_pts(frames, 48)`가 `pts_ms=50` 반환.
  - `sqlite_wal_and_no_plaintext_secret_column`: 임시 DB 오픈 후 `PRAGMA journal_mode` == `"wal"`, `ai_provider_configs` 스키마에 `api_key` 컬럼 없고 `secret_ref`만 존재.
  - `anonymous_profile_excluded_from_pending_missions` *(Review Focus #4)*: 익명 `홍프로` 프로필(`is_anonymous=1`) 세션에 미션 생성 후 `find_pending_missions_for_profile` 조회 시 빈 벡터 반환; 실명 프로필(`is_anonymous=0`, `name="김복서"`) 미션만 반환되고 코너가 `red`→`blue`로 바뀌어도 동일 `profile_id`로 조회됨.
- [ ] **Step 2: 테스트 실패 확인** — Run: `cargo test -p boxing-storage` → Expected: FAIL.
- [ ] **Step 3: `0001_init.sql`, `bpose.rs`, `secrets.rs`, `db.rs` 구현** — 모든 주요 테이블에 `tenant_id TEXT NOT NULL DEFAULT 'local'` 포함.
- [ ] **Step 4: 테스트 통과 확인** — Run: `cargo test -p boxing-storage` → Expected: PASS (3 passed).
- [ ] **Step 5: 커밋** — `git add crates/boxing-storage Cargo.toml && git commit -m "feat(storage): add SQLite WAL schema, bpose zstd cache, and keyring store"`

---

### Task 3: `boxing-media` & `boxing-audio`

**Files:**
- Create: `crates/boxing-media/Cargo.toml`
- Create: `crates/boxing-media/src/{lib.rs, date.rs, probe.rs, proxy.rs, keyframe.rs, clip.rs}`
- Create: `crates/boxing-audio/Cargo.toml`
- Create: `crates/boxing-audio/src/{lib.rs, stft.rs, detector.rs, rounds.rs}`
- Test: `crates/boxing-media/tests/media_tests.rs`, `crates/boxing-audio/tests/audio_tests.rs`

**Interfaces:**
- Consumes: `boxing_domain::{Corner, DateSource, Keypoint, PoseFrame, RoundSegment}`
- Produces (`boxing-media`):
  - `pub struct VideoProbeInfo { pub width: u32, pub height: u32, pub fps: f32, pub is_vfr: bool, pub duration_ms: u64, pub video_codec: String, pub audio_codec: Option<String>, pub creation_time_iso: Option<String>, pub needs_proxy: bool }`
  - `pub fn resolve_recorded_date(creation_time: Option<&str>, file_path: &Path, mtime_unix: Option<i64>) -> (String, DateSource)` (우선순위: ① `creation_time` KST 변환 → ② 파일명 정규식 `YYYY-MM-DD[ _]HH-MM-SS`, `YYYY-MM-DD`, `YYYY.MM.DD`, `YYYYMMDD` → ③ `mtime` KST → 오늘)
  - `pub fn parse_ffprobe_json(raw: &str) -> Result<VideoProbeInfo>` (`needs_proxy = video_codec != "h264" || !matches!(audio_codec, None | Some("aac")) || is_vfr`)
  - `pub async fn probe_video(ffprobe_bin: &Path, video_path: &Path) -> Result<VideoProbeInfo>`
  - `pub async fn transcode_proxy_mp4(ffmpeg_bin: &Path, input: &Path, output: &Path) -> Result<()>` (`libx264 -preset fast -crf 23 -vsync cfr -c:a aac`)
  - `pub async fn extract_audio_pcm_16k(ffmpeg_bin: &Path, video_path: &Path) -> Result<Vec<f32>>` (`-ac 1 -ar 16000 -f f32le -`)
  - `pub fn render_skeleton_keyframe_jpeg(rgb: &[u8], width: u32, height: u32, pose: &PoseFrame, max_dim: u32, out_path: &Path) -> Result<()>` (`max_dim` 기본 `640`, 17-관절 뼈대·홍/청 라벨·턱선 가드 가이드 오버레이 후 JPEG 저장)
  - `pub async fn export_highlight_clip_mp4(ffmpeg_bin: &Path, input: &Path, start_ms: u64, end_ms: u64, out_path: &Path) -> Result<()>`
- Produces (`boxing-audio`):
  - `pub struct BuzzerCandidate { pub start_ms: u64, pub end_ms: u64, pub peak_freq_hz: f32, pub snr: f32 }`
  - `pub struct TimerFingerprint { pub mel_template: Vec<f32> }`
  - `pub fn detect_buzzers(pcm_16k: &[f32], sr: u32, fingerprint: Option<&TimerFingerprint>) -> Vec<BuzzerCandidate>` (`rustfft` N=1024, hop=256, Hann, `1800..=4500 Hz` 인접 대역 SNR ≥ 10.0 또는 지문 코사인 유사도 ≥ 0.85, 지속 `0.15s..=2.5s`, 불응기 `15_000 ms`)
  - `pub fn segment_rounds(candidates: &[BuzzerCandidate], motion_energy_1hz: &[f32], duration_ms: u64) -> Vec<RoundSegment>` (직전 5s vs 직후 5~10s 모션 검증으로 예고음 제거, 첫 후보 이전 교전 모션 존재 시 `is_partial=true` `1라운드` 생성)

- [ ] **Step 1: 실패 테스트 작성 (`media_tests.rs`, `audio_tests.rs`)**
  - `obs_filename_date_beats_mtime_when_creation_time_missing`: `creation_time=None`, 파일명 `"2026-10-22 18-50-31.mp4"`, `mtime`=`2026-12-28` → `("2026-10-22", DateSource::Filename)`.
  - `creation_time_beats_filename`: `creation_time=Some("2026-10-21T16:00:00Z")` → KST `("2026-10-22", DateSource::Metadata)`.
  - `probe_flags_hevc_mkv_and_vfr_for_proxy` *(Review Focus #5)*: `h264+aac CFR` → `needs_proxy=false`; `hevc` 또는 `ac3` 또는 `r_frame_rate != avg_frame_rate` → `needs_proxy=true`.
  - `keyframe_renderer_resizes_to_640px_jpeg`: `1280×720` 더미 RGB 버퍼 렌더링 결과 가로 ≤ 640px 유효 JPEG 헤더(`0xFF 0xD8`).
  - `buzzer_detector_catches_2250hz_ignores_1khz_music`: `120 Hz + 800 Hz + 1400 Hz` 배경음 위에 `2250 Hz` `0.8s` 순음(`t=160s`, `t=190s`, `t=370s`) 합성 → 3개 후보가 `±200 ms` 이내 검출되고 음악 성분 오탐 0건.
  - `segment_rounds_supports_partial_r1_and_rejects_warning_beep` *(Review Focus #1)*: `t=130s`(교전 지속 중, 30s 경고음), `t=160s`(종료 후 휴식), `t=190s`(R2 시작), `t=370s`(R2 종료) 시뮬레이션 → `1라운드(0..160s, is_partial=true)` 및 `2라운드(190s..370s, is_partial=false)`만 출력되고 `130s` 경고음 제거됨.
- [ ] **Step 2: 테스트 실패 확인** — Run: `cargo test -p boxing-media -p boxing-audio` → Expected: FAIL.
- [ ] **Step 3: `boxing-media` 및 `boxing-audio` 구현** — `ffmpeg`/`ffprobe`는 반드시 `tokio::process::Command::new(bin)` 인자 배열 직접 전달.
- [ ] **Step 4: 테스트 통과 확인** — Run: `cargo test -p boxing-media -p boxing-audio` → Expected: PASS (6 passed).
- [ ] **Step 5: 커밋** — `git add crates/boxing-media crates/boxing-audio Cargo.toml && git commit -m "feat(media,audio): add OBS date parser, proxy/keyframe tools, and 2250Hz round detector"`

---

### Task 4: `boxing-vision` (ONNX Pose, 발목 폴리곤, 코너 기둥/역전파, Re-ID)

**Files:**
- Create: `crates/boxing-vision/Cargo.toml`
- Create: `crates/boxing-vision/src/{lib.rs, detector.rs, yolo_ort.rs, filter.rs, reid.rs, tracker.rs, corner.rs}`
- Test: `crates/boxing-vision/tests/vision_tests.rs`

**Interfaces:**
- Consumes: `boxing_domain::{Corner, DetectedPerson, Keypoint, Point2D, PoseFrame, RingCalibration, RoundSegment}`
- Produces:
  - `pub trait PoseDetector: Send { fn model_id(&self) -> &str; fn detect(&mut self, rgb: &[u8], width: u32, height: u32) -> Result<Vec<DetectedPerson>>; }`
  - `pub struct YoloPoseOnnxDetector` (`ort` 2.x `load-dynamic`, `CUDA → DirectML → CPU` 자동 폴백, 출력 텐서 `(1, N, 57)` YOLO26 end-to-end 및 `(1, 56, 8400)` YOLO11/v8+Rust NMS 자동 판별)
  - `pub fn parse_yolo26_output(tensor: &[f32], num_det: usize, scale: f32, pad: (f32, f32), conf_thresh: f32) -> Vec<DetectedPerson>`
  - `pub fn parse_yolo11_output_with_nms(tensor: &[f32], num_anchors: usize, scale: f32, pad: (f32, f32), conf_thresh: f32, iou_thresh: f32) -> Vec<DetectedPerson>`
  - `pub fn ankle_midpoint(p: &DetectedPerson) -> Option<(f32, f32)>` (15/16 발목 키포인트 우선, 가림 시 bbox 하단 중점 폴백)
  - `pub fn point_in_polygon(pt: (f32, f32), poly: &[Point2D; 4]) -> bool`
  - `pub fn filter_inside_ring(persons: Vec<DetectedPerson>, poly: &[Point2D; 4]) -> Vec<DetectedPerson>`
  - `pub struct AppearanceEmbed { pub head_lab: Vec<f32>, pub legs_lab: Vec<f32>, pub gloves_lab: Vec<f32>, pub torso_lab: Vec<f32>, pub height_ratio: f32 }`
  - `pub fn appearance_distance(a: &AppearanceEmbed, b: &AppearanceEmbed) -> f32` (가중치: `head 0.40 + legs 0.30 + gloves 0.20 + torso 0.05 + height 0.05`)
  - `pub struct FighterTracker` (`step(frame_idx, pts_ms, dets, embeds) -> Vec<DetectedPerson>`, ByteTrack 2단계 IoU + 외관 Re-ID, `IoU > 0.45` 클린치 시 외관 업데이트 동결)
  - `pub fn assign_corners_and_backpropagate(frames: &mut [PoseFrame], rounds: &[RoundSegment], calib: &RingCalibration) -> Vec<u64>` (휴식기 코너 기둥 근접도로만 배정, `is_partial=true` 1라운드 시 첫 휴식기 배정을 `t=0`까지 동일 `track_id` 기준 역전파, 의심 전환 시점 `Vec<u64>` 반환)
  - `pub fn swap_corners_in_frames(frames: &mut [PoseFrame], from_ms: u64)` (재추론 없는 홍/청 1클릭 스왑)

- [ ] **Step 1: 실패 테스트 작성 (`vision_tests.rs`)**
  - `parse_yolo26_and_yolo11_outputs`: 합성 `(1, 2, 57)` 및 `(1, 56, 8400)` 텐서에서 바운딩 박스/17 키포인트 좌표 역스케일링 및 NMS 중복 제거 검증.
  - `filter_inside_ring_drops_apron_spectator_overlapping_rope` *(Review Focus #2)*: 상체가 링 폴리곤과 겹치지만 발목 중점이 폴리곤 바깥(에이프런)에 있는 인물 제거, 발목 중점이 내부인 2명만 통과.
  - `appearance_distance_prefers_headgear_socks_gloves_over_identical_black_torso`: 동일 검정 `torso_lab`이라도 `head_lab`+`legs_lab`+`gloves_lab`가 일치하는 쌍의 거리가 훨씬 작음.
  - `clinch_freezes_appearance_update_and_handles_rope_gap`: `IoU > 0.45` 5프레임 + 2프레임 미검출(흰 로프 가림 모사) 후 재등장 시 두 선수 `track_id` 유지.
  - `backward_propagation_assigns_mismatched_headgear_by_corner_post` *(Review Focus #1)*: `PARTIAL_R1(0..160s)` + `REST(160..190s)`에서 청/백 헤드기어(track 2)가 홍코너 기둥에 가까울 때 `t=0..160s` 전 프레임 track 2가 `Corner::Red`로 역전파 배정됨.
  - `swap_corners_from_ms_flips_only_target_range`: `from_ms=190_000` 이후 프레임만 `Red <-> Blue` 교체.
- [ ] **Step 2: 테스트 실패 확인** — Run: `cargo test -p boxing-vision` → Expected: FAIL.
- [ ] **Step 3: `boxing-vision` 모듈 구현** — `ort` 2.x `load-dynamic`을 `Cargo.toml` feature(`onnx-dynamic`)로 감싸 개발 환경에서 DLL 없어도 단위 테스트 전체 통과 가능하게 구성.
- [ ] **Step 4: 테스트 통과 확인** — Run: `cargo test -p boxing-vision` → Expected: PASS (6 passed).
- [ ] **Step 5: 커밋** — `git add crates/boxing-vision Cargo.toml && git commit -m "feat(vision): add ONNX pose adapters, ankle-in-ring filter, weighted Re-ID, and corner backprop"`

---

### Task 5: `boxing-metrics` (호모그래피, One-Euro, 생체역학, 0~100 공수 점수)

**Files:**
- Create: `crates/boxing-metrics/Cargo.toml`
- Create: `crates/boxing-metrics/src/{lib.rs, homography.rs, one_euro.rs, stance.rs, events.rs, scoring.rs, fatigue.rs}`
- Test: `crates/boxing-metrics/tests/metrics_tests.rs`

**Interfaces:**
- Consumes: `boxing_domain::{Corner, KeyEvent, Point2D, PoseFrame, PunchType, RingCalibration, RoundMetrics, RoundSegment}`
- Produces:
  - `pub struct Homography([[f64; 3]; 3])` with `pub fn from_ring_corners(corners: &[Point2D; 4], width_m: f32, height_m: f32) -> Result<Self>` 및 `pub fn project(&self, pt: Point2D) -> Option<Point2D>`
  - `pub struct OneEuroFilter { min_cutoff: f32, beta: f32, d_cutoff: f32 }` (기본 `min_cutoff=1.2, beta=0.05`) + `pub fn smooth_pose_frames(frames: &mut [PoseFrame])`
  - `pub enum Stance { Orthodox, Southpaw, Unknown }` + `pub fn estimate_stance(frames: &[PoseFrame], corner: Corner) -> Stance`
  - `pub struct MetricsOutput { pub round_metrics: Vec<RoundMetrics>, pub key_events: Vec<KeyEvent>, pub heatmap_grid_red: [[u32; 6]; 6], pub heatmap_grid_blue: [[u32; 6]; 6] }`
  - `pub fn compute_session_metrics(frames: &[PoseFrame], rounds: &[RoundSegment], calib: Option<&RingCalibration>) -> MetricsOutput`
  - 점수 공식 고정 가중치(0~100):
    - `offense_score = 0.30*near_exchange_norm + 0.20*diversity_entropy + 0.20*activity_rate_norm + 0.15*speed_recoil_norm + 0.15*ring_control_norm`
    - `defense_score = 0.30*guard_keep_pct + 0.25*evasion_norm + 0.25*(100.0 - exposure_pct) + 0.20*(100.0 - corner_trapped_pct)`
    - `total_score = 0.5*offense_score + 0.5*defense_score`

- [ ] **Step 1: 실패 테스트 작성 (`metrics_tests.rs`)**
  - `homography_maps_ring_corners_to_5_5m_square`: 4코너 투영 오차 `< 1e-3 m`.
  - `homography_none_falls_back_to_body_height_unit`: `calib=None` 시 `speed_unit == "체고/s"`.
  - `one_euro_dampens_jitter_preserves_fast_punch`: 정지 떨림 분산 ≥ 60% 감소, 급가속 펀치 피크 지연 ≤ 2프레임.
  - `punch_and_guard_drop_detection`: 앞손 직선 잽 + 반대손 손목이 `0.20s` 동안 어깨 아래 하강 + 회수 `0.45s` 합성 포즈 → `Jab` 1회, `guard_drop` `KeyEvent` 1건(`> 0.12s`), `recoil_delay` 경고(`> 0.35s`) 생성.
  - `scoring_formula_is_deterministic_and_matches_weights`: 동일 입력 2회 실행 결과 비트 동일, 세부 점수 가중합 오차 `< 1e-3`.
  - `fatigue_curve_compares_later_round_against_r1`: 2라운드 속도 20% 감소 시 `fatigue_delta_pct ≈ -20.0`.
- [ ] **Step 2: 테스트 실패 확인** — Run: `cargo test -p boxing-metrics` → Expected: FAIL.
- [ ] **Step 3: `boxing-metrics` 구현** — 펀치 최소 간격 `0.18s`, `near_exchange` 상대 머리/상체 확장 `1.15×`, 회피 윈도우 `-0.1s..+0.3s`.
- [ ] **Step 4: 테스트 통과 확인** — Run: `cargo test -p boxing-metrics` → Expected: PASS (6 passed).
- [ ] **Step 5: 커밋** — `git add crates/boxing-metrics Cargo.toml && git commit -m "feat(metrics): add homography, One-Euro smoothing, punch/guard/fatigue analytics, and scoring"`

---

### Task 6: `boxing-coach` Part 1 (카탈로그, 파서, 프롬프트, 내장 룰 코치)

**Files:**
- Modify: `Cargo.toml` (workspace member 추가)
- Create: `crates/boxing-coach/Cargo.toml`
- Create: `crates/boxing-coach/src/{lib.rs, catalog.rs, provider.rs, prompt.rs, parser.rs, rule_coach.rs}`
- Create: `catalog/role_models.seed.json` (스키마 시드 + 미검증 placeholder URL 금지, 실제 ID는 Task 10 `tools/verify_youtube_catalog.py`로 채움)
- Test: `crates/boxing-coach/tests/coach_core_tests.rs`

**Interfaces:**
- Consumes: `boxing_domain::{AiProviderType, CoachingReportV1, Corner, CornerCoachingReport, KeyEvent, RoundMetrics, validate_report_refs}`
- Produces:
  - `pub struct RoleModelEntry { pub id: String, pub boxer_name: String, pub style_tags: Vec<String>, pub skill_tags: Vec<String>, pub youtube_video_id: String, pub title: String, pub start_sec: u32, pub coaching_focus_ko: String, pub embed_allowed: bool }`
  - `pub struct RoleModelCatalog` (`from_json_str`, `match_tags(&self, tags: &[String], limit: usize) -> Vec<&RoleModelEntry>`, `valid_ids(&self) -> HashSet<String>`)
  - `pub struct CornerCoachRequest { pub corner: Corner, pub display_name: String, pub opponent_name: String, pub metrics: Vec<RoundMetrics>, pub opponent_metrics: Vec<RoundMetrics>, pub events: Vec<KeyEvent>, pub catalog_candidates: Vec<RoleModelEntry>, pub keyframe_jpegs: Vec<Vec<u8>>, pub use_english_glossary: bool }`
  - `#[async_trait] pub trait CoachProvider: Send + Sync { fn id(&self) -> &str; fn provider_type(&self) -> AiProviderType; fn supports_vision(&self) -> bool; async fn generate_corner(&self, req: &CornerCoachRequest, temperature: f32) -> Result<String>; }`
  - `pub fn strip_think_blocks(raw: &str) -> (String, Option<String>)` (`<think>...</think>` 분리·제거)
  - `pub fn hangul_ratio(text: &str) -> f32` (한글 음절 수 / 알파벳+한글 문자 수)
  - `pub fn extract_and_validate_corner_report(raw: &str, corner: Corner, valid_event_ids: &HashSet<String>, valid_catalog_ids: &HashSet<String>, min_hangul_ratio: f32) -> Result<(CornerCoachingReport, Option<String>)>`
  - `pub fn build_corner_prompt(req: &CornerCoachRequest) -> (String, String)` (`(system, user)`; `use_english_glossary=true`일 때 영문 루브릭 + 한국어 복싱 용어 매핑표 `jab→잽`, `cross→스트레이트`, `hook→훅`, `uppercut→어퍼컷`, `guard_drop→반대손 가드 드롭`, `recoil_delay→회수 지연`, `slip→슬립`, `weaving→위빙`, `ring_control→링 컨트롤`, `fatigue_drop→체력 저하` 주입)
  - `pub struct DeterministicRuleCoach;` (`generate_report(&self, red_req: &CornerCoachRequest, blue_req: &CornerCoachRequest) -> CoachingReportV1`)

- [ ] **Step 1: 실패 테스트 작성 (`coach_core_tests.rs`)**
  - `strip_think_and_validate_korean_json` *(Review Focus #3)*: `<think>reasoning...</think>` + 마크다운 ```` ```json ```` 래핑된 유효 한국어 응답 정상 파싱 및 `think` 발췌 분리.
  - `parser_rejects_english_drift_and_fake_ids` *(Review Focus #3)*: 영문 비율 > 60%(한글 비율 `< 0.40`) 또는 없는 `event_id`/`catalog_id` 응답 → `Err`.
  - `prompt_injects_korean_glossary_for_dory_mode`: `use_english_glossary=true` 시 `"guard_drop"` ↔ `"반대손 가드 드롭"` 매핑 문자열 포함.
  - `rule_coach_produces_valid_both_corners`: 빈 LLM 없이 `DeterministicRuleCoach`가 홍/청 모두 장단점·`event_id` 참조·3대 미션(`metric_key` 보유)·카탈로그 ID를 생성하고 `validate_report_refs` 통과.
- [ ] **Step 2: 테스트 실패 확인** — Run: `cargo test -p boxing-coach --test coach_core_tests` → Expected: FAIL.
- [ ] **Step 3: `catalog.rs`, `provider.rs`, `prompt.rs`, `parser.rs`, `rule_coach.rs`, `catalog/role_models.seed.json` 구현** — 실제 유튜브 URL은 임의 작성하지 않고 스키마 테스트용/미검증 플래그로 명시.
- [ ] **Step 4: 테스트 통과 확인** — Run: `cargo test -p boxing-coach --test coach_core_tests` → Expected: PASS (4 passed).
- [ ] **Step 5: 커밋** — `git add crates/boxing-coach catalog/role_models.seed.json Cargo.toml && git commit -m "feat(coach): add role-model catalog, think/JSON/Hangul parser, glossary prompts, and rule coach"`

---

### Task 7: `boxing-coach` Part 2 (플러그형 공급자 4계층 & 2패스 오케스트레이터)

**Files:**
- Create: `crates/boxing-coach/src/{discovery.rs, ollama.rs, llama_server.rs, cli.rs, cloud.rs, orchestrator.rs}`
- Modify: `crates/boxing-coach/src/lib.rs`
- Test: `crates/boxing-coach/tests/coach_providers_tests.rs`

**Interfaces:**
- Consumes: Task 6 `CoachProvider`, `CornerCoachRequest`, `extract_and_validate_corner_report`, `DeterministicRuleCoach`, Task 2 `SecretStore`
- Produces:
  - `pub struct HardwareInfo { pub total_ram_gb: f32, pub gpu_name: Option<String>, pub vram_gb: Option<f32> }`
  - `pub fn recommend_default_local_model(hw: &HardwareInfo) -> &'static str` (`vram_gb >= 12.0 && total_ram_gb >= 16.0` → `"gemma4:12b"`, 그 외 `"gemma4:e4b"`)
  - `pub struct DiscoveredProvider { pub provider_type: AiProviderType, pub name: String, pub status: String, pub supports_vision: bool, pub models: Vec<String>, pub experimental: bool }`
  - `pub async fn discover_providers(secret_store: &dyn SecretStore, custom_dory_llama_bin: Option<&Path>) -> Vec<DiscoveredProvider>` (Ollama `127.0.0.1:11434`, LM Studio `127.0.0.1:1234`, `claude`/`codex`/`gemini` CLI 탐색, Keyring 키 유무, Rule Coach 항상 포함)
  - `pub struct OllamaProvider` (`format: json_schema`, base64 키프레임 이미지 전달)
  - `pub struct ManagedLlamaServerProvider` (`--ctx-size 16384`, `mmproj` 비전 지원, 실험 `Dory2.0 4B` 전용 `loop_count: u8` 1/2/4 파라미터 & `temperature=1.0, top_p=0.95` 초기값 / 재시도 시 `0.4`)
  - `pub struct CliCoachProvider` (텍스트 전용 JSON, `cloud_consent_granted: bool` 필수 체크, `tokio::process::Command::new` 인자 배열 직접 전달, 타임아웃 120s)
  - `pub struct CloudApiProvider` (`Anthropic`, `OpenAi`, `Gemini`, `OpenAiCompat` — `SecretStore`에서 키 조회, 멀티모달 키프레임 첨부, `cloud_consent_granted: bool` 필수)
  - `pub struct OrchestratedReport { pub report: CoachingReportV1, pub used_provider_id: String, pub used_model: String, pub think_excerpt: Option<String>, pub fell_back_to_rule: bool, pub language_check_passed: bool }`
  - `pub struct CoachOrchestrator` (`pub async fn generate_dual_corner(&self, provider: &dyn CoachProvider, red: &CornerCoachRequest, blue: &CornerCoachRequest, rule_fallback: &DeterministicRuleCoach) -> OrchestratedReport` — 홍 1패스 + 청 1패스 순차 실행, 각 코너 최대 2회 보정 재시도, 실패 시 해당 코너 또는 전체 룰 코치 폴백)

- [ ] **Step 1: 실패 테스트 작성 (`coach_providers_tests.rs`)**
  - `hardware_tier_selects_e4b_vs_12b`: `(16GB RAM, no GPU)` → `"gemma4:e4b"`, `(16GB RAM, 12GB VRAM)` → `"gemma4:12b"`.
  - `orchestrator_retries_twice_then_falls_back_to_rule_coach` *(Review Focus #3)*: MockProvider가 3회 연속 깨진 JSON/영문 반환 시 정확히 3회 시도 후 `fell_back_to_rule=true` 반환, 유효 리포트 유지.
  - `orchestrator_runs_two_separate_passes_for_red_and_blue`: MockProvider 호출 기록이 `[Corner::Red, Corner::Blue]` 2회이며 병합된 `CoachingReportV1`이 양쪽 모두 채움.
  - `cli_and_cloud_require_explicit_consent`: `cloud_consent_granted=false` 시 네트워크/프로세스 호출 없이 즉시 `ConsentRequired` 오류.
  - `ollama_provider_sends_images_and_json_schema`: 로컬 mock HTTP 서버로 요청 payload에 `images`(base64)와 `format` 포함 확인.
- [ ] **Step 2: 테스트 실패 확인** — Run: `cargo test -p boxing-coach --test coach_providers_tests` → Expected: FAIL.
- [ ] **Step 3: 공급자 5종·자동 탐지·2패스 오케스트레이터 구현**.
- [ ] **Step 4: 테스트 통과 확인** — Run: `cargo test -p boxing-coach --test coach_providers_tests` → Expected: PASS (5 passed).
- [ ] **Step 5: 커밋** — `git add crates/boxing-coach && git commit -m "feat(coach): add Gemma 4/Ollama/llama-server/CLI/Cloud providers and 2-pass orchestrator"`

---

### Task 8: `boxing-server` Part 1 (Axum REST API, 보안 Range 스트리밍, 스왑/프리셋)

**Files:**
- Create: `crates/boxing-server/Cargo.toml`
- Create: `crates/boxing-server/src/{lib.rs, state.rs}`
- Create: `crates/boxing-server/src/routes/{mod.rs, sessions.rs, presets.rs, calendar.rs, ai.rs}`
- Test: `crates/boxing-server/tests/rest_api_tests.rs`

**Interfaces:**
- Consumes: `boxing_domain`, `boxing_storage`, `boxing_media`, `boxing_vision::swap_corners_in_frames`, `boxing_metrics::compute_session_metrics`, `boxing_coach`
- Produces:
  - `pub struct AppState { pub repo: StorageRepo, pub secrets: Arc<dyn SecretStore>, pub data_dir: PathBuf, pub catalog: Arc<RoleModelCatalog>, ... }`
  - `pub fn build_router(state: AppState) -> Router`
  - 엔드포인트:
    - `POST /api/sessions` (로컬 경로 등록 + `rfd` 다이얼로그 엔드포인트 `POST /api/dialog/pick-video` + 브라우저 드래그&드롭 멀티파트 업로드 `POST /api/sessions/upload` → `data_dir/videos/` 스트리밍 복사)
    - `GET /api/sessions`, `GET /api/sessions/:id`
    - `GET /api/sessions/:id/video` (`Range: bytes=...` 206 Partial Content; DB 등록 `video_path` 또는 `proxy_path` allowlist만 허용해 경로 순회 `..` 403 차단; 원본 이동/삭제 시 `404 {"code":"VIDEO_MISSING"}`)
    - `GET /api/sessions/:id/poses?round_id=`
    - `PATCH /api/sessions/:id/rounds` (라운드 경계 수정 → `.bpose` 재로드 후 지표/이벤트 재집계 `≤ 3s`)
    - `POST /api/sessions/:id/swap-corners` (`{ "from_ms": 0 }` → `swap_corners_in_frames` + 재집계 `≤ 3s`)
    - `POST /api/sessions/:id/clips` (지정 타임스탬프 MP4 클립 내보내기)
    - `GET/POST/PATCH /api/ring-presets`
    - `GET /api/calendar?month=YYYY-MM`, `GET /api/trends?profile_id=&from=&to=`, `GET /api/role-models`
    - `GET /api/ai/providers`, `POST /api/ai/providers/test`, `PUT /api/ai/providers/:id` (API 키는 `SecretStore` 저장, 응답 마스킹)

- [ ] **Step 1: 실패 테스트 작성 (`rest_api_tests.rs`)**
  - `video_stream_supports_range_blocks_traversal_and_reports_missing` *(Review Focus #5)*: `Range: bytes=0-15` → `206`, 미등록/경로 순회 `?path=../../etc/passwd` 또는 미존재 파일 → `403`/`404 VIDEO_MISSING`.
  - `swap_corners_endpoint_flips_metrics_without_pose_reinference`: 사전 저장된 `.bpose` 세션에 `POST /swap-corners` 호출 시 `offense_score`가 홍↔청 정확히 교대됨.
  - `ai_provider_put_stores_api_key_only_in_secret_store`: `PUT /api/ai/providers/anthropic` 후 DB 레코드에 평문 키 없음, `MemorySecretStore`에 저장됨.
  - `create_session_defaults_names_to_hongpro_cheongpro`: 이름 생략 시 `red_display_name == "홍프로"`, `blue_display_name == "청프로"`.
- [ ] **Step 2: 테스트 실패 확인** — Run: `cargo test -p boxing-server --test rest_api_tests` → Expected: FAIL.
- [ ] **Step 3: `boxing-server` REST 라우터 구현** — `tower-http` Range 지원 또는 수동 청크 응답, JSON 에러 포맷 통일.
- [ ] **Step 4: 테스트 통과 확인** — Run: `cargo test -p boxing-server --test rest_api_tests` → Expected: PASS (4 passed).
- [ ] **Step 5: 커밋** — `git add crates/boxing-server Cargo.toml && git commit -m "feat(server): add Axum REST API, safe Range streaming, corner swap, and keyring provider settings"`

---

### Task 9: `boxing-server` Part 2 (순차 GPU 작업 스케줄러, WebSocket, 재코칭, 미션 자동 채점)

**Files:**
- Create: `crates/boxing-server/src/jobs.rs`
- Create: `crates/boxing-server/src/routes/ws.rs`
- Modify: `crates/boxing-server/src/routes/sessions.rs` (`analyze`, `recoach` 연결)
- Modify: `crates/boxing-server/src/routes/mod.rs`
- Test: `crates/boxing-server/tests/job_scheduler_tests.rs`

**Interfaces:**
- Consumes: Task 2 `StorageRepo`, Task 3~7 파이프라인
- Produces:
  - `pub struct JobEvent { pub job_id: String, pub session_id: String, pub stage: JobStage, pub progress_pct: f32, pub eta_sec: Option<u32>, pub message: String }`
  - `pub struct JobScheduler` (`enqueue_analyze(session_id, opts) -> String`, `enqueue_recoach(session_id, provider_id, model_name, inference_params) -> String`, `cancel(job_id) -> bool`, `subscribe(&self) -> broadcast::Receiver<JobEvent>`)
  - `pub fn evaluate_mission(operator: MissionOperator, target: f32, baseline: f32, actual: f32) -> &'static str` (`"achieved"` | `"partial"` | `"missed"`)
  - `pub async fn grade_previous_missions_for_session(repo: &StorageRepo, session_id: &str) -> Result<u32>` (실명 `boxer_profile` 연결된 양 코너만 이전 미션 조회·자동 채점)
  - 엔드포인트: `POST /api/sessions/:id/analyze`, `POST /api/sessions/:id/recoach`, `POST /api/jobs/:job_id/cancel`, `GET /api/ws/jobs` (WebSocket)
  - GPU OOM 방지 불변식: `TrackingPose` 블록이 끝날 때 `PoseDetector` 인스턴스를 **반드시 `drop`**한 뒤 `GeneratingCoach` 단계를 시작한다.

- [ ] **Step 1: 실패 테스트 작성 (`job_scheduler_tests.rs`)**
  - `scheduler_enforces_drop_before_llm_and_streams_ws_stages`: Mock `PoseDetector` Drop 카운터가 `CoachProvider::generate_corner` 호출 시점에 이미 `1` 이상인지 단언하고, WS 이벤트가 `ExtractingAudio → DetectingRounds → TrackingPose → ComputingMetrics → ExtractingKeyframes → GeneratingCoach → Completed` 순서로 수신됨.
  - `mission_auto_grading_follows_named_boxer_across_corner_swap` *(Review Focus #4)*: 세션 1에서 `김복서`(홍)에게 `guard_drop_rate <= 18.0` 미션(baseline `30.0`) 부여 → 세션 2에서 `김복서`가 **청코너**로 스파링해 `16.0` 달성 시 `"achieved"`, `22.0`이면 `"partial"`, `31.0`이면 `"missed"`. 익명 `홍프로` 세션은 채점 건수 `0`.
  - `recoach_reuses_bpose_without_running_pose_detector`: `enqueue_recoach` 실행 시 `PoseDetector::detect` 호출 `0회`.
- [ ] **Step 2: 테스트 실패 확인** — Run: `cargo test -p boxing-server --test job_scheduler_tests` → Expected: FAIL.
- [ ] **Step 3: `jobs.rs`, `routes/ws.rs` 구현** — `tokio::sync::Semaphore::new(1)` 직렬 GPU 락 + `CancellationToken` 지원.
- [ ] **Step 4: 테스트 통과 확인** — Run: `cargo test -p boxing-server --test job_scheduler_tests` → Expected: PASS (3 passed).
- [ ] **Step 5: 커밋** — `git add crates/boxing-server && git commit -m "feat(server): add sequential GPU job scheduler, WS progress, recoach, and mission grading"`

---

### Task 10: 모델·런타임 관리 센터 & 유틸리티 스크립트

**Files:**
- Create: `crates/boxing-server/src/runtime_mgr.rs`
- Create: `crates/boxing-server/src/routes/runtime.rs`
- Create: `manifest/manifest.json`
- Create: `tools/export_onnx.py`
- Create: `tools/verify_youtube_catalog.py`
- Modify: `crates/boxing-server/src/routes/mod.rs`
- Test: `crates/boxing-server/tests/runtime_mgr_tests.rs`

**Interfaces:**
- Consumes: `boxing_server::state::AppState`, `reqwest`, `sha2`
- Produces:
  - `pub struct RuntimeArtifact { pub id: String, pub kind: String, pub version: String, pub url: String, pub sha256: String, pub size_bytes: u64, pub dest_rel_path: String, pub license_note: String }`
  - `pub struct RuntimeManifest { pub schema_version: u16, pub artifacts: Vec<RuntimeArtifact> }` (`ffmpeg`/`ffprobe` 안내, `onnxruntime` + DirectML EP DLL 기본 + 선택형 CUDA EP DLL 팩, `yolo26n-pose.onnx` / `yolo26m-pose.onnx` / `rtmpose-m.onnx`, 표준 `llama-server`, `Gemma 4 E4B/12B` GGUF + `mmproj`, 선택형 `OpenMDW-1.1` NOTICE 안내 포함)
  - `pub async fn download_with_resume_and_verify(client: &reqwest::Client, artifact: &RuntimeArtifact, dest_dir: &Path, on_progress: impl Fn(u64, u64)) -> Result<PathBuf>` (`.part` 파일 Range 이어받기 + 스트리밍 SHA-256 검증 + 불일치 시 `.quarantine` 이동 및 오류 반환)
  - 엔드포인트: `GET /api/runtime/status`, `POST /api/runtime/download` (`{ "artifact_id": "..." }`)

- [ ] **Step 1: 실패 테스트 작성 (`runtime_mgr_tests.rs`)**
  - `resume_download_appends_part_and_verifies_sha256`: 로컬 mock HTTP 서버가 Range `206` 반환 → `.part` 이어받기 성공, SHA-256 일치 시 최종 파일 이동.
  - `sha256_mismatch_quarantines_corrupted_file`: 해시 불일치 시 `Err` 반환 및 최종 경로 부재 + `.quarantine` 생성 확인.
- [ ] **Step 2: 테스트 실패 확인** — Run: `cargo test -p boxing-server --test runtime_mgr_tests` → Expected: FAIL.
- [ ] **Step 3: `runtime_mgr.rs`, `routes/runtime.rs`, `manifest/manifest.json`, `tools/export_onnx.py`, `tools/verify_youtube_catalog.py` 구현** — `verify_youtube_catalog.py`는 공개 YouTube oEmbed로 임베드 가능 여부를 점검해 `catalog/role_models.seed.json`을 채우는 오프라인 보조 스크립트.
- [ ] **Step 4: 테스트 통과 확인** — Run: `cargo test -p boxing-server --test runtime_mgr_tests` → Expected: PASS (2 passed).
- [ ] **Step 5: 커밋** — `git add crates/boxing-server manifest tools && git commit -m "feat(runtime): add resumable SHA-256 model downloader, manifest, and helper scripts"`

---

### Task 11: `web/` Part 1 (Vite/React/TS 스캐폴드, 캘린더, 등록·링 캘리브레이션, 진행률)

**Files:**
- Create: `web/package.json`, `web/tsconfig.json`, `web/vite.config.ts`, `web/index.html`
- Create: `web/src/{main.tsx, App.tsx, index.css}`
- Create: `web/src/types/api.ts`, `web/src/api/client.ts`
- Create: `web/src/pages/{CalendarPage.tsx, UploadCalibratePage.tsx}`
- Create: `web/src/components/JobProgressBar.tsx`

**Interfaces:**
- Consumes: Task 8·9·10 REST/WS API (`/api/sessions`, `/api/dialog/pick-video`, `/api/sessions/upload`, `/api/ring-presets`, `/api/calendar`, `/api/ws/jobs`)
- Produces:
  - `web/dist/` 정적 번들 (`rust-embed` 임베드 대상)
  - `CalendarPage`: 월간/주간 캘린더, 일자별 세션 카드(**홍·청 대칭 점수/미션 표시**), 상단 AI 엔진 상태 배지(`[AI: Gemma 4 E4B (비전)]`).
  - `UploadCalibratePage`: 네이티브 파일 선택(`rfd`)·경로 입력·브라우저 드래그&드롭 업로드, 촬영일 자동 추출 표시/수동 수정, 홍/청 이름(`홍프로`/`청프로` 플레이스홀더) 및 선택적 `boxer_profile`/`primary_corner` 연결, **대표 프레임 위 링 바닥 4코너 클릭 + 세션별 꼭짓점 드래그 미세보정 + 홍/청 기둥 영역 클릭 + 프리셋 저장**.
  - `JobProgressBar`: WebSocket `/api/ws/jobs` 실시간 단계/진행률/ETA/취소 버튼.

- [ ] **Step 1: 실패 테스트/빌드 기반 구성** — `pnpm`으로 React 19, Vite, TypeScript, Vitest, Testing Library 설치 및 `CalendarPage.test.tsx`(홍·청 대칭 점수 렌더링, 익명 미션 배지 표기), `UploadCalibratePage.test.tsx`(4코너 드래그 좌표 업데이트 + 미입력 기본값 전송) 작성.
- [ ] **Step 2: 테스트 실패 확인** — Run: `pnpm --dir web test -- --run` → Expected: FAIL.
- [ ] **Step 3: API 클라이언트, 타입, `CalendarPage`, `UploadCalibratePage`, `JobProgressBar` 구현**.
- [ ] **Step 4: 테스트 및 빌드 확인** — Run: `pnpm --dir web test -- --run && pnpm --dir web build` → Expected: PASS 및 `web/dist/index.html` 생성.
- [ ] **Step 5: 커밋** — `git add web && git commit -m "feat(web): scaffold React UI with calendar dashboard, ring calibration, and WS progress"`

---

### Task 12: `web/` Part 2 (스켈레톤 플레이어, 코칭/롤모델, AI/런타임 설정)

**Files:**
- Create: `web/src/components/{SkeletonPlayer.tsx, RoundTimeline.tsx, MetricsPanel.tsx, CoachingPanel.tsx, RoleModelEmbed.tsx}`
- Create: `web/src/pages/{AnalysisPage.tsx, SettingsPage.tsx}`
- Modify: `web/src/App.tsx`

**Interfaces:**
- Consumes: Task 11 `api/client.ts`, `types/api.ts` 및 Task 8·9·10 API
- Produces:
  - `SkeletonPlayer`: HTML5 `<video>` + 동기화 `<canvas>`(`pts_ms` 이진 탐색 오차 ≤ 1프레임), 17-관절 뼈대·펀치 궤적 잔상·턱선 가드선·가드 드롭 붉은 하이라이트, `0.25x / 0.5x / 1x / 1.5x`, 좌/우 1프레임 스텝, `[⇄ 홍/청 스왑]` 버튼, `[VIDEO_MISSING]` 재연결 안내 배너.
  - `RoundTimeline`: 라운드 경계 드래그 편집(`PARTIAL_R1` 배지 포함), `PATCH /api/sessions/:id/rounds` 저장 및 재집계.
  - `MetricsPanel`: 홍/청 공격·방어·종합 점수 세부 가중치 펼침, 펀치 분포, 속도(`m/s` 또는 `체고/s`), `6×6` 링 컨트롤 히트맵, 교전 거리 분포, `1R→2R→3R` 체력 저하 곡선.
  - `CoachingPanel`: `[홍팀 | 청팀]` 탭 전환, 상세 리뷰·장단점·해결책·드릴·3대 미션, 각 카드 `[장면 재생 ▶]` 클릭 시 `max(0, start_ms - 2000)`에서 `0.5x` 자동 재생, `[클립 저장]`(`POST /api/sessions/:id/clips`).
  - `RoleModelEmbed`: `https://www.youtube-nocookie.com/embed/{videoId}?start={startSec}` 임베드 + 오류 코드(101/150/오프라인) 시 `YouTube에서 열기` 딥링크 폴백.
  - `SettingsPage`: `Gemma 4 E4B/12B` 기본 카드(키프레임 장수·컨텍스트), 자동 감지 로컬(`Ollama`/`LM Studio`/`Qwen 3.5`/`Nemotron 3.5 Bolt`/`Dory2.0 4B [실험/텍스트 · Loop 1/2/4 · 로컬 경로]`), 공식 CLI(외부 전송 동의 체크박스), Cloud API 키(OS Keyring), 내장 룰 코치, `연결 테스트`, `재코칭`, `런타임 관리 센터`(다운로드/SHA-256 상태).

- [ ] **Step 1: 실패 테스트 작성 (`AnalysisComponents.test.tsx`)**
  - `skeleton_player_syncs_nearest_pts_ms`: `currentTime=0.048`에서 `pts_ms=50` 포즈 프레임 선택.
  - `coaching_panel_jumps_minus_2s_at_half_speed`: `[장면 재생 ▶]` 클릭 시 콜백 `(event.start_ms - 2000, 0.5)` 호출.
  - `role_model_embed_falls_back_on_error`: 임베드 에러 발생 시 `https://www.youtube.com/watch?v=...` 외부 링크 노출.
- [ ] **Step 2: 테스트 실패 확인** — Run: `pnpm --dir web test -- --run` → Expected: FAIL.
- [ ] **Step 3: 컴포넌트 5종 및 `AnalysisPage`, `SettingsPage` 구현 + `App.tsx` 라우팅 연결**.
- [ ] **Step 4: 테스트 및 빌드 확인** — Run: `pnpm --dir web test -- --run && pnpm --dir web build` → Expected: PASS 및 `web/dist/` 갱신.
- [ ] **Step 5: 커밋** — `git add web && git commit -m "feat(web): add skeleton overlay player, dual-corner coaching, YouTube embed, and AI/runtime settings"`

---

### Task 13: `boxing-app` 단일 바이너리 내장, 패키징 & 종단간 검증

**Files:**
- Create: `crates/boxing-app/Cargo.toml`
- Create: `crates/boxing-app/src/main.rs`
- Create: `scripts/build-windows-portable.ps1`
- Modify: `Cargo.toml` (workspace member 추가)

**Interfaces:**
- Consumes: `boxing_server::{AppState, build_router}`, `boxing_storage::{StorageRepo, KeyringSecretStore}`, `boxing_coach::RoleModelCatalog`, `web/dist/` (`rust-embed`)
- Produces:
  - CLI 플래그: `--mode <local|server>`(기본 `local`, `server`는 안내 후 Phase 2 구현 예정 메시지 반환), `--portable`(실행 파일 옆 `./data` 사용, 기본 `%LOCALAPPDATA%\KoreaBoxingAnalysis\`), `--port <u16>`(기본 `0` 또는 `17890` 탐색), `--no-browser`.
  - 정적 UI 폴백 핸들러: `/api/*` 외 모든 경로는 `rust-embed`의 `web/dist/`에서 제공(SPA fallback `index.html`).
  - 기본 바인딩: `127.0.0.1:<port>` (로컬 모드 외부 노출 차단), 기동 직후 기본 브라우저 자동 오픈(`--no-browser` 미지정 시).
  - `scripts/build-windows-portable.ps1`: `pnpm --dir web build` → `cargo build --release --target x86_64-pc-windows-msvc -p boxing-app` → `target/.../boxing-app.exe`를 `dist/KoreaBoxingAnalysis.exe`로 복사하고 **`≤ 40 MB` 크기 검증** 실패 시 non-zero 종료.

- [ ] **Step 1: `boxing-app` 통합 테스트 작성 (`crates/boxing-app/tests/smoke_tests.rs`)**
  - `embedded_index_html_and_health_api_respond`: `build_router` + `rust-embed` 통합 라우터에서 `GET /` → `200 text/html`, `GET /api/calendar?month=2026-12` → `200 application/json`, `--portable` 경로 생성 규칙 검증.
- [ ] **Step 2: 테스트 실패 확인** — Run: `cargo test -p boxing-app` → Expected: FAIL.
- [ ] **Step 3: `crates/boxing-app/src/main.rs` 및 `scripts/build-windows-portable.ps1` 구현**.
- [ ] **Step 4: 전체 검증 실행**
  - Run: `cargo test --workspace && pnpm --dir web test -- --run && pnpm --dir web build && cargo build --release -p boxing-app && ls -lh target/release/boxing-app`
  - Expected: 모든 Rust/Web 단위·통합 테스트 PASS, 릴리스 바이너리 크기 `≤ 40 MB`.
  - (선택 통합 검증 — `ffmpeg` 설치 시: `sudo apt-get install -y ffmpeg` 후 Google Drive 실측 영상 `2026-10-22`로 `probe_video` → `extract_audio_pcm_16k` → `detect_buzzers` → `segment_rounds` 실행해 `PARTIAL_R1(0..~160s)` + `R2(~190s..~370s)` 검출 확인)
- [ ] **Step 5: 커밋** — `git add crates/boxing-app scripts/build-windows-portable.ps1 Cargo.toml && git commit -m "feat(app): embed web UI into single portable binary and add Windows packaging script"`

---

## Self-Review Check (2026-12-28)
- **Spec coverage:** `FR-01`(T3,T8,T11), `FR-02`(T4,T8,T11), `FR-03`(T3,T8,T12), `FR-04`(T4,T8,T12), `FR-05`(T2,T3,T4,T12), `FR-06`(T5,T12), `FR-07`(T6,T7,T12), `FR-08`(T2,T6,T7,T9,T12), `FR-09`(T6,T10,T12), `FR-10`(T7,T8,T12), `FR-11`(T2,T8,T11), `FR-12`(T9,T11), `FR-13`(T10,T12), `NFR-01~07`(전 태스크 분산 + T13 크기 검증).
- **Type consistency:** `Corner`, `PoseFrame`, `RingCalibration`, `RoundSegment`, `RoundMetrics`, `KeyEvent`, `CoachingReportV1`, `CoachProvider`, `CornerCoachRequest`, `SecretStore`, `StorageRepo`, `swap_corners_in_frames`, `lookup_frame_by_pts`, `validate_report_refs` 전 태스크 시그니처 일치 확인.
- **Review Focus:** 5개 항목 모두 소유 태스크 테스트에 명시적으로 고정됨(`#1→T3,T4`, `#2→T4`, `#3→T6,T7`, `#4→T2,T9`, `#5→T3,T8`).
- **Scope:** Phase 2(`FR-14`, `V1.1`, 코드 서명)는 계획 헤더에서 명확히 후속 계획으로 분리.
- **Proportionality:** 불필요한 전체 함수 구현 본문 없이 시그니처·상수·테스트 단언·명령 중심으로 간결하게 유지.
