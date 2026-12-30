// Exact TypeScript mirrors of Rust backend contracts (boxing-domain, boxing-storage, boxing-coach, boxing-server).
// Note: Rust serde defaults to PascalCase for enums across REST, WS, and JSON fields.

export const DEFAULT_RED_NAME = "홍프로";
export const DEFAULT_BLUE_NAME = "청프로";

export type Corner = "Red" | "Blue";

export type DateSource = "Metadata" | "Filename" | "Mtime" | "Manual";

export type ConfidenceLevel = "High" | "Medium" | "Low";

export type PunchType = "Jab" | "Cross" | "Hook" | "Uppercut" | "Body";

export type MissionOperator = "Lte" | "Gte";

export type JobStage =
  | "Queued"
  | "ExtractingAudio"
  | "DetectingRounds"
  | "TrackingPose"
  | "ComputingMetrics"
  | "ExtractingKeyframes"
  | "GeneratingCoach"
  | "Completed"
  | "Failed"
  | "Cancelled";

export type AiProviderType =
  | "Ollama"
  | "ManagedLlama"
  | "LmStudio"
  | "LocalGguf"
  | "Cli"
  | "Anthropic"
  | "OpenAi"
  | "Gemini"
  | "OpenAiCompat"
  | "Rule";

export type SessionStatus =
  | "registered"
  | "queued"
  | "analyzing"
  | "completed"
  | "failed"
  | "cancelled"
  | string;

export type MissionStatus = "pending" | "achieved" | "partial" | "missed" | string;

export interface ApiErrorBody {
  code: string;
  error: string;
}

export interface Point2D {
  x: number;
  y: number;
}

export interface RingCalibration {
  corners: [Point2D, Point2D, Point2D, Point2D];
  width_m: number;
  height_m: number;
  red_post: Point2D;
  blue_post: Point2D;
}

export interface RoundSegment {
  id: string;
  round_number: number;
  label: string;
  start_ms: number;
  end_ms: number;
  is_partial: boolean;
  detect_source: string;
  confidence: number;
  corner_swapped: boolean;
}

export interface Keypoint {
  x: number;
  y: number;
  conf: number;
}

export interface DetectedPerson {
  corner: Corner | null;
  track_id: number;
  bbox: [number, number, number, number];
  conf: number;
  kpts: Keypoint[];
  smooth_kpts: Keypoint[];
}

export interface PoseFrame {
  frame_idx: number;
  pts_ms: number;
  persons: DetectedPerson[];
}

export interface ScoreBreakdown {
  has_data?: boolean;
  offense?: {
    near_exchange_norm: number;
    diversity_entropy: number;
    activity_rate_norm: number;
    speed_recoil_norm: number;
    ring_control_norm: number;
    speed_norm: number;
    recoil_norm: number;
    weights: Record<string, number>;
    score: number;
  };
  defense?: {
    guard_keep_pct: number;
    evasion_norm: number;
    exposure_pct: number;
    corner_trapped_pct: number;
    guard_eval_frames: number;
    exposure_eval_frames: number;
    weights: Record<string, number>;
    score: number;
  };
  total_weights?: {
    offense: number;
    defense: number;
  };
  total_score?: number;
  [key: string]: unknown;
}

export interface RoundMetrics {
  round_id: string;
  corner: Corner;
  punch_total: number;
  punches_per_min: number;
  punch_breakdown: Partial<Record<PunchType, number>>;
  wrist_speed_avg_mps: number;
  wrist_speed_max_mps: number;
  speed_unit: string;
  distance_moved_m: number;
  center_control_pct: number;
  range_dist_pct: [number, number, number];
  guard_keep_pct: number;
  guard_drop_count: number;
  recoil_avg_ms: number;
  slip_weave_count: number;
  near_exchange_rate: number;
  fatigue_delta_pct: number | null;
  offense_score: number;
  defense_score: number;
  total_score: number;
  score_breakdown: ScoreBreakdown;
  confidence: ConfidenceLevel;
}

export interface KeyEvent {
  id: string;
  round_id: string;
  corner: Corner;
  event_type: string;
  start_ms: number;
  end_ms: number;
  peak_ms: number;
  metric_value: number;
  severity: string;
  summary_hint: string;
  keyframe_path: string | null;
}

export interface EvidencedPoint {
  title_ko: string;
  detail_ko: string;
  solution_ko: string;
  event_ids: string[];
}

export interface DrillPrescription {
  category: string;
  name_ko: string;
  sets_rounds: string;
  focus_ko: string;
}

export interface MissionSpec {
  title_ko: string;
  metric_key: string;
  operator: MissionOperator;
  target_value: number;
  baseline_value: number;
}

export interface RoundCoachingNote {
  round_label: string;
  focus_tag: string;
  summary_ko: string;
  adjustment_ko: string;
}

export interface TacticalMatchupPlan {
  fighter_style_ko: string;
  vs_opponent_edge_ko: string;
  vs_opponent_risk_ko: string;
  range_plan_ko: string;
  priority_cue_ko: string;
}

export interface CornerCoachingReport {
  corner: Corner;
  summary_ko: string;
  offense_review_ko: string;
  defense_review_ko: string;
  strengths: EvidencedPoint[];
  weaknesses: EvidencedPoint[];
  drills: DrillPrescription[];
  missions: MissionSpec[];
  role_model_ids: string[];
  tactical_plan?: TacticalMatchupPlan | null;
  round_notes?: RoundCoachingNote[];
}

export interface CoachingReportV1 {
  schema_version: number;
  red: CornerCoachingReport;
  blue: CornerCoachingReport;
}

export interface BoxerProfileRow {
  id: string;
  tenant_id: string;
  owner_user_id: string | null;
  name: string;
  stance: string;
  weight_class: string | null;
  notes: string | null;
  is_anonymous: boolean;
  created_at: string;
}

export interface RingPresetRow {
  id: string;
  tenant_id: string;
  name: string;
  calibration: RingCalibration;
  roi_polygon_json: string | null;
  timer_fingerprint_blob: number[] | null;
  created_at: string;
  updated_at: string;
}

export interface SessionRow {
  id: string;
  tenant_id: string;
  owner_user_id: string | null;
  video_path: string;
  proxy_path: string | null;
  video_hash: string | null;
  recorded_date: string;
  date_source: DateSource;
  duration_ms: number;
  fps: number;
  width: number;
  height: number;
  red_profile_id: string | null;
  blue_profile_id: string | null;
  red_display_name: string;
  blue_display_name: string;
  primary_corner: Corner | null;
  ring_preset_id: string | null;
  calibration_json: string | null;
  pose_cache_path: string | null;
  pose_model_id: string | null;
  status: SessionStatus;
  created_at: string;
}

export interface CoachingReportRow {
  id: string;
  tenant_id: string;
  session_id: string;
  provider_id: string;
  model_name: string;
  inference_params_json: string;
  raw_think_excerpt: string | null;
  report: CoachingReportV1;
  language_check_passed: boolean;
  is_active: boolean;
  created_at: string;
}

export interface MissionRow {
  id: string;
  tenant_id: string;
  session_id: string;
  profile_id: string;
  corner: Corner;
  title: string;
  metric_key: string;
  operator: MissionOperator;
  target_value: number;
  baseline_value: number;
  eval_session_id: string | null;
  eval_value: number | null;
  status: MissionStatus;
  created_at: string;
}

export interface CalendarSessionSummary {
  session_id: string;
  red_display_name: string;
  blue_display_name: string;
  primary_corner: Corner | null;
  red_avg_score: number | null;
  blue_avg_score: number | null;
  status: SessionStatus;
  pending_mission_count: number;
  achieved_mission_count: number;
  partial_mission_count: number;
  missed_mission_count: number;
}

export interface CalendarDaySummary {
  date: string;
  session_count: number;
  sessions: CalendarSessionSummary[];
}

export interface TrendPoint {
  session_id: string;
  recorded_date: string;
  corner: Corner;
  display_name: string;
  round_count: number;
  avg_offense_score: number;
  avg_defense_score: number;
  avg_total_score: number;
  total_punches: number;
  avg_guard_keep_pct: number;
  avg_wrist_speed_mps: number;
}

export interface TrendsResponse {
  profile_id: string | null;
  from: string;
  to: string;
  points: TrendPoint[];
}

export interface RoleModelEntry {
  id: string;
  boxer_name: string;
  style_tags: string[];
  skill_tags: string[];
  youtube_video_id: string;
  title: string;
  start_sec: number;
  coaching_focus_ko: string;
  embed_allowed: boolean;
}

export interface CreateSessionRequest {
  video_path: string;
  proxy_path?: string;
  red_profile_id?: string;
  blue_profile_id?: string;
  red_display_name?: string;
  blue_display_name?: string;
  primary_corner?: Corner;
  ring_preset_id?: string;
  calibration?: RingCalibration;
  recorded_date?: string;
  creation_time?: string;
  duration_ms?: number;
  fps?: number;
  width?: number;
  height?: number;
  pose_cache_path?: string;
  pose_model_id?: string;
}

export interface UploadSessionParams {
  file: File;
  red_display_name?: string;
  blue_display_name?: string;
  red_profile_id?: string;
  blue_profile_id?: string;
  ring_preset_id?: string;
  recorded_date?: string;
  primary_corner?: Corner;
}

export interface ListSessionsQuery {
  from?: string;
  to?: string;
  name?: string;
  profile_id?: string;
}

export interface SessionDetailResponse {
  session: SessionRow;
  rounds: RoundSegment[];
  round_metrics: RoundMetrics[];
  key_events: KeyEvent[];
  active_report: CoachingReportRow | null;
  missions: MissionRow[];
}

export interface BposeHeader {
  version: number;
  fps: number;
  width: number;
  height: number;
  model_id: string;
  frame_count: number;
  ring_json: string;
}

export interface PosesResponse {
  header: BposeHeader;
  frames: PoseFrame[];
}

export interface PatchRoundsRequest {
  rounds: RoundSegment[];
}

export interface RecomputeResponse {
  session_id: string;
  rounds: RoundSegment[];
  round_metrics: RoundMetrics[];
  key_events: KeyEvent[];
  heatmap_grid_red: number[][];
  heatmap_grid_blue: number[][];
}

export interface SwapCornersRequest {
  from_ms: number;
}

export interface SwapCornersResponse extends RecomputeResponse {
  from_ms: number;
}

export interface ExportClipRequest {
  start_ms: number;
  end_ms: number;
  label?: string;
}

export interface ExportClipResponse {
  clip_path: string;
  start_ms: number;
  end_ms: number;
  label: string | null;
}

export interface PickVideoResponse {
  video_path: string | null;
  cancelled: boolean;
}

export interface AnalyzeOptions {
  provider_id?: string;
  model_name?: string;
  inference_params?: Record<string, unknown>;
  cloud_consent_granted?: boolean;
  use_english_glossary?: boolean;
  generate_proxy?: boolean;
  sample_fps?: number;
  pose_model_id?: string;
}

export interface RecoachRequest {
  provider_id?: string;
  model_name?: string;
  inference_params?: Record<string, unknown>;
  cloud_consent_granted?: boolean;
  use_english_glossary?: boolean;
}

export interface EnqueueJobResponse {
  job_id: string;
  session_id: string;
  stage: JobStage;
}

export interface CancelJobResponse {
  job_id: string;
  cancelled: boolean;
}

export interface JobEvent {
  job_id: string;
  session_id: string;
  stage: JobStage;
  progress_pct: number;
  eta_sec: number | null;
  message: string;
}

export interface CreateRingPresetRequest {
  id?: string;
  name: string;
  calibration: RingCalibration;
  roi_polygon_json?: string;
  timer_fingerprint_blob?: number[];
}

export interface PatchRingPresetRequest {
  id?: string;
  name?: string;
  calibration?: RingCalibration;
  roi_polygon_json?: string | null;
  timer_fingerprint_blob?: number[] | null;
}

export interface DiscoveredProvider {
  provider_type: AiProviderType;
  name: string;
  status: string;
  supports_vision: boolean;
  models: string[];
  experimental: boolean;
}

export interface AiProviderConfigView {
  id: string;
  provider_type: AiProviderType;
  display_name: string;
  base_url: string | null;
  default_model: string | null;
  supports_vision: boolean;
  default_params_json: string;
  has_api_key: boolean;
  secret_ref: string | null;
  enabled: boolean;
  priority: number;
  updated_at: string;
}

export interface AiProvidersListResponse {
  discovered: DiscoveredProvider[];
  configs: AiProviderConfigView[];
}

export interface UpsertAiProviderRequest {
  provider_type?: AiProviderType;
  display_name?: string;
  base_url?: string;
  default_model?: string;
  supports_vision?: boolean;
  default_params_json?: string;
  api_key?: string;
  enabled?: boolean;
  priority?: number;
}

export interface TestAiProviderRequest {
  provider_id?: string;
  provider_type?: AiProviderType;
  base_url?: string;
  model?: string;
}

export interface TestAiProviderResponse {
  ok: boolean;
  provider_id: string | null;
  provider_type: AiProviderType;
  status: string;
  message: string;
}

export interface RuntimeArtifactStatus {
  id: string;
  kind: string;
  version: string;
  url: string;
  sha256: string;
  size_bytes: number;
  dest_rel_path: string;
  dest_path: string;
  license_note: string;
  manifest_status: string;
  notes: string | null;
  downloadable: boolean;
  installed: boolean;
  installed_bytes: number | null;
  partial_bytes: number;
  quarantined: boolean;
  state: string;
  downloaded_bytes: number;
  total_bytes: number;
  progress_pct: number;
  last_error: string | null;
  active_job_id: string | null;
}

export interface RuntimeStatusResponse {
  schema_version: number;
  data_dir: string;
  manifest_path: string | null;
  ffmpeg_found: boolean;
  ffprobe_found: boolean;
  artifacts: RuntimeArtifactStatus[];
}

export interface DownloadArtifactResponse {
  job_id: string;
  artifact_id: string;
  status: "downloading";
  dest_path: string;
}

export interface JobStatus {
  job_id: string;
  session_id: string;
  kind: string;
  stage: JobStage;
  progress_pct: number;
  eta_sec: number | null;
  message: string;
  cancelled: boolean;
}
