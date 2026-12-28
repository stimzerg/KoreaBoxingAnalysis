import type { DateSource, JobStage, SessionStatus } from "../types/api";

export const JOB_STAGE_LABELS: Record<JobStage, string> = {
  Queued: "대기열 등록",
  ExtractingAudio: "오디오 추출",
  DetectingRounds: "라운드 감지",
  TrackingPose: "포즈 추적",
  ComputingMetrics: "지표 계산",
  ExtractingKeyframes: "핵심 프레임 추출",
  GeneratingCoach: "AI 코칭 생성",
  Completed: "분석 완료",
  Failed: "분석 실패",
  Cancelled: "분석 취소됨",
};

export const TERMINAL_JOB_STAGES: ReadonlySet<JobStage> = new Set([
  "Completed",
  "Failed",
  "Cancelled",
]);

export const SESSION_STATUS_LABELS: Record<string, string> = {
  registered: "등록됨",
  queued: "대기 중",
  analyzing: "분석 중",
  completed: "분석 완료",
  failed: "실패",
  cancelled: "취소됨",
};

export const DATE_SOURCE_LABELS: Record<DateSource, string> = {
  Metadata: "영상 메타데이터",
  Filename: "파일명 추출",
  Mtime: "파일 수정 시각",
  Manual: "수동 입력",
};

export function getJobStageLabel(stage: JobStage): string {
  return JOB_STAGE_LABELS[stage] ?? stage;
}

export function getSessionStatusLabel(status: SessionStatus): string {
  return SESSION_STATUS_LABELS[status] ?? status;
}

export function formatScore(score: number | null | undefined): string {
  if (score === null || score === undefined || Number.isNaN(score)) {
    return "—";
  }
  return score.toFixed(1);
}

export function formatDurationMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "—";
  const totalSec = Math.round(ms / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

export function formatEtaSec(etaSec: number | null | undefined): string | null {
  if (etaSec === null || etaSec === undefined || !Number.isFinite(etaSec) || etaSec <= 0) {
    return null;
  }
  if (etaSec < 60) {
    return `${Math.round(etaSec)}초 남음`;
  }
  const mins = Math.floor(etaSec / 60);
  const secs = Math.round(etaSec % 60);
  return secs > 0 ? `${mins}분 ${secs}초 남음` : `${mins}분 남음`;
}

export const PUNCH_TYPE_LABELS: Record<string, string> = {
  Jab: "잽",
  Cross: "크로스",
  Hook: "훅",
  Uppercut: "어퍼컷",
  Body: "바디",
};

export const EVENT_TYPE_LABELS: Record<string, string> = {
  punch: "펀치",
  recoil_delay: "회수 지연",
  guard_drop: "가드 드롭",
  near_exchange: "근접 공방",
  combo: "콤비네이션",
  slip_weave: "슬립/위빙",
  corner_trapped: "코너 몰림",
  fatigue_drop: "체력 저하",
};

export const METRIC_KEY_LABELS: Record<string, string> = {
  guard_drop_rate: "가드 드롭률 (%)",
  guard_keep_pct: "가드 유지율 (%)",
  recoil_avg_ms: "평균 회수 지연 (ms)",
  punches_per_min: "분당 펀치 수",
  center_control_pct: "중앙 점유율 (%)",
  slip_weave_count: "슬립/위빙 횟수",
  near_exchange_rate: "근접 공방 비율 (%)",
};

export const MISSION_STATUS_LABELS: Record<string, string> = {
  pending: "진행 중",
  achieved: "달성",
  partial: "부분 달성",
  missed: "미달성",
};

export const RUNTIME_STATE_LABELS: Record<string, string> = {
  installed: "설치됨",
  downloading: "다운로드 중",
  partial: "부분 다운로드",
  quarantined: "격리됨 (검증 실패)",
  manual_only: "수동 설치",
  placeholder: "준비 중 (미고정)",
  not_installed: "미설치",
  error: "오류",
};

export const PROVIDER_STATUS_LABELS: Record<string, string> = {
  running: "실행 중",
  configured: "설정됨",
  installed: "설치됨",
  available: "사용 가능",
  unreachable: "연결 불가",
  key_missing: "키 미설정",
  binary_missing: "바이너리 없음",
  not_configured: "미설정",
  unconfigured: "미설정",
  invalid_url: "잘못된 URL",
  not_installed: "미설치",
  unavailable: "사용 불가",
};

export function formatTimeMs(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "0:00.0";
  const totalTenths = Math.round(ms / 100);
  const tenths = totalTenths % 10;
  const totalSec = Math.floor(totalTenths / 10);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${mins}:${String(secs).padStart(2, "0")}.${tenths}`;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

