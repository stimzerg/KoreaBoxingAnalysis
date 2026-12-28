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
