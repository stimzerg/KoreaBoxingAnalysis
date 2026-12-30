import { useEffect, useRef, useState } from "react";
import { ApiClientError, cancelJob, connectJobsWebSocket } from "../api/client";
import type { JobEvent, JobStage } from "../types/api";
import {
  formatEtaSec,
  getJobStageLabel,
  TERMINAL_JOB_STAGES,
} from "./labels";

export interface JobProgressBarProps {
  jobId: string;
  sessionId?: string;
  initialStage?: JobStage;
  initialProgressPct?: number;
  allowCancel?: boolean;
  variant?: "analysis" | "download";
  onProgress?: (event: JobEvent) => void;
  onComplete?: (event: JobEvent) => void;
  onError?: (event: JobEvent) => void;
  onOpenSession?: (sessionId: string) => void;
}

const DOWNLOAD_STAGE_LABELS: Record<JobStage, string> = {
  Queued: "다운로드 대기",
  ExtractingAudio: "다운로드 중",
  DetectingRounds: "다운로드 중",
  TrackingPose: "다운로드 중",
  ComputingMetrics: "무결성 검증 중",
  ExtractingKeyframes: "다운로드 중",
  GeneratingCoach: "다운로드 중",
  Completed: "다운로드 완료",
  Failed: "다운로드 실패",
  Cancelled: "다운로드 취소됨",
};

export function JobProgressBar({
  jobId,
  sessionId,
  initialStage = "Queued",
  initialProgressPct,
  allowCancel = true,
  variant = "analysis",
  onProgress,
  onComplete,
  onError,
  onOpenSession,
}: JobProgressBarProps) {
  const resolvedInitialPct =
    initialProgressPct !== undefined
      ? Math.max(0, Math.min(100, initialProgressPct))
      : initialStage === "Completed"
        ? 100
        : 0;
  const [stage, setStage] = useState<JobStage>(initialStage);
  const [progressPct, setProgressPct] = useState<number>(resolvedInitialPct);
  const [etaSec, setEtaSec] = useState<number | null>(null);
  const [message, setMessage] = useState<string>("");
  const [wsStatus, setWsStatus] = useState<"connecting" | "open" | "closed" | "error">(
    "connecting",
  );
  const [cancelling, setCancelling] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const onProgressRef = useRef(onProgress);
  const onCompleteRef = useRef(onComplete);
  const onErrorRef = useRef(onError);
  const initialStageRef = useRef(initialStage);
  const initialProgressPctRef = useRef(initialProgressPct);
  const completedNotifiedJobRef = useRef<string | null>(null);
  const failedNotifiedJobRef = useRef<string | null>(null);
  const prevJobIdRef = useRef<string>(jobId);
  onProgressRef.current = onProgress;
  onCompleteRef.current = onComplete;
  onErrorRef.current = onError;
  initialStageRef.current = initialStage;
  initialProgressPctRef.current = initialProgressPct;

  useEffect(() => {
    if (prevJobIdRef.current === jobId) {
      return;
    }
    prevJobIdRef.current = jobId;
    const nextStage = initialStageRef.current;
    const nextPct =
      initialProgressPctRef.current !== undefined
        ? Math.max(0, Math.min(100, initialProgressPctRef.current))
        : nextStage === "Completed"
          ? 100
          : 0;
    setStage(nextStage);
    setProgressPct(nextPct);
    setEtaSec(null);
    setMessage("");
    setActionError(null);
    setCancelling(false);
  }, [jobId]);

  useEffect(() => {
    const handle = connectJobsWebSocket({
      sessionId,
      jobId,
      onStatusChange: setWsStatus,
      onEvent: (event) => {
        if (event.job_id !== jobId) return;
        setStage(event.stage);
        setProgressPct(Math.max(0, Math.min(100, event.progress_pct)));
        setEtaSec(event.eta_sec);
        setMessage(event.message);
        onProgressRef.current?.(event);
        if (event.stage === "Completed") {
          if (completedNotifiedJobRef.current !== jobId) {
            completedNotifiedJobRef.current = jobId;
            onCompleteRef.current?.(event);
          }
        } else if (event.stage === "Failed") {
          if (failedNotifiedJobRef.current !== jobId) {
            failedNotifiedJobRef.current = jobId;
            onErrorRef.current?.(event);
          }
        }
      },
    });
    return () => {
      handle.close();
    };
  }, [jobId, sessionId]);

  const isTerminal = TERMINAL_JOB_STAGES.has(stage);
  const clampedPct = Math.round(Math.max(0, Math.min(100, progressPct)));
  const stageLabel =
    variant === "download"
      ? (DOWNLOAD_STAGE_LABELS[stage] ?? getJobStageLabel(stage))
      : getJobStageLabel(stage);
  const etaLabel = isTerminal ? null : formatEtaSec(etaSec);
  const showDetailMessage =
    message.trim().length > 0 && message.trim() !== stageLabel;

  const handleCancel = async () => {
    if (!allowCancel) return;
    setCancelling(true);
    setActionError(null);
    try {
      await cancelJob(jobId);
      setMessage("취소 요청을 전송했습니다.");
    } catch (err) {
      if (err instanceof ApiClientError) {
        setActionError(`취소 실패 (${err.code}): ${err.message}`);
      } else {
        setActionError("작업 취소 요청 중 오류가 발생했습니다.");
      }
    } finally {
      setCancelling(false);
    }
  };

  return (
    <section
      className={`job-progress stage-${stage.toLowerCase()}`}
      aria-label={variant === "download" ? "다운로드 진행 상태" : "분석 진행 상태"}
    >
      <div className="job-progress-header">
        <div className="job-progress-title">
          <span className={`stage-pill stage-pill-${stage.toLowerCase()}`}>
            {stageLabel}
          </span>
          <span className="job-progress-pct">{clampedPct}%</span>
          {etaLabel ? <span className="job-progress-eta">{etaLabel}</span> : null}
          {!isTerminal && wsStatus === "closed" ? (
            <span className="ws-badge">재연결 중…</span>
          ) : null}
        </div>
        <div className="job-progress-actions">
          {!isTerminal && allowCancel ? (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={handleCancel}
              disabled={cancelling}
            >
              {cancelling ? "취소 중…" : "분석 취소"}
            </button>
          ) : null}
          {stage === "Completed" && sessionId && onOpenSession ? (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => onOpenSession(sessionId)}
            >
              분석 결과 보기
            </button>
          ) : null}
        </div>
      </div>

      <div
        className="progress-track"
        role="progressbar"
        aria-valuenow={clampedPct}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-label={`${stageLabel} 진행률`}
      >
        <div
          className={`progress-fill ${stage === "Failed" ? "is-failed" : stage === "Cancelled" ? "is-cancelled" : stage === "Completed" ? "is-completed" : ""}`}
          style={{ width: `${clampedPct}%` }}
        />
      </div>

      {showDetailMessage ? (
        <p className="job-progress-message">{message}</p>
      ) : null}
      {actionError ? <p className="inline-error">{actionError}</p> : null}
    </section>
  );
}
