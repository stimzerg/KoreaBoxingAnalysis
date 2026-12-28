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
  onComplete?: (event: JobEvent) => void;
  onError?: (event: JobEvent) => void;
  onOpenSession?: (sessionId: string) => void;
}

export function JobProgressBar({
  jobId,
  sessionId,
  initialStage = "Queued",
  onComplete,
  onError,
  onOpenSession,
}: JobProgressBarProps) {
  const [stage, setStage] = useState<JobStage>(initialStage);
  const [progressPct, setProgressPct] = useState<number>(
    initialStage === "Completed" ? 100 : 0,
  );
  const [etaSec, setEtaSec] = useState<number | null>(null);
  const [message, setMessage] = useState<string>("");
  const [wsStatus, setWsStatus] = useState<"connecting" | "open" | "closed" | "error">(
    "connecting",
  );
  const [cancelling, setCancelling] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const onCompleteRef = useRef(onComplete);
  const onErrorRef = useRef(onError);
  onCompleteRef.current = onComplete;
  onErrorRef.current = onError;

  useEffect(() => {
    setStage(initialStage);
    setProgressPct(initialStage === "Completed" ? 100 : 0);
    setEtaSec(null);
    setMessage("");
    setActionError(null);
    setCancelling(false);
  }, [jobId, initialStage]);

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
        if (event.stage === "Completed") {
          onCompleteRef.current?.(event);
        } else if (event.stage === "Failed") {
          onErrorRef.current?.(event);
        }
      },
    });
    return () => {
      handle.close();
    };
  }, [jobId, sessionId]);

  const isTerminal = TERMINAL_JOB_STAGES.has(stage);
  const clampedPct = Math.round(Math.max(0, Math.min(100, progressPct)));
  const stageLabel = getJobStageLabel(stage);
  const etaLabel = isTerminal ? null : formatEtaSec(etaSec);
  const showDetailMessage =
    message.trim().length > 0 && message.trim() !== stageLabel;

  const handleCancel = async () => {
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
      aria-label="분석 진행 상태"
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
          {!isTerminal ? (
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
