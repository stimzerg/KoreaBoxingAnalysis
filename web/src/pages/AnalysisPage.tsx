import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiClientError,
  getRoleModels,
  getSessionDetail,
  getSessionPoses,
  listJobs,
  recoachSession,
} from "../api/client";
import { CoachingPanel } from "../components/CoachingPanel";
import { JobProgressBar } from "../components/JobProgressBar";
import {
  DATE_SOURCE_LABELS,
  getSessionStatusLabel,
} from "../components/labels";
import { MetricsPanel } from "../components/MetricsPanel";
import { RoundTimeline } from "../components/RoundTimeline";
import {
  type SeekCommand,
  SkeletonPlayer,
} from "../components/SkeletonPlayer";
import type {
  DrillPrescription,
  JobStage,
  PoseFrame,
  RecomputeResponse,
  RingCalibration,
  RoleModelEntry,
  SessionDetailResponse,
  SwapCornersResponse,
} from "../types/api";

export interface AnalysisPageProps {
  sessionId: string;
  onBackToCalendar?: () => void;
  onNavigateSettings?: () => void;
  onCompareWithSession?: (sessionId: string) => void;
  onStartDrillTimer?: (drills: DrillPrescription[], contextLabel?: string) => void;
}

export function AnalysisPage({
  sessionId,
  onBackToCalendar,
  onNavigateSettings,
  onCompareWithSession,
  onStartDrillTimer,
}: AnalysisPageProps) {
  const loadSeqRef = useRef(0);
  const mountedRef = useRef(true);

  const [detail, setDetail] = useState<SessionDetailResponse | null>(null);
  const [poses, setPoses] = useState<PoseFrame[]>([]);
  const [poseDims, setPoseDims] = useState<{ width: number; height: number; fps: number }>({
    width: 1280,
    height: 720,
    fps: 30,
  });
  const [poseMissingNotice, setPoseMissingNotice] = useState<string | null>(null);
  const [roleModels, setRoleModels] = useState<RoleModelEntry[]>([]);
  const [heatmapRed, setHeatmapRed] = useState<number[][] | undefined>(undefined);
  const [heatmapBlue, setHeatmapBlue] = useState<number[][] | undefined>(undefined);
  const [currentTimeMs, setCurrentTimeMs] = useState(0);
  const [seekCommand, setSeekCommand] = useState<SeekCommand | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<{
    jobId: string;
    stage: JobStage;
    progressPct?: number;
  } | null>(null);
  const [recoachStarting, setRecoachStarting] = useState(false);
  const [recoachError, setRecoachError] = useState<string | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      loadSeqRef.current += 1;
    };
  }, []);

  const loadAll = useCallback(async () => {
    const seq = ++loadSeqRef.current;
    setLoading(true);
    setError(null);
    try {
      const [sessionDetail, posesRes, modelsRes, activeJobs] = await Promise.all([
        getSessionDetail(sessionId),
        getSessionPoses(sessionId).catch((err) => {
          if (err instanceof ApiClientError && err.status === 404) {
            return null;
          }
          throw err;
        }),
        getRoleModels().catch(() => [] as RoleModelEntry[]),
        listJobs({ session_id: sessionId, active_only: true }).catch(() => []),
      ]);

      if (!mountedRef.current || seq !== loadSeqRef.current) return;

      setDetail(sessionDetail);
      setRoleModels(modelsRes);
      if (Array.isArray(activeJobs) && activeJobs.length > 0) {
        const running = activeJobs[0]!;
        setActiveJob((prev) =>
          prev?.jobId === running.job_id
            ? prev
            : {
                jobId: running.job_id,
                stage: running.stage,
                progressPct: running.progress_pct,
              },
        );
      }
      if (posesRes) {
        setPoses(posesRes.frames);
        setPoseDims({
          width: posesRes.header.width || sessionDetail.session.width || 1280,
          height: posesRes.header.height || sessionDetail.session.height || 720,
          fps: posesRes.header.fps || sessionDetail.session.fps || 30,
        });
        setPoseMissingNotice(null);
      } else {
        setPoses([]);
        setPoseDims({
          width: sessionDetail.session.width || 1280,
          height: sessionDetail.session.height || 720,
          fps: sessionDetail.session.fps || 30,
        });
        setPoseMissingNotice("포즈 캐시(.bpose)가 없어 스켈레톤 오버레이를 표시할 수 없습니다.");
      }
    } catch (err) {
      if (!mountedRef.current || seq !== loadSeqRef.current) return;
      if (err instanceof ApiClientError) {
        setError(`세션 불러오기 실패 (${err.code}): ${err.message}`);
      } else {
        setError("세션 분석 데이터를 불러오지 못했습니다.");
      }
    } finally {
      if (mountedRef.current && seq === loadSeqRef.current) {
        setLoading(false);
      }
    }
  }, [sessionId]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const calibration = useMemo<RingCalibration | null>(() => {
    const raw = detail?.session.calibration_json;
    if (!raw) return null;
    try {
      return JSON.parse(raw) as RingCalibration;
    } catch {
      return null;
    }
  }, [detail?.session.calibration_json]);

  const handleJumpToScene = useCallback((targetMs: number, playbackRate: number) => {
    setSeekCommand((prev) => ({
      targetMs: Math.max(0, targetMs),
      playbackRate,
      seq: (prev?.seq ?? 0) + 1,
    }));
  }, []);

  const handleTimelineSeek = useCallback((targetMs: number) => {
    setSeekCommand((prev) => ({
      targetMs: Math.max(0, targetMs),
      seq: (prev?.seq ?? 0) + 1,
    }));
  }, []);

  const handleRoundsSaved = useCallback(
    (res: RecomputeResponse) => {
      setHeatmapRed(res.heatmap_grid_red);
      setHeatmapBlue(res.heatmap_grid_blue);
      void loadAll();
    },
    [loadAll],
  );

  const handleSwapCorners = useCallback(
    (_fromMs: number, res: SwapCornersResponse) => {
      setHeatmapRed(res.heatmap_grid_red);
      setHeatmapBlue(res.heatmap_grid_blue);
      void loadAll();
    },
    [loadAll],
  );

  const handleRecoach = async () => {
    setRecoachStarting(true);
    setRecoachError(null);
    try {
      const job = await recoachSession(sessionId, {});
      setActiveJob({ jobId: job.job_id, stage: job.stage, progressPct: 0 });
    } catch (err) {
      if (err instanceof ApiClientError) {
        setRecoachError(`재코칭 시작 실패 (${err.code}): ${err.message}`);
      } else {
        setRecoachError("재코칭 요청에 실패했습니다.");
      }
    } finally {
      setRecoachStarting(false);
    }
  };

  if (loading && !detail) {
    return (
      <div className="page-container">
        <section className="panel-card">
          <p className="muted-text">세션 분석 데이터를 불러오는 중…</p>
        </section>
      </div>
    );
  }

  if (error && !detail) {
    return (
      <div className="page-container">
        <section className="panel-card">
          <div className="error-banner" role="alert">
            {error}
          </div>
          <div className="panel-footer-actions">
            <button type="button" className="btn btn-primary" onClick={() => void loadAll()}>
              다시 시도
            </button>
            {onBackToCalendar ? (
              <button type="button" className="btn btn-secondary" onClick={onBackToCalendar}>
                캘린더로 돌아가기
              </button>
            ) : null}
          </div>
        </section>
      </div>
    );
  }

  if (!detail) return null;

  const { session, rounds, round_metrics, key_events, active_report, missions } = detail;

  return (
    <div className="page-container">
      <header className="page-header">
        <div>
          <h1 className="page-title">
            <span className="tag-red">{session.red_display_name}</span>
            {" vs "}
            <span className="tag-blue">{session.blue_display_name}</span>
          </h1>
          <p className="page-subtitle">
            {session.recorded_date} ({DATE_SOURCE_LABELS[session.date_source] ?? session.date_source})
            {" · "}
            <span className={`status-badge status-${session.status}`}>
              {getSessionStatusLabel(session.status)}
            </span>
          </p>
        </div>
        <div className="header-actions">
          {onBackToCalendar ? (
            <button type="button" className="btn btn-ghost btn-sm" onClick={onBackToCalendar}>
              캘린더
            </button>
          ) : null}
          {onCompareWithSession ? (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onCompareWithSession(sessionId)}
            >
              Before/After 비교
            </button>
          ) : null}
          {onNavigateSettings ? (
            <button type="button" className="btn btn-secondary btn-sm" onClick={onNavigateSettings}>
              AI·런타임 설정
            </button>
          ) : null}
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => void handleRecoach()}
            disabled={recoachStarting}
          >
            {recoachStarting ? "요청 중…" : "재코칭 실행"}
          </button>
        </div>
      </header>

      {error ? (
        <div className="error-banner" role="alert">
          {error}
        </div>
      ) : null}
      {recoachError ? (
        <div className="error-banner" role="alert">
          {recoachError}
        </div>
      ) : null}
      {poseMissingNotice ? (
        <div className="notice-banner">{poseMissingNotice}</div>
      ) : null}

      {activeJob ? (
        <JobProgressBar
          jobId={activeJob.jobId}
          sessionId={sessionId}
          initialStage={activeJob.stage}
          initialProgressPct={activeJob.progressPct}
          onComplete={() => {
            void loadAll();
          }}
        />
      ) : null}

      <SkeletonPlayer
        sessionId={sessionId}
        poses={poses}
        headerWidth={poseDims.width}
        headerHeight={poseDims.height}
        fps={poseDims.fps}
        durationMs={session.duration_ms}
        redDisplayName={session.red_display_name}
        blueDisplayName={session.blue_display_name}
        keyEvents={key_events}
        seekCommand={seekCommand}
        onTimeChange={setCurrentTimeMs}
        onSwapCorners={handleSwapCorners}
      />

      <RoundTimeline
        sessionId={sessionId}
        rounds={rounds}
        durationMs={session.duration_ms}
        currentTimeMs={currentTimeMs}
        onSeek={handleTimelineSeek}
        onSaved={handleRoundsSaved}
      />

      <MetricsPanel
        rounds={rounds}
        roundMetrics={round_metrics}
        redDisplayName={session.red_display_name}
        blueDisplayName={session.blue_display_name}
        heatmapRed={heatmapRed}
        heatmapBlue={heatmapBlue}
        poses={poses}
        calibration={calibration}
      />

      <CoachingPanel
        sessionId={sessionId}
        activeReport={active_report}
        keyEvents={key_events}
        missions={missions}
        redDisplayName={session.red_display_name}
        blueDisplayName={session.blue_display_name}
        roleModels={roleModels}
        onJumpToScene={handleJumpToScene}
        onStartDrillTimer={onStartDrillTimer}
      />
    </div>
  );
}
