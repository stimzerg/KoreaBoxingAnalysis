import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiClientError,
  getRoleModels,
  getSessionDetail,
  getSessionPoses,
  listJobs,
  listSessions,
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
  SessionRow,
  SwapCornersResponse,
} from "../types/api";

export interface AnalysisPageProps {
  sessionId?: string;
  onSelectSession?: (sessionId: string) => void;
  onNavigateUpload?: () => void;
  onBackToCalendar?: () => void;
  onNavigateSettings?: () => void;
  onCompareWithSession?: (sessionId: string) => void;
  onStartDrillTimer?: (drills: DrillPrescription[], contextLabel?: string) => void;
}

function normalizeSessionId(raw: string | undefined): string | null {
  const trimmed = raw?.trim();
  if (!trimmed || trimmed === "preview") {
    return null;
  }
  return trimmed;
}

function sortSessionsNewestFirst(sessions: SessionRow[]): SessionRow[] {
  return [...sessions].sort((a, b) =>
    (b.created_at ?? "").localeCompare(a.created_at ?? ""),
  );
}

function pickDefaultSession(sortedSessions: SessionRow[]): SessionRow | null {
  if (sortedSessions.length === 0) return null;
  return (
    sortedSessions.find((s) => s.status === "completed") ??
    sortedSessions.find((s) => s.status === "analyzing") ??
    sortedSessions[0] ??
    null
  );
}

export function AnalysisPage({
  sessionId,
  onSelectSession,
  onNavigateUpload,
  onBackToCalendar,
  onNavigateSettings,
  onCompareWithSession,
  onStartDrillTimer,
}: AnalysisPageProps) {
  const loadSeqRef = useRef(0);
  const mountedRef = useRef(true);
  const onSelectSessionRef = useRef(onSelectSession);
  onSelectSessionRef.current = onSelectSession;

  const effectivePropSessionId = normalizeSessionId(sessionId);
  const [autoPickedId, setAutoPickedId] = useState<string | null>(null);
  const targetSessionId = effectivePropSessionId ?? autoPickedId;

  const [detail, setDetail] = useState<SessionDetailResponse | null>(null);
  const [availableSessions, setAvailableSessions] = useState<SessionRow[]>([]);
  const [noSessionsFound, setNoSessionsFound] = useState(false);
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

    if (!targetSessionId) {
      setNoSessionsFound(false);
      try {
        const listRes = await listSessions();
        if (!mountedRef.current || seq !== loadSeqRef.current) return;
        const sorted = Array.isArray(listRes) ? sortSessionsNewestFirst(listRes) : [];
        setAvailableSessions(sorted);
        const picked = pickDefaultSession(sorted);
        if (!picked) {
          setNoSessionsFound(true);
          setDetail(null);
          setLoading(false);
          return;
        }
        if (onSelectSessionRef.current) {
          onSelectSessionRef.current(picked.id);
        } else {
          setAutoPickedId(picked.id);
        }
      } catch (err) {
        if (!mountedRef.current || seq !== loadSeqRef.current) return;
        if (err instanceof ApiClientError) {
          setError(`세션 목록 불러오기 실패 (${err.code}): ${err.message}`);
        } else {
          setError("세션 목록을 불러오지 못했습니다.");
        }
        setLoading(false);
      }
      return;
    }

    setNoSessionsFound(false);
    try {
      const [sessionDetail, posesRes, modelsRes, activeJobs, sessionsRes] = await Promise.all([
        getSessionDetail(targetSessionId),
        getSessionPoses(targetSessionId).catch((err) => {
          if (err instanceof ApiClientError && err.status === 404) {
            return null;
          }
          throw err;
        }),
        getRoleModels().catch(() => [] as RoleModelEntry[]),
        listJobs({ session_id: targetSessionId, active_only: true }).catch(() => []),
        listSessions().catch(() => [] as SessionRow[]),
      ]);

      if (!mountedRef.current || seq !== loadSeqRef.current) return;

      setDetail(sessionDetail);
      setRoleModels(modelsRes);
      if (Array.isArray(sessionsRes)) {
        setAvailableSessions(sortSessionsNewestFirst(sessionsRes));
      }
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
  }, [targetSessionId]);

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
    if (!targetSessionId) return;
    setRecoachStarting(true);
    setRecoachError(null);
    try {
      const job = await recoachSession(targetSessionId, {});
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

  if (noSessionsFound) {
    return (
      <div className="page-container">
        <section
          className="panel-card"
          data-testid="analysis-empty-state"
          aria-label="분석 세션 없음"
          style={{ textAlign: "center", padding: "3rem 1.5rem" }}
        >
          <h1 className="page-title" style={{ marginBottom: "0.5rem" }}>
            분석할 스파링 세션이 아직 없습니다
          </h1>
          <p className="muted-text" style={{ maxWidth: "520px", margin: "0 auto 1.25rem" }}>
            영상을 업로드하고 분석을 완료하면 이곳에서 스켈레톤 오버레이, 라운드별 지표, AI 코칭 리포트를 바로 확인할 수 있습니다.
          </p>
          <div className="panel-footer-actions" style={{ justifyContent: "center" }}>
            {onNavigateUpload ? (
              <button type="button" className="btn btn-primary" onClick={onNavigateUpload}>
                영상 업로드 &amp; 분석하기
              </button>
            ) : null}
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

  if (!detail || !targetSessionId) return null;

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
          {availableSessions.length > 1 && onSelectSession ? (
            <select
              aria-label="분석 세션 선택"
              value={targetSessionId}
              onChange={(e) => onSelectSession(e.target.value)}
            >
              {availableSessions.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.recorded_date} · {s.red_display_name} vs {s.blue_display_name}
                </option>
              ))}
            </select>
          ) : null}
          {onBackToCalendar ? (
            <button type="button" className="btn btn-ghost btn-sm" onClick={onBackToCalendar}>
              캘린더
            </button>
          ) : null}
          {onCompareWithSession ? (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onCompareWithSession(targetSessionId)}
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
          sessionId={targetSessionId}
          initialStage={activeJob.stage}
          initialProgressPct={activeJob.progressPct}
          onComplete={() => {
            void loadAll();
          }}
        />
      ) : null}

      <SkeletonPlayer
        sessionId={targetSessionId}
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
        sessionId={targetSessionId}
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
        poseWidth={poseDims.width}
        poseHeight={poseDims.height}
      />

      <CoachingPanel
        sessionId={targetSessionId}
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
