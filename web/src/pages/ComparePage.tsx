import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiClientError,
  getSessionDetail,
  getSessionPoses,
  getSessionVideoUrl,
  listSessions,
} from "../api/client";
import {
  aggregateCornerMetrics,
  buildComparisonDeltas,
  pickDefaultComparePair,
} from "../components/compareMetrics";
import {
  EVENT_TYPE_LABELS,
  formatScore,
  formatTimeMs,
  METRIC_KEY_LABELS,
  MISSION_STATUS_LABELS,
  PUNCH_TYPE_LABELS,
} from "../components/labels";
import { computeHeatmapGridsFromPoses } from "../components/MetricsPanel";
import {
  drawSkeletonOverlay,
  findNearestPoseFrame,
} from "../components/SkeletonPlayer";
import type {
  Corner,
  PoseFrame,
  PunchType,
  RingCalibration,
  SessionDetailResponse,
  SessionRow,
} from "../types/api";

const PUNCH_ORDER: readonly PunchType[] = [
  "Jab",
  "Cross",
  "Hook",
  "Uppercut",
  "Body",
];
const COMPARE_SPEEDS = [0.25, 0.5, 0.75, 1, 1.25] as const;

export interface ComparePageProps {
  initialBeforeId?: string;
  initialAfterId?: string;
  initialCorner?: Corner;
  onOpenSession?: (sessionId: string) => void;
  onBackToCalendar?: () => void;
}

interface LoadedSide {
  detail: SessionDetailResponse | null;
  poses: PoseFrame[];
  poseWidth: number;
  poseHeight: number;
  fps: number;
  poseMissing: boolean;
  loading: boolean;
  error: string | null;
}

const EMPTY_SIDE: LoadedSide = {
  detail: null,
  poses: [],
  poseWidth: 1280,
  poseHeight: 720,
  fps: 30,
  poseMissing: false,
  loading: false,
  error: null,
};

function parseCalibration(raw: string | null | undefined): RingCalibration | null {
  if (!raw) return null;
  try {
    return JSON.parse(raw) as RingCalibration;
  } catch {
    return null;
  }
}

function getDefaultCornerForSession(
  session: SessionRow | undefined,
  preferred?: Corner,
): Corner {
  if (preferred) return preferred;
  return session?.primary_corner ?? "Red";
}

function HeatmapMini({
  title,
  grid,
  corner,
}: {
  title: string;
  grid: number[][];
  corner: Corner;
}) {
  const maxVal = useMemo(() => {
    let m = 0;
    for (const row of grid) {
      for (const v of row) {
        if (v > m) m = v;
      }
    }
    return m;
  }, [grid]);

  const rgb = corner === "Red" ? "239, 68, 68" : "59, 130, 246";
  return (
    <div className="compare-heatmap-card">
      <div className="compare-heatmap-head">
        <strong>{title}</strong>
        <span className={`corner-tag ${corner === "Red" ? "tag-red" : "tag-blue"}`}>
          {corner === "Red" ? "홍코너" : "청코너"}
        </span>
      </div>
      <div className="heatmap-grid" aria-label={`${title} 링 위치 히트맵`}>
        {grid.map((row, rIdx) =>
          row.map((val, cIdx) => {
            const alpha = maxVal > 0 ? Math.max(0.06, val / maxVal) : 0.04;
            return (
              <div
                key={`${rIdx}-${cIdx}`}
                className="heatmap-cell"
                style={{ backgroundColor: `rgba(${rgb}, ${alpha.toFixed(2)})` }}
                title={`${val}프레임`}
              />
            );
          }),
        )}
      </div>
    </div>
  );
}

function renderDeltaBadge(trend: string, label: string) {
  const cls =
    trend === "improved"
      ? "delta-pill delta-improved"
      : trend === "regressed"
        ? "delta-pill delta-regressed"
        : "delta-pill delta-neutral";
  const prefix =
    trend === "improved" ? "개선 " : trend === "regressed" ? "하락 " : "";
  return (
    <span className={cls}>
      {prefix}
      {label}
    </span>
  );
}

export function ComparePage({
  initialBeforeId,
  initialAfterId,
  initialCorner,
  onOpenSession,
  onBackToCalendar,
}: ComparePageProps) {
  const beforeVideoRef = useRef<HTMLVideoElement | null>(null);
  const afterVideoRef = useRef<HTMLVideoElement | null>(null);
  const beforeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const afterCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const beforeSeqRef = useRef(0);
  const afterSeqRef = useRef(0);

  const [sessions, setSessions] = useState<SessionRow[]>([]);
  const [listLoading, setListLoading] = useState(true);
  const [listError, setListError] = useState<string | null>(null);
  const [boxerFilter, setBoxerFilter] = useState<string>("all");

  const [beforeId, setBeforeId] = useState<string>(initialBeforeId ?? "");
  const [afterId, setAfterId] = useState<string>(initialAfterId ?? "");
  const [beforeCorner, setBeforeCorner] = useState<Corner>(initialCorner ?? "Red");
  const [afterCorner, setAfterCorner] = useState<Corner>(initialCorner ?? "Red");
  const [beforeRoundId, setBeforeRoundId] = useState<string>("");
  const [afterRoundId, setAfterRoundId] = useState<string>("");

  const [beforeSide, setBeforeSide] = useState<LoadedSide>(EMPTY_SIDE);
  const [afterSide, setAfterSide] = useState<LoadedSide>(EMPTY_SIDE);

  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [beforeTimeMs, setBeforeTimeMs] = useState(0);
  const [afterTimeMs, setAfterTimeMs] = useState(0);
  const [syncOffsetMs, setSyncOffsetMs] = useState<number | null>(null);

  useEffect(() => {
    let active = true;
    setListLoading(true);
    setListError(null);
    listSessions()
      .then((rows) => {
        if (!active) return;
        setSessions(rows);
        const pair = pickDefaultComparePair(rows, initialBeforeId, initialAfterId);
        setBeforeId(pair.beforeId);
        setAfterId(pair.afterId);
        const bSess = rows.find((r) => r.id === pair.beforeId);
        const aSess = rows.find((r) => r.id === pair.afterId);
        setBeforeCorner(getDefaultCornerForSession(bSess, initialCorner));
        setAfterCorner(getDefaultCornerForSession(aSess, initialCorner));
      })
      .catch((err) => {
        if (!active) return;
        setListError(
          err instanceof ApiClientError
            ? `세션 목록을 불러오지 못했습니다 (${err.code}): ${err.message}`
            : "세션 목록을 불러오는 중 오류가 발생했습니다.",
        );
      })
      .finally(() => {
        if (active) setListLoading(false);
      });
    return () => {
      active = false;
    };
  }, [initialBeforeId, initialAfterId, initialCorner]);

  const loadSide = useCallback(
    async (
      id: string,
      seqRef: React.MutableRefObject<number>,
      setter: React.Dispatch<React.SetStateAction<LoadedSide>>,
    ) => {
      if (!id) {
        setter(EMPTY_SIDE);
        return;
      }
      const seq = ++seqRef.current;
      setter((prev) => ({ ...prev, loading: true, error: null }));
      try {
        const [detail, posesRes] = await Promise.all([
          getSessionDetail(id),
          getSessionPoses(id).catch((err) => {
            if (err instanceof ApiClientError && err.status === 404) {
              return null;
            }
            throw err;
          }),
        ]);
        if (seq !== seqRef.current) return;
        if (posesRes) {
          setter({
            detail,
            poses: posesRes.frames,
            poseWidth: posesRes.header.width || detail.session.width || 1280,
            poseHeight: posesRes.header.height || detail.session.height || 720,
            fps: posesRes.header.fps || detail.session.fps || 30,
            poseMissing: false,
            loading: false,
            error: null,
          });
        } else {
          setter({
            detail,
            poses: [],
            poseWidth: detail.session.width || 1280,
            poseHeight: detail.session.height || 720,
            fps: detail.session.fps || 30,
            poseMissing: true,
            loading: false,
            error: null,
          });
        }
      } catch (err) {
        if (seq !== seqRef.current) return;
        setter({
          ...EMPTY_SIDE,
          error:
            err instanceof ApiClientError
              ? `세션 로드 실패 (${err.code}): ${err.message}`
              : "세션 상세 데이터를 불러오지 못했습니다.",
        });
      }
    },
    [],
  );

  useEffect(() => {
    setBeforeRoundId("");
    void loadSide(beforeId, beforeSeqRef, setBeforeSide);
  }, [beforeId, loadSide]);

  useEffect(() => {
    setAfterRoundId("");
    void loadSide(afterId, afterSeqRef, setAfterSide);
  }, [afterId, loadSide]);

  const distinctBoxers = useMemo(() => {
    const names = new Set<string>();
    for (const s of sessions) {
      if (s.red_display_name) names.add(s.red_display_name);
      if (s.blue_display_name) names.add(s.blue_display_name);
    }
    return Array.from(names).sort((a, b) => a.localeCompare(b, "ko"));
  }, [sessions]);

  const filteredSessions = useMemo(() => {
    if (boxerFilter === "all") return sessions;
    return sessions.filter(
      (s) => s.red_display_name === boxerFilter || s.blue_display_name === boxerFilter,
    );
  }, [sessions, boxerFilter]);

  const beforeGuardDrops = useMemo(
    () =>
      (beforeSide.detail?.key_events ?? []).filter(
        (ev) => ev.event_type === "guard_drop",
      ),
    [beforeSide.detail?.key_events],
  );

  const afterGuardDrops = useMemo(
    () =>
      (afterSide.detail?.key_events ?? []).filter(
        (ev) => ev.event_type === "guard_drop",
      ),
    [afterSide.detail?.key_events],
  );

  const drawSide = useCallback(
    (
      canvas: HTMLCanvasElement | null,
      side: LoadedSide,
      guardDrops: NonNullable<LoadedSide["detail"]>["key_events"],
      timeMs: number,
    ) => {
      if (!canvas) return;
      const d = side.detail;
      if (!d) return;
      const nearest = findNearestPoseFrame(side.poses, timeMs);
      const guardDropCorners = new Set<Corner>();
      for (const ev of guardDrops) {
        if (timeMs >= ev.start_ms && timeMs <= ev.end_ms) {
          guardDropCorners.add(ev.corner);
        }
      }
      drawSkeletonOverlay(
        canvas,
        nearest,
        side.poses,
        side.poseWidth,
        side.poseHeight,
        d.session.red_display_name,
        d.session.blue_display_name,
        guardDropCorners,
      );
    },
    [],
  );

  useEffect(() => {
    drawSide(beforeCanvasRef.current, beforeSide, beforeGuardDrops, beforeTimeMs);
  }, [beforeSide, beforeGuardDrops, beforeTimeMs, drawSide]);

  useEffect(() => {
    drawSide(afterCanvasRef.current, afterSide, afterGuardDrops, afterTimeMs);
  }, [afterSide, afterGuardDrops, afterTimeMs, drawSide]);

  useEffect(() => {
    if (beforeVideoRef.current) {
      beforeVideoRef.current.playbackRate = playbackRate;
    }
    if (afterVideoRef.current) {
      afterVideoRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate]);

  const seekVideo = (
    video: HTMLVideoElement | null,
    targetMs: number,
    setter: (ms: number) => void,
  ) => {
    const clamped = Math.max(0, targetMs);
    setter(clamped);
    if (video && Number.isFinite(clamped)) {
      try {
        video.currentTime = clamped / 1000;
      } catch {
        // Ignore seek errors on unloaded media in headless tests
      }
    }
  };

  const handleTogglePlay = async () => {
    const bv = beforeVideoRef.current;
    const av = afterVideoRef.current;
    if (isPlaying) {
      bv?.pause?.();
      av?.pause?.();
      setIsPlaying(false);
      return;
    }
    const calls: Promise<unknown>[] = [];
    if (bv && typeof bv.play === "function") {
      try {
        const res = bv.play();
        if (res && typeof res.then === "function") calls.push(res.catch(() => undefined));
      } catch {
        // Ignore media error in headless environments
      }
    }
    if (av && typeof av.play === "function") {
      try {
        const res = av.play();
        if (res && typeof res.then === "function") calls.push(res.catch(() => undefined));
      } catch {
        // Ignore media error in headless environments
      }
    }
    await Promise.all(calls);
    setIsPlaying(true);
  };

  const handleStepFrames = (deltaFrames: number) => {
    const beforeStepMs = (deltaFrames * 1000) / Math.max(1, beforeSide.fps || 30);
    const afterStepMs = (deltaFrames * 1000) / Math.max(1, afterSide.fps || 30);
    const nextBefore = Math.max(0, beforeTimeMs + beforeStepMs);
    const nextAfter =
      syncOffsetMs !== null
        ? Math.max(0, nextBefore + syncOffsetMs)
        : Math.max(0, afterTimeMs + afterStepMs);
    seekVideo(beforeVideoRef.current, nextBefore, setBeforeTimeMs);
    seekVideo(afterVideoRef.current, nextAfter, setAfterTimeMs);
  };

  const handleLockOffset = () => {
    if (syncOffsetMs !== null) {
      setSyncOffsetMs(null);
      return;
    }
    setSyncOffsetMs(Math.round(afterTimeMs - beforeTimeMs));
  };

  const handleSwapSides = () => {
    setBeforeId(afterId);
    setAfterId(beforeId);
    setBeforeCorner(afterCorner);
    setAfterCorner(beforeCorner);
    setBeforeRoundId(afterRoundId);
    setAfterRoundId(beforeRoundId);
    setSyncOffsetMs(null);
  };

  const beforeSummary = useMemo(
    () =>
      beforeSide.detail
        ? aggregateCornerMetrics(
            beforeSide.detail.round_metrics,
            beforeCorner,
            beforeRoundId || null,
          )
        : null,
    [beforeSide.detail, beforeCorner, beforeRoundId],
  );

  const afterSummary = useMemo(
    () =>
      afterSide.detail
        ? aggregateCornerMetrics(
            afterSide.detail.round_metrics,
            afterCorner,
            afterRoundId || null,
          )
        : null,
    [afterSide.detail, afterCorner, afterRoundId],
  );

  const deltaRows = useMemo(() => {
    if (!beforeSummary || !afterSummary) return [];
    return buildComparisonDeltas(beforeSummary, afterSummary);
  }, [beforeSummary, afterSummary]);

  const highlightDeltas = useMemo(() => {
    const keys = new Set([
      "total_score",
      "offense_score",
      "defense_score",
      "guard_keep_pct",
      "guard_drop_count",
      "recoil_avg_ms",
    ]);
    return deltaRows.filter((d) => keys.has(d.key));
  }, [deltaRows]);

  const beforeHeatmap = useMemo(() => {
    const grids = computeHeatmapGridsFromPoses(
      beforeSide.poses,
      parseCalibration(beforeSide.detail?.session.calibration_json),
      beforeSide.poseWidth,
      beforeSide.poseHeight,
    );
    return beforeCorner === "Red" ? grids.red : grids.blue;
  }, [
    beforeSide.poses,
    beforeSide.detail?.session.calibration_json,
    beforeSide.poseWidth,
    beforeSide.poseHeight,
    beforeCorner,
  ]);

  const afterHeatmap = useMemo(() => {
    const grids = computeHeatmapGridsFromPoses(
      afterSide.poses,
      parseCalibration(afterSide.detail?.session.calibration_json),
      afterSide.poseWidth,
      afterSide.poseHeight,
    );
    return afterCorner === "Red" ? grids.red : grids.blue;
  }, [
    afterSide.poses,
    afterSide.detail?.session.calibration_json,
    afterSide.poseWidth,
    afterSide.poseHeight,
    afterCorner,
  ]);

  const beforeMissions = useMemo(
    () => (beforeSide.detail?.missions ?? []).filter((m) => m.corner === beforeCorner),
    [beforeSide.detail?.missions, beforeCorner],
  );

  const beforeName =
    beforeSide.detail?.session[
      beforeCorner === "Red" ? "red_display_name" : "blue_display_name"
    ] ?? "Before";
  const afterName =
    afterSide.detail?.session[
      afterCorner === "Red" ? "red_display_name" : "blue_display_name"
    ] ?? "After";

  return (
    <div className="page-container">
      <header className="page-header">
        <div>
          <h1 className="page-title">Before / After 세션 비교</h1>
          <p className="page-subtitle">
            두 스파링 세션을 나란히 재생하며 스켈레톤 동작, 핵심 지표 변화량, 링 포지션 히트맵 및 미션 진척도를 비교합니다.
          </p>
        </div>
        <div className="header-actions">
          {onBackToCalendar ? (
            <button type="button" className="btn btn-ghost btn-sm" onClick={onBackToCalendar}>
              캘린더
            </button>
          ) : null}
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleSwapSides}
            disabled={!beforeId && !afterId}
          >
            Before ↔ After 교체
          </button>
        </div>
      </header>

      {listError ? (
        <div className="error-banner" role="alert">
          {listError}
        </div>
      ) : null}

      <section className="panel-card compare-controls-card" aria-label="비교 세션 선택">
        <div className="compare-filter-row">
          <div className="field-group">
            <label htmlFor="compare-boxer-filter">선수 필터</label>
            <select
              id="compare-boxer-filter"
              value={boxerFilter}
              onChange={(e) => setBoxerFilter(e.target.value)}
            >
              <option value="all">전체 선수</option>
              {distinctBoxers.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </div>
          {sessions.length < 2 && !listLoading ? (
            <span className="muted-text">
              다른 세션을 더 등록하면 서로 다른 날짜의 성장 폭을 비교할 수 있습니다.
            </span>
          ) : null}
        </div>

        <div className="compare-selectors-grid">
          <div className="compare-side-selector side-before">
            <span className="compare-badge badge-before">BEFORE (이전)</span>
            <div className="field-group">
              <label htmlFor="compare-before-session">Before 세션</label>
              <select
                id="compare-before-session"
                value={beforeId}
                onChange={(e) => setBeforeId(e.target.value)}
              >
                {filteredSessions.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.recorded_date} · {s.red_display_name} vs {s.blue_display_name} ({s.id.slice(0, 6)})
                  </option>
                ))}
              </select>
            </div>
            <div className="compare-inline-controls">
              <div className="view-toggle" role="group" aria-label="Before 코너 선택">
                <button
                  type="button"
                  className={`tool-btn ${beforeCorner === "Red" ? "is-active" : ""}`}
                  onClick={() => setBeforeCorner("Red")}
                >
                  홍코너
                </button>
                <button
                  type="button"
                  className={`tool-btn ${beforeCorner === "Blue" ? "is-active" : ""}`}
                  onClick={() => setBeforeCorner("Blue")}
                >
                  청코너
                </button>
              </div>
              <select
                aria-label="Before 라운드 선택"
                value={beforeRoundId}
                onChange={(e) => setBeforeRoundId(e.target.value)}
              >
                <option value="">전체 평균</option>
                {(beforeSide.detail?.rounds ?? []).map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.label || `${r.round_number}R`}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="compare-side-selector side-after">
            <span className="compare-badge badge-after">AFTER (이후)</span>
            <div className="field-group">
              <label htmlFor="compare-after-session">After 세션</label>
              <select
                id="compare-after-session"
                value={afterId}
                onChange={(e) => setAfterId(e.target.value)}
              >
                {filteredSessions.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.recorded_date} · {s.red_display_name} vs {s.blue_display_name} ({s.id.slice(0, 6)})
                  </option>
                ))}
              </select>
            </div>
            <div className="compare-inline-controls">
              <div className="view-toggle" role="group" aria-label="After 코너 선택">
                <button
                  type="button"
                  className={`tool-btn ${afterCorner === "Red" ? "is-active" : ""}`}
                  onClick={() => setAfterCorner("Red")}
                >
                  홍코너
                </button>
                <button
                  type="button"
                  className={`tool-btn ${afterCorner === "Blue" ? "is-active" : ""}`}
                  onClick={() => setAfterCorner("Blue")}
                >
                  청코너
                </button>
              </div>
              <select
                aria-label="After 라운드 선택"
                value={afterRoundId}
                onChange={(e) => setAfterRoundId(e.target.value)}
              >
                <option value="">전체 평균</option>
                {(afterSide.detail?.rounds ?? []).map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.label || `${r.round_number}R`}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>
      </section>

      {listLoading ? (
        <section className="panel-card">
          <p className="muted-text">세션 목록을 불러오는 중…</p>
        </section>
      ) : sessions.length === 0 ? (
        <section className="panel-card">
          <p className="muted-text">비교할 등록 세션이 없습니다. 먼저 스파링 영상을 등록해 주세요.</p>
        </section>
      ) : (
        <>
          {/* Synchronized Dual Video + Skeleton Stage */}
          <section className="panel-card" aria-label="동기화 스켈레톤 비교 플레이어">
            <div className="compare-sync-toolbar">
              <div className="compare-sync-buttons">
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => void handleTogglePlay()}
                >
                  {isPlaying ? "동기화 일시정지" : "동기화 재생"}
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => handleStepFrames(-1)}
                >
                  -1F
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => handleStepFrames(1)}
                >
                  +1F
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${syncOffsetMs !== null ? "btn-primary" : "btn-secondary"}`}
                  onClick={handleLockOffset}
                >
                  {syncOffsetMs !== null
                    ? `동기화 오프셋 고정 (${syncOffsetMs >= 0 ? "+" : ""}${syncOffsetMs}ms)`
                    : "동기화 오프셋 고정"}
                </button>
              </div>
              <div className="speed-group" role="group" aria-label="재생 속도">
                {COMPARE_SPEEDS.map((sp) => (
                  <button
                    key={sp}
                    type="button"
                    className={`tool-btn ${playbackRate === sp ? "is-active" : ""}`}
                    onClick={() => setPlaybackRate(sp)}
                  >
                    {sp}x
                  </button>
                ))}
              </div>
            </div>

            <div className="compare-stage-grid">
              {/* Before player */}
              <div className="compare-player-col">
                <div className="compare-player-head">
                  <div>
                    <span className="compare-badge badge-before">BEFORE</span>{" "}
                    <strong>
                      {beforeSide.detail?.session.recorded_date ?? ""} · {beforeName}
                    </strong>
                  </div>
                  <div className="compare-nudge-group">
                    <span className="mono-time">{formatTimeMs(beforeTimeMs)}</span>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() =>
                        seekVideo(beforeVideoRef.current, beforeTimeMs - 1000, setBeforeTimeMs)
                      }
                    >
                      -1s
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() =>
                        seekVideo(beforeVideoRef.current, beforeTimeMs + 1000, setBeforeTimeMs)
                      }
                    >
                      +1s
                    </button>
                  </div>
                </div>
                {beforeSide.error ? (
                  <div className="error-banner" role="alert">
                    {beforeSide.error}
                  </div>
                ) : null}
                {beforeSide.poseMissing ? (
                  <div className="notice-banner">
                    Before 세션의 포즈 캐시(.bpose)가 없어 스켈레톤 오버레이를 생략합니다.
                  </div>
                ) : null}
                <div className="compare-video-wrap">
                  {beforeId ? (
                    <video
                      ref={beforeVideoRef}
                      src={getSessionVideoUrl(beforeId)}
                      preload="metadata"
                      playsInline
                      muted
                      onTimeUpdate={(e) => {
                        const ms = e.currentTarget.currentTime * 1000;
                        setBeforeTimeMs(ms);
                        if (syncOffsetMs !== null && afterVideoRef.current) {
                          const targetAfter = Math.max(0, ms + syncOffsetMs);
                          if (Math.abs(afterVideoRef.current.currentTime * 1000 - targetAfter) > 150) {
                            seekVideo(afterVideoRef.current, targetAfter, setAfterTimeMs);
                          }
                        }
                      }}
                    />
                  ) : null}
                  <canvas
                    ref={beforeCanvasRef}
                    width={beforeSide.poseWidth}
                    height={beforeSide.poseHeight}
                    className="compare-skeleton-canvas"
                  />
                </div>
                <div className="compare-player-foot">
                  <select
                    aria-label="Before 장면 점프"
                    defaultValue=""
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      if (Number.isFinite(val) && e.target.value !== "") {
                        seekVideo(beforeVideoRef.current, val, setBeforeTimeMs);
                      }
                    }}
                  >
                    <option value="">장면 점프…</option>
                    {(beforeSide.detail?.key_events ?? [])
                      .filter((ev) => ev.corner === beforeCorner)
                      .map((ev) => (
                        <option key={ev.id} value={Math.max(0, ev.start_ms - 1000)}>
                          {formatTimeMs(ev.start_ms)} · {EVENT_TYPE_LABELS[ev.event_type] ?? ev.event_type}
                        </option>
                      ))}
                  </select>
                  {onOpenSession && beforeId ? (
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() => onOpenSession(beforeId)}
                    >
                      세션 열기
                    </button>
                  ) : null}
                </div>
              </div>

              {/* After player */}
              <div className="compare-player-col">
                <div className="compare-player-head">
                  <div>
                    <span className="compare-badge badge-after">AFTER</span>{" "}
                    <strong>
                      {afterSide.detail?.session.recorded_date ?? ""} · {afterName}
                    </strong>
                  </div>
                  <div className="compare-nudge-group">
                    <span className="mono-time">{formatTimeMs(afterTimeMs)}</span>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() =>
                        seekVideo(afterVideoRef.current, afterTimeMs - 1000, setAfterTimeMs)
                      }
                    >
                      -1s
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() =>
                        seekVideo(afterVideoRef.current, afterTimeMs + 1000, setAfterTimeMs)
                      }
                    >
                      +1s
                    </button>
                  </div>
                </div>
                {afterSide.error ? (
                  <div className="error-banner" role="alert">
                    {afterSide.error}
                  </div>
                ) : null}
                {afterSide.poseMissing ? (
                  <div className="notice-banner">
                    After 세션의 포즈 캐시(.bpose)가 없어 스켈레톤 오버레이를 생략합니다.
                  </div>
                ) : null}
                <div className="compare-video-wrap">
                  {afterId ? (
                    <video
                      ref={afterVideoRef}
                      src={getSessionVideoUrl(afterId)}
                      preload="metadata"
                      playsInline
                      muted
                      onTimeUpdate={(e) => {
                        setAfterTimeMs(e.currentTarget.currentTime * 1000);
                      }}
                    />
                  ) : null}
                  <canvas
                    ref={afterCanvasRef}
                    width={afterSide.poseWidth}
                    height={afterSide.poseHeight}
                    className="compare-skeleton-canvas"
                  />
                </div>
                <div className="compare-player-foot">
                  <select
                    aria-label="After 장면 점프"
                    defaultValue=""
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      if (Number.isFinite(val) && e.target.value !== "") {
                        seekVideo(afterVideoRef.current, val, setAfterTimeMs);
                      }
                    }}
                  >
                    <option value="">장면 점프…</option>
                    {(afterSide.detail?.key_events ?? [])
                      .filter((ev) => ev.corner === afterCorner)
                      .map((ev) => (
                        <option key={ev.id} value={Math.max(0, ev.start_ms - 1000)}>
                          {formatTimeMs(ev.start_ms)} · {EVENT_TYPE_LABELS[ev.event_type] ?? ev.event_type}
                        </option>
                      ))}
                  </select>
                  {onOpenSession && afterId ? (
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() => onOpenSession(afterId)}
                    >
                      세션 열기
                    </button>
                  ) : null}
                </div>
              </div>
            </div>
          </section>

          {/* Highlight KPI Delta Strip */}
          {beforeSummary && afterSummary ? (
            <>
              <section className="kpi-strip compare-kpi-strip" aria-label="핵심 지표 변화량">
                {highlightDeltas.map((d) => (
                  <div key={d.key} className="kpi-card">
                    <span className="kpi-label">{d.label}</span>
                    <strong className="kpi-value">{d.formattedAfter}</strong>
                    <div className="compare-kpi-meta">
                      <span className="muted-text">이전 {d.formattedBefore}</span>
                      {renderDeltaBadge(d.trend, d.formattedDelta)}
                    </div>
                  </div>
                ))}
              </section>

              {/* Full Metrics Comparison Table */}
              <section className="panel-card" aria-label="상세 지표 비교표">
                <h2 className="panel-title">지표 변화 상세 비교</h2>
                <div className="compare-table-wrap">
                  <table className="compare-table">
                    <thead>
                      <tr>
                        <th>지표</th>
                        <th>Before ({beforeName})</th>
                        <th>비교 바</th>
                        <th>After ({afterName})</th>
                        <th>변화량</th>
                      </tr>
                    </thead>
                    <tbody>
                      {deltaRows.map((row) => {
                        const maxVal = Math.max(row.beforeVal, row.afterVal, 1e-3);
                        const beforePct = Math.min(100, Math.max(0, (row.beforeVal / maxVal) * 100));
                        const afterPct = Math.min(100, Math.max(0, (row.afterVal / maxVal) * 100));
                        return (
                          <tr key={row.key}>
                            <td>{row.label}</td>
                            <td className="mono-num">{row.formattedBefore}</td>
                            <td>
                              <div className="dual-bar-track" aria-hidden="true">
                                <div
                                  className="dual-bar-fill fill-before"
                                  style={{ width: `${beforePct.toFixed(1)}%` }}
                                />
                                <div
                                  className="dual-bar-fill fill-after"
                                  style={{ width: `${afterPct.toFixed(1)}%` }}
                                />
                              </div>
                            </td>
                            <td className="mono-num">
                              <strong>{row.formattedAfter}</strong>
                            </td>
                            <td>{renderDeltaBadge(row.trend, row.formattedDelta)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {/* Punch Breakdown Comparison */}
                <div className="compare-punch-section">
                  <h3>펀치 유형별 비교 (총합)</h3>
                  <div className="compare-punch-grid">
                    {PUNCH_ORDER.map((pt) => {
                      const bVal = beforeSummary.punch_breakdown[pt] ?? 0;
                      const aVal = afterSummary.punch_breakdown[pt] ?? 0;
                      const diff = aVal - bVal;
                      return (
                        <div key={pt} className="compare-punch-card">
                          <span className="kpi-label">{PUNCH_TYPE_LABELS[pt] ?? pt}</span>
                          <div className="compare-punch-vals">
                            <span className="muted-text">{bVal}회</span>
                            <span aria-hidden="true">→</span>
                            <strong>{aVal}회</strong>
                          </div>
                          <span className="delta-pill delta-neutral">
                            {diff > 0 ? `+${diff}회` : `${diff}회`}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </section>
            </>
          ) : (
            <section className="panel-card">
              <p className="muted-text">
                선택한 코너/라운드의 분석 지표 데이터가 부족합니다. 분석이 완료된 세션을 선택해 주세요.
              </p>
            </section>
          )}

          {/* Side-by-Side Heatmaps */}
          <section className="panel-card" aria-label="링 포지션 히트맵 비교">
            <h2 className="panel-title">링 위치 히트맵 비교</h2>
            <div className="compare-heatmaps-grid">
              <HeatmapMini
                title={`BEFORE · ${beforeName}`}
                grid={beforeHeatmap}
                corner={beforeCorner}
              />
              <HeatmapMini
                title={`AFTER · ${afterName}`}
                grid={afterHeatmap}
                corner={afterCorner}
              />
            </div>
          </section>

          {/* Before Mission Progression */}
          {beforeMissions.length > 0 ? (
            <section className="panel-card" aria-label="Before 세션 미션 달성 여부">
              <h2 className="panel-title">Before 세션 미션 채점 현황</h2>
              <div className="missions-grid">
                {beforeMissions.map((m) => (
                  <div key={m.id} className="mission-card">
                    <div className="mission-card-head">
                      <strong>{m.title}</strong>
                      <span className={`mission-pill pill-${m.status}`}>
                        {MISSION_STATUS_LABELS[m.status] ?? m.status}
                      </span>
                    </div>
                    <div className="mission-metric">
                      {METRIC_KEY_LABELS[m.metric_key] ?? m.metric_key}
                    </div>
                    <div className="mission-target">
                      목표: {m.operator === "Lte" ? "≤" : "≥"} {m.target_value} · 기준 {m.baseline_value}
                      {m.eval_value !== null ? (
                        <span> · 평가 {formatScore(m.eval_value)}</span>
                      ) : null}
                    </div>
                  </div>
                ))}
              </div>
            </section>
          ) : null}
        </>
      )}
    </div>
  );
}
