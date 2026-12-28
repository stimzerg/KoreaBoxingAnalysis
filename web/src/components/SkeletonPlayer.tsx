import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiClientError,
  getSessionVideoUrl,
  swapSessionCorners,
} from "../api/client";
import type {
  Corner,
  KeyEvent,
  Keypoint,
  PoseFrame,
  SwapCornersResponse,
} from "../types/api";
import { DEFAULT_BLUE_NAME, DEFAULT_RED_NAME } from "../types/api";
import { formatTimeMs } from "./labels";

export const COCO17_EDGES: ReadonlyArray<readonly [number, number]> = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];

const PLAYBACK_SPEEDS = [0.25, 0.5, 0.75, 1, 1.25, 1.5] as const;
const KPT_CONF_THRESHOLD = 0.25;
const TRAIL_WINDOW_MS = 300;
const TRAIL_MAX_FRAMES = 6;

const CORNER_COLORS: Record<Corner, string> = {
  Red: "#ef4444",
  Blue: "#3b82f6",
};

export interface SeekCommand {
  targetMs: number;
  playbackRate?: number;
  seq: number;
}

export interface SkeletonPlayerProps {
  sessionId: string;
  videoUrl?: string;
  poses: PoseFrame[];
  headerWidth?: number;
  headerHeight?: number;
  fps?: number;
  durationMs?: number;
  redDisplayName?: string;
  blueDisplayName?: string;
  keyEvents?: KeyEvent[];
  seekCommand?: SeekCommand | null;
  onTimeChange?: (timeMs: number) => void;
  onSwapCorners?: (fromMs: number, result: SwapCornersResponse) => void;
}

interface VideoMissingState {
  code: string;
  message: string;
}

/**
 * Binary-searches sorted pose frames by `pts_ms` and returns the closest frame.
 */
export function findNearestPoseFrame(
  frames: PoseFrame[],
  timeMs: number,
): PoseFrame | null {
  if (frames.length === 0) return null;
  const target = Number.isFinite(timeMs) ? timeMs : 0;

  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    const midFrame = frames[mid];
    if (!midFrame) break;
    if (midFrame.pts_ms < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }

  const curr = frames[lo];
  if (!curr) return frames[frames.length - 1] ?? null;
  if (lo === 0) return curr;
  const prev = frames[lo - 1];
  if (!prev) return curr;
  return Math.abs(prev.pts_ms - target) <= Math.abs(curr.pts_ms - target)
    ? prev
    : curr;
}

function getEffectiveKpts(
  smoothKpts: Keypoint[],
  rawKpts: Keypoint[],
): Keypoint[] {
  return smoothKpts.length >= 17 ? smoothKpts : rawKpts;
}

function findNearestIndex(frames: PoseFrame[], ptsMs: number): number {
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    const mf = frames[mid];
    if (!mf) break;
    if (mf.pts_ms < ptsMs) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

function drawSkeletonOverlay(
  canvas: HTMLCanvasElement,
  activeFrame: PoseFrame | null,
  allFrames: PoseFrame[],
  sourceWidth: number,
  sourceHeight: number,
  redName: string,
  blueName: string,
  guardDropCorners: Set<Corner>,
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!activeFrame || sourceWidth <= 0 || sourceHeight <= 0) return;

  const scaleX = canvas.width / sourceWidth;
  const scaleY = canvas.height / sourceHeight;

  // Draw punch trajectory trails for recent wrist positions
  const activeIdx = findNearestIndex(allFrames, activeFrame.pts_ms);
  const trailStart = Math.max(0, activeIdx - TRAIL_MAX_FRAMES);
  const recentFrames = allFrames
    .slice(trailStart, activeIdx + 1)
    .filter((f) => activeFrame.pts_ms - f.pts_ms <= TRAIL_WINDOW_MS);

  for (const corner of ["Red", "Blue"] as const) {
    const color = CORNER_COLORS[corner];
    for (const wristIdx of [9, 10]) {
      const points: Array<{ x: number; y: number }> = [];
      for (const fr of recentFrames) {
        const person = fr.persons.find((p) => p.corner === corner);
        if (!person) continue;
        const kp = getEffectiveKpts(person.smooth_kpts, person.kpts)[wristIdx];
        if (!kp || kp.conf < KPT_CONF_THRESHOLD) continue;
        points.push({ x: kp.x * scaleX, y: kp.y * scaleY });
      }
      if (points.length >= 2) {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        ctx.globalAlpha = 0.55;
        ctx.beginPath();
        points.forEach((pt, idx) => {
          if (idx === 0) ctx.moveTo(pt.x, pt.y);
          else ctx.lineTo(pt.x, pt.y);
        });
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  for (const person of activeFrame.persons) {
    const kpts = getEffectiveKpts(person.smooth_kpts, person.kpts);
    const strokeColor = person.corner ? CORNER_COLORS[person.corner] : "#94a3b8";
    const leftShoulder = kpts[5];
    const rightShoulder = kpts[6];
    const leftWrist = kpts[9];
    const rightWrist = kpts[10];
    const nose = kpts[0];

    const isGuardDropEvent =
      person.corner !== null && guardDropCorners.has(person.corner);

    const shoulderMidY =
      leftShoulder &&
      rightShoulder &&
      leftShoulder.conf >= KPT_CONF_THRESHOLD &&
      rightShoulder.conf >= KPT_CONF_THRESHOLD
        ? ((leftShoulder.y + rightShoulder.y) / 2) * scaleY
        : null;

    // Chin/guard reference line
    if (
      nose &&
      nose.conf >= KPT_CONF_THRESHOLD &&
      leftShoulder &&
      rightShoulder &&
      leftShoulder.conf >= KPT_CONF_THRESHOLD &&
      rightShoulder.conf >= KPT_CONF_THRESHOLD
    ) {
      const chinY = (nose.y + (Math.max(leftShoulder.y, rightShoulder.y) - nose.y) * 0.45) * scaleY;
      ctx.save();
      ctx.strokeStyle = isGuardDropEvent ? "#ff2e4c" : "rgba(250, 204, 21, 0.7)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(leftShoulder.x * scaleX, chinY);
      ctx.lineTo(rightShoulder.x * scaleX, chinY);
      ctx.stroke();
      ctx.restore();
    }

    // Skeleton bones
    ctx.save();
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    for (const [a, b] of COCO17_EDGES) {
      const ka = kpts[a];
      const kb = kpts[b];
      if (!ka || !kb) continue;
      if (ka.conf < KPT_CONF_THRESHOLD || kb.conf < KPT_CONF_THRESHOLD) continue;
      ctx.beginPath();
      ctx.moveTo(ka.x * scaleX, ka.y * scaleY);
      ctx.lineTo(kb.x * scaleX, kb.y * scaleY);
      ctx.stroke();
    }
    ctx.restore();

    // Keypoint joints
    for (let i = 0; i < kpts.length; i++) {
      const kp = kpts[i];
      if (!kp || kp.conf < KPT_CONF_THRESHOLD) continue;
      const isWrist = i === 9 || i === 10;
      const wristDropped =
        isWrist &&
        (isGuardDropEvent ||
          (shoulderMidY !== null && kp.y * scaleY > shoulderMidY + 30));

      ctx.save();
      ctx.beginPath();
      ctx.arc(kp.x * scaleX, kp.y * scaleY, wristDropped ? 7 : 4, 0, Math.PI * 2);
      ctx.fillStyle = wristDropped ? "#ff2e4c" : strokeColor;
      ctx.fill();
      if (wristDropped) {
        ctx.strokeStyle = "#fee2e2";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      ctx.restore();
    }

    // Guard drop halo on head when active event
    if (isGuardDropEvent && nose && nose.conf >= KPT_CONF_THRESHOLD) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(nose.x * scaleX, nose.y * scaleY, 18, 0, Math.PI * 2);
      ctx.strokeStyle = "#ff2e4c";
      ctx.lineWidth = 2.5;
      ctx.stroke();
      ctx.restore();
    }

    // Corner label badge near bbox
    if (person.bbox.length >= 2) {
      const bx = person.bbox[0] * scaleX;
      const by = Math.max(16, person.bbox[1] * scaleY - 6);
      const label =
        person.corner === "Red"
          ? redName
          : person.corner === "Blue"
            ? blueName
            : `#${person.track_id}`;
      ctx.save();
      ctx.font = "600 12px sans-serif";
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = "rgba(11, 15, 23, 0.78)";
      ctx.fillRect(bx - 2, by - 13, tw + 10, 17);
      ctx.fillStyle = strokeColor;
      ctx.fillText(label, bx + 3, by);
      ctx.restore();
    }

    // Suppress unused check if wrists missing
    void leftWrist;
    void rightWrist;
  }
}

export function SkeletonPlayer({
  sessionId,
  videoUrl,
  poses,
  headerWidth = 1280,
  headerHeight = 720,
  fps = 30,
  durationMs = 0,
  redDisplayName = DEFAULT_RED_NAME,
  blueDisplayName = DEFAULT_BLUE_NAME,
  keyEvents = [],
  seekCommand = null,
  onTimeChange,
  onSwapCorners,
}: SkeletonPlayerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastSeqRef = useRef<number | null>(null);

  const [currentTimeMs, setCurrentTimeMs] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [swapFromCurrent, setSwapFromCurrent] = useState(false);
  const [swapping, setSwapping] = useState(false);
  const [swapError, setSwapError] = useState<string | null>(null);
  const [swapNotice, setSwapNotice] = useState<string | null>(null);
  const [videoMissing, setVideoMissing] = useState<VideoMissingState | null>(null);

  const resolvedVideoUrl = videoUrl ?? getSessionVideoUrl(sessionId);
  const effectiveFps = Number.isFinite(fps) && fps > 0 ? fps : 30;
  const frameStepMs = 1000 / effectiveFps;

  const sortedPoses = useMemo(() => {
    if (poses.length <= 1) return poses;
    for (let i = 1; i < poses.length; i++) {
      const prev = poses[i - 1];
      const curr = poses[i];
      if (prev && curr && curr.pts_ms < prev.pts_ms) {
        return [...poses].sort((a, b) => a.pts_ms - b.pts_ms);
      }
    }
    return poses;
  }, [poses]);

  const activeFrame = useMemo(
    () => findNearestPoseFrame(sortedPoses, currentTimeMs),
    [sortedPoses, currentTimeMs],
  );

  const guardDropCorners = useMemo(() => {
    const corners = new Set<Corner>();
    for (const ev of keyEvents) {
      if (
        ev.event_type === "guard_drop" &&
        currentTimeMs >= ev.start_ms &&
        currentTimeMs <= ev.end_ms
      ) {
        corners.add(ev.corner);
      }
    }
    return corners;
  }, [keyEvents, currentTimeMs]);

  useEffect(() => {
    setVideoMissing(null);
    setSwapError(null);
    setSwapNotice(null);
  }, [resolvedVideoUrl]);

  // Draw overlay whenever frame/toggle/size changes
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const width = headerWidth > 0 ? headerWidth : 1280;
    const height = headerHeight > 0 ? headerHeight : 720;
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;

    if (!showSkeleton) {
      const ctx = canvas.getContext("2d");
      ctx?.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }

    drawSkeletonOverlay(
      canvas,
      activeFrame,
      sortedPoses,
      width,
      height,
      redDisplayName,
      blueDisplayName,
      guardDropCorners,
    );
  }, [
    activeFrame,
    blueDisplayName,
    guardDropCorners,
    headerHeight,
    headerWidth,
    redDisplayName,
    showSkeleton,
    sortedPoses,
  ]);

  const applyTime = useCallback(
    (nextMs: number) => {
      const maxMs =
        durationMs > 0
          ? durationMs
          : sortedPoses[sortedPoses.length - 1]?.pts_ms ?? Infinity;
      const clamped = Math.max(0, Math.min(maxMs, nextMs));
      const video = videoRef.current;
      if (video) {
        video.currentTime = clamped / 1000;
      }
      setCurrentTimeMs(clamped);
      onTimeChange?.(clamped);
    },
    [durationMs, onTimeChange, sortedPoses],
  );

  const applyPlaybackRate = useCallback((rate: number) => {
    setPlaybackRate(rate);
    const video = videoRef.current;
    if (video) {
      video.playbackRate = rate;
    }
  }, []);

  // Imperative seek + playback command (e.g. from CoachingPanel scene jump)
  useEffect(() => {
    if (!seekCommand || seekCommand.seq === lastSeqRef.current) return;
    lastSeqRef.current = seekCommand.seq;
    const targetMs = Math.max(0, seekCommand.targetMs);
    const video = videoRef.current;
    if (video) {
      video.currentTime = targetMs / 1000;
      if (seekCommand.playbackRate !== undefined) {
        video.playbackRate = seekCommand.playbackRate;
      }
      const playPromise = video.play();
      if (playPromise && typeof playPromise.catch === "function") {
        playPromise.catch(() => {
          // Autoplay may be blocked or media missing in headless environments
        });
      }
    }
    if (seekCommand.playbackRate !== undefined) {
      setPlaybackRate(seekCommand.playbackRate);
    }
    setCurrentTimeMs(targetMs);
    onTimeChange?.(targetMs);
  }, [onTimeChange, seekCommand]);

  const stepFrame = useCallback(
    (deltaFrames: number) => {
      const video = videoRef.current;
      if (video && typeof video.pause === "function") {
        video.pause();
      }
      applyTime(currentTimeMs + deltaFrames * frameStepMs);
    },
    [applyTime, currentTimeMs, frameStepMs],
  );

  // Clean keyboard shortcuts (Left/Right frame step, Space play/pause)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepFrame(-1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stepFrame(1);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [stepFrame]);

  const handleTimeUpdate = () => {
    const video = videoRef.current;
    if (!video) return;
    const ms = Math.round(video.currentTime * 1000);
    setCurrentTimeMs(ms);
    onTimeChange?.(ms);
  };

  const handleVideoError = () => {
    // Immediately show VIDEO_MISSING fallback banner without crashing
    setVideoMissing({
      code: "VIDEO_MISSING",
      message:
        "원본 영상 파일을 찾을 수 없거나 이동/삭제되었습니다. 스켈레톤·지표·코칭 데이터는 계속 확인할 수 있습니다.",
    });

    // Probe Range header once to surface exact backend error envelope when reachable
    fetch(resolvedVideoUrl, { headers: { Range: "bytes=0-0" } })
      .then(async (res) => {
        if (!res || res.ok) return;
        const ct = res.headers.get("Content-Type") ?? "";
        if (ct.includes("application/json")) {
          const body = (await res.json()) as { code?: string; error?: string };
          if (body?.code || body?.error) {
            setVideoMissing({
              code: body.code ?? "VIDEO_MISSING",
              message:
                body.error ??
                "원본 영상 파일을 찾을 수 없거나 이동/삭제되었습니다.",
            });
          }
        }
      })
      .catch(() => {
        // Keep default VIDEO_MISSING message
      });
  };

  const handleSwapCorners = async () => {
    const fromMs = swapFromCurrent ? Math.round(currentTimeMs) : 0;
    setSwapping(true);
    setSwapError(null);
    setSwapNotice(null);
    try {
      const result = await swapSessionCorners(sessionId, { from_ms: fromMs });
      setSwapNotice(
        fromMs > 0
          ? `${formatTimeMs(fromMs)} 이후 홍↔청 코너를 스왑했습니다.`
          : "전체 세션의 홍↔청 코너를 스왑했습니다.",
      );
      onSwapCorners?.(fromMs, result);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setSwapError(`코너 스왑 실패 (${err.code}): ${err.message}`);
      } else {
        setSwapError("홍↔청 코너 스왑 요청에 실패했습니다.");
      }
    } finally {
      setSwapping(false);
    }
  };

  return (
    <section className="panel-card skeleton-player-card" aria-label="스켈레톤 영상 플레이어">
      {videoMissing ? (
        <div className="error-banner video-missing-banner" role="alert">
          <div>
            <strong>[{videoMissing.code}] 원본 영상 연결 끊김</strong>
            <p style={{ margin: "0.2rem 0 0" }}>
              {videoMissing.message} (스켈레톤·지표·코칭 리포트는 계속 열람할 수 있습니다.)
            </p>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => {
              setVideoMissing(null);
              videoRef.current?.load();
            }}
          >
            다시 시도
          </button>
        </div>
      ) : null}

      <div
        className="player-stage"
        style={{ aspectRatio: `${headerWidth} / ${headerHeight}` }}
      >
        <video
          ref={videoRef}
          data-testid="skeleton-video"
          className="player-video"
          src={resolvedVideoUrl}
          controls
          preload="metadata"
          playsInline
          onTimeUpdate={handleTimeUpdate}
          onSeeked={handleTimeUpdate}
          onError={handleVideoError}
        />
        <canvas
          ref={canvasRef}
          data-testid="skeleton-canvas"
          className="player-canvas"
          aria-hidden="true"
        />
      </div>

      <div className="player-controls">
        <div className="player-control-group">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => stepFrame(-1)}
          >
            ← 1프레임
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => stepFrame(1)}
          >
            1프레임 →
          </button>
          <span className="player-readout">
            {formatTimeMs(currentTimeMs)}
            {" · "}
            포즈 PTS:{" "}
            <strong data-testid="active-pose-pts">
              {activeFrame ? `${activeFrame.pts_ms}ms` : "없음"}
            </strong>
          </span>
        </div>

        <div className="player-control-group" role="group" aria-label="재생 속도">
          {PLAYBACK_SPEEDS.map((speed) => (
            <button
              key={speed}
              type="button"
              className={`tool-btn ${playbackRate === speed ? "is-active" : ""}`}
              aria-pressed={playbackRate === speed}
              onClick={() => applyPlaybackRate(speed)}
            >
              {speed}x
            </button>
          ))}
        </div>

        <div className="player-control-group">
          <button
            type="button"
            className={`tool-btn ${showSkeleton ? "is-active" : ""}`}
            aria-pressed={showSkeleton}
            onClick={() => setShowSkeleton((prev) => !prev)}
          >
            스켈레톤 {showSkeleton ? "표시" : "숨김"}
          </button>

          <label className="checkbox-inline">
            <input
              type="checkbox"
              checked={swapFromCurrent}
              onChange={(e) => setSwapFromCurrent(e.target.checked)}
            />
            <span>현재 시점 이후만</span>
          </label>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleSwapCorners}
            disabled={swapping}
          >
            {swapping ? "스왑 중…" : "⇄ 홍↔청 코너 스왑"}
          </button>
        </div>
      </div>

      {swapNotice ? <p className="notice-inline">{swapNotice}</p> : null}
      {swapError ? (
        <p className="inline-error" role="alert">
          {swapError}
        </p>
      ) : null}
    </section>
  );
}
