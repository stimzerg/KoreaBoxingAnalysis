import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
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

export const CORNER_COLORS: Record<Corner, string> = {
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

function computeGuardDropKey(
  guardDropEvents: KeyEvent[],
  timeMs: number,
): { set: Set<Corner>; key: string } {
  const set = new Set<Corner>();
  for (const ev of guardDropEvents) {
    if (timeMs >= ev.start_ms && timeMs <= ev.end_ms) {
      set.add(ev.corner);
    }
  }
  const hasRed = set.has("Red");
  const hasBlue = set.has("Blue");
  const key = hasRed && hasBlue ? "RB" : hasRed ? "R" : hasBlue ? "B" : "";
  return { set, key };
}

export function drawSkeletonOverlay(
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

  // Draw punch trajectory trails for recent wrist positions without per-frame array allocations
  const activeIdx = findNearestIndex(allFrames, activeFrame.pts_ms);
  const trailStart = Math.max(0, activeIdx - TRAIL_MAX_FRAMES);

  for (const corner of ["Red", "Blue"] as const) {
    const color = CORNER_COLORS[corner];
    for (const wristIdx of [9, 10]) {
      let pointCount = 0;
      let firstX = 0;
      let firstY = 0;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.globalAlpha = 0.55;
      ctx.beginPath();
      for (let fIdx = trailStart; fIdx <= activeIdx; fIdx++) {
        const fr = allFrames[fIdx];
        if (!fr || activeFrame.pts_ms - fr.pts_ms > TRAIL_WINDOW_MS) continue;
        const person = fr.persons.find((p) => p.corner === corner);
        if (!person) continue;
        const kp = getEffectiveKpts(person.smooth_kpts, person.kpts)[wristIdx];
        if (!kp || kp.conf < KPT_CONF_THRESHOLD) continue;
        const px = kp.x * scaleX;
        const py = kp.y * scaleY;
        if (pointCount === 0) {
          firstX = px;
          firstY = py;
          ctx.moveTo(px, py);
        } else {
          ctx.lineTo(px, py);
        }
        pointCount += 1;
      }
      if (pointCount >= 2 && Number.isFinite(firstX) && Number.isFinite(firstY)) {
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  const hasAssignedFighter = activeFrame.persons.some((p) => p.corner !== null);

  for (const person of activeFrame.persons) {
    if (hasAssignedFighter && person.corner === null) continue;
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

    // Keypoint joints: batch regular joints into one path/fill and highlight only dropped wrists
    const droppedWrists: Array<{ x: number; y: number }> = [];
    let hasRegularJoint = false;
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < kpts.length; i++) {
      const kp = kpts[i];
      if (!kp || kp.conf < KPT_CONF_THRESHOLD) continue;
      const isWrist = i === 9 || i === 10;
      let wristDropped = false;
      if (isWrist) {
        if (isGuardDropEvent) {
          wristDropped = true;
        } else {
          const elbow = kpts[i === 9 ? 7 : 8];
          const shoulder = kpts[i === 9 ? 5 : 6];
          const aboveElbow =
            elbow !== undefined &&
            elbow.conf >= KPT_CONF_THRESHOLD &&
            kp.y <= elbow.y;
          if (!aboveElbow) {
            const refShoulderY =
              shoulder !== undefined && shoulder.conf >= KPT_CONF_THRESHOLD
                ? shoulder.y * scaleY
                : shoulderMidY;
            if (refShoulderY !== null && kp.y * scaleY > refShoulderY + 30) {
              wristDropped = true;
            }
          }
        }
      }

      const x = kp.x * scaleX;
      const y = kp.y * scaleY;
      if (wristDropped) {
        droppedWrists.push({ x, y });
      } else {
        ctx.moveTo(x + 4, y);
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        hasRegularJoint = true;
      }
    }
    if (hasRegularJoint) {
      ctx.fillStyle = strokeColor;
      ctx.fill();
    }
    for (const pt of droppedWrists) {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 7, 0, Math.PI * 2);
      ctx.fillStyle = "#ff2e4c";
      ctx.fill();
      ctx.strokeStyle = "#fee2e2";
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    ctx.restore();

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

export interface ContainedRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

/**
 * Computes the rendered image rectangle of `object-fit: contain` media inside a stage box.
 */
export function computeContainedRect(
  stageWidth: number,
  stageHeight: number,
  mediaWidth: number,
  mediaHeight: number,
): ContainedRect {
  if (stageWidth <= 0 || stageHeight <= 0) {
    return { left: 0, top: 0, width: 0, height: 0 };
  }
  if (mediaWidth <= 0 || mediaHeight <= 0) {
    return { left: 0, top: 0, width: stageWidth, height: stageHeight };
  }
  const stageAspect = stageWidth / stageHeight;
  const mediaAspect = mediaWidth / mediaHeight;
  if (mediaAspect > stageAspect) {
    const width = stageWidth;
    const height = stageWidth / mediaAspect;
    return { left: 0, top: (stageHeight - height) / 2, width, height };
  }
  const height = stageHeight;
  const width = stageHeight * mediaAspect;
  return { left: (stageWidth - width) / 2, top: 0, width, height };
}

type VideoWithRVFC = HTMLVideoElement & {
  requestVideoFrameCallback?: (
    cb: (now: number, metadata: { mediaTime: number }) => void,
  ) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
};

function SkeletonPlayerInner({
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
  const stageRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastSeqRef = useRef<number | null>(null);
  const pendingSeekRef = useRef<{ targetMs: number; playbackRate?: number } | null>(
    null,
  );
  const probeAbortRef = useRef<AbortController | null>(null);
  const activeUrlRef = useRef<string>("");
  const onTimeChangeRef = useRef(onTimeChange);
  onTimeChangeRef.current = onTimeChange;
  const lastUiSyncRef = useRef(0);
  const latestDrawParamsRef = useRef<{
    sortedPoses: PoseFrame[];
    guardDropEvents: KeyEvent[];
    mediaWidth: number;
    mediaHeight: number;
    poseSourceWidth: number;
    poseSourceHeight: number;
    redDisplayName: string;
    blueDisplayName: string;
    showSkeleton: boolean;
  }>({
    sortedPoses: [],
    guardDropEvents: [],
    mediaWidth: 1280,
    mediaHeight: 720,
    poseSourceWidth: 1280,
    poseSourceHeight: 720,
    redDisplayName: DEFAULT_RED_NAME,
    blueDisplayName: DEFAULT_BLUE_NAME,
    showSkeleton: true,
  });
  const lastDrawSigRef = useRef<{
    initialized: boolean;
    allFrames: PoseFrame[];
    frame: PoseFrame | null;
    guardKey: string;
    width: number;
    height: number;
    poseSourceWidth: number;
    poseSourceHeight: number;
    showSkeleton: boolean;
    redName: string;
    blueName: string;
  }>({
    initialized: false,
    allFrames: [],
    frame: null,
    guardKey: "",
    width: 0,
    height: 0,
    poseSourceWidth: 0,
    poseSourceHeight: 0,
    showSkeleton: true,
    redName: "",
    blueName: "",
  });

  const [currentTimeMs, setCurrentTimeMs] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [swapFromCurrent, setSwapFromCurrent] = useState(false);
  const [swapping, setSwapping] = useState(false);
  const [swapError, setSwapError] = useState<string | null>(null);
  const [swapNotice, setSwapNotice] = useState<string | null>(null);
  const [videoMissing, setVideoMissing] = useState<VideoMissingState | null>(null);
  const [intrinsicDims, setIntrinsicDims] = useState<{ width: number; height: number }>(
    () => ({
      width: headerWidth > 0 ? headerWidth : 0,
      height: headerHeight > 0 ? headerHeight : 0,
    }),
  );
  const [stageDims, setStageDims] = useState<{ width: number; height: number }>({
    width: 0,
    height: 0,
  });

  const resolvedVideoUrl = videoUrl ?? getSessionVideoUrl(sessionId);
  activeUrlRef.current = resolvedVideoUrl;
  const effectiveFps = Number.isFinite(fps) && fps > 0 ? fps : 30;
  const frameStepMs = 1000 / effectiveFps;
  const hasValidHeaderDims = headerWidth > 0 && headerHeight > 0;
  const hasValidMediaDims =
    (intrinsicDims.width > 0 && intrinsicDims.height > 0) || hasValidHeaderDims;
  const mediaWidth =
    intrinsicDims.width > 0
      ? intrinsicDims.width
      : hasValidHeaderDims
        ? headerWidth
        : 1280;
  const mediaHeight =
    intrinsicDims.height > 0
      ? intrinsicDims.height
      : hasValidHeaderDims
        ? headerHeight
        : 720;
  // Scale .bpose keypoints using .bpose header dimensions when present so proxy video resizes remain aligned.
  const poseSourceWidth = hasValidHeaderDims ? headerWidth : mediaWidth;
  const poseSourceHeight = hasValidHeaderDims ? headerHeight : mediaHeight;

  useEffect(() => {
    setIntrinsicDims((prev) => {
      const video = videoRef.current;
      if (video && video.videoWidth > 0 && video.videoHeight > 0) {
        return { width: video.videoWidth, height: video.videoHeight };
      }
      if (headerWidth > 0 && headerHeight > 0) {
        return { width: headerWidth, height: headerHeight };
      }
      return prev;
    });
  }, [headerWidth, headerHeight]);

  // Measure rendered stage box so canvas tracks the exact object-fit:contain video rect.
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;

    const update = () => {
      const rect = stage.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setStageDims({ width: rect.width, height: rect.height });
      }
    };
    update();

    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      observer = new ResizeObserver(update);
      observer.observe(stage);
    }
    window.addEventListener("resize", update);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", update);
    };
  }, []);

  const contentRect = useMemo(() => {
    if (stageDims.width <= 0 || stageDims.height <= 0) return null;
    return computeContainedRect(
      stageDims.width,
      stageDims.height,
      mediaWidth,
      mediaHeight,
    );
  }, [mediaHeight, mediaWidth, stageDims.height, stageDims.width]);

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

  const guardDropEvents = useMemo(
    () => keyEvents.filter((ev) => ev.event_type === "guard_drop"),
    [keyEvents],
  );

  const guardDropState = useMemo(
    () => computeGuardDropKey(guardDropEvents, currentTimeMs),
    [guardDropEvents, currentTimeMs],
  );

  latestDrawParamsRef.current = {
    sortedPoses,
    guardDropEvents,
    mediaWidth,
    mediaHeight,
    poseSourceWidth,
    poseSourceHeight,
    redDisplayName,
    blueDisplayName,
    showSkeleton,
  };

  useEffect(() => {
    setVideoMissing(null);
    setSwapError(null);
    setSwapNotice(null);
    pendingSeekRef.current = null;
    return () => {
      probeAbortRef.current?.abort();
      probeAbortRef.current = null;
    };
  }, [resolvedVideoUrl]);

  // Draw overlay whenever frame/toggle/size changes
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const sig = lastDrawSigRef.current;
    if (
      sig.initialized &&
      sig.allFrames === sortedPoses &&
      sig.frame === activeFrame &&
      sig.guardKey === guardDropState.key &&
      sig.width === mediaWidth &&
      sig.height === mediaHeight &&
      sig.poseSourceWidth === poseSourceWidth &&
      sig.poseSourceHeight === poseSourceHeight &&
      sig.showSkeleton === showSkeleton &&
      sig.redName === redDisplayName &&
      sig.blueName === blueDisplayName
    ) {
      return;
    }

    if (canvas.width !== mediaWidth) canvas.width = mediaWidth;
    if (canvas.height !== mediaHeight) canvas.height = mediaHeight;

    if (!showSkeleton) {
      const ctx = canvas.getContext("2d");
      ctx?.clearRect(0, 0, canvas.width, canvas.height);
    } else {
      drawSkeletonOverlay(
        canvas,
        activeFrame,
        sortedPoses,
        poseSourceWidth,
        poseSourceHeight,
        redDisplayName,
        blueDisplayName,
        guardDropState.set,
      );
    }

    lastDrawSigRef.current = {
      initialized: true,
      allFrames: sortedPoses,
      frame: activeFrame,
      guardKey: guardDropState.key,
      width: mediaWidth,
      height: mediaHeight,
      poseSourceWidth,
      poseSourceHeight,
      showSkeleton,
      redName: redDisplayName,
      blueName: blueDisplayName,
    };
  }, [
    activeFrame,
    blueDisplayName,
    guardDropState,
    mediaHeight,
    mediaWidth,
    poseSourceHeight,
    poseSourceWidth,
    redDisplayName,
    showSkeleton,
    sortedPoses,
  ]);

  const clampTargetMs = useCallback(
    (rawMs: number): number => {
      const video = videoRef.current;
      const videoDurationMs =
        video && Number.isFinite(video.duration) && video.duration > 0
          ? video.duration * 1000
          : 0;
      const maxMs =
        durationMs > 0
          ? durationMs
          : videoDurationMs > 0
            ? videoDurationMs
            : sortedPoses[sortedPoses.length - 1]?.pts_ms ?? Infinity;
      return Math.max(0, Math.min(maxMs, Number.isFinite(rawMs) ? rawMs : 0));
    },
    [durationMs, sortedPoses],
  );

  const applyTime = useCallback(
    (nextMs: number) => {
      const clamped = clampTargetMs(nextMs);
      const video = videoRef.current;
      if (video) {
        video.currentTime = clamped / 1000;
      }
      setCurrentTimeMs(clamped);
      onTimeChange?.(clamped);
    },
    [clampTargetMs, onTimeChange],
  );

  const applyPlaybackRate = useCallback((rate: number) => {
    setPlaybackRate(rate);
    const video = videoRef.current;
    if (video) {
      video.playbackRate = rate;
    }
  }, []);

  const commitSeekToVideo = useCallback(
    (targetMs: number, nextRate?: number) => {
      const clamped = clampTargetMs(targetMs);
      const video = videoRef.current;
      if (video) {
        video.currentTime = clamped / 1000;
        if (nextRate !== undefined) {
          video.playbackRate = nextRate;
        }
        const playPromise = video.play();
        if (playPromise && typeof playPromise.catch === "function") {
          playPromise.catch(() => {
            // Autoplay may be blocked or media missing in headless environments
          });
        }
      }
      if (nextRate !== undefined) {
        setPlaybackRate(nextRate);
      }
      setCurrentTimeMs(clamped);
      onTimeChange?.(clamped);
    },
    [clampTargetMs, onTimeChange],
  );

  // Imperative seek + playback command (e.g. from CoachingPanel scene jump)
  useEffect(() => {
    if (!seekCommand || seekCommand.seq === lastSeqRef.current) return;
    lastSeqRef.current = seekCommand.seq;
    const clamped = clampTargetMs(seekCommand.targetMs);
    const video = videoRef.current;
    if (video && video.readyState === 0) {
      pendingSeekRef.current = {
        targetMs: clamped,
        playbackRate: seekCommand.playbackRate,
      };
      if (seekCommand.playbackRate !== undefined) {
        setPlaybackRate(seekCommand.playbackRate);
      }
      setCurrentTimeMs(clamped);
      onTimeChange?.(clamped);
      return;
    }
    pendingSeekRef.current = null;
    commitSeekToVideo(clamped, seekCommand.playbackRate);
  }, [clampTargetMs, commitSeekToVideo, onTimeChange, seekCommand]);

  // Smooth frame-accurate sync while playing (requestVideoFrameCallback -> rAF fallback)
  useEffect(() => {
    const video = videoRef.current as VideoWithRVFC | null;
    if (!video) return;

    let rvfcId: number | null = null;
    let rafId: number | null = null;
    let cancelled = false;

    const cancelPending = () => {
      if (rvfcId !== null && typeof video.cancelVideoFrameCallback === "function") {
        video.cancelVideoFrameCallback(rvfcId);
        rvfcId = null;
      }
      if (rafId !== null && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
    };

    const syncNow = (mediaTimeSec?: number, forceUi = false) => {
      if (cancelled) return;
      const ms = Math.round(
        (mediaTimeSec !== undefined ? mediaTimeSec : video.currentTime) * 1000,
      );
      const params = latestDrawParamsRef.current;
      const canvas = canvasRef.current;
      if (canvas && params.showSkeleton) {
        const nearest = findNearestPoseFrame(params.sortedPoses, ms);
        const gd = computeGuardDropKey(params.guardDropEvents, ms);
        const sig = lastDrawSigRef.current;
        if (
          !sig.initialized ||
          sig.allFrames !== params.sortedPoses ||
          nearest !== sig.frame ||
          gd.key !== sig.guardKey ||
          params.mediaWidth !== sig.width ||
          params.mediaHeight !== sig.height ||
          params.poseSourceWidth !== sig.poseSourceWidth ||
          params.poseSourceHeight !== sig.poseSourceHeight ||
          params.showSkeleton !== sig.showSkeleton ||
          params.redDisplayName !== sig.redName ||
          params.blueDisplayName !== sig.blueName
        ) {
          if (canvas.width !== params.mediaWidth) canvas.width = params.mediaWidth;
          if (canvas.height !== params.mediaHeight) canvas.height = params.mediaHeight;
          drawSkeletonOverlay(
            canvas,
            nearest,
            params.sortedPoses,
            params.poseSourceWidth,
            params.poseSourceHeight,
            params.redDisplayName,
            params.blueDisplayName,
            gd.set,
          );
          lastDrawSigRef.current = {
            initialized: true,
            allFrames: params.sortedPoses,
            frame: nearest,
            guardKey: gd.key,
            width: params.mediaWidth,
            height: params.mediaHeight,
            poseSourceWidth: params.poseSourceWidth,
            poseSourceHeight: params.poseSourceHeight,
            showSkeleton: params.showSkeleton,
            redName: params.redDisplayName,
            blueName: params.blueDisplayName,
          };
        }
      }
      const now =
        typeof performance !== "undefined" ? performance.now() : Date.now();
      if (forceUi || now - lastUiSyncRef.current >= 120) {
        lastUiSyncRef.current = now;
        setCurrentTimeMs(ms);
        onTimeChangeRef.current?.(ms);
      }
    };

    const scheduleNext = () => {
      if (cancelled || video.paused || video.ended) return;
      if (typeof video.requestVideoFrameCallback === "function") {
        rvfcId = video.requestVideoFrameCallback((_now, meta) => {
          rvfcId = null;
          syncNow(meta?.mediaTime);
          scheduleNext();
        });
      } else if (typeof requestAnimationFrame === "function") {
        rafId = requestAnimationFrame(() => {
          rafId = null;
          syncNow();
          scheduleNext();
        });
      }
    };

    const onPlay = () => {
      cancelPending();
      scheduleNext();
    };
    const onPauseOrEnd = () => {
      cancelPending();
      syncNow(undefined, true);
    };

    video.addEventListener("play", onPlay);
    video.addEventListener("pause", onPauseOrEnd);
    video.addEventListener("ended", onPauseOrEnd);
    if (!video.paused && !video.ended) {
      scheduleNext();
    }

    return () => {
      cancelled = true;
      cancelPending();
      video.removeEventListener("play", onPlay);
      video.removeEventListener("pause", onPauseOrEnd);
      video.removeEventListener("ended", onPauseOrEnd);
    };
  }, [resolvedVideoUrl]);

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

  // Clean keyboard shortcuts (Left/Right frame step)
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

  const handleLoadedMetadata = () => {
    const video = videoRef.current;
    if (!video) return;
    if (video.videoWidth > 0 && video.videoHeight > 0) {
      setIntrinsicDims({ width: video.videoWidth, height: video.videoHeight });
    }
    const stage = stageRef.current;
    if (stage) {
      const rect = stage.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setStageDims({ width: rect.width, height: rect.height });
      }
    }
    if (pendingSeekRef.current) {
      const pending = pendingSeekRef.current;
      pendingSeekRef.current = null;
      commitSeekToVideo(pending.targetMs, pending.playbackRate);
    }
  };

  const syncCurrentTimeMs = (video: HTMLVideoElement, now: number) => {
    lastUiSyncRef.current = now;
    const ms = Math.round(video.currentTime * 1000);
    setCurrentTimeMs(ms);
    onTimeChange?.(ms);
  };

  const handleTimeUpdate = () => {
    const video = videoRef.current;
    if (!video) return;
    const now = typeof performance !== "undefined" ? performance.now() : Date.now();
    if (!video.paused && !video.ended && now - lastUiSyncRef.current < 120) {
      return;
    }
    syncCurrentTimeMs(video, now);
  };

  const handleSeeked = () => {
    const video = videoRef.current;
    if (!video) return;
    const now = typeof performance !== "undefined" ? performance.now() : Date.now();
    syncCurrentTimeMs(video, now);
  };

  const handleVideoError = () => {
    // Immediately show VIDEO_MISSING fallback banner without crashing
    setVideoMissing({
      code: "VIDEO_MISSING",
      message:
        "원본 영상 파일을 찾을 수 없거나 이동/삭제되었습니다. 스켈레톤·지표·코칭 데이터는 계속 확인할 수 있습니다.",
    });

    probeAbortRef.current?.abort();
    const controller = new AbortController();
    probeAbortRef.current = controller;
    const probedUrl = resolvedVideoUrl;

    // Probe Range header once to surface exact backend error envelope when reachable
    fetch(probedUrl, {
      headers: { Range: "bytes=0-0" },
      signal: controller.signal,
    })
      .then(async (res) => {
        if (controller.signal.aborted || activeUrlRef.current !== probedUrl) {
          return;
        }
        if (!res || res.ok) return;
        const ct = res.headers.get("Content-Type") ?? "";
        if (ct.includes("application/json")) {
          const body = (await res.json()) as { code?: string; error?: string };
          if (controller.signal.aborted || activeUrlRef.current !== probedUrl) {
            return;
          }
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
        // Ignore aborts / network failures and keep default VIDEO_MISSING message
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

  const canvasStyle = contentRect
    ? {
        left: `${contentRect.left}px`,
        top: `${contentRect.top}px`,
        width: `${contentRect.width}px`,
        height: `${contentRect.height}px`,
        right: "auto",
        bottom: "auto",
      }
    : undefined;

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
        ref={stageRef}
        className="player-stage"
        style={
          hasValidMediaDims
            ? { aspectRatio: `${mediaWidth} / ${mediaHeight}` }
            : undefined
        }
      >
        <video
          ref={videoRef}
          data-testid="skeleton-video"
          className="player-video"
          src={resolvedVideoUrl}
          controls
          preload="metadata"
          playsInline
          onLoadedMetadata={handleLoadedMetadata}
          onTimeUpdate={handleTimeUpdate}
          onSeeked={handleSeeked}
          onError={handleVideoError}
        />
        <canvas
          ref={canvasRef}
          data-testid="skeleton-canvas"
          className="player-canvas"
          style={canvasStyle}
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

export const SkeletonPlayer = memo(SkeletonPlayerInner);

