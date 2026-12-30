import {
  type ChangeEvent,
  type DragEvent,
  type MouseEvent,
  type PointerEvent,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  analyzeSession,
  ApiClientError,
  createRingPreset,
  createSession,
  downloadRuntimeArtifact,
  getRuntimeStatus,
  getSessionDetail,
  listJobs,
  listRingPresets,
  patchRingPresetById,
  pickVideoDialog,
  uploadSessionVideo,
} from "../api/client";
import { JobProgressBar } from "../components/JobProgressBar";
import { DATE_SOURCE_LABELS, formatBytes, formatDurationMs } from "../components/labels";
import {
  getArtifactFriendlyLabel,
  getEffectiveDefaultPoseModelId,
  getMissingEssentialArtifactIds,
  isPoseModelSelectable,
  normalizeSelectablePoseModelId,
  POSE_MODEL_OPTIONS,
  POSE_MODEL_STORAGE_KEY,
} from "../components/runtimeSetup";
import {
  DEFAULT_BLUE_NAME,
  DEFAULT_RED_NAME,
  type Corner,
  type JobEvent,
  type JobStage,
  type Point2D,
  type RingCalibration,
  type RingPresetRow,
  type RuntimeStatusResponse,
  type SessionRow,
} from "../types/api";

export { POSE_MODEL_OPTIONS, POSE_MODEL_STORAGE_KEY };
export const AUTO_ANALYZE_STORAGE_KEY = "kba_auto_analyze_on_upload";

async function extractVideoFirstFrameUrl(file: File): Promise<string | null> {
  if (
    typeof document === "undefined" ||
    typeof URL === "undefined" ||
    typeof URL.createObjectURL !== "function"
  ) {
    return null;
  }
  let objectUrl: string;
  try {
    objectUrl = URL.createObjectURL(file);
  } catch {
    return null;
  }
  return new Promise((resolve) => {
    let settled = false;
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.preload = "metadata";

    const finish = (result: string | null) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      video.onloadeddata = null;
      video.onerror = null;
      try {
        video.removeAttribute("src");
        video.load();
      } catch {
        // Ignore cleanup errors in headless/test DOMs
      }
      if (typeof URL.revokeObjectURL === "function") {
        try {
          URL.revokeObjectURL(objectUrl);
        } catch {
          // Ignore revoke failures
        }
      }
      resolve(result);
    };

    const timer = window.setTimeout(() => finish(null), 2500);

    video.onerror = () => finish(null);
    video.onloadeddata = () => {
      try {
        if (!video.videoWidth || !video.videoHeight) {
          finish(null);
          return;
        }
        const canvas = document.createElement("canvas");
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        const ctx = canvas.getContext("2d");
        if (!ctx) {
          finish(null);
          return;
        }
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        finish(canvas.toDataURL("image/jpeg", 0.8));
      } catch {
        finish(null);
      }
    };

    try {
      video.src = objectUrl;
    } catch {
      finish(null);
    }
  });
}

export interface ActiveUploadJobSummary {
  jobId: string;
  sessionId: string;
  stage: JobStage;
  progressPct: number;
  redName: string;
  blueName: string;
}

export interface UploadCalibratePageProps {
  onOpenSession?: (sessionId: string) => void;
  aiStatusLabel?: string;
  onNavigateSettings?: () => void;
  isActive?: boolean;
  onActiveJobChange?: (summary: ActiveUploadJobSummary | null) => void;
}

type ToolMode = "drag" | "sequentialCorners" | "redPost" | "bluePost";

interface FrameSize {
  width: number;
  height: number;
}

const DEFAULT_FRAME_SIZE: FrameSize = { width: 1600, height: 900 };
const MIN_RING_DIM_M = 2;
const MAX_RING_DIM_M = 12;
const CORNER_LABELS = ["좌상 (TL)", "우상 (TR)", "우하 (BR)", "좌하 (BL)"] as const;

const DEFAULT_CALIBRATION: RingCalibration = {
  corners: [
    { x: 0.15, y: 0.24 },
    { x: 0.85, y: 0.24 },
    { x: 0.92, y: 0.88 },
    { x: 0.08, y: 0.88 },
  ],
  width_m: 5.5,
  height_m: 5.5,
  red_post: { x: 0.15, y: 0.24 },
  blue_post: { x: 0.92, y: 0.88 },
};

function cloneCalibration(c: RingCalibration): RingCalibration {
  return {
    corners: [
      { ...c.corners[0] },
      { ...c.corners[1] },
      { ...c.corners[2] },
      { ...c.corners[3] },
    ],
    width_m: c.width_m,
    height_m: c.height_m,
    red_post: { ...c.red_post },
    blue_post: { ...c.blue_post },
  };
}

function clamp01(val: number): number {
  return Math.round(Math.max(0, Math.min(1, val)) * 10000) / 10000;
}

function validateRingDimensions(
  widthRaw: string,
  heightRaw: string,
): { ok: true; width_m: number; height_m: number } | { ok: false; error: string } {
  const wt = widthRaw.trim();
  const ht = heightRaw.trim();
  if (!wt || !ht) {
    return {
      ok: false,
      error: "링 가로·세로 길이를 모두 입력해 주세요 (2m ~ 12m).",
    };
  }
  const w = Number(wt);
  const h = Number(ht);
  if (!Number.isFinite(w) || !Number.isFinite(h)) {
    return {
      ok: false,
      error: "링 가로·세로 길이는 올바른 숫자여야 합니다.",
    };
  }
  if (
    w < MIN_RING_DIM_M ||
    w > MAX_RING_DIM_M ||
    h < MIN_RING_DIM_M ||
    h > MAX_RING_DIM_M
  ) {
    return {
      ok: false,
      error: `링 가로·세로 길이는 ${MIN_RING_DIM_M}m 이상 ${MAX_RING_DIM_M}m 이하로 입력해 주세요.`,
    };
  }
  return { ok: true, width_m: w, height_m: h };
}

function toNormalizedPoint(
  clientX: number,
  clientY: number,
  svgEl: SVGSVGElement,
  frameSize: FrameSize,
): Point2D {
  const safeX = Number.isFinite(clientX) ? clientX : 0;
  const safeY = Number.isFinite(clientY) ? clientY : 0;

  if (
    typeof svgEl.getScreenCTM === "function" &&
    typeof svgEl.createSVGPoint === "function"
  ) {
    const ctm = svgEl.getScreenCTM();
    if (ctm && ctm.a !== 0 && ctm.d !== 0) {
      try {
        const pt = svgEl.createSVGPoint();
        pt.x = safeX;
        pt.y = safeY;
        const local = pt.matrixTransform(ctm.inverse());
        if (Number.isFinite(local.x) && Number.isFinite(local.y)) {
          return {
            x: clamp01(local.x / frameSize.width),
            y: clamp01(local.y / frameSize.height),
          };
        }
      } catch {
        // Fall back to bounding rect math
      }
    }
  }

  const rect = svgEl.getBoundingClientRect();
  const w = rect.width || frameSize.width;
  const h = rect.height || frameSize.height;
  const xInput = Number.isFinite(clientX) ? clientX : rect.left;
  const yInput = Number.isFinite(clientY) ? clientY : rect.top;
  return {
    x: clamp01((xInput - rect.left) / w),
    y: clamp01((yInput - rect.top) / h),
  };
}

export function UploadCalibratePage({
  onOpenSession,
  aiStatusLabel,
  onNavigateSettings,
  isActive = true,
  onActiveJobChange,
}: UploadCalibratePageProps) {
  const [videoPath, setVideoPath] = useState("");
  const [redName, setRedName] = useState("");
  const [blueName, setBlueName] = useState("");
  const [redProfileId, setRedProfileId] = useState("");
  const [blueProfileId, setBlueProfileId] = useState("");
  const [recordedDate, setRecordedDate] = useState("");
  const [primaryCorner, setPrimaryCorner] = useState<"" | Corner>("");

  const [presets, setPresets] = useState<RingPresetRow[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("");
  const [presetName, setPresetName] = useState("");
  const [calibration, setCalibration] = useState<RingCalibration>(() =>
    cloneCalibration(DEFAULT_CALIBRATION),
  );
  const [widthInput, setWidthInput] = useState(String(DEFAULT_CALIBRATION.width_m));
  const [heightInput, setHeightInput] = useState(String(DEFAULT_CALIBRATION.height_m));
  const [dimError, setDimError] = useState<string | null>(null);
  const [calibrationDirty, setCalibrationDirty] = useState(false);

  const [toolMode, setToolMode] = useState<ToolMode>("drag");
  const [nextCornerIdx, setNextCornerIdx] = useState(0);
  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);
  const [framePreviewUrl, setFramePreviewUrl] = useState<string | null>(null);
  const [frameSize, setFrameSize] = useState<FrameSize>(DEFAULT_FRAME_SIZE);
  const [isDragOver, setIsDragOver] = useState(false);
  const [pendingUploadFile, setPendingUploadFile] = useState<File | null>(null);

  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [registeredSession, setRegisteredSession] = useState<SessionRow | null>(null);
  const [activeJob, setActiveJob] = useState<{
    jobId: string;
    stage: JobStage;
    progressPct?: number;
  } | null>(null);
  const [runtimeStatus, setRuntimeStatus] = useState<RuntimeStatusResponse | null>(null);
  const [autoSetupBusy, setAutoSetupBusy] = useState(false);
  const [autoSetupJobs, setAutoSetupJobs] = useState<Record<string, string>>({});
  const [autoSetupTargets, setAutoSetupTargets] = useState<string[]>([]);
  const [selectedPoseModelId, setSelectedPoseModelId] = useState<string>(() => {
    try {
      return window.localStorage.getItem(POSE_MODEL_STORAGE_KEY) ?? "";
    } catch {
      return "";
    }
  });
  const [autoAnalyzeOnUpload, setAutoAnalyzeOnUpload] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem(AUTO_ANALYZE_STORAGE_KEY) === "1";
    } catch {
      return false;
    }
  });

  const svgRef = useRef<SVGSVGElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const activePreviewUrlRef = useRef<string | null>(null);
  const isMountedRef = useRef(true);
  const registeredSessionRef = useRef<SessionRow | null>(null);
  const activeJobRef = useRef<{ jobId: string; stage: JobStage; progressPct?: number } | null>(null);
  const onActiveJobChangeRef = useRef(onActiveJobChange);
  const prevIsActiveRef = useRef<boolean>(isActive);

  registeredSessionRef.current = registeredSession;
  activeJobRef.current = activeJob;
  onActiveJobChangeRef.current = onActiveJobChange;

  useEffect(() => {
    isMountedRef.current = true;
    let active = true;
    listRingPresets()
      .then((list) => {
        if (!active) return;
        setPresets(list);
      })
      .catch(() => {
        // Non-blocking; presets can still be created
      });
    getRuntimeStatus()
      .then((rt) => {
        if (!active || !rt || !Array.isArray(rt.artifacts)) return;
        setRuntimeStatus(rt);
        setSelectedPoseModelId((prev) => normalizeSelectablePoseModelId(rt, prev));
      })
      .catch(() => {
        // Non-blocking when runtime status endpoint is unavailable
      });
    listJobs({ active_only: true })
      .then(async (jobs) => {
        if (!active || !Array.isArray(jobs)) return;
        const activeAnalyze = jobs.find((j) => j.kind === "analyze");
        if (!activeAnalyze || activeJobRef.current || registeredSessionRef.current) {
          return;
        }
        try {
          const detail = await getSessionDetail(activeAnalyze.session_id);
          if (!active || activeJobRef.current || registeredSessionRef.current) {
            return;
          }
          setRegisteredSession(detail.session);
          setActiveJob({
            jobId: activeAnalyze.job_id,
            stage: activeAnalyze.stage,
            progressPct: activeAnalyze.progress_pct,
          });
          onActiveJobChangeRef.current?.({
            jobId: activeAnalyze.job_id,
            sessionId: detail.session.id,
            stage: activeAnalyze.stage,
            progressPct: activeAnalyze.progress_pct,
            redName: detail.session.red_display_name,
            blueName: detail.session.blue_display_name,
          });
        } catch {
          // Non-blocking if session was deleted or mock lacks detail endpoint
        }
      })
      .catch(() => {
        // Non-blocking when jobs endpoint is unavailable
      });
    return () => {
      active = false;
      isMountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    const wasActive = prevIsActiveRef.current;
    prevIsActiveRef.current = isActive;
    if (!isActive || wasActive) return;

    let active = true;
    let storedPose = "";
    try {
      storedPose = window.localStorage.getItem(POSE_MODEL_STORAGE_KEY) ?? "";
    } catch {
      storedPose = "";
    }
    listRingPresets()
      .then((list) => {
        if (!active) return;
        setPresets(list);
      })
      .catch(() => {
        // Non-blocking refresh
      });
    getRuntimeStatus()
      .then((rt) => {
        if (!active || !rt || !Array.isArray(rt.artifacts)) return;
        setRuntimeStatus(rt);
        setSelectedPoseModelId(normalizeSelectablePoseModelId(rt, storedPose));
      })
      .catch(() => {
        // Non-blocking refresh
      });
    return () => {
      active = false;
    };
  }, [isActive]);

  useEffect(() => {
    activePreviewUrlRef.current = framePreviewUrl;
    return () => {
      if (framePreviewUrl && typeof URL.revokeObjectURL === "function") {
        URL.revokeObjectURL(framePreviewUrl);
      }
    };
  }, [framePreviewUrl]);

  const resolveValidatedCalibration = (): RingCalibration | null => {
    const dimResult = validateRingDimensions(widthInput, heightInput);
    if (!dimResult.ok) {
      setDimError(dimResult.error);
      setError(dimResult.error);
      return null;
    }
    setDimError(null);
    return {
      ...cloneCalibration(calibration),
      width_m: dimResult.width_m,
      height_m: dimResult.height_m,
    };
  };

  const runAnalyzeRef = useRef<(session: SessionRow) => Promise<void>>(async () => {});

  const handleNativePick = async () => {
    setError(null);
    setNotice(null);
    try {
      const res = await pickVideoDialog();
      if (!res.cancelled && res.video_path) {
        setVideoPath(res.video_path);
        const shouldApplyCalibration = calibrationDirty || Boolean(selectedPresetId);
        const validCalib = shouldApplyCalibration ? resolveValidatedCalibration() : undefined;
        if (shouldApplyCalibration && !validCalib) {
          setNotice(`선택된 파일: ${res.video_path}`);
          return;
        }
        setBusy(true);
        try {
          const session = await createSession({
            video_path: res.video_path,
            red_display_name: redName.trim() || undefined,
            blue_display_name: blueName.trim() || undefined,
            red_profile_id: redProfileId.trim() || undefined,
            blue_profile_id: blueProfileId.trim() || undefined,
            primary_corner: primaryCorner || undefined,
            ring_preset_id: selectedPresetId || undefined,
            calibration: validCalib ?? undefined,
            recorded_date: recordedDate.trim() || undefined,
          });
          setRegisteredSession(session);
          setActiveJob(null);
          if (autoAnalyzeOnUpload) {
            setNotice(
              `세션 등록 완료: ${session.red_display_name} vs ${session.blue_display_name} — 자동 분석을 시작합니다…`,
            );
            await runAnalyzeRef.current(session);
          } else {
            setNotice(
              `세션 등록 완료: ${session.red_display_name} vs ${session.blue_display_name} — '분석 시작'을 눌러 바로 분석하세요.`,
            );
          }
        } catch (regErr) {
          if (regErr instanceof ApiClientError) {
            setError(`자동 세션 등록 실패 (${regErr.code}): ${regErr.message}`);
          } else {
            setError("자동 세션 등록 중 오류가 발생했습니다. '경로로 세션 등록' 버튼을 눌러 다시 시도해 주세요.");
          }
          setNotice(`선택된 파일: ${res.video_path}`);
        } finally {
          setBusy(false);
        }
      }
    } catch (err) {
      if (
        err instanceof ApiClientError &&
        (err.status === 501 || err.code === "NATIVE_DIALOG_UNSUPPORTED")
      ) {
        setNotice(
          "Windows 환경에서만 네이티브 파일 선택창을 지원합니다. 영상 파일 선택 버튼 또는 드래그&드롭 업로드를 이용해 주세요.",
        );
      } else if (err instanceof ApiClientError) {
        setError(`파일 선택 실패 (${err.code}): ${err.message}`);
      } else {
        setError("네이티브 파일 선택창을 열 수 없습니다.");
      }
    }
  };

  const performUpload = async (file: File, presetIdOverride?: string) => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const session = await uploadSessionVideo({
        file,
        red_display_name: redName.trim() || undefined,
        blue_display_name: blueName.trim() || undefined,
        red_profile_id: redProfileId.trim() || undefined,
        blue_profile_id: blueProfileId.trim() || undefined,
        ring_preset_id:
          presetIdOverride !== undefined
            ? presetIdOverride || undefined
            : selectedPresetId || undefined,
        recorded_date: recordedDate.trim() || undefined,
        primary_corner: primaryCorner || undefined,
      });
      setRegisteredSession(session);
      setActiveJob(null);
      setPendingUploadFile(null);
      if (!activePreviewUrlRef.current) {
        void extractVideoFirstFrameUrl(file).then((previewUrl) => {
          if (
            previewUrl &&
            isMountedRef.current &&
            !activePreviewUrlRef.current
          ) {
            activePreviewUrlRef.current = previewUrl;
            setFramePreviewUrl(previewUrl);
          }
        });
      }
      if (autoAnalyzeOnUpload) {
        setNotice(`업로드 완료: ${file.name} — 자동 분석을 시작합니다…`);
        await runAnalyzeRef.current(session);
      } else {
        setNotice(`업로드 완료: ${file.name}`);
      }
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(`업로드 실패 (${err.code}): ${err.message}`);
      } else {
        setError("영상 업로드 중 오류가 발생했습니다.");
      }
    } finally {
      setBusy(false);
    }
  };

  const handleUploadFile = async (
    file: File,
    options?: { ignoreDirty?: boolean },
  ) => {
    if (calibrationDirty && !options?.ignoreDirty) {
      setPendingUploadFile(file);
      setError(null);
      setNotice(
        "저장되지 않은 링 캘리브레이션 변경사항이 있습니다. 아래 안내에서 프리셋으로 저장 후 업로드하거나 변경사항을 무시하고 업로드를 진행해 주세요.",
      );
      return;
    }
    await performUpload(file);
  };

  const handleSavePresetAndUpload = async () => {
    if (!pendingUploadFile) return;
    const validCalib = resolveValidatedCalibration();
    if (!validCalib) return;

    const trimmedName = presetName.trim();
    if (!trimmedName) {
      setError("저장할 프리셋 이름을 입력해 주세요.");
      return;
    }

    setBusy(true);
    setError(null);
    try {
      const saved = selectedPresetId
        ? await patchRingPresetById(selectedPresetId, {
            name: trimmedName,
            calibration: validCalib,
          })
        : await createRingPreset({
            name: trimmedName,
            calibration: validCalib,
          });
      setPresets((prev) => {
        const exists = prev.some((p) => p.id === saved.id);
        return exists
          ? prev.map((p) => (p.id === saved.id ? saved : p))
          : [...prev, saved];
      });
      setSelectedPresetId(saved.id);
      setPresetName(saved.name);
      setCalibration(cloneCalibration(saved.calibration));
      setWidthInput(String(saved.calibration.width_m));
      setHeightInput(String(saved.calibration.height_m));
      setCalibrationDirty(false);
      await performUpload(pendingUploadFile, saved.id);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(`프리셋 저장 실패 (${err.code}): ${err.message}`);
      } else {
        setError("프리셋 저장 중 오류가 발생했습니다.");
      }
      setBusy(false);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      void handleUploadFile(file);
    }
  };

  const handleFileInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      void handleUploadFile(file);
    }
    e.target.value = "";
  };

  const handleRegisterPath = async () => {
    const trimmedPath = videoPath.trim();
    if (!trimmedPath) {
      setError("영상 파일 경로를 입력하거나 업로드해 주세요.");
      return;
    }
    const shouldApplyCalibration = calibrationDirty || Boolean(selectedPresetId);
    const dimsModified =
      widthInput.trim() !== String(DEFAULT_CALIBRATION.width_m) ||
      heightInput.trim() !== String(DEFAULT_CALIBRATION.height_m);
    const needsCalibrationValidation = shouldApplyCalibration || dimsModified;
    const validCalib = needsCalibrationValidation ? resolveValidatedCalibration() : undefined;
    if (needsCalibrationValidation && !validCalib) return;

    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const session = await createSession({
        video_path: trimmedPath,
        red_display_name: redName.trim() || undefined,
        blue_display_name: blueName.trim() || undefined,
        red_profile_id: redProfileId.trim() || undefined,
        blue_profile_id: blueProfileId.trim() || undefined,
        primary_corner: primaryCorner || undefined,
        ring_preset_id: selectedPresetId || undefined,
        calibration: validCalib ?? undefined,
        recorded_date: recordedDate.trim() || undefined,
      });
      setRegisteredSession(session);
      setActiveJob(null);
      setNotice(
        `세션 등록 완료: ${session.red_display_name} vs ${session.blue_display_name}`,
      );
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(`세션 등록 실패 (${err.code}): ${err.message}`);
      } else {
        setError("세션 등록 중 오류가 발생했습니다.");
      }
    } finally {
      setBusy(false);
    }
  };

  const startAnalyzeNow = async (sessionId: string, modelIdOverride?: string) => {
    const modelId = modelIdOverride ?? selectedPoseModelId;
    setBusy(true);
    setError(null);
    try {
      const res = modelId
        ? await analyzeSession(sessionId, {
            pose_model_id: modelId,
          })
        : await analyzeSession(sessionId);
      setActiveJob({ jobId: res.job_id, stage: res.stage, progressPct: 0 });
      const activeSession =
        registeredSessionRef.current?.id === sessionId
          ? registeredSessionRef.current
          : null;
      onActiveJobChangeRef.current?.({
        jobId: res.job_id,
        sessionId,
        stage: res.stage,
        progressPct: 0,
        redName: activeSession?.red_display_name ?? DEFAULT_RED_NAME,
        blueName: activeSession?.blue_display_name ?? DEFAULT_BLUE_NAME,
      });
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(`분석 시작 실패 (${err.code}): ${err.message}`);
      } else {
        setError("분석 작업을 시작하지 못했습니다.");
      }
    } finally {
      setBusy(false);
    }
  };

  const installEssentials = async (
    artifactIds: string[],
    opts?: { thenAnalyzeSessionId?: string; poseModelId?: string },
  ) => {
    const targets = Array.from(new Set(artifactIds));
    if (targets.length === 0) return;
    setAutoSetupTargets(targets);
    setAutoSetupBusy(true);
    setError(null);
    setNotice(
      opts?.thenAnalyzeSessionId
        ? "분석에 필요한 필수 구성을 자동 다운로드·설치 중입니다… 완료되면 분석이 자동으로 시작됩니다."
        : "필수 분석 구성을 자동 다운로드·설치 중입니다…",
    );

    try {
      for (const id of targets) {
        try {
          const res = await downloadRuntimeArtifact(id);
          if (!isMountedRef.current) return;
          setAutoSetupJobs((prev) => ({ ...prev, [id]: res.job_id }));
        } catch (err) {
          if (
            err instanceof ApiClientError &&
            (err.status === 409 || err.code === "DOWNLOAD_IN_PROGRESS")
          ) {
            continue;
          }
          throw err;
        }
      }

      const maxPolls = 900;
      for (let i = 0; i < maxPolls; i++) {
        if (!isMountedRef.current) return;
        const rt = await getRuntimeStatus();
        if (!isMountedRef.current) return;
        if (rt && Array.isArray(rt.artifacts)) {
          setRuntimeStatus(rt);
          const failedArt = targets
            .map((id) => rt.artifacts.find((a) => a.id === id))
            .find((a) => a && (a.state === "error" || a.state === "quarantined"));
          if (failedArt) {
            setError(
              `자동 설치 실패 (${getArtifactFriendlyLabel(failedArt.id)}): ${failedArt.last_error ?? failedArt.state}`,
            );
            setNotice(null);
            return;
          }
          const activeFromServer: Record<string, string> = {};
          for (const id of targets) {
            const found = rt.artifacts.find((a) => a.id === id);
            if (found?.active_job_id) {
              activeFromServer[id] = found.active_job_id;
            }
          }
          if (Object.keys(activeFromServer).length > 0) {
            setAutoSetupJobs((prev) => ({ ...activeFromServer, ...prev }));
          }
          const allInstalled = targets.every((id) =>
            rt.artifacts.some((a) => a.id === id && a.installed),
          );
          if (allInstalled) {
            setNotice("필수 구성 자동 설치가 완료되었습니다.");
            setAutoSetupTargets([]);
            if (opts?.thenAnalyzeSessionId) {
              await startAnalyzeNow(opts.thenAnalyzeSessionId, opts.poseModelId);
            }
            return;
          }
        }
        await new Promise((resolve) => window.setTimeout(resolve, 800));
      }
      setError("자동 설치 대기 시간이 초과되었습니다. 'AI·런타임 설정'에서 진행 상태를 확인해 주세요.");
    } catch (err) {
      if (isMountedRef.current) {
        setError(
          err instanceof ApiClientError
            ? `자동 설치 실패 (${err.code}): ${err.message}`
            : "필수 구성 자동 설치 중 오류가 발생했습니다.",
        );
        setNotice(null);
      }
    } finally {
      if (isMountedRef.current) {
        setAutoSetupBusy(false);
      }
    }
  };

  const runAnalyzeForSession = async (session: SessionRow) => {
    let effectiveRt = runtimeStatus;
    if (!effectiveRt) {
      const fresh = await getRuntimeStatus().catch(() => null);
      if (fresh && Array.isArray(fresh.artifacts)) {
        effectiveRt = fresh;
        setRuntimeStatus(fresh);
      }
    }
    const effectiveModelId = normalizeSelectablePoseModelId(
      effectiveRt,
      selectedPoseModelId,
    );
    if (effectiveModelId !== selectedPoseModelId) {
      setSelectedPoseModelId(effectiveModelId);
    }
    const missing = getMissingEssentialArtifactIds(effectiveRt, effectiveModelId);
    if (missing.length > 0) {
      await installEssentials(missing, {
        thenAnalyzeSessionId: session.id,
        poseModelId: effectiveModelId,
      });
      return;
    }
    await startAnalyzeNow(session.id, effectiveModelId);
  };
  runAnalyzeRef.current = runAnalyzeForSession;

  const handleAnalyze = async () => {
    if (!registeredSession) return;
    await runAnalyzeForSession(registeredSession);
  };

  const handleSelectPreset = (presetId: string) => {
    setSelectedPresetId(presetId);
    const found = presets.find((p) => p.id === presetId);
    if (found) {
      setPresetName(found.name);
      setCalibration(cloneCalibration(found.calibration));
      setWidthInput(String(found.calibration.width_m));
      setHeightInput(String(found.calibration.height_m));
      setDimError(null);
      setCalibrationDirty(false);
      setNotice(`프리셋 적용: ${found.name}`);
    }
  };

  const handleSaveNewPreset = async () => {
    const validCalib = resolveValidatedCalibration();
    if (!validCalib) return;

    const trimmedName = presetName.trim();
    if (!trimmedName) {
      setError("저장할 프리셋 이름을 입력해 주세요.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const saved = await createRingPreset({
        name: trimmedName,
        calibration: validCalib,
      });
      setPresets((prev) => [...prev.filter((p) => p.id !== saved.id), saved]);
      setSelectedPresetId(saved.id);
      setPresetName(saved.name);
      setCalibration(cloneCalibration(saved.calibration));
      setWidthInput(String(saved.calibration.width_m));
      setHeightInput(String(saved.calibration.height_m));
      setCalibrationDirty(false);
      setNotice(`새 프리셋 '${saved.name}' 저장 완료`);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(`프리셋 저장 실패 (${err.code}): ${err.message}`);
      } else {
        setError("프리셋 저장 중 오류가 발생했습니다.");
      }
    } finally {
      setBusy(false);
    }
  };

  const handleUpdatePreset = async () => {
    if (!selectedPresetId) {
      setError("수정할 프리셋을 먼저 선택해 주세요.");
      return;
    }
    const validCalib = resolveValidatedCalibration();
    if (!validCalib) return;

    setBusy(true);
    setError(null);
    try {
      const updated = await patchRingPresetById(selectedPresetId, {
        name: presetName.trim() || undefined,
        calibration: validCalib,
      });
      setPresets((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));
      setPresetName(updated.name);
      setCalibration(cloneCalibration(updated.calibration));
      setWidthInput(String(updated.calibration.width_m));
      setHeightInput(String(updated.calibration.height_m));
      setCalibrationDirty(false);
      setNotice(`프리셋 '${updated.name}' 수정 완료`);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(`프리셋 수정 실패 (${err.code}): ${err.message}`);
      } else {
        setError("프리셋 수정 중 오류가 발생했습니다.");
      }
    } finally {
      setBusy(false);
    }
  };

  const handleFrameImageChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const nextUrl = URL.createObjectURL(file);
    activePreviewUrlRef.current = nextUrl;
    setFramePreviewUrl(nextUrl);

    const probeImg = new Image();
    probeImg.onload = () => {
      if (
        activePreviewUrlRef.current === nextUrl &&
        probeImg.naturalWidth > 0 &&
        probeImg.naturalHeight > 0
      ) {
        setFrameSize({
          width: probeImg.naturalWidth,
          height: probeImg.naturalHeight,
        });
      }
    };
    probeImg.src = nextUrl;
    e.target.value = "";
  };

  const handleSvgImageLoad = (e: React.SyntheticEvent<SVGImageElement>) => {
    const target = e.currentTarget as SVGImageElement & {
      naturalWidth?: number;
      naturalHeight?: number;
    };
    if (
      target.naturalWidth &&
      target.naturalHeight &&
      target.naturalWidth > 0 &&
      target.naturalHeight > 0
    ) {
      setFrameSize({ width: target.naturalWidth, height: target.naturalHeight });
    }
  };

  const updateCorner = (idx: number, pt: Point2D) => {
    setCalibration((prev) => {
      const next: [Point2D, Point2D, Point2D, Point2D] = [
        { ...prev.corners[0] },
        { ...prev.corners[1] },
        { ...prev.corners[2] },
        { ...prev.corners[3] },
      ];
      next[idx] = pt;
      return { ...prev, corners: next };
    });
    setCalibrationDirty(true);
  };

  const handleCornerPointerDown = (
    idx: number,
    e: PointerEvent<SVGCircleElement>,
  ) => {
    e.stopPropagation();
    setToolMode("drag");
    setDraggingIdx(idx);
    try {
      if (typeof e.currentTarget.setPointerCapture === "function") {
        e.currentTarget.setPointerCapture(e.pointerId);
      }
    } catch {
      // Ignore environments without pointer capture support (e.g., jsdom)
    }
  };

  const handleSvgPointerMove = (e: PointerEvent<SVGSVGElement>) => {
    if (draggingIdx === null || !svgRef.current) return;
    updateCorner(
      draggingIdx,
      toNormalizedPoint(e.clientX, e.clientY, svgRef.current, frameSize),
    );
  };

  const handleSvgPointerUp = () => {
    setDraggingIdx(null);
  };

  const handleSvgClick = (e: MouseEvent<SVGSVGElement>) => {
    if (!svgRef.current || draggingIdx !== null) return;
    const pt = toNormalizedPoint(e.clientX, e.clientY, svgRef.current, frameSize);
    if (toolMode === "redPost") {
      setCalibration((prev) => ({ ...prev, red_post: pt }));
      setCalibrationDirty(true);
      setToolMode("drag");
    } else if (toolMode === "bluePost") {
      setCalibration((prev) => ({ ...prev, blue_post: pt }));
      setCalibrationDirty(true);
      setToolMode("drag");
    } else if (toolMode === "sequentialCorners") {
      updateCorner(nextCornerIdx, pt);
      if (nextCornerIdx >= 3) {
        setNextCornerIdx(0);
        setToolMode("drag");
      } else {
        setNextCornerIdx((prev) => prev + 1);
      }
    }
  };

  const svgW = frameSize.width;
  const svgH = frameSize.height;
  const unitScale = Math.max(svgW, svgH) / 1000;
  const polygonPoints = calibration.corners
    .map((p) => `${p.x * svgW},${p.y * svgH}`)
    .join(" ");

  const missingEssentialIds = getMissingEssentialArtifactIds(
    runtimeStatus,
    selectedPoseModelId,
  );
  const setupCardIds = autoSetupBusy && autoSetupTargets.length > 0
    ? autoSetupTargets
    : missingEssentialIds;

  const effectiveDefaultPoseId = getEffectiveDefaultPoseModelId(runtimeStatus);
  const activePresetName = selectedPresetId
    ? presets.find((p) => p.id === selectedPresetId)?.name ?? ""
    : "";

  return (
    <div className="page-container">
      <div className="upload-simple-shell">
        <header className="page-header" style={{ marginBottom: "0.25rem" }}>
          <div>
            <h1 className="page-title">영상 업로드 &amp; 분석</h1>
            <p className="page-subtitle">
              영상을 끌어다 놓거나 선택한 뒤 &lsquo;분석 시작&rsquo;만 누르면 바로 분석합니다.
            </p>
          </div>
        </header>

        {notice ? <div className="notice-banner">{notice}</div> : null}
        {error ? <div className="error-banner">{error}</div> : null}

        {setupCardIds.length > 0 ? (
          <section
            className="panel-card"
            aria-label="필수 분석 구성 자동 준비"
            data-testid="auto-setup-card"
            style={{ borderColor: "var(--blue-border)" }}
          >
            <div className="settings-card-head">
              <div>
                <h2 className="panel-title" style={{ marginBottom: "0.2rem" }}>
                  필수 분석 구성 자동 준비
                </h2>
                <p className="muted-text" style={{ margin: 0 }}>
                  수동 설치가 필요 없습니다. 아래 버튼을 누르거나 곧바로 &lsquo;분석 시작&rsquo;을 누르면
                  누락된 구성을 SHA-256 검증과 함께 자동 다운로드·설치합니다.
                </p>
              </div>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                data-testid="auto-setup-essentials-btn"
                disabled={autoSetupBusy}
                onClick={() => void installEssentials(missingEssentialIds)}
              >
                {autoSetupBusy ? "자동 설치 중…" : "필수 구성 원클릭 자동 설치"}
              </button>
            </div>
            <div style={{ display: "grid", gap: "0.5rem", marginTop: "0.75rem" }}>
              {setupCardIds.map((id) => {
                const art = runtimeStatus?.artifacts.find((a) => a.id === id);
                const jobId = autoSetupJobs[id] ?? art?.active_job_id ?? null;
                return (
                  <div
                    key={id}
                    style={{
                      padding: "0.55rem 0.75rem",
                      borderRadius: "8px",
                      background: "var(--bg-sunken)",
                      border: "1px solid var(--border)",
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: "0.5rem",
                        flexWrap: "wrap",
                      }}
                    >
                      <span>
                        <strong>{getArtifactFriendlyLabel(id)}</strong>{" "}
                        <code className="muted-text">{id}</code>
                      </span>
                      <span className="muted-text">
                        {art?.installed
                          ? "설치 완료"
                          : art && art.size_bytes > 0
                            ? formatBytes(art.size_bytes)
                            : "대기 중"}
                      </span>
                    </div>
                    {jobId ? (
                      <div style={{ marginTop: "0.4rem" }}>
                        <JobProgressBar
                          jobId={jobId}
                          allowCancel={false}
                          variant="download"
                        />
                      </div>
                    ) : null}
                  </div>
                );
              })}
            </div>
          </section>
        ) : runtimeStatus ? (
          <section
            className="panel-card"
            data-testid="upload-ready-strip"
            aria-label="분석 준비 완료 상태"
            style={{ padding: "0.75rem 1rem" }}
          >
            <div className="settings-card-head">
              <div style={{ display: "flex", alignItems: "center", gap: "0.65rem", flexWrap: "wrap" }}>
                <span className="mission-pill pill-achieved">분석 준비 완료</span>
                <span className="muted-text">
                  포즈 모델:{" "}
                  <strong>
                    {selectedPoseModelId || `자동 선택 (${effectiveDefaultPoseId})`}
                  </strong>
                  {aiStatusLabel ? (
                    <>
                      {" · "}AI 코치: <strong>{aiStatusLabel}</strong>
                    </>
                  ) : null}
                </span>
              </div>
              {onNavigateSettings ? (
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={onNavigateSettings}
                >
                  설정 변경
                </button>
              ) : null}
            </div>
          </section>
        ) : null}

        <section className="panel-card upload-hero-card" aria-label="영상 업로드 및 분석">
          <div
            data-testid="upload-dropzone"
            className={`dropzone upload-dropzone-hero ${isDragOver ? "is-dragover" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragOver(true);
            }}
            onDragLeave={() => setIsDragOver(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
          >
            <span className="upload-hero-icon" aria-hidden="true">
              <svg
                width="26"
                height="26"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                <polyline points="17 8 12 3 7 8" />
                <line x1="12" y1="3" x2="12" y2="15" />
              </svg>
            </span>
            <strong>스파링 영상을 여기에 끌어다 놓거나 클릭하세요</strong>
            <span className="muted-text">
              MP4, MOV, MKV, AVI, WebM · 링 보정·선수 입력 없이 바로 분석 가능
            </span>
            {calibrationDirty ? (
              <span className="dropzone-hint">
                수정된 링 좌표가 아직 저장되지 않았습니다. 업로드 시 프리셋 저장 확인 안내가 표시됩니다.
              </span>
            ) : null}
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept="video/*"
            className="sr-only"
            onChange={handleFileInputChange}
          />

          <div className="upload-hero-actions">
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => fileInputRef.current?.click()}
              disabled={busy}
            >
              영상 파일 선택
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleNativePick}
              disabled={busy}
              title="Windows에서 대용량 원본 복사 없이 바로 열기"
            >
              네이티브 파일 선택
            </button>
            <label className="upload-auto-toggle">
              <input
                type="checkbox"
                data-testid="auto-analyze-toggle"
                checked={autoAnalyzeOnUpload}
                onChange={(e) => {
                  const next = e.target.checked;
                  setAutoAnalyzeOnUpload(next);
                  try {
                    if (next) {
                      window.localStorage.setItem(AUTO_ANALYZE_STORAGE_KEY, "1");
                    } else {
                      window.localStorage.removeItem(AUTO_ANALYZE_STORAGE_KEY);
                    }
                  } catch {
                    // Ignore storage failures
                  }
                }}
              />
              <span>파일 선택 시 바로 분석 시작</span>
            </label>
          </div>

          {pendingUploadFile ? (
            <div
              className="dirty-upload-guard"
              role="alert"
              data-testid="dirty-upload-guard"
            >
              <strong>
                미저장 링 캘리브레이션 감지 ({pendingUploadFile.name})
              </strong>
              <p className="muted-text">
                멀티파트 업로드는 저장된 프리셋 ID(<code>ring_preset_id</code>)만 전달합니다.
                변경된 4코너·기둥 좌표를 보존하려면 먼저 프리셋으로 저장하세요.
              </p>
              <div className="field-group">
                <label htmlFor="guard-preset-name">저장할 프리셋 이름</label>
                <input
                  id="guard-preset-name"
                  type="text"
                  value={presetName}
                  onChange={(e) => setPresetName(e.target.value)}
                  placeholder="예: B관 스파링링"
                />
              </div>
              <div className="form-row-inline">
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={handleSavePresetAndUpload}
                  disabled={busy}
                >
                  프리셋으로 먼저 저장 후 업로드
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => void handleUploadFile(pendingUploadFile, { ignoreDirty: true })}
                  disabled={busy}
                >
                  현재 프리셋 무시하고 업로드
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => setPendingUploadFile(null)}
                  disabled={busy}
                >
                  취소
                </button>
              </div>
            </div>
          ) : null}

          {registeredSession ? (
            <div className="registered-card registered-card-hero" aria-label="등록된 세션 정보">
              <div className="registered-header">
                <div className="registered-matchup">
                  <span className="corner-pill pill-red">
                    {registeredSession.red_display_name}
                  </span>
                  <span className="muted-text">vs</span>
                  <span className="corner-pill pill-blue">
                    {registeredSession.blue_display_name}
                  </span>
                </div>
                <span className="status-badge status-registered">
                  {DATE_SOURCE_LABELS[registeredSession.date_source]}
                </span>
              </div>

              <dl className="meta-dl">
                <div>
                  <dt>촬영일</dt>
                  <dd>{registeredSession.recorded_date}</dd>
                </div>
                <div>
                  <dt>길이</dt>
                  <dd>{formatDurationMs(registeredSession.duration_ms)}</dd>
                </div>
                <div>
                  <dt>해상도</dt>
                  <dd>
                    {registeredSession.width > 0 && registeredSession.height > 0
                      ? `${registeredSession.width}×${registeredSession.height}`
                      : "자동 감지 대기"}
                  </dd>
                </div>
              </dl>

              <div className="pose-model-box">
                <div className="field-group">
                  <label htmlFor="pose-model-select">포즈 추정 모델</label>
                  <select
                    id="pose-model-select"
                    value={selectedPoseModelId}
                    onChange={(e) => {
                      const next = e.target.value;
                      setSelectedPoseModelId(next);
                      try {
                        if (next) {
                          window.localStorage.setItem(POSE_MODEL_STORAGE_KEY, next);
                        } else {
                          window.localStorage.removeItem(POSE_MODEL_STORAGE_KEY);
                        }
                      } catch {
                        // Ignore storage failures
                      }
                    }}
                  >
                    {POSE_MODEL_OPTIONS.map((opt) => {
                      const selectable = isPoseModelSelectable(runtimeStatus, opt.id);
                      const installed = opt.id
                        ? Boolean(
                            runtimeStatus?.artifacts.some(
                              (a) => a.id === opt.id && a.installed,
                            ),
                          )
                        : false;
                      return (
                        <option
                          key={opt.id || "default"}
                          value={opt.id}
                          disabled={!selectable}
                        >
                          {opt.label}
                          {installed ? " (설치됨)" : !selectable ? " (수동 배치 필요)" : ""}
                        </option>
                      );
                    })}
                  </select>
                </div>
                {selectedPoseModelId === "rtmpose-m" ? (
                  <p className="pose-model-hint">
                    동반 사람 검출 모델(<code>yolox-s-person.onnx</code> 또는{" "}
                    <code>rtmdet-m-person.onnx</code>)이 함께 사용되며, 미설치 시 분석 시작과 함께 자동 설치됩니다.
                  </p>
                ) : null}
              </div>

              <div className="registered-actions">
                <button
                  type="button"
                  className="btn btn-primary btn-lg"
                  onClick={handleAnalyze}
                  disabled={busy || autoSetupBusy}
                >
                  {autoSetupBusy ? "필수 구성 설치 후 자동 분석…" : "분석 시작"}
                </button>
                {onOpenSession ? (
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => onOpenSession(registeredSession.id)}
                  >
                    세션 화면 이동
                  </button>
                ) : null}
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={busy || autoSetupBusy}
                >
                  다른 영상 선택
                </button>
              </div>
            </div>
          ) : null}

          {activeJob && registeredSession ? (
            <JobProgressBar
              jobId={activeJob.jobId}
              sessionId={registeredSession.id}
              initialStage={activeJob.stage}
              initialProgressPct={activeJob.progressPct}
              onProgress={(event: JobEvent) => {
                onActiveJobChangeRef.current?.({
                  jobId: event.job_id,
                  sessionId: event.session_id || registeredSession.id,
                  stage: event.stage,
                  progressPct: event.progress_pct,
                  redName: registeredSession.red_display_name,
                  blueName: registeredSession.blue_display_name,
                });
              }}
              onOpenSession={onOpenSession}
            />
          ) : null}
        </section>

        <details
          className="optional-details upload-drawer"
          data-testid="upload-options-drawer"
        >
          <summary>선택 설정 · 선수 이름 · 촬영일 · 경로 직접 입력</summary>
          <div className="field-grid">
            <div className="field-group">
              <label htmlFor="red-name-input" className="label-red">
                홍코너 이름
              </label>
              <input
                id="red-name-input"
                type="text"
                value={redName}
                onChange={(e) => setRedName(e.target.value)}
                placeholder={`${DEFAULT_RED_NAME} (미입력 기본값)`}
              />
            </div>

            <div className="field-group">
              <label htmlFor="blue-name-input" className="label-blue">
                청코너 이름
              </label>
              <input
                id="blue-name-input"
                type="text"
                value={blueName}
                onChange={(e) => setBlueName(e.target.value)}
                placeholder={`${DEFAULT_BLUE_NAME} (미입력 기본값)`}
              />
            </div>

            <div className="field-group">
              <label htmlFor="recorded-date-input">촬영일 (선택)</label>
              <input
                id="recorded-date-input"
                type="date"
                value={recordedDate}
                onChange={(e) => setRecordedDate(e.target.value)}
              />
              <span className="field-hint">
                비워두면 메타데이터·파일명·수정 시각 순으로 자동 추출
              </span>
            </div>

            <div className="field-group">
              <label htmlFor="primary-corner-select">주요 분석 코너</label>
              <select
                id="primary-corner-select"
                value={primaryCorner}
                onChange={(e) => setPrimaryCorner(e.target.value as "" | Corner)}
              >
                <option value="">균형 분석 (미지정)</option>
                <option value="Red">홍코너 중심</option>
                <option value="Blue">청코너 중심</option>
              </select>
            </div>

            <div className="field-group">
              <label htmlFor="red-profile-input">홍코너 프로필 ID</label>
              <input
                id="red-profile-input"
                type="text"
                value={redProfileId}
                onChange={(e) => setRedProfileId(e.target.value)}
                placeholder="선택 입력 (미션 자동 채점용)"
              />
            </div>

            <div className="field-group">
              <label htmlFor="blue-profile-input">청코너 프로필 ID</label>
              <input
                id="blue-profile-input"
                type="text"
                value={blueProfileId}
                onChange={(e) => setBlueProfileId(e.target.value)}
                placeholder="선택 입력 (미션 자동 채점용)"
              />
            </div>

            <div className="field-group field-full">
              <label htmlFor="video-path-input">영상 파일 경로</label>
              <input
                id="video-path-input"
                type="text"
                value={videoPath}
                onChange={(e) => setVideoPath(e.target.value)}
                placeholder="예: D:\Sparring\2026-12-28_sparring.mp4"
              />
            </div>
          </div>

          <div className="panel-footer-actions">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={handleRegisterPath}
              disabled={busy}
            >
              경로로 세션 등록
            </button>
          </div>
        </details>

        <details
          className="optional-details upload-drawer"
          data-testid="ring-calibration-drawer"
        >
          <summary>
            선택 설정 · 링 4코너 보정 &amp; 프리셋
            {activePresetName
              ? ` (적용: ${activePresetName})`
              : presets.length > 0
                ? ` (프리셋 ${presets.length}개)`
                : ""}
          </summary>

          <div aria-label="링 캘리브레이션">
            <div className="preset-bar">
              <div className="field-group">
                <label htmlFor="preset-select">링 프리셋 불러오기</label>
                <select
                  id="preset-select"
                  value={selectedPresetId}
                  onChange={(e) => handleSelectPreset(e.target.value)}
                >
                  <option value="">프리셋 선택…</option>
                  {presets.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field-group">
                <label htmlFor="preset-name-input">프리셋 이름</label>
                <input
                  id="preset-name-input"
                  type="text"
                  value={presetName}
                  onChange={(e) => setPresetName(e.target.value)}
                  placeholder="예: A관 중앙링"
                />
              </div>
            </div>

            <div className="form-row-inline">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleSaveNewPreset}
                disabled={busy}
              >
                새 프리셋 저장
              </button>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={handleUpdatePreset}
                disabled={busy || !selectedPresetId}
              >
                선택 프리셋 업데이트
              </button>
              <label className="btn btn-ghost btn-sm file-btn-label">
                대표 프레임 이미지 불러오기
                <input
                  type="file"
                  accept="image/*"
                  className="sr-only"
                  onChange={handleFrameImageChange}
                />
              </label>
            </div>

            <div className="tool-toggle-bar" role="group" aria-label="캘리브레이션 도구">
              <button
                type="button"
                className={`tool-btn ${toolMode === "drag" ? "is-active" : ""}`}
                onClick={() => setToolMode("drag")}
              >
                꼭짓점 드래그
              </button>
              <button
                type="button"
                className={`tool-btn ${toolMode === "sequentialCorners" ? "is-active" : ""}`}
                onClick={() => {
                  setNextCornerIdx(0);
                  setToolMode("sequentialCorners");
                }}
              >
                4코너 순차 클릭
              </button>
              <button
                type="button"
                className={`tool-btn tool-red ${toolMode === "redPost" ? "is-active" : ""}`}
                onClick={() => setToolMode("redPost")}
              >
                홍 기둥 지정
              </button>
              <button
                type="button"
                className={`tool-btn tool-blue ${toolMode === "bluePost" ? "is-active" : ""}`}
                onClick={() => setToolMode("bluePost")}
              >
                청 기둥 지정
              </button>
            </div>

            <p className="field-hint">
              {toolMode === "redPost"
                ? "화면 위 홍코너 기둥 위치를 클릭하세요."
                : toolMode === "bluePost"
                  ? "화면 위 청코너 기둥 위치를 클릭하세요."
                  : toolMode === "sequentialCorners"
                    ? `순서대로 링 바닥 코너를 클릭하세요 (다음: ${CORNER_LABELS[nextCornerIdx]}).`
                    : "4개의 꼭짓점을 드래그하여 원근 보정 영역을 미세 조정하세요."}
            </p>

            <div className="calibration-stage">
              <svg
                ref={svgRef}
                data-testid="ring-calibration-svg"
                className={`calibration-svg mode-${toolMode}`}
                viewBox={`0 0 ${svgW} ${svgH}`}
                preserveAspectRatio="xMidYMid meet"
                style={{
                  aspectRatio: `${svgW} / ${svgH}`,
                  width: "100%",
                  maxWidth: `${Math.round((520 * svgW) / svgH)}px`,
                }}
                onPointerMove={handleSvgPointerMove}
                onPointerUp={handleSvgPointerUp}
                onPointerLeave={handleSvgPointerUp}
                onClick={handleSvgClick}
                aria-label="링 4코너 캘리브레이션 캔버스"
              >
                {framePreviewUrl ? (
                  <image
                    href={framePreviewUrl}
                    x="0"
                    y="0"
                    width={svgW}
                    height={svgH}
                    preserveAspectRatio="none"
                    onLoad={handleSvgImageLoad}
                  />
                ) : (
                  <g className="ring-backdrop">
                    <rect x="0" y="0" width={svgW} height={svgH} fill="#0e1524" />
                    {[1, 2, 3, 4, 5].map((i) => (
                      <line
                        key={`h-${i}`}
                        x1="0"
                        y1={(svgH / 6) * i}
                        x2={svgW}
                        y2={(svgH / 6) * i}
                        stroke="#1f2c44"
                        strokeWidth={unitScale}
                        strokeDasharray={`${6 * unitScale} ${6 * unitScale}`}
                      />
                    ))}
                    {[1, 2, 3, 4, 5, 6, 7, 8, 9].map((i) => (
                      <line
                        key={`v-${i}`}
                        x1={(svgW / 10) * i}
                        y1="0"
                        x2={(svgW / 10) * i}
                        y2={svgH}
                        stroke="#1f2c44"
                        strokeWidth={unitScale}
                        strokeDasharray={`${6 * unitScale} ${6 * unitScale}`}
                      />
                    ))}
                    <text
                      x={svgW / 2}
                      y={svgH / 2}
                      textAnchor="middle"
                      fill="#64748b"
                      fontSize={18 * unitScale}
                    >
                      링 바닥 4코너 가이드 (대표 프레임을 불러오거나 좌표를 직접 보정)
                    </text>
                  </g>
                )}

                <polygon
                  points={polygonPoints}
                  fill="rgba(59, 130, 246, 0.14)"
                  stroke="#f8fafc"
                  strokeWidth={2.5 * unitScale}
                  strokeDasharray={`${8 * unitScale} ${5 * unitScale}`}
                />

                <g data-testid="red-post-marker" className="post-marker">
                  <circle
                    cx={calibration.red_post.x * svgW}
                    cy={calibration.red_post.y * svgH}
                    r={14 * unitScale}
                    fill="rgba(239, 68, 68, 0.35)"
                    stroke="#ef4444"
                    strokeWidth={3 * unitScale}
                  />
                  <text
                    x={calibration.red_post.x * svgW}
                    y={calibration.red_post.y * svgH + 5 * unitScale}
                    textAnchor="middle"
                    fill="#ffffff"
                    fontSize={11 * unitScale}
                    fontWeight="700"
                  >
                    홍
                  </text>
                </g>

                <g data-testid="blue-post-marker" className="post-marker">
                  <circle
                    cx={calibration.blue_post.x * svgW}
                    cy={calibration.blue_post.y * svgH}
                    r={14 * unitScale}
                    fill="rgba(59, 130, 246, 0.35)"
                    stroke="#3b82f6"
                    strokeWidth={3 * unitScale}
                  />
                  <text
                    x={calibration.blue_post.x * svgW}
                    y={calibration.blue_post.y * svgH + 5 * unitScale}
                    textAnchor="middle"
                    fill="#ffffff"
                    fontSize={11 * unitScale}
                    fontWeight="700"
                  >
                    청
                  </text>
                </g>

                {calibration.corners.map((pt, idx) => (
                  <g key={idx}>
                    <circle
                      data-testid={`corner-handle-${idx}`}
                      cx={pt.x * svgW}
                      cy={pt.y * svgH}
                      r={11 * unitScale}
                      fill={draggingIdx === idx ? "#f59e0b" : "#f8fafc"}
                      stroke="#0f172a"
                      strokeWidth={2.5 * unitScale}
                      className="corner-handle"
                      onPointerDown={(e) => handleCornerPointerDown(idx, e)}
                    />
                    <text
                      x={pt.x * svgW}
                      y={pt.y * svgH - 16 * unitScale}
                      textAnchor="middle"
                      fill="#e2e8f0"
                      fontSize={12 * unitScale}
                      fontWeight="600"
                      className="handle-label"
                    >
                      {idx + 1}
                    </text>
                  </g>
                ))}
              </svg>
            </div>

            <div className="coords-summary">
              <div className="dims-row">
                <div className="field-group">
                  <label htmlFor="ring-width-input">링 가로 (m)</label>
                  <input
                    id="ring-width-input"
                    type="number"
                    step="0.1"
                    min={MIN_RING_DIM_M}
                    max={MAX_RING_DIM_M}
                    value={widthInput}
                    onChange={(e) => {
                      const raw = e.target.value;
                      setWidthInput(raw);
                      setCalibrationDirty(true);
                      const check = validateRingDimensions(raw, heightInput);
                      if (check.ok) {
                        setDimError(null);
                        setCalibration((prev) => ({ ...prev, width_m: check.width_m }));
                      } else {
                        setDimError(check.error);
                      }
                    }}
                  />
                </div>
                <div className="field-group">
                  <label htmlFor="ring-height-input">링 세로 (m)</label>
                  <input
                    id="ring-height-input"
                    type="number"
                    step="0.1"
                    min={MIN_RING_DIM_M}
                    max={MAX_RING_DIM_M}
                    value={heightInput}
                    onChange={(e) => {
                      const raw = e.target.value;
                      setHeightInput(raw);
                      setCalibrationDirty(true);
                      const check = validateRingDimensions(widthInput, raw);
                      if (check.ok) {
                        setDimError(null);
                        setCalibration((prev) => ({ ...prev, height_m: check.height_m }));
                      } else {
                        setDimError(check.error);
                      }
                    }}
                  />
                </div>
              </div>
              {dimError ? (
                <p className="inline-error" role="alert">
                  {dimError}
                </p>
              ) : null}

              <div className="coords-grid">
                {calibration.corners.map((c, idx) => (
                  <div key={idx} className="coord-chip">
                    <span>{CORNER_LABELS[idx]}</span>
                    <code>
                      ({c.x.toFixed(2)}, {c.y.toFixed(2)})
                    </code>
                  </div>
                ))}
                <div className="coord-chip chip-red">
                  <span>홍 기둥</span>
                  <code>
                    ({calibration.red_post.x.toFixed(2)}, {calibration.red_post.y.toFixed(2)})
                  </code>
                </div>
                <div className="coord-chip chip-blue">
                  <span>청 기둥</span>
                  <code>
                    ({calibration.blue_post.x.toFixed(2)}, {calibration.blue_post.y.toFixed(2)})
                  </code>
                </div>
              </div>
            </div>
          </div>
        </details>
      </div>
    </div>
  );
}
