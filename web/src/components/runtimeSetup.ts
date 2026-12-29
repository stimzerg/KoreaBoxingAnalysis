import type { RuntimeArtifactStatus, RuntimeStatusResponse } from "../types/api";

export const POSE_MODEL_STORAGE_KEY = "kba_default_pose_model_id";

export const POSE_MODEL_OPTIONS: ReadonlyArray<{ id: string; label: string }> = [
  { id: "", label: "자동 선택 (기본: yolo11n-pose · 원클릭 설치)" },
  { id: "yolo11n-pose", label: "yolo11n-pose (기본 원클릭 설치 · AGPL-3.0)" },
  { id: "yolo26n-pose", label: "yolo26n-pose (경량 CPU · AGPL-3.0)" },
  { id: "yolo26s-pose", label: "yolo26s-pose (균형 · AGPL-3.0)" },
  { id: "yolo26m-pose", label: "yolo26m-pose (고정밀 GPU · AGPL-3.0)" },
  { id: "rtmpose-m", label: "rtmpose-m (상업용 Apache-2.0 · 원클릭 설치 지원)" },
];

export const LOCAL_VISION_AI_ARTIFACT_IDS = [
  "llama-server-vulkan-cpu",
  "gemma4-e4b",
  "gemma4-e4b-mmproj",
] as const;

export const LOCAL_VISION_AI_12B_ARTIFACT_IDS = [
  "llama-server-vulkan-cpu",
  "gemma4-12b",
  "gemma4-12b-mmproj",
] as const;

export interface InstalledBundledGemmaModel {
  id: "gemma4-e4b" | "gemma4-12b";
  label: string;
  hasVision: boolean;
}

const ARTIFACT_FRIENDLY_LABELS: Readonly<Record<string, string>> = {
  "ffmpeg-win-x64": "영상·오디오 엔진 (FFmpeg + FFprobe)",
  "onnxruntime-cpu": "AI 포즈 실행 엔진 (ONNX Runtime CPU)",
  "onnxruntime-directml": "AI 포즈 GPU 엔진 (ONNX Runtime DirectML)",
  "onnxruntime-cuda": "AI 포즈 CUDA 엔진 (NVIDIA GPU)",
  "yolo11n-pose": "기본 스켈레톤 모델 (YOLO11n-Pose)",
  "yolo26n-pose": "경량 스켈레톤 모델 (YOLO26n-Pose)",
  "yolo26s-pose": "균형 스켈레톤 모델 (YOLO26s-Pose)",
  "yolo26m-pose": "고정밀 스켈레톤 모델 (YOLO26m-Pose)",
  "rtmpose-m": "상업용 스켈레톤 모델 (RTMPose-M · Apache-2.0)",
  "yolox-s-person": "상업용 인물 검출 모델 (YOLOX-S · Apache-2.0)",
  "rtmdet-m-person": "상업용 인물 검출 모델 (RTMDet-M · Apache-2.0)",
  "llama-server-vulkan-cpu": "로컬 AI 코치 엔진 (llama-server Vulkan/CPU)",
  "llama-server-cuda": "로컬 AI 코치 엔진 (llama-server CUDA)",
  "gemma4-e4b": "무료 로컬 비전 코치 (Gemma 4 E4B)",
  "gemma4-e4b-mmproj": "Gemma 4 E4B 비전 프로젝터 (mmproj)",
  "gemma4-12b": "고사양 무료 로컬 비전 코치 (Gemma 4 12B)",
  "gemma4-12b-mmproj": "Gemma 4 12B 비전 프로젝터 (mmproj)",
  "dory2.0-4b": "실험용 텍스트 추론 모델 (Dory2.0 4B)",
};

export function getArtifactFriendlyLabel(id: string): string {
  return ARTIFACT_FRIENDLY_LABELS[id] ?? id;
}

function findArtifact(
  runtime: RuntimeStatusResponse,
  id: string,
): RuntimeArtifactStatus | undefined {
  return runtime.artifacts.find((a) => a.id === id);
}

function isDownloadableAndMissing(
  runtime: RuntimeStatusResponse,
  id: string,
): boolean {
  const art = findArtifact(runtime, id);
  return Boolean(art && art.downloadable === true && !art.installed);
}

function isInstalled(runtime: RuntimeStatusResponse, id: string): boolean {
  return Boolean(runtime.artifacts.some((a) => a.id === id && a.installed));
}

/**
 * Returns true if the pose model option can be selected (empty auto-select,
 * unknown/unlisted in partial test mocks, installed, or auto-downloadable).
 */
export function isPoseModelSelectable(
  runtime: RuntimeStatusResponse | null,
  modelId: string,
): boolean {
  const trimmed = modelId.trim();
  if (!trimmed || !runtime) {
    return true;
  }
  const art = findArtifact(runtime, trimmed);
  if (!art) {
    return true;
  }
  return Boolean(art.installed || art.downloadable);
}

/**
 * Falls back to "" (auto-select) when the stored model ID points to an
 * un-installed non-downloadable placeholder artifact.
 */
export function normalizeSelectablePoseModelId(
  runtime: RuntimeStatusResponse | null,
  modelId: string,
): string {
  return isPoseModelSelectable(runtime, modelId) ? modelId : "";
}

export function getInstalledBundledGemmaModels(
  runtime: RuntimeStatusResponse | null,
): InstalledBundledGemmaModel[] {
  if (!runtime || !isInstalled(runtime, "llama-server-vulkan-cpu")) {
    return [];
  }
  const result: InstalledBundledGemmaModel[] = [];
  if (isInstalled(runtime, "gemma4-e4b")) {
    const hasVision = isInstalled(runtime, "gemma4-e4b-mmproj");
    result.push({
      id: "gemma4-e4b",
      label: hasVision
        ? "앱 내장 Gemma 4 E4B (로컬 비전 AI)"
        : "앱 내장 Gemma 4 E4B (로컬 텍스트 AI)",
      hasVision,
    });
  }
  if (isInstalled(runtime, "gemma4-12b")) {
    const hasVision = isInstalled(runtime, "gemma4-12b-mmproj");
    result.push({
      id: "gemma4-12b",
      label: hasVision
        ? "앱 내장 Gemma 4 12B (고사양 로컬 비전 AI)"
        : "앱 내장 Gemma 4 12B (고사양 로컬 텍스트 AI)",
      hasVision,
    });
  }
  return result;
}

function hasAnyUsablePoseModel(runtime: RuntimeStatusResponse): boolean {
  const hasYolo = runtime.artifacts.some(
    (a) =>
      a.kind === "pose_model" &&
      a.id.startsWith("yolo") &&
      a.id.endsWith("-pose") &&
      a.installed,
  );
  if (hasYolo) {
    return true;
  }
  const hasRtmPose = isInstalled(runtime, "rtmpose-m");
  const hasCompanion =
    isInstalled(runtime, "rtmdet-m-person") ||
    isInstalled(runtime, "yolox-s-person");
  return hasRtmPose && hasCompanion;
}

/**
 * Returns downloadable, not-yet-installed essential artifact IDs needed to run
 * video analysis with the selected pose model.
 *
 * Strictly checks `downloadable === true && !installed` so older test mocks
 * without `downloadable` remain unaffected.
 */
export function getMissingEssentialArtifactIds(
  runtime: RuntimeStatusResponse | null,
  selectedPoseModelId: string,
): string[] {
  if (!runtime) {
    return [];
  }
  const missing: string[] = [];
  const pushUnique = (id: string) => {
    if (!missing.includes(id) && isDownloadableAndMissing(runtime, id)) {
      missing.push(id);
    }
  };

  if (!(runtime.ffmpeg_found && runtime.ffprobe_found)) {
    pushUnique("ffmpeg-win-x64");
  }

  const hasOrt = runtime.artifacts.some(
    (a) => a.kind === "onnxruntime" && a.installed,
  );
  if (!hasOrt) {
    if (isDownloadableAndMissing(runtime, "onnxruntime-cpu")) {
      pushUnique("onnxruntime-cpu");
    } else {
      pushUnique("onnxruntime-directml");
    }
  }

  const modelId = selectedPoseModelId.trim();
  if (modelId === "rtmpose-m") {
    pushUnique("rtmpose-m");
    if (
      !isInstalled(runtime, "rtmdet-m-person") &&
      !isInstalled(runtime, "yolox-s-person")
    ) {
      pushUnique("yolox-s-person");
    }
  } else if (modelId) {
    pushUnique(modelId);
  } else if (!hasAnyUsablePoseModel(runtime)) {
    if (isDownloadableAndMissing(runtime, "yolo11n-pose")) {
      pushUnique("yolo11n-pose");
    } else if (
      isDownloadableAndMissing(runtime, "rtmpose-m") ||
      isDownloadableAndMissing(runtime, "yolox-s-person")
    ) {
      pushUnique("rtmpose-m");
      pushUnique("yolox-s-person");
    }
  }

  return missing;
}

export function getMissingLocalVisionAiIds(
  runtime: RuntimeStatusResponse | null,
  variant: "e4b" | "12b" = "e4b",
): string[] {
  if (!runtime) {
    return [];
  }
  const targetIds =
    variant === "12b"
      ? LOCAL_VISION_AI_12B_ARTIFACT_IDS
      : LOCAL_VISION_AI_ARTIFACT_IDS;
  return targetIds.filter((id) => isDownloadableAndMissing(runtime, id));
}
