import { describe, expect, it } from "vitest";
import type { RuntimeArtifactStatus, RuntimeStatusResponse } from "../types/api";
import {
  getArtifactFriendlyLabel,
  getMissingEssentialArtifactIds,
  getMissingLocalVisionAiIds,
} from "./runtimeSetup";

function makeArtifact(
  id: string,
  kind: string,
  overrides?: Partial<RuntimeArtifactStatus>,
): RuntimeArtifactStatus {
  return {
    id,
    kind,
    version: "1.0",
    url: "https://example.com/a",
    sha256: "a".repeat(64),
    size_bytes: 1000,
    dest_rel_path: `models/${id}`,
    dest_path: `/data/models/${id}`,
    license_note: "MIT",
    manifest_status: "pinned",
    notes: null,
    downloadable: true,
    installed: false,
    installed_bytes: null,
    partial_bytes: 0,
    quarantined: false,
    state: "not_installed",
    downloaded_bytes: 0,
    total_bytes: 1000,
    progress_pct: 0,
    last_error: null,
    active_job_id: null,
    ...overrides,
  };
}

function makeRuntime(
  artifacts: RuntimeArtifactStatus[],
  ffmpegFound = false,
  ffprobeFound = false,
): RuntimeStatusResponse {
  return {
    schema_version: 1,
    data_dir: "/data",
    manifest_path: null,
    ffmpeg_found: ffmpegFound,
    ffprobe_found: ffprobeFound,
    artifacts,
  };
}

describe("runtimeSetup helpers", () => {
  it("returns default downloadable essentials when empty", () => {
    const rt = makeRuntime([
      makeArtifact("ffmpeg-win-x64", "media_tool"),
      makeArtifact("onnxruntime-cpu", "onnxruntime"),
      makeArtifact("onnxruntime-directml", "onnxruntime"),
      makeArtifact("yolo11n-pose", "pose_model"),
      makeArtifact("rtmpose-m", "pose_model"),
      makeArtifact("yolox-s-person", "pose_model"),
    ]);

    expect(getMissingEssentialArtifactIds(rt, "")).toEqual([
      "ffmpeg-win-x64",
      "onnxruntime-cpu",
      "yolo11n-pose",
    ]);
  });

  it("ignores non-downloadable placeholder artifacts", () => {
    const rt = makeRuntime([
      makeArtifact("ffmpeg-win-x64", "media_tool", { downloadable: false }),
      makeArtifact("onnxruntime-cpu", "onnxruntime", { downloadable: false }),
      makeArtifact("yolo11n-pose", "pose_model", { downloadable: false }),
    ]);

    expect(getMissingEssentialArtifactIds(rt, "")).toEqual([]);
  });

  it("requires both rtmpose-m and companion detector when rtmpose-m is selected", () => {
    const rt = makeRuntime(
      [
        makeArtifact("ffmpeg-win-x64", "media_tool", { installed: true }),
        makeArtifact("onnxruntime-directml", "onnxruntime", { installed: true }),
        makeArtifact("rtmpose-m", "pose_model"),
        makeArtifact("yolox-s-person", "pose_model"),
      ],
      true,
      true,
    );

    expect(getMissingEssentialArtifactIds(rt, "rtmpose-m")).toEqual([
      "rtmpose-m",
      "yolox-s-person",
    ]);
  });

  it("treats installed rtmpose-m + yolox-s-person as satisfying auto pose default", () => {
    const rt = makeRuntime(
      [
        makeArtifact("onnxruntime-cpu", "onnxruntime", { installed: true }),
        makeArtifact("yolo11n-pose", "pose_model"),
        makeArtifact("rtmpose-m", "pose_model", { installed: true }),
        makeArtifact("yolox-s-person", "pose_model", { installed: true }),
      ],
      true,
      true,
    );

    expect(getMissingEssentialArtifactIds(rt, "")).toEqual([]);
  });

  it("returns missing local Gemma 4 vision AI pack items and friendly labels", () => {
    const rt = makeRuntime([
      makeArtifact("llama-server-vulkan-cpu", "llm_runtime", { installed: true }),
      makeArtifact("gemma4-e4b", "llm_model"),
      makeArtifact("gemma4-e4b-mmproj", "llm_model"),
    ]);

    expect(getMissingLocalVisionAiIds(rt)).toEqual([
      "gemma4-e4b",
      "gemma4-e4b-mmproj",
    ]);
    expect(getArtifactFriendlyLabel("ffmpeg-win-x64")).toContain("FFmpeg");
    expect(getArtifactFriendlyLabel("custom-id")).toBe("custom-id");
  });
});
