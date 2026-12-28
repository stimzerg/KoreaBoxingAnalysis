import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { UploadCalibratePage } from "./UploadCalibratePage";
import type { RingPresetRow } from "../types/api";

class MockWebSocket {
  url: string;
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  onclose: ((ev: CloseEvent) => void) | null = null;
  close = vi.fn();
  constructor(url: string) {
    this.url = url;
  }
}

const existingPresets: RingPresetRow[] = [
  {
    id: "preset-a",
    tenant_id: "local",
    name: "A관 중앙링",
    calibration: {
      corners: [
        { x: 0.12, y: 0.25 },
        { x: 0.88, y: 0.25 },
        { x: 0.94, y: 0.88 },
        { x: 0.06, y: 0.88 },
      ],
      width_m: 5.5,
      height_m: 5.5,
      red_post: { x: 0.12, y: 0.25 },
      blue_post: { x: 0.94, y: 0.88 },
    },
    roi_polygon_json: null,
    timer_fingerprint_blob: null,
    created_at: "2026-12-01T00:00:00Z",
    updated_at: "2026-12-01T00:00:00Z",
  },
];

describe("UploadCalibratePage", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
    vi.stubGlobal("WebSocket", MockWebSocket as unknown as typeof WebSocket);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("handles 501 NATIVE_DIALOG_UNSUPPORTED gracefully with clear fallback notice", async () => {
    fetchMock.mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/api/ring-presets") {
        return new Response(JSON.stringify(existingPresets), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/dialog/pick-video") {
        return new Response(
          JSON.stringify({
            code: "NATIVE_DIALOG_UNSUPPORTED",
            error: "Native file dialog is only available on Windows",
          }),
          { status: 501, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    const user = userEvent.setup();
    render(<UploadCalibratePage />);

    await user.click(await screen.findByRole("button", { name: "네이티브 파일 선택" }));

    expect(
      await screen.findByText(/Windows 환경에서만 네이티브 파일 선택창/),
    ).toBeInTheDocument();
  });

  it("updates 4-corner vertices and Red/Blue posts, saves preset, registers session with blank defaults, and starts analyze", async () => {
    let savedPresetBody: Record<string, unknown> | null = null;
    let createSessionBody: Record<string, unknown> | null = null;

    fetchMock.mockImplementation(async (input, init) => {
      const url = String(input);
      const method = init?.method ?? "GET";

      if (url === "/api/ring-presets" && method === "GET") {
        return new Response(JSON.stringify(existingPresets), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/ring-presets" && method === "POST") {
        savedPresetBody = JSON.parse(String(init?.body));
        return new Response(
          JSON.stringify({
            id: "preset-new",
            tenant_id: "local",
            name: String(savedPresetBody?.name),
            calibration: savedPresetBody?.calibration,
            roi_polygon_json: null,
            timer_fingerprint_blob: null,
            created_at: "2026-12-28T00:00:00Z",
            updated_at: "2026-12-28T00:00:00Z",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/sessions" && method === "POST") {
        createSessionBody = JSON.parse(String(init?.body));
        return new Response(
          JSON.stringify({
            id: "sess-created",
            tenant_id: "local",
            owner_user_id: null,
            video_path: String(createSessionBody?.video_path),
            proxy_path: null,
            video_hash: null,
            recorded_date: "2026-12-28",
            date_source: "Manual",
            duration_ms: 180000,
            fps: 30,
            width: 1280,
            height: 720,
            red_profile_id: null,
            blue_profile_id: null,
            red_display_name: "홍프로",
            blue_display_name: "청프로",
            primary_corner: null,
            ring_preset_id: createSessionBody?.ring_preset_id ?? null,
            calibration_json: JSON.stringify(createSessionBody?.calibration ?? null),
            pose_cache_path: null,
            pose_model_id: null,
            status: "registered",
            created_at: "2026-12-28T10:00:00Z",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/sessions/sess-created/analyze" && method === "POST") {
        return new Response(
          JSON.stringify({
            job_id: "job-77",
            session_id: "sess-created",
            stage: "Queued",
          }),
          { status: 202, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    const user = userEvent.setup();
    render(<UploadCalibratePage />);

    await screen.findByText("A관 중앙링");

    // Drag topLeft handle on SVG canvas
    const svg = screen.getByTestId("ring-calibration-svg");
    Object.defineProperty(svg, "getBoundingClientRect", {
      value: () => ({ left: 0, top: 0, width: 1000, height: 500, right: 1000, bottom: 500 }),
    });
    const topLeftHandle = screen.getByTestId("corner-handle-0");
    fireEvent.pointerDown(topLeftHandle, { clientX: 150, clientY: 120, pointerId: 1 });
    fireEvent.pointerMove(svg, { clientX: 200, clientY: 100, pointerId: 1 });
    fireEvent.pointerUp(svg, { clientX: 200, clientY: 100, pointerId: 1 });

    // Select red post tool and click canvas
    await user.click(screen.getByRole("button", { name: "홍 기둥 지정" }));
    fireEvent.click(svg, { clientX: 220, clientY: 110 });

    // Save preset
    const presetNameInput = screen.getByLabelText("프리셋 이름");
    await user.clear(presetNameInput);
    await user.type(presetNameInput, "B관 메인링");
    await user.click(screen.getByRole("button", { name: "새 프리셋 저장" }));

    await waitFor(() => {
      expect(savedPresetBody).not.toBeNull();
    });
    const savedCalib = savedPresetBody!.calibration as {
      corners: Array<{ x: number; y: number }>;
      red_post: { x: number; y: number };
    };
    expect(savedPresetBody!.name).toBe("B관 메인링");
    expect(savedCalib.corners[0]!.x).toBeCloseTo(0.2, 2);
    expect(savedCalib.corners[0]!.y).toBeCloseTo(0.2, 2);
    expect(savedCalib.red_post.x).toBeCloseTo(0.22, 2);
    expect(savedCalib.red_post.y).toBeCloseTo(0.22, 2);

    // Register via local path leaving names blank (defaults: 홍프로 / 청프로)
    const pathInput = screen.getByLabelText("영상 파일 경로");
    await user.type(pathInput, "/videos/2026-12-28_sparring.mp4");
    await user.click(screen.getByRole("button", { name: "경로로 세션 등록" }));

    await waitFor(() => {
      expect(createSessionBody).not.toBeNull();
    });
    expect(createSessionBody!.video_path).toBe("/videos/2026-12-28_sparring.mp4");
    expect(createSessionBody!.red_display_name).toBeUndefined();
    expect(createSessionBody!.blue_display_name).toBeUndefined();
    expect(createSessionBody!.calibration).toBeDefined();

    // Trigger analyze job
    await user.click(await screen.findByRole("button", { name: "분석 시작" }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/sessions/sess-created/analyze",
        expect.objectContaining({ method: "POST" }),
      );
    });
    expect(await screen.findByText("대기열 등록")).toBeInTheDocument();
  });

  it("uploads video file via drag-and-drop multipart POST /api/sessions/upload", async () => {
    let uploadedForm: FormData | null = null;
    fetchMock.mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "/api/ring-presets") {
        return new Response(JSON.stringify(existingPresets), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/sessions/upload" && init?.method === "POST") {
        uploadedForm = init.body as FormData;
        return new Response(
          JSON.stringify({
            id: "sess-upload",
            tenant_id: "local",
            owner_user_id: null,
            video_path: "/data/videos/drop.mp4",
            proxy_path: null,
            video_hash: null,
            recorded_date: "2026-12-28",
            date_source: "Filename",
            duration_ms: 0,
            fps: 0,
            width: 0,
            height: 0,
            red_profile_id: null,
            blue_profile_id: null,
            red_display_name: "홍길동",
            blue_display_name: "청프로",
            primary_corner: "Red",
            ring_preset_id: null,
            calibration_json: null,
            pose_cache_path: null,
            pose_model_id: null,
            status: "registered",
            created_at: "2026-12-28T10:00:00Z",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    const user = userEvent.setup();
    render(<UploadCalibratePage />);

    await screen.findByText("A관 중앙링");
    await user.type(screen.getByLabelText("홍코너 이름"), "홍길동");
    await user.selectOptions(screen.getByLabelText("주요 분석 코너"), "Red");

    const file = new File(["video-bytes"], "2026-12-28_drop.mp4", { type: "video/mp4" });
    const dropzone = screen.getByTestId("upload-dropzone");
    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [file],
      },
    });

    await waitFor(() => {
      expect(uploadedForm).not.toBeNull();
    });
    expect(uploadedForm!.get("file")).toBe(file);
    expect(uploadedForm!.get("red_display_name")).toBe("홍길동");
    expect(uploadedForm!.get("primary_corner")).toBe("Red");
    expect(uploadedForm!.get("blue_display_name")).toBeNull();
    expect(await screen.findByText(/업로드 완료/)).toBeInTheDocument();
  });
});
