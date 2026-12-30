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
      width_m: 6.1,
      height_m: 5.8,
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
    await user.click(screen.getByText(/선택 설정 · 링 4코너 보정/));
    await user.click(screen.getByText(/선택 설정 · 선수 이름/));

    // Drag topLeft handle on SVG canvas (default 16:9 viewBox 1600x900)
    const svg = screen.getByTestId("ring-calibration-svg");
    expect(svg).toHaveAttribute("viewBox", "0 0 1600 900");
    Object.defineProperty(svg, "getBoundingClientRect", {
      value: () => ({ left: 0, top: 0, width: 1000, height: 500, right: 1000, bottom: 500 }),
    });
    const topLeftHandle = screen.getByTestId("corner-handle-0");
    fireEvent.pointerDown(topLeftHandle, { clientX: 150, clientY: 120, pointerId: 1 });
    fireEvent.pointerMove(svg, { clientX: 200, clientY: 100, pointerId: 1 });
    fireEvent.pointerUp(svg, { clientX: 200, clientY: 100, pointerId: 1 });

    // Select red post and blue post tools
    await user.click(screen.getByRole("button", { name: "홍 기둥 지정" }));
    fireEvent.click(svg, { clientX: 220, clientY: 110 });
    await user.click(screen.getByRole("button", { name: "청 기둥 지정" }));
    fireEvent.click(svg, { clientX: 880, clientY: 420 });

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
      blue_post: { x: number; y: number };
    };
    expect(savedPresetBody!.name).toBe("B관 메인링");
    expect(savedCalib.corners[0]!.x).toBeCloseTo(0.2, 2);
    expect(savedCalib.corners[0]!.y).toBeCloseTo(0.2, 2);
    expect(savedCalib.red_post.x).toBeCloseTo(0.22, 2);
    expect(savedCalib.red_post.y).toBeCloseTo(0.22, 2);
    expect(savedCalib.blue_post.x).toBeCloseTo(0.88, 2);
    expect(savedCalib.blue_post.y).toBeCloseTo(0.84, 2);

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

  it("applies preset coordinates, updates preset via PATCH, and validates ring dimensions", async () => {
    let patchedUrl = "";
    let patchedBody: Record<string, unknown> | null = null;
    let createSessionCalls = 0;
    let createPresetCalls = 0;

    fetchMock.mockImplementation(async (input, init) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/ring-presets" && method === "GET") {
        return new Response(JSON.stringify(existingPresets), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/ring-presets/preset-a" && method === "PATCH") {
        patchedUrl = url;
        patchedBody = JSON.parse(String(init?.body));
        return new Response(
          JSON.stringify({
            ...existingPresets[0]!,
            name: String(patchedBody?.name ?? existingPresets[0]!.name),
            calibration: patchedBody?.calibration,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/ring-presets" && method === "POST") {
        createPresetCalls += 1;
      }
      if (url === "/api/sessions" && method === "POST") {
        createSessionCalls += 1;
      }
      return new Response("{}", { status: 404 });
    });

    const user = userEvent.setup();
    render(<UploadCalibratePage />);

    await screen.findByText("A관 중앙링");
    await user.click(screen.getByText(/선택 설정 · 링 4코너 보정/));
    await user.click(screen.getByText(/선택 설정 · 선수 이름/));
    await user.selectOptions(screen.getByLabelText("링 프리셋 불러오기"), "preset-a");

    // Verify stored preset values loaded
    expect(screen.getByLabelText("프리셋 이름")).toHaveValue("A관 중앙링");
    expect(screen.getByLabelText("링 가로 (m)")).toHaveValue(6.1);
    expect(screen.getByLabelText("링 세로 (m)")).toHaveValue(5.8);
    expect(screen.getAllByText("(0.12, 0.25)")).toHaveLength(2);

    // Clear width_m -> validation blocks preset save & session register
    const widthInput = screen.getByLabelText("링 가로 (m)");
    await user.clear(widthInput);
    await user.click(screen.getByRole("button", { name: "새 프리셋 저장" }));
    expect(
      await screen.findAllByText(/링 가로·세로 길이를 모두 입력해 주세요/),
    ).not.toHaveLength(0);
    expect(createPresetCalls).toBe(0);

    await user.type(screen.getByLabelText("영상 파일 경로"), "/videos/check.mp4");
    await user.click(screen.getByRole("button", { name: "경로로 세션 등록" }));
    expect(createSessionCalls).toBe(0);

    // Out-of-range 0 also blocked
    await user.type(widthInput, "0");
    await user.click(screen.getByRole("button", { name: "선택 프리셋 업데이트" }));
    expect(
      await screen.findAllByText(/2m 이상 12m 이하/),
    ).not.toHaveLength(0);
    expect(patchedUrl).toBe("");

    // Valid dimension allows PATCH /api/ring-presets/preset-a
    await user.clear(widthInput);
    await user.type(widthInput, "6.5");
    await user.click(screen.getByRole("button", { name: "선택 프리셋 업데이트" }));

    await waitFor(() => {
      expect(patchedUrl).toBe("/api/ring-presets/preset-a");
    });
    expect((patchedBody!.calibration as { width_m: number }).width_m).toBeCloseTo(6.5, 2);
  });

  it("guards multipart upload when calibration is dirty and supports save-then-upload and ignore-and-upload", async () => {
    const uploadForms: FormData[] = [];
    let presetCreated = false;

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
        presetCreated = true;
        const body = JSON.parse(String(init?.body));
        return new Response(
          JSON.stringify({
            id: "preset-saved",
            tenant_id: "local",
            name: String(body.name),
            calibration: body.calibration,
            roi_polygon_json: null,
            timer_fingerprint_blob: null,
            created_at: "2026-12-28T00:00:00Z",
            updated_at: "2026-12-28T00:00:00Z",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/sessions/upload" && method === "POST") {
        uploadForms.push(init!.body as FormData);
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
            red_display_name: "홍프로",
            blue_display_name: "청프로",
            primary_corner: null,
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
    await user.click(screen.getByText(/선택 설정 · 링 4코너 보정/));

    // Make calibration dirty
    const svg = screen.getByTestId("ring-calibration-svg");
    Object.defineProperty(svg, "getBoundingClientRect", {
      value: () => ({ left: 0, top: 0, width: 1600, height: 900, right: 1600, bottom: 900 }),
    });
    await user.click(screen.getByRole("button", { name: "홍 기둥 지정" }));
    fireEvent.click(svg, { clientX: 320, clientY: 270 });

    const file = new File(["video-bytes"], "dirty_drop.mp4", { type: "video/mp4" });
    fireEvent.drop(screen.getByTestId("upload-dropzone"), {
      dataTransfer: { files: [file] },
    });

    // Immediate upload must be blocked with guard alert
    expect(await screen.findByTestId("dirty-upload-guard")).toBeInTheDocument();
    expect(uploadForms).toHaveLength(0);

    // Save preset first then upload
    await user.type(screen.getByLabelText("저장할 프리셋 이름"), "신규링");
    await user.click(screen.getByRole("button", { name: "프리셋으로 먼저 저장 후 업로드" }));

    await waitFor(() => {
      expect(presetCreated).toBe(true);
      expect(uploadForms).toHaveLength(1);
    });
    expect(uploadForms[0]!.get("ring_preset_id")).toBe("preset-saved");

    // Dirty again -> ignore and upload proceeds immediately
    await user.click(screen.getByRole("button", { name: "청 기둥 지정" }));
    fireEvent.click(svg, { clientX: 1200, clientY: 700 });
    const file2 = new File(["bytes-2"], "ignore_drop.mp4", { type: "video/mp4" });
    fireEvent.drop(screen.getByTestId("upload-dropzone"), {
      dataTransfer: { files: [file2] },
    });
    expect(await screen.findByTestId("dirty-upload-guard")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "현재 프리셋 무시하고 업로드" }));
    await waitFor(() => {
      expect(uploadForms).toHaveLength(2);
    });
  });

  it("uploads video file via drag-and-drop multipart POST /api/sessions/upload when clean", async () => {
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
    await user.click(screen.getByText(/선택 설정 · 선수 이름/));
    await user.type(screen.getByLabelText("홍코너 이름"), "홍길동");
    await user.selectOptions(screen.getByLabelText("주요 분석 코너"), "Red");

    const file = new File(["video-bytes"], "2026-12-28_drop.mp4", { type: "video/mp4" });
    fireEvent.drop(screen.getByTestId("upload-dropzone"), {
      dataTransfer: { files: [file] },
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

  it("updates SVG viewBox to loaded reference image natural dimensions without slice cropping", async () => {
    const origCreateObjectURL = URL.createObjectURL;
    const origRevokeObjectURL = URL.revokeObjectURL;
    const origImage = globalThis.Image;

    URL.createObjectURL = vi.fn(() => "blob:mock-portrait");
    URL.revokeObjectURL = vi.fn();
    class MockImage {
      naturalWidth = 1080;
      naturalHeight = 1920;
      onload: (() => void) | null = null;
      set src(_val: string) {
        queueMicrotask(() => this.onload?.());
      }
    }
    globalThis.Image = MockImage as unknown as typeof Image;

    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify(existingPresets), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    try {
      const user = userEvent.setup();
      const { unmount } = render(<UploadCalibratePage />);
      await screen.findByText("A관 중앙링");
      await user.click(screen.getByText(/선택 설정 · 링 4코너 보정/));

      const svg = screen.getByTestId("ring-calibration-svg");
      expect(svg).toHaveAttribute("viewBox", "0 0 1600 900");
      expect(svg.style.width).toBe("100%");
      expect(svg.style.maxWidth).toBe(`${Math.round((520 * 1600) / 900)}px`);

      const frameInput = screen.getByLabelText(/대표 프레임 이미지 불러오기/);
      const imgFile = new File(["png"], "portrait_frame.png", { type: "image/png" });
      await user.upload(frameInput, imgFile);

      await waitFor(() => {
        expect(svg).toHaveAttribute("viewBox", "0 0 1080 1920");
      });
      expect(svg.style.width).toBe("100%");
      expect(svg.style.maxWidth).toBe(`${Math.round((520 * 1080) / 1920)}px`);
      const svgImage = svg.querySelector("image");
      expect(svgImage).not.toBeNull();
      expect(svgImage).toHaveAttribute("preserveAspectRatio", "none");
      expect(svgImage).toHaveAttribute("width", "1080");
      expect(svgImage).toHaveAttribute("height", "1920");
      unmount();
    } finally {
      URL.createObjectURL = origCreateObjectURL;
      URL.revokeObjectURL = origRevokeObjectURL;
      globalThis.Image = origImage;
    }
  });

  it("allows selecting Apache-2.0 rtmpose-m and sends pose_model_id to analyze API", async () => {
    window.localStorage.clear();
    let analyzeBody: Record<string, unknown> | null = null;
    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/ring-presets" && method === "GET") {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/runtime/status" && method === "GET") {
        return new Response(
          JSON.stringify({
            data_dir: "/data",
            ffmpeg_found: true,
            ffprobe_found: true,
            artifacts: [
              { id: "rtmpose-m", installed: true },
              { id: "rtmdet-m-person", installed: false },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/sessions" && method === "POST") {
        return new Response(
          JSON.stringify({
            id: "sess-rtm",
            tenant_id: "local",
            owner_user_id: null,
            video_path: "/videos/rtm.mp4",
            proxy_path: null,
            video_hash: null,
            recorded_date: "2026-12-28",
            date_source: "Manual",
            duration_ms: 120000,
            fps: 60,
            width: 1920,
            height: 1080,
            red_profile_id: null,
            blue_profile_id: null,
            red_display_name: "홍프로",
            blue_display_name: "청프로",
            primary_corner: null,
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
      if (url === "/api/sessions/sess-rtm/analyze" && method === "POST") {
        analyzeBody = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
        return new Response(
          JSON.stringify({
            job_id: "job-rtm",
            session_id: "sess-rtm",
            stage: "Queued",
          }),
          { status: 202, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    const user = userEvent.setup();
    render(<UploadCalibratePage />);

    await user.click(screen.getByText(/선택 설정 · 선수 이름/));
    await user.type(screen.getByLabelText("영상 파일 경로"), "/videos/rtm.mp4");
    await user.click(screen.getByRole("button", { name: "경로로 세션 등록" }));

    const select = (await screen.findByLabelText("포즈 추정 모델")) as HTMLSelectElement;
    expect(select.innerHTML).toContain("(설치됨)");
    await user.selectOptions(select, "rtmpose-m");
    expect(screen.getByText(/rtmdet-m-person\.onnx/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "분석 시작" }));
    await waitFor(() => {
      expect(analyzeBody).toEqual({ pose_model_id: "rtmpose-m" });
    });
  });

  it("renders auto-setup card and auto-installs missing essentials before analyzing", async () => {
    window.localStorage.clear();
    const downloadedIds: string[] = [];
    let analyzeCalls = 0;
    let statusChecks = 0;

    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/ring-presets" && method === "GET") {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/runtime/status" && method === "GET") {
        statusChecks += 1;
        const allReady = downloadedIds.length >= 3 && statusChecks >= 2;
        return new Response(
          JSON.stringify({
            schema_version: 1,
            data_dir: "/data",
            manifest_path: null,
            ffmpeg_found: allReady,
            ffprobe_found: allReady,
            artifacts: [
              {
                id: "ffmpeg-win-x64",
                kind: "media_tool",
                version: "9.1",
                url: "https://example.com/ffmpeg.zip",
                sha256: "a".repeat(64),
                size_bytes: 1000,
                dest_rel_path: "runtime/ffmpeg/ffmpeg.exe",
                dest_path: "/data/runtime/ffmpeg/ffmpeg.exe",
                license_note: "LGPL",
                manifest_status: "pinned",
                notes: null,
                downloadable: true,
                installed: allReady,
                installed_bytes: allReady ? 1000 : null,
                partial_bytes: 0,
                quarantined: false,
                state: allReady ? "installed" : "not_installed",
                downloaded_bytes: allReady ? 1000 : 0,
                total_bytes: 1000,
                progress_pct: allReady ? 100 : 0,
                last_error: null,
                active_job_id: null,
              },
              {
                id: "onnxruntime-cpu",
                kind: "onnxruntime",
                version: "1.20.1",
                url: "https://example.com/ort.zip",
                sha256: "b".repeat(64),
                size_bytes: 1000,
                dest_rel_path: "runtime/onnxruntime/onnxruntime.dll",
                dest_path: "/data/runtime/onnxruntime/onnxruntime.dll",
                license_note: "MIT",
                manifest_status: "pinned",
                notes: null,
                downloadable: true,
                installed: allReady,
                installed_bytes: allReady ? 1000 : null,
                partial_bytes: 0,
                quarantined: false,
                state: allReady ? "installed" : "not_installed",
                downloaded_bytes: allReady ? 1000 : 0,
                total_bytes: 1000,
                progress_pct: allReady ? 100 : 0,
                last_error: null,
                active_job_id: null,
              },
              {
                id: "yolo11n-pose",
                kind: "pose_model",
                version: "11n",
                url: "https://example.com/y11.onnx",
                sha256: "c".repeat(64),
                size_bytes: 1000,
                dest_rel_path: "models/pose/yolo11n-pose.onnx",
                dest_path: "/data/models/pose/yolo11n-pose.onnx",
                license_note: "AGPL-3.0",
                manifest_status: "pinned",
                notes: null,
                downloadable: true,
                installed: allReady,
                installed_bytes: allReady ? 1000 : null,
                partial_bytes: 0,
                quarantined: false,
                state: allReady ? "installed" : "not_installed",
                downloaded_bytes: allReady ? 1000 : 0,
                total_bytes: 1000,
                progress_pct: allReady ? 100 : 0,
                last_error: null,
                active_job_id: null,
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/runtime/download" && method === "POST") {
        const body = JSON.parse(String(init?.body ?? "{}")) as { artifact_id: string };
        downloadedIds.push(body.artifact_id);
        return new Response(
          JSON.stringify({
            job_id: `dl-${body.artifact_id}`,
            artifact_id: body.artifact_id,
            status: "downloading",
            dest_path: `/data/${body.artifact_id}`,
          }),
          { status: 202, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/sessions" && method === "POST") {
        return new Response(
          JSON.stringify({
            id: "sess-auto",
            video_path: "/videos/auto.mp4",
            proxy_path: null,
            recorded_date: "2026-12-28",
            date_source: "Filename",
            duration_ms: 0,
            fps: 0,
            width: 0,
            height: 0,
            red_display_name: "홍프로",
            blue_display_name: "청프로",
            primary_corner: null,
            ring_preset_id: null,
            pose_model_id: null,
            status: "registered",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/sessions/sess-auto/analyze" && method === "POST") {
        analyzeCalls += 1;
        return new Response(
          JSON.stringify({
            job_id: "job-auto",
            session_id: "sess-auto",
            stage: "Queued",
          }),
          { status: 202, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ code: "NOT_FOUND", error: url }), {
        status: 404,
        headers: { "Content-Type": "application/json" },
      });
    });

    const user = userEvent.setup();
    render(<UploadCalibratePage />);

    expect(await screen.findByTestId("auto-setup-card")).toBeInTheDocument();
    expect(screen.getByTestId("auto-setup-essentials-btn")).toBeInTheDocument();

    await user.click(screen.getByText(/선택 설정 · 선수 이름/));
    await user.type(screen.getByLabelText("영상 파일 경로"), "/videos/auto.mp4");
    await user.click(screen.getByRole("button", { name: "경로로 세션 등록" }));
    await user.click(await screen.findByRole("button", { name: "분석 시작" }));

    await waitFor(() => {
      expect(downloadedIds).toEqual([
        "ffmpeg-win-x64",
        "onnxruntime-cpu",
        "yolo11n-pose",
      ]);
      expect(analyzeCalls).toBe(1);
    });
  });

  it("auto-registers session on native file pick, shows ready strip, and normalizes placeholder pose model", async () => {
    window.localStorage.setItem("kba_default_pose_model_id", "yolo26n-pose");
    const onNavigateSettings = vi.fn();
    let createCalls = 0;

    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/ring-presets" && method === "GET") {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/runtime/status" && method === "GET") {
        return new Response(
          JSON.stringify({
            schema_version: 1,
            data_dir: "/data",
            manifest_path: null,
            ffmpeg_found: true,
            ffprobe_found: true,
            artifacts: [
              {
                id: "onnxruntime-cpu",
                kind: "onnxruntime",
                version: "1.20.1",
                url: "",
                sha256: "",
                size_bytes: 1000,
                dest_rel_path: "runtime/onnxruntime/onnxruntime.dll",
                dest_path: "/data/runtime/onnxruntime/onnxruntime.dll",
                license_note: "MIT",
                manifest_status: "pinned",
                notes: null,
                downloadable: true,
                installed: true,
                installed_bytes: 1000,
                partial_bytes: 0,
                quarantined: false,
                state: "installed",
                downloaded_bytes: 1000,
                total_bytes: 1000,
                progress_pct: 100,
                last_error: null,
                active_job_id: null,
              },
              {
                id: "yolo11n-pose",
                kind: "pose_model",
                version: "11n",
                url: "",
                sha256: "",
                size_bytes: 1000,
                dest_rel_path: "models/pose/yolo11n-pose.onnx",
                dest_path: "/data/models/pose/yolo11n-pose.onnx",
                license_note: "AGPL-3.0",
                manifest_status: "pinned",
                notes: null,
                downloadable: true,
                installed: true,
                installed_bytes: 1000,
                partial_bytes: 0,
                quarantined: false,
                state: "installed",
                downloaded_bytes: 1000,
                total_bytes: 1000,
                progress_pct: 100,
                last_error: null,
                active_job_id: null,
              },
              {
                id: "yolo26n-pose",
                kind: "pose_model",
                version: "unpinned",
                url: "",
                sha256: "",
                size_bytes: 0,
                dest_rel_path: "models/pose/yolo26n-pose.onnx",
                dest_path: "/data/models/pose/yolo26n-pose.onnx",
                license_note: "AGPL-3.0",
                manifest_status: "placeholder",
                notes: null,
                downloadable: false,
                installed: false,
                installed_bytes: null,
                partial_bytes: 0,
                quarantined: false,
                state: "placeholder",
                downloaded_bytes: 0,
                total_bytes: 0,
                progress_pct: 0,
                last_error: null,
                active_job_id: null,
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/dialog/pick-video" && method === "POST") {
        return new Response(
          JSON.stringify({ cancelled: false, video_path: "D:\\Videos\\spar.mp4" }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/sessions" && method === "POST") {
        createCalls += 1;
        return new Response(
          JSON.stringify({
            id: "sess-picked",
            video_path: "D:\\Videos\\spar.mp4",
            proxy_path: null,
            recorded_date: "2026-12-29",
            date_source: "Manual",
            duration_ms: 0,
            fps: 0,
            width: 0,
            height: 0,
            red_display_name: "홍프로",
            blue_display_name: "청프로",
            primary_corner: null,
            ring_preset_id: null,
            pose_model_id: null,
            status: "registered",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    const user = userEvent.setup();
    render(
      <UploadCalibratePage
        aiStatusLabel="gemma4-e4b (비전)"
        onNavigateSettings={onNavigateSettings}
      />,
    );

    expect(await screen.findByTestId("upload-ready-strip")).toBeInTheDocument();
    expect(screen.getByText(/gemma4-e4b \(비전\)/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "네이티브 파일 선택" }));
    expect(await screen.findByRole("button", { name: "분석 시작" })).toBeInTheDocument();
    expect(createCalls).toBe(1);

    const poseSelect = screen.getByLabelText("포즈 추정 모델") as HTMLSelectElement;
    expect(poseSelect.value).toBe("");
    const yolo26Option = Array.from(poseSelect.options).find((o) => o.value === "yolo26n-pose");
    expect(yolo26Option).toBeDisabled();

    await user.click(screen.getByRole("button", { name: "설정 변경" }));
    expect(onNavigateSettings).toHaveBeenCalledTimes(1);
    window.localStorage.clear();
  });

  it("keeps optional drawers collapsed by default for a minimal upload screen", async () => {
    fetchMock.mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/api/ring-presets") {
        return new Response(JSON.stringify(existingPresets), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("{}", { status: 404 });
    });

    render(<UploadCalibratePage />);
    expect(await screen.findByTestId("upload-dropzone")).toBeInTheDocument();
    expect(screen.getByTestId("upload-options-drawer")).not.toHaveAttribute("open");
    expect(screen.getByTestId("ring-calibration-drawer")).not.toHaveAttribute("open");
  });

  it("uploads and immediately starts analysis (with auto-install) when auto-analyze toggle is enabled", async () => {
    window.localStorage.clear();
    const downloadedIds: string[] = [];
    let analyzeCalls = 0;
    let statusChecks = 0;

    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/ring-presets" && method === "GET") {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/runtime/status" && method === "GET") {
        statusChecks += 1;
        const ready = downloadedIds.length >= 3 && statusChecks >= 2;
        return new Response(
          JSON.stringify({
            schema_version: 1,
            data_dir: "/data",
            manifest_path: null,
            ffmpeg_found: ready,
            ffprobe_found: ready,
            artifacts: [
              { id: "ffmpeg-win-x64", kind: "media_tool", version: "9.1", url: "", sha256: "", size_bytes: 1000, dest_rel_path: "runtime/ffmpeg/ffmpeg.exe", dest_path: "/data/ffmpeg", license_note: "LGPL", manifest_status: "pinned", notes: null, downloadable: true, installed: ready, installed_bytes: ready ? 1000 : null, partial_bytes: 0, quarantined: false, state: ready ? "installed" : "not_installed", downloaded_bytes: 0, total_bytes: 1000, progress_pct: ready ? 100 : 0, last_error: null, active_job_id: null },
              { id: "onnxruntime-cpu", kind: "onnxruntime", version: "1.20.1", url: "", sha256: "", size_bytes: 1000, dest_rel_path: "runtime/onnxruntime/onnxruntime.dll", dest_path: "/data/ort", license_note: "MIT", manifest_status: "pinned", notes: null, downloadable: true, installed: ready, installed_bytes: ready ? 1000 : null, partial_bytes: 0, quarantined: false, state: ready ? "installed" : "not_installed", downloaded_bytes: 0, total_bytes: 1000, progress_pct: ready ? 100 : 0, last_error: null, active_job_id: null },
              { id: "yolo26n-pose", kind: "pose_model", version: "8.4.38", url: "", sha256: "", size_bytes: 1000, dest_rel_path: "models/pose/yolo26n-pose.onnx", dest_path: "/data/y26n", license_note: "AGPL-3.0", manifest_status: "pinned", notes: null, downloadable: true, installed: ready, installed_bytes: ready ? 1000 : null, partial_bytes: 0, quarantined: false, state: ready ? "installed" : "not_installed", downloaded_bytes: 0, total_bytes: 1000, progress_pct: ready ? 100 : 0, last_error: null, active_job_id: null },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/runtime/download" && method === "POST") {
        const body = JSON.parse(String(init?.body ?? "{}")) as { artifact_id: string };
        downloadedIds.push(body.artifact_id);
        return new Response(
          JSON.stringify({ job_id: `dl-${body.artifact_id}`, artifact_id: body.artifact_id, status: "downloading", dest_path: `/data/${body.artifact_id}` }),
          { status: 202, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/sessions/upload" && method === "POST") {
        return new Response(
          JSON.stringify({
            id: "sess-instant",
            video_path: "/data/videos/instant.mp4",
            proxy_path: null,
            recorded_date: "2026-12-30",
            date_source: "Filename",
            duration_ms: 0,
            fps: 0,
            width: 0,
            height: 0,
            red_display_name: "홍프로",
            blue_display_name: "청프로",
            primary_corner: null,
            ring_preset_id: null,
            pose_model_id: null,
            status: "registered",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/sessions/sess-instant/analyze" && method === "POST") {
        analyzeCalls += 1;
        return new Response(
          JSON.stringify({ job_id: "job-instant", session_id: "sess-instant", stage: "Queued" }),
          { status: 202, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    const user = userEvent.setup();
    render(<UploadCalibratePage />);

    const toggle = await screen.findByTestId("auto-analyze-toggle");
    await user.click(toggle);
    expect(toggle).toBeChecked();
    expect(window.localStorage.getItem("kba_auto_analyze_on_upload")).toBe("1");

    const file = new File(["video-bytes"], "instant.mp4", { type: "video/mp4" });
    fireEvent.drop(screen.getByTestId("upload-dropzone"), {
      dataTransfer: { files: [file] },
    });

    await waitFor(() => {
      expect(downloadedIds).toEqual(["ffmpeg-win-x64", "onnxruntime-cpu", "yolo26n-pose"]);
      expect(analyzeCalls).toBe(1);
    });
    window.localStorage.clear();
  });

  it("enables all pose model options with zero manual placement labels when pinned", async () => {
    window.localStorage.clear();
    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/ring-presets" && method === "GET") {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/runtime/status" && method === "GET") {
        return new Response(
          JSON.stringify({
            schema_version: 1,
            data_dir: "/data",
            manifest_path: null,
            ffmpeg_found: true,
            ffprobe_found: true,
            artifacts: ["onnxruntime-cpu", "yolo26n-pose", "yolo26s-pose", "yolo26m-pose", "yolo11n-pose", "rtmpose-m", "yolox-s-person"].map((id) => ({
              id,
              kind: id.startsWith("onnx") ? "onnxruntime" : "pose_model",
              version: "1.0",
              url: "https://example.com/" + id,
              sha256: "a".repeat(64),
              size_bytes: 1000,
              dest_rel_path: "models/pose/" + id,
              dest_path: "/data/models/pose/" + id,
              license_note: "test",
              manifest_status: "pinned",
              notes: null,
              downloadable: true,
              installed: id === "onnxruntime-cpu" || id === "yolo26n-pose",
              installed_bytes: null,
              partial_bytes: 0,
              quarantined: false,
              state: id === "onnxruntime-cpu" || id === "yolo26n-pose" ? "installed" : "not_installed",
              downloaded_bytes: 0,
              total_bytes: 1000,
              progress_pct: 0,
              last_error: null,
              active_job_id: null,
            })),
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/sessions/upload" && method === "POST") {
        return new Response(
          JSON.stringify({
            id: "sess-all",
            video_path: "/data/videos/all.mp4",
            proxy_path: null,
            recorded_date: "2026-12-30",
            date_source: "Filename",
            duration_ms: 0,
            fps: 0,
            width: 0,
            height: 0,
            red_display_name: "홍프로",
            blue_display_name: "청프로",
            primary_corner: null,
            ring_preset_id: null,
            pose_model_id: null,
            status: "registered",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    render(<UploadCalibratePage />);
    expect(await screen.findByTestId("upload-ready-strip")).toBeInTheDocument();

    const file = new File(["video-bytes"], "all.mp4", { type: "video/mp4" });
    fireEvent.drop(screen.getByTestId("upload-dropzone"), {
      dataTransfer: { files: [file] },
    });

    const select = (await screen.findByLabelText("포즈 추정 모델")) as HTMLSelectElement;
    for (const opt of Array.from(select.options)) {
      expect(opt).toBeEnabled();
      expect(opt.textContent).not.toContain("수동 배치 필요");
    }
  });

  it("restores in-flight analyze job and session card on mount (page reload recovery)", async () => {
    const onActiveJobChange = vi.fn();
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/ring-presets") {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/jobs?active_only=true") {
        return new Response(
          JSON.stringify([
            {
              job_id: "job-recover-1",
              session_id: "sess-recover-1",
              kind: "analyze",
              stage: "TrackingPose",
              progress_pct: 63,
              eta_sec: 18,
              message: "포즈 분석 복구됨",
              cancelled: false,
            },
          ]),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/sessions/sess-recover-1") {
        return new Response(
          JSON.stringify({
            session: {
              id: "sess-recover-1",
              tenant_id: "local",
              owner_user_id: null,
              video_path: "/data/videos/recover.mp4",
              proxy_path: null,
              video_hash: null,
              recorded_date: "2026-12-30",
              date_source: "Manual",
              duration_ms: 180000,
              fps: 30,
              width: 1280,
              height: 720,
              red_profile_id: null,
              blue_profile_id: null,
              red_display_name: "홍복구",
              blue_display_name: "청복구",
              primary_corner: null,
              ring_preset_id: null,
              calibration_json: null,
              pose_cache_path: null,
              pose_model_id: "yolo26n-pose",
              status: "analyzing",
              created_at: "2026-12-30T00:00:00Z",
            },
            rounds: [],
            round_metrics: [],
            key_events: [],
            active_report: null,
            missions: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    render(<UploadCalibratePage onActiveJobChange={onActiveJobChange} />);

    expect(await screen.findByText("홍복구")).toBeInTheDocument();
    expect(screen.getByText("청복구")).toBeInTheDocument();
    expect(screen.getByText("63%")).toBeInTheDocument();
    expect(screen.getByText("포즈 추적")).toBeInTheDocument();
    expect(onActiveJobChange).toHaveBeenCalledWith(
      expect.objectContaining({
        jobId: "job-recover-1",
        sessionId: "sess-recover-1",
        stage: "TrackingPose",
        progressPct: 63,
        redName: "홍복구",
        blueName: "청복구",
      }),
    );
  });

  it("omits DEFAULT_CALIBRATION on uncalibrated native pick and sends calibration once a preset is selected", async () => {
    window.localStorage.clear();
    const bodies: Array<Record<string, unknown>> = [];

    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/ring-presets" && method === "GET") {
        return new Response(JSON.stringify(existingPresets), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/runtime/status" && method === "GET") {
        return new Response(
          JSON.stringify({
            schema_version: 1,
            data_dir: "/data",
            manifest_path: null,
            ffmpeg_found: true,
            ffprobe_found: true,
            artifacts: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/jobs?active_only=true" && method === "GET") {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/dialog/pick-video" && method === "POST") {
        return new Response(
          JSON.stringify({ cancelled: false, video_path: "D:\\Videos\\raw.mp4" }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/sessions" && method === "POST") {
        bodies.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
        return new Response(
          JSON.stringify({
            id: `sess-${bodies.length}`,
            video_path: "D:\\Videos\\raw.mp4",
            proxy_path: null,
            recorded_date: "2026-12-30",
            date_source: "Manual",
            duration_ms: 0,
            fps: 0,
            width: 0,
            height: 0,
            red_display_name: "홍프로",
            blue_display_name: "청프로",
            primary_corner: null,
            ring_preset_id: null,
            pose_model_id: null,
            status: "registered",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    const user = userEvent.setup();
    render(<UploadCalibratePage />);
    await screen.findByText("A관 중앙링");

    // 1. Native pick without preset or calibration edits -> calibration omitted
    await user.click(screen.getByRole("button", { name: "네이티브 파일 선택" }));
    await waitFor(() => expect(bodies.length).toBe(1));
    expect(bodies[0]!.calibration).toBeUndefined();

    // 2. Open calibration drawer, select a preset, then native pick -> calibration included
    await user.click(screen.getByText(/선택 설정 · 링 4코너 보정/));
    await user.selectOptions(screen.getByLabelText("링 프리셋 불러오기"), "preset-a");
    await user.click(screen.getByRole("button", { name: "네이티브 파일 선택" }));
    await waitFor(() => expect(bodies.length).toBe(2));
    expect(bodies[1]!.calibration).toBeDefined();
    expect(bodies[1]!.ring_preset_id).toBe("preset-a");
  });
});
