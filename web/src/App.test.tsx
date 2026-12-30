import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import type { JobEvent, SessionDetailResponse } from "./types/api";

class MockWebSocket {
  static instances: MockWebSocket[] = [];
  url: string;
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  onclose: ((ev: CloseEvent) => void) | null = null;
  close = vi.fn();

  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
  }

  emit(event: JobEvent) {
    act(() => {
      this.onmessage?.(new MessageEvent("message", { data: JSON.stringify(event) }));
    });
  }
}

const SAMPLE_SESSION = {
  id: "sess-nav-1",
  tenant_id: "local",
  owner_user_id: null,
  video_path: "/videos/nav_spar.mp4",
  proxy_path: null,
  video_hash: null,
  recorded_date: "2026-12-30",
  date_source: "Manual" as const,
  duration_ms: 180000,
  fps: 30,
  width: 1280,
  height: 720,
  red_profile_id: null,
  blue_profile_id: null,
  red_display_name: "홍길동",
  blue_display_name: "청프로",
  primary_corner: null,
  ring_preset_id: null,
  calibration_json: null,
  pose_cache_path: null,
  pose_model_id: "yolo26n-pose",
  status: "completed" as const,
  created_at: "2026-12-30T00:00:00Z",
};

const SAMPLE_DETAIL: SessionDetailResponse = {
  session: SAMPLE_SESSION,
  rounds: [],
  round_metrics: [],
  key_events: [],
  active_report: null,
  missions: [],
};

describe("App navigation persistence", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    MockWebSocket.instances = [];
    fetchMock.mockReset();
    window.localStorage.clear();
    window.history.replaceState({}, "", "/upload");
    vi.stubGlobal("fetch", fetchMock);
    vi.stubGlobal("WebSocket", MockWebSocket as unknown as typeof WebSocket);

    fetchMock.mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = init?.method ?? "GET";

      if (url === "/api/ai/providers") {
        return new Response(JSON.stringify({ discovered: [], configs: [] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/runtime/status") {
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
                dest_path: "/data/ort",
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
                id: "yolo26n-pose",
                kind: "pose_model",
                version: "8.4.38",
                url: "",
                sha256: "",
                size_bytes: 1000,
                dest_rel_path: "models/pose/yolo26n-pose.onnx",
                dest_path: "/data/y26n",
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
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.startsWith("/api/jobs")) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/ring-presets") {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (
        url.startsWith("/api/calendar") ||
        url === "/api/sessions" ||
        url.startsWith("/api/sessions?")
      ) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.startsWith("/api/trends")) {
        return new Response(JSON.stringify({ points: [] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/sessions/upload" && method === "POST") {
        return new Response(JSON.stringify({ ...SAMPLE_SESSION, status: "registered" }), {
          status: 201,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/sessions/sess-nav-1/analyze" && method === "POST") {
        return new Response(
          JSON.stringify({
            job_id: "job-nav-1",
            session_id: "sess-nav-1",
            stage: "Queued",
          }),
          { status: 202, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/sessions/sess-nav-1") {
        return new Response(JSON.stringify(SAMPLE_DETAIL), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/sessions/sess-nav-1/poses") {
        return new Response(JSON.stringify({ code: "POSE_MISSING", error: "none" }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/role-models") {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({}), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("keeps upload analysis state alive across tab switches and updates top nav pill", async () => {
    const user = userEvent.setup();
    render(<App />);
    const nav = within(screen.getByRole("navigation", { name: "주 메뉴" }));

    expect(await screen.findByTestId("upload-ready-strip")).toBeInTheDocument();

    const fileInput = document.querySelector('input[type="file"][accept="video/*"]') as HTMLInputElement;
    const file = new File(["video-bytes"], "nav_spar.mp4", { type: "video/mp4" });
    await user.upload(fileInput, file);

    const analyzeBtn = await screen.findByRole("button", { name: "분석 시작" });
    await user.click(analyzeBtn);

    await waitFor(() => {
      expect(MockWebSocket.instances.some((w) => w.url.includes("job_id=job-nav-1"))).toBe(true);
    });
    const ws = MockWebSocket.instances.find((w) => w.url.includes("job_id=job-nav-1"))!;
    ws.emit({
      job_id: "job-nav-1",
      session_id: "sess-nav-1",
      stage: "TrackingPose",
      progress_pct: 42,
      eta_sec: 30,
      message: "포즈 추적 중",
    });
    expect(screen.getByText("42%")).toBeInTheDocument();

    // Switch to Calendar tab -> nav pill displays live progress
    await user.click(nav.getByRole("button", { name: "캘린더" }));
    const pill = await screen.findByTestId("nav-active-job-pill");
    expect(pill).toHaveTextContent("분석 중 42%");

    // Switch to Settings tab and receive 68% update while away
    await user.click(nav.getByRole("button", { name: "AI·런타임 설정" }));
    ws.emit({
      job_id: "job-nav-1",
      session_id: "sess-nav-1",
      stage: "TrackingPose",
      progress_pct: 68,
      eta_sec: 15,
      message: "계속 분석 중",
    });
    expect(screen.getByTestId("nav-active-job-pill")).toHaveTextContent("분석 중 68%");

    // Return to Upload & Analyze -> session & 68% progress bar are still preserved (NOT reset)
    await user.click(nav.getByRole("button", { name: "업로드 & 분석" }));
    expect(screen.getByText("68%")).toBeInTheDocument();
    expect(screen.getByText("계속 분석 중")).toBeInTheDocument();

    // Navigate away and finish job -> pill switches to completed CTA opening the session
    await user.click(nav.getByRole("button", { name: "캘린더" }));
    ws.emit({
      job_id: "job-nav-1",
      session_id: "sess-nav-1",
      stage: "Completed",
      progress_pct: 100,
      eta_sec: 0,
      message: "완료",
    });
    const donePill = await screen.findByTestId("nav-active-job-pill");
    expect(donePill).toHaveTextContent("분석 완료 · 결과 보기");
    await user.click(donePill);

    expect(await screen.findByRole("heading", { name: /홍길동.*청프로/ })).toBeInTheDocument();
  });

  it("remembers lastAnalysisSessionId when returning to 분석 뷰어 tab", async () => {
    window.history.replaceState({}, "", "/sessions/sess-nav-1");
    const user = userEvent.setup();
    render(<App />);
    const nav = within(screen.getByRole("navigation", { name: "주 메뉴" }));

    expect(await screen.findByRole("heading", { name: /홍길동.*청프로/ })).toBeInTheDocument();

    await user.click(nav.getByRole("button", { name: "캘린더" }));
    await user.click(nav.getByRole("button", { name: "분석 뷰어" }));

    expect(window.location.pathname).toBe("/sessions/sess-nav-1");
    expect(await screen.findByRole("heading", { name: /홍길동.*청프로/ })).toBeInTheDocument();
  });

  it("shows empty state (never requests /api/sessions/preview) when opening 분석 뷰어 with no sessions", async () => {
    window.history.replaceState({}, "", "/");
    const requestedUrls: string[] = [];
    const baseImpl = fetchMock.getMockImplementation()!;
    fetchMock.mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      requestedUrls.push(url);
      return baseImpl(input, init);
    });

    const user = userEvent.setup();
    render(<App />);
    const nav = within(screen.getByRole("navigation", { name: "주 메뉴" }));

    await user.click(nav.getByRole("button", { name: "분석 뷰어" }));

    expect(await screen.findByTestId("analysis-empty-state")).toBeInTheDocument();
    expect(requestedUrls).not.toContain("/api/sessions/preview");
    expect(window.location.pathname).toBe("/sessions");

    await user.click(screen.getByRole("button", { name: "영상 업로드 & 분석하기" }));
    expect(window.location.pathname).toBe("/upload");
    expect(await screen.findByTestId("upload-dropzone")).toBeInTheDocument();
  });

  it("auto-selects latest completed session when clicking 분석 뷰어 from calendar", async () => {
    window.history.replaceState({}, "", "/");
    const requestedUrls: string[] = [];
    const baseImpl = fetchMock.getMockImplementation()!;
    fetchMock.mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      requestedUrls.push(url);
      if (url === "/api/sessions") {
        return new Response(JSON.stringify([SAMPLE_SESSION]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return baseImpl(input, init);
    });

    const user = userEvent.setup();
    render(<App />);
    const nav = within(screen.getByRole("navigation", { name: "주 메뉴" }));

    await user.click(nav.getByRole("button", { name: "분석 뷰어" }));

    expect(await screen.findByRole("heading", { name: /홍길동.*청프로/ })).toBeInTheDocument();
    expect(requestedUrls).not.toContain("/api/sessions/preview");
    expect(window.location.pathname).toBe("/sessions/sess-nav-1");
  });
});
