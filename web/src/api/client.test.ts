import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  ApiClientError,
  analyzeSession,
  buildJobsWsUrl,
  cancelJob,
  connectJobsWebSocket,
  createRingPreset,
  createSession,
  getCalendar,
  pickVideoDialog,
  uploadSessionVideo,
} from "./client";
import type { JobEvent } from "../types/api";

class FakeWebSocket {
  static instances: FakeWebSocket[] = [];
  url: string;
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  onclose: ((ev: CloseEvent) => void) | null = null;
  closed = false;

  constructor(url: string) {
    this.url = url;
    FakeWebSocket.instances.push(this);
  }

  close() {
    this.closed = true;
    this.onclose?.(new CloseEvent("close"));
  }

  emitMessage(data: unknown) {
    this.onmessage?.(new MessageEvent("message", { data: JSON.stringify(data) }));
  }
}

describe("api/client", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    FakeWebSocket.instances = [];
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
    vi.stubGlobal("WebSocket", FakeWebSocket as unknown as typeof WebSocket);
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("parses { code, error } envelope into ApiClientError", async () => {
    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          code: "NATIVE_DIALOG_UNSUPPORTED",
          error: "Native file dialog is only available on Windows",
        }),
        { status: 501, headers: { "Content-Type": "application/json" } },
      ),
    );

    await expect(pickVideoDialog()).rejects.toMatchObject({
      name: "ApiClientError",
      status: 501,
      code: "NATIVE_DIALOG_UNSUPPORTED",
      message: "Native file dialog is only available on Windows",
    });

    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          code: "INVALID_VIDEO_PATH",
          error: "Path traversal rejected",
        }),
        { status: 403, headers: { "Content-Type": "application/json" } },
      ),
    );

    try {
      await createSession({ video_path: "../secret.mp4" });
      expect.fail("expected ApiClientError");
    } catch (err) {
      expect(err).toBeInstanceOf(ApiClientError);
      const apiErr = err as ApiClientError;
      expect(apiErr.status).toBe(403);
      expect(apiErr.code).toBe("INVALID_VIDEO_PATH");
      expect(apiErr.message).toBe("Path traversal rejected");
    }
  });

  it("preserves PascalCase enums in request and response payloads", async () => {
    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          id: "sess-1",
          tenant_id: "local",
          owner_user_id: null,
          video_path: "/videos/spar.mp4",
          proxy_path: null,
          video_hash: null,
          recorded_date: "2026-12-28",
          date_source: "Manual",
          duration_ms: 180000,
          fps: 30,
          width: 1920,
          height: 1080,
          red_profile_id: null,
          blue_profile_id: null,
          red_display_name: "홍프로",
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
      ),
    );

    const session = await createSession({
      video_path: "/videos/spar.mp4",
      primary_corner: "Red",
      recorded_date: "2026-12-28",
    });

    expect(session.date_source).toBe("Manual");
    expect(session.primary_corner).toBe("Red");
    const body = JSON.parse(String(fetchMock.mock.calls[0]?.[1]?.body));
    expect(body.primary_corner).toBe("Red");
  });

  it("sends multipart FormData for uploadSessionVideo with PascalCase primary_corner", async () => {
    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          id: "sess-up",
          tenant_id: "local",
          owner_user_id: null,
          video_path: "/data/videos/up.mp4",
          proxy_path: null,
          video_hash: null,
          recorded_date: "2026-12-28",
          date_source: "Manual",
          duration_ms: 0,
          fps: 0,
          width: 0,
          height: 0,
          red_profile_id: null,
          blue_profile_id: null,
          red_display_name: "김복서",
          blue_display_name: "청프로",
          primary_corner: "Blue",
          ring_preset_id: "preset-1",
          calibration_json: null,
          pose_cache_path: null,
          pose_model_id: null,
          status: "registered",
          created_at: "2026-12-28T10:00:00Z",
        }),
        { status: 201, headers: { "Content-Type": "application/json" } },
      ),
    );

    const file = new File(["dummy"], "sparring.mp4", { type: "video/mp4" });
    await uploadSessionVideo({
      file,
      red_display_name: "김복서",
      primary_corner: "Blue",
      ring_preset_id: "preset-1",
      recorded_date: "2026-12-28",
    });

    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe("/api/sessions/upload");
    expect(init?.method).toBe("POST");
    const form = init?.body as FormData;
    expect(form).toBeInstanceOf(FormData);
    expect(form.get("file")).toBe(file);
    expect(form.get("red_display_name")).toBe("김복서");
    expect(form.get("primary_corner")).toBe("Blue");
    expect(form.get("ring_preset_id")).toBe("preset-1");
    expect(form.get("recorded_date")).toBe("2026-12-28");
  });

  it("queries calendar, presets, analyze, and cancel endpoints cleanly", async () => {
    fetchMock
      .mockResolvedValueOnce(
        new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "p1",
            tenant_id: "local",
            name: "1번 링",
            calibration: {
              corners: [
                { x: 0.1, y: 0.2 },
                { x: 0.9, y: 0.2 },
                { x: 0.95, y: 0.9 },
                { x: 0.05, y: 0.9 },
              ],
              width_m: 5.5,
              height_m: 5.5,
              red_post: { x: 0.1, y: 0.2 },
              blue_post: { x: 0.95, y: 0.9 },
            },
            roi_polygon_json: null,
            timer_fingerprint_blob: null,
            created_at: "2026-12-28T00:00:00Z",
            updated_at: "2026-12-28T00:00:00Z",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            job_id: "job-1",
            session_id: "sess-1",
            stage: "Queued",
          }),
          { status: 202, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ job_id: "job-1", cancelled: true }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    await getCalendar("2026-12");
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/api/calendar?month=2026-12");

    const preset = await createRingPreset({
      name: "1번 링",
      calibration: {
        corners: [
          { x: 0.1, y: 0.2 },
          { x: 0.9, y: 0.2 },
          { x: 0.95, y: 0.9 },
          { x: 0.05, y: 0.9 },
        ],
        width_m: 5.5,
        height_m: 5.5,
        red_post: { x: 0.1, y: 0.2 },
        blue_post: { x: 0.95, y: 0.9 },
      },
    });
    expect(preset.id).toBe("p1");

    const enqueued = await analyzeSession("sess-1");
    expect(enqueued.stage).toBe("Queued");

    const cancelled = await cancelJob("job-1");
    expect(cancelled.cancelled).toBe(true);
  });

  it("builds WS URL with filters, delivers JobEvent, reconnects, and cleans up", () => {
    expect(buildJobsWsUrl({ sessionId: "sess-1", jobId: "job-9" })).toMatch(
      /\/api\/ws\/jobs\?session_id=sess-1&job_id=job-9$/,
    );

    const events: JobEvent[] = [];
    const handle = connectJobsWebSocket({
      sessionId: "sess-1",
      onEvent: (ev) => events.push(ev),
    });

    expect(FakeWebSocket.instances).toHaveLength(1);
    FakeWebSocket.instances[0]!.emitMessage({
      job_id: "job-1",
      session_id: "sess-1",
      stage: "TrackingPose",
      progress_pct: 48.5,
      eta_sec: 12,
      message: "포즈 추적 중",
    });

    expect(events).toHaveLength(1);
    expect(events[0]?.stage).toBe("TrackingPose");

    // Simulate unexpected disconnect -> reconnect fires after backoff
    FakeWebSocket.instances[0]!.onclose?.(new CloseEvent("close"));
    vi.advanceTimersByTime(1500);
    expect(FakeWebSocket.instances).toHaveLength(2);

    // Explicit close stops further reconnects
    handle.close();
    vi.advanceTimersByTime(5000);
    expect(FakeWebSocket.instances).toHaveLength(2);
  });
});
