import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AnalysisPage } from "./AnalysisPage";
import type { PosesResponse, SessionDetailResponse } from "../types/api";

const SAMPLE_DETAIL: SessionDetailResponse = {
  session: {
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
    width: 1280,
    height: 720,
    red_profile_id: null,
    blue_profile_id: null,
    red_display_name: "홍프로",
    blue_display_name: "청프로",
    primary_corner: "Red",
    ring_preset_id: null,
    calibration_json: null,
    pose_cache_path: "/poses/sess-1.bpose",
    pose_model_id: "yolo26n-pose",
    status: "completed",
    created_at: "2026-12-28T10:00:00Z",
  },
  rounds: [
    {
      id: "r1",
      round_number: 1,
      label: "1R",
      start_ms: 0,
      end_ms: 180000,
      is_partial: false,
      detect_source: "audio_bell",
      confidence: 0.95,
      corner_swapped: false,
    },
  ],
  round_metrics: [
    {
      round_id: "r1",
      corner: "Red",
      punch_total: 24,
      punches_per_min: 18,
      punch_breakdown: { Jab: 12, Cross: 8, Hook: 4 },
      wrist_speed_avg_mps: 4.5,
      wrist_speed_max_mps: 7.2,
      speed_unit: "m/s",
      distance_moved_m: 42.5,
      center_control_pct: 58.0,
      range_dist_pct: [20, 45, 35],
      guard_keep_pct: 79.0,
      guard_drop_count: 3,
      recoil_avg_ms: 220,
      slip_weave_count: 5,
      near_exchange_rate: 62.0,
      fatigue_delta_pct: null,
      offense_score: 74.5,
      defense_score: 78.2,
      total_score: 76.4,
      score_breakdown: {
        has_data: true,
        offense: {
          near_exchange_norm: 62,
          diversity_entropy: 60,
          activity_rate_norm: 60,
          speed_recoil_norm: 70,
          ring_control_norm: 58,
          speed_norm: 56,
          recoil_norm: 82,
          weights: {
            near_exchange_norm: 0.3,
            diversity_entropy: 0.2,
            activity_rate_norm: 0.2,
            speed_recoil_norm: 0.15,
            ring_control_norm: 0.15,
          },
          score: 74.5,
        },
        defense: {
          guard_keep_pct: 79,
          evasion_norm: 50,
          exposure_pct: 18,
          corner_trapped_pct: 10,
          guard_eval_frames: 100,
          exposure_eval_frames: 40,
          weights: {
            guard_keep_pct: 0.3,
            evasion_norm: 0.25,
            non_exposure: 0.25,
            non_corner_trapped: 0.2,
          },
          score: 78.2,
        },
      },
      confidence: "High",
    },
    {
      round_id: "r1",
      corner: "Blue",
      punch_total: 20,
      punches_per_min: 15,
      punch_breakdown: { Jab: 10, Cross: 6, Uppercut: 4 },
      wrist_speed_avg_mps: 4.1,
      wrist_speed_max_mps: 6.8,
      speed_unit: "m/s",
      distance_moved_m: 38.0,
      center_control_pct: 42.0,
      range_dist_pct: [20, 45, 35],
      guard_keep_pct: 74.0,
      guard_drop_count: 4,
      recoil_avg_ms: 260,
      slip_weave_count: 4,
      near_exchange_rate: 55.0,
      fatigue_delta_pct: null,
      offense_score: 69.0,
      defense_score: 71.5,
      total_score: 70.3,
      score_breakdown: {},
      confidence: "High",
    },
  ],
  key_events: [
    {
      id: "ev-1",
      round_id: "r1",
      corner: "Red",
      event_type: "guard_drop",
      start_ms: 12000,
      end_ms: 13500,
      peak_ms: 12600,
      metric_value: 1,
      severity: "high",
      summary_hint: "왼손 가드 드롭",
      keyframe_path: null,
    },
  ],
  active_report: {
    id: "rep-1",
    tenant_id: "local",
    session_id: "sess-1",
    provider_id: "ollama",
    model_name: "gemma4:e4b",
    inference_params_json: "{}",
    raw_think_excerpt: null,
    language_check_passed: true,
    is_active: true,
    created_at: "2026-12-28T10:00:00Z",
    report: {
      schema_version: 1,
      red: {
        corner: "Red",
        summary_ko: "홍팀 종합 분석",
        offense_review_ko: "공격 좋음",
        defense_review_ko: "가드 복귀 보완",
        strengths: [],
        weaknesses: [
          {
            title_ko: "가드 드롭 발생",
            detail_ko: "오른손 교차 직후",
            solution_ko: "턱선 유지",
            event_ids: ["ev-1"],
          },
        ],
        drills: [],
        missions: [],
        role_model_ids: [],
      },
      blue: {
        corner: "Blue",
        summary_ko: "청팀 종합 분석",
        offense_review_ko: "카운터 우수",
        defense_review_ko: "거리 유지 필요",
        strengths: [],
        weaknesses: [],
        drills: [],
        missions: [],
        role_model_ids: [],
      },
    },
  },
  missions: [],
};

const SAMPLE_POSES: PosesResponse = {
  header: {
    version: 1,
    fps: 30,
    width: 1280,
    height: 720,
    model_id: "yolo26n-pose",
    frame_count: 2,
    ring_json: "{}",
  },
  frames: [
    { frame_idx: 0, pts_ms: 0, persons: [] },
    { frame_idx: 1, pts_ms: 10000, persons: [] },
  ],
};

describe("AnalysisPage", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
    vi.spyOn(HTMLMediaElement.prototype, "play").mockImplementation(() =>
      Promise.resolve(),
    );
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {});
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("loads session/poses/role-models, handles scene jump to SkeletonPlayer, and reloads after corner swap and round save", async () => {
    let detailCalls = 0;
    let posesCalls = 0;

    fetchMock.mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/sessions/sess-1") {
        detailCalls += 1;
        return Promise.resolve(
          new Response(JSON.stringify(SAMPLE_DETAIL), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/sessions/sess-1/poses") {
        posesCalls += 1;
        return Promise.resolve(
          new Response(JSON.stringify(SAMPLE_POSES), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/role-models") {
        return Promise.resolve(
          new Response(JSON.stringify([]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/sessions/sess-1/swap-corners" && init?.method === "POST") {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              session_id: "sess-1",
              from_ms: 0,
              rounds: SAMPLE_DETAIL.rounds,
              round_metrics: SAMPLE_DETAIL.round_metrics,
              key_events: SAMPLE_DETAIL.key_events,
              heatmap_grid_red: [],
              heatmap_grid_blue: [],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      if (url === "/api/sessions/sess-1/rounds" && init?.method === "PATCH") {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              session_id: "sess-1",
              rounds: SAMPLE_DETAIL.rounds,
              round_metrics: SAMPLE_DETAIL.round_metrics,
              key_events: SAMPLE_DETAIL.key_events,
              heatmap_grid_red: [],
              heatmap_grid_blue: [],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify({}), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });

    const user = userEvent.setup();
    render(<AnalysisPage sessionId="sess-1" />);

    expect(await screen.findByText("홍팀 종합 분석")).toBeInTheDocument();
    expect(screen.getByText("76.4")).toBeInTheDocument();
    expect(screen.getByText("70.3")).toBeInTheDocument();
    expect(detailCalls).toBe(1);
    expect(posesCalls).toBe(1);

    const video = screen.getByTestId("skeleton-video") as HTMLVideoElement;
    Object.defineProperty(video, "currentTime", {
      value: 0,
      writable: true,
      configurable: true,
    });
    Object.defineProperty(video, "readyState", {
      value: 1,
      writable: true,
      configurable: true,
    });

    // Scene jump from CoachingPanel -> SkeletonPlayer (-2s @ 0.5x => 10000ms)
    await user.click(screen.getByRole("button", { name: /장면 재생/ }));
    expect(Math.round(video.currentTime * 1000)).toBe(10000);
    expect(video.playbackRate).toBe(0.5);

    // Corner swap reloads session detail + poses
    await user.click(screen.getByRole("button", { name: /홍↔청/ }));
    await waitFor(() => {
      expect(detailCalls).toBe(2);
      expect(posesCalls).toBe(2);
    });

    // Round save reloads session detail + poses
    await user.click(screen.getByRole("button", { name: "라운드 저장" }));
    await waitFor(() => {
      expect(detailCalls).toBe(3);
      expect(posesCalls).toBe(3);
    });
  });

  it("tolerates 404 POSE_CACHE_MISSING and ignores stale slow responses from older reloads", async () => {
    let detailCall = 0;
    let resolveFirstDetail: ((res: Response) => void) | null = null;

    fetchMock.mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/sessions/sess-1") {
        detailCall += 1;
        if (detailCall === 2) {
          return new Promise<Response>((resolve) => {
            resolveFirstDetail = resolve;
          });
        }
        const summary = detailCall === 3 ? "최신 리로드 요약" : "초기 요약";
        const body = {
          ...SAMPLE_DETAIL,
          active_report: {
            ...SAMPLE_DETAIL.active_report!,
            report: {
              ...SAMPLE_DETAIL.active_report!.report,
              red: { ...SAMPLE_DETAIL.active_report!.report.red, summary_ko: summary },
            },
          },
        };
        return Promise.resolve(
          new Response(JSON.stringify(body), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/sessions/sess-1/poses") {
        return Promise.resolve(
          new Response(
            JSON.stringify({ code: "POSE_CACHE_MISSING", error: "Missing .bpose" }),
            { status: 404, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      if (url === "/api/role-models") {
        return Promise.resolve(
          new Response(JSON.stringify([]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (
        (url === "/api/sessions/sess-1/swap-corners" && init?.method === "POST") ||
        (url === "/api/sessions/sess-1/rounds" && init?.method === "PATCH")
      ) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              session_id: "sess-1",
              from_ms: 0,
              rounds: SAMPLE_DETAIL.rounds,
              round_metrics: SAMPLE_DETAIL.round_metrics,
              key_events: SAMPLE_DETAIL.key_events,
              heatmap_grid_red: [],
              heatmap_grid_blue: [],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify({}), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });

    const user = userEvent.setup();
    render(<AnalysisPage sessionId="sess-1" />);

    expect(await screen.findByText("초기 요약")).toBeInTheDocument();
    expect(screen.getByText(/포즈 캐시\(\.bpose\)가 없어/)).toBeInTheDocument();

    // Trigger slow reload #2 via swap, then fast reload #3 via round save
    await user.click(screen.getByRole("button", { name: /홍↔청/ }));
    await waitFor(() => expect(detailCall).toBe(2));

    await user.click(screen.getByRole("button", { name: "라운드 저장" }));
    expect(await screen.findByText("최신 리로드 요약")).toBeInTheDocument();

    // Now resolve stale reload #2 with old content -> must NOT overwrite reload #3
    resolveFirstDetail!(
      new Response(
        JSON.stringify({
          ...SAMPLE_DETAIL,
          active_report: {
            ...SAMPLE_DETAIL.active_report!,
            report: {
              ...SAMPLE_DETAIL.active_report!.report,
              red: { ...SAMPLE_DETAIL.active_report!.report.red, summary_ko: "오래된 응답" },
            },
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    await new Promise((r) => setTimeout(r, 20));
    expect(screen.getByText("최신 리로드 요약")).toBeInTheDocument();
    expect(screen.queryByText("오래된 응답")).not.toBeInTheDocument();
  });

  it("attaches active job progress bar automatically and reloads detail when completed", async () => {
    const instances: Array<{
      url: string;
      onmessage: ((ev: MessageEvent) => void) | null;
      close: () => void;
    }> = [];
    class MockWs {
      url: string;
      onopen: ((ev: Event) => void) | null = null;
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: ((ev: Event) => void) | null = null;
      onclose: ((ev: CloseEvent) => void) | null = null;
      close = vi.fn();
      constructor(url: string) {
        this.url = url;
        instances.push(this);
      }
    }
    vi.stubGlobal("WebSocket", MockWs as unknown as typeof WebSocket);

    let detailCalls = 0;
    fetchMock.mockImplementation((input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/sessions/sess-1") {
        detailCalls += 1;
        return Promise.resolve(
          new Response(JSON.stringify(SAMPLE_DETAIL), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/sessions/sess-1/poses") {
        return Promise.resolve(
          new Response(JSON.stringify(SAMPLE_POSES), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/role-models") {
        return Promise.resolve(
          new Response(JSON.stringify([]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/jobs?session_id=sess-1&active_only=true") {
        return Promise.resolve(
          new Response(
            JSON.stringify([
              {
                job_id: "job-active-1",
                session_id: "sess-1",
                kind: "analyze",
                stage: "TrackingPose",
                progress_pct: 55,
                eta_sec: 12,
                message: "포즈 분석 진행 중",
                cancelled: false,
              },
            ]),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify({}), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });

    render(<AnalysisPage sessionId="sess-1" />);
    expect(await screen.findByText("55%")).toBeInTheDocument();
    expect(screen.getByText("포즈 추적")).toBeInTheDocument();
    expect(detailCalls).toBe(1);

    await waitFor(() => {
      expect(instances.some((w) => w.url.includes("job_id=job-active-1"))).toBe(true);
    });
    const ws = instances.find((w) => w.url.includes("job_id=job-active-1"))!;
    ws.onmessage?.(
      new MessageEvent("message", {
        data: JSON.stringify({
          job_id: "job-active-1",
          session_id: "sess-1",
          stage: "Completed",
          progress_pct: 100,
          eta_sec: 0,
          message: "완료",
        }),
      }),
    );
    await waitFor(() => expect(detailCalls).toBe(2));
  });

  it("treats sessionId='preview' as unset, checks /api/sessions, and renders empty state when empty", async () => {
    const requestedUrls: string[] = [];
    const onNavigateUpload = vi.fn();

    fetchMock.mockImplementation((input) => {
      const url = typeof input === "string" ? input : input.toString();
      requestedUrls.push(url);
      if (url === "/api/sessions") {
        return Promise.resolve(
          new Response(JSON.stringify([]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify({ code: "NOT_FOUND", error: url }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });

    const user = userEvent.setup();
    render(
      <AnalysisPage sessionId="preview" onNavigateUpload={onNavigateUpload} />,
    );

    expect(await screen.findByTestId("analysis-empty-state")).toBeInTheDocument();
    expect(requestedUrls).not.toContain("/api/sessions/preview");
    await user.click(screen.getByRole("button", { name: "영상 업로드 & 분석하기" }));
    expect(onNavigateUpload).toHaveBeenCalledTimes(1);
  });

  it("uses 2-column sidebar tabs (coaching hides unlinked events, scenes filters and seeks, metrics renders heatmaps) and collapses round editor by default", async () => {
    const detailWithExtraEvent: SessionDetailResponse = {
      ...SAMPLE_DETAIL,
      key_events: [
        ...SAMPLE_DETAIL.key_events,
        {
          id: "ev-unlinked",
          round_id: "r1",
          corner: "Red",
          event_type: "punch",
          start_ms: 30000,
          end_ms: 31000,
          peak_ms: 30400,
          metric_value: 5.5,
          severity: "low",
          summary_hint: "연결되지 않은 잽 이벤트",
          keyframe_path: null,
        },
      ],
    };

    fetchMock.mockImplementation((input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/sessions/sess-1") {
        return Promise.resolve(
          new Response(JSON.stringify(detailWithExtraEvent), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/sessions/sess-1/poses") {
        return Promise.resolve(
          new Response(JSON.stringify(SAMPLE_POSES), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/role-models") {
        return Promise.resolve(
          new Response(JSON.stringify([]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });

    const user = userEvent.setup();
    render(<AnalysisPage sessionId="sess-1" />);

    // Default tab is 코칭 리포트; unlinked events are hidden there
    expect(await screen.findByText("홍팀 종합 분석")).toBeInTheDocument();
    expect(screen.queryByText("기타 감지된 핵심 이벤트")).not.toBeInTheDocument();
    expect(screen.queryByText("연결되지 않은 잽 이벤트")).not.toBeInTheDocument();

    // Round timeline editor inputs are collapsed by default and open via 경계 편집
    expect(screen.queryByLabelText("1R 종료 (초)")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "경계 편집" }));
    expect(screen.getByLabelText("1R 종료 (초)")).toBeInTheDocument();

    // Video setup for scene seek verification
    const video = screen.getByTestId("skeleton-video") as HTMLVideoElement;
    Object.defineProperty(video, "currentTime", {
      value: 0,
      writable: true,
      configurable: true,
    });
    Object.defineProperty(video, "readyState", {
      value: 1,
      writable: true,
      configurable: true,
    });

    // Switch to 핵심 장면 tab -> shows unlinked event and jumps video (-2s @ 0.5x)
    await user.click(screen.getByRole("tab", { name: /핵심 장면/ }));
    expect(screen.getByText("연결되지 않은 잽 이벤트")).toBeInTheDocument();
    const unlinkedPlay = screen
      .getByTestId("scene-event-ev-unlinked")
      .querySelector("button");
    expect(unlinkedPlay).not.toBeNull();
    await user.click(unlinkedPlay!);
    expect(Math.round(video.currentTime * 1000)).toBe(28000);
    expect(video.playbackRate).toBe(0.5);

    // Score strip CTA switches right sidebar to 상세 지표 tab with heatmaps
    await user.click(screen.getByRole("button", { name: "상세 지표 →" }));
    expect(screen.getByRole("tab", { name: "상세 지표" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    expect(screen.getByText("홍·청 대칭 지표 비교")).toBeInTheDocument();
  });

  it("switches to 동영상 대시보드 mode and jumps back into 영상 워크벤치 when clicking a dashboard scene", async () => {
    fetchMock.mockImplementation((input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/sessions/sess-1") {
        return Promise.resolve(
          new Response(JSON.stringify(SAMPLE_DETAIL), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/sessions/sess-1/poses") {
        return Promise.resolve(
          new Response(JSON.stringify(SAMPLE_POSES), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });

    const user = userEvent.setup();
    render(<AnalysisPage sessionId="sess-1" />);

    expect(await screen.findByText("홍팀 종합 분석")).toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "동영상 대시보드" }));
    expect(screen.getByTestId("video-dashboard")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "홍·청 6대 능력치 레이더 차트" })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /장면 보기 \(0:12\.0\)/ }));
    expect(screen.queryByTestId("video-dashboard")).not.toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "영상 워크벤치" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    expect(screen.getByTestId("skeleton-video")).toBeInTheDocument();
  });
});
