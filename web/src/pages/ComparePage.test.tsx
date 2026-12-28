import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { SessionDetailResponse, SessionRow } from "../types/api";
import { ComparePage } from "./ComparePage";

const SESSIONS: SessionRow[] = [
  {
    id: "sess-old",
    tenant_id: "local",
    owner_user_id: null,
    video_path: "/v/old.mp4",
    proxy_path: null,
    video_hash: null,
    recorded_date: "2026-10-01",
    date_source: "Filename",
    duration_ms: 180000,
    fps: 30,
    width: 1280,
    height: 720,
    red_profile_id: "p1",
    blue_profile_id: null,
    red_display_name: "김철수",
    blue_display_name: "청프로",
    primary_corner: "Red",
    ring_preset_id: null,
    calibration_json: null,
    pose_cache_path: "/p/old.bpose",
    pose_model_id: "yolo26n-pose",
    status: "completed",
    created_at: "2026-10-01T10:00:00Z",
  },
  {
    id: "sess-new",
    tenant_id: "local",
    owner_user_id: null,
    video_path: "/v/new.mp4",
    proxy_path: null,
    video_hash: null,
    recorded_date: "2026-11-15",
    date_source: "Filename",
    duration_ms: 180000,
    fps: 30,
    width: 1280,
    height: 720,
    red_profile_id: "p1",
    blue_profile_id: null,
    red_display_name: "김철수",
    blue_display_name: "청프로",
    primary_corner: "Red",
    ring_preset_id: null,
    calibration_json: null,
    pose_cache_path: null,
    pose_model_id: "rtmpose-m",
    status: "completed",
    created_at: "2026-11-15T10:00:00Z",
  },
];

function makeDetail(
  session: SessionRow,
  total: number,
  guardKeep: number,
  guardDrop: number,
  recoilMs: number,
): SessionDetailResponse {
  return {
    session,
    rounds: [
      {
        id: `${session.id}-r1`,
        round_number: 1,
        label: "1라운드",
        start_ms: 0,
        end_ms: 180000,
        is_partial: false,
        detect_source: "auto",
        confidence: 0.9,
        corner_swapped: false,
      },
    ],
    round_metrics: [
      {
        round_id: `${session.id}-r1`,
        corner: "Red",
        punch_total: 24,
        punches_per_min: 8,
        punch_breakdown: { Jab: 12, Cross: 6, Hook: 3, Uppercut: 1, Body: 2 },
        wrist_speed_avg_mps: 6.2,
        wrist_speed_max_mps: 10.5,
        speed_unit: "m/s",
        distance_moved_m: 130,
        center_control_pct: 55,
        range_dist_pct: [30, 50, 20],
        guard_keep_pct: guardKeep,
        guard_drop_count: guardDrop,
        recoil_avg_ms: recoilMs,
        slip_weave_count: 5,
        near_exchange_rate: 0.4,
        fatigue_delta_pct: -3,
        offense_score: total - 2,
        defense_score: total + 2,
        total_score: total,
        score_breakdown: { has_data: true },
        confidence: "High",
      },
      {
        round_id: `${session.id}-r1`,
        corner: "Blue",
        punch_total: 18,
        punches_per_min: 6,
        punch_breakdown: { Jab: 9, Cross: 5, Hook: 2, Uppercut: 1, Body: 1 },
        wrist_speed_avg_mps: 5.8,
        wrist_speed_max_mps: 9.8,
        speed_unit: "m/s",
        distance_moved_m: 115,
        center_control_pct: 45,
        range_dist_pct: [30, 50, 20],
        guard_keep_pct: 64,
        guard_drop_count: 7,
        recoil_avg_ms: 300,
        slip_weave_count: 3,
        near_exchange_rate: 0.35,
        fatigue_delta_pct: -5,
        offense_score: 64,
        defense_score: 62,
        total_score: 63,
        score_breakdown: { has_data: true },
        confidence: "High",
      },
    ],
    key_events: [],
    active_report: null,
    missions:
      session.id === "sess-old"
        ? [
            {
              id: "m1",
              tenant_id: "local",
              session_id: "sess-old",
              profile_id: "p1",
              corner: "Red",
              title: "가드 드롭 줄이기",
              metric_key: "guard_drop_rate",
              operator: "Lte",
              target_value: 3,
              baseline_value: 6,
              eval_session_id: "sess-new",
              eval_value: 2,
              status: "achieved",
              created_at: "2026-10-01T10:00:00Z",
            },
          ]
        : [],
  };
}

describe("ComparePage", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/sessions") {
          return new Response(JSON.stringify(SESSIONS), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        if (url === "/api/sessions/sess-old") {
          return new Response(JSON.stringify(makeDetail(SESSIONS[0]!, 70, 70, 6, 280)), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        if (url === "/api/sessions/sess-new") {
          return new Response(JSON.stringify(makeDetail(SESSIONS[1]!, 80, 82, 2, 210)), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        if (url === "/api/sessions/sess-old/poses") {
          return new Response(
            JSON.stringify({
              header: {
                version: 1,
                fps: 30,
                width: 1280,
                height: 720,
                model_id: "yolo26n-pose",
                frame_count: 0,
                ring_json: "{}",
              },
              frames: [],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (url === "/api/sessions/sess-new/poses") {
          return new Response(JSON.stringify({ code: "NOT_FOUND", error: "missing" }), {
            status: 404,
            headers: { "Content-Type": "application/json" },
          });
        }
        return new Response("{}", { status: 404 });
      }),
    );
  });

  it("loads default pair, computes positive/negative deltas, handles missing poses, and swaps sides", async () => {
    const user = userEvent.setup();
    render(<ComparePage />);

    // Verify improved deltas (including lower_is_better guard_drop & recoil)
    const kpiStrip = await screen.findByLabelText("핵심 지표 변화량");
    expect(within(kpiStrip).getAllByText("개선 +10.0점")).toHaveLength(3);
    expect(within(kpiStrip).getByText("개선 +12.0%")).toBeInTheDocument();
    expect(within(kpiStrip).getByText("개선 -4.0회")).toBeInTheDocument();
    expect(within(kpiStrip).getByText("개선 -70ms")).toBeInTheDocument();

    // Missing .bpose fallback notice displayed cleanly
    expect(screen.getByText(/After 세션의 포즈 캐시\(\.bpose\)가 없어/)).toBeInTheDocument();

    // Mission progression visible
    expect(screen.getByText("가드 드롭 줄이기")).toBeInTheDocument();
    expect(screen.getByText("달성")).toBeInTheDocument();

    // Swap Before <-> After flips delta signs
    await user.click(screen.getByRole("button", { name: /Before ↔ After 교체/ }));
    await waitFor(() => {
      expect(within(kpiStrip).getAllByText("하락 -10.0점")).toHaveLength(3);
    });
    expect(within(kpiStrip).getByText("하락 +4.0회")).toBeInTheDocument();

    // Sync offset toggle & frame step controls work
    await user.click(screen.getByRole("button", { name: "동기화 오프셋 고정" }));
    expect(screen.getByRole("button", { name: /동기화 오프셋 고정 \(/ })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "+1F" }));
  });
});
