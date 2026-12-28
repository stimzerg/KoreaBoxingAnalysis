import { describe, expect, it } from "vitest";
import type { RoundMetrics, SessionRow } from "../types/api";
import {
  aggregateCornerMetrics,
  buildComparisonDeltas,
  pickDefaultComparePair,
} from "./compareMetrics";

function makeMetrics(overrides: Partial<RoundMetrics> = {}): RoundMetrics {
  return {
    round_id: "r1",
    corner: "Red",
    punch_total: 20,
    punches_per_min: 10,
    punch_breakdown: { Jab: 10, Cross: 6, Hook: 2, Uppercut: 1, Body: 1 },
    wrist_speed_avg_mps: 5.5,
    wrist_speed_max_mps: 9.2,
    speed_unit: "m/s",
    distance_moved_m: 120,
    center_control_pct: 52,
    range_dist_pct: [30, 50, 20],
    guard_keep_pct: 70,
    guard_drop_count: 6,
    recoil_avg_ms: 280,
    slip_weave_count: 4,
    near_exchange_rate: 0.4,
    fatigue_delta_pct: -4,
    offense_score: 70,
    defense_score: 68,
    total_score: 69,
    score_breakdown: { has_data: true },
    confidence: "High",
    ...overrides,
  };
}

function makeSession(overrides: Partial<SessionRow>): SessionRow {
  return {
    id: "s1",
    tenant_id: "local",
    owner_user_id: null,
    video_path: "/v/s1.mp4",
    proxy_path: null,
    video_hash: null,
    recorded_date: "2026-12-01",
    date_source: "Filename",
    duration_ms: 180000,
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
    pose_model_id: "yolo26n-pose",
    status: "completed",
    created_at: "2026-12-01T10:00:00Z",
    ...overrides,
  };
}

describe("compareMetrics", () => {
  it("aggregates metrics across rounds and filters by corner or roundId", () => {
    const metrics: RoundMetrics[] = [
      makeMetrics({ round_id: "r1", corner: "Red", total_score: 70, punch_total: 20, guard_drop_count: 6 }),
      makeMetrics({
        round_id: "r2",
        corner: "Red",
        total_score: 80,
        punch_total: 30,
        guard_drop_count: 2,
        wrist_speed_max_mps: 11.4,
        punch_breakdown: { Jab: 14, Cross: 8, Hook: 4, Uppercut: 2, Body: 2 },
      }),
      makeMetrics({ round_id: "r1", corner: "Blue", total_score: 60, punch_total: 10 }),
    ];

    const redAll = aggregateCornerMetrics(metrics, "Red");
    expect(redAll).not.toBeNull();
    expect(redAll!.roundCount).toBe(2);
    expect(redAll!.total_score).toBeCloseTo(75);
    expect(redAll!.punch_total).toBe(50);
    expect(redAll!.guard_drop_count).toBeCloseTo(4);
    expect(redAll!.wrist_speed_max_mps).toBeCloseTo(11.4);
    expect(redAll!.punch_breakdown.Jab).toBe(24);

    const redR2 = aggregateCornerMetrics(metrics, "Red", "r2");
    expect(redR2!.roundCount).toBe(1);
    expect(redR2!.total_score).toBe(80);
    expect(aggregateCornerMetrics(metrics, "Blue", "r2")).toBeNull();
  });

  it("classifies higher_is_better, lower_is_better, and neutral metric deltas accurately", () => {
    const before = aggregateCornerMetrics([makeMetrics()], "Red")!;
    const after = aggregateCornerMetrics(
      [
        makeMetrics({
          total_score: 78.5,
          offense_score: 65.0, // regressed
          defense_score: 68.0, // unchanged
          guard_keep_pct: 82.0,
          guard_drop_count: 2, // lower is better -> improved!
          recoil_avg_ms: 210, // lower is better -> improved!
          punches_per_min: 14.2, // neutral -> info
        }),
      ],
      "Red",
    )!;

    const deltas = buildComparisonDeltas(before, after);
    const byKey = new Map(deltas.map((d) => [d.key, d]));

    expect(byKey.get("total_score")?.trend).toBe("improved");
    expect(byKey.get("total_score")?.formattedDelta).toBe("+9.5점");
    expect(byKey.get("offense_score")?.trend).toBe("regressed");
    expect(byKey.get("offense_score")?.formattedDelta).toBe("-5.0점");
    expect(byKey.get("defense_score")?.trend).toBe("unchanged");
    expect(byKey.get("guard_drop_count")?.trend).toBe("improved");
    expect(byKey.get("guard_drop_count")?.formattedDelta).toBe("-4.0회");
    expect(byKey.get("recoil_avg_ms")?.trend).toBe("improved");
    expect(byKey.get("recoil_avg_ms")?.formattedDelta).toBe("-70ms");
    expect(byKey.get("punches_per_min")?.trend).toBe("info");
  });

  it("picks chronological default pair preferring matching named boxers", () => {
    const sessions: SessionRow[] = [
      makeSession({ id: "s-old-kim", recorded_date: "2026-10-01", red_display_name: "김철수" }),
      makeSession({ id: "s-mid-other", recorded_date: "2026-10-15", red_display_name: "이영수" }),
      makeSession({ id: "s-new-kim", recorded_date: "2026-11-01", red_display_name: "김철수" }),
    ];

    expect(pickDefaultComparePair(sessions)).toEqual({
      beforeId: "s-old-kim",
      afterId: "s-new-kim",
    });

    expect(pickDefaultComparePair(sessions, null, "s-mid-other")).toEqual({
      beforeId: "s-old-kim",
      afterId: "s-mid-other",
    });

    expect(pickDefaultComparePair(sessions, "s-old-kim", "s-mid-other")).toEqual({
      beforeId: "s-old-kim",
      afterId: "s-mid-other",
    });

    expect(pickDefaultComparePair([])).toEqual({ beforeId: "", afterId: "" });
  });
});
