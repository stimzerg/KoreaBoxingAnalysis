import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { KeyEvent, RoundMetrics, RoundSegment } from "../types/api";
import {
  EventTimelineChart,
  FactorBreakdownChart,
  HexRadarChart,
  PunchComparisonChart,
  RangeComparisonChart,
  RoundFactorTrendsChart,
} from "./AnalyticsCharts";

const ROUNDS: RoundSegment[] = [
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
  {
    id: "r2",
    round_number: 2,
    label: "2R",
    start_ms: 180000,
    end_ms: 360000,
    is_partial: false,
    detect_source: "audio_bell",
    confidence: 0.95,
    corner_swapped: false,
  },
];

function mkMetrics(
  roundId: string,
  corner: "Red" | "Blue",
  total: number,
  ppm: number,
  guardKeep: number,
  recoil: number,
): RoundMetrics {
  return {
    round_id: roundId,
    corner,
    punch_total: 25,
    punches_per_min: ppm,
    punch_breakdown: { Jab: 12, Cross: 6, Hook: 4, Uppercut: 1, Body: 2 },
    wrist_speed_avg_mps: 4.4,
    wrist_speed_max_mps: 7.5,
    speed_unit: "m/s",
    distance_moved_m: 40,
    center_control_pct: corner === "Red" ? 56 : 44,
    range_dist_pct: [25, 50, 25],
    guard_keep_pct: guardKeep,
    guard_drop_count: 3,
    recoil_avg_ms: recoil,
    slip_weave_count: 4,
    near_exchange_rate: 55,
    fatigue_delta_pct: roundId === "r2" ? -6 : null,
    offense_score: total + 2,
    defense_score: total - 2,
    total_score: total,
    score_breakdown: {
      has_data: true,
      offense: {
        near_exchange_norm: 60,
        diversity_entropy: 55,
        activity_rate_norm: 65,
        speed_recoil_norm: 70,
        ring_control_norm: corner === "Red" ? 56 : 44,
        speed_norm: 62,
        recoil_norm: 78,
        weights: {},
        score: total + 2,
      },
      defense: {
        guard_keep_pct: guardKeep,
        evasion_norm: 50,
        exposure_pct: 20,
        corner_trapped_pct: 12,
        guard_eval_frames: 100,
        exposure_eval_frames: 40,
        weights: {},
        score: total - 2,
      },
    },
    confidence: "High",
  };
}

const EVENTS: KeyEvent[] = [
  {
    id: "ev-1",
    round_id: "r1",
    corner: "Red",
    event_type: "guard_drop",
    start_ms: 15000,
    end_ms: 16000,
    peak_ms: 15400,
    metric_value: 1,
    severity: "high",
    summary_hint: "가드 드롭",
    keyframe_path: null,
  },
  {
    id: "ev-2",
    round_id: "r2",
    corner: "Blue",
    event_type: "combo",
    start_ms: 210000,
    end_ms: 212000,
    peak_ms: 211000,
    metric_value: 3,
    severity: "info",
    summary_hint: "3연타",
    keyframe_path: null,
  },
];

describe("AnalyticsCharts", () => {
  it("renders radar, factor breakdown, punch comparison, and range comparison charts", () => {
    const red = mkMetrics("r1", "Red", 74, 22, 80, 210);
    const blue = mkMetrics("r1", "Blue", 68, 17, 72, 260);

    render(
      <>
        <HexRadarChart
          redMetrics={red}
          blueMetrics={blue}
          redDisplayName="홍프로"
          blueDisplayName="청프로"
        />
        <FactorBreakdownChart
          redMetrics={red}
          blueMetrics={blue}
          redDisplayName="홍프로"
          blueDisplayName="청프로"
        />
        <PunchComparisonChart
          redMetrics={red}
          blueMetrics={blue}
          redDisplayName="홍프로"
          blueDisplayName="청프로"
        />
        <RangeComparisonChart
          redMetrics={red}
          blueMetrics={blue}
          redDisplayName="홍프로"
          blueDisplayName="청프로"
        />
      </>,
    );

    expect(screen.getByRole("img", { name: "홍·청 6대 능력치 레이더 차트" })).toBeInTheDocument();
    expect(screen.getByLabelText("세부 요소별 홍·청 비교 차트")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "펀치 유형별 홍·청 비교 막대 차트" })).toBeInTheDocument();
    expect(screen.getByLabelText("홍프로 교전 거리 분포")).toBeInTheDocument();
  });

  it("supports grid and tabs layouts in RoundFactorTrendsChart", async () => {
    const metrics = [
      mkMetrics("r1", "Red", 70, 20, 78, 220),
      mkMetrics("r2", "Red", 74, 24, 74, 240),
      mkMetrics("r1", "Blue", 66, 18, 72, 250),
      mkMetrics("r2", "Blue", 69, 19, 70, 270),
    ];

    const user = userEvent.setup();
    render(
      <>
        <RoundFactorTrendsChart
          rounds={ROUNDS}
          roundMetrics={metrics}
          redDisplayName="홍프로"
          blueDisplayName="청프로"
          layout="grid"
        />
        <RoundFactorTrendsChart
          rounds={ROUNDS}
          roundMetrics={metrics}
          redDisplayName="홍프로"
          blueDisplayName="청프로"
          layout="tabs"
        />
      </>,
    );

    expect(screen.getByRole("img", { name: "라운드별 종합 점수 추이 차트" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "라운드별 평균 회수 지연 추이 차트" })).toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "중앙 점유율" }));
    expect(screen.getByRole("img", { name: "라운드별 중앙 점유율 추이 차트" })).toBeInTheDocument();
  });

  it("buckets events and calls onSeekToTime when clicking an EventTimelineChart bar", async () => {
    const onSeekToTime = vi.fn();
    const user = userEvent.setup();

    render(
      <EventTimelineChart
        keyEvents={EVENTS}
        rounds={ROUNDS}
        durationMs={360000}
        onSeekToTime={onSeekToTime}
      />,
    );

    await user.click(screen.getByTestId("event-bucket-0"));
    expect(onSeekToTime).toHaveBeenCalledWith(0);

    await user.click(screen.getByTestId("event-bucket-9"));
    expect(onSeekToTime).toHaveBeenCalledTimes(2);
  });
});
