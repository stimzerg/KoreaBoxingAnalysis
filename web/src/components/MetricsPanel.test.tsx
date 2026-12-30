import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { MetricsPanel } from "./MetricsPanel";
import type { PoseFrame, RoundMetrics, RoundSegment } from "../types/api";

const ROUNDS: RoundSegment[] = [
  {
    id: "r1",
    round_number: 1,
    label: "1R",
    start_ms: 0,
    end_ms: 60000,
    is_partial: false,
    detect_source: "audio_bell",
    confidence: 0.95,
    corner_swapped: false,
  },
  {
    id: "r2",
    round_number: 2,
    label: "2R",
    start_ms: 90000,
    end_ms: 150000,
    is_partial: false,
    detect_source: "audio_bell",
    confidence: 0.96,
    corner_swapped: false,
  },
];

function makeMetrics(
  roundId: string,
  corner: "Red" | "Blue",
  nearExchange: number,
  guardKeep: number,
  totalScore: number,
  range: [number, number, number],
): RoundMetrics {
  return {
    round_id: roundId,
    corner,
    punch_total: 20,
    punches_per_min: 18,
    punch_breakdown: { Jab: 10, Cross: 10 },
    wrist_speed_avg_mps: 4.0,
    wrist_speed_max_mps: 7.0,
    speed_unit: "m/s",
    distance_moved_m: 30,
    center_control_pct: 55,
    range_dist_pct: range,
    guard_keep_pct: guardKeep,
    guard_drop_count: 2,
    recoil_avg_ms: 210,
    slip_weave_count: 4,
    near_exchange_rate: nearExchange,
    fatigue_delta_pct: roundId === "r2" ? -6.5 : null,
    offense_score: totalScore,
    defense_score: totalScore,
    total_score: totalScore,
    score_breakdown: {
      has_data: true,
      offense: {
        near_exchange_norm: nearExchange,
        diversity_entropy: 50,
        activity_rate_norm: 60,
        speed_recoil_norm: 70,
        ring_control_norm: 55,
        speed_norm: 50,
        recoil_norm: 80,
        weights: {
          near_exchange_norm: 0.3,
          diversity_entropy: 0.2,
          activity_rate_norm: 0.2,
          speed_recoil_norm: 0.15,
          ring_control_norm: 0.15,
        },
        score: totalScore,
      },
      defense: {
        guard_keep_pct: guardKeep,
        evasion_norm: 40,
        exposure_pct: 20,
        corner_trapped_pct: 10,
        guard_eval_frames: 100,
        exposure_eval_frames: 30,
        weights: {
          guard_keep_pct: 0.3,
          evasion_norm: 0.25,
          non_exposure: 0.25,
          non_corner_trapped: 0.2,
        },
        score: totalScore,
      },
      total_weights: { offense: 0.5, defense: 0.5 },
      total_score: totalScore,
    },
    confidence: "High",
  };
}

function makePose(ptsMs: number, redX: number, blueX: number): PoseFrame {
  const mk = (x: number) =>
    Array.from({ length: 17 }, (_, i) => ({
      x: x + (i === 15 || i === 16 ? 0 : 1),
      y: 200,
      conf: 0.9,
    }));
  return {
    frame_idx: ptsMs,
    pts_ms: ptsMs,
    persons: [
      { corner: "Red", track_id: 1, bbox: [0, 0, 50, 100], conf: 0.9, kpts: mk(redX), smooth_kpts: mk(redX) },
      { corner: "Blue", track_id: 2, bbox: [0, 0, 50, 100], conf: 0.9, kpts: mk(blueX), smooth_kpts: mk(blueX) },
    ],
  };
}

describe("MetricsPanel", () => {
  it("averages score_breakdown sub-scores for 전체 평균, renders fatigue curve and range bar, and scopes client heatmap to selected round", async () => {
    const metrics: RoundMetrics[] = [
      makeMetrics("r1", "Red", 40, 60, 60, [20, 50, 30]),
      makeMetrics("r2", "Red", 80, 90, 80, [40, 30, 30]),
      makeMetrics("r1", "Blue", 50, 70, 65, [20, 50, 30]),
      makeMetrics("r2", "Blue", 70, 80, 75, [40, 30, 30]),
    ];
    const poses: PoseFrame[] = [
      makePose(1000, 10, 90),
      makePose(100000, 50, 50),
    ];

    const user = userEvent.setup();
    render(
      <MetricsPanel
        rounds={ROUNDS}
        roundMetrics={metrics}
        redDisplayName="홍프로"
        blueDisplayName="청프로"
        poses={poses}
      />,
    );

    // Whole-session heatmap scope label
    expect(screen.getByTestId("heatmap-scope-note")).toHaveTextContent("전체 세션 포즈 기준");

    // Fatigue SVG curve present with 1R and 2R labels
    expect(screen.getByRole("img", { name: "라운드별 체력 및 점수 곡선" })).toBeInTheDocument();

    // Expand score breakdown and verify Red averaged sub-scores: (40+80)/2=60.0 and (60+90)/2=75.0 (NOT R2's 80/90!)
    await user.click(screen.getByRole("button", { name: /점수 가중치 펼치기/ }));
    expect(screen.getAllByText(/근접 공방\(30%\): 60\.0/).length).toBeGreaterThanOrEqual(2); // Red avg 60, Blue avg 60
    expect(screen.getAllByText(/가드 유지\(30%\): 75\.0/).length).toBeGreaterThanOrEqual(2); // Red avg 75, Blue avg 75

    // Range bar legend reflects averaged [30, 40, 30]
    expect(screen.getAllByText("근거리 30%").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("중거리 40%").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("원거리 30%").length).toBeGreaterThanOrEqual(1);

    // Filter to 1R -> heatmap scope updates and R1 sub-scores display (40.0 / 60.0)
    await user.click(screen.getByRole("button", { name: "1R" }));
    expect(screen.getByTestId("heatmap-scope-note")).toHaveTextContent("1R 포즈 기준");
    expect(screen.getByText(/근접 공방\(30%\): 40\.0/)).toBeInTheDocument();
    expect(screen.getByText(/가드 유지\(30%\): 60\.0/)).toBeInTheDocument();

    // In 1R only 1 pose exists for Red, so heatmap grid total count is 1 (not 2)
    const redGrid = screen.getByRole("img", { name: "홍프로 링 컨트롤 6x6 히트맵" });
    expect(redGrid.textContent?.trim()).toBe("1");
  });

  it("scales normalized [0..1] calibration corners against pixel pose dimensions instead of collapsing to cell [5][5]", async () => {
    const { computeHeatmapGridsFromPoses } = await import("./MetricsPanel");
    const calib = {
      corners: [
        { x: 0.1, y: 0.1 },
        { x: 0.9, y: 0.1 },
        { x: 0.9, y: 0.9 },
        { x: 0.1, y: 0.9 },
      ] as [
        { x: number; y: number },
        { x: number; y: number },
        { x: number; y: number },
        { x: number; y: number },
      ],
      width_m: 5.5,
      height_m: 5.5,
      red_post: { x: 0.1, y: 0.1 },
      blue_post: { x: 0.9, y: 0.9 },
    };
    const mk = (x: number, y: number) =>
      Array.from({ length: 17 }, () => ({ x, y, conf: 0.9 }));
    const poses: PoseFrame[] = [
      {
        frame_idx: 0,
        pts_ms: 0,
        persons: [
          {
            corner: "Red",
            track_id: 1,
            bbox: [200, 100, 320, 300],
            conf: 0.9,
            kpts: mk(260, 200),
            smooth_kpts: mk(260, 200),
          },
          {
            corner: "Blue",
            track_id: 2,
            bbox: [820, 350, 940, 550],
            conf: 0.9,
            kpts: mk(880, 450),
            smooth_kpts: mk(880, 450),
          },
        ],
      },
    ];

    const grids = computeHeatmapGridsFromPoses(poses, calib, 1280, 720);
    // Red (260, 200) inside [128..1152] x [72..648] -> nx~0.129 -> col 0, ny~0.222 -> row 1
    expect(grids.red[1]![0]).toBe(1);
    expect(grids.red[5]![5]).toBe(0);
    // Blue (880, 450) -> nx~0.734 -> col 4, ny~0.656 -> row 3
    expect(grids.blue[3]![4]).toBe(1);
    expect(grids.blue[5]![5]).toBe(0);
  });
});
