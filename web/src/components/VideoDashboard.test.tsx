import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type {
  CoachingReportRow,
  KeyEvent,
  RoundMetrics,
  RoundSegment,
  SessionRow,
} from "../types/api";
import { VideoDashboard } from "./VideoDashboard";

const SESSION_A: SessionRow = {
  id: "sess-a",
  tenant_id: "local",
  owner_user_id: null,
  video_path: "/videos/a.mp4",
  proxy_path: null,
  video_hash: null,
  recorded_date: "2026-12-28",
  date_source: "Manual",
  duration_ms: 360000,
  fps: 60,
  width: 1920,
  height: 1080,
  red_profile_id: null,
  blue_profile_id: null,
  red_display_name: "홍길동",
  blue_display_name: "박철수",
  primary_corner: "Red",
  ring_preset_id: null,
  calibration_json: null,
  pose_cache_path: null,
  pose_model_id: "yolo26n-pose",
  status: "completed",
  created_at: "2026-12-28T10:00:00Z",
};

const SESSION_B: SessionRow = {
  ...SESSION_A,
  id: "sess-b",
  recorded_date: "2026-12-29",
  red_display_name: "김철수",
  blue_display_name: "이영희",
};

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

const METRICS: RoundMetrics[] = [
  {
    round_id: "r1",
    corner: "Red",
    punch_total: 24,
    punches_per_min: 18,
    punch_breakdown: { Jab: 10, Cross: 8, Hook: 6 },
    wrist_speed_avg_mps: 4.5,
    wrist_speed_max_mps: 7.2,
    speed_unit: "m/s",
    distance_moved_m: 40,
    center_control_pct: 58,
    range_dist_pct: [20, 50, 30],
    guard_keep_pct: 79,
    guard_drop_count: 2,
    recoil_avg_ms: 210,
    slip_weave_count: 5,
    near_exchange_rate: 60,
    fatigue_delta_pct: null,
    offense_score: 76,
    defense_score: 74,
    total_score: 75,
    score_breakdown: {},
    confidence: "High",
  },
  {
    round_id: "r1",
    corner: "Blue",
    punch_total: 20,
    punches_per_min: 15,
    punch_breakdown: { Jab: 8, Cross: 7, Body: 5 },
    wrist_speed_avg_mps: 4.1,
    wrist_speed_max_mps: 6.5,
    speed_unit: "m/s",
    distance_moved_m: 38,
    center_control_pct: 42,
    range_dist_pct: [30, 45, 25],
    guard_keep_pct: 72,
    guard_drop_count: 4,
    recoil_avg_ms: 260,
    slip_weave_count: 3,
    near_exchange_rate: 50,
    fatigue_delta_pct: null,
    offense_score: 68,
    defense_score: 66,
    total_score: 67,
    score_breakdown: {},
    confidence: "High",
  },
];

const EVENTS: KeyEvent[] = [
  {
    id: "ev-w",
    round_id: "r1",
    corner: "Red",
    event_type: "guard_drop",
    start_ms: 12000,
    end_ms: 13000,
    peak_ms: 12500,
    metric_value: 1,
    severity: "high",
    summary_hint: "반대손 드롭",
    keyframe_path: null,
  },
];

const REPORT: CoachingReportRow = {
  id: "rep-1",
  tenant_id: "local",
  session_id: "sess-a",
  provider_id: "rule_coach",
  model_name: "deterministic-rule-v1",
  inference_params_json: "{}",
  raw_think_excerpt: null,
  language_check_passed: true,
  is_active: true,
  created_at: "2026-12-28T10:00:00Z",
  report: {
    schema_version: 1,
    red: {
      corner: "Red",
      summary_ko: "홍길동 종합 요약입니다.",
      offense_review_ko: "공격 리뷰",
      defense_review_ko: "방어 리뷰",
      strengths: [],
      weaknesses: [
        {
          title_ko: "가드 드롭",
          detail_ko: "교차 후 왼손 하강",
          solution_ko: "볼에 고정",
          event_ids: ["ev-w"],
        },
      ],
      drills: [],
      missions: [],
      role_model_ids: [],
      tactical_plan: {
        fighter_style_ko: "원거리 잽 아웃복서형",
        vs_opponent_edge_ko: "점수 우세",
        vs_opponent_risk_ko: "가드 드롭 주의",
        range_plan_ko: "중거리 유지",
        priority_cue_ko: "펀치 후 반대손 턱 고정!",
      },
    },
    blue: {
      corner: "Blue",
      summary_ko: "박철수 종합 요약입니다.",
      offense_review_ko: "공격 리뷰",
      defense_review_ko: "방어 리뷰",
      strengths: [],
      weaknesses: [],
      drills: [],
      missions: [],
      role_model_ids: [],
    },
  },
};

describe("VideoDashboard", () => {
  it("renders matchup hero, KPIs, switcher, tactical brief, charts, scorecard, and jumps to workbench", async () => {
    const onSelectSession = vi.fn();
    const onOpenWorkbench = vi.fn();
    const onJumpToWorkbenchScene = vi.fn();
    const user = userEvent.setup();

    render(
      <VideoDashboard
        session={SESSION_A}
        rounds={ROUNDS}
        roundMetrics={METRICS}
        keyEvents={EVENTS}
        activeReport={REPORT}
        missions={[]}
        availableSessions={[SESSION_A, SESSION_B]}
        poses={[]}
        calibration={null}
        poseWidth={1920}
        poseHeight={1080}
        onSelectSession={onSelectSession}
        onOpenWorkbench={onOpenWorkbench}
        onJumpToWorkbenchScene={onJumpToWorkbenchScene}
      />,
    );

    expect(screen.getByText("홍길동 +8.0점 우세")).toBeInTheDocument();
    expect(screen.getByText("펀치 후 반대손 턱 고정!")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "홍·청 6대 능력치 레이더 차트" })).toBeInTheDocument();
    expect(screen.getByLabelText("라운드별 스코어카드")).toBeInTheDocument();

    // Video switcher
    await user.click(screen.getByRole("button", { name: /김철수 vs 이영희/ }));
    expect(onSelectSession).toHaveBeenCalledWith("sess-b");

    // Open workbench CTA
    await user.click(screen.getByRole("button", { name: /영상 워크벤치에서 보기/ }));
    expect(onOpenWorkbench).toHaveBeenCalledTimes(1);

    // Jump from coaching highlight card (-2s @ 0.5x)
    await user.click(screen.getByRole("button", { name: /장면 보기 \(0:12\.0\)/ }));
    expect(onJumpToWorkbenchScene).toHaveBeenCalledWith(10000, 0.5, "ev-w");

    // Jump from round scorecard row
    const viewBtns = screen.getAllByRole("button", { name: "▶ 보기" });
    await user.click(viewBtns[1]!);
    expect(onJumpToWorkbenchScene).toHaveBeenLastCalledWith(180000, 1);
  });
});
