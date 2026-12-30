import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CoachingPanel } from "./CoachingPanel";
import type { CoachingReportRow, KeyEvent, RoleModelEntry } from "../types/api";

const SAMPLE_EVENTS: KeyEvent[] = [
  {
    id: "ev-red-1",
    round_id: "r1",
    corner: "Red",
    event_type: "guard_drop",
    start_ms: 10000,
    end_ms: 11200,
    peak_ms: 10500,
    metric_value: 1,
    severity: "high",
    summary_hint: "오른손 가드 드롭",
    keyframe_path: null,
  },
  {
    id: "ev-blue-1",
    round_id: "r1",
    corner: "Blue",
    event_type: "combo",
    start_ms: 1200,
    end_ms: 2500,
    peak_ms: 1800,
    metric_value: 3,
    severity: "info",
    summary_hint: "원투 훅 3연타",
    keyframe_path: null,
  },
];

const SAMPLE_REPORT: CoachingReportRow = {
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
      summary_ko: "홍팀 요약 리포트",
      offense_review_ko: "잽 비중이 안정적입니다.",
      defense_review_ko: "회수 직후 가드 유지가 필요합니다.",
      strengths: [
        {
          title_ko: "거리 조절 우수",
          detail_ko: "원거리 잽 유지",
          solution_ko: "페인트 추가",
          event_ids: [],
        },
      ],
      weaknesses: [
        {
          title_ko: "가드 드롭 노출",
          detail_ko: "교차 펀치 후 왼손이 낮아집니다.",
          solution_ko: "턱선 복귀 드릴",
          event_ids: ["ev-red-1"],
        },
      ],
      drills: [
        {
          category: "방어",
          name_ko: "턱선 가드 복귀 쉐도우",
          sets_rounds: "3R x 2분",
          focus_ko: "회수 속도",
        },
      ],
      missions: [
        {
          title_ko: "가드 드롭률 낮추기",
          metric_key: "guard_drop_rate",
          operator: "Lte",
          target_value: 15,
          baseline_value: 28,
        },
        {
          title_ko: "가드 유지율 높이기",
          metric_key: "guard_keep_pct",
          operator: "Gte",
          target_value: 80,
          baseline_value: 68,
        },
        {
          title_ko: "분당 펀치 수 증가",
          metric_key: "punches_per_min",
          operator: "Gte",
          target_value: 25,
          baseline_value: 19,
        },
      ],
      role_model_ids: ["rm-1"],
    },
    blue: {
      corner: "Blue",
      summary_ko: "청팀 요약 리포트",
      offense_review_ko: "연타 전개가 날카롭습니다.",
      defense_review_ko: "코너 탈출 스텝 보완 필요.",
      strengths: [
        {
          title_ko: "연타 타이밍",
          detail_ko: "근접 3연타 적중",
          solution_ko: "바디 연결",
          event_ids: ["ev-blue-1"],
        },
      ],
      weaknesses: [],
      drills: [],
      missions: [],
      role_model_ids: [],
    },
  },
};

const SAMPLE_ROLE_MODELS: RoleModelEntry[] = [
  {
    id: "rm-1",
    boxer_name: "드미트리 비볼",
    style_tags: ["outboxer"],
    skill_tags: ["guard"],
    youtube_video_id: "",
    title: "펜듈럼 스텝과 가드 복귀",
    start_sec: 30,
    coaching_focus_ko: "잽 이후 빠른 턱선 복귀",
    embed_allowed: false,
  },
];

describe("CoachingPanel", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("switches symmetrically between [홍팀 | 청팀], jumps -2s at 0.5x (clamped at 0), and exports MP4 clip", async () => {
    const onJumpToScene = vi.fn();
    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          clip_path: "/data/clips/sess-1_8000_13200.mp4",
          start_ms: 8000,
          end_ms: 13200,
          label: "ev-red-1",
        }),
        { status: 201, headers: { "Content-Type": "application/json" } },
      ),
    );

    const user = userEvent.setup();
    render(
      <CoachingPanel
        sessionId="sess-1"
        activeReport={SAMPLE_REPORT}
        keyEvents={SAMPLE_EVENTS}
        missions={[]}
        redDisplayName="홍프로"
        blueDisplayName="청프로"
        roleModels={SAMPLE_ROLE_MODELS}
        onJumpToScene={onJumpToScene}
      />,
    );

    expect(screen.getByText("홍팀 요약 리포트")).toBeInTheDocument();
    expect(screen.getByText("가드 드롭 노출")).toBeInTheDocument();
    expect(screen.getByText("드미트리 비볼")).toBeInTheDocument();

    // Red scene jump: start_ms=10000 -> max(0, 10000 - 2000) = 8000 @ 0.5x
    await user.click(screen.getByRole("button", { name: /장면 재생/ }));
    expect(onJumpToScene).toHaveBeenCalledWith(8000, 0.5);

    // Export MP4 clip
    await user.click(screen.getByRole("button", { name: /클립 저장/ }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/sessions/sess-1/clips",
        expect.objectContaining({
          method: "POST",
        }),
      );
    });
    expect(await screen.findByText(/sess-1_8000_13200\.mp4/)).toBeInTheDocument();

    // Switch to Blue corner tab
    await user.click(screen.getByRole("tab", { name: /청팀/ }));
    expect(screen.getByText("청팀 요약 리포트")).toBeInTheDocument();

    // Blue scene jump: start_ms=1200 -> clamped max(0, 1200 - 2000) = 0 @ 0.5x
    await user.click(screen.getByRole("button", { name: /장면 재생/ }));
    expect(onJumpToScene).toHaveBeenLastCalledWith(0, 0.5);
  });

  it("invokes onStartDrillTimer for individual drill and full routine", async () => {
    const user = userEvent.setup();
    const onStartDrillTimer = vi.fn();

    render(
      <CoachingPanel
        sessionId="sess-1"
        activeReport={SAMPLE_REPORT}
        keyEvents={SAMPLE_EVENTS}
        missions={[]}
        redDisplayName="홍프로"
        blueDisplayName="청프로"
        roleModels={SAMPLE_ROLE_MODELS}
        onJumpToScene={vi.fn()}
        onStartDrillTimer={onStartDrillTimer}
      />,
    );

    await user.click(screen.getByRole("button", { name: "타이머로 훈련" }));
    expect(onStartDrillTimer).toHaveBeenCalledWith(
      [SAMPLE_REPORT.report.red.drills[0]],
      expect.stringContaining("홍프로"),
    );

    await user.click(screen.getByRole("button", { name: "전체 드릴 루틴 시작" }));
    expect(onStartDrillTimer).toHaveBeenLastCalledWith(
      SAMPLE_REPORT.report.red.drills,
      "홍프로",
    );
  });

  it("derives tactical brief and round notes for legacy reports when rounds and roundMetrics are supplied", async () => {
    const onSeekTime = vi.fn();
    const user = userEvent.setup();

    render(
      <CoachingPanel
        sessionId="sess-1"
        activeReport={SAMPLE_REPORT}
        keyEvents={SAMPLE_EVENTS}
        missions={[]}
        redDisplayName="홍프로"
        blueDisplayName="청프로"
        roleModels={SAMPLE_ROLE_MODELS}
        rounds={[
          {
            id: "r1",
            round_number: 1,
            label: "1R",
            start_ms: 5000,
            end_ms: 180000,
            is_partial: false,
            detect_source: "audio_bell",
            confidence: 0.95,
            corner_swapped: false,
          },
        ]}
        roundMetrics={[
          {
            round_id: "r1",
            corner: "Red",
            punch_total: 20,
            punches_per_min: 18,
            punch_breakdown: { Jab: 12, Cross: 8 },
            wrist_speed_avg_mps: 4.5,
            wrist_speed_max_mps: 7.0,
            speed_unit: "m/s",
            distance_moved_m: 30,
            center_control_pct: 55,
            range_dist_pct: [20, 45, 35],
            guard_keep_pct: 70,
            guard_drop_count: 4,
            recoil_avg_ms: 230,
            slip_weave_count: 3,
            near_exchange_rate: 52,
            fatigue_delta_pct: null,
            offense_score: 70,
            defense_score: 68,
            total_score: 69,
            score_breakdown: {},
            confidence: "High",
          },
        ]}
        onJumpToScene={vi.fn()}
        onSeekTime={onSeekTime}
      />,
    );

    expect(screen.getByLabelText("전술 브리프")).toBeInTheDocument();
    expect(screen.getByText("라운드별 코칭 노트")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "라운드 이동 →" }));
    expect(onSeekTime).toHaveBeenCalledWith(5000);
  });
});
