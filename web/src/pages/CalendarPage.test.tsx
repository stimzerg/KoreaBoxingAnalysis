import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CalendarPage } from "./CalendarPage";
import type { CalendarDaySummary, TrendsResponse } from "../types/api";

const sampleDays: CalendarDaySummary[] = [
  {
    date: "2026-12-15",
    session_count: 1,
    sessions: [
      {
        session_id: "sess-1",
        red_display_name: "홍프로",
        blue_display_name: "청프로",
        primary_corner: null,
        red_avg_score: 78.4,
        blue_avg_score: 76.2,
        status: "completed",
        pending_mission_count: 0,
        achieved_mission_count: 0,
        partial_mission_count: 0,
        missed_mission_count: 0,
      },
    ],
  },
  {
    date: "2026-12-20",
    session_count: 1,
    sessions: [
      {
        session_id: "sess-2",
        red_display_name: "김철수",
        blue_display_name: "박영희",
        primary_corner: "Blue",
        red_avg_score: 82.0,
        blue_avg_score: 85.5,
        status: "completed",
        pending_mission_count: 1,
        achieved_mission_count: 2,
        partial_mission_count: 1,
        missed_mission_count: 0,
      },
    ],
  },
];

const sampleTrends: TrendsResponse = {
  profile_id: null,
  from: "2026-12-01",
  to: "2026-12-31",
  points: [
    {
      session_id: "sess-1",
      recorded_date: "2026-12-15",
      corner: "Red",
      display_name: "홍프로",
      round_count: 3,
      avg_offense_score: 80.1,
      avg_defense_score: 76.7,
      avg_total_score: 78.4,
      total_punches: 124,
      avg_guard_keep_pct: 72.5,
      avg_wrist_speed_mps: 5.4,
    },
    {
      session_id: "sess-1",
      recorded_date: "2026-12-15",
      corner: "Blue",
      display_name: "청프로",
      round_count: 3,
      avg_offense_score: 74.2,
      avg_defense_score: 78.2,
      avg_total_score: 76.2,
      total_punches: 110,
      avg_guard_keep_pct: 75.0,
      avg_wrist_speed_mps: 5.1,
    },
  ],
};

describe("CalendarPage", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("fetches month calendar, renders symmetrical Red and Blue cards, and opens session on click", async () => {
    const onOpenSession = vi.fn();
    fetchMock.mockImplementation(async (input) => {
      const url = String(input);
      if (url.startsWith("/api/calendar")) {
        return new Response(JSON.stringify(sampleDays), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.startsWith("/api/trends")) {
        return new Response(JSON.stringify(sampleTrends), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("{}", { status: 404 });
    });

    const user = userEvent.setup();
    render(
      <CalendarPage
        initialMonth="2026-12"
        onOpenSession={onOpenSession}
        aiStatusLabel="Gemma 4 E4B (비전)"
      />,
    );

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith("/api/calendar?month=2026-12");
    });

    // AI engine badge rendered
    expect(screen.getByText(/AI: Gemma 4 E4B \(비전\)/)).toBeInTheDocument();

    // Symmetrical Red & Blue cards for anonymous default session
    const sess1Card = await screen.findByTestId("session-card-sess-1");
    expect(within(sess1Card).getByText("홍프로")).toBeInTheDocument();
    expect(within(sess1Card).getByText("청프로")).toBeInTheDocument();
    expect(within(sess1Card).getByText("78.4")).toBeInTheDocument();
    expect(within(sess1Card).getByText("76.2")).toBeInTheDocument();
    // Offense & defense from trends
    expect(within(sess1Card).getByText(/공격 80.1/)).toBeInTheDocument();
    expect(within(sess1Card).getByText(/수비 76.7/)).toBeInTheDocument();
    expect(within(sess1Card).getByText(/공격 74.2/)).toBeInTheDocument();
    expect(within(sess1Card).getByText(/수비 78.2/)).toBeInTheDocument();
    // Anonymous session badge when no mission counts
    expect(within(sess1Card).getByText("익명 세션")).toBeInTheDocument();

    // Named session mission badges
    const sess2Card = screen.getByTestId("session-card-sess-2");
    expect(within(sess2Card).getByText("김철수")).toBeInTheDocument();
    expect(within(sess2Card).getByText("박영희")).toBeInTheDocument();
    expect(within(sess2Card).getByText(/달성 2/)).toBeInTheDocument();
    expect(within(sess2Card).getByText(/부분 1/)).toBeInTheDocument();
    expect(within(sess2Card).getByText(/대기 1/)).toBeInTheDocument();

    await user.click(sess1Card);
    expect(onOpenSession).toHaveBeenCalledWith("sess-1");
  });

  it("navigates months and shows empty state when no sessions exist", async () => {
    fetchMock.mockImplementation(async (input) => {
      const url = String(input);
      if (url.startsWith("/api/calendar")) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.startsWith("/api/trends")) {
        return new Response(
          JSON.stringify({
            profile_id: null,
            from: "2026-11-01",
            to: "2026-11-30",
            points: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    const user = userEvent.setup();
    render(<CalendarPage initialMonth="2026-12" onOpenSession={vi.fn()} />);

    expect(
      await screen.findByText(/등록된 스파링 세션이 없습니다/),
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "이전 달" }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith("/api/calendar?month=2026-11");
    });
    expect(screen.getByText("2026년 11월")).toBeInTheDocument();
  });
});
