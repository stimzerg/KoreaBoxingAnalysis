import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { KeyEvent, RoundSegment } from "../types/api";
import { SceneEventsPanel } from "./SceneEventsPanel";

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
    confidence: 0.94,
    corner_swapped: false,
  },
];

const EVENTS: KeyEvent[] = [
  {
    id: "ev-blue-punch",
    round_id: "r1",
    corner: "Blue",
    event_type: "punch",
    start_ms: 25000,
    end_ms: 26000,
    peak_ms: 25400,
    metric_value: 5.2,
    severity: "medium",
    summary_hint: "청팀 잽 연결",
    keyframe_path: null,
  },
  {
    id: "ev-red-drop",
    round_id: "r1",
    corner: "Red",
    event_type: "guard_drop",
    start_ms: 10000,
    end_ms: 11500,
    peak_ms: 10600,
    metric_value: 1,
    severity: "high",
    summary_hint: "홍팀 가드 드롭",
    keyframe_path: null,
  },
  {
    id: "ev-red-slip",
    round_id: "r2",
    corner: "Red",
    event_type: "slip_weave",
    start_ms: 190000,
    end_ms: 191200,
    peak_ms: 190500,
    metric_value: 1,
    severity: "low",
    summary_hint: "홍팀 슬립 회피",
    keyframe_path: null,
  },
];

describe("SceneEventsPanel", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("sorts events chronologically, filters by corner/round/type, highlights active time, and jumps to scene", async () => {
    const onJumpToScene = vi.fn();
    const user = userEvent.setup();

    render(
      <SceneEventsPanel
        sessionId="sess-1"
        keyEvents={EVENTS}
        rounds={ROUNDS}
        redDisplayName="홍프로"
        blueDisplayName="청프로"
        currentTimeMs={10800}
        onJumpToScene={onJumpToScene}
      />,
    );

    const items = screen.getAllByTestId(/^scene-event-/);
    expect(items.map((el) => el.getAttribute("data-testid"))).toEqual([
      "scene-event-ev-red-drop",
      "scene-event-ev-blue-punch",
      "scene-event-ev-red-slip",
    ]);

    // Highlighted from currentTimeMs within [start_ms - 500, end_ms + 500]
    expect(screen.getByTestId("scene-event-ev-red-drop")).toHaveClass("is-active");
    expect(screen.getByTestId("scene-event-ev-blue-punch")).not.toHaveClass("is-active");

    // Jump to first event (-1s @ 0.5x)
    const playButtons = screen.getAllByRole("button", { name: "▶ 재생" });
    await user.click(playButtons[0]!);
    expect(onJumpToScene).toHaveBeenCalledWith(9000, 0.5, "ev-red-drop");

    // Corner filter -> 청팀
    await user.click(screen.getByRole("button", { name: /청팀 \(1\)/ }));
    expect(screen.getByTestId("scene-event-ev-blue-punch")).toBeInTheDocument();
    expect(screen.queryByTestId("scene-event-ev-red-drop")).not.toBeInTheDocument();

    // Reset back to 전체 and filter by round 2R
    await user.click(screen.getByRole("button", { name: /전체 \(3\)/ }));
    await user.click(screen.getByRole("button", { name: "2R" }));
    expect(screen.getByTestId("scene-event-ev-red-slip")).toBeInTheDocument();
    expect(screen.queryByTestId("scene-event-ev-red-drop")).not.toBeInTheDocument();

    // Round filter + corner filter yielding empty state -> reset filters
    await user.click(screen.getByRole("button", { name: /청팀 \(1\)/ }));
    expect(screen.getByText("선택한 조건에 맞는 장면이 없습니다.")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "필터 초기화" }));
    expect(screen.getAllByTestId(/^scene-event-/)).toHaveLength(3);

    // Event type filter
    await user.click(screen.getByRole("button", { name: /가드 드롭 \(1\)/ }));
    expect(screen.getAllByTestId(/^scene-event-/)).toHaveLength(1);
    expect(screen.getByTestId("scene-event-ev-red-drop")).toBeInTheDocument();
  });

  it("exports a clip and displays the saved path", async () => {
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ clip_path: "/clips/ev-red-drop.mp4" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const user = userEvent.setup();
    render(
      <SceneEventsPanel
        sessionId="sess-1"
        keyEvents={[EVENTS[1]!]}
        rounds={[ROUNDS[0]!]}
        redDisplayName="홍프로"
        blueDisplayName="청프로"
        currentTimeMs={0}
        onJumpToScene={vi.fn()}
      />,
    );

    await user.click(screen.getByRole("button", { name: "클립" }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/sessions/sess-1/clips",
        expect.objectContaining({
          method: "POST",
          body: JSON.stringify({
            start_ms: 8000,
            end_ms: 13500,
            label: "ev-red-drop",
          }),
        }),
      );
    });
    expect(await screen.findByText("/clips/ev-red-drop.mp4")).toBeInTheDocument();
  });
});
