import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { RoundTimeline } from "./RoundTimeline";
import type { RoundSegment } from "../types/api";

const SAMPLE_ROUNDS: RoundSegment[] = [
  {
    id: "r1",
    round_number: 1,
    label: "1R (PARTIAL_R1)",
    start_ms: 0,
    end_ms: 60000,
    is_partial: true,
    detect_source: "audio_bell",
    confidence: 0.85,
    corner_swapped: false,
  },
  {
    id: "r2",
    round_number: 2,
    label: "2R",
    start_ms: 90000,
    end_ms: 270000,
    is_partial: false,
    detect_source: "audio_bell",
    confidence: 0.96,
    corner_swapped: false,
  },
];

describe("RoundTimeline", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders PARTIAL_R1 badge, seeks on round click, validates overlap, and saves PATCH /api/sessions/:id/rounds", async () => {
    const onSeek = vi.fn();
    const onSaved = vi.fn();

    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          session_id: "sess-1",
          rounds: [
            { ...SAMPLE_ROUNDS[0]!, end_ms: 65000 },
            SAMPLE_ROUNDS[1]!,
          ],
          round_metrics: [],
          key_events: [],
          heatmap_grid_red: [],
          heatmap_grid_blue: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const user = userEvent.setup();
    render(
      <RoundTimeline
        sessionId="sess-1"
        rounds={SAMPLE_ROUNDS}
        durationMs={300000}
        currentTimeMs={15000}
        onSeek={onSeek}
        onSaved={onSaved}
      />,
    );

    expect(screen.getByText("PARTIAL_R1")).toBeInTheDocument();

    // Clicking round seeks to round start
    await user.click(screen.getByTestId("round-block-r2"));
    expect(onSeek).toHaveBeenCalledWith(90000);

    // Invalid overlapping boundary blocks PATCH
    const r1EndInput = screen.getByLabelText("1R 종료 (초)");
    await user.clear(r1EndInput);
    await user.type(r1EndInput, "100");
    await user.click(screen.getByRole("button", { name: "라운드 저장" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/겹/);
    expect(fetchMock).not.toHaveBeenCalled();

    // Fix to valid non-overlapping boundary and save
    await user.clear(r1EndInput);
    await user.type(r1EndInput, "65");
    await user.click(screen.getByRole("button", { name: "라운드 저장" }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/sessions/sess-1/rounds",
        expect.objectContaining({
          method: "PATCH",
        }),
      );
    });

    const callInit = fetchMock.mock.calls[0]?.[1];
    const parsedBody = JSON.parse(String(callInit?.body));
    expect(parsedBody.rounds[0].end_ms).toBe(65000);
    expect(onSaved).toHaveBeenCalledTimes(1);
  });

  it("updates round boundary via pointer drag handle and saves", async () => {
    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          session_id: "sess-1",
          rounds: [
            { ...SAMPLE_ROUNDS[0]!, end_ms: 75000 },
            SAMPLE_ROUNDS[1]!,
          ],
          round_metrics: [],
          key_events: [],
          heatmap_grid_red: [],
          heatmap_grid_blue: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const user = userEvent.setup();
    const { container } = render(
      <RoundTimeline
        sessionId="sess-1"
        rounds={SAMPLE_ROUNDS}
        durationMs={300000}
        onSeek={vi.fn()}
      />,
    );

    const track = container.querySelector(".timeline-track") as HTMLElement;
    vi.spyOn(track, "getBoundingClientRect").mockReturnValue({
      x: 0,
      y: 0,
      left: 0,
      top: 0,
      right: 1000,
      bottom: 68,
      width: 1000,
      height: 68,
      toJSON: () => ({}),
    });

    const endHandle = screen.getByTestId("round-end-handle-r1");
    fireEvent.pointerDown(endHandle, { clientX: 200 });
    fireEvent.pointerMove(window, { clientX: 250 }); // 25% of 300_000ms = 75_000ms
    fireEvent.pointerUp(window);

    expect(screen.getByLabelText("1R 종료 (초)")).toHaveValue(75);
    await user.click(screen.getByRole("button", { name: "라운드 저장" }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/sessions/sess-1/rounds",
        expect.objectContaining({ method: "PATCH" }),
      );
    });
    const parsedBody = JSON.parse(String(fetchMock.mock.calls[0]?.[1]?.body));
    expect(parsedBody.rounds[0].end_ms).toBe(75000);
  });
});
