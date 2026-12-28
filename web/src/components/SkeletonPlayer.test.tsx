import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { findNearestPoseFrame, SkeletonPlayer } from "./SkeletonPlayer";
import type { PoseFrame } from "../types/api";

function makePoseFrame(frameIdx: number, ptsMs: number): PoseFrame {
  const kpts = Array.from({ length: 17 }, (_, i) => ({
    x: 100 + i * 2,
    y: 120 + i * 3,
    conf: 0.9,
  }));
  return {
    frame_idx: frameIdx,
    pts_ms: ptsMs,
    persons: [
      {
        corner: "Red",
        track_id: 1,
        bbox: [90, 110, 180, 320],
        conf: 0.95,
        kpts,
        smooth_kpts: kpts,
      },
      {
        corner: "Blue",
        track_id: 2,
        bbox: [300, 110, 390, 320],
        conf: 0.92,
        kpts: kpts.map((k) => ({ ...k, x: k.x + 210 })),
        smooth_kpts: kpts.map((k) => ({ ...k, x: k.x + 210 })),
      },
    ],
  };
}

describe("findNearestPoseFrame", () => {
  const frames = [
    makePoseFrame(0, 0),
    makePoseFrame(1, 50),
    makePoseFrame(2, 100),
    makePoseFrame(3, 150),
  ];

  it("returns null for empty array", () => {
    expect(findNearestPoseFrame([], 48)).toBeNull();
  });

  it("picks nearest pts_ms frame via binary search (0.048s -> 50ms)", () => {
    expect(findNearestPoseFrame(frames, 48)?.pts_ms).toBe(50);
    expect(findNearestPoseFrame(frames, 0)?.pts_ms).toBe(0);
    expect(findNearestPoseFrame(frames, -100)?.pts_ms).toBe(0);
    expect(findNearestPoseFrame(frames, 999)?.pts_ms).toBe(150);
    expect(findNearestPoseFrame(frames, 124)?.pts_ms).toBe(100);
    expect(findNearestPoseFrame(frames, 126)?.pts_ms).toBe(150);
  });
});

describe("SkeletonPlayer", () => {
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

  it("syncs nearest pts_ms, changes speed 0.25x-1.5x, and steps 1 frame", async () => {
    const frames = [
      makePoseFrame(0, 0),
      makePoseFrame(1, 50),
      makePoseFrame(2, 100),
      makePoseFrame(3, 150),
    ];
    const onTimeChange = vi.fn();

    const user = userEvent.setup();
    render(
      <SkeletonPlayer
        sessionId="sess-1"
        poses={frames}
        fps={20}
        durationMs={5000}
        headerWidth={640}
        headerHeight={360}
        redDisplayName="홍길동"
        blueDisplayName="청팀선수"
        onTimeChange={onTimeChange}
      />,
    );

    const video = screen.getByTestId("skeleton-video") as HTMLVideoElement;
    Object.defineProperty(video, "currentTime", {
      value: 0.048,
      writable: true,
      configurable: true,
    });
    fireEvent.timeUpdate(video);

    expect(screen.getByTestId("active-pose-pts")).toHaveTextContent("50ms");
    expect(onTimeChange).toHaveBeenCalledWith(48);

    // Speed buttons 0.25x..1.5x
    await user.click(screen.getByRole("button", { name: "0.25x" }));
    expect(video.playbackRate).toBe(0.25);
    await user.click(screen.getByRole("button", { name: "0.5x" }));
    expect(video.playbackRate).toBe(0.5);
    await user.click(screen.getByRole("button", { name: "1.5x" }));
    expect(video.playbackRate).toBe(1.5);

    // 1-frame step (fps=20 -> 50ms per frame)
    await user.click(screen.getByRole("button", { name: "1프레임 →" }));
    expect(Math.round(video.currentTime * 1000)).toBe(98);
    expect(screen.getByTestId("active-pose-pts")).toHaveTextContent("100ms");

    await user.click(screen.getByRole("button", { name: "← 1프레임" }));
    expect(Math.round(video.currentTime * 1000)).toBe(48);
    expect(screen.getByTestId("active-pose-pts")).toHaveTextContent("50ms");

    // Toggle skeleton overlay
    const toggleBtn = screen.getByRole("button", { name: /스켈레톤/ });
    expect(toggleBtn).toHaveAttribute("aria-pressed", "true");
    await user.click(toggleBtn);
    expect(toggleBtn).toHaveAttribute("aria-pressed", "false");
  });

  it("calls POST /api/sessions/:id/swap-corners and honors VIDEO_MISSING banner without crashing", async () => {
    fetchMock
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            session_id: "sess-1",
            from_ms: 0,
            rounds: [],
            round_metrics: [],
            key_events: [],
            heatmap_grid_red: [],
            heatmap_grid_blue: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            code: "VIDEO_MISSING",
            error: "원본 영상 파일을 찾을 수 없습니다.",
          }),
          { status: 404, headers: { "Content-Type": "application/json" } },
        ),
      );

    const onSwapCorners = vi.fn();
    const user = userEvent.setup();
    render(
      <SkeletonPlayer
        sessionId="sess-1"
        poses={[makePoseFrame(0, 0), makePoseFrame(1, 50)]}
        fps={20}
        durationMs={5000}
        onSwapCorners={onSwapCorners}
      />,
    );

    await user.click(screen.getByRole("button", { name: /홍↔청/ }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/sessions/sess-1/swap-corners",
        expect.objectContaining({
          method: "POST",
          body: JSON.stringify({ from_ms: 0 }),
        }),
      );
    });
    expect(onSwapCorners).toHaveBeenCalledWith(
      0,
      expect.objectContaining({ session_id: "sess-1", from_ms: 0 }),
    );

    // Trigger video error -> VIDEO_MISSING banner shown while controls remain interactive
    const video = screen.getByTestId("skeleton-video") as HTMLVideoElement;
    fireEvent.error(video);

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/VIDEO_MISSING/);
    expect(alert).toHaveTextContent(/원본 영상/);
    expect(screen.getByRole("button", { name: "1프레임 →" })).toBeEnabled();
  });

  it("executes imperative seekCommand at targetMs and playbackRate", () => {
    const { rerender } = render(
      <SkeletonPlayer
        sessionId="sess-1"
        poses={[makePoseFrame(0, 0), makePoseFrame(1, 1000), makePoseFrame(2, 3000)]}
        fps={30}
        durationMs={10000}
        seekCommand={null}
      />,
    );

    const video = screen.getByTestId("skeleton-video") as HTMLVideoElement;
    Object.defineProperty(video, "currentTime", {
      value: 0,
      writable: true,
      configurable: true,
    });

    rerender(
      <SkeletonPlayer
        sessionId="sess-1"
        poses={[makePoseFrame(0, 0), makePoseFrame(1, 1000), makePoseFrame(2, 3000)]}
        fps={30}
        durationMs={10000}
        seekCommand={{ targetMs: 3000, playbackRate: 0.5, seq: 1 }}
      />,
    );

    expect(Math.round(video.currentTime * 1000)).toBe(3000);
    expect(video.playbackRate).toBe(0.5);
    expect(screen.getByTestId("active-pose-pts")).toHaveTextContent("3000ms");
  });
});
