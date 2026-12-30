import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  computeContainedRect,
  drawSkeletonOverlay,
  findNearestPoseFrame,
  SkeletonPlayer,
} from "./SkeletonPlayer";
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

describe("computeContainedRect", () => {
  it("computes exact pillarbox rect on wide desktop stage for 16:9, 4:3, and portrait media", () => {
    const wide16x9 = computeContainedRect(1200, 540, 1920, 1080);
    expect(wide16x9.height).toBeCloseTo(540);
    expect(wide16x9.width).toBeCloseTo(960);
    expect(wide16x9.left).toBeCloseTo(120);
    expect(wide16x9.top).toBeCloseTo(0);

    const fourByThree = computeContainedRect(800, 540, 640, 480);
    expect(fourByThree.height).toBeCloseTo(540);
    expect(fourByThree.width).toBeCloseTo(720);
    expect(fourByThree.left).toBeCloseTo(40);
    expect(fourByThree.top).toBeCloseTo(0);

    const portrait = computeContainedRect(1200, 540, 1080, 1920);
    expect(portrait.height).toBeCloseTo(540);
    expect(portrait.width).toBeCloseTo(303.75);
    expect(portrait.left).toBeCloseTo((1200 - 303.75) / 2);

    // Letterbox (wide video inside tall stage)
    const letterbox = computeContainedRect(600, 600, 1920, 1080);
    expect(letterbox.width).toBeCloseTo(600);
    expect(letterbox.height).toBeCloseTo(337.5);
    expect(letterbox.left).toBeCloseTo(0);
    expect(letterbox.top).toBeCloseTo(131.25);
  });
});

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

  it("syncs nearest pts_ms, changes speed 0.25x-1.5x, and steps 1 frame via buttons and keyboard", async () => {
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

    // Keyboard shortcuts ArrowRight / ArrowLeft
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(Math.round(video.currentTime * 1000)).toBe(98);
    fireEvent.keyDown(window, { key: "ArrowLeft" });
    expect(Math.round(video.currentTime * 1000)).toBe(48);

    // Toggle skeleton overlay
    const toggleBtn = screen.getByRole("button", { name: /스켈레톤/ });
    expect(toggleBtn).toHaveAttribute("aria-pressed", "true");
    await user.click(toggleBtn);
    expect(toggleBtn).toHaveAttribute("aria-pressed", "false");
  });

  it("calls swap-corners with from_ms=0 or currentTimeMs when toggled, and honors VIDEO_MISSING banner", async () => {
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
            session_id: "sess-1",
            from_ms: 2500,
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
        poses={[makePoseFrame(0, 0), makePoseFrame(1, 2500)]}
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

    // Toggle 현재 시점 이후만 -> sends current video time
    const video = screen.getByTestId("skeleton-video") as HTMLVideoElement;
    Object.defineProperty(video, "currentTime", {
      value: 2.5,
      writable: true,
      configurable: true,
    });
    fireEvent.timeUpdate(video);
    await user.click(screen.getByLabelText("현재 시점 이후만"));
    await user.click(screen.getByRole("button", { name: /홍↔청/ }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/sessions/sess-1/swap-corners",
        expect.objectContaining({
          method: "POST",
          body: JSON.stringify({ from_ms: 2500 }),
        }),
      );
    });

    // Trigger video error -> VIDEO_MISSING banner shown while controls remain interactive
    fireEvent.error(video);

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/VIDEO_MISSING/);
    expect(alert).toHaveTextContent(/원본 영상/);
    expect(screen.getByRole("button", { name: "1프레임 →" })).toBeEnabled();
  });

  it("executes immediate seekCommand when metadata loaded, and defers pending seek until loadedmetadata (clamped to durationMs)", () => {
    const { rerender } = render(
      <SkeletonPlayer
        sessionId="sess-1"
        poses={[makePoseFrame(0, 0), makePoseFrame(1, 1000), makePoseFrame(2, 3000)]}
        fps={30}
        durationMs={5000}
        seekCommand={null}
      />,
    );

    const video = screen.getByTestId("skeleton-video") as HTMLVideoElement;
    Object.defineProperty(video, "currentTime", {
      value: 0,
      writable: true,
      configurable: true,
    });
    Object.defineProperty(video, "readyState", {
      value: 0,
      writable: true,
      configurable: true,
    });

    // Before metadata loads: deferred and clamped to durationMs=5000
    rerender(
      <SkeletonPlayer
        sessionId="sess-1"
        poses={[makePoseFrame(0, 0), makePoseFrame(1, 1000), makePoseFrame(2, 3000)]}
        fps={30}
        durationMs={5000}
        seekCommand={{ targetMs: 8000, playbackRate: 0.5, seq: 1 }}
      />,
    );
    expect(Math.round(video.currentTime * 1000)).toBe(0);

    // Metadata arrives -> pending seek applied
    Object.defineProperty(video, "readyState", { value: 1, writable: true, configurable: true });
    fireEvent.loadedMetadata(video);
    expect(Math.round(video.currentTime * 1000)).toBe(5000);
    expect(video.playbackRate).toBe(0.5);

    // Immediate seek once readyState >= 1
    rerender(
      <SkeletonPlayer
        sessionId="sess-1"
        poses={[makePoseFrame(0, 0), makePoseFrame(1, 1000), makePoseFrame(2, 3000)]}
        fps={30}
        durationMs={5000}
        seekCommand={{ targetMs: 3000, playbackRate: 0.5, seq: 2 }}
      />,
    );

    expect(Math.round(video.currentTime * 1000)).toBe(3000);
    expect(video.playbackRate).toBe(0.5);
    expect(screen.getByTestId("active-pose-pts")).toHaveTextContent("3000ms");
  });

  it("aligns overlay canvas style to contained video rect when stage is letterboxed/pillarboxed", () => {
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({
      x: 0,
      y: 0,
      left: 0,
      top: 0,
      right: 1200,
      bottom: 540,
      width: 1200,
      height: 540,
      toJSON: () => ({}),
    });

    render(
      <SkeletonPlayer
        sessionId="sess-1"
        poses={[makePoseFrame(0, 0)]}
        headerWidth={1920}
        headerHeight={1080}
        fps={30}
      />,
    );

    const canvas = screen.getByTestId("skeleton-canvas") as HTMLCanvasElement;
    expect(canvas.style.width).toBe("960px");
    expect(canvas.style.height).toBe("540px");
    expect(canvas.style.left).toBe("120px");
    expect(canvas.style.top).toBe("0px");
  });

  it("aborts in-flight video error probe when session URL changes", async () => {
    let capturedSignal: AbortSignal | undefined;
    fetchMock.mockImplementation((_url, init) => {
      capturedSignal = init?.signal as AbortSignal | undefined;
      return new Promise(() => {});
    });

    const { rerender } = render(
      <SkeletonPlayer sessionId="sess-1" poses={[]} headerWidth={0} headerHeight={0} />,
    );
    fireEvent.error(screen.getByTestId("skeleton-video"));
    expect(capturedSignal?.aborted).toBe(false);

    rerender(<SkeletonPlayer sessionId="sess-2" poses={[]} headerWidth={0} headerHeight={0} />);
    expect(capturedSignal?.aborted).toBe(true);
  });

  it("sets aspectRatio from intrinsic video metadata when header dimensions are zero without clipping", () => {
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({
      x: 0,
      y: 0,
      left: 0,
      top: 0,
      right: 1200,
      bottom: 540,
      width: 1200,
      height: 540,
      toJSON: () => ({}),
    });

    const { container } = render(
      <SkeletonPlayer
        sessionId="sess-portrait"
        poses={[makePoseFrame(0, 0)]}
        headerWidth={0}
        headerHeight={0}
      />,
    );

    const stage = container.querySelector(".player-stage") as HTMLDivElement;
    expect(stage.style.aspectRatio).toBe("");

    const video = screen.getByTestId("skeleton-video") as HTMLVideoElement;
    Object.defineProperty(video, "videoWidth", { value: 1080, configurable: true });
    Object.defineProperty(video, "videoHeight", { value: 1920, configurable: true });
    fireEvent.loadedMetadata(video);

    expect(stage.style.aspectRatio).toBe("1080 / 1920");
    const canvas = screen.getByTestId("skeleton-canvas") as HTMLCanvasElement;
    expect(canvas.style.width).toBe("303.75px");
    expect(canvas.style.height).toBe("540px");
    expect(canvas.style.top).toBe("0px");
    expect(canvas.style.left).toBe("448.125px");
  });

  it("scales .bpose header coordinates accurately onto canvas when videoWidth differs from headerWidth", () => {
    const arcCalls: Array<[number, number, number]> = [];
    const moveToCalls: Array<[number, number]> = [];
    const mockCtx = {
      clearRect: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn((x: number, y: number) => {
        moveToCalls.push([x, y]);
      }),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      setLineDash: vi.fn(),
      arc: vi.fn((x: number, y: number, r: number) => {
        arcCalls.push([x, y, r]);
      }),
      fill: vi.fn(),
      measureText: vi.fn(() => ({ width: 40 })),
      fillRect: vi.fn(),
      fillText: vi.fn(),
      strokeStyle: "",
      fillStyle: "",
      lineWidth: 1,
      lineCap: "butt",
      globalAlpha: 1,
      font: "",
    } as unknown as CanvasRenderingContext2D;
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(mockCtx);

    render(
      <SkeletonPlayer
        sessionId="sess-scaled"
        poses={[makePoseFrame(0, 0)]}
        headerWidth={640}
        headerHeight={360}
      />,
    );

    const video = screen.getByTestId("skeleton-video") as HTMLVideoElement;
    Object.defineProperty(video, "videoWidth", { value: 1280, configurable: true });
    Object.defineProperty(video, "videoHeight", { value: 720, configurable: true });

    arcCalls.length = 0;
    moveToCalls.length = 0;
    fireEvent.loadedMetadata(video);

    const canvas = screen.getByTestId("skeleton-canvas") as HTMLCanvasElement;
    expect(canvas.width).toBe(1280);
    expect(canvas.height).toBe(720);

    // makePoseFrame Red nose is (100, 120) in 640x360 -> (200, 240) on 1280x720 canvas (2x scale).
    expect(arcCalls.some(([x, y]) => Math.abs(x - 200) < 0.01 && Math.abs(y - 240) < 0.01)).toBe(
      true,
    );
    // First bone edge [0, 1] starts at nose (200, 240).
    expect(moveToCalls.some(([x, y]) => Math.abs(x - 200) < 0.01 && Math.abs(y - 240) < 0.01)).toBe(
      true,
    );
  });

  it("skips corner:null spectators when a fighter is assigned, and draws them when all are unassigned", () => {
    const fillTextCalls: string[] = [];
    const mockCtx = {
      clearRect: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      setLineDash: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(),
      measureText: vi.fn(() => ({ width: 40 })),
      fillRect: vi.fn(),
      fillText: vi.fn((text: string) => {
        fillTextCalls.push(text);
      }),
      strokeStyle: "",
      fillStyle: "",
      lineWidth: 1,
      lineCap: "butt",
      globalAlpha: 1,
      font: "",
    } as unknown as CanvasRenderingContext2D;
    const canvas = document.createElement("canvas");
    canvas.width = 640;
    canvas.height = 360;
    vi.spyOn(canvas, "getContext").mockReturnValue(mockCtx);

    const kpts = Array.from({ length: 17 }, (_, i) => ({
      x: 100 + i * 2,
      y: 120 + i * 3,
      conf: 0.9,
    }));
    const spectator = {
      corner: null,
      track_id: 13,
      bbox: [500, 100, 560, 300] as [number, number, number, number],
      conf: 0.85,
      kpts: kpts.map((k) => ({ ...k, x: k.x + 400 })),
      smooth_kpts: kpts.map((k) => ({ ...k, x: k.x + 400 })),
    };

    const mixedFrame: PoseFrame = {
      frame_idx: 0,
      pts_ms: 0,
      persons: [
        {
          corner: "Red",
          track_id: 1,
          bbox: [90, 110, 180, 320],
          conf: 0.95,
          kpts,
          smooth_kpts: kpts,
        },
        spectator,
      ],
    };

    drawSkeletonOverlay(canvas, mixedFrame, [mixedFrame], 640, 360, "홍팀", "청팀", new Set());
    expect(fillTextCalls).toEqual(["홍팀"]);

    fillTextCalls.length = 0;
    const unassignedOnlyFrame: PoseFrame = {
      frame_idx: 1,
      pts_ms: 200,
      persons: [spectator],
    };
    drawSkeletonOverlay(
      canvas,
      unassignedOnlyFrame,
      [unassignedOnlyFrame],
      640,
      360,
      "홍팀",
      "청팀",
      new Set(),
    );
    expect(fillTextCalls).toEqual(["#13"]);
  });

  it("does not highlight high-guard wrists above elbows as dropped unless guard_drop event is active", () => {
    const arcs: Array<{ r: number; fillStyle: string }> = [];
    let currentFillStyle = "";
    const mockCtx = {
      clearRect: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      setLineDash: vi.fn(),
      arc: vi.fn((_x: number, _y: number, r: number) => {
        arcs.push({ r, fillStyle: currentFillStyle });
      }),
      fill: vi.fn(() => {
        if (arcs.length > 0) {
          arcs[arcs.length - 1]!.fillStyle = currentFillStyle;
        }
      }),
      measureText: vi.fn(() => ({ width: 40 })),
      fillRect: vi.fn(),
      fillText: vi.fn(),
      strokeStyle: "",
      get fillStyle() {
        return currentFillStyle;
      },
      set fillStyle(v: string) {
        currentFillStyle = v;
      },
      lineWidth: 1,
      lineCap: "butt",
      globalAlpha: 1,
      font: "",
    } as unknown as CanvasRenderingContext2D;
    const canvas = document.createElement("canvas");
    canvas.width = 640;
    canvas.height = 360;
    vi.spyOn(canvas, "getContext").mockReturnValue(mockCtx);

    // Shoulder y=100, elbow y=190, wrist y=145 -> wrist is > shoulder+30 BUT above elbow (high guard from elevated camera)
    const kpts = Array.from({ length: 17 }, () => ({ x: 200, y: 120, conf: 0.9 }));
    kpts[0] = { x: 200, y: 70, conf: 0.9 };
    kpts[5] = { x: 180, y: 100, conf: 0.9 };
    kpts[6] = { x: 220, y: 100, conf: 0.9 };
    kpts[7] = { x: 175, y: 190, conf: 0.9 };
    kpts[8] = { x: 225, y: 190, conf: 0.9 };
    kpts[9] = { x: 185, y: 145, conf: 0.9 };
    kpts[10] = { x: 215, y: 145, conf: 0.9 };

    const frame: PoseFrame = {
      frame_idx: 0,
      pts_ms: 0,
      persons: [
        {
          corner: "Red",
          track_id: 1,
          bbox: [150, 50, 260, 320],
          conf: 0.95,
          kpts,
          smooth_kpts: kpts,
        },
      ],
    };

    drawSkeletonOverlay(canvas, frame, [frame], 640, 360, "홍팀", "청팀", new Set());
    expect(arcs.some((a) => a.fillStyle === "#ff2e4c")).toBe(false);

    arcs.length = 0;
    drawSkeletonOverlay(canvas, frame, [frame], 640, 360, "홍팀", "청팀", new Set(["Red"]));
    expect(arcs.some((a) => a.fillStyle === "#ff2e4c" && a.r === 7)).toBe(true);
  });
});
