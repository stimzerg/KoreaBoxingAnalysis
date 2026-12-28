import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { JobProgressBar } from "./JobProgressBar";
import type { JobEvent } from "../types/api";

class MockWebSocket {
  static instances: MockWebSocket[] = [];
  url: string;
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  onclose: ((ev: CloseEvent) => void) | null = null;
  close = vi.fn(() => {
    this.onclose?.(new CloseEvent("close"));
  });

  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
  }

  sendEvent(event: JobEvent) {
    act(() => {
      this.onmessage?.(new MessageEvent("message", { data: JSON.stringify(event) }));
    });
  }
}

describe("JobProgressBar", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    MockWebSocket.instances = [];
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
    vi.stubGlobal("WebSocket", MockWebSocket as unknown as typeof WebSocket);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders Korean labels for PascalCase JobStage updates, ETA, and percent bar, ignoring mismatched job_id", () => {
    render(<JobProgressBar jobId="job-42" sessionId="sess-1" initialStage="Queued" />);

    expect(MockWebSocket.instances).toHaveLength(1);
    expect(MockWebSocket.instances[0]?.url).toContain("session_id=sess-1");
    expect(MockWebSocket.instances[0]?.url).toContain("job_id=job-42");
    expect(screen.getByText("대기열 등록")).toBeInTheDocument();

    // Event for a different job must be ignored
    MockWebSocket.instances[0]!.sendEvent({
      job_id: "job-other",
      session_id: "sess-1",
      stage: "Failed",
      progress_pct: 99,
      eta_sec: 0,
      message: "무시되어야 할 오류",
    });
    expect(screen.getByText("대기열 등록")).toBeInTheDocument();
    expect(screen.queryByText("무시되어야 할 오류")).not.toBeInTheDocument();

    MockWebSocket.instances[0]!.sendEvent({
      job_id: "job-42",
      session_id: "sess-1",
      stage: "TrackingPose",
      progress_pct: 62.4,
      eta_sec: 18,
      message: "선수 포즈 추적 중 (120/192)",
    });

    expect(screen.getByText("포즈 추적")).toBeInTheDocument();
    expect(screen.getByText("62%")).toBeInTheDocument();
    expect(screen.getByText(/18초 남음/)).toBeInTheDocument();
    expect(screen.getByText("선수 포즈 추적 중 (120/192)")).toBeInTheDocument();
    const progress = screen.getByRole("progressbar");
    expect(progress).toHaveAttribute("aria-valuenow", "62");

    MockWebSocket.instances[0]!.sendEvent({
      job_id: "job-42",
      session_id: "sess-1",
      stage: "GeneratingCoach",
      progress_pct: 90,
      eta_sec: 5,
      message: "AI 코치 리포트 생성 중",
    });

    expect(screen.getByText("AI 코칭 생성")).toBeInTheDocument();
    expect(screen.getByText("90%")).toBeInTheDocument();
  });

  it("sends cancel POST request and handles Cancelled state", async () => {
    const onComplete = vi.fn();
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ job_id: "job-42", cancelled: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const user = userEvent.setup();
    render(
      <JobProgressBar
        jobId="job-42"
        sessionId="sess-1"
        initialStage="DetectingRounds"
        onComplete={onComplete}
      />,
    );

    expect(screen.getByText("라운드 감지")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "분석 취소" }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/jobs/job-42/cancel",
        expect.objectContaining({ method: "POST" }),
      );
    });

    MockWebSocket.instances[0]!.sendEvent({
      job_id: "job-42",
      session_id: "sess-1",
      stage: "Cancelled",
      progress_pct: 35,
      eta_sec: 0,
      message: "사용자 요청으로 취소되었습니다.",
    });

    expect(screen.getByText("분석 취소됨")).toBeInTheDocument();
    expect(screen.getByText("사용자 요청으로 취소되었습니다.")).toBeInTheDocument();
    expect(onComplete).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "분석 취소" })).not.toBeInTheDocument();
  });

  it("handles Completed and Failed terminal states, cancel error UI, and WS close on unmount", async () => {
    const onComplete = vi.fn();
    const onError = vi.fn();
    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({ code: "JOB_NOT_FOUND", error: "Job already exited" }),
        { status: 404, headers: { "Content-Type": "application/json" } },
      ),
    );

    const user = userEvent.setup();
    const { unmount } = render(
      <JobProgressBar
        jobId="job-77"
        sessionId="sess-2"
        initialStage="ExtractingAudio"
        onComplete={onComplete}
        onError={onError}
      />,
    );

    await user.click(screen.getByRole("button", { name: "분석 취소" }));
    expect(
      await screen.findByText(/취소 실패 \(JOB_NOT_FOUND\): Job already exited/),
    ).toBeInTheDocument();

    MockWebSocket.instances[0]!.sendEvent({
      job_id: "job-77",
      session_id: "sess-2",
      stage: "Failed",
      progress_pct: 20,
      eta_sec: 0,
      message: "디코딩 오류",
    });
    expect(screen.getByText("분석 실패")).toBeInTheDocument();
    expect(screen.getByText("디코딩 오류")).toBeInTheDocument();
    expect(onError).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("button", { name: "분석 취소" })).not.toBeInTheDocument();

    // Verify Completed callback
    MockWebSocket.instances[0]!.sendEvent({
      job_id: "job-77",
      session_id: "sess-2",
      stage: "Completed",
      progress_pct: 100,
      eta_sec: 0,
      message: "분석 완료",
    });
    expect(screen.getByText("분석 완료")).toBeInTheDocument();
    expect(onComplete).toHaveBeenCalledTimes(1);

    const ws = MockWebSocket.instances[0]!;
    unmount();
    expect(ws.close).toHaveBeenCalledTimes(1);
  });
});
