import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { drillPrescriptionToConfig } from "../components/drillTimerEngine";
import { DrillTimerPage } from "./DrillTimerPage";

describe("DrillTimerPage", () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-12-28T10:00:00Z"));
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("switches presets, counts through prepare -> work -> warning -> rest -> finished, and logs history", () => {
    render(<DrillTimerPage />);

    expect(screen.getByTestId("timer-phase")).toHaveTextContent("대기");
    expect(screen.getByTestId("timer-round")).toHaveTextContent("1 / 3 라운드");

    // Select Tabata preset then customize to quick 2R x 15s / 2s rest / 2s prepare / 10s warning
    fireEvent.click(screen.getByRole("button", { name: /타바타 쉐도우/ }));
    expect(screen.getByTestId("timer-round")).toHaveTextContent("1 / 8 라운드");

    fireEvent.change(screen.getByLabelText("라운드 수"), { target: { value: "2" } });
    fireEvent.change(screen.getByLabelText("라운드 시간 (초)"), { target: { value: "15" } });
    fireEvent.change(screen.getByLabelText("휴식 시간 (초)"), { target: { value: "2" } });
    fireEvent.change(screen.getByLabelText("준비 시간 (초)"), { target: { value: "2" } });
    fireEvent.change(screen.getByLabelText("종료 경고 시점"), { target: { value: "10" } });

    // Start via Space keyboard shortcut
    fireEvent.keyDown(window, { code: "Space" });
    expect(screen.getByTestId("timer-phase")).toHaveTextContent("준비");

    // Advance 2s -> Round 1 work
    act(() => {
      vi.advanceTimersByTime(2100);
    });
    expect(screen.getByTestId("timer-phase")).toHaveTextContent("라운드 진행");

    // Advance 5s -> warning active (<= 10s left)
    act(() => {
      vi.advanceTimersByTime(5100);
    });
    expect(screen.getByTestId("timer-phase")).toHaveTextContent("10초 경고!");

    // Finish round 1 -> rest
    act(() => {
      vi.advanceTimersByTime(10100);
    });
    expect(screen.getByTestId("timer-phase")).toHaveTextContent("휴식");

    // Finish rest -> round 2 work
    act(() => {
      vi.advanceTimersByTime(2200);
    });
    expect(screen.getByTestId("timer-phase")).toHaveTextContent("라운드 진행");
    expect(screen.getByTestId("timer-round")).toHaveTextContent("2 / 2 라운드");

    // Finish round 2 -> workout complete + history saved
    act(() => {
      vi.advanceTimersByTime(15500);
    });
    expect(screen.getByTestId("timer-phase")).toHaveTextContent("훈련 완료");
    expect(screen.getByText(/오늘 완료:/)).toHaveTextContent("2라운드");

    // Reset via R keyboard shortcut
    fireEvent.keyDown(window, { key: "r" });
    expect(screen.getByTestId("timer-phase")).toHaveTextContent("대기");
  });

  it("loads a coaching drill routine queue", () => {
    const queue = [
      drillPrescriptionToConfig(
        {
          category: "방어",
          name_ko: "거울 가드 고정 드릴",
          sets_rounds: "3라운드 × 2분",
          focus_ko: "턱을 당기고 반대손을 볼에 붙이세요.",
        },
        0,
      ),
      drillPrescriptionToConfig(
        {
          category: "공격",
          name_ko: "투잽 사이드 스텝",
          sets_rounds: "2라운드 × 1분",
          focus_ko: "두 번째 잽 뒤 왼쪽으로 피벗합니다.",
        },
        1,
      ),
    ];

    render(<DrillTimerPage initialQueue={queue} contextLabel="홍프로" />);
    expect(screen.getByText("연동: 홍프로")).toBeInTheDocument();
    expect(screen.getByText("드릴 루틴 (2개)")).toBeInTheDocument();
    expect(screen.getByText(/턱을 당기고 반대손을 볼에 붙이세요/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /투잽 사이드 스텝/ }));
    expect(screen.getByTestId("timer-round")).toHaveTextContent("1 / 2 라운드");
  });
});
