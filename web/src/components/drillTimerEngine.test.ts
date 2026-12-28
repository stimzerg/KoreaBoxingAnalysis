import { describe, expect, it } from "vitest";
import {
  createInitialTimerState,
  DRILL_PRESETS,
  drillPrescriptionToConfig,
  formatClockMs,
  parseSetsRoundsSpec,
  skipPhase,
  startTimer,
  tickTimer,
  type DrillConfig,
} from "./drillTimerEngine";

describe("drillTimerEngine", () => {
  it("parses Korean and mixed sets/rounds coaching specs safely", () => {
    expect(parseSetsRoundsSpec("3라운드 × 2분")).toEqual({
      rounds: 3,
      workSec: 120,
      restSec: 60,
    });
    expect(parseSetsRoundsSpec("4세트 x 90초")).toEqual({
      rounds: 4,
      workSec: 90,
      restSec: 45,
    });
    expect(parseSetsRoundsSpec("5R × 3분 (휴식 1분)")).toEqual({
      rounds: 5,
      workSec: 180,
      restSec: 60,
    });
    expect(parseSetsRoundsSpec("2분 × 3라운드")).toEqual({
      rounds: 3,
      workSec: 120,
      restSec: 60,
    });
    expect(parseSetsRoundsSpec("")).toEqual({
      rounds: 3,
      workSec: 120,
      restSec: 60,
    });
  });

  it("converts DrillPrescription into DrillConfig", () => {
    const cfg = drillPrescriptionToConfig(
      {
        category: "방어",
        name_ko: "거울 앞 반대손 가드 고정 드릴",
        sets_rounds: "4라운드 × 2분",
        focus_ko: "턱 높이를 낮게 유지",
      },
      1,
    );
    expect(cfg.name).toBe("거울 앞 반대손 가드 고정 드릴");
    expect(cfg.rounds).toBe(4);
    expect(cfg.workSec).toBe(120);
    expect(cfg.restSec).toBe(60);
    expect(cfg.warningSec).toBe(10);
  });

  it("transitions prepare -> work (mid-round + warning) -> rest -> round 2 -> finished with exact cues", () => {
    const cfg: DrillConfig = {
      id: "t1",
      name: "테스트 드릴",
      rounds: 2,
      workSec: 40,
      restSec: 5,
      prepareSec: 3,
      warningSec: 10,
    };

    let s = createInitialTimerState(cfg);
    expect(s.phase).toBe("idle");
    const started = startTimer(s, cfg);
    s = started.state;
    expect(s.phase).toBe("prepare");
    expect(started.cues).toEqual(["prepare_start"]);

    // Step through 3s prepare one second at a time -> pips + round_start
    const r1 = tickTimer(s, cfg, 1000);
    s = r1.state;
    expect(r1.cues).toContain("countdown_pip");
    const r2 = tickTimer(s, cfg, 1000);
    s = r2.state;
    expect(r2.cues).toContain("countdown_pip");
    const r3 = tickTimer(s, cfg, 1000);
    s = r3.state;
    expect(s.phase).toBe("work");
    expect(s.currentRound).toBe(1);
    expect(r3.cues).toContain("round_start");

    // Advance to 20s remaining -> mid_round_focus fires
    const mid = tickTimer(s, cfg, 20000);
    s = mid.state;
    expect(mid.cues).toContain("mid_round_focus");
    expect(s.isWarningActive).toBe(false);

    // Advance to 10s remaining -> warning_clapper fires
    const warn = tickTimer(s, cfg, 10000);
    s = warn.state;
    expect(warn.cues).toContain("warning_clapper");
    expect(s.isWarningActive).toBe(true);

    // Finish round 1 -> round_end + rest_start
    const endR1 = tickTimer(s, cfg, 10000);
    s = endR1.state;
    expect(s.phase).toBe("rest");
    expect(endR1.cues).toEqual(["round_end", "rest_start"]);

    // Skip rest -> round 2 work
    const skip = skipPhase(s, cfg);
    s = skip.state;
    expect(s.phase).toBe("work");
    expect(s.currentRound).toBe(2);
    expect(skip.cues).toContain("round_start");

    // Complete round 2 in one jump -> workout_complete
    const fin = tickTimer(s, cfg, 40000);
    s = fin.state;
    expect(s.phase).toBe("finished");
    expect(s.running).toBe(false);
    expect(fin.cues).toContain("round_end");
    expect(fin.cues).toContain("workout_complete");
    expect(s.completedWorkMs).toBe(80000);
  });

  it("handles prepareSec=0 and restSec=0 cleanly", () => {
    const cfg: DrillConfig = {
      ...DRILL_PRESETS[0]!,
      rounds: 2,
      workSec: 15,
      restSec: 0,
      prepareSec: 0,
      warningSec: 0,
    };
    const st = startTimer(createInitialTimerState(cfg), cfg);
    expect(st.state.phase).toBe("work");
    expect(st.cues).toEqual(["round_start"]);

    const next = tickTimer(st.state, cfg, 15000);
    expect(next.state.phase).toBe("work");
    expect(next.state.currentRound).toBe(2);
    expect(next.cues).toEqual(["round_end", "round_start"]);

    expect(formatClockMs(65100)).toBe("01:06");
    expect(formatClockMs(0)).toBe("00:00");
  });
});
