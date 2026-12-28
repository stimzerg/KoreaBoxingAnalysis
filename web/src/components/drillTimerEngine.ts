import type { DrillPrescription } from "../types/api";

export interface DrillConfig {
  id: string;
  name: string;
  category?: string;
  focusKo?: string;
  rounds: number;
  workSec: number;
  restSec: number;
  prepareSec: number;
  warningSec: number; // 0 | 10 | 30
}

export const DRILL_PRESETS: readonly DrillConfig[] = [
  {
    id: "preset-amateur",
    name: "아마추어 스파링",
    category: "스파링",
    focusKo: "기본 잽 거리 유지와 펀치 직후 반대손 가드 복귀에 집중하세요.",
    rounds: 3,
    workSec: 180,
    restSec: 60,
    prepareSec: 5,
    warningSec: 10,
  },
  {
    id: "preset-hobby",
    name: "생활체육 스파링",
    category: "스파링",
    focusKo: "호흡을 일정하게 유지하고 단타보다 투원·원투 후 사이드 스텝을 연결하세요.",
    rounds: 3,
    workSec: 120,
    restSec: 60,
    prepareSec: 5,
    warningSec: 10,
  },
  {
    id: "preset-heavybag",
    name: "고강도 미트/샌드백",
    category: "컨디셔닝",
    focusKo: "강타 후 빠르게 가드를 닫고 마지막 10초 클랩 신호에 연타로 마무리하세요.",
    rounds: 6,
    workSec: 180,
    restSec: 60,
    prepareSec: 5,
    warningSec: 10,
  },
  {
    id: "preset-tabata",
    name: "타바타 쉐도우",
    category: "스피드",
    focusKo: "20초간 최대 회전 속도로 콤비네이션과 회피 스텝을 반복하세요.",
    rounds: 8,
    workSec: 20,
    restSec: 10,
    prepareSec: 5,
    warningSec: 0,
  },
];

function clampInt(val: number, min: number, max: number): number {
  if (!Number.isFinite(val)) return min;
  return Math.max(min, Math.min(max, Math.round(val)));
}

function parseDurationSec(rawValue: string, unit: string): number {
  const num = Number(rawValue);
  if (!Number.isFinite(num) || num <= 0) return 120;
  const u = unit.toLowerCase();
  if (u === "분" || u === "min" || u === "m") {
    return clampInt(num * 60, 10, 600);
  }
  return clampInt(num, 10, 600);
}

/**
 * Parses Korean or mixed coaching drill specs such as:
 * - "3라운드 × 2분" -> { rounds: 3, workSec: 120, restSec: 60 }
 * - "4세트 x 90초" -> { rounds: 4, workSec: 90, restSec: 45 }
 * - "5R × 3분 (휴식 1분)" -> { rounds: 5, workSec: 180, restSec: 60 }
 * - "2분 × 3라운드" -> { rounds: 3, workSec: 120, restSec: 60 }
 */
export function parseSetsRoundsSpec(setsRounds: string): {
  rounds: number;
  workSec: number;
  restSec: number;
} {
  const fallback = { rounds: 3, workSec: 120, restSec: 60 };
  const text = (setsRounds ?? "").trim();
  if (!text) return fallback;

  let rounds = fallback.rounds;
  let workSec = fallback.workSec;
  let restSec: number | null = null;

  // Explicit rest segment e.g. "(휴식 1분)", "휴식 30초", "rest 45s"
  const restMatch = text.match(/(?:휴식|rest)\s*(\d+(?:\.\d+)?)\s*(분|초|min|sec|m|s)/i);
  if (restMatch?.[1] && restMatch[2]) {
    const rNum = Number(restMatch[1]);
    const rUnit = restMatch[2].toLowerCase();
    restSec = rUnit === "분" || rUnit === "min" || rUnit === "m" ? rNum * 60 : rNum;
  }

  // Round/set count e.g. "3라운드", "4세트", "5R"
  const roundMatch = text.match(/(\d+)\s*(라운드|세트|회|r(?![a-z]))/i);
  if (roundMatch?.[1]) {
    rounds = clampInt(Number(roundMatch[1]), 1, 15);
  }

  // Work duration (excluding the matched rest substring)
  const textWithoutRest = restMatch ? text.replace(restMatch[0], " ") : text;
  const durMatch = textWithoutRest.match(/(\d+(?:\.\d+)?)\s*(분|초|min|sec|m|s)(?![a-z])/i);
  if (durMatch?.[1] && durMatch[2]) {
    workSec = parseDurationSec(durMatch[1], durMatch[2]);
  }

  const finalRest =
    restSec !== null
      ? clampInt(restSec, 0, 300)
      : workSec <= 30
        ? 15
        : workSec <= 90
          ? 45
          : 60;

  return { rounds, workSec, restSec: finalRest };
}

export function drillPrescriptionToConfig(
  drill: DrillPrescription,
  idx = 0,
): DrillConfig {
  const parsed = parseSetsRoundsSpec(drill.sets_rounds);
  return {
    id: `coach-drill-${idx}-${drill.name_ko}`,
    name: drill.name_ko,
    category: drill.category,
    focusKo: drill.focus_ko,
    rounds: parsed.rounds,
    workSec: parsed.workSec,
    restSec: parsed.restSec,
    prepareSec: 5,
    warningSec: parsed.workSec >= 30 ? 10 : 0,
  };
}

export type TimerPhase = "idle" | "prepare" | "work" | "rest" | "finished";

export type TimerCueEvent =
  | "prepare_start"
  | "countdown_pip"
  | "round_start"
  | "mid_round_focus"
  | "warning_clapper"
  | "round_end"
  | "rest_start"
  | "workout_complete";

export interface TimerState {
  phase: TimerPhase;
  currentRound: number;
  remainingMs: number;
  phaseDurationMs: number;
  isWarningActive: boolean;
  running: boolean;
  midRoundCueFired: boolean;
  completedWorkMs: number;
}

export function createInitialTimerState(cfg: DrillConfig): TimerState {
  return {
    phase: "idle",
    currentRound: 1,
    remainingMs: Math.max(0, cfg.prepareSec > 0 ? cfg.prepareSec : cfg.workSec) * 1000,
    phaseDurationMs: Math.max(1, cfg.prepareSec > 0 ? cfg.prepareSec : cfg.workSec) * 1000,
    isWarningActive: false,
    running: false,
    midRoundCueFired: false,
    completedWorkMs: 0,
  };
}

function enterWorkPhase(round: number, cfg: DrillConfig): TimerState {
  const durMs = Math.max(1, cfg.workSec) * 1000;
  return {
    phase: "work",
    currentRound: round,
    remainingMs: durMs,
    phaseDurationMs: durMs,
    isWarningActive: false,
    running: true,
    midRoundCueFired: false,
    completedWorkMs: 0,
  };
}

export function startTimer(
  state: TimerState,
  cfg: DrillConfig,
): { state: TimerState; cues: TimerCueEvent[] } {
  if (state.phase === "idle" || state.phase === "finished") {
    if (cfg.prepareSec > 0) {
      const durMs = cfg.prepareSec * 1000;
      return {
        state: {
          phase: "prepare",
          currentRound: 1,
          remainingMs: durMs,
          phaseDurationMs: durMs,
          isWarningActive: false,
          running: true,
          midRoundCueFired: false,
          completedWorkMs: 0,
        },
        cues: ["prepare_start"],
      };
    }
    return {
      state: enterWorkPhase(1, cfg),
      cues: ["round_start"],
    };
  }
  return {
    state: { ...state, running: true },
    cues: [],
  };
}

export function pauseTimer(state: TimerState): TimerState {
  return { ...state, running: false };
}

export function skipPhase(
  state: TimerState,
  cfg: DrillConfig,
): { state: TimerState; cues: TimerCueEvent[] } {
  if (state.phase === "idle" || state.phase === "finished") {
    return startTimer(state, cfg);
  }
  const next = tickTimer(state, cfg, state.remainingMs + 1, true);
  return next;
}

export function tickTimer(
  state: TimerState,
  cfg: DrillConfig,
  deltaMs: number,
  forceRun = false,
): { state: TimerState; cues: TimerCueEvent[] } {
  if ((!state.running && !forceRun) || deltaMs <= 0) {
    return { state, cues: [] };
  }
  if (state.phase === "idle" || state.phase === "finished") {
    return { state, cues: [] };
  }

  let cur: TimerState = { ...state };
  let remainingDelta = deltaMs;
  const cues: TimerCueEvent[] = [];

  while (remainingDelta > 0 && cur.phase !== "finished") {
    const prevRem = cur.remainingMs;
    const step = Math.min(remainingDelta, prevRem);
    const nextRem = prevRem - step;
    remainingDelta -= step;

    if (cur.phase === "work") {
      cur.completedWorkMs += step;
    }

    // 3-2-1 countdown pips for prepare & rest phases (or work before warning)
    if (cur.phase === "prepare" || cur.phase === "rest") {
      const prevSec = Math.ceil(prevRem / 1000);
      const nextSec = Math.ceil(nextRem / 1000);
      if (nextSec < prevSec && nextSec >= 1 && nextSec <= 3) {
        cues.push("countdown_pip");
      }
    }

    if (cur.phase === "work") {
      const halfMs = cur.phaseDurationMs / 2;
      if (!cur.midRoundCueFired && cfg.workSec >= 30 && prevRem > halfMs && nextRem <= halfMs && nextRem > 0) {
        cur.midRoundCueFired = true;
        cues.push("mid_round_focus");
      }

      if (cfg.warningSec > 0 && cfg.workSec > cfg.warningSec) {
        const warnMs = cfg.warningSec * 1000;
        if (!cur.isWarningActive && prevRem > warnMs && nextRem <= warnMs && nextRem > 0) {
          cur.isWarningActive = true;
          cues.push("warning_clapper");
        }
      }
    }

    cur.remainingMs = nextRem;

    if (cur.remainingMs <= 0) {
      if (cur.phase === "prepare") {
        const workDur = Math.max(1, cfg.workSec) * 1000;
        cur.phase = "work";
        cur.currentRound = 1;
        cur.remainingMs = workDur;
        cur.phaseDurationMs = workDur;
        cur.isWarningActive = false;
        cur.midRoundCueFired = false;
        cues.push("round_start");
      } else if (cur.phase === "work") {
        cues.push("round_end");
        if (cur.currentRound >= cfg.rounds) {
          cur.phase = "finished";
          cur.remainingMs = 0;
          cur.isWarningActive = false;
          cur.running = false;
          cues.push("workout_complete");
          break;
        }
        if (cfg.restSec > 0) {
          const restDur = cfg.restSec * 1000;
          cur.phase = "rest";
          cur.remainingMs = restDur;
          cur.phaseDurationMs = restDur;
          cur.isWarningActive = false;
          cur.midRoundCueFired = false;
          cues.push("rest_start");
        } else {
          const workDur = Math.max(1, cfg.workSec) * 1000;
          cur.currentRound += 1;
          cur.phase = "work";
          cur.remainingMs = workDur;
          cur.phaseDurationMs = workDur;
          cur.isWarningActive = false;
          cur.midRoundCueFired = false;
          cues.push("round_start");
        }
      } else if (cur.phase === "rest") {
        const workDur = Math.max(1, cfg.workSec) * 1000;
        cur.currentRound += 1;
        cur.phase = "work";
        cur.remainingMs = workDur;
        cur.phaseDurationMs = workDur;
        cur.isWarningActive = false;
        cur.midRoundCueFired = false;
        cues.push("round_start");
      }
    }
  }

  return { state: cur, cues };
}

export function formatClockMs(ms: number): string {
  const totalSec = Math.max(0, Math.ceil(ms / 1000));
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}
