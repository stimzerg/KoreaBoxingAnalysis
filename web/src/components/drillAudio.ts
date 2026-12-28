import type { TimerCueEvent } from "./drillTimerEngine";

let sharedAudioCtx: AudioContext | null = null;

function getAudioContext(): AudioContext | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as {
    AudioContext?: typeof AudioContext;
    webkitAudioContext?: typeof AudioContext;
  };
  const Ctor = w.AudioContext ?? w.webkitAudioContext;
  if (!Ctor) return null;
  try {
    if (!sharedAudioCtx) {
      sharedAudioCtx = new Ctor();
    }
    if (sharedAudioCtx.state === "suspended") {
      void sharedAudioCtx.resume?.().catch(() => undefined);
    }
    return sharedAudioCtx;
  } catch {
    return null;
  }
}

function clampVol(volume: number): number {
  if (!Number.isFinite(volume)) return 0.7;
  return Math.max(0, Math.min(1, volume));
}

function ringBellAt(ctx: AudioContext, startTime: number, volume: number): void {
  const master = ctx.createGain();
  master.gain.setValueAtTime(0.0001, startTime);
  master.gain.linearRampToValueAtTime(clampVol(volume) * 0.45, startTime + 0.006);
  master.gain.exponentialRampToValueAtTime(0.0001, startTime + 1.2);
  master.connect(ctx.destination);

  const partials = [
    { freq: 880, gain: 0.55 },
    { freq: 1760, gain: 0.3 },
    { freq: 2637, gain: 0.2 },
    { freq: 3520, gain: 0.12 },
  ];
  for (const p of partials) {
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(p.freq, startTime);
    g.gain.setValueAtTime(p.gain, startTime);
    osc.connect(g);
    g.connect(master);
    osc.start(startTime);
    osc.stop(startTime + 1.25);
  }
}

export function playBellSingle(volume = 0.8): void {
  const ctx = getAudioContext();
  if (!ctx) return;
  ringBellAt(ctx, ctx.currentTime + 0.01, volume);
}

export function playBellTriple(volume = 0.8): void {
  const ctx = getAudioContext();
  if (!ctx) return;
  const t0 = ctx.currentTime + 0.01;
  ringBellAt(ctx, t0, volume);
  ringBellAt(ctx, t0 + 0.22, volume);
  ringBellAt(ctx, t0 + 0.44, volume);
}

export function playClapperWarning(volume = 0.8): void {
  const ctx = getAudioContext();
  if (!ctx) return;
  const t0 = ctx.currentTime + 0.01;
  const vol = clampVol(volume);
  for (const offset of [0, 0.13, 0.26]) {
    const start = t0 + offset;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = "square";
    osc.frequency.setValueAtTime(1400, start);
    osc.frequency.exponentialRampToValueAtTime(420, start + 0.045);
    g.gain.setValueAtTime(0.0001, start);
    g.gain.linearRampToValueAtTime(vol * 0.4, start + 0.003);
    g.gain.exponentialRampToValueAtTime(0.0001, start + 0.055);
    osc.connect(g);
    g.connect(ctx.destination);
    osc.start(start);
    osc.stop(start + 0.06);
  }
}

export function playCountdownPip(volume = 0.7): void {
  const ctx = getAudioContext();
  if (!ctx) return;
  const start = ctx.currentTime + 0.01;
  const osc = ctx.createOscillator();
  const g = ctx.createGain();
  osc.type = "sine";
  osc.frequency.setValueAtTime(1000, start);
  g.gain.setValueAtTime(0.0001, start);
  g.gain.linearRampToValueAtTime(clampVol(volume) * 0.25, start + 0.005);
  g.gain.exponentialRampToValueAtTime(0.0001, start + 0.08);
  osc.connect(g);
  g.connect(ctx.destination);
  osc.start(start);
  osc.stop(start + 0.09);
}

export function speakKoreanCue(text: string, enabled: boolean): void {
  if (!enabled || !text.trim() || typeof window === "undefined") return;
  const synth = window.speechSynthesis;
  if (!synth || typeof SpeechSynthesisUtterance === "undefined") return;
  try {
    synth.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = "ko-KR";
    utter.rate = 1.05;
    synth.speak(utter);
  } catch {
    // Safe no-op on unsupported engines
  }
}

export function dispatchTimerCue(
  cue: TimerCueEvent,
  opts: {
    soundEnabled: boolean;
    voiceEnabled: boolean;
    volume: number;
    roundNumber: number;
    drillName: string;
    focusKo?: string;
    warningSec: number;
  },
): void {
  switch (cue) {
    case "prepare_start":
      if (opts.voiceEnabled) speakKoreanCue(`${opts.drillName} 준비하세요.`, true);
      break;
    case "countdown_pip":
      if (opts.soundEnabled) playCountdownPip(opts.volume);
      break;
    case "round_start":
      if (opts.soundEnabled) playBellSingle(opts.volume);
      if (opts.voiceEnabled) speakKoreanCue(`${opts.roundNumber}라운드 시작!`, true);
      break;
    case "mid_round_focus":
      if (opts.voiceEnabled && opts.focusKo) {
        speakKoreanCue(`집중 포인트: ${opts.focusKo}`, true);
      }
      break;
    case "warning_clapper":
      if (opts.soundEnabled) playClapperWarning(opts.volume);
      if (opts.voiceEnabled && opts.warningSec > 0) {
        speakKoreanCue(`${opts.warningSec}초 남았습니다!`, true);
      }
      break;
    case "round_end":
      if (opts.soundEnabled) playBellTriple(opts.volume);
      break;
    case "rest_start":
      if (opts.voiceEnabled) speakKoreanCue("휴식하세요.", true);
      break;
    case "workout_complete":
      if (opts.soundEnabled) playBellTriple(opts.volume);
      if (opts.voiceEnabled) speakKoreanCue("훈련을 완료했습니다. 수고하셨습니다!", true);
      break;
  }
}
