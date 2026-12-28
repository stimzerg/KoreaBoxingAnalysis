import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { dispatchTimerCue, playBellSingle } from "../components/drillAudio";
import {
  createInitialTimerState,
  DRILL_PRESETS,
  formatClockMs,
  pauseTimer,
  skipPhase,
  startTimer,
  tickTimer,
  type DrillConfig,
  type TimerPhase,
  type TimerState,
} from "../components/drillTimerEngine";

const HISTORY_STORAGE_KEY = "kba_drill_history_v1";
const MAX_HISTORY_ENTRIES = 20;
const RING_RADIUS = 112;
const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;

export interface DrillHistoryEntry {
  id: string;
  date: string;
  name: string;
  rounds: number;
  workSec: number;
  totalWorkSec: number;
  completedAt: string;
}

export interface DrillTimerPageProps {
  initialQueue?: DrillConfig[];
  contextLabel?: string;
  onBackToCalendar?: () => void;
}

const PHASE_LABELS: Record<TimerPhase, string> = {
  idle: "대기",
  prepare: "준비",
  work: "라운드 진행",
  rest: "휴식",
  finished: "훈련 완료",
};

function todayIso(): string {
  const now = new Date();
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, "0");
  const d = String(now.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

function loadDrillHistory(): DrillHistoryEntry[] {
  try {
    const raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    return Array.isArray(parsed) ? (parsed as DrillHistoryEntry[]) : [];
  } catch {
    return [];
  }
}

function saveDrillHistory(entries: DrillHistoryEntry[]): void {
  try {
    window.localStorage.setItem(
      HISTORY_STORAGE_KEY,
      JSON.stringify(entries.slice(0, MAX_HISTORY_ENTRIES)),
    );
  } catch {
    // Ignore storage quota/privacy errors
  }
}

export function DrillTimerPage({
  initialQueue,
  contextLabel,
  onBackToCalendar,
}: DrillTimerPageProps) {
  const initialList =
    initialQueue && initialQueue.length > 0 ? initialQueue : [DRILL_PRESETS[0]!];

  const [queue, setQueue] = useState<DrillConfig[]>(initialList);
  const [queueIdx, setQueueIdx] = useState<number>(0);
  const [config, setConfig] = useState<DrillConfig>(initialList[0]!);
  const [timer, setTimer] = useState<TimerState>(() =>
    createInitialTimerState(initialList[0]!),
  );
  const [autoAdvance, setAutoAdvance] = useState<boolean>(true);
  const [soundEnabled, setSoundEnabled] = useState<boolean>(true);
  const [voiceEnabled, setVoiceEnabled] = useState<boolean>(false);
  const [volume, setVolume] = useState<number>(0.8);
  const [focusPulse, setFocusPulse] = useState<boolean>(false);
  const [history, setHistory] = useState<DrillHistoryEntry[]>(() => loadDrillHistory());

  const configRef = useRef<DrillConfig>(config);
  const timerRef = useRef<TimerState>(timer);
  const lastTickRef = useRef<number>(Date.now());
  const soundRef = useRef(soundEnabled);
  const voiceRef = useRef(voiceEnabled);
  const volRef = useRef(volume);
  const queueRef = useRef(queue);
  const queueIdxRef = useRef(queueIdx);
  const autoAdvanceRef = useRef(autoAdvance);

  configRef.current = config;
  timerRef.current = timer;
  soundRef.current = soundEnabled;
  voiceRef.current = voiceEnabled;
  volRef.current = volume;
  queueRef.current = queue;
  queueIdxRef.current = queueIdx;
  autoAdvanceRef.current = autoAdvance;

  // Reset queue if launched again from CoachingPanel with new drills
  useEffect(() => {
    if (initialQueue && initialQueue.length > 0) {
      setQueue(initialQueue);
      setQueueIdx(0);
      setConfig(initialQueue[0]!);
      setTimer(createInitialTimerState(initialQueue[0]!));
    }
  }, [initialQueue]);

  const recordCompletedWorkout = useCallback((cfg: DrillConfig, workMs: number) => {
    const entry: DrillHistoryEntry = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      date: todayIso(),
      name: cfg.name,
      rounds: cfg.rounds,
      workSec: cfg.workSec,
      totalWorkSec: Math.round(workMs / 1000),
      completedAt: new Date().toLocaleTimeString("ko-KR", {
        hour: "2-digit",
        minute: "2-digit",
      }),
    };
    setHistory((prev) => {
      const next = [entry, ...prev].slice(0, MAX_HISTORY_ENTRIES);
      saveDrillHistory(next);
      return next;
    });
  }, []);

  const emitCues = useCallback(
    (cues: ReturnType<typeof tickTimer>["cues"], nextState: TimerState, cfg: DrillConfig) => {
      for (const cue of cues) {
        if (cue === "mid_round_focus") {
          setFocusPulse(true);
          window.setTimeout(() => setFocusPulse(false), 3000);
        }
        dispatchTimerCue(cue, {
          soundEnabled: soundRef.current,
          voiceEnabled: voiceRef.current,
          volume: volRef.current,
          roundNumber: nextState.currentRound,
          drillName: cfg.name,
          focusKo: cfg.focusKo,
          warningSec: cfg.warningSec,
        });
      }
    },
    [],
  );

  const handleReset = useCallback((nextCfg?: DrillConfig) => {
    const target = nextCfg ?? configRef.current;
    const init = createInitialTimerState(target);
    timerRef.current = init;
    setTimer(init);
    setFocusPulse(false);
  }, []);

  const handleToggleStart = useCallback(() => {
    const cur = timerRef.current;
    const cfg = configRef.current;
    if (cur.running) {
      const paused = pauseTimer(cur);
      timerRef.current = paused;
      setTimer(paused);
      return;
    }
    lastTickRef.current = Date.now();
    const res = startTimer(cur, cfg);
    timerRef.current = res.state;
    setTimer(res.state);
    emitCues(res.cues, res.state, cfg);
  }, [emitCues]);

  const handleSkip = useCallback(() => {
    const cur = timerRef.current;
    const cfg = configRef.current;
    lastTickRef.current = Date.now();
    const res = skipPhase(cur, cfg);
    timerRef.current = res.state;
    setTimer(res.state);
    emitCues(res.cues, res.state, cfg);
    if (res.state.phase === "finished" && cur.phase !== "finished") {
      recordCompletedWorkout(cfg, res.state.completedWorkMs);
    }
  }, [emitCues, recordCompletedWorkout]);

  // Drift-free interval loop
  useEffect(() => {
    if (!timer.running) return;
    lastTickRef.current = Date.now();
    const id = window.setInterval(() => {
      const now = Date.now();
      const delta = Math.max(0, now - lastTickRef.current);
      lastTickRef.current = now;

      const cfg = configRef.current;
      const cur = timerRef.current;
      const res = tickTimer(cur, cfg, delta);
      if (res.cues.length > 0) {
        emitCues(res.cues, res.state, cfg);
      }

      if (res.state.phase === "finished" && cur.phase !== "finished") {
        recordCompletedWorkout(cfg, res.state.completedWorkMs);
        const q = queueRef.current;
        const qi = queueIdxRef.current;
        if (autoAdvanceRef.current && qi + 1 < q.length) {
          const nextIdx = qi + 1;
          const nextCfg = q[nextIdx]!;
          queueIdxRef.current = nextIdx;
          configRef.current = nextCfg;
          setQueueIdx(nextIdx);
          setConfig(nextCfg);
          const started = startTimer(createInitialTimerState(nextCfg), nextCfg);
          timerRef.current = started.state;
          setTimer(started.state);
          emitCues(started.cues, started.state, nextCfg);
          return;
        }
      }
      timerRef.current = res.state;
      setTimer(res.state);
    }, 100);
    return () => window.clearInterval(id);
  }, [timer.running, emitCues, recordCompletedWorkout]);

  // Keyboard shortcuts: Space, R, N, M
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") {
        return;
      }
      if (e.code === "Space") {
        e.preventDefault();
        handleToggleStart();
      } else if (e.key === "r" || e.key === "R") {
        handleReset();
      } else if (e.key === "n" || e.key === "N") {
        handleSkip();
      } else if (e.key === "m" || e.key === "M") {
        setSoundEnabled((prev) => !prev);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleToggleStart, handleReset, handleSkip]);

  const applyPreset = (preset: DrillConfig) => {
    setConfig({ ...preset });
    setQueue([{ ...preset }]);
    setQueueIdx(0);
    handleReset(preset);
  };

  const selectQueueItem = (idx: number) => {
    const item = queue[idx];
    if (!item) return;
    setQueueIdx(idx);
    setConfig({ ...item });
    handleReset(item);
  };

  const updateCustomField = <K extends keyof DrillConfig>(
    key: K,
    value: DrillConfig[K],
  ) => {
    setConfig((prev) => {
      const updated = { ...prev, [key]: value };
      if (!timerRef.current.running && timerRef.current.phase === "idle") {
        setTimer(createInitialTimerState(updated));
      }
      return updated;
    });
  };

  const clearHistory = () => {
    setHistory([]);
    saveDrillHistory([]);
  };

  const progressRatio =
    timer.phaseDurationMs > 0
      ? Math.max(0, Math.min(1, timer.remainingMs / timer.phaseDurationMs))
      : 0;
  const strokeDashoffset = RING_CIRCUMFERENCE * (1 - progressRatio);

  const phaseBadgeText =
    timer.phase === "work" && timer.isWarningActive
      ? `${config.warningSec}초 경고!`
      : PHASE_LABELS[timer.phase];
  const phaseClass =
    timer.phase === "work" && timer.isWarningActive
      ? "phase-warning"
      : `phase-${timer.phase}`;

  const todayStats = useMemo(() => {
    const today = todayIso();
    let rounds = 0;
    let totalSec = 0;
    for (const h of history) {
      if (h.date === today) {
        rounds += h.rounds;
        totalSec += h.totalWorkSec;
      }
    }
    return { rounds, totalMin: Math.round(totalSec / 60) };
  }, [history]);

  return (
    <div className="page-container">
      <header className="page-header">
        <div>
          <h1 className="page-title">복싱 드릴 라운드 타이머</h1>
          <p className="page-subtitle">
            오프라인 Web Audio 벨·10초 경고 클랩·한국어 음성 큐로 AI 코칭 드릴을 체육관에서 바로 훈련합니다.
            {contextLabel ? (
              <span className="timer-context-chip">연동: {contextLabel}</span>
            ) : null}
          </p>
        </div>
        <div className="header-actions">
          {onBackToCalendar ? (
            <button type="button" className="btn btn-ghost btn-sm" onClick={onBackToCalendar}>
              캘린더
            </button>
          ) : null}
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => playBellSingle(volume)}
          >
            벨 소리 테스트
          </button>
        </div>
      </header>

      <div className="timer-layout-grid">
        {/* Main Ring Clock */}
        <section className={`panel-card timer-stage-card ${phaseClass}`} aria-label="라운드 타이머">
          <div className="timer-stage-top">
            <span className={`timer-phase-badge ${phaseClass}`} data-testid="timer-phase">
              {phaseBadgeText}
            </span>
            <strong className="timer-round-label" data-testid="timer-round">
              {timer.currentRound} / {config.rounds} 라운드
            </strong>
          </div>

          <h2 className="timer-drill-name">{config.name}</h2>

          <div className="timer-ring-wrap">
            <svg viewBox="0 0 260 260" className="timer-ring-svg" aria-hidden="true">
              <circle
                cx="130"
                cy="130"
                r={RING_RADIUS}
                className="timer-ring-bg"
              />
              <circle
                cx="130"
                cy="130"
                r={RING_RADIUS}
                className={`timer-ring-fg ${phaseClass}`}
                strokeDasharray={RING_CIRCUMFERENCE}
                strokeDashoffset={strokeDashoffset}
                transform="rotate(-90 130 130)"
              />
            </svg>
            <div className="timer-clock-overlay">
              <div className="timer-clock-digits" data-testid="timer-clock">
                {formatClockMs(timer.remainingMs)}
              </div>
              <div className="muted-text">
                {config.workSec}초 작업 · {config.restSec}초 휴식
              </div>
            </div>
          </div>

          {config.focusKo ? (
            <div className={`timer-focus-banner ${focusPulse ? "is-pulsing" : ""}`}>
              <strong>코칭 집중 포인트:</strong> {config.focusKo}
            </div>
          ) : null}

          <div className="timer-primary-controls">
            <button
              type="button"
              className="btn btn-primary timer-start-btn"
              onClick={handleToggleStart}
            >
              {timer.running ? "일시정지" : timer.phase === "idle" || timer.phase === "finished" ? "시작" : "계속"}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleSkip}
            >
              다음 단계
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => handleReset()}
            >
              리셋
            </button>
          </div>

          <div className="timer-audio-controls">
            <label className="checkbox-inline">
              <input
                type="checkbox"
                checked={soundEnabled}
                onChange={(e) => setSoundEnabled(e.target.checked)}
              />
              벨/클랩 소리
            </label>
            <label className="checkbox-inline">
              <input
                type="checkbox"
                checked={voiceEnabled}
                onChange={(e) => setVoiceEnabled(e.target.checked)}
              />
              한국어 음성 안내 (TTS)
            </label>
            <label className="timer-volume-label">
              음량
              <input
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={volume}
                onChange={(e) => setVolume(Number(e.target.value))}
              />
            </label>
          </div>
          <p className="muted-text timer-shortcut-hint">
            단축키: Space(시작/일시정지) · N(다음 단계) · R(리셋) · M(음소거)
          </p>
        </section>

        {/* Right sidebar: Presets, Queue, Custom Config */}
        <div className="timer-sidebar-col">
          <section className="panel-card" aria-label="프리셋 선택">
            <h2 className="panel-title">빠른 프리셋</h2>
            <div className="timer-preset-grid">
              {DRILL_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  className={`timer-preset-btn ${config.id === preset.id ? "is-active" : ""}`}
                  onClick={() => applyPreset(preset)}
                >
                  <strong>{preset.name}</strong>
                  <span>
                    {preset.rounds}R × {preset.workSec}초 / 휴식 {preset.restSec}초
                  </span>
                </button>
              ))}
            </div>
          </section>

          {queue.length > 1 ? (
            <section className="panel-card" aria-label="드릴 루틴 대기열">
              <div className="settings-card-head">
                <h2 className="panel-title" style={{ marginBottom: 0 }}>
                  드릴 루틴 ({queue.length}개)
                </h2>
                <label className="checkbox-inline">
                  <input
                    type="checkbox"
                    checked={autoAdvance}
                    onChange={(e) => setAutoAdvance(e.target.checked)}
                  />
                  자동 다음 드릴
                </label>
              </div>
              <ol className="timer-queue-list">
                {queue.map((item, idx) => (
                  <li key={item.id}>
                    <button
                      type="button"
                      className={`timer-queue-item ${idx === queueIdx ? "is-active" : ""}`}
                      onClick={() => selectQueueItem(idx)}
                    >
                      <strong>{item.name}</strong>
                      <span>
                        {item.rounds}R × {item.workSec}초
                      </span>
                    </button>
                  </li>
                ))}
              </ol>
            </section>
          ) : null}

          <section className="panel-card" aria-label="타이머 세부 설정">
            <h2 className="panel-title">커스텀 인터벌 설정</h2>
            <div className="field-grid">
              <div className="field-group">
                <label htmlFor="timer-rounds-input">라운드 수</label>
                <input
                  id="timer-rounds-input"
                  type="number"
                  min={1}
                  max={15}
                  value={config.rounds}
                  onChange={(e) =>
                    updateCustomField(
                      "rounds",
                      Math.max(1, Math.min(15, Number(e.target.value) || 1)),
                    )
                  }
                />
              </div>
              <div className="field-group">
                <label htmlFor="timer-work-input">라운드 시간 (초)</label>
                <input
                  id="timer-work-input"
                  type="number"
                  min={10}
                  max={600}
                  value={config.workSec}
                  onChange={(e) =>
                    updateCustomField(
                      "workSec",
                      Math.max(10, Math.min(600, Number(e.target.value) || 10)),
                    )
                  }
                />
              </div>
              <div className="field-group">
                <label htmlFor="timer-rest-input">휴식 시간 (초)</label>
                <input
                  id="timer-rest-input"
                  type="number"
                  min={0}
                  max={300}
                  value={config.restSec}
                  onChange={(e) =>
                    updateCustomField(
                      "restSec",
                      Math.max(0, Math.min(300, Number(e.target.value) || 0)),
                    )
                  }
                />
              </div>
              <div className="field-group">
                <label htmlFor="timer-prepare-input">준비 시간 (초)</label>
                <input
                  id="timer-prepare-input"
                  type="number"
                  min={0}
                  max={30}
                  value={config.prepareSec}
                  onChange={(e) =>
                    updateCustomField(
                      "prepareSec",
                      Math.max(0, Math.min(30, Number(e.target.value) || 0)),
                    )
                  }
                />
              </div>
              <div className="field-group">
                <label htmlFor="timer-warning-select">종료 경고 시점</label>
                <select
                  id="timer-warning-select"
                  value={config.warningSec}
                  onChange={(e) => updateCustomField("warningSec", Number(e.target.value))}
                >
                  <option value={0}>없음</option>
                  <option value={10}>10초 전 클랩</option>
                  <option value={30}>30초 전 클랩</option>
                </select>
              </div>
            </div>
          </section>
        </div>
      </div>

      {/* Local Training History */}
      <section className="panel-card" aria-label="오늘의 드릴 훈련 기록">
        <div className="settings-card-head">
          <div>
            <h2 className="panel-title" style={{ marginBottom: "0.2rem" }}>
              로컬 훈련 기록
            </h2>
            <p className="muted-text" style={{ margin: 0 }}>
              오늘 완료: <strong>{todayStats.rounds}라운드</strong> · 약{" "}
              <strong>{todayStats.totalMin}분</strong>
            </p>
          </div>
          {history.length > 0 ? (
            <button type="button" className="btn btn-ghost btn-sm" onClick={clearHistory}>
              기록 초기화
            </button>
          ) : null}
        </div>
        {history.length === 0 ? (
          <p className="muted-text" style={{ margin: 0 }}>
            아직 완료된 드릴 기록이 없습니다. 타이머를 끝까지 마치면 자동으로 저장됩니다.
          </p>
        ) : (
          <ul className="timer-history-list">
            {history.map((h) => (
              <li key={h.id} className="timer-history-item">
                <div>
                  <strong>{h.name}</strong>
                  <span className="muted-text">
                    {" · "}
                    {h.rounds}R × {h.workSec}초 (총 {h.totalWorkSec}초)
                  </span>
                </div>
                <span className="muted-text">
                  {h.date} {h.completedAt}
                </span>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
