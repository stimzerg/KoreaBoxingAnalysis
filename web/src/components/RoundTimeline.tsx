import { memo, useEffect, useMemo, useRef, useState } from "react";
import { ApiClientError, patchSessionRounds } from "../api/client";
import type { RecomputeResponse, RoundSegment } from "../types/api";
import { formatTimeMs } from "./labels";

export interface RoundTimelineProps {
  sessionId: string;
  rounds: RoundSegment[];
  durationMs: number;
  currentTimeMs?: number;
  defaultEditorOpen?: boolean;
  onSeek: (timeMs: number) => void;
  onSaved?: (res: RecomputeResponse) => void;
}

function isPartialRound(round: RoundSegment): boolean {
  return round.is_partial || /partial/i.test(round.label);
}

function shortRoundLabel(round: RoundSegment): string {
  return `${round.round_number}R`;
}

function validateRounds(rounds: RoundSegment[]): string | null {
  if (rounds.length === 0) return null;
  for (const r of rounds) {
    if (!Number.isFinite(r.start_ms) || !Number.isFinite(r.end_ms)) {
      return `${shortRoundLabel(r)} 시간이 유효한 숫자가 아닙니다.`;
    }
    if (r.start_ms < 0 || r.end_ms < 0) {
      return `${shortRoundLabel(r)} 시간은 0초 이상이어야 합니다.`;
    }
    if (r.start_ms >= r.end_ms) {
      return `${shortRoundLabel(r)} 시작 시간은 종료 시간보다 작아야 합니다.`;
    }
  }
  const sorted = [...rounds].sort((a, b) => a.start_ms - b.start_ms);
  for (let i = 1; i < sorted.length; i++) {
    const prev = sorted[i - 1];
    const curr = sorted[i];
    if (prev && curr && prev.end_ms > curr.start_ms) {
      return `${shortRoundLabel(prev)} 종료와 ${shortRoundLabel(curr)} 시작 구간이 서로 겹칩니다.`;
    }
  }
  return null;
}

interface DragState {
  roundId: string;
  edge: "start" | "end";
}

function RoundTimelineInner({
  sessionId,
  rounds,
  durationMs,
  currentTimeMs = 0,
  defaultEditorOpen = true,
  onSeek,
  onSaved,
}: RoundTimelineProps) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const [draftRounds, setDraftRounds] = useState<RoundSegment[]>(rounds);
  const [editorOpen, setEditorOpen] = useState(defaultEditorOpen);
  const [dragState, setDragState] = useState<DragState | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    setDraftRounds(rounds);
    setError(null);
  }, [rounds]);

  const totalMs = useMemo(() => {
    const maxRoundEnd = draftRounds.reduce((acc, r) => Math.max(acc, r.end_ms), 0);
    return Math.max(durationMs, maxRoundEnd, 1000);
  }, [draftRounds, durationMs]);

  const isDirty = useMemo(() => {
    if (draftRounds.length !== rounds.length) return true;
    return draftRounds.some((r, idx) => {
      const orig = rounds[idx];
      return !orig || r.start_ms !== orig.start_ms || r.end_ms !== orig.end_ms;
    });
  }, [draftRounds, rounds]);

  const updateRoundEdge = (roundId: string, edge: "start" | "end", nextMs: number) => {
    const clamped = Math.max(0, Math.round(nextMs));
    setDraftRounds((prev) =>
      prev.map((r) => {
        if (r.id !== roundId) return r;
        return edge === "start"
          ? { ...r, start_ms: clamped }
          : { ...r, end_ms: clamped };
      }),
    );
    setError(null);
    setNotice(null);
  };

  useEffect(() => {
    if (!dragState) return;

    const handleMove = (e: PointerEvent) => {
      const track = trackRef.current;
      if (!track) return;
      const rect = track.getBoundingClientRect();
      if (rect.width <= 0) return;
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      updateRoundEdge(dragState.roundId, dragState.edge, ratio * totalMs);
    };

    const handleUp = () => {
      setDragState(null);
    };

    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", handleUp);
    window.addEventListener("pointercancel", handleUp);
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", handleUp);
      window.removeEventListener("pointercancel", handleUp);
    };
  }, [dragState, totalMs]);

  const handleSave = async () => {
    const validationErr = validateRounds(draftRounds);
    if (validationErr) {
      setError(validationErr);
      setNotice(null);
      return;
    }

    setSaving(true);
    setError(null);
    setNotice(null);
    try {
      const res = await patchSessionRounds(sessionId, { rounds: draftRounds });
      setDraftRounds(res.rounds);
      setNotice("라운드 경계를 저장하고 지표를 재계산했습니다.");
      onSaved?.(res);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(`저장 실패 (${err.code}): ${err.message}`);
      } else {
        setError("라운드 경계 저장 중 오류가 발생했습니다.");
      }
    } finally {
      setSaving(false);
    }
  };

  const playheadPct = Math.max(0, Math.min(100, (currentTimeMs / totalMs) * 100));

  return (
    <section className="panel-card round-timeline-card" aria-label="라운드 타임라인">
      <div className="timeline-header">
        <div>
          <h2 className="panel-title" style={{ marginBottom: editorOpen ? "0.2rem" : 0 }}>
            라운드 타임라인
          </h2>
          {editorOpen ? (
            <p className="muted-text" style={{ margin: 0 }}>
              라운드를 클릭해 이동하고, 양끝 핸들을 드래그하거나 아래 초 단위 입력으로 경계를 보정하세요.
            </p>
          ) : null}
        </div>
        <div className="header-actions">
          {draftRounds.length > 0 ? (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              aria-expanded={editorOpen}
              onClick={() => setEditorOpen((prev) => !prev)}
            >
              {editorOpen ? "편집 닫기" : "경계 편집"}
            </button>
          ) : null}
          {isDirty ? (
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => {
                setDraftRounds(rounds);
                setError(null);
                setNotice(null);
              }}
              disabled={saving}
            >
              변경 취소
            </button>
          ) : null}
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={handleSave}
            disabled={saving || draftRounds.length === 0}
          >
            {saving ? "저장 중…" : "라운드 저장"}
          </button>
        </div>
      </div>

      {draftRounds.length === 0 ? (
        <p className="muted-text">감지된 라운드가 없습니다. 분석 실행 후 타임라인이 표시됩니다.</p>
      ) : (
        <>
          <div className="timeline-track" ref={trackRef}>
            <div
              className="timeline-playhead"
              style={{ left: `${playheadPct}%` }}
              aria-hidden="true"
            />
            {draftRounds.map((round) => {
              const leftPct = Math.max(0, Math.min(100, (round.start_ms / totalMs) * 100));
              const widthPct = Math.max(
                2,
                Math.min(100 - leftPct, ((round.end_ms - round.start_ms) / totalMs) * 100),
              );
              const partial = isPartialRound(round);

              return (
                <div
                  key={round.id}
                  data-testid={`round-block-${round.id}`}
                  className={`timeline-round ${partial ? "is-partial" : ""}`}
                  style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                  role="button"
                  tabIndex={0}
                  onClick={() => onSeek(round.start_ms)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSeek(round.start_ms);
                    }
                  }}
                >
                  <button
                    type="button"
                    data-testid={`round-start-handle-${round.id}`}
                    className="timeline-handle handle-start"
                    aria-label={`${shortRoundLabel(round)} 시작 핸들`}
                    onClick={(e) => e.stopPropagation()}
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      setDragState({ roundId: round.id, edge: "start" });
                    }}
                  />
                  <div className="timeline-round-content">
                    <span className="timeline-round-label">{shortRoundLabel(round)}</span>
                    {partial ? <span className="partial-badge">PARTIAL_R1</span> : null}
                    {round.corner_swapped ? (
                      <span className="swapped-badge">스왑됨</span>
                    ) : null}
                    <span className="timeline-round-time">
                      {formatTimeMs(round.start_ms)}–{formatTimeMs(round.end_ms)}
                    </span>
                  </div>
                  <button
                    type="button"
                    data-testid={`round-end-handle-${round.id}`}
                    className="timeline-handle handle-end"
                    aria-label={`${shortRoundLabel(round)} 종료 핸들`}
                    onClick={(e) => e.stopPropagation()}
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      setDragState({ roundId: round.id, edge: "end" });
                    }}
                  />
                </div>
              );
            })}
          </div>

          {editorOpen ? (
            <div className="timeline-editor-grid">
              {draftRounds.map((round) => {
                const rLabel = shortRoundLabel(round);
                return (
                  <div key={`edit-${round.id}`} className="timeline-editor-row">
                    <span className="timeline-editor-title">
                      {rLabel}
                      {isPartialRound(round) ? (
                        <span className="partial-badge" style={{ marginLeft: "0.35rem" }}>
                          부분
                        </span>
                      ) : null}
                    </span>
                    <div className="timeline-input-pair">
                      <label>
                        <span>{rLabel} 시작 (초)</span>
                        <input
                          type="number"
                          step="0.5"
                          min="0"
                          value={Number((round.start_ms / 1000).toFixed(1))}
                          onChange={(e) => {
                            const sec = Number(e.target.value);
                            updateRoundEdge(
                              round.id,
                              "start",
                              Number.isFinite(sec) ? sec * 1000 : 0,
                            );
                          }}
                        />
                      </label>
                      <label>
                        <span>{rLabel} 종료 (초)</span>
                        <input
                          type="number"
                          step="0.5"
                          min="0"
                          value={Number((round.end_ms / 1000).toFixed(1))}
                          onChange={(e) => {
                            const sec = Number(e.target.value);
                            updateRoundEdge(
                              round.id,
                              "end",
                              Number.isFinite(sec) ? sec * 1000 : 0,
                            );
                          }}
                        />
                      </label>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : null}
        </>
      )}

      {notice ? <p className="notice-inline">{notice}</p> : null}
      {error ? (
        <p className="inline-error" role="alert">
          {error}
        </p>
      ) : null}
    </section>
  );
}

export const RoundTimeline = memo(RoundTimelineInner);

