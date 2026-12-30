import { memo, useCallback, useMemo, useState } from "react";
import { ApiClientError, exportSessionClip } from "../api/client";
import type { Corner, KeyEvent, RoundSegment } from "../types/api";
import { EVENT_TYPE_LABELS, formatTimeMs } from "./labels";

const PAGE_SIZE = 80;

export interface SceneEventsPanelProps {
  sessionId: string;
  keyEvents: KeyEvent[];
  rounds: RoundSegment[];
  redDisplayName: string;
  blueDisplayName: string;
  currentTimeMs: number;
  activeEventId?: string | null;
  onJumpToScene: (targetMs: number, playbackRate: number, eventId?: string) => void;
}

type CornerFilter = "all" | Corner;

interface ClipFeedback {
  loading: boolean;
  savedPath?: string;
  error?: string;
}

interface SceneEventCardProps {
  event: KeyEvent;
  roundLabel?: string;
  redDisplayName: string;
  blueDisplayName: string;
  isActive: boolean;
  clipState?: ClipFeedback;
  onJump: (event: KeyEvent) => void;
  onSaveClip: (event: KeyEvent) => void;
}

function SceneEventCardInner({
  event: ev,
  roundLabel,
  redDisplayName,
  blueDisplayName,
  isActive,
  clipState,
  onJump,
  onSaveClip,
}: SceneEventCardProps) {
  const isRed = ev.corner === "Red";
  return (
    <article
      data-testid={`scene-event-${ev.id}`}
      className={`scene-event-item ${isActive ? "is-active" : ""}`}
    >
      <div className="scene-event-head">
        <div className="scene-event-meta">
          <span
            className={`scene-corner-dot ${isRed ? "is-red" : "is-blue"}`}
            title={isRed ? redDisplayName : blueDisplayName}
          >
            {isRed ? "홍" : "청"}
          </span>
          {roundLabel ? <span className="scene-round-tag">{roundLabel}</span> : null}
          <span className="event-time">{formatTimeMs(ev.start_ms)}</span>
          <span className={`event-severity sev-${ev.severity}`}>
            {EVENT_TYPE_LABELS[ev.event_type] ?? ev.event_type}
          </span>
        </div>
      </div>
      {ev.summary_hint ? <p className="scene-event-hint">{ev.summary_hint}</p> : null}
      <div className="scene-event-actions">
        <button
          type="button"
          className="btn btn-primary btn-sm"
          onClick={() => onJump(ev)}
        >
          ▶ 재생
        </button>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          disabled={clipState?.loading}
          onClick={() => onSaveClip(ev)}
        >
          {clipState?.loading ? "저장 중…" : "클립"}
        </button>
      </div>
      {clipState?.savedPath ? (
        <p className="clip-saved-msg">
          저장 완료: <code>{clipState.savedPath}</code>
        </p>
      ) : null}
      {clipState?.error ? (
        <p className="inline-error" role="alert">
          {clipState.error}
        </p>
      ) : null}
    </article>
  );
}

const SceneEventCard = memo(SceneEventCardInner);

function SceneEventsPanelInner({
  sessionId,
  keyEvents,
  rounds,
  redDisplayName,
  blueDisplayName,
  currentTimeMs,
  activeEventId = null,
  onJumpToScene,
}: SceneEventsPanelProps) {
  const [cornerFilter, setCornerFilter] = useState<CornerFilter>("all");
  const [roundFilter, setRoundFilter] = useState<string>("all");
  const [typeFilter, setTypeFilter] = useState<string>("all");
  const [visibleLimit, setVisibleLimit] = useState<number>(PAGE_SIZE);
  const [clipStates, setClipStates] = useState<Record<string, ClipFeedback>>({});

  const roundLabelById = useMemo(() => {
    const map = new Map<string, string>();
    for (const r of rounds) {
      map.set(r.id, `${r.round_number}R`);
    }
    return map;
  }, [rounds]);

  const sortedEvents = useMemo(
    () => [...keyEvents].sort((a, b) => a.start_ms - b.start_ms),
    [keyEvents],
  );

  const cornerCounts = useMemo(() => {
    let red = 0;
    let blue = 0;
    for (const ev of sortedEvents) {
      if (ev.corner === "Red") red += 1;
      else if (ev.corner === "Blue") blue += 1;
    }
    return { all: sortedEvents.length, red, blue };
  }, [sortedEvents]);

  const scopedByCornerAndRound = useMemo(
    () =>
      sortedEvents.filter((ev) => {
        if (cornerFilter !== "all" && ev.corner !== cornerFilter) return false;
        if (roundFilter !== "all" && ev.round_id !== roundFilter) return false;
        return true;
      }),
    [cornerFilter, roundFilter, sortedEvents],
  );

  const typeCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const ev of scopedByCornerAndRound) {
      counts.set(ev.event_type, (counts.get(ev.event_type) ?? 0) + 1);
    }
    return Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
  }, [scopedByCornerAndRound]);

  const filteredEvents = useMemo(() => {
    if (typeFilter === "all") return scopedByCornerAndRound;
    return scopedByCornerAndRound.filter((ev) => ev.event_type === typeFilter);
  }, [scopedByCornerAndRound, typeFilter]);

  const visibleEvents = useMemo(
    () => filteredEvents.slice(0, visibleLimit),
    [filteredEvents, visibleLimit],
  );

  const remainingCount = Math.max(0, filteredEvents.length - visibleEvents.length);

  const resetLimit = () => setVisibleLimit(PAGE_SIZE);

  const handleCornerChange = (next: CornerFilter) => {
    setCornerFilter(next);
    setTypeFilter("all");
    resetLimit();
  };

  const handleRoundChange = (next: string) => {
    setRoundFilter(next);
    setTypeFilter("all");
    resetLimit();
  };

  const handleTypeChange = (next: string) => {
    setTypeFilter(next);
    resetLimit();
  };

  const handleResetFilters = () => {
    setCornerFilter("all");
    setRoundFilter("all");
    setTypeFilter("all");
    resetLimit();
  };

  const handleJump = useCallback(
    (event: KeyEvent) => {
      onJumpToScene(Math.max(0, event.start_ms - 1000), 0.5, event.id);
    },
    [onJumpToScene],
  );

  const handleSaveClip = useCallback(
    (event: KeyEvent) => {
      setClipStates((prev) => ({
        ...prev,
        [event.id]: { loading: true },
      }));
      const startMs = Math.max(0, event.start_ms - 2000);
      const endMs = Math.max(startMs + 3000, event.end_ms + 2000);
      void (async () => {
        try {
          const res = await exportSessionClip(sessionId, {
            start_ms: startMs,
            end_ms: endMs,
            label: event.id,
          });
          setClipStates((prev) => ({
            ...prev,
            [event.id]: { loading: false, savedPath: res.clip_path },
          }));
        } catch (err) {
          const msg =
            err instanceof ApiClientError
              ? `클립 저장 실패 (${err.code}): ${err.message}`
              : "클립 저장 중 오류가 발생했습니다.";
          setClipStates((prev) => ({
            ...prev,
            [event.id]: { loading: false, error: msg },
          }));
        }
      })();
    },
    [sessionId],
  );

  if (sortedEvents.length === 0) {
    return (
      <section className="scene-events-panel" aria-label="핵심 장면 목록">
        <div className="empty-state scene-empty-state">
          <p>감지된 핵심 장면이 없습니다.</p>
        </div>
      </section>
    );
  }

  return (
    <section className="scene-events-panel" aria-label="핵심 장면 목록">
      <div className="scene-filters-bar">
        <div className="scene-filter-row" role="group" aria-label="코너 필터">
          <button
            type="button"
            className={`scene-filter-chip ${cornerFilter === "all" ? "is-active" : ""}`}
            aria-pressed={cornerFilter === "all"}
            onClick={() => handleCornerChange("all")}
          >
            전체 ({cornerCounts.all})
          </button>
          <button
            type="button"
            className={`scene-filter-chip is-red ${cornerFilter === "Red" ? "is-active" : ""}`}
            aria-pressed={cornerFilter === "Red"}
            onClick={() => handleCornerChange("Red")}
            title={redDisplayName}
          >
            홍팀 ({cornerCounts.red})
          </button>
          <button
            type="button"
            className={`scene-filter-chip is-blue ${cornerFilter === "Blue" ? "is-active" : ""}`}
            aria-pressed={cornerFilter === "Blue"}
            onClick={() => handleCornerChange("Blue")}
            title={blueDisplayName}
          >
            청팀 ({cornerCounts.blue})
          </button>
        </div>

        {rounds.length > 1 ? (
          <div className="scene-filter-row" role="group" aria-label="라운드 필터">
            <button
              type="button"
              className={`scene-filter-chip ${roundFilter === "all" ? "is-active" : ""}`}
              aria-pressed={roundFilter === "all"}
              onClick={() => handleRoundChange("all")}
            >
              전체 라운드
            </button>
            {rounds.map((r) => (
              <button
                key={r.id}
                type="button"
                className={`scene-filter-chip ${roundFilter === r.id ? "is-active" : ""}`}
                aria-pressed={roundFilter === r.id}
                onClick={() => handleRoundChange(r.id)}
              >
                {r.round_number}R
              </button>
            ))}
          </div>
        ) : null}

        {typeCounts.length > 0 ? (
          <div className="scene-filter-row scene-type-chips" role="group" aria-label="이벤트 유형 필터">
            <button
              type="button"
              className={`scene-filter-chip ${typeFilter === "all" ? "is-active" : ""}`}
              aria-pressed={typeFilter === "all"}
              onClick={() => handleTypeChange("all")}
            >
              전체 ({scopedByCornerAndRound.length})
            </button>
            {typeCounts.map(([evType, count]) => (
              <button
                key={evType}
                type="button"
                className={`scene-filter-chip ${typeFilter === evType ? "is-active" : ""}`}
                aria-pressed={typeFilter === evType}
                onClick={() => handleTypeChange(evType)}
              >
                {EVENT_TYPE_LABELS[evType] ?? evType} ({count})
              </button>
            ))}
          </div>
        ) : null}
      </div>

      {filteredEvents.length === 0 ? (
        <div className="empty-state scene-empty-state">
          <p>선택한 조건에 맞는 장면이 없습니다.</p>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleResetFilters}
          >
            필터 초기화
          </button>
        </div>
      ) : (
        <>
          <div className="scene-events-list">
            {visibleEvents.map((ev) => {
              const isPlayingHere =
                currentTimeMs >= Math.max(0, ev.start_ms - 500) &&
                currentTimeMs <= ev.end_ms + 500;
              const isActive = activeEventId === ev.id || isPlayingHere;

              return (
                <SceneEventCard
                  key={ev.id}
                  event={ev}
                  roundLabel={roundLabelById.get(ev.round_id)}
                  redDisplayName={redDisplayName}
                  blueDisplayName={blueDisplayName}
                  isActive={isActive}
                  clipState={clipStates[ev.id]}
                  onJump={handleJump}
                  onSaveClip={handleSaveClip}
                />
              );
            })}
          </div>

          {remainingCount > 0 ? (
            <button
              type="button"
              className="btn btn-secondary btn-sm scene-load-more-btn"
              onClick={() => setVisibleLimit((prev) => prev + PAGE_SIZE)}
            >
              더 보기 (남은 {remainingCount}개)
            </button>
          ) : null}
        </>
      )}
    </section>
  );
}

export const SceneEventsPanel = memo(SceneEventsPanelInner);

