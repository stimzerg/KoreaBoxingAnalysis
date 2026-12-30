import { memo, useMemo, useState } from "react";
import { ApiClientError, exportSessionClip } from "../api/client";
import type {
  CoachingReportRow,
  Corner,
  CornerCoachingReport,
  DrillPrescription,
  EvidencedPoint,
  KeyEvent,
  MissionRow,
  RoleModelEntry,
  RoundMetrics,
  RoundSegment,
} from "../types/api";
import { deriveRoundNotes, deriveTacticalPlan } from "./coachingDerivation";
import {
  EVENT_TYPE_LABELS,
  formatTimeMs,
  METRIC_KEY_LABELS,
  MISSION_STATUS_LABELS,
} from "./labels";
import { RoleModelEmbed } from "./RoleModelEmbed";

export interface CoachingPanelProps {
  sessionId: string;
  activeReport: CoachingReportRow | null;
  keyEvents: KeyEvent[];
  missions: MissionRow[];
  redDisplayName: string;
  blueDisplayName: string;
  roleModels: RoleModelEntry[];
  rounds?: RoundSegment[];
  roundMetrics?: RoundMetrics[];
  onJumpToScene: (targetMs: number, playbackRate: number) => void;
  onSelectEvent?: (eventId: string) => void;
  onSeekTime?: (timeMs: number) => void;
  onStartDrillTimer?: (drills: DrillPrescription[], contextLabel?: string) => void;
  hideUnlinkedEvents?: boolean;
  activeEventId?: string | null;
  compact?: boolean;
}

interface ClipFeedback {
  loading: boolean;
  savedPath?: string;
  error?: string;
}

function EventActionRow({
  event,
  clipState,
  isActive = false,
  onJump,
  onSaveClip,
}: {
  event: KeyEvent;
  clipState?: ClipFeedback;
  isActive?: boolean;
  onJump: (event: KeyEvent) => void;
  onSaveClip: (event: KeyEvent) => void;
}) {
  return (
    <div className={`event-action-row ${isActive ? "is-active" : ""}`}>
      <div className="event-chip-meta">
        <span className={`event-severity sev-${event.severity}`}>
          {EVENT_TYPE_LABELS[event.event_type] ?? event.event_type}
        </span>
        <span className="event-time">{formatTimeMs(event.start_ms)}</span>
        <span className="event-hint">{event.summary_hint}</span>
      </div>
      <div className="event-buttons">
        <button
          type="button"
          className="btn btn-primary btn-sm"
          onClick={() => onJump(event)}
        >
          장면 재생 ▶
        </button>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          disabled={clipState?.loading}
          onClick={() => onSaveClip(event)}
        >
          {clipState?.loading ? "저장 중…" : "클립 저장"}
        </button>
      </div>
      {clipState?.savedPath ? (
        <p className="clip-saved-msg">저장 완료: <code>{clipState.savedPath}</code></p>
      ) : null}
      {clipState?.error ? (
        <p className="inline-error" role="alert">
          {clipState.error}
        </p>
      ) : null}
    </div>
  );
}

function EvidencedPointCard({
  point,
  tone,
  rank,
  eventById,
  clipStates,
  activeEventId,
  onJump,
  onSaveClip,
}: {
  point: EvidencedPoint;
  tone: "strength" | "weakness";
  rank: number;
  eventById: Map<string, KeyEvent>;
  clipStates: Record<string, ClipFeedback>;
  activeEventId?: string | null;
  onJump: (event: KeyEvent) => void;
  onSaveClip: (event: KeyEvent) => void;
}) {
  const linkedEvents = point.event_ids
    .map((id) => eventById.get(id))
    .filter((ev): ev is KeyEvent => ev !== undefined);

  return (
    <article className={`coaching-point-card tone-${tone}`}>
      <div className="point-card-head">
        <span className={`point-rank-badge tone-${tone}`}>#{rank}</span>
        <h4>{point.title_ko}</h4>
      </div>
      <p className="point-detail">{point.detail_ko}</p>
      <p className="point-solution">
        <strong>해결책:</strong> {point.solution_ko}
      </p>
      {linkedEvents.length > 0 ? (
        <div className="point-events">
          {linkedEvents.map((ev) => (
            <EventActionRow
              key={ev.id}
              event={ev}
              clipState={clipStates[ev.id]}
              isActive={activeEventId === ev.id}
              onJump={onJump}
              onSaveClip={onSaveClip}
            />
          ))}
        </div>
      ) : null}
    </article>
  );
}

function CoachingPanelInner({
  sessionId,
  activeReport,
  keyEvents,
  missions,
  redDisplayName,
  blueDisplayName,
  roleModels,
  rounds = [],
  roundMetrics = [],
  onJumpToScene,
  onSelectEvent,
  onSeekTime,
  onStartDrillTimer,
  hideUnlinkedEvents = false,
  activeEventId = null,
  compact = false,
}: CoachingPanelProps) {
  const [activeCorner, setActiveCorner] = useState<Corner>("Red");
  const [clipStates, setClipStates] = useState<Record<string, ClipFeedback>>({});

  const eventById = useMemo(() => {
    const map = new Map<string, KeyEvent>();
    for (const ev of keyEvents) {
      map.set(ev.id, ev);
    }
    return map;
  }, [keyEvents]);

  const roleModelById = useMemo(() => {
    const map = new Map<string, RoleModelEntry>();
    for (const rm of roleModels) {
      map.set(rm.id, rm);
    }
    return map;
  }, [roleModels]);

  const cornerReport: CornerCoachingReport | null = activeReport
    ? activeCorner === "Red"
      ? activeReport.report.red
      : activeReport.report.blue
    : null;

  const cornerEvents = useMemo(
    () => keyEvents.filter((ev) => ev.corner === activeCorner),
    [activeCorner, keyEvents],
  );

  const cornerMissions = useMemo(
    () => missions.filter((m) => m.corner === activeCorner),
    [activeCorner, missions],
  );

  const matchedRoleModels = useMemo(() => {
    if (!cornerReport) return [];
    return cornerReport.role_model_ids
      .map((id) => roleModelById.get(id))
      .filter((rm): rm is RoleModelEntry => rm !== undefined);
  }, [cornerReport, roleModelById]);

  const handleJump = (event: KeyEvent) => {
    onSelectEvent?.(event.id);
    onJumpToScene(Math.max(0, event.start_ms - 2000), 0.5);
  };

  const handleSaveClip = async (event: KeyEvent) => {
    setClipStates((prev) => ({
      ...prev,
      [event.id]: { loading: true },
    }));
    const startMs = Math.max(0, event.start_ms - 2000);
    const endMs = Math.max(startMs + 3000, event.end_ms + 2000);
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
  };

  const linkedEventIds = useMemo(() => {
    const ids = new Set<string>();
    if (!cornerReport) return ids;
    for (const pt of [...cornerReport.strengths, ...cornerReport.weaknesses]) {
      for (const id of pt.event_ids) ids.add(id);
    }
    return ids;
  }, [cornerReport]);

  const unlinkedEvents = useMemo(
    () => cornerEvents.filter((ev) => !linkedEventIds.has(ev.id)),
    [cornerEvents, linkedEventIds],
  );

  const tacticalPlan = useMemo(() => {
    if (cornerReport?.tactical_plan) return cornerReport.tactical_plan;
    if (roundMetrics.length === 0) return null;
    const oppName = activeCorner === "Red" ? blueDisplayName : redDisplayName;
    const selfName = activeCorner === "Red" ? redDisplayName : blueDisplayName;
    return deriveTacticalPlan(activeCorner, selfName, oppName, roundMetrics, cornerEvents);
  }, [activeCorner, blueDisplayName, cornerEvents, cornerReport?.tactical_plan, redDisplayName, roundMetrics]);

  const roundNotes = useMemo(() => {
    if (cornerReport?.round_notes && cornerReport.round_notes.length > 0) {
      return cornerReport.round_notes;
    }
    if (rounds.length === 0 || roundMetrics.length === 0) return [];
    return deriveRoundNotes(activeCorner, rounds, roundMetrics);
  }, [activeCorner, cornerReport?.round_notes, roundMetrics, rounds]);

  return (
    <section
      className={`panel-card coaching-panel-card ${compact ? "is-compact" : ""}`}
      aria-label="AI 코칭 리포트"
    >
      <div className="coaching-header">
        <div>
          {!compact ? (
            <h2 className="panel-title" style={{ marginBottom: "0.2rem" }}>
              코칭 리포트 &amp; 핵심 장면
            </h2>
          ) : null}
          {activeReport ? (
            <p className="muted-text" style={{ margin: 0 }}>
              제공자: <strong>{activeReport.provider_id}</strong> ({activeReport.model_name})
              {activeReport.language_check_passed ? " · 한국어 검수 통과" : " · 언어 주의"}
            </p>
          ) : null}
        </div>

        <div className="corner-tabs" role="tablist" aria-label="코너 선택">
          <button
            type="button"
            role="tab"
            aria-selected={activeCorner === "Red"}
            className={`corner-tab tab-red ${activeCorner === "Red" ? "is-active" : ""}`}
            onClick={() => setActiveCorner("Red")}
          >
            홍팀 · {redDisplayName}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeCorner === "Blue"}
            className={`corner-tab tab-blue ${activeCorner === "Blue" ? "is-active" : ""}`}
            onClick={() => setActiveCorner("Blue")}
          >
            청팀 · {blueDisplayName}
          </button>
        </div>
      </div>

      <div
        role="tabpanel"
        className={`coaching-body ${activeCorner === "Red" ? "border-red-top" : "border-blue-top"}`}
      >
        {cornerReport ? (
          <>
            {tacticalPlan ? (
              <div className="tactical-brief-card" aria-label="전술 브리프">
                <div className="tactical-brief-head">
                  <h3 style={{ margin: 0 }}>전술 브리프 &amp; 코너맨 큐</h3>
                  <span className="tag-chip style-chip">{tacticalPlan.fighter_style_ko}</span>
                </div>
                <div className="tactical-cue-banner">
                  <span className="cue-label">핵심 지시</span>
                  <strong>{tacticalPlan.priority_cue_ko}</strong>
                </div>
                <div className="tactical-grid">
                  <div className="tactical-cell is-edge">
                    <span className="tactical-cell-label">상대 대비 우위</span>
                    <p>{tacticalPlan.vs_opponent_edge_ko}</p>
                  </div>
                  <div className="tactical-cell is-risk">
                    <span className="tactical-cell-label">주요 위험 요소</span>
                    <p>{tacticalPlan.vs_opponent_risk_ko}</p>
                  </div>
                  <div className="tactical-cell is-range">
                    <span className="tactical-cell-label">최적 거리 운영</span>
                    <p>{tacticalPlan.range_plan_ko}</p>
                  </div>
                </div>
              </div>
            ) : null}

            <div className="coaching-summary-box">
              <h3>종합 요약</h3>
              <p>{cornerReport.summary_ko}</p>
              <div className="review-split">
                <div>
                  <strong>공격 리뷰</strong>
                  <p>{cornerReport.offense_review_ko}</p>
                </div>
                <div>
                  <strong>방어 리뷰</strong>
                  <p>{cornerReport.defense_review_ko}</p>
                </div>
              </div>
            </div>

            {roundNotes.length > 0 ? (
              <div className="coaching-section round-notes-section">
                <h3>라운드별 코칭 노트</h3>
                <div className="round-notes-list">
                  {roundNotes.map((note) => {
                    const matchedRound = rounds.find(
                      (r) => `${r.round_number}R` === note.round_label || r.label === note.round_label,
                    );
                    const tagTone =
                      note.focus_tag === "우세"
                        ? "is-win"
                        : note.focus_tag === "열세" || note.focus_tag === "체력 주의"
                          ? "is-warn"
                          : "is-even";
                    return (
                      <article key={note.round_label} className="round-note-card">
                        <div className="round-note-head">
                          <div className="round-note-title-row">
                            <strong>{note.round_label}</strong>
                            <span className={`round-focus-pill ${tagTone}`}>
                              {note.focus_tag}
                            </span>
                          </div>
                          {matchedRound && onSeekTime ? (
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              onClick={() => onSeekTime(matchedRound.start_ms)}
                            >
                              라운드 이동 →
                            </button>
                          ) : null}
                        </div>
                        <p className="round-note-summary">{note.summary_ko}</p>
                        <p className="round-note-adjust">
                          <strong>조정 포인트:</strong> {note.adjustment_ko}
                        </p>
                      </article>
                    );
                  })}
                </div>
              </div>
            ) : null}

            {cornerReport.strengths.length > 0 ? (
              <div className="coaching-section">
                <h3>강점</h3>
                <div className="coaching-cards-grid">
                  {cornerReport.strengths.map((pt, idx) => (
                    <EvidencedPointCard
                      key={`s-${idx}`}
                      point={pt}
                      tone="strength"
                      rank={idx + 1}
                      eventById={eventById}
                      clipStates={clipStates}
                      activeEventId={activeEventId}
                      onJump={handleJump}
                      onSaveClip={handleSaveClip}
                    />
                  ))}
                </div>
              </div>
            ) : null}

            {cornerReport.weaknesses.length > 0 ? (
              <div className="coaching-section">
                <h3>보완점 및 원인·해결책</h3>
                <div className="coaching-cards-grid">
                  {cornerReport.weaknesses.map((pt, idx) => (
                    <EvidencedPointCard
                      key={`w-${idx}`}
                      point={pt}
                      tone="weakness"
                      rank={idx + 1}
                      eventById={eventById}
                      clipStates={clipStates}
                      activeEventId={activeEventId}
                      onJump={handleJump}
                      onSaveClip={handleSaveClip}
                    />
                  ))}
                </div>
              </div>
            ) : null}

            {cornerReport.drills.length > 0 ? (
              <div className="coaching-section">
                <div className="coaching-section-head">
                  <h3 style={{ margin: 0 }}>추천 드릴</h3>
                  {onStartDrillTimer ? (
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() =>
                        onStartDrillTimer(
                          cornerReport.drills,
                          activeCorner === "Red" ? redDisplayName : blueDisplayName,
                        )
                      }
                    >
                      전체 드릴 루틴 시작
                    </button>
                  ) : null}
                </div>
                <div className="drills-grid">
                  {cornerReport.drills.map((d, idx) => (
                    <div key={`d-${idx}`} className="drill-card">
                      <span className="tag-chip">{d.category}</span>
                      <h4>{d.name_ko}</h4>
                      <div className="drill-meta">{d.sets_rounds}</div>
                      <p className="muted-text">{d.focus_ko}</p>
                      {onStartDrillTimer ? (
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          onClick={() =>
                            onStartDrillTimer(
                              [d],
                              `${activeCorner === "Red" ? redDisplayName : blueDisplayName} · ${d.name_ko}`,
                            )
                          }
                        >
                          타이머로 훈련
                        </button>
                      ) : null}
                    </div>
                  ))}
                </div>
              </div>
            ) : null}

            {cornerReport.missions.length > 0 ? (
              <div className="coaching-section">
                <h3>다음 스파링 3대 미션</h3>
                <div className="missions-grid">
                  {cornerReport.missions.map((m, idx) => {
                    const graded = cornerMissions.find(
                      (gm) => gm.metric_key === m.metric_key && gm.title === m.title_ko,
                    );
                    const opSym = m.operator === "Lte" ? "≤" : "≥";
                    return (
                      <div key={`m-${idx}`} className="mission-card">
                        <div className="mission-card-head">
                          <strong>{m.title_ko}</strong>
                          {graded ? (
                            <span className={`mission-pill pill-${graded.status}`}>
                              {MISSION_STATUS_LABELS[graded.status] ?? graded.status}
                            </span>
                          ) : null}
                        </div>
                        <div className="mission-metric">
                          {METRIC_KEY_LABELS[m.metric_key] ?? m.metric_key}
                        </div>
                        <div className="mission-target">
                          <span className="muted-text">기준 {m.baseline_value}</span>
                          {" → "}
                          목표: <strong>{opSym} {m.target_value}</strong>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            ) : null}

            {matchedRoleModels.length > 0 ? (
              <div className="coaching-section">
                <h3>추천 롤모델 영상</h3>
                <div className="role-models-grid">
                  {matchedRoleModels.map((rm) => (
                    <RoleModelEmbed key={rm.id} entry={rm} />
                  ))}
                </div>
              </div>
            ) : null}
          </>
        ) : (
          <div className="empty-state" style={{ padding: "1.5rem" }}>
            <p style={{ margin: 0 }}>
              아직 생성된 AI 코칭 리포트가 없습니다. 상단의 &ldquo;재코칭 실행&rdquo; 버튼으로 생성할 수 있습니다.
            </p>
          </div>
        )}

        {!hideUnlinkedEvents && unlinkedEvents.length > 0 ? (
          <div className="coaching-section">
            <h3>기타 감지된 핵심 이벤트</h3>
            <div className="event-list">
              {unlinkedEvents.map((ev) => (
                <EventActionRow
                  key={ev.id}
                  event={ev}
                  clipState={clipStates[ev.id]}
                  isActive={activeEventId === ev.id}
                  onJump={handleJump}
                  onSaveClip={handleSaveClip}
                />
              ))}
            </div>
          </div>
        ) : null}
      </div>
    </section>
  );
}

export const CoachingPanel = memo(CoachingPanelInner);

