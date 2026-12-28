import { useEffect, useMemo, useState } from "react";
import { ApiClientError, getCalendar, getTrends } from "../api/client";
import type {
  CalendarDaySummary,
  CalendarSessionSummary,
  TrendPoint,
} from "../types/api";
import { formatScore, getSessionStatusLabel } from "../components/labels";

export interface CalendarPageProps {
  initialMonth?: string;
  onOpenSession: (sessionId: string) => void;
  onNavigateUpload?: () => void;
  aiStatusLabel?: string;
}

const WEEKDAYS = ["일", "월", "화", "수", "목", "금", "토"];

function currentYearMonth(): string {
  const now = new Date();
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, "0");
  return `${y}-${m}`;
}

function shiftMonth(ym: string, delta: number): string {
  const parts = ym.split("-");
  const year = Number(parts[0] ?? new Date().getFullYear());
  const month = Number(parts[1] ?? 1);
  const d = new Date(Date.UTC(year, month - 1 + delta, 1));
  return `${d.getUTCFullYear()}-${String(d.getUTCMonth() + 1).padStart(2, "0")}`;
}

function monthBounds(ym: string): { from: string; to: string; daysInMonth: number; firstWeekday: number } {
  const parts = ym.split("-");
  const year = Number(parts[0] ?? new Date().getFullYear());
  const month = Number(parts[1] ?? 1);
  const first = new Date(Date.UTC(year, month - 1, 1));
  const lastDay = new Date(Date.UTC(year, month, 0)).getUTCDate();
  return {
    from: `${ym}-01`,
    to: `${ym}-${String(lastDay).padStart(2, "0")}`,
    daysInMonth: lastDay,
    firstWeekday: first.getUTCDay(),
  };
}

function formatMonthHeading(ym: string): string {
  const [y, m] = ym.split("-");
  return `${y}년 ${Number(m)}월`;
}

function totalMissions(s: CalendarSessionSummary): number {
  return (
    s.pending_mission_count +
    s.achieved_mission_count +
    s.partial_mission_count +
    s.missed_mission_count
  );
}

export function CalendarPage({
  initialMonth,
  onOpenSession,
  onNavigateUpload,
  aiStatusLabel = "Gemma 4 E4B (비전)",
}: CalendarPageProps) {
  const [month, setMonth] = useState<string>(initialMonth ?? currentYearMonth());
  const [days, setDays] = useState<CalendarDaySummary[]>([]);
  const [trendPoints, setTrendPoints] = useState<TrendPoint[]>([]);
  const [selectedDate, setSelectedDate] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const { from, to } = monthBounds(month);
    setLoading(true);
    setError(null);
    setSelectedDate(null);

    Promise.all([
      getCalendar(month),
      getTrends({ from, to }).catch(() => ({
        profile_id: null,
        from,
        to,
        points: [] as TrendPoint[],
      })),
    ])
      .then(([calendarDays, trends]) => {
        if (!active) return;
        setDays(calendarDays);
        setTrendPoints(trends.points);
      })
      .catch((err) => {
        if (!active) return;
        if (err instanceof ApiClientError) {
          setError(`캘린더를 불러오지 못했습니다 (${err.code}): ${err.message}`);
        } else {
          setError("캘린더 데이터를 불러오는 중 오류가 발생했습니다.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [month]);

  const trendsBySessionCorner = useMemo(() => {
    const map = new Map<string, TrendPoint>();
    for (const pt of trendPoints) {
      map.set(`${pt.session_id}:${pt.corner}`, pt);
    }
    return map;
  }, [trendPoints]);

  const dayMap = useMemo(() => {
    const map = new Map<string, CalendarDaySummary>();
    for (const day of days) {
      map.set(day.date, day);
    }
    return map;
  }, [days]);

  const { daysInMonth, firstWeekday } = useMemo(() => monthBounds(month), [month]);

  const summary = useMemo(() => {
    let sessionCount = 0;
    let redSum = 0;
    let redCnt = 0;
    let blueSum = 0;
    let blueCnt = 0;
    let achieved = 0;
    for (const d of days) {
      sessionCount += d.session_count;
      for (const s of d.sessions) {
        if (s.red_avg_score !== null) {
          redSum += s.red_avg_score;
          redCnt += 1;
        }
        if (s.blue_avg_score !== null) {
          blueSum += s.blue_avg_score;
          blueCnt += 1;
        }
        achieved += s.achieved_mission_count;
      }
    }
    return {
      sessionCount,
      redAvg: redCnt > 0 ? redSum / redCnt : null,
      blueAvg: blueCnt > 0 ? blueSum / blueCnt : null,
      achieved,
    };
  }, [days]);

  const visibleDays = useMemo(() => {
    if (!selectedDate) return days;
    return days.filter((d) => d.date === selectedDate);
  }, [days, selectedDate]);

  const gridCells = useMemo(() => {
    const cells: Array<{ date: string | null; dayNum: number | null }> = [];
    for (let i = 0; i < firstWeekday; i += 1) {
      cells.push({ date: null, dayNum: null });
    }
    for (let d = 1; d <= daysInMonth; d += 1) {
      const dateStr = `${month}-${String(d).padStart(2, "0")}`;
      cells.push({ date: dateStr, dayNum: d });
    }
    return cells;
  }, [month, daysInMonth, firstWeekday]);

  return (
    <div className="page-container">
      <header className="page-header">
        <div>
          <h1 className="page-title">스파링 캘린더</h1>
          <p className="page-subtitle">
            홍·청 양 코너를 균형 있게 기록하고 월별 성장 흐름과 미션 달성 현황을 확인합니다.
          </p>
        </div>
        <div className="header-actions">
          <span className="ai-status-badge" title="현재 활성 AI 코칭 엔진">
            [AI: {aiStatusLabel}]
          </span>
          {onNavigateUpload ? (
            <button
              type="button"
              className="btn btn-primary"
              onClick={onNavigateUpload}
            >
              + 영상 등록
            </button>
          ) : null}
        </div>
      </header>

      <section className="toolbar-row" aria-label="월 이동">
        <div className="month-nav">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => setMonth((m) => shiftMonth(m, -1))}
          >
            이전 달
          </button>
          <strong className="month-heading">{formatMonthHeading(month)}</strong>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => setMonth((m) => shiftMonth(m, 1))}
          >
            다음 달
          </button>
        </div>
        {selectedDate ? (
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => setSelectedDate(null)}
          >
            {selectedDate} 필터 해제 (전체 보기)
          </button>
        ) : null}
      </section>

      <section className="kpi-strip" aria-label="월간 요약">
        <div className="kpi-card">
          <span className="kpi-label">총 세션</span>
          <strong className="kpi-value">{summary.sessionCount}</strong>
        </div>
        <div className="kpi-card kpi-red">
          <span className="kpi-label">홍코너 평균</span>
          <strong className="kpi-value">{formatScore(summary.redAvg)}</strong>
        </div>
        <div className="kpi-card kpi-blue">
          <span className="kpi-label">청코너 평균</span>
          <strong className="kpi-value">{formatScore(summary.blueAvg)}</strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">달성 미션</span>
          <strong className="kpi-value">{summary.achieved}</strong>
        </div>
      </section>

      <section className="calendar-grid-card" aria-label="월간 달력">
        <div className="calendar-weekdays">
          {WEEKDAYS.map((wd, idx) => (
            <div
              key={wd}
              className={`weekday-cell ${idx === 0 ? "is-sun" : idx === 6 ? "is-sat" : ""}`}
            >
              {wd}
            </div>
          ))}
        </div>
        <div className="calendar-grid">
          {gridCells.map((cell, idx) => {
            if (!cell.date || cell.dayNum === null) {
              return <div key={`empty-${idx}`} className="calendar-cell is-empty" />;
            }
            const info = dayMap.get(cell.date);
            const hasSessions = Boolean(info && info.session_count > 0);
            const isSelected = selectedDate === cell.date;
            return (
              <button
                key={cell.date}
                type="button"
                className={`calendar-cell ${hasSessions ? "has-sessions" : ""} ${isSelected ? "is-selected" : ""}`}
                onClick={() =>
                  setSelectedDate((prev) => (prev === cell.date ? null : cell.date))
                }
                disabled={!hasSessions}
              >
                <span className="cell-day-num">{cell.dayNum}</span>
                {hasSessions && info ? (
                  <div className="cell-badges">
                    <span className="dot-pair" aria-hidden="true">
                      <span className="dot-red" />
                      <span className="dot-blue" />
                    </span>
                    <span className="cell-count">{info.session_count}건</span>
                  </div>
                ) : null}
              </button>
            );
          })}
        </div>
      </section>

      {error ? <div className="error-banner">{error}</div> : null}

      <section className="sessions-section" aria-label="일자별 스파링 세션">
        <h2 className="section-heading">
          {selectedDate ? `${selectedDate} 세션` : "일자별 스파링 세션"}
        </h2>

        {loading ? (
          <div className="empty-state">캘린더 데이터를 불러오는 중…</div>
        ) : visibleDays.length === 0 ? (
          <div className="empty-state">
            <p>이 달에 등록된 스파링 세션이 없습니다.</p>
            {onNavigateUpload ? (
              <button
                type="button"
                className="btn btn-primary"
                onClick={onNavigateUpload}
              >
                첫 스파링 영상 등록하기
              </button>
            ) : null}
          </div>
        ) : (
          <div className="day-list">
            {visibleDays.map((day) => (
              <div key={day.date} className="day-group">
                <div className="day-group-header">
                  <span className="day-date">{day.date}</span>
                  <span className="day-meta">{day.session_count}개 세션</span>
                </div>
                <div className="session-card-list">
                  {day.sessions.map((session) => {
                    const redTrend = trendsBySessionCorner.get(
                      `${session.session_id}:Red`,
                    );
                    const blueTrend = trendsBySessionCorner.get(
                      `${session.session_id}:Blue`,
                    );
                    const missionTotal = totalMissions(session);
                    const redTotal =
                      session.red_avg_score ?? redTrend?.avg_total_score ?? null;
                    const blueTotal =
                      session.blue_avg_score ?? blueTrend?.avg_total_score ?? null;

                    return (
                      <div
                        key={session.session_id}
                        role="button"
                        tabIndex={0}
                        data-testid={`session-card-${session.session_id}`}
                        className="session-card"
                        onClick={() => onOpenSession(session.session_id)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            onOpenSession(session.session_id);
                          }
                        }}
                      >
                        <div className="session-card-top">
                          <span className={`status-badge status-${session.status}`}>
                            {getSessionStatusLabel(session.status)}
                          </span>
                          <div className="mission-badges">
                            {missionTotal === 0 ? (
                              <span className="mission-pill pill-anon">익명 세션</span>
                            ) : (
                              <>
                                {session.achieved_mission_count > 0 ? (
                                  <span className="mission-pill pill-achieved">
                                    달성 {session.achieved_mission_count}
                                  </span>
                                ) : null}
                                {session.partial_mission_count > 0 ? (
                                  <span className="mission-pill pill-partial">
                                    부분 {session.partial_mission_count}
                                  </span>
                                ) : null}
                                {session.missed_mission_count > 0 ? (
                                  <span className="mission-pill pill-missed">
                                    미달 {session.missed_mission_count}
                                  </span>
                                ) : null}
                                {session.pending_mission_count > 0 ? (
                                  <span className="mission-pill pill-pending">
                                    대기 {session.pending_mission_count}
                                  </span>
                                ) : null}
                              </>
                            )}
                          </div>
                        </div>

                        <div className="symmetric-matchup">
                          <div className="corner-panel corner-red">
                            <div className="corner-header">
                              <span className="corner-tag tag-red">홍코너</span>
                              {session.primary_corner === "Red" ? (
                                <span className="primary-chip">주분석</span>
                              ) : null}
                            </div>
                            <div className="corner-name">{session.red_display_name}</div>
                            <div className="corner-score-row">
                              <strong className="corner-total">
                                {formatScore(redTotal)}
                              </strong>
                              <div className="corner-subscores">
                                <span>
                                  공격 {formatScore(redTrend?.avg_offense_score)}
                                </span>
                                <span>
                                  수비 {formatScore(redTrend?.avg_defense_score)}
                                </span>
                              </div>
                            </div>
                          </div>

                          <div className="matchup-vs" aria-hidden="true">
                            VS
                          </div>

                          <div className="corner-panel corner-blue">
                            <div className="corner-header">
                              <span className="corner-tag tag-blue">청코너</span>
                              {session.primary_corner === "Blue" ? (
                                <span className="primary-chip">주분석</span>
                              ) : null}
                            </div>
                            <div className="corner-name">{session.blue_display_name}</div>
                            <div className="corner-score-row">
                              <strong className="corner-total">
                                {formatScore(blueTotal)}
                              </strong>
                              <div className="corner-subscores">
                                <span>
                                  공격 {formatScore(blueTrend?.avg_offense_score)}
                                </span>
                                <span>
                                  수비 {formatScore(blueTrend?.avg_defense_score)}
                                </span>
                              </div>
                            </div>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
