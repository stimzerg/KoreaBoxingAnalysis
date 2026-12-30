import { memo, useMemo, useState } from "react";
import type {
  CoachingReportRow,
  Corner,
  DrillPrescription,
  KeyEvent,
  MissionRow,
  PoseFrame,
  RingCalibration,
  RoundMetrics,
  RoundSegment,
  SessionRow,
} from "../types/api";
import {
  EventTimelineChart,
  FactorBreakdownChart,
  HexRadarChart,
  PunchComparisonChart,
  RangeComparisonChart,
  RoundFactorTrendsChart,
} from "./AnalyticsCharts";
import { deriveTacticalPlan } from "./coachingDerivation";
import {
  DATE_SOURCE_LABELS,
  formatDurationMs,
  formatScore,
  formatTimeMs,
  getSessionStatusLabel,
} from "./labels";
import {
  aggregateCornerMetrics,
  computeHeatmapGridsFromPoses,
  HeatmapGrid,
} from "./MetricsPanel";

export interface VideoDashboardProps {
  session: SessionRow;
  rounds: RoundSegment[];
  roundMetrics: RoundMetrics[];
  keyEvents: KeyEvent[];
  activeReport: CoachingReportRow | null;
  missions: MissionRow[];
  availableSessions: SessionRow[];
  heatmapRed?: number[][];
  heatmapBlue?: number[][];
  poses: PoseFrame[];
  calibration: RingCalibration | null;
  poseWidth: number;
  poseHeight: number;
  onSelectSession?: (sessionId: string) => void;
  onOpenWorkbench: () => void;
  onJumpToWorkbenchScene: (targetMs: number, playbackRate: number, eventId?: string) => void;
  onStartDrillTimer?: (drills: DrillPrescription[], contextLabel?: string) => void;
}

function hasGridData(grid: number[][] | undefined): boolean {
  if (!grid || grid.length === 0) return false;
  return grid.some((row) => row.some((v) => v > 0));
}

function countWarnings(events: KeyEvent[], corner: Corner): number {
  return events.filter(
    (ev) =>
      ev.corner === corner &&
      (["high", "medium", "warn"].includes(ev.severity) ||
        ["guard_drop", "recoil_delay", "corner_trapped", "fatigue_drop"].includes(ev.event_type)),
  ).length;
}

function VideoDashboardInner({
  session,
  rounds,
  roundMetrics,
  keyEvents,
  activeReport,
  missions,
  availableSessions,
  heatmapRed,
  heatmapBlue,
  poses,
  calibration,
  poseWidth,
  poseHeight,
  onSelectSession,
  onOpenWorkbench,
  onJumpToWorkbenchScene,
  onStartDrillTimer,
}: VideoDashboardProps) {
  const [briefCorner, setBriefCorner] = useState<Corner>("Red");

  const redSummary = useMemo(
    () => aggregateCornerMetrics(roundMetrics, "Red"),
    [roundMetrics],
  );
  const blueSummary = useMemo(
    () => aggregateCornerMetrics(roundMetrics, "Blue"),
    [roundMetrics],
  );

  const redWarnings = useMemo(() => countWarnings(keyEvents, "Red"), [keyEvents]);
  const blueWarnings = useMemo(() => countWarnings(keyEvents, "Blue"), [keyEvents]);

  const verdict = useMemo(() => {
    if (!redSummary || !blueSummary) {
      return { text: "집계 대기 중", tone: "is-even" };
    }
    const diff = redSummary.total_score - blueSummary.total_score;
    if (diff >= 1.0) {
      return {
        text: `${session.red_display_name} +${diff.toFixed(1)}점 우세`,
        tone: "is-red",
      };
    }
    if (diff <= -1.0) {
      return {
        text: `${session.blue_display_name} +${Math.abs(diff).toFixed(1)}점 우세`,
        tone: "is-blue",
      };
    }
    return {
      text: `박빙 (격차 ${Math.abs(diff).toFixed(1)}점)`,
      tone: "is-even",
    };
  }, [blueSummary, redSummary, session.blue_display_name, session.red_display_name]);

  const resolvedHeatmaps = useMemo(() => {
    if (hasGridData(heatmapRed) || hasGridData(heatmapBlue)) {
      return {
        red: heatmapRed ?? [],
        blue: heatmapBlue ?? [],
      };
    }
    return computeHeatmapGridsFromPoses(poses, calibration, poseWidth, poseHeight);
  }, [calibration, heatmapBlue, heatmapRed, poseHeight, poseWidth, poses]);

  const eventById = useMemo(() => {
    const map = new Map<string, KeyEvent>();
    for (const ev of keyEvents) map.set(ev.id, ev);
    return map;
  }, [keyEvents]);

  const activeCornerReport = activeReport
    ? briefCorner === "Red"
      ? activeReport.report.red
      : activeReport.report.blue
    : null;

  const briefPlan = useMemo(() => {
    if (activeCornerReport?.tactical_plan) return activeCornerReport.tactical_plan;
    const selfName = briefCorner === "Red" ? session.red_display_name : session.blue_display_name;
    const oppName = briefCorner === "Red" ? session.blue_display_name : session.red_display_name;
    return deriveTacticalPlan(briefCorner, selfName, oppName, roundMetrics, keyEvents);
  }, [
    activeCornerReport?.tactical_plan,
    briefCorner,
    keyEvents,
    roundMetrics,
    session.blue_display_name,
    session.red_display_name,
  ]);

  const topStrength = activeCornerReport?.strengths[0] ?? null;
  const topWeakness = activeCornerReport?.weaknesses[0] ?? null;
  const speedUnit = redSummary?.speed_unit ?? blueSummary?.speed_unit ?? "m/s";

  const kpiCards = [
    {
      label: "총 펀치 (분당)",
      red: redSummary
        ? `${redSummary.punch_total}회 (${redSummary.punches_per_min.toFixed(1)}/분)`
        : "—",
      blue: blueSummary
        ? `${blueSummary.punch_total}회 (${blueSummary.punches_per_min.toFixed(1)}/분)`
        : "—",
    },
    {
      label: "가드 유지율 (드롭)",
      red: redSummary
        ? `${redSummary.guard_keep_pct.toFixed(1)}% (${redSummary.guard_drop_count}회)`
        : "—",
      blue: blueSummary
        ? `${blueSummary.guard_keep_pct.toFixed(1)}% (${blueSummary.guard_drop_count}회)`
        : "—",
    },
    {
      label: "평균 회수 지연",
      red: redSummary ? `${Math.round(redSummary.recoil_avg_ms)}ms` : "—",
      blue: blueSummary ? `${Math.round(blueSummary.recoil_avg_ms)}ms` : "—",
    },
    {
      label: "최고 손목 속도",
      red: redSummary ? `${redSummary.wrist_speed_max_mps.toFixed(1)} ${speedUnit}` : "—",
      blue: blueSummary ? `${blueSummary.wrist_speed_max_mps.toFixed(1)} ${speedUnit}` : "—",
    },
    {
      label: "링 중앙 점유율",
      red: redSummary ? `${redSummary.center_control_pct.toFixed(1)}%` : "—",
      blue: blueSummary ? `${blueSummary.center_control_pct.toFixed(1)}%` : "—",
    },
    {
      label: "주요 경고 이벤트",
      red: `${redWarnings}건`,
      blue: `${blueWarnings}건`,
    },
  ];

  const missionCounts = useMemo(() => {
    let achieved = 0;
    let pending = 0;
    for (const m of missions) {
      if (m.status === "achieved") achieved += 1;
      else if (m.status === "pending") pending += 1;
    }
    return { total: missions.length, achieved, pending };
  }, [missions]);

  const jumpToEvent = (ev: KeyEvent) => {
    onJumpToWorkbenchScene(Math.max(0, ev.start_ms - 2000), 0.5, ev.id);
  };

  return (
    <div className="video-dashboard" data-testid="video-dashboard">
      {availableSessions.length > 1 && onSelectSession ? (
        <section className="video-switcher-bar" aria-label="동영상 전환">
          {availableSessions.map((item) => {
            const isActive = item.id === session.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-pressed={isActive}
                className={`video-switcher-chip ${isActive ? "is-active" : ""}`}
                onClick={() => onSelectSession(item.id)}
              >
                <span className="switcher-date">{item.recorded_date}</span>
                <strong>
                  {item.red_display_name} vs {item.blue_display_name}
                </strong>
                <span className={`status-dot status-${item.status}`} />
              </button>
            );
          })}
        </section>
      ) : null}

      <section className="panel-card dashboard-hero" aria-label="동영상 종합 요약">
        <div className="dashboard-hero-meta">
          <div className="dashboard-meta-badges">
            <span className={`dashboard-verdict-badge ${verdict.tone}`}>{verdict.text}</span>
            <span className={`status-badge status-${session.status}`}>
              {getSessionStatusLabel(session.status)}
            </span>
            <span className="muted-text">
              {session.recorded_date} ({DATE_SOURCE_LABELS[session.date_source] ?? session.date_source})
            </span>
            <span className="muted-text">· {formatDurationMs(session.duration_ms)}</span>
            {session.width > 0 && session.height > 0 ? (
              <span className="muted-text">
                · {session.width}×{session.height} / {Math.round(session.fps)}fps
              </span>
            ) : null}
            <span className="muted-text">· {rounds.length}라운드 · 장면 {keyEvents.length}건</span>
            {missionCounts.total > 0 ? (
              <span className="muted-text">
                · 미션 {missionCounts.achieved}/{missionCounts.total} 달성
              </span>
            ) : null}
          </div>
          <div className="dashboard-hero-actions">
            {onStartDrillTimer && activeCornerReport && activeCornerReport.drills.length > 0 ? (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() =>
                  onStartDrillTimer(
                    activeCornerReport.drills,
                    briefCorner === "Red" ? session.red_display_name : session.blue_display_name,
                  )
                }
              >
                추천 드릴 타이머
              </button>
            ) : null}
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={onOpenWorkbench}
            >
              ▶ 영상 워크벤치에서 보기
            </button>
          </div>
        </div>

        <div className="dashboard-matchup-scores">
          <div className="hero-corner-box is-red">
            <div className="hero-corner-top">
              <span className="tag-red">홍팀 · {session.red_display_name}</span>
              <span className="muted-text">
                공격 {formatScore(redSummary?.offense_score)} · 방어{" "}
                {formatScore(redSummary?.defense_score)}
              </span>
            </div>
            <strong className="hero-big-score">{formatScore(redSummary?.total_score)}</strong>
          </div>

          <div className="hero-vs-pill" aria-hidden="true">
            VS
          </div>

          <div className="hero-corner-box is-blue">
            <strong className="hero-big-score">{formatScore(blueSummary?.total_score)}</strong>
            <div className="hero-corner-top align-end">
              <span className="tag-blue">청팀 · {session.blue_display_name}</span>
              <span className="muted-text">
                공격 {formatScore(blueSummary?.offense_score)} · 방어{" "}
                {formatScore(blueSummary?.defense_score)}
              </span>
            </div>
          </div>
        </div>
      </section>

      <section className="dashboard-kpi-grid" aria-label="6대 핵심 지표 비교">
        {kpiCards.map((card) => (
          <div key={card.label} className="dashboard-kpi-card">
            <span className="kpi-card-label">{card.label}</span>
            <div className="kpi-card-pair">
              <div className="kpi-val-line">
                <span className="kpi-dot is-red" />
                <strong>{card.red}</strong>
              </div>
              <div className="kpi-val-line">
                <span className="kpi-dot is-blue" />
                <strong>{card.blue}</strong>
              </div>
            </div>
          </div>
        ))}
      </section>

      <div className="dashboard-two-col">
        <HexRadarChart
          redMetrics={redSummary}
          blueMetrics={blueSummary}
          redDisplayName={session.red_display_name}
          blueDisplayName={session.blue_display_name}
        />

        <section className="panel-card dashboard-brief-card" aria-label="코칭 전술 브리프">
          <div className="dashboard-brief-head">
            <div>
              <h2 className="panel-title" style={{ margin: 0 }}>
                동영상 코칭 요약 &amp; 전술 브리프
              </h2>
              {activeReport ? (
                <p className="muted-text" style={{ margin: "0.15rem 0 0", fontSize: "0.78rem" }}>
                  {activeReport.provider_id} ({activeReport.model_name})
                </p>
              ) : null}
            </div>
            <div className="corner-tabs dashboard-corner-tabs" role="tablist" aria-label="브리프 코너 선택">
              <button
                type="button"
                role="tab"
                aria-selected={briefCorner === "Red"}
                className={`corner-tab tab-red ${briefCorner === "Red" ? "is-active" : ""}`}
                onClick={() => setBriefCorner("Red")}
              >
                홍팀
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={briefCorner === "Blue"}
                className={`corner-tab tab-blue ${briefCorner === "Blue" ? "is-active" : ""}`}
                onClick={() => setBriefCorner("Blue")}
              >
                청팀
              </button>
            </div>
          </div>

          {briefPlan ? (
            <div className="tactical-cue-banner">
              <span className="cue-label">{briefPlan.fighter_style_ko}</span>
              <strong>{briefPlan.priority_cue_ko}</strong>
            </div>
          ) : null}

          {activeCornerReport ? (
            <p className="dashboard-brief-summary">{activeCornerReport.summary_ko}</p>
          ) : (
            <p className="muted-text">생성된 코칭 리포트가 없습니다. 상단의 &ldquo;재코칭 실행&rdquo;으로 생성하세요.</p>
          )}

          <div className="dashboard-highlights-grid">
            {topStrength ? (
              <div className="dashboard-highlight-item is-strength">
                <div className="highlight-head">
                  <span className="highlight-tag is-strength">핵심 강점</span>
                  <strong>{topStrength.title_ko}</strong>
                </div>
                <p>{topStrength.detail_ko}</p>
                {topStrength.event_ids[0] && eventById.get(topStrength.event_ids[0]) ? (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => jumpToEvent(eventById.get(topStrength.event_ids[0]!)!)}
                  >
                    ▶ 장면 보기 ({formatTimeMs(eventById.get(topStrength.event_ids[0]!)!.start_ms)})
                  </button>
                ) : null}
              </div>
            ) : null}

            {topWeakness ? (
              <div className="dashboard-highlight-item is-weakness">
                <div className="highlight-head">
                  <span className="highlight-tag is-weakness">최우선 보완</span>
                  <strong>{topWeakness.title_ko}</strong>
                </div>
                <p>{topWeakness.detail_ko}</p>
                {topWeakness.event_ids[0] && eventById.get(topWeakness.event_ids[0]) ? (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => jumpToEvent(eventById.get(topWeakness.event_ids[0]!)!)}
                  >
                    ▶ 장면 보기 ({formatTimeMs(eventById.get(topWeakness.event_ids[0]!)!.start_ms)})
                  </button>
                ) : null}
              </div>
            ) : null}
          </div>
        </section>
      </div>

      <div className="dashboard-two-col">
        <FactorBreakdownChart
          redMetrics={redSummary}
          blueMetrics={blueSummary}
          redDisplayName={session.red_display_name}
          blueDisplayName={session.blue_display_name}
        />
        <div className="dashboard-stacked-charts">
          <PunchComparisonChart
            redMetrics={redSummary}
            blueMetrics={blueSummary}
            redDisplayName={session.red_display_name}
            blueDisplayName={session.blue_display_name}
          />
          <RangeComparisonChart
            redMetrics={redSummary}
            blueMetrics={blueSummary}
            redDisplayName={session.red_display_name}
            blueDisplayName={session.blue_display_name}
          />
        </div>
      </div>

      <RoundFactorTrendsChart
        rounds={rounds}
        roundMetrics={roundMetrics}
        redDisplayName={session.red_display_name}
        blueDisplayName={session.blue_display_name}
        layout="grid"
      />

      <div className="dashboard-two-col">
        <EventTimelineChart
          keyEvents={keyEvents}
          rounds={rounds}
          durationMs={session.duration_ms}
          onSeekToTime={(ms) => onJumpToWorkbenchScene(ms, 1)}
        />
        <section className="panel-card dashboard-heatmaps-card" aria-label="링 컨트롤 히트맵">
          <div className="heatmap-title" style={{ marginBottom: "0.65rem" }}>
            링 컨트롤 위치 분포 (6×6)
          </div>
          <div className="dashboard-heatmap-pair">
            <HeatmapGrid
              grid={resolvedHeatmaps.red}
              color="red"
              title={`${session.red_display_name} 링 컨트롤`}
            />
            <HeatmapGrid
              grid={resolvedHeatmaps.blue}
              color="blue"
              title={`${session.blue_display_name} 링 컨트롤`}
            />
          </div>
        </section>
      </div>

      {rounds.length > 0 ? (
        <section className="panel-card dashboard-scorecard" aria-label="라운드별 스코어카드">
          <div className="analytics-chart-head">
            <h2 className="panel-title" style={{ margin: 0 }}>
              라운드별 스코어카드
            </h2>
            <span className="muted-text" style={{ fontSize: "0.8rem" }}>
              행을 선택하면 해당 라운드 시작 시점의 영상 워크벤치로 이동합니다.
            </span>
          </div>
          <div className="table-scroll-wrap">
            <table className="round-scorecard-table">
              <thead>
                <tr>
                  <th>라운드</th>
                  <th>구간</th>
                  <th>홍팀 점수 (공/방)</th>
                  <th>청팀 점수 (공/방)</th>
                  <th>분당 펀치 (홍/청)</th>
                  <th>가드 유지 (홍/청)</th>
                  <th>회수 지연 (홍/청)</th>
                  <th>판정</th>
                  <th>이동</th>
                </tr>
              </thead>
              <tbody>
                {rounds.map((r) => {
                  const rm = roundMetrics.find((m) => m.round_id === r.id && m.corner === "Red");
                  const bm = roundMetrics.find((m) => m.round_id === r.id && m.corner === "Blue");
                  const diff = rm && bm ? rm.total_score - bm.total_score : null;
                  const roundVerdict =
                    diff === null
                      ? "—"
                      : diff >= 1
                        ? "홍 우세"
                        : diff <= -1
                          ? "청 우세"
                          : "접전";
                  const vClass =
                    diff === null
                      ? "is-even"
                      : diff >= 1
                        ? "is-red"
                        : diff <= -1
                          ? "is-blue"
                          : "is-even";
                  return (
                    <tr key={r.id}>
                      <td>
                        <strong>{r.round_number}R</strong>
                        {r.is_partial ? <span className="partial-badge" style={{ marginLeft: "0.3rem" }}>부분</span> : null}
                      </td>
                      <td className="muted-text">
                        {formatTimeMs(r.start_ms)}–{formatTimeMs(r.end_ms)}
                      </td>
                      <td>
                        <strong className="tag-red">{formatScore(rm?.total_score)}</strong>{" "}
                        <small className="muted-text">
                          ({formatScore(rm?.offense_score)}/{formatScore(rm?.defense_score)})
                        </small>
                      </td>
                      <td>
                        <strong className="tag-blue">{formatScore(bm?.total_score)}</strong>{" "}
                        <small className="muted-text">
                          ({formatScore(bm?.offense_score)}/{formatScore(bm?.defense_score)})
                        </small>
                      </td>
                      <td>
                        {rm ? rm.punches_per_min.toFixed(1) : "—"} /{" "}
                        {bm ? bm.punches_per_min.toFixed(1) : "—"}
                      </td>
                      <td>
                        {rm ? `${rm.guard_keep_pct.toFixed(1)}%` : "—"} /{" "}
                        {bm ? `${bm.guard_keep_pct.toFixed(1)}%` : "—"}
                      </td>
                      <td>
                        {rm ? `${Math.round(rm.recoil_avg_ms)}ms` : "—"} /{" "}
                        {bm ? `${Math.round(bm.recoil_avg_ms)}ms` : "—"}
                      </td>
                      <td>
                        <span className={`factor-delta-badge ${vClass}`}>{roundVerdict}</span>
                      </td>
                      <td>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => onJumpToWorkbenchScene(r.start_ms, 1)}
                        >
                          ▶ 보기
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}
    </div>
  );
}

export const VideoDashboard = memo(VideoDashboardInner);

