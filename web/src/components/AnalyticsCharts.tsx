import { memo, useMemo, useState } from "react";
import type {
  Corner,
  KeyEvent,
  PunchType,
  RoundMetrics,
  RoundSegment,
} from "../types/api";
import { formatTimeMs, PUNCH_TYPE_LABELS } from "./labels";

const PUNCH_ORDER: readonly PunchType[] = ["Jab", "Cross", "Hook", "Uppercut", "Body"];

const RED_COLOR = "#ef4444";
const BLUE_COLOR = "#3b82f6";

function clamp0_100(v: number | undefined | null): number {
  if (v === undefined || v === null || !Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(100, v));
}

function safeVal(v: number | undefined | null): number {
  if (v === undefined || v === null || !Number.isFinite(v)) return 0;
  return v;
}

function getSpeedRecoilNorm(m: RoundMetrics | null): number {
  if (!m) return 0;
  const off = m.score_breakdown?.offense;
  if (off && Number.isFinite(off.speed_recoil_norm)) {
    return clamp0_100(off.speed_recoil_norm);
  }
  const recoilPart = Math.max(0, Math.min(100, ((650 - m.recoil_avg_ms) / 450) * 100));
  const speedPart = Math.max(0, Math.min(100, (m.wrist_speed_avg_mps / 8) * 100));
  return (recoilPart + speedPart) / 2;
}

function getDiversityActivityNorm(m: RoundMetrics | null): number {
  if (!m) return 0;
  const off = m.score_breakdown?.offense;
  if (off && Number.isFinite(off.diversity_entropy) && Number.isFinite(off.activity_rate_norm)) {
    return clamp0_100((off.diversity_entropy + off.activity_rate_norm) / 2);
  }
  const distinct = PUNCH_ORDER.filter((pt) => (m.punch_breakdown[pt] ?? 0) > 0).length;
  const divPart = (distinct / 5) * 100;
  const actPart = Math.min(100, (m.punches_per_min / 30) * 100);
  return (divPart + actPart) / 2;
}

/* 1. 6-Axis Hex Radar Chart */
export interface HexRadarChartProps {
  redMetrics: RoundMetrics | null;
  blueMetrics: RoundMetrics | null;
  redDisplayName: string;
  blueDisplayName: string;
  compact?: boolean;
}

function HexRadarChartInner({
  redMetrics,
  blueMetrics,
  redDisplayName,
  blueDisplayName,
  compact = false,
}: HexRadarChartProps) {
  const axes = useMemo(
    () => [
      {
        label: "공격력",
        red: clamp0_100(redMetrics?.offense_score),
        blue: clamp0_100(blueMetrics?.offense_score),
      },
      {
        label: "방어력",
        red: clamp0_100(redMetrics?.defense_score),
        blue: clamp0_100(blueMetrics?.defense_score),
      },
      {
        label: "가드 유지",
        red: clamp0_100(redMetrics?.guard_keep_pct),
        blue: clamp0_100(blueMetrics?.guard_keep_pct),
      },
      {
        label: "링 컨트롤",
        red: clamp0_100(redMetrics?.center_control_pct),
        blue: clamp0_100(blueMetrics?.center_control_pct),
      },
      {
        label: "속도·회수",
        red: getSpeedRecoilNorm(redMetrics),
        blue: getSpeedRecoilNorm(blueMetrics),
      },
      {
        label: "다양성·활동",
        red: getDiversityActivityNorm(redMetrics),
        blue: getDiversityActivityNorm(blueMetrics),
      },
    ],
    [blueMetrics, redMetrics],
  );

  const w = 320;
  const h = 250;
  const cx = w / 2;
  const cy = 126;
  const radius = 82;

  const vertex = (idx: number, pct: number) => {
    const angle = -Math.PI / 2 + (idx * Math.PI * 2) / 6;
    const r = (pct / 100) * radius;
    return { x: cx + Math.cos(angle) * r, y: cy + Math.sin(angle) * r };
  };

  const polygonPoints = (pcts: number[]) =>
    pcts
      .map((pct, i) => {
        const pt = vertex(i, pct);
        return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
      })
      .join(" ");

  return (
    <div className={`analytics-chart-card ${compact ? "is-compact" : ""}`}>
      <div className="analytics-chart-head">
        <span className="heatmap-title" style={{ margin: 0 }}>
          6대 능력치 밸런스 (레이더)
        </span>
        <div className="chart-legend-inline">
          <span className="legend-dot-item">
            <span className="legend-swatch is-red" />
            {redDisplayName}
          </span>
          <span className="legend-dot-item">
            <span className="legend-swatch is-blue" />
            {blueDisplayName}
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="radar-chart-svg"
        role="img"
        aria-label="홍·청 6대 능력치 레이더 차트"
      >
        {[25, 50, 75, 100].map((level) => (
          <polygon
            key={level}
            points={polygonPoints(Array(6).fill(level))}
            fill="none"
            stroke="var(--border)"
            strokeWidth={level === 100 ? 1.2 : 0.9}
            strokeDasharray={level === 100 ? undefined : "3 3"}
          />
        ))}
        {axes.map((axis, i) => {
          const outer = vertex(i, 100);
          const lbl = vertex(i, 126);
          const anchor =
            Math.abs(lbl.x - cx) < 12 ? "middle" : lbl.x > cx ? "start" : "end";
          return (
            <g key={axis.label}>
              <line
                x1={cx}
                y1={cy}
                x2={outer.x}
                y2={outer.y}
                stroke="var(--border)"
                strokeWidth="0.9"
              />
              <text
                x={lbl.x}
                y={lbl.y + 4}
                textAnchor={anchor}
                fill="var(--text-secondary)"
                fontSize="11"
                fontWeight="600"
              >
                {axis.label}
              </text>
            </g>
          );
        })}

        <polygon
          points={polygonPoints(axes.map((a) => a.red))}
          fill="rgba(239, 68, 68, 0.22)"
          stroke={RED_COLOR}
          strokeWidth="2"
        />
        <polygon
          points={polygonPoints(axes.map((a) => a.blue))}
          fill="rgba(59, 130, 246, 0.22)"
          stroke={BLUE_COLOR}
          strokeWidth="2"
        />

        {axes.map((axis, i) => {
          const rp = vertex(i, axis.red);
          const bp = vertex(i, axis.blue);
          return (
            <g key={`pts-${axis.label}`}>
              <circle cx={rp.x} cy={rp.y} r="3.2" fill={RED_COLOR}>
                <title>{`${redDisplayName} ${axis.label}: ${axis.red.toFixed(1)}`}</title>
              </circle>
              <circle cx={bp.x} cy={bp.y} r="3.2" fill={BLUE_COLOR}>
                <title>{`${blueDisplayName} ${axis.label}: ${axis.blue.toFixed(1)}`}</title>
              </circle>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export const HexRadarChart = memo(HexRadarChartInner);

/* 2. Offense 5-factor & Defense 4-factor Grouped Comparison Chart */
export interface FactorBreakdownChartProps {
  redMetrics: RoundMetrics | null;
  blueMetrics: RoundMetrics | null;
  redDisplayName: string;
  blueDisplayName: string;
}

interface FactorRow {
  label: string;
  weight?: string;
  red: number;
  blue: number;
}

function FactorBreakdownChartInner({
  redMetrics,
  blueMetrics,
  redDisplayName,
  blueDisplayName,
}: FactorBreakdownChartProps) {
  const redOff = redMetrics?.score_breakdown?.offense;
  const blueOff = blueMetrics?.score_breakdown?.offense;
  const redDef = redMetrics?.score_breakdown?.defense;
  const blueDef = blueMetrics?.score_breakdown?.defense;

  const offenseRows: FactorRow[] =
    redOff || blueOff
      ? [
          {
            label: "근접 공방",
            weight: "30%",
            red: clamp0_100(redOff?.near_exchange_norm ?? redMetrics?.near_exchange_rate),
            blue: clamp0_100(blueOff?.near_exchange_norm ?? blueMetrics?.near_exchange_rate),
          },
          {
            label: "펀치 다양성",
            weight: "20%",
            red: clamp0_100(redOff?.diversity_entropy),
            blue: clamp0_100(blueOff?.diversity_entropy),
          },
          {
            label: "활동량",
            weight: "20%",
            red: clamp0_100(redOff?.activity_rate_norm),
            blue: clamp0_100(blueOff?.activity_rate_norm),
          },
          {
            label: "속도·회수",
            weight: "15%",
            red: clamp0_100(redOff?.speed_recoil_norm),
            blue: clamp0_100(blueOff?.speed_recoil_norm),
          },
          {
            label: "링 컨트롤",
            weight: "15%",
            red: clamp0_100(redOff?.ring_control_norm ?? redMetrics?.center_control_pct),
            blue: clamp0_100(blueOff?.ring_control_norm ?? blueMetrics?.center_control_pct),
          },
        ]
      : [
          {
            label: "근접 공방",
            weight: "30%",
            red: clamp0_100(redMetrics?.near_exchange_rate),
            blue: clamp0_100(blueMetrics?.near_exchange_rate),
          },
          {
            label: "활동량(환산)",
            weight: "20%",
            red: clamp0_100((safeVal(redMetrics?.punches_per_min) / 30) * 100),
            blue: clamp0_100((safeVal(blueMetrics?.punches_per_min) / 30) * 100),
          },
          {
            label: "속도·회수",
            weight: "15%",
            red: getSpeedRecoilNorm(redMetrics),
            blue: getSpeedRecoilNorm(blueMetrics),
          },
          {
            label: "링 컨트롤",
            weight: "15%",
            red: clamp0_100(redMetrics?.center_control_pct),
            blue: clamp0_100(blueMetrics?.center_control_pct),
          },
        ];

  const defenseRows: FactorRow[] =
    redDef || blueDef
      ? [
          {
            label: "가드 유지",
            weight: "30%",
            red: clamp0_100(redDef?.guard_keep_pct ?? redMetrics?.guard_keep_pct),
            blue: clamp0_100(blueDef?.guard_keep_pct ?? blueMetrics?.guard_keep_pct),
          },
          {
            label: "회피 반응",
            weight: "25%",
            red: clamp0_100(redDef?.evasion_norm),
            blue: clamp0_100(blueDef?.evasion_norm),
          },
          {
            label: "비노출 방어",
            weight: "25%",
            red: redDef ? clamp0_100(100 - redDef.exposure_pct) : 0,
            blue: blueDef ? clamp0_100(100 - blueDef.exposure_pct) : 0,
          },
          {
            label: "코너 탈출",
            weight: "20%",
            red: redDef ? clamp0_100(100 - redDef.corner_trapped_pct) : 0,
            blue: blueDef ? clamp0_100(100 - blueDef.corner_trapped_pct) : 0,
          },
        ]
      : [
          {
            label: "가드 유지",
            weight: "30%",
            red: clamp0_100(redMetrics?.guard_keep_pct),
            blue: clamp0_100(blueMetrics?.guard_keep_pct),
          },
          {
            label: "회피(환산)",
            weight: "25%",
            red: clamp0_100(safeVal(redMetrics?.slip_weave_count) * 15),
            blue: clamp0_100(safeVal(blueMetrics?.slip_weave_count) * 15),
          },
        ];

  const renderGroup = (title: string, rows: FactorRow[]) => (
    <div className="factor-group">
      <div className="breakdown-heading">{title}</div>
      <div className="factor-rows">
        {rows.map((row) => {
          const diff = row.red - row.blue;
          const badgeClass =
            Math.abs(diff) < 1
              ? "is-even"
              : diff > 0
                ? "is-red"
                : "is-blue";
          const badgeText =
            Math.abs(diff) < 1
              ? "박빙"
              : diff > 0
                ? `홍 +${diff.toFixed(0)}`
                : `청 +${Math.abs(diff).toFixed(0)}`;
          return (
            <div key={row.label} className="factor-bar-row">
              <div className="factor-row-meta">
                <span className="factor-label">
                  {row.label}
                  {row.weight ? <small> {row.weight}</small> : null}
                </span>
                <span className={`factor-delta-badge ${badgeClass}`}>{badgeText}</span>
              </div>
              <div className="factor-dual-bars">
                <div className="factor-single-track" title={`${redDisplayName}: ${row.red.toFixed(1)}`}>
                  <div className="factor-bar-fill fill-red" style={{ width: `${row.red}%` }} />
                </div>
                <strong className="factor-num tag-red">{row.red.toFixed(0)}</strong>
              </div>
              <div className="factor-dual-bars">
                <div className="factor-single-track" title={`${blueDisplayName}: ${row.blue.toFixed(1)}`}>
                  <div className="factor-bar-fill fill-blue" style={{ width: `${row.blue}%` }} />
                </div>
                <strong className="factor-num tag-blue">{row.blue.toFixed(0)}</strong>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );

  return (
    <div className="analytics-chart-card">
      <div className="analytics-chart-head">
        <span className="heatmap-title" style={{ margin: 0 }}>
          공격·방어 세부 요소 비교
        </span>
        <div className="chart-legend-inline">
          <span className="legend-dot-item">
            <span className="legend-swatch is-red" />
            {redDisplayName}
          </span>
          <span className="legend-dot-item">
            <span className="legend-swatch is-blue" />
            {blueDisplayName}
          </span>
        </div>
      </div>
      <div className="factor-breakdown-grid" aria-label="세부 요소별 홍·청 비교 차트">
        {renderGroup("공격 세부 요소 (5)", offenseRows)}
        {renderGroup("방어 세부 요소 (4)", defenseRows)}
      </div>
    </div>
  );
}

export const FactorBreakdownChart = memo(FactorBreakdownChartInner);

/* 3. Punch Type Grouped Comparison Chart */
export interface PunchComparisonChartProps {
  redMetrics: RoundMetrics | null;
  blueMetrics: RoundMetrics | null;
  redDisplayName: string;
  blueDisplayName: string;
}

function PunchComparisonChartInner({
  redMetrics,
  blueMetrics,
  redDisplayName,
  blueDisplayName,
}: PunchComparisonChartProps) {
  const rows = useMemo(() => {
    const redTotal = Math.max(1, redMetrics?.punch_total ?? 0);
    const blueTotal = Math.max(1, blueMetrics?.punch_total ?? 0);
    return PUNCH_ORDER.map((pt) => {
      const red = redMetrics?.punch_breakdown[pt] ?? 0;
      const blue = blueMetrics?.punch_breakdown[pt] ?? 0;
      return {
        key: pt,
        label: PUNCH_TYPE_LABELS[pt] ?? pt,
        red,
        blue,
        redShare: redMetrics && redMetrics.punch_total > 0 ? Math.round((red / redTotal) * 100) : 0,
        blueShare:
          blueMetrics && blueMetrics.punch_total > 0 ? Math.round((blue / blueTotal) * 100) : 0,
      };
    });
  }, [blueMetrics, redMetrics]);

  const maxVal = Math.max(1, ...rows.flatMap((r) => [r.red, r.blue]));
  const w = 420;
  const h = 195;
  const padL = 32;
  const padR = 12;
  const padT = 18;
  const padB = 34;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;
  const slotW = innerW / rows.length;
  const barW = Math.min(20, slotW * 0.32);

  return (
    <div className="analytics-chart-card">
      <div className="analytics-chart-head">
        <span className="heatmap-title" style={{ margin: 0 }}>
          펀치 유형별 분포 비교
        </span>
        <div className="chart-legend-inline">
          <span className="legend-dot-item">
            <span className="legend-swatch is-red" />
            {redDisplayName}
          </span>
          <span className="legend-dot-item">
            <span className="legend-swatch is-blue" />
            {blueDisplayName}
          </span>
        </div>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="punch-compare-svg"
        role="img"
        aria-label="펀치 유형별 홍·청 비교 막대 차트"
      >
        {[0, 0.5, 1].map((ratio) => {
          const y = padT + (1 - ratio) * innerH;
          const tickVal = Math.round(maxVal * ratio);
          return (
            <g key={ratio}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="var(--border)" strokeDasharray="3 3" />
              <text x={padL - 5} y={y + 3} textAnchor="end" fill="var(--text-muted)" fontSize="9.5">
                {tickVal}
              </text>
            </g>
          );
        })}

        {rows.map((row, idx) => {
          const centerX = padL + slotW * idx + slotW / 2;
          const rH = (row.red / maxVal) * innerH;
          const bH = (row.blue / maxVal) * innerH;
          const rX = centerX - barW - 2;
          const bX = centerX + 2;
          return (
            <g key={row.key}>
              <rect
                x={rX}
                y={padT + innerH - rH}
                width={barW}
                height={Math.max(0, rH)}
                rx="3"
                fill={RED_COLOR}
              >
                <title>{`${redDisplayName} ${row.label}: ${row.red}회 (${row.redShare}%)`}</title>
              </rect>
              <rect
                x={bX}
                y={padT + innerH - bH}
                width={barW}
                height={Math.max(0, bH)}
                rx="3"
                fill={BLUE_COLOR}
              >
                <title>{`${blueDisplayName} ${row.label}: ${row.blue}회 (${row.blueShare}%)`}</title>
              </rect>
              {row.red > 0 ? (
                <text
                  x={rX + barW / 2}
                  y={padT + innerH - rH - 3}
                  textAnchor="middle"
                  fill="var(--text-secondary)"
                  fontSize="9"
                >
                  {row.red}
                </text>
              ) : null}
              {row.blue > 0 ? (
                <text
                  x={bX + barW / 2}
                  y={padT + innerH - bH - 3}
                  textAnchor="middle"
                  fill="var(--text-secondary)"
                  fontSize="9"
                >
                  {row.blue}
                </text>
              ) : null}
              <text
                x={centerX}
                y={h - 10}
                textAnchor="middle"
                fill="var(--text-secondary)"
                fontSize="11"
                fontWeight="600"
              >
                {row.label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export const PunchComparisonChart = memo(PunchComparisonChartInner);

/* 4. Range Distribution Comparison */
export interface RangeComparisonChartProps {
  redMetrics: RoundMetrics | null;
  blueMetrics: RoundMetrics | null;
  redDisplayName: string;
  blueDisplayName: string;
}

function RangeComparisonChartInner({
  redMetrics,
  blueMetrics,
  redDisplayName,
  blueDisplayName,
}: RangeComparisonChartProps) {
  const renderRow = (label: string, cornerClass: string, metrics: RoundMetrics | null) => {
    const [closePct = 0, midPct = 0, longPct = 0] = metrics?.range_dist_pct ?? [0, 0, 0];
    return (
      <div className="range-compare-row">
        <div className="range-compare-head">
          <strong className={cornerClass}>{label}</strong>
          <span className="muted-text">
            근 {Math.round(closePct)}% · 중 {Math.round(midPct)}% · 원 {Math.round(longPct)}%
          </span>
        </div>
        <div className="range-stacked-bar" aria-label={`${label} 교전 거리 분포`}>
          <div className="range-seg range-close" style={{ width: `${clamp0_100(closePct)}%` }} />
          <div className="range-seg range-mid" style={{ width: `${clamp0_100(midPct)}%` }} />
          <div className="range-seg range-long" style={{ width: `${clamp0_100(longPct)}%` }} />
        </div>
      </div>
    );
  };

  return (
    <div className="analytics-chart-card">
      <div className="analytics-chart-head">
        <span className="heatmap-title" style={{ margin: 0 }}>
          교전 거리 비중 비교
        </span>
        <div className="chart-legend-inline">
          <span className="legend-dot-item">
            <span className="legend-swatch range-close" />
            근거리
          </span>
          <span className="legend-dot-item">
            <span className="legend-swatch range-mid" />
            중거리
          </span>
          <span className="legend-dot-item">
            <span className="legend-swatch range-long" />
            원거리
          </span>
        </div>
      </div>
      <div className="range-compare-list">
        {renderRow(redDisplayName, "tag-red", redMetrics)}
        {renderRow(blueDisplayName, "tag-blue", blueMetrics)}
      </div>
    </div>
  );
}

export const RangeComparisonChart = memo(RangeComparisonChartInner);

/* 5. Round-by-Round Multi-Factor Trend Chart */
type TrendMetricKey =
  | "total_score"
  | "offense_defense"
  | "punches_per_min"
  | "guard_keep_pct"
  | "recoil_avg_ms"
  | "center_control_pct"
  | "wrist_speed_avg_mps";

interface TrendSpec {
  key: TrendMetricKey;
  label: string;
  unit: string;
  lowerIsBetter?: boolean;
  fixedMax?: number;
  getValue: (m: RoundMetrics) => number;
}

const TREND_SPECS: readonly TrendSpec[] = [
  { key: "total_score", label: "종합 점수", unit: "점", fixedMax: 100, getValue: (m) => m.total_score },
  {
    key: "offense_defense",
    label: "공격·방어",
    unit: "점",
    fixedMax: 100,
    getValue: (m) => (m.offense_score + m.defense_score) / 2,
  },
  { key: "punches_per_min", label: "분당 펀치 수", unit: "회/분", getValue: (m) => m.punches_per_min },
  {
    key: "guard_keep_pct",
    label: "가드 유지율",
    unit: "%",
    fixedMax: 100,
    getValue: (m) => m.guard_keep_pct,
  },
  {
    key: "recoil_avg_ms",
    label: "평균 회수 지연",
    unit: "ms",
    lowerIsBetter: true,
    getValue: (m) => m.recoil_avg_ms,
  },
  {
    key: "center_control_pct",
    label: "중앙 점유율",
    unit: "%",
    fixedMax: 100,
    getValue: (m) => m.center_control_pct,
  },
  {
    key: "wrist_speed_avg_mps",
    label: "손목 평균 속도",
    unit: "",
    getValue: (m) => m.wrist_speed_avg_mps,
  },
];

function MiniRoundSeriesSvg({
  rounds,
  roundMetrics,
  spec,
  redDisplayName,
  blueDisplayName,
}: {
  rounds: RoundSegment[];
  roundMetrics: RoundMetrics[];
  spec: TrendSpec;
  redDisplayName: string;
  blueDisplayName: string;
}) {
  const speedUnit = roundMetrics[0]?.speed_unit || "m/s";
  const unitLabel = spec.key === "wrist_speed_avg_mps" ? speedUnit : spec.unit;

  const series = (corner: Corner) =>
    rounds.map((r) => {
      const m = roundMetrics.find((row) => row.round_id === r.id && row.corner === corner);
      return {
        label: `${r.round_number}R`,
        value: m ? safeVal(spec.getValue(m)) : null,
      };
    });

  const redVals = series("Red");
  const blueVals = series("Blue");
  const allNums = [...redVals, ...blueVals]
    .map((p) => p.value)
    .filter((v): v is number => v !== null);
  const maxVal = spec.fixedMax ?? Math.max(10, ...allNums) * 1.15;

  const w = 360;
  const h = 160;
  const padL = 38;
  const padR = 20;
  const padT = 22;
  const padB = 30;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;
  const baselineY = padT + innerH;

  const xFor = (idx: number) =>
    rounds.length <= 1 ? padL + innerW / 2 : padL + (idx / (rounds.length - 1)) * innerW;
  const yFor = (val: number) => padT + (1 - Math.max(0, Math.min(1, val / maxVal))) * innerH;

  const polylineOf = (pts: typeof redVals) =>
    pts
      .map((p, i) => (p.value !== null ? `${xFor(i).toFixed(1)},${yFor(p.value).toFixed(1)}` : null))
      .filter((s): s is string => s !== null)
      .join(" ");

  const formatTick = (v: number) => (v >= 100 ? `${Math.round(v)}` : v.toFixed(v >= 10 ? 0 : 1));

  const placePairLabels = (
    idx: number,
    redVal: number | null,
    blueVal: number | null,
  ): {
    red: { x: number; y: number; anchor: "start" | "middle" | "end" } | null;
    blue: { x: number; y: number; anchor: "start" | "middle" | "end" } | null;
  } => {
    const x = xFor(idx);
    const defaultAnchor: "start" | "middle" | "end" =
      rounds.length > 1 && idx === 0
        ? "start"
        : rounds.length > 1 && idx === rounds.length - 1
          ? "end"
          : "middle";
    const xShift =
      defaultAnchor === "start" ? 6 : defaultAnchor === "end" ? -6 : 0;

    const placeOne = (val: number, preferAbove: boolean) => {
      const y = yFor(val);
      if (preferAbove) {
        return { x: x + xShift, y: Math.max(12, y - 8), anchor: defaultAnchor };
      }
      // Near bottom axis -> lift label slightly above dot and offset sideways so it never touches X-axis ticks.
      if (y > baselineY - 14) {
        return { x: x + (defaultAnchor === "end" ? -10 : 10), y: y - 7, anchor: defaultAnchor };
      }
      return { x: x + xShift, y: Math.min(baselineY - 2, y + 13), anchor: defaultAnchor };
    };

    if (redVal === null && blueVal === null) return { red: null, blue: null };
    if (redVal !== null && blueVal === null) {
      return { red: placeOne(redVal, true), blue: null };
    }
    if (redVal === null && blueVal !== null) {
      return { red: null, blue: placeOne(blueVal, true) };
    }
    const r = redVal!;
    const b = blueVal!;
    const redAbove = r >= b;
    let redPos = placeOne(r, redAbove);
    let bluePos = placeOne(b, !redAbove);
    // If both ended up above and very close vertically, nudge the higher one further up.
    if (Math.abs(redPos.y - bluePos.y) < 12) {
      if (redAbove) {
        redPos = { ...redPos, y: Math.max(11, Math.min(redPos.y, bluePos.y - 12)) };
      } else {
        bluePos = { ...bluePos, y: Math.max(11, Math.min(bluePos.y, redPos.y - 12)) };
      }
    }
    return { red: redPos, blue: bluePos };
  };

  const labelPlacements = rounds.map((_, i) =>
    placePairLabels(i, redVals[i]?.value ?? null, blueVals[i]?.value ?? null),
  );

  return (
    <div className="round-trend-mini-card">
      <div className="round-trend-mini-head">
        <strong>{spec.label}</strong>
        <span className="muted-text">
          {spec.lowerIsBetter ? "낮을수록 우수 · " : ""}
          {unitLabel}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="fatigue-svg"
        role="img"
        aria-label={`라운드별 ${spec.label} 추이 차트`}
      >
        {[0, 0.5, 1].map((ratio) => {
          const tick = maxVal * ratio;
          const y = padT + (1 - ratio) * innerH;
          return (
            <g key={ratio}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="var(--border)" strokeDasharray="3 3" />
              <text x={padL - 6} y={y + 3} textAnchor="end" fill="var(--text-muted)" fontSize="9.5">
                {formatTick(tick)}
              </text>
            </g>
          );
        })}

        {rounds.length === 1 ? (
          <>
            {redVals[0]?.value !== null && redVals[0]?.value !== undefined ? (
              <g>
                <rect
                  x={padL + innerW / 2 - 28}
                  y={yFor(redVals[0].value)}
                  width="24"
                  height={Math.max(2, baselineY - yFor(redVals[0].value))}
                  rx="3"
                  fill={RED_COLOR}
                />
                <text
                  x={padL + innerW / 2 - 16}
                  y={Math.max(12, yFor(redVals[0].value) - 5)}
                  textAnchor="middle"
                  fill="var(--text-secondary)"
                  fontSize="9.5"
                >
                  {formatTick(redVals[0].value)}
                </text>
              </g>
            ) : null}
            {blueVals[0]?.value !== null && blueVals[0]?.value !== undefined ? (
              <g>
                <rect
                  x={padL + innerW / 2 + 4}
                  y={yFor(blueVals[0].value)}
                  width="24"
                  height={Math.max(2, baselineY - yFor(blueVals[0].value))}
                  rx="3"
                  fill={BLUE_COLOR}
                />
                <text
                  x={padL + innerW / 2 + 16}
                  y={Math.max(12, yFor(blueVals[0].value) - 5)}
                  textAnchor="middle"
                  fill="var(--text-secondary)"
                  fontSize="9.5"
                >
                  {formatTick(blueVals[0].value)}
                </text>
              </g>
            ) : null}
          </>
        ) : (
          <>
            <polyline fill="none" stroke={RED_COLOR} strokeWidth="2.3" points={polylineOf(redVals)} />
            <polyline fill="none" stroke={BLUE_COLOR} strokeWidth="2.3" points={polylineOf(blueVals)} />
            {redVals.map((p, i) => {
              if (p.value === null) return null;
              const lp = labelPlacements[i]?.red;
              return (
                <g key={`r-${p.label}`}>
                  <circle cx={xFor(i)} cy={yFor(p.value)} r="3.8" fill={RED_COLOR}>
                    <title>{`${redDisplayName} ${p.label}: ${formatTick(p.value)}${unitLabel}`}</title>
                  </circle>
                  {lp ? (
                    <text
                      x={lp.x}
                      y={lp.y}
                      textAnchor={lp.anchor}
                      fill="var(--tone-red-3)"
                      fontSize="9.5"
                      fontWeight="700"
                    >
                      {formatTick(p.value)}
                    </text>
                  ) : null}
                </g>
              );
            })}
            {blueVals.map((p, i) => {
              if (p.value === null) return null;
              const lp = labelPlacements[i]?.blue;
              return (
                <g key={`b-${p.label}`}>
                  <circle cx={xFor(i)} cy={yFor(p.value)} r="3.8" fill={BLUE_COLOR}>
                    <title>{`${blueDisplayName} ${p.label}: ${formatTick(p.value)}${unitLabel}`}</title>
                  </circle>
                  {lp ? (
                    <text
                      x={lp.x}
                      y={lp.y}
                      textAnchor={lp.anchor}
                      fill="var(--tone-blue-3)"
                      fontSize="9.5"
                      fontWeight="700"
                    >
                      {formatTick(p.value)}
                    </text>
                  ) : null}
                </g>
              );
            })}
          </>
        )}

        {rounds.map((r, i) => (
          <text
            key={r.id}
            x={xFor(i)}
            y={h - 8}
            textAnchor="middle"
            fill="var(--text-secondary)"
            fontSize="10.5"
            fontWeight="600"
          >
            {r.round_number}R
          </text>
        ))}
      </svg>
    </div>
  );
}

export interface RoundFactorTrendsChartProps {
  rounds: RoundSegment[];
  roundMetrics: RoundMetrics[];
  redDisplayName: string;
  blueDisplayName: string;
  layout?: "grid" | "tabs";
}

function RoundFactorTrendsChartInner({
  rounds,
  roundMetrics,
  redDisplayName,
  blueDisplayName,
  layout = "grid",
}: RoundFactorTrendsChartProps) {
  const [selectedKey, setSelectedKey] = useState<TrendMetricKey>("punches_per_min");

  if (rounds.length === 0) return null;

  if (layout === "tabs") {
    const activeSpec =
      TREND_SPECS.find((s) => s.key === selectedKey) ?? TREND_SPECS[0]!;
    return (
      <div className="analytics-chart-card">
        <div className="analytics-chart-head">
          <span className="heatmap-title" style={{ margin: 0 }}>
            요소별 라운드 추이
          </span>
        </div>
        <div className="trend-pill-row" role="tablist" aria-label="요소별 추이 선택">
          {TREND_SPECS.map((spec) => (
            <button
              key={spec.key}
              type="button"
              role="tab"
              aria-selected={selectedKey === spec.key}
              className={`scene-filter-chip ${selectedKey === spec.key ? "is-active" : ""}`}
              onClick={() => setSelectedKey(spec.key)}
            >
              {spec.label}
            </button>
          ))}
        </div>
        <MiniRoundSeriesSvg
          rounds={rounds}
          roundMetrics={roundMetrics}
          spec={activeSpec}
          redDisplayName={redDisplayName}
          blueDisplayName={blueDisplayName}
        />
      </div>
    );
  }

  const gridSpecs = TREND_SPECS.filter((s) =>
    ["total_score", "punches_per_min", "guard_keep_pct", "recoil_avg_ms"].includes(s.key),
  );

  return (
    <div className="analytics-chart-card">
      <div className="analytics-chart-head">
        <span className="heatmap-title" style={{ margin: 0 }}>
          라운드별 핵심 요소 추이 (1R → {rounds.length}R)
        </span>
        <div className="chart-legend-inline">
          <span className="legend-dot-item">
            <span className="legend-swatch is-red" />
            {redDisplayName}
          </span>
          <span className="legend-dot-item">
            <span className="legend-swatch is-blue" />
            {blueDisplayName}
          </span>
        </div>
      </div>
      <div className="round-trends-grid">
        {gridSpecs.map((spec) => (
          <MiniRoundSeriesSvg
            key={spec.key}
            rounds={rounds}
            roundMetrics={roundMetrics}
            spec={spec}
            redDisplayName={redDisplayName}
            blueDisplayName={blueDisplayName}
          />
        ))}
      </div>
    </div>
  );
}

export const RoundFactorTrendsChart = memo(RoundFactorTrendsChartInner);

/* 6. Clickable Event Density Timeline */
export interface EventTimelineChartProps {
  keyEvents: KeyEvent[];
  rounds: RoundSegment[];
  durationMs: number;
  onSeekToTime?: (timeMs: number) => void;
}

function isWarningEvent(ev: KeyEvent): boolean {
  return (
    ["high", "medium", "warn"].includes(ev.severity) ||
    ["guard_drop", "recoil_delay", "corner_trapped", "fatigue_drop"].includes(ev.event_type)
  );
}

function EventTimelineChartInner({
  keyEvents,
  rounds,
  durationMs,
  onSeekToTime,
}: EventTimelineChartProps) {
  const effectiveDuration = useMemo(() => {
    const maxEventMs = keyEvents.reduce((acc, ev) => Math.max(acc, ev.end_ms), 0);
    const maxRoundMs = rounds.reduce((acc, r) => Math.max(acc, r.end_ms), 0);
    return Math.max(durationMs, maxEventMs, maxRoundMs, 10000);
  }, [durationMs, keyEvents, rounds]);

  const bucketCount = effectiveDuration >= 180000 ? 16 : 12;

  const buckets = useMemo(() => {
    const span = effectiveDuration / bucketCount;
    const arr = Array.from({ length: bucketCount }, (_, i) => ({
      index: i,
      startMs: Math.round(i * span),
      endMs: Math.round((i + 1) * span),
      positive: 0,
      warning: 0,
    }));
    for (const ev of keyEvents) {
      const idx = Math.min(bucketCount - 1, Math.max(0, Math.floor(ev.start_ms / span)));
      const bucket = arr[idx];
      if (!bucket) continue;
      if (isWarningEvent(ev)) bucket.warning += 1;
      else bucket.positive += 1;
    }
    return arr;
  }, [bucketCount, effectiveDuration, keyEvents]);

  const maxTotal = Math.max(1, ...buckets.map((b) => b.positive + b.warning));

  return (
    <div className="analytics-chart-card">
      <div className="analytics-chart-head">
        <span className="heatmap-title" style={{ margin: 0 }}>
          시간대별 이벤트 밀도 타임라인
        </span>
        <div className="chart-legend-inline">
          <span className="legend-dot-item">
            <span className="legend-swatch is-positive" />
            공격·회피
          </span>
          <span className="legend-dot-item">
            <span className="legend-swatch is-warning" />
            방어 주의
          </span>
        </div>
      </div>

      {keyEvents.length === 0 ? (
        <p className="muted-text" style={{ margin: "0.5rem 0 0" }}>
          감지된 핵심 이벤트가 없습니다.
        </p>
      ) : (
        <>
          <div
            className="event-timeline-bars"
            role="group"
            aria-label="시간대별 이벤트 밀도 그래프"
          >
            {buckets.map((b) => {
              const total = b.positive + b.warning;
              const posPct = (b.positive / maxTotal) * 100;
              const warnPct = (b.warning / maxTotal) * 100;
              return (
                <button
                  key={b.index}
                  type="button"
                  data-testid={`event-bucket-${b.index}`}
                  className="event-timeline-bucket"
                  disabled={!onSeekToTime}
                  title={`${formatTimeMs(b.startMs)}–${formatTimeMs(b.endMs)}: 공격·회피 ${b.positive}건 / 방어 주의 ${b.warning}건`}
                  aria-label={`${formatTimeMs(b.startMs)} 구간 이동 (공격·회피 ${b.positive}건, 주의 ${b.warning}건)`}
                  onClick={() => onSeekToTime?.(b.startMs)}
                >
                  <span className="bucket-bar-col">
                    {b.warning > 0 ? (
                      <span className="bucket-seg is-warning" style={{ height: `${warnPct}%` }} />
                    ) : null}
                    {b.positive > 0 ? (
                      <span className="bucket-seg is-positive" style={{ height: `${posPct}%` }} />
                    ) : null}
                    {total === 0 ? <span className="bucket-seg is-empty" /> : null}
                  </span>
                  <span className="bucket-time-lbl">
                    {b.index === 0 ||
                    b.index === Math.floor(bucketCount / 2) ||
                    b.index === bucketCount - 1
                      ? formatTimeMs(b.startMs).replace(/\.0$/, "")
                      : ""}
                  </span>
                </button>
              );
            })}
          </div>
          {onSeekToTime ? (
            <p className="muted-text" style={{ margin: "0.35rem 0 0", fontSize: "0.75rem" }}>
              막대를 클릭하면 해당 시간대의 영상 워크벤치로 바로 이동합니다.
            </p>
          ) : null}
        </>
      )}
    </div>
  );
}

export const EventTimelineChart = memo(EventTimelineChartInner);
