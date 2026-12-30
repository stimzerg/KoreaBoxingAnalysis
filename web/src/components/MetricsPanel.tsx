import { memo, useMemo, useState } from "react";
import type {
  Corner,
  PoseFrame,
  PunchType,
  RingCalibration,
  RoundMetrics,
  RoundSegment,
} from "../types/api";
import {
  FactorBreakdownChart,
  HexRadarChart,
  PunchComparisonChart,
  RoundFactorTrendsChart,
} from "./AnalyticsCharts";
import { formatScore, PUNCH_TYPE_LABELS } from "./labels";

const PUNCH_ORDER: readonly PunchType[] = [
  "Jab",
  "Cross",
  "Hook",
  "Uppercut",
  "Body",
];

export interface MetricsPanelProps {
  rounds: RoundSegment[];
  roundMetrics: RoundMetrics[];
  redDisplayName: string;
  blueDisplayName: string;
  heatmapRed?: number[][];
  heatmapBlue?: number[][];
  poses?: PoseFrame[];
  calibration?: RingCalibration | null;
  poseWidth?: number;
  poseHeight?: number;
}

function emptyGrid(): number[][] {
  return Array.from({ length: 6 }, () => Array.from({ length: 6 }, () => 0));
}

function hasGridData(grid: number[][] | undefined): boolean {
  if (!grid || grid.length === 0) return false;
  return grid.some((row) => row.some((v) => v > 0));
}

export function computeHeatmapGridsFromPoses(
  poses: PoseFrame[],
  calibration?: RingCalibration | null,
  poseWidth?: number,
  poseHeight?: number,
): { red: number[][]; blue: number[][] } {
  const red = emptyGrid();
  const blue = emptyGrid();
  if (poses.length === 0) return { red, blue };

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let boundsReady = false;

  if (calibration && calibration.corners.length === 4) {
    const cornersAreNormalized = calibration.corners.every(
      (c) => c.x >= -0.05 && c.x <= 1.05 && c.y >= -0.05 && c.y <= 1.05,
    );
    if (!cornersAreNormalized) {
      for (const c of calibration.corners) {
        if (c.x < minX) minX = c.x;
        if (c.x > maxX) maxX = c.x;
        if (c.y < minY) minY = c.y;
        if (c.y > maxY) maxY = c.y;
      }
      boundsReady = true;
    } else if (poseWidth && poseWidth > 1 && poseHeight && poseHeight > 1) {
      // Confirm whether pose coords are pixel-space or normalized with a quick early-exit check.
      let samplesArePixels = false;
      outer: for (const frame of poses) {
        for (const p of frame.persons) {
          if (!p.corner) continue;
          const kpts = p.smooth_kpts.length >= 17 ? p.smooth_kpts : p.kpts;
          const la = kpts[15];
          const ra = kpts[16];
          const lh = kpts[11];
          const rh = kpts[12];
          let x: number;
          let y: number;
          if (la && ra && la.conf >= 0.2 && ra.conf >= 0.2) {
            x = (la.x + ra.x) * 0.5;
            y = (la.y + ra.y) * 0.5;
          } else if (lh && rh && lh.conf >= 0.2 && rh.conf >= 0.2) {
            x = (lh.x + rh.x) * 0.5;
            y = (lh.y + rh.y) * 0.5;
          } else {
            continue;
          }
          if (x > 2 || y > 2) {
            samplesArePixels = true;
            break outer;
          }
        }
      }
      const scaleX = samplesArePixels ? poseWidth : 1;
      const scaleY = samplesArePixels ? poseHeight : 1;
      for (const c of calibration.corners) {
        const sx = c.x * scaleX;
        const sy = c.y * scaleY;
        if (sx < minX) minX = sx;
        if (sx > maxX) maxX = sx;
        if (sy < minY) minY = sy;
        if (sy > maxY) maxY = sy;
      }
      boundsReady = true;
    }
  }

  let sampleCount = 0;
  if (!boundsReady) {
    let anyPixel = false;
    for (const frame of poses) {
      for (const p of frame.persons) {
        if (!p.corner) continue;
        const kpts = p.smooth_kpts.length >= 17 ? p.smooth_kpts : p.kpts;
        const la = kpts[15];
        const ra = kpts[16];
        const lh = kpts[11];
        const rh = kpts[12];
        let x: number;
        let y: number;
        if (la && ra && la.conf >= 0.2 && ra.conf >= 0.2) {
          x = (la.x + ra.x) * 0.5;
          y = (la.y + ra.y) * 0.5;
        } else if (lh && rh && lh.conf >= 0.2 && rh.conf >= 0.2) {
          x = (lh.x + rh.x) * 0.5;
          y = (lh.y + rh.y) * 0.5;
        } else {
          continue;
        }
        sampleCount += 1;
        if (x > 2 || y > 2) anyPixel = true;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    if (sampleCount === 0) return { red, blue };

    // When calibration corners are normalized and samples are also normalized, use calibration bounds.
    if (calibration && calibration.corners.length === 4 && !anyPixel) {
      minX = Infinity;
      maxX = -Infinity;
      minY = Infinity;
      maxY = -Infinity;
      for (const c of calibration.corners) {
        if (c.x < minX) minX = c.x;
        if (c.x > maxX) maxX = c.x;
        if (c.y < minY) minY = c.y;
        if (c.y > maxY) maxY = c.y;
      }
    }
  }

  const invSpanX = 1 / Math.max(maxX - minX, 1e-4);
  const invSpanY = 1 / Math.max(maxY - minY, 1e-4);

  for (const frame of poses) {
    for (const p of frame.persons) {
      if (!p.corner) continue;
      const kpts = p.smooth_kpts.length >= 17 ? p.smooth_kpts : p.kpts;
      const la = kpts[15];
      const ra = kpts[16];
      const lh = kpts[11];
      const rh = kpts[12];
      let x: number;
      let y: number;
      if (la && ra && la.conf >= 0.2 && ra.conf >= 0.2) {
        x = (la.x + ra.x) * 0.5;
        y = (la.y + ra.y) * 0.5;
      } else if (lh && rh && lh.conf >= 0.2 && rh.conf >= 0.2) {
        x = (lh.x + rh.x) * 0.5;
        y = (lh.y + rh.y) * 0.5;
      } else {
        continue;
      }
      const nx = Math.max(0, Math.min(0.9999, (x - minX) * invSpanX));
      const ny = Math.max(0, Math.min(0.9999, (y - minY) * invSpanY));
      const col = Math.floor(nx * 6);
      const row = Math.floor(ny * 6);
      const target = p.corner === "Red" ? red : blue;
      const targetRow = target[row];
      if (targetRow && targetRow[col] !== undefined) {
        targetRow[col] += 1;
      }
    }
  }

  return { red, blue };
}

function avgDefined(values: Array<number | undefined>): number {
  const valid = values.filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  if (valid.length === 0) return 0;
  return valid.reduce((sum, v) => sum + v, 0) / valid.length;
}

function averageScoreBreakdowns(items: RoundMetrics[]): RoundMetrics["score_breakdown"] {
  const offenseItems = items
    .map((m) => m.score_breakdown?.offense)
    .filter((o): o is NonNullable<typeof o> => Boolean(o));
  const defenseItems = items
    .map((m) => m.score_breakdown?.defense)
    .filter((d): d is NonNullable<typeof d> => Boolean(d));
  const hasData = items.some((m) => m.score_breakdown?.has_data === true);
  const firstWithWeights = items.find((m) => m.score_breakdown?.total_weights);

  if (offenseItems.length === 0 && defenseItems.length === 0) {
    return hasData ? { has_data: true } : {};
  }

  return {
    has_data: hasData || offenseItems.length > 0 || defenseItems.length > 0,
    ...(offenseItems.length > 0
      ? {
          offense: {
            near_exchange_norm: avgDefined(offenseItems.map((o) => o.near_exchange_norm)),
            diversity_entropy: avgDefined(offenseItems.map((o) => o.diversity_entropy)),
            activity_rate_norm: avgDefined(offenseItems.map((o) => o.activity_rate_norm)),
            speed_recoil_norm: avgDefined(offenseItems.map((o) => o.speed_recoil_norm)),
            ring_control_norm: avgDefined(offenseItems.map((o) => o.ring_control_norm)),
            speed_norm: avgDefined(offenseItems.map((o) => o.speed_norm)),
            recoil_norm: avgDefined(offenseItems.map((o) => o.recoil_norm)),
            weights: offenseItems[0]!.weights,
            score: avgDefined(offenseItems.map((o) => o.score)),
          },
        }
      : {}),
    ...(defenseItems.length > 0
      ? {
          defense: {
            guard_keep_pct: avgDefined(defenseItems.map((d) => d.guard_keep_pct)),
            evasion_norm: avgDefined(defenseItems.map((d) => d.evasion_norm)),
            exposure_pct: avgDefined(defenseItems.map((d) => d.exposure_pct)),
            corner_trapped_pct: avgDefined(defenseItems.map((d) => d.corner_trapped_pct)),
            guard_eval_frames: defenseItems.reduce(
              (sum, d) => sum + (d.guard_eval_frames ?? 0),
              0,
            ),
            exposure_eval_frames: defenseItems.reduce(
              (sum, d) => sum + (d.exposure_eval_frames ?? 0),
              0,
            ),
            weights: defenseItems[0]!.weights,
            score: avgDefined(defenseItems.map((d) => d.score)),
          },
        }
      : {}),
    ...(firstWithWeights?.score_breakdown?.total_weights
      ? { total_weights: firstWithWeights.score_breakdown.total_weights }
      : {}),
    total_score: avgDefined(items.map((m) => m.total_score)),
  };
}

export function aggregateCornerMetrics(
  items: RoundMetrics[],
  corner: Corner,
): RoundMetrics | null {
  const filtered = items.filter((m) => m.corner === corner);
  if (filtered.length === 0) return null;
  if (filtered.length === 1) return filtered[0] ?? null;

  const n = filtered.length;
  const punchBreakdown: Partial<Record<PunchType, number>> = {};
  for (const pt of PUNCH_ORDER) {
    punchBreakdown[pt] = filtered.reduce(
      (sum, m) => sum + (m.punch_breakdown[pt] ?? 0),
      0,
    );
  }

  const avg = (fn: (m: RoundMetrics) => number) =>
    filtered.reduce((sum, m) => sum + fn(m), 0) / n;

  const last = filtered[filtered.length - 1];
  const first = filtered[0]!;

  return {
    round_id: "all",
    corner,
    punch_total: filtered.reduce((sum, m) => sum + m.punch_total, 0),
    punches_per_min: avg((m) => m.punches_per_min),
    punch_breakdown: punchBreakdown,
    wrist_speed_avg_mps: avg((m) => m.wrist_speed_avg_mps),
    wrist_speed_max_mps: Math.max(...filtered.map((m) => m.wrist_speed_max_mps)),
    speed_unit: first.speed_unit,
    distance_moved_m: filtered.reduce((sum, m) => sum + m.distance_moved_m, 0),
    center_control_pct: avg((m) => m.center_control_pct),
    range_dist_pct: [
      avg((m) => m.range_dist_pct[0] ?? 0),
      avg((m) => m.range_dist_pct[1] ?? 0),
      avg((m) => m.range_dist_pct[2] ?? 0),
    ],
    guard_keep_pct: avg((m) => m.guard_keep_pct),
    guard_drop_count: filtered.reduce((sum, m) => sum + m.guard_drop_count, 0),
    recoil_avg_ms: avg((m) => m.recoil_avg_ms),
    slip_weave_count: filtered.reduce((sum, m) => sum + m.slip_weave_count, 0),
    near_exchange_rate: avg((m) => m.near_exchange_rate),
    fatigue_delta_pct: last?.fatigue_delta_pct ?? null,
    offense_score: avg((m) => m.offense_score),
    defense_score: avg((m) => m.defense_score),
    total_score: avg((m) => m.total_score),
    score_breakdown: averageScoreBreakdowns(filtered),
    confidence: first.confidence,
  };
}

function HeatmapGridInner({
  grid,
  color,
  title,
}: {
  grid: number[][];
  color: "red" | "blue";
  title: string;
}) {
  const maxVal = useMemo(() => {
    let m = 0;
    for (const row of grid) {
      for (const cell of row) {
        if (cell > m) m = cell;
      }
    }
    return Math.max(m, 1);
  }, [grid]);

  const normalized = grid.length === 6 ? grid : emptyGrid();

  return (
    <div className="heatmap-box">
      <div className="heatmap-title">{title}</div>
      <div className="heatmap-grid" role="img" aria-label={`${title} 6x6 히트맵`}>
        {normalized.flatMap((row, rIdx) =>
          row.slice(0, 6).map((val, cIdx) => {
            const alpha = val > 0 ? 0.14 + (val / maxVal) * 0.8 : 0.04;
            const bg =
              color === "red"
                ? `rgba(239, 68, 68, ${alpha.toFixed(2)})`
                : `rgba(59, 130, 246, ${alpha.toFixed(2)})`;
            return (
              <div
                key={`${rIdx}-${cIdx}`}
                className="heatmap-cell"
                style={{ backgroundColor: bg }}
                title={`(${cIdx + 1}, ${rIdx + 1}): ${val}`}
              >
                {val > 0 ? val : ""}
              </div>
            );
          }),
        )}
      </div>
    </div>
  );
}

export const HeatmapGrid = memo(HeatmapGridInner);

function FatigueCurveChart({
  rounds,
  roundMetrics,
}: {
  rounds: RoundSegment[];
  roundMetrics: RoundMetrics[];
}) {
  if (rounds.length === 0) return null;

  const w = 380;
  const h = 150;
  const padX = 36;
  const padY = 20;
  const innerW = w - padX * 2;
  const innerH = h - padY * 2;

  const getPoints = (corner: Corner) =>
    rounds.map((r, idx) => {
      const m = roundMetrics.find(
        (row) => row.round_id === r.id && row.corner === corner,
      );
      const val = m ? Math.max(0, Math.min(100, m.total_score)) : null;
      const x =
        rounds.length === 1
          ? padX + innerW / 2
          : padX + (idx / (rounds.length - 1)) * innerW;
      const y = val !== null ? padY + (1 - val / 100) * innerH : null;
      return { x, y, val, label: `${r.round_number}R`, fatigue: m?.fatigue_delta_pct ?? null };
    });

  const redPts = getPoints("Red");
  const bluePts = getPoints("Blue");

  const toPolyline = (pts: typeof redPts) =>
    pts
      .filter((p): p is typeof p & { y: number } => p.y !== null)
      .map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`)
      .join(" ");

  return (
    <div className="fatigue-chart-box">
      <div className="heatmap-title">라운드별 종합 점수 / 체력 추이 (1R → {rounds.length}R)</div>
      <svg viewBox={`0 0 ${w} ${h}`} className="fatigue-svg" role="img" aria-label="라운드별 체력 및 점수 곡선">
        {[0, 50, 100].map((tick) => {
          const y = padY + (1 - tick / 100) * innerH;
          return (
            <g key={tick}>
              <line x1={padX} y1={y} x2={w - padX} y2={y} stroke="var(--border)" strokeDasharray="3 3" />
              <text x={padX - 6} y={y + 4} textAnchor="end" fill="var(--text-muted)" fontSize="10">
                {tick}
              </text>
            </g>
          );
        })}

        {redPts.length > 1 ? (
          <polyline fill="none" stroke="#ef4444" strokeWidth="2.5" points={toPolyline(redPts)} />
        ) : null}
        {bluePts.length > 1 ? (
          <polyline fill="none" stroke="#3b82f6" strokeWidth="2.5" points={toPolyline(bluePts)} />
        ) : null}

        {redPts.map((p) =>
          p.y !== null ? (
            <circle key={`r-${p.label}`} cx={p.x} cy={p.y} r={4} fill="#ef4444" />
          ) : null,
        )}
        {bluePts.map((p) =>
          p.y !== null ? (
            <circle key={`b-${p.label}`} cx={p.x} cy={p.y} r={4} fill="#3b82f6" />
          ) : null,
        )}

        {redPts.map((p) => (
          <text
            key={`lbl-${p.label}`}
            x={p.x}
            y={h - 4}
            textAnchor="middle"
            fill="var(--text-secondary)"
            fontSize="11"
          >
            {p.label}
          </text>
        ))}
      </svg>
    </div>
  );
}

function CornerMetricsCard({
  corner,
  displayName,
  metrics,
  showBreakdown,
}: {
  corner: Corner;
  displayName: string;
  metrics: RoundMetrics | null;
  showBreakdown: boolean;
}) {
  const isRed = corner === "Red";
  const maxPunch = useMemo(() => {
    if (!metrics) return 1;
    return Math.max(
      1,
      ...PUNCH_ORDER.map((pt) => metrics.punch_breakdown[pt] ?? 0),
    );
  }, [metrics]);

  if (!metrics) {
    return (
      <div className={`corner-metrics-card ${isRed ? "corner-red" : "corner-blue"}`}>
        <div className="corner-header">
          <span className={`corner-tag ${isRed ? "tag-red" : "tag-blue"}`}>
            {isRed ? "홍팀" : "청팀"}
          </span>
        </div>
        <strong className="corner-name">{displayName}</strong>
        <p className="muted-text">이 구간의 지표 데이터가 없습니다.</p>
      </div>
    );
  }

  const off = metrics.score_breakdown?.offense;
  const def = metrics.score_breakdown?.defense;
  const [closePct, midPct, longPct] = metrics.range_dist_pct;

  return (
    <div className={`corner-metrics-card ${isRed ? "corner-red" : "corner-blue"}`}>
      <div className="corner-header">
        <span className={`corner-tag ${isRed ? "tag-red" : "tag-blue"}`}>
          {isRed ? "홍팀 (RED)" : "청팀 (BLUE)"}
        </span>
        <span className="confidence-pill">신뢰도 {metrics.confidence}</span>
      </div>

      <div className="metrics-score-head">
        <strong className="corner-name">{displayName}</strong>
        <span className="metrics-total-score">{formatScore(metrics.total_score)}</span>
      </div>

      <div className="score-bar-pair">
        <div className="score-bar-row">
          <span>공격</span>
          <div className="mini-bar-track">
            <div
              className={`mini-bar-fill ${isRed ? "fill-red" : "fill-blue"}`}
              style={{ width: `${Math.max(0, Math.min(100, metrics.offense_score))}%` }}
            />
          </div>
          <strong>{formatScore(metrics.offense_score)}</strong>
        </div>
        <div className="score-bar-row">
          <span>방어</span>
          <div className="mini-bar-track">
            <div
              className={`mini-bar-fill ${isRed ? "fill-red" : "fill-blue"}`}
              style={{ width: `${Math.max(0, Math.min(100, metrics.defense_score))}%` }}
            />
          </div>
          <strong>{formatScore(metrics.defense_score)}</strong>
        </div>
      </div>

      {showBreakdown ? (
        <div className="breakdown-box">
          {off ? (
            <div>
              <div className="breakdown-heading">공격 세부 (30/20/20/15/15)</div>
              <ul className="breakdown-list">
                <li>근접 공방(30%): {off.near_exchange_norm.toFixed(1)}</li>
                <li>펀치 다양성(20%): {off.diversity_entropy.toFixed(1)}</li>
                <li>활동량(20%): {off.activity_rate_norm.toFixed(1)}</li>
                <li>속도/회수(15%): {off.speed_recoil_norm.toFixed(1)}</li>
                <li>링 컨트롤(15%): {off.ring_control_norm.toFixed(1)}</li>
              </ul>
            </div>
          ) : null}
          {def ? (
            <div>
              <div className="breakdown-heading">방어 세부 (30/25/25/20)</div>
              <ul className="breakdown-list">
                <li>가드 유지(30%): {def.guard_keep_pct.toFixed(1)}</li>
                <li>회피(25%): {def.evasion_norm.toFixed(1)}</li>
                <li>비노출(25%): {(100 - def.exposure_pct).toFixed(1)}</li>
                <li>탈코너(20%): {(100 - def.corner_trapped_pct).toFixed(1)}</li>
              </ul>
            </div>
          ) : null}
          {!off && !def ? (
            <span className="muted-text">세부 가중치 데이터 없음</span>
          ) : null}
        </div>
      ) : null}

      <div className="metrics-kpi-grid">
        <div>
          <span className="kpi-label">총 펀치 / 분당</span>
          <strong>
            {metrics.punch_total}회 ({metrics.punches_per_min.toFixed(1)}/분)
          </strong>
        </div>
        <div>
          <span className="kpi-label">평균 / 최고 속도</span>
          <strong>
            {metrics.wrist_speed_avg_mps.toFixed(1)} / {metrics.wrist_speed_max_mps.toFixed(1)}{" "}
            {metrics.speed_unit}
          </strong>
        </div>
        <div>
          <span className="kpi-label">이동 거리 / 중앙 점유</span>
          <strong>
            {metrics.distance_moved_m.toFixed(1)}m / {metrics.center_control_pct.toFixed(1)}%
          </strong>
        </div>
        <div>
          <span className="kpi-label">가드 유지 / 드롭</span>
          <strong>
            {metrics.guard_keep_pct.toFixed(1)}% / {metrics.guard_drop_count}회
          </strong>
        </div>
        <div>
          <span className="kpi-label">평균 회수 / 슬립·위빙</span>
          <strong>
            {Math.round(metrics.recoil_avg_ms)}ms / {metrics.slip_weave_count}회
          </strong>
        </div>
        <div>
          <span className="kpi-label">근접 공방 / 체력 저하</span>
          <strong>
            {metrics.near_exchange_rate.toFixed(1)}% /{" "}
            {metrics.fatigue_delta_pct !== null
              ? `${metrics.fatigue_delta_pct > 0 ? "+" : ""}${metrics.fatigue_delta_pct.toFixed(1)}%`
              : "—"}
          </strong>
        </div>
      </div>

      <div className="punch-dist-section">
        <div className="breakdown-heading">펀치 분포</div>
        {PUNCH_ORDER.map((pt) => {
          const count = metrics.punch_breakdown[pt] ?? 0;
          return (
            <div key={pt} className="score-bar-row">
              <span>{PUNCH_TYPE_LABELS[pt] ?? pt}</span>
              <div className="mini-bar-track">
                <div
                  className={`mini-bar-fill ${isRed ? "fill-red" : "fill-blue"}`}
                  style={{ width: `${(count / maxPunch) * 100}%` }}
                />
              </div>
              <strong>{count}</strong>
            </div>
          );
        })}
      </div>

      <div className="range-dist-section">
        <div className="breakdown-heading">교전 거리 분포</div>
        <div className="range-stacked-bar" aria-label="교전 거리 분포 막대">
          <div
            className="range-seg range-close"
            style={{ width: `${closePct ?? 0}%` }}
            title={`근거리 ${(closePct ?? 0).toFixed(1)}%`}
          />
          <div
            className="range-seg range-mid"
            style={{ width: `${midPct ?? 0}%` }}
            title={`중거리 ${(midPct ?? 0).toFixed(1)}%`}
          />
          <div
            className="range-seg range-long"
            style={{ width: `${longPct ?? 0}%` }}
            title={`원거리 ${(longPct ?? 0).toFixed(1)}%`}
          />
        </div>
        <div className="range-legend">
          <span>근거리 {(closePct ?? 0).toFixed(0)}%</span>
          <span>중거리 {(midPct ?? 0).toFixed(0)}%</span>
          <span>원거리 {(longPct ?? 0).toFixed(0)}%</span>
        </div>
      </div>
    </div>
  );
}

function MetricsPanelInner({
  rounds,
  roundMetrics,
  redDisplayName,
  blueDisplayName,
  heatmapRed,
  heatmapBlue,
  poses = [],
  calibration = null,
  poseWidth,
  poseHeight,
}: MetricsPanelProps) {
  const [selectedRoundId, setSelectedRoundId] = useState<string>("all");
  const [showBreakdown, setShowBreakdown] = useState(false);

  const activeMetrics = useMemo(() => {
    if (selectedRoundId === "all") return roundMetrics;
    return roundMetrics.filter((m) => m.round_id === selectedRoundId);
  }, [roundMetrics, selectedRoundId]);

  const redMetrics = useMemo(
    () => aggregateCornerMetrics(activeMetrics, "Red"),
    [activeMetrics],
  );
  const blueMetrics = useMemo(
    () => aggregateCornerMetrics(activeMetrics, "Blue"),
    [activeMetrics],
  );

  const selectedRound = useMemo(
    () =>
      selectedRoundId === "all"
        ? null
        : (rounds.find((r) => r.id === selectedRoundId) ?? null),
    [rounds, selectedRoundId],
  );

  const resolvedHeatmaps = useMemo(() => {
    const serverProvided = hasGridData(heatmapRed) || hasGridData(heatmapBlue);
    if (selectedRound && poses.length > 0) {
      const roundPoses = poses.filter(
        (f) => f.pts_ms >= selectedRound.start_ms && f.pts_ms <= selectedRound.end_ms,
      );
      const grids = computeHeatmapGridsFromPoses(
        roundPoses,
        calibration,
        poseWidth,
        poseHeight,
      );
      return {
        ...grids,
        scopeLabel: `${selectedRound.round_number}R 포즈 기준`,
      };
    }
    if (serverProvided) {
      return {
        red: heatmapRed ?? emptyGrid(),
        blue: heatmapBlue ?? emptyGrid(),
        scopeLabel: "전체 세션 서버 집계 기준",
      };
    }
    return {
      ...computeHeatmapGridsFromPoses(poses, calibration, poseWidth, poseHeight),
      scopeLabel: selectedRound
        ? `전체 세션 포즈 기준 (${selectedRound.round_number}R 구간 데이터 없음)`
        : "전체 세션 포즈 기준",
    };
  }, [calibration, heatmapBlue, heatmapRed, poseHeight, poseWidth, poses, selectedRound]);

  return (
    <section className="panel-card metrics-panel-card" aria-label="홍·청 대칭 지표">
      <div className="metrics-header">
        <h2 className="panel-title" style={{ margin: 0 }}>
          홍·청 대칭 지표 비교
        </h2>
        <div className="header-actions">
          <div className="tool-toggle-bar" role="group" aria-label="라운드 필터">
            <button
              type="button"
              className={`tool-btn ${selectedRoundId === "all" ? "is-active" : ""}`}
              aria-pressed={selectedRoundId === "all"}
              onClick={() => setSelectedRoundId("all")}
            >
              전체 평균
            </button>
            {rounds.map((r) => (
              <button
                key={r.id}
                type="button"
                className={`tool-btn ${selectedRoundId === r.id ? "is-active" : ""}`}
                aria-pressed={selectedRoundId === r.id}
                onClick={() => setSelectedRoundId(r.id)}
              >
                {r.round_number}R
              </button>
            ))}
          </div>
          <button
            type="button"
            className={`tool-btn ${showBreakdown ? "is-active" : ""}`}
            aria-pressed={showBreakdown}
            onClick={() => setShowBreakdown((prev) => !prev)}
          >
            점수 가중치 {showBreakdown ? "접기" : "펼치기"}
          </button>
        </div>
      </div>

      <div className="metrics-symmetric-grid">
        <CornerMetricsCard
          corner="Red"
          displayName={redDisplayName}
          metrics={redMetrics}
          showBreakdown={showBreakdown}
        />
        <CornerMetricsCard
          corner="Blue"
          displayName={blueDisplayName}
          metrics={blueMetrics}
          showBreakdown={showBreakdown}
        />
      </div>

      <div className="metrics-charts-stack">
        <HexRadarChart
          redMetrics={redMetrics}
          blueMetrics={blueMetrics}
          redDisplayName={redDisplayName}
          blueDisplayName={blueDisplayName}
          compact
        />
        <FactorBreakdownChart
          redMetrics={redMetrics}
          blueMetrics={blueMetrics}
          redDisplayName={redDisplayName}
          blueDisplayName={blueDisplayName}
        />
        <PunchComparisonChart
          redMetrics={redMetrics}
          blueMetrics={blueMetrics}
          redDisplayName={redDisplayName}
          blueDisplayName={blueDisplayName}
        />
        <RoundFactorTrendsChart
          rounds={rounds}
          roundMetrics={roundMetrics}
          redDisplayName={redDisplayName}
          blueDisplayName={blueDisplayName}
          layout="tabs"
        />
      </div>

      <p className="muted-text" style={{ margin: "0.75rem 0 0" }} data-testid="heatmap-scope-note">
        링 컨트롤 히트맵: {resolvedHeatmaps.scopeLabel}
      </p>
      <div className="metrics-visuals-grid">
        <HeatmapGrid
          grid={resolvedHeatmaps.red}
          color="red"
          title={`${redDisplayName} 링 컨트롤`}
        />
        <HeatmapGrid
          grid={resolvedHeatmaps.blue}
          color="blue"
          title={`${blueDisplayName} 링 컨트롤`}
        />
        <FatigueCurveChart rounds={rounds} roundMetrics={roundMetrics} />
      </div>
    </section>
  );
}

export const MetricsPanel = memo(MetricsPanelInner);

