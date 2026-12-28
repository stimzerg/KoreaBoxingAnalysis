import type {
  Corner,
  PunchType,
  RoundMetrics,
  SessionRow,
} from "../types/api";

const PUNCH_ORDER: readonly PunchType[] = [
  "Jab",
  "Cross",
  "Hook",
  "Uppercut",
  "Body",
];

export interface AggregatedCornerSummary {
  corner: Corner;
  roundCount: number;
  total_score: number;
  offense_score: number;
  defense_score: number;
  guard_keep_pct: number;
  guard_drop_count: number;
  wrist_speed_avg_mps: number;
  wrist_speed_max_mps: number;
  punches_per_min: number;
  punch_total: number;
  recoil_avg_ms: number;
  center_control_pct: number;
  slip_weave_count: number;
  distance_moved_m: number;
  punch_breakdown: Record<PunchType, number>;
}

export type DeltaPolarity = "higher_is_better" | "lower_is_better" | "neutral";
export type DeltaTrend = "improved" | "regressed" | "unchanged" | "info";

export interface MetricDeltaRow {
  key:
    | "total_score"
    | "offense_score"
    | "defense_score"
    | "guard_keep_pct"
    | "guard_drop_count"
    | "wrist_speed_avg_mps"
    | "recoil_avg_ms"
    | "punches_per_min"
    | "center_control_pct"
    | "slip_weave_count"
    | "distance_moved_m";
  label: string;
  unit: string;
  beforeVal: number;
  afterVal: number;
  delta: number;
  polarity: DeltaPolarity;
  trend: DeltaTrend;
  formattedBefore: string;
  formattedAfter: string;
  formattedDelta: string;
}

function emptyPunchBreakdown(): Record<PunchType, number> {
  return {
    Jab: 0,
    Cross: 0,
    Hook: 0,
    Uppercut: 0,
    Body: 0,
  };
}

function safeAvg(values: number[]): number {
  const valid = values.filter((v) => Number.isFinite(v));
  if (valid.length === 0) return 0;
  return valid.reduce((sum, v) => sum + v, 0) / valid.length;
}

/**
 * Aggregates round metrics for a single corner (optionally filtered to one roundId).
 */
export function aggregateCornerMetrics(
  metrics: RoundMetrics[],
  corner: Corner,
  roundId?: string | null,
): AggregatedCornerSummary | null {
  const filtered = metrics.filter(
    (m) => m.corner === corner && (!roundId || m.round_id === roundId),
  );
  if (filtered.length === 0) return null;

  const breakdown = emptyPunchBreakdown();
  let punchTotal = 0;
  let guardDropTotal = 0;
  let slipWeaveTotal = 0;
  let distanceTotal = 0;
  let maxSpeed = 0;

  for (const m of filtered) {
    punchTotal += Number.isFinite(m.punch_total) ? m.punch_total : 0;
    guardDropTotal += Number.isFinite(m.guard_drop_count) ? m.guard_drop_count : 0;
    slipWeaveTotal += Number.isFinite(m.slip_weave_count) ? m.slip_weave_count : 0;
    distanceTotal += Number.isFinite(m.distance_moved_m) ? m.distance_moved_m : 0;
    if (Number.isFinite(m.wrist_speed_max_mps)) {
      maxSpeed = Math.max(maxSpeed, m.wrist_speed_max_mps);
    }
    for (const pt of PUNCH_ORDER) {
      const cnt = m.punch_breakdown?.[pt];
      if (typeof cnt === "number" && Number.isFinite(cnt)) {
        breakdown[pt] += cnt;
      }
    }
  }

  return {
    corner,
    roundCount: filtered.length,
    total_score: safeAvg(filtered.map((m) => m.total_score)),
    offense_score: safeAvg(filtered.map((m) => m.offense_score)),
    defense_score: safeAvg(filtered.map((m) => m.defense_score)),
    guard_keep_pct: safeAvg(filtered.map((m) => m.guard_keep_pct)),
    guard_drop_count: guardDropTotal / filtered.length,
    wrist_speed_avg_mps: safeAvg(filtered.map((m) => m.wrist_speed_avg_mps)),
    wrist_speed_max_mps: maxSpeed,
    punches_per_min: safeAvg(filtered.map((m) => m.punches_per_min)),
    punch_total: punchTotal,
    recoil_avg_ms: safeAvg(filtered.map((m) => m.recoil_avg_ms)),
    center_control_pct: safeAvg(filtered.map((m) => m.center_control_pct)),
    slip_weave_count: slipWeaveTotal / filtered.length,
    distance_moved_m: distanceTotal / filtered.length,
    punch_breakdown: breakdown,
  };
}

function classifyTrend(
  delta: number,
  polarity: DeltaPolarity,
  epsilon: number,
): DeltaTrend {
  if (polarity === "neutral") return "info";
  if (Math.abs(delta) <= epsilon) return "unchanged";
  if (polarity === "higher_is_better") {
    return delta > 0 ? "improved" : "regressed";
  }
  return delta < 0 ? "improved" : "regressed";
}

function formatNumber(val: number, decimals: number): string {
  if (!Number.isFinite(val)) return "-";
  return val.toFixed(decimals);
}

function formatDelta(delta: number, decimals: number, unit: string): string {
  if (!Number.isFinite(delta)) return "-";
  const eps = 0.5 * 10 ** -decimals;
  if (Math.abs(delta) < eps) {
    return `0${decimals > 0 ? `.${"0".repeat(decimals)}` : ""}${unit}`;
  }
  const sign = delta > 0 ? "+" : "";
  return `${sign}${delta.toFixed(decimals)}${unit}`;
}

export function buildComparisonDeltas(
  before: AggregatedCornerSummary,
  after: AggregatedCornerSummary,
): MetricDeltaRow[] {
  const specs: Array<{
    key: MetricDeltaRow["key"];
    label: string;
    unit: string;
    decimals: number;
    polarity: DeltaPolarity;
    epsilon: number;
    beforeVal: number;
    afterVal: number;
  }> = [
    {
      key: "total_score",
      label: "종합 점수",
      unit: "점",
      decimals: 1,
      polarity: "higher_is_better",
      epsilon: 0.05,
      beforeVal: before.total_score,
      afterVal: after.total_score,
    },
    {
      key: "offense_score",
      label: "공격 점수",
      unit: "점",
      decimals: 1,
      polarity: "higher_is_better",
      epsilon: 0.05,
      beforeVal: before.offense_score,
      afterVal: after.offense_score,
    },
    {
      key: "defense_score",
      label: "수비 점수",
      unit: "점",
      decimals: 1,
      polarity: "higher_is_better",
      epsilon: 0.05,
      beforeVal: before.defense_score,
      afterVal: after.defense_score,
    },
    {
      key: "guard_keep_pct",
      label: "가드 유지율",
      unit: "%",
      decimals: 1,
      polarity: "higher_is_better",
      epsilon: 0.05,
      beforeVal: before.guard_keep_pct,
      afterVal: after.guard_keep_pct,
    },
    {
      key: "guard_drop_count",
      label: "라운드당 가드 드롭",
      unit: "회",
      decimals: 1,
      polarity: "lower_is_better",
      epsilon: 0.05,
      beforeVal: before.guard_drop_count,
      afterVal: after.guard_drop_count,
    },
    {
      key: "wrist_speed_avg_mps",
      label: "평균 손목 속도",
      unit: "m/s",
      decimals: 2,
      polarity: "higher_is_better",
      epsilon: 0.005,
      beforeVal: before.wrist_speed_avg_mps,
      afterVal: after.wrist_speed_avg_mps,
    },
    {
      key: "recoil_avg_ms",
      label: "팔 회수 시간",
      unit: "ms",
      decimals: 0,
      polarity: "lower_is_better",
      epsilon: 0.5,
      beforeVal: before.recoil_avg_ms,
      afterVal: after.recoil_avg_ms,
    },
    {
      key: "punches_per_min",
      label: "분당 펀치 수",
      unit: "회/분",
      decimals: 1,
      polarity: "neutral",
      epsilon: 0.05,
      beforeVal: before.punches_per_min,
      afterVal: after.punches_per_min,
    },
    {
      key: "center_control_pct",
      label: "중앙 점유율",
      unit: "%",
      decimals: 1,
      polarity: "higher_is_better",
      epsilon: 0.05,
      beforeVal: before.center_control_pct,
      afterVal: after.center_control_pct,
    },
    {
      key: "slip_weave_count",
      label: "라운드당 회피(슬립·위빙)",
      unit: "회",
      decimals: 1,
      polarity: "higher_is_better",
      epsilon: 0.05,
      beforeVal: before.slip_weave_count,
      afterVal: after.slip_weave_count,
    },
    {
      key: "distance_moved_m",
      label: "라운드당 이동 거리",
      unit: "m",
      decimals: 1,
      polarity: "neutral",
      epsilon: 0.05,
      beforeVal: before.distance_moved_m,
      afterVal: after.distance_moved_m,
    },
  ];

  return specs.map((s) => {
    const delta = s.afterVal - s.beforeVal;
    const trend = classifyTrend(delta, s.polarity, s.epsilon);
    return {
      key: s.key,
      label: s.label,
      unit: s.unit,
      beforeVal: s.beforeVal,
      afterVal: s.afterVal,
      delta,
      polarity: s.polarity,
      trend,
      formattedBefore: `${formatNumber(s.beforeVal, s.decimals)}${s.unit}`,
      formattedAfter: `${formatNumber(s.afterVal, s.decimals)}${s.unit}`,
      formattedDelta: formatDelta(delta, s.decimals, s.unit),
    };
  });
}

function sortSessionsChronologically(sessions: SessionRow[]): SessionRow[] {
  return [...sessions].sort((a, b) => {
    const dateCmp = a.recorded_date.localeCompare(b.recorded_date);
    if (dateCmp !== 0) return dateCmp;
    return a.created_at.localeCompare(b.created_at);
  });
}

function sharesBoxer(a: SessionRow, b: SessionRow): boolean {
  const aProfiles = [a.red_profile_id, a.blue_profile_id].filter(Boolean);
  const bProfiles = [b.red_profile_id, b.blue_profile_id].filter(Boolean);
  if (aProfiles.some((id) => bProfiles.includes(id))) return true;
  const aNames = [a.red_display_name, a.blue_display_name];
  const bNames = [b.red_display_name, b.blue_display_name];
  return aNames.some(
    (name) => name !== "홍프로" && name !== "청프로" && bNames.includes(name),
  );
}

/**
 * Picks a sensible chronological Before/After default pair from available sessions.
 */
export function pickDefaultComparePair(
  sessions: SessionRow[],
  initialBeforeId?: string | null,
  initialAfterId?: string | null,
): { beforeId: string; afterId: string } {
  if (sessions.length === 0) return { beforeId: "", afterId: "" };
  const sorted = sortSessionsChronologically(sessions);
  const idSet = new Set(sorted.map((s) => s.id));

  const validBefore = initialBeforeId && idSet.has(initialBeforeId) ? initialBeforeId : "";
  const validAfter = initialAfterId && idSet.has(initialAfterId) ? initialAfterId : "";

  if (validBefore && validAfter) {
    return { beforeId: validBefore, afterId: validAfter };
  }

  if (validAfter) {
    const afterIdx = sorted.findIndex((s) => s.id === validAfter);
    const afterSess = sorted[afterIdx];
    const earlier = afterIdx > 0 ? sorted.slice(0, afterIdx) : [];
    const matchingEarlier = afterSess
      ? [...earlier].reverse().find((s) => sharesBoxer(s, afterSess))
      : undefined;
    const pickedBefore =
      matchingEarlier?.id ??
      earlier[earlier.length - 1]?.id ??
      sorted.find((s) => s.id !== validAfter)?.id ??
      validAfter;
    return { beforeId: pickedBefore, afterId: validAfter };
  }

  if (validBefore) {
    const beforeIdx = sorted.findIndex((s) => s.id === validBefore);
    const beforeSess = sorted[beforeIdx];
    const later = beforeIdx >= 0 ? sorted.slice(beforeIdx + 1) : [];
    const matchingLater = beforeSess
      ? later.find((s) => sharesBoxer(s, beforeSess))
      : undefined;
    const pickedAfter =
      matchingLater?.id ??
      later[later.length - 1]?.id ??
      sorted[sorted.length - 1]?.id ??
      validBefore;
    return { beforeId: validBefore, afterId: pickedAfter };
  }

  if (sorted.length === 1) {
    return { beforeId: sorted[0]!.id, afterId: sorted[0]!.id };
  }

  const latest = sorted[sorted.length - 1]!;
  const earlierList = sorted.slice(0, -1);
  const matchingPrev = [...earlierList].reverse().find((s) => sharesBoxer(s, latest));
  const prev = matchingPrev ?? earlierList[earlierList.length - 1]!;
  return { beforeId: prev.id, afterId: latest.id };
}
