import type {
  Corner,
  KeyEvent,
  PunchType,
  RoundCoachingNote,
  RoundMetrics,
  RoundSegment,
  TacticalMatchupPlan,
} from "../types/api";
import { aggregateCornerMetrics } from "./MetricsPanel";

const PUNCH_ORDER: readonly PunchType[] = ["Jab", "Cross", "Hook", "Uppercut", "Body"];

function getDominantPunch(metrics: RoundMetrics): { type: PunchType | null; count: number } {
  let best: PunchType | null = null;
  let bestCount = 0;
  for (const pt of PUNCH_ORDER) {
    const c = metrics.punch_breakdown[pt] ?? 0;
    if (c > bestCount) {
      bestCount = c;
      best = pt;
    }
  }
  return { type: best, count: bestCount };
}

function classifyStyle(metrics: RoundMetrics): string {
  const [closePct, , longPct] = metrics.range_dist_pct;
  const dom = getDominantPunch(metrics);
  const bodyRatio =
    metrics.punch_total > 0 ? (metrics.punch_breakdown.Body ?? 0) / metrics.punch_total : 0;
  const jabRatio =
    metrics.punch_total > 0 ? (metrics.punch_breakdown.Jab ?? 0) / metrics.punch_total : 0;

  if (metrics.punch_total >= 10 && bodyRatio >= 0.4) {
    return "근접 바디 압박형";
  }
  if (longPct >= 45 || (jabRatio >= 0.42 && metrics.center_control_pct >= 48)) {
    return "원거리 잽 아웃복서형";
  }
  if (metrics.slip_weave_count >= 4 && metrics.defense_score >= metrics.offense_score) {
    return "회피·카운터형";
  }
  if (closePct >= 40 || metrics.near_exchange_rate >= 55 || dom.type === "Hook") {
    return "인파이팅 교전형";
  }
  return "중거리 밸런스 복서형";
}

export function deriveTacticalPlan(
  corner: Corner,
  _displayName: string,
  opponentName: string,
  roundMetrics: RoundMetrics[],
  events: KeyEvent[],
): TacticalMatchupPlan | null {
  const self = aggregateCornerMetrics(roundMetrics, corner);
  if (!self) return null;
  const oppCorner: Corner = corner === "Red" ? "Blue" : "Red";
  const opp = aggregateCornerMetrics(roundMetrics, oppCorner);

  const cornerEvents = events.filter((e) => e.corner === corner);
  const guardDropRate =
    self.punch_total > 0
      ? Math.min(100, (self.guard_drop_count / self.punch_total) * 100)
      : self.guard_drop_count > 0
        ? 100
        : 0;

  const fighterStyle = classifyStyle(self);
  const [closePct, midPct, longPct] = self.range_dist_pct;

  let edge = `분당 ${self.punches_per_min.toFixed(1)}회 활동량과 중앙 점유율 ${self.center_control_pct.toFixed(1)}% 기반 운영이 강점입니다.`;
  let risk = `가드 드롭 ${self.guard_drop_count}회(드롭률 ${guardDropRate.toFixed(1)}%)와 평균 회수 ${Math.round(self.recoil_avg_ms)}ms 구간 관리가 필요합니다.`;

  if (opp) {
    const scoreDiff = self.total_score - opp.total_score;
    const ppmDiff = self.punches_per_min - opp.punches_per_min;
    const guardDiff = self.guard_keep_pct - opp.guard_keep_pct;
    const recoilAdv = opp.recoil_avg_ms - self.recoil_avg_ms;
    const centerDiff = self.center_control_pct - opp.center_control_pct;

    const edges: Array<{ weight: number; text: string }> = [];
    if (scoreDiff >= 0.5) {
      edges.push({
        weight: scoreDiff,
        text: `${opponentName} 대비 종합 점수 +${scoreDiff.toFixed(1)}점 우세`,
      });
    }
    if (ppmDiff >= 1) {
      edges.push({
        weight: ppmDiff * 1.2,
        text: `분당 공격량 +${ppmDiff.toFixed(1)}회 우세 (${self.punches_per_min.toFixed(1)} vs ${opp.punches_per_min.toFixed(1)})`,
      });
    }
    if (guardDiff >= 1.5) {
      edges.push({
        weight: guardDiff,
        text: `가드 유지율 +${guardDiff.toFixed(1)}%p 안정 (${self.guard_keep_pct.toFixed(1)}% vs ${opp.guard_keep_pct.toFixed(1)}%)`,
      });
    }
    if (recoilAdv >= 20) {
      edges.push({
        weight: recoilAdv / 10,
        text: `평균 회수 ${Math.round(recoilAdv)}ms 빠름`,
      });
    }
    if (centerDiff >= 2) {
      edges.push({
        weight: centerDiff,
        text: `링 중앙 점유율 +${centerDiff.toFixed(1)}%p 우위`,
      });
    }
    edges.sort((a, b) => b.weight - a.weight);

    const risks: Array<{ weight: number; text: string }> = [];
    if (guardDropRate >= 15) {
      risks.push({
        weight: guardDropRate,
        text: `펀치 직후 가드 드롭률 ${guardDropRate.toFixed(1)}% (${self.guard_drop_count}회)로 카운터 허용 위험`,
      });
    }
    if (-guardDiff >= 1.5) {
      risks.push({
        weight: -guardDiff,
        text: `${opponentName} 대비 가드 유지율 ${Math.abs(guardDiff).toFixed(1)}%p 열세`,
      });
    }
    if (-recoilAdv >= 20) {
      risks.push({
        weight: -recoilAdv / 10,
        text: `평균 회수가 상대보다 ${Math.round(Math.abs(recoilAdv))}ms 느려 반격 노출`,
      });
    }
    if (-ppmDiff >= 1) {
      risks.push({
        weight: -ppmDiff * 1.2,
        text: `분당 공격량이 상대보다 ${Math.abs(ppmDiff).toFixed(1)}회 부족`,
      });
    }
    if (-centerDiff >= 2) {
      risks.push({
        weight: -centerDiff,
        text: `링 중앙 점유율 ${Math.abs(centerDiff).toFixed(1)}%p 열세로 로프 압박 허용`,
      });
    }
    risks.sort((a, b) => b.weight - a.weight);

    edge = edges[0]?.text ?? `${opponentName} 선수와 전반적 지표가 대등한 접전 흐름입니다`;
    risk = risks[0]?.text ?? "교전 마무리 직후 가드 복귀 타이밍과 거리 유지가 핵심 변수입니다";
  }

  let rangePlan: string;
  if (closePct >= midPct && closePct >= longPct) {
    rangePlan = `근거리 비중이 ${Math.round(closePct)}%로 가장 높습니다. 2타 이하 짧은 연타 후 즉시 사이드 스텝으로 빠져나오세요.`;
  } else if (longPct >= midPct && longPct >= closePct) {
    rangePlan = `원거리 비중이 ${Math.round(longPct)}%로 높습니다. 잽과 스텝으로 주도권을 쥐고 진입 시 카운터로 대응하세요.`;
  } else {
    rangePlan = `중거리 비중이 ${Math.round(midPct)}% 중심입니다(근 ${Math.round(closePct)}% / 원 ${Math.round(longPct)}%). 잽으로 거리 확인 후 2~3타 연결 뒤 재설정하세요.`;
  }

  const hasGuardDrop = cornerEvents.some((e) => e.event_type === "guard_drop");
  const hasRecoilDelay = cornerEvents.some((e) => e.event_type === "recoil_delay");
  const hasCornerTrap = cornerEvents.some((e) => e.event_type === "corner_trapped");

  let priorityCue = "잽 2번으로 열고 짧은 연타 후 각도 이동!";
  if (hasGuardDrop || guardDropRate >= 15) {
    priorityCue = "펀치 칠 때 반대손 턱에 붙이고 팔꿈치 닫기!";
  } else if (self.recoil_avg_ms >= 260 || hasRecoilDelay) {
    priorityCue = "뻗은 속도보다 더 빠르게 직선으로 회수!";
  } else if (self.center_control_pct < 48 || hasCornerTrap) {
    priorityCue = "로프 근처에서 뒤로 빠지지 말고 옆으로 피벗!";
  } else if (self.fatigue_delta_pct !== null && self.fatigue_delta_pct <= -10) {
    priorityCue = "후반에는 큰 스윙 줄이고 잽 리듬과 호흡 유지!";
  }

  return {
    fighter_style_ko: fighterStyle,
    vs_opponent_edge_ko: edge,
    vs_opponent_risk_ko: risk,
    range_plan_ko: rangePlan,
    priority_cue_ko: priorityCue,
  };
}

export function deriveRoundNotes(
  corner: Corner,
  rounds: RoundSegment[],
  roundMetrics: RoundMetrics[],
): RoundCoachingNote[] {
  const oppCorner: Corner = corner === "Red" ? "Blue" : "Red";
  return rounds
    .map((round, idx) => {
      const m = roundMetrics.find((r) => r.round_id === round.id && r.corner === corner);
      if (!m) return null;
      const opp = roundMetrics.find((r) => r.round_id === round.id && r.corner === oppCorner);

      let focusTag = "균형";
      if (opp) {
        const diff = m.total_score - opp.total_score;
        focusTag = diff >= 1.5 ? "우세" : diff <= -1.5 ? "열세" : "접전";
      } else if (m.fatigue_delta_pct !== null && m.fatigue_delta_pct <= -10) {
        focusTag = "체력 주의";
      }

      const diffText = opp
        ? `상대 대비 ${(m.total_score - opp.total_score >= 0 ? "+" : "")}${(m.total_score - opp.total_score).toFixed(1)}점(${m.total_score.toFixed(1)} vs ${opp.total_score.toFixed(1)})`
        : `종합 ${m.total_score.toFixed(1)}점`;
      const fatigueText =
        m.fatigue_delta_pct !== null && m.fatigue_delta_pct <= -8
          ? ` · 체력 변화 ${m.fatigue_delta_pct.toFixed(1)}%`
          : "";

      let adjustment = "현재 공수 균형을 유지하며 교전 끝마다 측면 스텝 한 박자를 추가하세요.";
      if (m.guard_drop_count >= 5 || m.guard_keep_pct < 60) {
        adjustment = "교환 직후 반대손 가드 복귀를 1순위로 점검하고 턱을 당겨 안면 노출을 줄이세요.";
      } else if (m.recoil_avg_ms >= 300) {
        adjustment = "단발 강타보다 직선 잽 회수 속도를 올려 연타 후 카운터 틈을 줄이세요.";
      } else if (m.fatigue_delta_pct !== null && m.fatigue_delta_pct <= -10) {
        adjustment = "후반 페이스 저하가 보여 불필요한 공방을 줄이고 잽과 스텝으로 호흡을 안배하세요.";
      } else if (m.center_control_pct < 45) {
        adjustment = "로프에 몰리기 전 앞발 피벗으로 옆 공간을 열어 링 중앙으로 복귀하세요.";
      } else if (idx === 0) {
        adjustment = "초반 거리 탐색 리듬이 좋으므로 다음 라운드에 잽 뒤 바디·원투 변화를 섞으세요.";
      }

      return {
        round_label: `${round.round_number}R`,
        focus_tag: focusTag,
        summary_ko: `${diffText} · 분당 ${m.punches_per_min.toFixed(1)}회(총 ${m.punch_total}회), 가드 유지 ${m.guard_keep_pct.toFixed(1)}%(드롭 ${m.guard_drop_count}회), 평균 회수 ${Math.round(m.recoil_avg_ms)}ms${fatigueText}.`,
        adjustment_ko: adjustment,
      };
    })
    .filter((item): item is RoundCoachingNote => item !== null);
}
