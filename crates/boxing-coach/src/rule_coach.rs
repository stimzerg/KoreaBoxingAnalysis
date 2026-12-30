use std::collections::HashSet;

use boxing_domain::{
    CoachingReportV1, Corner, CornerCoachingReport, DrillPrescription, EvidencedPoint, KeyEvent,
    MissionOperator, MissionSpec, PunchType, RoundCoachingNote, RoundMetrics, TacticalMatchupPlan,
};

use crate::catalog::RoleModelCatalog;
use crate::provider::CornerCoachRequest;

pub struct DeterministicRuleCoach;

#[derive(Default)]
struct AggregatedMetrics {
    round_count: usize,
    total_punches: u32,
    avg_ppm: f32,
    avg_guard_keep: f32,
    total_guard_drops: u32,
    guard_drop_rate: f32,
    avg_recoil_ms: f32,
    avg_center_control: f32,
    avg_slip_weave: f32,
    avg_near_exchange: f32,
    min_fatigue_delta: Option<f32>,
    avg_total_score: f32,
    avg_offense_score: f32,
    avg_defense_score: f32,
    avg_speed: f32,
    max_speed: f32,
    speed_unit: String,
    range_dist_pct: [f32; 3],
    body_punches: u32,
    jab_share_pct: f32,
    distinct_punch_types: usize,
    dominant_punch: Option<PunchType>,
}

fn round1(value: f32) -> f32 {
    if !value.is_finite() {
        return 0.0;
    }
    (value * 10.0).round() / 10.0
}

fn punch_label_ko(pt: PunchType) -> &'static str {
    match pt {
        PunchType::Jab => "잽",
        PunchType::Cross => "크로스",
        PunchType::Hook => "훅",
        PunchType::Uppercut => "어퍼컷",
        PunchType::Body => "바디",
    }
}

fn aggregate_metrics_slice(metrics: &[RoundMetrics]) -> AggregatedMetrics {
    let n = metrics.len();
    if n == 0 {
        return AggregatedMetrics::default();
    }
    let nf = n as f32;
    let total_punches: u32 = metrics.iter().map(|m| m.punch_total).sum();
    let total_guard_drops: u32 = metrics.iter().map(|m| m.guard_drop_count).sum();

    let sum_punch = |pt: PunchType| -> u32 {
        metrics
            .iter()
            .map(|m| m.punch_breakdown.get(&pt).copied().unwrap_or(0))
            .sum()
    };
    let jab_punches = sum_punch(PunchType::Jab);
    let cross_punches = sum_punch(PunchType::Cross);
    let hook_punches = sum_punch(PunchType::Hook);
    let uppercut_punches = sum_punch(PunchType::Uppercut);
    let body_punches = sum_punch(PunchType::Body);

    let counts = [
        (PunchType::Jab, jab_punches),
        (PunchType::Cross, cross_punches),
        (PunchType::Hook, hook_punches),
        (PunchType::Uppercut, uppercut_punches),
        (PunchType::Body, body_punches),
    ];
    let distinct_punch_types = counts.iter().filter(|(_, c)| *c > 0).count();
    let dominant_punch = counts
        .iter()
        .filter(|(_, c)| *c > 0)
        .max_by_key(|(_, c)| *c)
        .map(|(pt, _)| *pt);

    let guard_drop_rate = if total_punches > 0 {
        (total_guard_drops as f32 / total_punches as f32 * 100.0).min(100.0)
    } else if total_guard_drops > 0 {
        100.0
    } else {
        0.0
    };
    let jab_share_pct = if total_punches > 0 {
        jab_punches as f32 / total_punches as f32 * 100.0
    } else {
        0.0
    };

    let min_fatigue_delta = metrics
        .iter()
        .filter_map(|m| m.fatigue_delta_pct)
        .reduce(f32::min);

    let max_speed = metrics
        .iter()
        .map(|m| m.wrist_speed_max_mps)
        .fold(0.0_f32, f32::max);
    let speed_unit = metrics
        .first()
        .map(|m| m.speed_unit.clone())
        .filter(|u| !u.trim().is_empty())
        .unwrap_or_else(|| "m/s".to_string());

    let range_dist_pct = [
        metrics.iter().map(|m| m.range_dist_pct[0]).sum::<f32>() / nf,
        metrics.iter().map(|m| m.range_dist_pct[1]).sum::<f32>() / nf,
        metrics.iter().map(|m| m.range_dist_pct[2]).sum::<f32>() / nf,
    ];

    AggregatedMetrics {
        round_count: n,
        total_punches,
        avg_ppm: metrics.iter().map(|m| m.punches_per_min).sum::<f32>() / nf,
        avg_guard_keep: metrics.iter().map(|m| m.guard_keep_pct).sum::<f32>() / nf,
        total_guard_drops,
        guard_drop_rate,
        avg_recoil_ms: metrics.iter().map(|m| m.recoil_avg_ms).sum::<f32>() / nf,
        avg_center_control: metrics.iter().map(|m| m.center_control_pct).sum::<f32>() / nf,
        avg_slip_weave: metrics.iter().map(|m| m.slip_weave_count as f32).sum::<f32>() / nf,
        avg_near_exchange: metrics.iter().map(|m| m.near_exchange_rate).sum::<f32>() / nf,
        min_fatigue_delta,
        avg_total_score: metrics.iter().map(|m| m.total_score).sum::<f32>() / nf,
        avg_offense_score: metrics.iter().map(|m| m.offense_score).sum::<f32>() / nf,
        avg_defense_score: metrics.iter().map(|m| m.defense_score).sum::<f32>() / nf,
        avg_speed: metrics.iter().map(|m| m.wrist_speed_avg_mps).sum::<f32>() / nf,
        max_speed,
        speed_unit,
        range_dist_pct,
        body_punches,
        jab_share_pct,
        distinct_punch_types,
        dominant_punch,
    }
}

fn is_weakness_event(ev: &KeyEvent) -> bool {
    matches!(ev.severity.as_str(), "high" | "medium" | "warn")
        || matches!(
            ev.event_type.as_str(),
            "guard_drop" | "recoil_delay" | "corner_trapped" | "fatigue_drop"
        )
}

fn is_strength_event(ev: &KeyEvent) -> bool {
    !is_weakness_event(ev)
        && (ev.severity == "strength"
            || matches!(
                ev.event_type.as_str(),
                "combo" | "slip_weave" | "near_exchange" | "punch"
            ))
}

fn unique_ids(events: &[&KeyEvent], limit: usize) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut ids = Vec::new();
    for ev in events {
        if seen.insert(ev.id.as_str()) {
            ids.push(ev.id.clone());
            if ids.len() >= limit {
                break;
            }
        }
    }
    ids
}

fn select_role_models(
    req: &CornerCoachRequest,
    agg: &AggregatedMetrics,
    corner_events: &[&KeyEvent],
) -> Vec<String> {
    if req.catalog_candidates.is_empty() {
        return Vec::new();
    }

    let mut tags: Vec<String> = Vec::new();
    if agg.total_guard_drops > 0
        || agg.avg_guard_keep < 80.0
        || corner_events.iter().any(|e| e.event_type == "guard_drop")
    {
        tags.push("guard_drop".to_string());
        tags.push("high_guard".to_string());
    }
    if agg.avg_recoil_ms >= 260.0 || corner_events.iter().any(|e| e.event_type == "recoil_delay") {
        tags.push("recoil_delay".to_string());
        tags.push("jab".to_string());
    }
    if agg.avg_slip_weave < 3.0 || corner_events.iter().any(|e| e.event_type == "slip_weave") {
        tags.push("slip_weave".to_string());
        tags.push("slip_counter".to_string());
    }
    if agg.avg_center_control < 48.0
        || corner_events
            .iter()
            .any(|e| e.event_type == "corner_trapped")
    {
        tags.push("corner_trapped".to_string());
        tags.push("pivot_angle".to_string());
        tags.push("ring_control".to_string());
    }
    if agg.body_punches > 0 {
        tags.push("body".to_string());
        tags.push("body_shot".to_string());
    }
    if agg.min_fatigue_delta.is_some_and(|d| d <= -10.0)
        || corner_events.iter().any(|e| e.event_type == "fatigue_drop")
    {
        tags.push("fatigue_drop".to_string());
        tags.push("outboxer_footwork".to_string());
    }
    if agg.jab_share_pct >= 40.0 {
        tags.push("jab_control".to_string());
    }

    let catalog = RoleModelCatalog::from_entries(req.catalog_candidates.clone());
    let matched = catalog.match_tags(&tags, 2);
    if !matched.is_empty() {
        return matched.into_iter().map(|entry| entry.id.clone()).collect();
    }

    req.catalog_candidates
        .iter()
        .take(2)
        .map(|entry| entry.id.clone())
        .collect()
}

fn classify_fighter_style(agg: &AggregatedMetrics) -> String {
    let [close_pct, _mid_pct, long_pct] = agg.range_dist_pct;
    if agg.total_punches >= 10 && agg.body_punches as f32 / agg.total_punches as f32 >= 0.4 {
        "근접 바디 압박형".to_string()
    } else if long_pct >= 45.0 || (agg.jab_share_pct >= 42.0 && agg.avg_center_control >= 48.0) {
        "원거리 잽 아웃복서형".to_string()
    } else if agg.avg_slip_weave >= 4.0 && agg.avg_defense_score >= agg.avg_offense_score {
        "회피·카운터형".to_string()
    } else if close_pct >= 40.0 || agg.avg_near_exchange >= 55.0 {
        "인파이팅 교전형".to_string()
    } else {
        "중거리 밸런스 복서형".to_string()
    }
}

fn build_tactical_plan(
    req: &CornerCoachRequest,
    self_agg: &AggregatedMetrics,
    opp_agg: &AggregatedMetrics,
    weakness_events: &[&KeyEvent],
) -> Option<TacticalMatchupPlan> {
    if self_agg.round_count == 0 {
        return None;
    }

    let fighter_style_ko = classify_fighter_style(self_agg);
    let [close_pct, mid_pct, long_pct] = self_agg.range_dist_pct;

    let (vs_opponent_edge_ko, vs_opponent_risk_ko) = if opp_agg.round_count > 0 {
        let mut edges: Vec<(f32, String)> = Vec::new();
        let score_diff = self_agg.avg_total_score - opp_agg.avg_total_score;
        if score_diff >= 0.5 {
            edges.push((
                score_diff,
                format!(
                    "{} 대비 종합 점수 +{score_diff:.1}점 우세",
                    req.opponent_name
                ),
            ));
        }
        let ppm_diff = self_agg.avg_ppm - opp_agg.avg_ppm;
        if ppm_diff >= 1.0 {
            edges.push((
                ppm_diff * 1.2,
                format!(
                    "분당 공격량 +{ppm_diff:.1}회 우세 ({:.1} vs {:.1})",
                    self_agg.avg_ppm, opp_agg.avg_ppm
                ),
            ));
        }
        let guard_diff = self_agg.avg_guard_keep - opp_agg.avg_guard_keep;
        if guard_diff >= 1.5 {
            edges.push((
                guard_diff,
                format!(
                    "가드 유지율 +{guard_diff:.1}%p 안정 ({:.1}% vs {:.1}%)",
                    self_agg.avg_guard_keep, opp_agg.avg_guard_keep
                ),
            ));
        }
        let recoil_adv = opp_agg.avg_recoil_ms - self_agg.avg_recoil_ms;
        if recoil_adv >= 20.0 {
            edges.push((
                recoil_adv / 10.0,
                format!(
                    "평균 회수 {recoil_adv:.0}ms 빠름 ({:.0}ms vs {:.0}ms)",
                    self_agg.avg_recoil_ms, opp_agg.avg_recoil_ms
                ),
            ));
        }
        let center_diff = self_agg.avg_center_control - opp_agg.avg_center_control;
        if center_diff >= 2.0 {
            edges.push((
                center_diff,
                format!(
                    "링 중앙 점유율 +{center_diff:.1}%p 우위 ({:.1}% vs {:.1}%)",
                    self_agg.avg_center_control, opp_agg.avg_center_control
                ),
            ));
        }
        edges.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut risks: Vec<(f32, String)> = Vec::new();
        if self_agg.guard_drop_rate >= 15.0 {
            risks.push((
                self_agg.guard_drop_rate,
                format!(
                    "펀치 직후 가드 드롭률 {:.1}% ({}회)로 카운터 허용 위험",
                    self_agg.guard_drop_rate, self_agg.total_guard_drops
                ),
            ));
        }
        if -guard_diff >= 1.5 {
            risks.push((
                -guard_diff,
                format!(
                    "{} 대비 가드 유지율 {:.1}%p 열세",
                    req.opponent_name,
                    guard_diff.abs()
                ),
            ));
        }
        if -recoil_adv >= 20.0 {
            risks.push((
                (-recoil_adv) / 10.0,
                format!(
                    "평균 회수가 상대보다 {:.0}ms 느려 반격 타이밍 노출",
                    recoil_adv.abs()
                ),
            ));
        }
        if -ppm_diff >= 1.0 {
            risks.push((
                (-ppm_diff) * 1.2,
                format!(
                    "분당 공격량이 상대보다 {:.1}회 적어 라운드 인상 손실 우려",
                    ppm_diff.abs()
                ),
            ));
        }
        if -center_diff >= 2.0 {
            risks.push((
                -center_diff,
                format!(
                    "링 중앙 점유율 {:.1}%p 열세로 로프 쪽 압박 허용",
                    center_diff.abs()
                ),
            ));
        }
        risks.sort_by(|a, b| b.0.total_cmp(&a.0));

        let edge_text = edges
            .first()
            .map(|(_, s)| s.clone())
            .unwrap_or_else(|| format!("{} 선수와 전반적 지표가 대등한 접전 흐름입니다", req.opponent_name));
        let risk_text = risks
            .first()
            .map(|(_, s)| s.clone())
            .unwrap_or_else(|| "교전 마무리 직후 가드 복귀 타이밍과 거리 유지가 핵심 변수입니다".to_string());
        (edge_text, risk_text)
    } else {
        (
            format!(
                "분당 {:.1}회 활동량과 중앙 점유율 {:.1}% 기반의 운영이 강점입니다",
                self_agg.avg_ppm, self_agg.avg_center_control
            ),
            format!(
                "가드 드롭 {}회(드롭률 {:.1}%)와 평균 회수 {:.0}ms 구간 관리가 필요합니다",
                self_agg.total_guard_drops, self_agg.guard_drop_rate, self_agg.avg_recoil_ms
            ),
        )
    };

    let range_plan_ko = if close_pct >= mid_pct && close_pct >= long_pct {
        format!(
            "근거리 비중이 {close_pct:.0}%로 가장 높습니다. 붙어 있을 때 2타 이하 짧은 연타 후 즉시 사이드 스텝으로 빠져나오거나 가드를 잠그세요."
        )
    } else if long_pct >= mid_pct && long_pct >= close_pct {
        format!(
            "원거리 비중이 {long_pct:.0}%로 높습니다. 잽과 스텝으로 주도권을 쥐고 상대가 들어올 때만 카운터로 받아치는 운영이 유리합니다."
        )
    } else {
        format!(
            "중거리 비중이 {mid_pct:.0}% 중심입니다(근 {close_pct:.0}% / 원 {long_pct:.0}%). 잽으로 거리 경계를 확인한 뒤 2~3타 연결 후 바로 원거리로 재설정하세요."
        )
    };

    let priority_cue_ko = if weakness_events.iter().any(|e| e.event_type == "guard_drop")
        || self_agg.guard_drop_rate >= 15.0
    {
        "펀치 칠 때 반대손 턱에 붙이고 팔꿈치 닫기!".to_string()
    } else if self_agg.avg_recoil_ms >= 260.0
        || weakness_events.iter().any(|e| e.event_type == "recoil_delay")
    {
        "뻗은 속도보다 더 빠르게 직선으로 회수!".to_string()
    } else if self_agg.avg_center_control < 48.0
        || weakness_events
            .iter()
            .any(|e| e.event_type == "corner_trapped")
    {
        "로프 근처에서 뒤로 빠지지 말고 옆으로 피벗!".to_string()
    } else if self_agg.min_fatigue_delta.is_some_and(|d| d <= -10.0) {
        "후반에는 큰 스윙 줄이고 잽 리듬과 호흡 유지!".to_string()
    } else {
        "잽 2번으로 열고 짧은 연타 후 각도 이동!".to_string()
    };

    Some(TacticalMatchupPlan {
        fighter_style_ko,
        vs_opponent_edge_ko,
        vs_opponent_risk_ko,
        range_plan_ko,
        priority_cue_ko,
    })
}

fn build_round_notes(req: &CornerCoachRequest) -> Vec<RoundCoachingNote> {
    if req.metrics.is_empty() {
        return Vec::new();
    }

    req.metrics
        .iter()
        .enumerate()
        .map(|(idx, m)| {
            let round_label = format!("{}R", idx + 1);
            let opp = req
                .opponent_metrics
                .iter()
                .find(|o| o.round_id == m.round_id)
                .or_else(|| req.opponent_metrics.get(idx));

            let focus_tag = if let Some(o) = opp {
                let diff = m.total_score - o.total_score;
                if diff >= 1.5 {
                    "우세"
                } else if diff <= -1.5 {
                    "열세"
                } else {
                    "접전"
                }
            } else if m.fatigue_delta_pct.is_some_and(|d| d <= -10.0) {
                "체력 주의"
            } else {
                "균형"
            };

            let diff_sentence = if let Some(o) = opp {
                let diff = m.total_score - o.total_score;
                format!(
                    "상대 대비 {:.1}점 차이({:.1} vs {:.1})",
                    diff, m.total_score, o.total_score
                )
            } else {
                format!("종합 {:.1}점", m.total_score)
            };

            let fatigue_text = match m.fatigue_delta_pct {
                Some(delta) if delta <= -8.0 => format!(" · 체력 변화 {delta:.1}%"),
                _ => String::new(),
            };

            let summary_ko = format!(
                "{diff_sentence} · 분당 {:.1}회(총 {}회), 가드 유지 {:.1}%(드롭 {}회), 평균 회수 {:.0}ms{fatigue_text}.",
                m.punches_per_min,
                m.punch_total,
                m.guard_keep_pct,
                m.guard_drop_count,
                m.recoil_avg_ms,
            );

            let adjustment_ko = if m.guard_drop_count >= 5 || m.guard_keep_pct < 60.0 {
                "교환 직후 반대손 가드 복귀를 1순위로 점검하고 턱을 당겨 안면 노출을 줄이세요."
            } else if m.recoil_avg_ms >= 300.0 {
                "단발 강타보다 직선 잽 회수 속도를 올려 연타 후 카운터 틈을 줄이세요."
            } else if m.fatigue_delta_pct.is_some_and(|d| d <= -10.0) {
                "후반 페이스 저하가 보여 불필요한 공방을 줄이고 잽과 스텝으로 호흡을 안배하세요."
            } else if m.center_control_pct < 45.0 {
                "로프에 몰리기 전 앞발 피벗으로 옆 공간을 열어 링 중앙으로 복귀하세요."
            } else if idx == 0 {
                "초반 거리 탐색 리듬이 좋으므로 다음 라운드에 잽 뒤 바디·원투 변화를 섞으세요."
            } else {
                "현재 공수 균형을 유지하며 교전 끝마다 측면 스텝 한 박자를 추가하세요."
            };

            RoundCoachingNote {
                round_label,
                focus_tag: focus_tag.to_string(),
                summary_ko,
                adjustment_ko: adjustment_ko.to_string(),
            }
        })
        .collect()
}

fn build_strength_points(strength_events: &[&KeyEvent]) -> Vec<EvidencedPoint> {
    if strength_events.is_empty() {
        return Vec::new();
    }

    let mut points = Vec::new();

    let slip_events: Vec<&KeyEvent> = strength_events
        .iter()
        .copied()
        .filter(|e| e.event_type == "slip_weave")
        .collect();
    if !slip_events.is_empty() {
        let detail = slip_events
            .first()
            .map(|ev| ev.summary_hint.trim())
            .filter(|s| !s.is_empty())
            .map(|hint| {
                format!(
                    "총 {}건의 회피 장면 중 대표 구간('{}')에서 머리 이동과 중심 유지가 좋았습니다.",
                    slip_events.len(),
                    hint
                )
            })
            .unwrap_or_else(|| {
                format!(
                    "총 {}건의 슬립·위빙 장면에서 공격선을 벗어나는 반응이 안정적이었습니다.",
                    slip_events.len()
                )
            });
        points.push(EvidencedPoint {
            title_ko: "상대 공격에 맞춘 회피 반응".to_string(),
            detail_ko: detail,
            solution_ko: "회피 직후 멈추지 말고 짧은 카운터나 측면 스텝으로 즉시 반격 흐름을 이으세요.".to_string(),
            event_ids: unique_ids(&slip_events, 3),
        });
    }

    let combo_events: Vec<&KeyEvent> = strength_events
        .iter()
        .copied()
        .filter(|e| e.event_type == "combo")
        .collect();
    if !combo_events.is_empty() {
        let detail = combo_events
            .first()
            .map(|ev| ev.summary_hint.trim())
            .filter(|s| !s.is_empty())
            .map(|hint| {
                format!(
                    "연타 연결 {}건 중 대표 장면('{}')처럼 후속 펀치 리듬이 매끄럽게 이어졌습니다.",
                    combo_events.len(),
                    hint
                )
            })
            .unwrap_or_else(|| {
                format!(
                    "총 {}건의 콤비네이션 구간에서 단발에 그치지 않고 연속 타격을 만들었습니다.",
                    combo_events.len()
                )
            });
        points.push(EvidencedPoint {
            title_ko: "유효한 연타 연결 리듬".to_string(),
            detail_ko: detail,
            solution_ko: "연타 마무리 타격 직후 반대손을 턱에 붙이며 1스텝 각도를 전환하세요.".to_string(),
            event_ids: unique_ids(&combo_events, 3),
        });
    }

    let rhythm_events: Vec<&KeyEvent> = strength_events
        .iter()
        .copied()
        .filter(|e| matches!(e.event_type.as_str(), "near_exchange" | "punch"))
        .collect();
    if !rhythm_events.is_empty() && points.len() < 3 {
        let detail = rhythm_events
            .first()
            .map(|ev| ev.summary_hint.trim())
            .filter(|s| !s.is_empty())
            .map(|hint| {
                format!(
                    "대표 장면('{}') 등 총 {}건에서 적극적인 공격 시도와 거리 리듬이 확인되었습니다.",
                    hint,
                    rhythm_events.len()
                )
            })
            .unwrap_or_else(|| {
                format!(
                    "총 {}건의 공격·근접 교전 장면에서 기본 주도권을 꾸준히 유지했습니다.",
                    rhythm_events.len()
                )
            });
        points.push(EvidencedPoint {
            title_ko: "일정한 공격 시도와 기본 리듬".to_string(),
            detail_ko: detail,
            solution_ko: "장점이 나온 템포를 유지하되 페인트와 레벨 변화를 섞어 단조로움을 피하세요.".to_string(),
            event_ids: unique_ids(&rhythm_events, 3),
        });
    }

    if points.is_empty() {
        let detail = strength_events
            .first()
            .map(|ev| ev.summary_hint.trim())
            .filter(|s| !s.is_empty())
            .map(|hint| format!("대표 장면에서 '{hint}' 흐름이 확인되며 공수 전환이 비교적 매끄러웠습니다."))
            .unwrap_or_else(|| "집계된 핵심 장면에서 기본 거리 유지와 공격 시도가 꾸준히 이어졌습니다.".to_string());
        points.push(EvidencedPoint {
            title_ko: "일정한 공격 시도와 기본 리듬".to_string(),
            detail_ko: detail,
            solution_ko: "장점이 나온 타이밍을 유지하되 공격 직후 측면 스텝 한 박자를 더해 상대 반격을 차단하세요.".to_string(),
            event_ids: unique_ids(strength_events, 3),
        });
    }

    points.truncate(3);
    points
}

fn build_weakness_points(
    weakness_events: &[&KeyEvent],
    agg: &AggregatedMetrics,
) -> Vec<EvidencedPoint> {
    if weakness_events.is_empty() {
        return Vec::new();
    }

    let mut categories: Vec<(usize, EvidencedPoint)> = Vec::new();

    let push_cat = |categories: &mut Vec<(usize, EvidencedPoint)>,
                    events: &[&KeyEvent],
                    title: &str,
                    detail: String,
                    solution: &str,
                    weight_bonus: usize| {
        if !events.is_empty() {
            categories.push((
                events.len() + weight_bonus,
                EvidencedPoint {
                    title_ko: title.to_string(),
                    detail_ko: detail,
                    solution_ko: solution.to_string(),
                    event_ids: unique_ids(events, 3),
                },
            ));
        }
    };

    let guard_drops: Vec<&KeyEvent> = weakness_events
        .iter()
        .copied()
        .filter(|e| e.event_type == "guard_drop")
        .collect();
    if !guard_drops.is_empty() {
        let hint = guard_drops
            .first()
            .map(|e| e.summary_hint.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("반대손 하강");
        push_cat(
            &mut categories,
            &guard_drops,
            "펀치 직후 반대손 가드 드롭",
            format!(
                "총 {}건(드롭률 {:.1}%)의 주의 구간에서 '{}' 패턴이 반복되어 카운터 허용 위험이 커졌습니다.",
                guard_drops.len(),
                agg.guard_drop_rate,
                hint
            ),
            "거울 훈련과 미트 연습에서 펀치를 뻗을 때마다 반대손을 볼과 턱 옆에 고정하는 습관을 반복하세요.",
            100,
        );
    }

    let recoil_delays: Vec<&KeyEvent> = weakness_events
        .iter()
        .copied()
        .filter(|e| e.event_type == "recoil_delay")
        .collect();
    if !recoil_delays.is_empty() {
        push_cat(
            &mut categories,
            &recoil_delays,
            "공격 마무리 이후 회수 지연",
            format!(
                "회수 지연 {}건이 감지되었고 평균 회수 시간은 {:.0}ms로 뻗은 뒤 빈틈이 길어졌습니다.",
                recoil_delays.len(),
                agg.avg_recoil_ms
            ),
            "강타보다 팔 회수 속도를 우선해 타격 후 최단 직선 경로로 즉시 기본 가드 위치로 복귀하세요.",
            60,
        );
    }

    let corner_traps: Vec<&KeyEvent> = weakness_events
        .iter()
        .copied()
        .filter(|e| e.event_type == "corner_trapped")
        .collect();
    if !corner_traps.is_empty() {
        push_cat(
            &mut categories,
            &corner_traps,
            "코너 압박 구간의 탈출 지연",
            format!(
                "코너·로프 몰림 {}건이 포착되었고 평균 링 중앙 점유율은 {:.1}%에 머물렀습니다.",
                corner_traps.len(),
                agg.avg_center_control
            ),
            "등 뒤로 직선 후퇴하지 말고 앞발 피벗으로 옆 공간을 먼저 열며 링 중앙을 회복하세요.",
            50,
        );
    }

    let fatigue_drops: Vec<&KeyEvent> = weakness_events
        .iter()
        .copied()
        .filter(|e| e.event_type == "fatigue_drop")
        .collect();
    if !fatigue_drops.is_empty() {
        let delta_text = agg
            .min_fatigue_delta
            .map(|d| format!("(최저 변화율 {d:.1}%)"))
            .unwrap_or_default();
        push_cat(
            &mut categories,
            &fatigue_drops,
            "후반 라운드 체력 저하 및 속도 둔화",
            format!(
                "체력 저하 신호 {}건{}이 확인되어 후반부 손목 속도와 방어 반응이 떨어졌습니다.",
                fatigue_drops.len(),
                delta_text
            ),
            "초반 페이스 과열을 피하고 2타 단타 위주로 호흡과 가드 높이를 끝까지 유지하세요.",
            40,
        );
    }

    let other_weak: Vec<&KeyEvent> = weakness_events
        .iter()
        .copied()
        .filter(|e| {
            !matches!(
                e.event_type.as_str(),
                "guard_drop" | "recoil_delay" | "corner_trapped" | "fatigue_drop"
            )
        })
        .collect();
    if !other_weak.is_empty() {
        let detail = other_weak
            .first()
            .map(|ev| ev.summary_hint.trim())
            .filter(|s| !s.is_empty())
            .map(|hint| {
                format!(
                    "대표 주의 구간('{}') 등 {}건에서 방어 복귀 및 노출 관리가 필요했습니다.",
                    hint,
                    other_weak.len()
                )
            })
            .unwrap_or_else(|| {
                format!(
                    "주의 구간 {}건에서 근접 교환 직후 가드 높이와 중심 유지를 점검해야 합니다.",
                    other_weak.len()
                )
            });
        push_cat(
            &mut categories,
            &other_weak,
            "교전 직후 방어 복귀 집중도 점검",
            detail,
            "교전 마무리마다 턱을 당기고 시선을 유지하며 1스텝 안전 거리를 확보하세요.",
            0,
        );
    }

    categories.sort_by_key(|a| std::cmp::Reverse(a.0));
    categories.into_iter().take(3).map(|(_, pt)| pt).collect()
}

fn build_missions(agg: &AggregatedMetrics) -> Vec<MissionSpec> {
    let defense_mission = if agg.total_guard_drops > 0 && agg.guard_drop_rate >= 5.0 {
        let baseline = round1(agg.guard_drop_rate);
        let target = round1((baseline * 0.7).min((baseline - 1.0).max(0.0)));
        MissionSpec {
            title_ko: "펀치 직후 반대손 가드 드롭률 줄이기".to_string(),
            metric_key: "guard_drop_rate".to_string(),
            operator: MissionOperator::Lte,
            target_value: target,
            baseline_value: baseline,
        }
    } else {
        let baseline = round1(agg.avg_guard_keep);
        let target = if baseline >= 95.0 {
            round1((baseline + 1.0).min(100.0))
        } else {
            round1((baseline + 6.0).clamp(75.0, 95.0))
        };
        MissionSpec {
            title_ko: "라운드 평균 가드 유지율 끌어올리기".to_string(),
            metric_key: "guard_keep_pct".to_string(),
            operator: MissionOperator::Gte,
            target_value: target,
            baseline_value: baseline,
        }
    };

    let offense_mission = if agg.avg_recoil_ms >= 260.0 {
        let baseline = round1(agg.avg_recoil_ms);
        let target = round1((baseline * 0.85).max(160.0));
        MissionSpec {
            title_ko: "펀치 평균 회수 시간 단축하기".to_string(),
            metric_key: "recoil_avg_ms".to_string(),
            operator: MissionOperator::Lte,
            target_value: target,
            baseline_value: baseline,
        }
    } else {
        let baseline = round1(agg.avg_ppm);
        let target = if baseline > 0.0 {
            round1((baseline * 1.15).max(baseline + 1.5))
        } else {
            10.0
        };
        MissionSpec {
            title_ko: "분당 유효 공격 시도 횟수 늘리기".to_string(),
            metric_key: "punches_per_min".to_string(),
            operator: MissionOperator::Gte,
            target_value: target,
            baseline_value: baseline,
        }
    };

    let control_mission = if agg.avg_center_control < 50.0 {
        let baseline = round1(agg.avg_center_control);
        let target = round1((baseline + 8.0).clamp(45.0, 68.0));
        MissionSpec {
            title_ko: "링 중앙 점유율 회복하기".to_string(),
            metric_key: "center_control_pct".to_string(),
            operator: MissionOperator::Gte,
            target_value: target,
            baseline_value: baseline,
        }
    } else if agg.avg_slip_weave < 4.0 {
        let baseline = round1(agg.avg_slip_weave);
        let target = round1((baseline + 2.0).max(3.0));
        MissionSpec {
            title_ko: "라운드당 슬립과 위빙 회피 늘리기".to_string(),
            metric_key: "slip_weave_count".to_string(),
            operator: MissionOperator::Gte,
            target_value: target,
            baseline_value: baseline,
        }
    } else {
        let baseline = round1(agg.avg_near_exchange);
        let target = round1((baseline + 8.0).min(100.0));
        MissionSpec {
            title_ko: "근접 교전 유효 교환 비율 높이기".to_string(),
            metric_key: "near_exchange_rate".to_string(),
            operator: MissionOperator::Gte,
            target_value: target,
            baseline_value: baseline,
        }
    };

    vec![defense_mission, offense_mission, control_mission]
}

fn build_drills(agg: &AggregatedMetrics) -> Vec<DrillPrescription> {
    let mut drills = Vec::new();

    if agg.total_guard_drops > 0 || agg.avg_guard_keep < 80.0 {
        drills.push(DrillPrescription {
            category: "방어".to_string(),
            name_ko: "거울 앞 잽 회수 및 반대손 고정 드릴".to_string(),
            sets_rounds: "3라운드 × 2분".to_string(),
            focus_ko: "펀치를 뻗는 매 순간 반대손이 턱과 볼 옆에 붙어 있는지 점검하고 팔꿈치를 닫습니다.".to_string(),
        });
    } else {
        drills.push(DrillPrescription {
            category: "방어".to_string(),
            name_ko: "슬립 후 짧은 반격 연계 쉐도우".to_string(),
            sets_rounds: "3라운드 × 2분".to_string(),
            focus_ko: "머리 위치를 수직과 대각선으로 옮기며 상체만 눕히지 않고 무릎 중심으로 회피합니다.".to_string(),
        });
    }

    if agg.avg_recoil_ms >= 260.0 {
        drills.push(DrillPrescription {
            category: "공격".to_string(),
            name_ko: "스냅 잽 직선 회수 미트 훈련".to_string(),
            sets_rounds: "3라운드 × 3분".to_string(),
            focus_ko: "타격 순간보다 손이 턱으로 돌아오는 속도에 집중해 회수 지연을 줄입니다.".to_string(),
        });
    } else {
        drills.push(DrillPrescription {
            category: "공격".to_string(),
            name_ko: "투잽 스트레이트 바디 콤비네이션".to_string(),
            sets_rounds: "3라운드 × 3분".to_string(),
            focus_ko: "거리 탐색용 잽 뒤에 중심을 낮추는 바디 공격을 섞어 상대 가드를 흔듭니다.".to_string(),
        });
    }

    if agg.total_punches >= 10 && agg.jab_share_pct < 15.0 {
        drills.push(DrillPrescription {
            category: "다양성".to_string(),
            name_ko: "더블 잽 셋업 & 상하단 전환 드릴".to_string(),
            sets_rounds: "2라운드 × 3분".to_string(),
            focus_ko: "단일 패턴 의존을 줄이기 위해 잽 2회로 시야를 가린 뒤 크로스·훅·바디로 다양하게 연결합니다.".to_string(),
        });
    } else if agg.avg_slip_weave < 3.0 {
        drills.push(DrillPrescription {
            category: "회피".to_string(),
            name_ko: "더블엔드 백·슬립 리듬 훈련".to_string(),
            sets_rounds: "2라운드 × 2분".to_string(),
            focus_ko: "펀치 직후 같은 자리에 서 있지 않도록 좌우 슬립과 위빙을 자동화합니다.".to_string(),
        });
    }

    drills.push(DrillPrescription {
        category: if agg.min_fatigue_delta.is_some_and(|d| d <= -10.0) {
            "체력".to_string()
        } else {
            "풋워크".to_string()
        },
        name_ko: "로프 탈출 측면 피벗 스텝 반복".to_string(),
        sets_rounds: "2라운드 × 2분".to_string(),
        focus_ko: "코너 압박을 가정해 뒤로 직선 후퇴하지 않고 앞발 축으로 각도를 빼며 중앙을 되찾습니다.".to_string(),
    });

    drills.truncate(4);
    drills
}

fn build_corner_report(req: &CornerCoachRequest) -> CornerCoachingReport {
    let agg = aggregate_metrics_slice(&req.metrics);
    let opp_agg = aggregate_metrics_slice(&req.opponent_metrics);

    let corner_events: Vec<&KeyEvent> = req
        .events
        .iter()
        .filter(|e| e.corner == req.corner)
        .collect();
    let strength_events: Vec<&KeyEvent> = corner_events
        .iter()
        .copied()
        .filter(|e| is_strength_event(e))
        .collect();
    let weakness_events: Vec<&KeyEvent> = corner_events
        .iter()
        .copied()
        .filter(|e| is_weakness_event(e))
        .collect();

    let fatigue_note = match agg.min_fatigue_delta {
        Some(delta) if delta <= -10.0 => {
            format!(" 후반 구간에서 체력 저하(변화율 {delta:.1}%)가 뚜렷해 페이스를 조절할 필요가 있습니다.")
        }
        _ => String::new(),
    };

    let opp_note = if agg.round_count > 0 && opp_agg.round_count > 0 {
        let diff = agg.avg_total_score - opp_agg.avg_total_score;
        let verdict = if diff >= 1.5 {
            "우세"
        } else if diff <= -1.5 {
            "열세"
        } else {
            "박빙"
        };
        format!(
            " {} 대비 평균 점수 {diff:+.1}점({verdict}) 흐름입니다.",
            req.opponent_name
        )
    } else {
        String::new()
    };

    let missing_events_note = if corner_events.is_empty() {
        " 현재 코너에 연결된 핵심 이벤트 타임스탬프가 없어 영상 시점 기반 강점 및 약점 항목은 생략했습니다."
    } else {
        ""
    };

    let summary_ko = if agg.round_count == 0 {
        format!(
            "{} 선수의 {} 상대 스파링 라운드 지표가 아직 집계되지 않았습니다. 기본 훈련 드릴과 다음 측정 미션만 우선 제안합니다.{}",
            req.display_name, req.opponent_name, missing_events_note
        )
    } else {
        format!(
            "{} 선수는 {} 상대 {}라운드 동안 펀치 총 {}회(분당 {:.1}회), 가드 유지율 {:.1}%, 평균 회수 {:.0}ms, 중앙 점유율 {:.1}%를 기록했습니다.{}{}{}",
            req.display_name,
            req.opponent_name,
            agg.round_count,
            agg.total_punches,
            agg.avg_ppm,
            agg.avg_guard_keep,
            agg.avg_recoil_ms,
            agg.avg_center_control,
            opp_note,
            fatigue_note,
            missing_events_note
        )
    };

    let offense_review_ko = if agg.round_count == 0 {
        "분석된 라운드 데이터가 아직 없어 공격 요약을 산정할 수 없습니다.".to_string()
    } else {
        let dom_note = agg
            .dominant_punch
            .map(|pt| {
                format!(
                    " 주력 펀치는 '{}'이며 사용 유형은 {}종입니다.",
                    punch_label_ko(pt),
                    agg.distinct_punch_types
                )
            })
            .unwrap_or_default();
        let diversity_note = if agg.total_punches >= 10 && agg.jab_share_pct < 15.0 {
            " 잽 비중이 낮아 셋업과 거리 탐색용 잽 비중을 늘릴 필요가 있습니다."
        } else {
            ""
        };
        if agg.avg_recoil_ms >= 260.0 {
            format!(
                "분당 {:.1}회 공격 시도를 유지했지만 평균 회수 속도가 {:.0}ms로 다소 느려 연타 후 빈틈이 생겼습니다.{dom_note} 평균 손목 속도는 {:.1}{}(최고 {:.1})입니다.{diversity_note}",
                agg.avg_ppm, agg.avg_recoil_ms, agg.avg_speed, agg.speed_unit, agg.max_speed
            )
        } else {
            format!(
                "분당 {:.1}회 공격 리듬과 {:.0}ms 회수 속도는 무난한 편입니다. 잽 비중({:.0}%)을 발판으로 각도 변화와 짧은 콤비네이션 연결을 늘리면 효율이 더 높아집니다.{dom_note}",
                agg.avg_ppm, agg.avg_recoil_ms, agg.jab_share_pct
            )
        }
    };

    let defense_review_ko = if agg.round_count == 0 {
        "분석된 라운드 데이터가 아직 없어 방어 요약을 산정할 수 없습니다.".to_string()
    } else if agg.total_guard_drops > 0 {
        format!(
            "평균 가드 유지율은 {:.1}%이나 반대손 가드 드롭이 총 {}회(드롭률 {:.1}%) 감지되었습니다. 라운드당 슬립·위빙 {:.1}회, 중앙 점유율 {:.1}%를 감안하면 근접 교환 직후 턱 높이와 반대손 위치 복귀를 최우선으로 교정해야 합니다.",
            agg.avg_guard_keep, agg.total_guard_drops, agg.guard_drop_rate, agg.avg_slip_weave, agg.avg_center_control
        )
    } else {
        format!(
            "평균 가드 유지율 {:.1}%와 라운드당 슬립·위빙 {:.1}회로 기본 방어 틀은 안정적입니다. 중앙 점유율({:.1}%)을 높여 로프 근처 노출 시간을 줄여 보세요.",
            agg.avg_guard_keep, agg.avg_slip_weave, agg.avg_center_control
        )
    };

    let strengths = build_strength_points(&strength_events);
    let weaknesses = build_weakness_points(&weakness_events, &agg);
    let tactical_plan = build_tactical_plan(req, &agg, &opp_agg, &weakness_events);
    let round_notes = build_round_notes(req);

    CornerCoachingReport {
        corner: req.corner,
        summary_ko,
        offense_review_ko,
        defense_review_ko,
        strengths,
        weaknesses,
        drills: build_drills(&agg),
        missions: build_missions(&agg),
        role_model_ids: select_role_models(req, &agg, &corner_events),
        tactical_plan,
        round_notes,
    }
}

impl DeterministicRuleCoach {
    pub fn generate_report(
        &self,
        red_req: &CornerCoachRequest,
        blue_req: &CornerCoachRequest,
    ) -> CoachingReportV1 {
        let mut red = build_corner_report(red_req);
        red.corner = Corner::Red;
        let mut blue = build_corner_report(blue_req);
        blue.corner = Corner::Blue;

        CoachingReportV1 {
            schema_version: 1,
            red,
            blue,
        }
    }
}
