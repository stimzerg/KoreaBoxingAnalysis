use std::collections::HashSet;

use boxing_domain::{
    CoachingReportV1, Corner, CornerCoachingReport, DrillPrescription, EvidencedPoint, KeyEvent,
    MissionOperator, MissionSpec, PunchType,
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
    jab_share_pct: f32,
    body_punches: u32,
}

fn round1(value: f32) -> f32 {
    if !value.is_finite() {
        return 0.0;
    }
    (value * 10.0).round() / 10.0
}

fn aggregate_metrics(req: &CornerCoachRequest) -> AggregatedMetrics {
    let n = req.metrics.len();
    if n == 0 {
        return AggregatedMetrics::default();
    }
    let nf = n as f32;
    let total_punches: u32 = req.metrics.iter().map(|m| m.punch_total).sum();
    let total_guard_drops: u32 = req.metrics.iter().map(|m| m.guard_drop_count).sum();
    let jab_punches: u32 = req
        .metrics
        .iter()
        .map(|m| m.punch_breakdown.get(&PunchType::Jab).copied().unwrap_or(0))
        .sum();
    let body_punches: u32 = req
        .metrics
        .iter()
        .map(|m| m.punch_breakdown.get(&PunchType::Body).copied().unwrap_or(0))
        .sum();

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

    let min_fatigue_delta = req
        .metrics
        .iter()
        .filter_map(|m| m.fatigue_delta_pct)
        .reduce(f32::min);

    AggregatedMetrics {
        round_count: n,
        total_punches,
        avg_ppm: req.metrics.iter().map(|m| m.punches_per_min).sum::<f32>() / nf,
        avg_guard_keep: req.metrics.iter().map(|m| m.guard_keep_pct).sum::<f32>() / nf,
        total_guard_drops,
        guard_drop_rate,
        avg_recoil_ms: req.metrics.iter().map(|m| m.recoil_avg_ms).sum::<f32>() / nf,
        avg_center_control: req.metrics.iter().map(|m| m.center_control_pct).sum::<f32>() / nf,
        avg_slip_weave: req.metrics.iter().map(|m| m.slip_weave_count as f32).sum::<f32>() / nf,
        avg_near_exchange: req.metrics.iter().map(|m| m.near_exchange_rate).sum::<f32>() / nf,
        min_fatigue_delta,
        jab_share_pct,
        body_punches,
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

fn unique_ids(events: &[&KeyEvent], fallback: &[&KeyEvent], limit: usize) -> Vec<String> {
    let source = if events.is_empty() { fallback } else { events };
    let mut seen = HashSet::new();
    let mut ids = Vec::new();
    for ev in source {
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
        let target = if baseline <= 1.0 && baseline > 0.0 {
            round1((baseline + 0.1).min(1.0))
        } else {
            round1((baseline + 8.0).min(100.0))
        };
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
    let defense_drill = if agg.total_guard_drops > 0 || agg.avg_guard_keep < 80.0 {
        DrillPrescription {
            category: "방어".to_string(),
            name_ko: "거울 앞 잽 회수 및 반대손 고정 드릴".to_string(),
            sets_rounds: "3라운드 × 2분".to_string(),
            focus_ko: "펀치를 뻗는 매 순간 반대손이 턱과 볼 옆에 붙어 있는지 점검하고 팔꿈치를 닫습니다.".to_string(),
        }
    } else {
        DrillPrescription {
            category: "방어".to_string(),
            name_ko: "슬립 후 짧은 반격 연계 쉐도우".to_string(),
            sets_rounds: "3라운드 × 2분".to_string(),
            focus_ko: "머리 위치를 수직과 대각선으로 옮기며 상체만 눕히지 않고 무릎 중심으로 회피합니다.".to_string(),
        }
    };

    let offense_drill = if agg.avg_recoil_ms >= 260.0 {
        DrillPrescription {
            category: "공격".to_string(),
            name_ko: "스냅 잽 직선 회수 미트 훈련".to_string(),
            sets_rounds: "3라운드 × 3분".to_string(),
            focus_ko: "타격 순간보다 손이 턱으로 돌아오는 속도에 집중해 회수 지연을 줄입니다.".to_string(),
        }
    } else {
        DrillPrescription {
            category: "공격".to_string(),
            name_ko: "투잽 스트레이트 바디 콤비네이션".to_string(),
            sets_rounds: "3라운드 × 3분".to_string(),
            focus_ko: "거리 탐색용 잽 뒤에 중심을 낮추는 바디 공격을 섞어 상대 가드를 흔듭니다.".to_string(),
        }
    };

    let footwork_drill = DrillPrescription {
        category: if agg.min_fatigue_delta.is_some_and(|d| d <= -10.0) {
            "체력".to_string()
        } else {
            "풋워크".to_string()
        },
        name_ko: "로프 탈출 측면 피벗 스텝 반복".to_string(),
        sets_rounds: "2라운드 × 2분".to_string(),
        focus_ko: "코너 압박을 가정해 뒤로 직선 후퇴하지 않고 앞발 축으로 각도를 빼며 중앙을 되찾습니다.".to_string(),
    };

    vec![defense_drill, offense_drill, footwork_drill]
}

fn build_corner_report(req: &CornerCoachRequest) -> CornerCoachingReport {
    let agg = aggregate_metrics(req);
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
            "{} 선수는 {} 상대 {}라운드 동안 펀치 총 {}회(분당 {:.1}회), 가드 유지율 {:.1}%, 평균 회수 {:.0}ms, 중앙 점유율 {:.1}%를 기록했습니다.{}{}",
            req.display_name,
            req.opponent_name,
            agg.round_count,
            agg.total_punches,
            agg.avg_ppm,
            agg.avg_guard_keep,
            agg.avg_recoil_ms,
            agg.avg_center_control,
            fatigue_note,
            missing_events_note
        )
    };

    let offense_review_ko = if agg.avg_recoil_ms >= 260.0 {
        format!(
            "분당 {:.1}회 공격 시도를 유지했지만 평균 회수 속도가 {:.0}ms로 다소 느려 연타 후 빈틈이 생겼습니다. 잽과 스트레이트 마무리 시 팔을 직선으로 빠르게 당겨야 합니다.",
            agg.avg_ppm, agg.avg_recoil_ms
        )
    } else {
        format!(
            "분당 {:.1}회 공격 리듬과 {:.0}ms 회수 속도는 무난한 편입니다. 잽 비중({:.0}%)을 발판으로 각도 변화와 짧은 콤비네이션 연결을 늘리면 효율이 더 높아집니다.",
            agg.avg_ppm, agg.avg_recoil_ms, agg.jab_share_pct
        )
    };

    let defense_review_ko = if agg.total_guard_drops > 0 {
        format!(
            "평균 가드 유지율은 {:.1}%이나 반대손 가드 드롭이 총 {}회(드롭률 {:.1}%) 감지되었습니다. 근접 교환 직후 턱 높이와 반대손 위치 복귀를 최우선으로 교정해야 합니다.",
            agg.avg_guard_keep, agg.total_guard_drops, agg.guard_drop_rate
        )
    } else {
        format!(
            "평균 가드 유지율 {:.1}%와 라운드당 슬립·위빙 {:.1}회로 기본 방어 틀은 안정적입니다. 중앙 점유율({:.1}%)을 높여 로프 근처 노출 시간을 줄여 보세요.",
            agg.avg_guard_keep, agg.avg_slip_weave, agg.avg_center_control
        )
    };

    // Note: boxing_domain::validate_report_refs rejects any EvidencedPoint with empty event_ids.
    // When corner_events is empty, omit strengths/weaknesses instead of fabricating invalid IDs.
    let (strengths, weaknesses) = if corner_events.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        let strength_ids = unique_ids(&strength_events, &corner_events, 3);
        let weakness_ids = unique_ids(&weakness_events, &corner_events, 3);

        let strength_title = if strength_events.iter().any(|e| e.event_type == "slip_weave") {
            "상대 공격에 맞춘 회피 반응"
        } else if strength_events.iter().any(|e| e.event_type == "combo") {
            "유효한 연타 연결 리듬"
        } else {
            "일정한 공격 시도와 기본 리듬"
        };

        let strength_detail = match strength_events.first() {
            Some(ev) if !ev.summary_hint.trim().is_empty() => format!(
                "대표 장면에서 '{}' 흐름이 확인되며 공수 전환이 비교적 매끄럽게 이어졌습니다.",
                ev.summary_hint.trim()
            ),
            _ => "집계된 핵심 장면에서 기본 거리 유지와 공격 시도가 꾸준히 이어졌습니다.".to_string(),
        };

        let strength_point = EvidencedPoint {
            title_ko: strength_title.to_string(),
            detail_ko: strength_detail,
            solution_ko: "장점이 나온 타이밍을 유지하되 공격 직후 측면 스텝 한 박자를 더해 상대 반격을 차단하세요.".to_string(),
            event_ids: strength_ids,
        };

        let weakness_title = if weakness_events.iter().any(|e| e.event_type == "guard_drop") {
            "펀치 직후 반대손 가드 드롭"
        } else if weakness_events.iter().any(|e| e.event_type == "recoil_delay") {
            "공격 마무리 이후 회수 지연"
        } else if weakness_events.iter().any(|e| e.event_type == "corner_trapped") {
            "코너 압박 구간의 탈출 지연"
        } else if weakness_events.iter().any(|e| e.event_type == "fatigue_drop") {
            "후반 라운드 체력 저하 및 속도 둔화"
        } else {
            "교전 직후 방어 복귀 집중도 점검"
        };

        let weakness_detail = match weakness_events.first() {
            Some(ev) if !ev.summary_hint.trim().is_empty() => format!(
                "대표 주의 구간에서 '{}' 패턴이 반복되어 상대의 카운터 허용 위험이 커졌습니다.",
                ev.summary_hint.trim()
            ),
            _ => "뚜렷한 경고 이벤트는 적지만 근접 교환 이후 가드 높이와 중심 유지를 계속 점검해야 합니다.".to_string(),
        };

        let weakness_solution = if weakness_events.iter().any(|e| e.event_type == "guard_drop") {
            "거울 훈련과 미트 연습에서 펀치를 뻗을 때마다 반대손을 볼에 고정하는 습관을 반복하세요."
        } else if weakness_events.iter().any(|e| e.event_type == "recoil_delay") {
            "강타보다 팔 회수 속도를 우선해 타격 후 즉시 기본 가드 위치로 복귀하세요."
        } else if weakness_events.iter().any(|e| e.event_type == "corner_trapped") {
            "등 뒤로 직선 후퇴하지 말고 앞발 피벗으로 옆 공간을 먼저 열며 링 중앙을 회복하세요."
        } else {
            "초반 페이스 과열을 피하고 2타 단타 위주로 호흡과 가드 높이를 끝까지 유지하세요."
        };

        let weakness_point = EvidencedPoint {
            title_ko: weakness_title.to_string(),
            detail_ko: weakness_detail,
            solution_ko: weakness_solution.to_string(),
            event_ids: weakness_ids,
        };

        (vec![strength_point], vec![weakness_point])
    };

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
