use boxing_domain::{Corner, KeyEvent, RoundMetrics};
use serde::Serialize;

use crate::provider::CornerCoachRequest;

pub const BOXING_GLOSSARY_KO: &[(&str, &str)] = &[
    ("jab", "잽"),
    ("cross", "스트레이트"),
    ("hook", "훅"),
    ("uppercut", "어퍼컷"),
    ("guard_drop", "반대손 가드 드롭"),
    ("recoil_delay", "회수 지연"),
    ("slip", "슬립"),
    ("weaving", "위빙"),
    ("ring_control", "링 컨트롤"),
    ("fatigue_drop", "체력 저하"),
];

const MAX_PROMPT_EVENTS: usize = 30;

#[derive(Serialize)]
struct CompactEvent<'a> {
    id: &'a str,
    round_id: &'a str,
    corner: Corner,
    event_type: &'a str,
    start_ms: u64,
    end_ms: u64,
    peak_ms: u64,
    metric_value: f32,
    severity: &'a str,
    summary_hint: &'a str,
}

#[derive(Serialize)]
struct CompactCatalogCandidate<'a> {
    id: &'a str,
    boxer_name: &'a str,
    style_tags: &'a [String],
    skill_tags: &'a [String],
    coaching_focus_ko: &'a str,
}

#[derive(Serialize)]
struct CompactTelemetry<'a> {
    target_corner: Corner,
    display_name: &'a str,
    opponent_name: &'a str,
    attached_keyframes: usize,
    metrics: &'a [RoundMetrics],
    opponent_metrics: &'a [RoundMetrics],
    events: Vec<CompactEvent<'a>>,
    catalog_candidates: Vec<CompactCatalogCandidate<'a>>,
}

fn event_priority(ev: &KeyEvent) -> u8 {
    match ev.severity.as_str() {
        "high" | "warn" => 0,
        "medium" => 1,
        "strength" => 2,
        _ if matches!(
            ev.event_type.as_str(),
            "combo" | "slip_weave" | "near_exchange"
        ) =>
        {
            2
        }
        _ => 3,
    }
}

fn select_prompt_events(events: &[KeyEvent], target_corner: Corner) -> Vec<CompactEvent<'_>> {
    let mut indexed: Vec<(usize, &KeyEvent)> = events.iter().enumerate().collect();
    if indexed.len() > MAX_PROMPT_EVENTS {
        indexed.sort_by_key(|(idx, ev)| {
            let corner_rank = u8::from(ev.corner != target_corner);
            (corner_rank, event_priority(ev), ev.start_ms, *idx)
        });
        indexed.truncate(MAX_PROMPT_EVENTS);
        indexed.sort_by_key(|(idx, ev)| (ev.start_ms, *idx));
    }
    indexed
        .into_iter()
        .map(|(_, ev)| CompactEvent {
            id: &ev.id,
            round_id: &ev.round_id,
            corner: ev.corner,
            event_type: &ev.event_type,
            start_ms: ev.start_ms,
            end_ms: ev.end_ms,
            peak_ms: ev.peak_ms,
            metric_value: ev.metric_value,
            severity: &ev.severity,
            summary_hint: &ev.summary_hint,
        })
        .collect()
}

fn format_glossary() -> String {
    BOXING_GLOSSARY_KO
        .iter()
        .map(|(en, ko)| format!("- {en}→{ko}"))
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn build_corner_prompt(req: &CornerCoachRequest) -> (String, String) {
    let corner_name = match req.corner {
        Corner::Red => "Red",
        Corner::Blue => "Blue",
    };

    let vision_note_en = if req.keyframe_jpegs.is_empty() {
        "No keyframe images are attached; base all observations strictly on the telemetry JSON."
            .to_string()
    } else {
        format!(
            "{} annotated keyframe JPEG image(s) are attached; cross-check chin height, shoulder opening, stance width, and guard gap visually against the telemetry JSON.",
            req.keyframe_jpegs.len()
        )
    };

    let vision_note_ko = if req.keyframe_jpegs.is_empty() {
        "첨부된 키프레임 이미지는 없으므로 제공된 정량 텔레메트리 JSON만 근거로 분석하세요."
            .to_string()
    } else {
        format!(
            "스켈레톤 오버레이 키프레임 JPEG {}장이 함께 제공되므로 턱 들림, 어깨 열림, 발 폭, 가드 간격을 시각적으로 점검해 반영하세요.",
            req.keyframe_jpegs.len()
        )
    };

    let system = if req.use_english_glossary {
        format!(
            "You are an expert Korean boxing coach analyzing ONLY the {corner_name} corner ({display}).\n\
Use this exact Korean boxing glossary for all Korean output fields:\n{glossary}\n\n\
Output rules:\n\
1. Output ONLY valid JSON matching the CornerCoachingReport schema (no markdown fences, no prose outside JSON).\n\
2. Use exact PascalCase enum values: corner must be \"Red\" or \"Blue\" (here \"{corner_name}\"); mission operator must be \"Lte\" or \"Gte\".\n\
3. Write every *_ko field (summary_ko, offense_review_ko, defense_review_ko, strengths/weaknesses title_ko/detail_ko/solution_ko, drills name_ko/focus_ko, missions title_ko) in natural Korean (Hangul ratio >= 0.40).\n\
4. Provide non-empty strengths, weaknesses, drills, and 3 measurable missions using valid metric_key values: \"guard_drop_rate\", \"recoil_avg_ms\", \"center_control_pct\", \"punches_per_min\", \"guard_keep_pct\", \"slip_weave_count\", \"near_exchange_rate\".\n\
5. Every EvidencedPoint.event_ids must be non-empty and contain ONLY IDs copied verbatim from telemetry.events.\n\
6. role_model_ids must contain ONLY IDs copied verbatim from telemetry.catalog_candidates. NEVER invent or emit URLs.\n\
7. {vision_note_en}\n\
Schema keys: corner, summary_ko, offense_review_ko, defense_review_ko, strengths[{{title_ko, detail_ko, solution_ko, event_ids}}], weaknesses[{{title_ko, detail_ko, solution_ko, event_ids}}], drills[{{category, name_ko, sets_rounds, focus_ko}}], missions[{{title_ko, metric_key, operator, target_value, baseline_value}}], role_model_ids.",
            display = req.display_name,
            glossary = format_glossary(),
        )
    } else {
        format!(
            "당신은 전문 복싱 코치이며 오직 {corner_name} 코너({display}) 선수만 집중 분석합니다.\n\
출력 규칙:\n\
1. CornerCoachingReport 스키마에 정확히 맞는 순수 JSON 객체만 출력하세요(마크다운 코드블록 및 부연 설명 금지).\n\
2. 열거형은 반드시 PascalCase 영문 그대로 사용하세요: corner는 \"Red\" 또는 \"Blue\"(이번 요청은 \"{corner_name}\"), operator는 \"Lte\" 또는 \"Gte\".\n\
3. 모든 *_ko 텍스트 필드는 자연스러운 한국어로 작성하세요(한글 비율 40% 이상).\n\
4. strengths, weaknesses, drills, missions(3개)를 빠짐없이 채우고 metric_key는 \"guard_drop_rate\", \"recoil_avg_ms\", \"center_control_pct\", \"punches_per_min\", \"guard_keep_pct\", \"slip_weave_count\", \"near_exchange_rate\" 중 하나만 사용하세요.\n\
5. 모든 강점/약점의 event_ids는 비어 있을 수 없으며 반드시 입력 telemetry.events에 존재하는 id만 그대로 인용하세요.\n\
6. role_model_ids는 반드시 입력 telemetry.catalog_candidates에 존재하는 id만 선택하고, 임의의 URL이나 유튜브 주소를 절대 작성하지 마세요.\n\
7. {vision_note_ko}\n\
필수 키: corner, summary_ko, offense_review_ko, defense_review_ko, strengths[{{title_ko, detail_ko, solution_ko, event_ids}}], weaknesses[{{title_ko, detail_ko, solution_ko, event_ids}}], drills[{{category, name_ko, sets_rounds, focus_ko}}], missions[{{title_ko, metric_key, operator, target_value, baseline_value}}], role_model_ids.",
            display = req.display_name,
        )
    };

    let telemetry = CompactTelemetry {
        target_corner: req.corner,
        display_name: &req.display_name,
        opponent_name: &req.opponent_name,
        attached_keyframes: req.keyframe_jpegs.len(),
        metrics: &req.metrics,
        opponent_metrics: &req.opponent_metrics,
        events: select_prompt_events(&req.events, req.corner),
        catalog_candidates: req
            .catalog_candidates
            .iter()
            .map(|c| CompactCatalogCandidate {
                id: &c.id,
                boxer_name: &c.boxer_name,
                style_tags: &c.style_tags,
                skill_tags: &c.skill_tags,
                coaching_focus_ko: &c.coaching_focus_ko,
            })
            .collect(),
    };

    let telemetry_json = serde_json::to_string(&telemetry).unwrap_or_else(|_| "{}".to_string());
    let user = if req.use_english_glossary {
        format!(
            "Analyze {corner_name} corner ({display}) vs {opponent} using the compact telemetry JSON below and respond with ONLY the CornerCoachingReport JSON object:\n{telemetry_json}",
            display = req.display_name,
            opponent = req.opponent_name,
        )
    } else {
        format!(
            "아래 압축 텔레메트리 JSON을 바탕으로 {corner_name} 코너({display}, 상대: {opponent})의 코칭 리포트를 CornerCoachingReport JSON 객체로만 출력하세요:\n{telemetry_json}",
            display = req.display_name,
            opponent = req.opponent_name,
        )
    };

    (system, user)
}
