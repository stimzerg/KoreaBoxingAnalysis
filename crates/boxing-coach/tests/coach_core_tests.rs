use std::collections::{BTreeMap, HashSet};

use boxing_coach::{
    build_corner_prompt, extract_and_validate_corner_report, hangul_ratio, strip_think_blocks,
    CoachProvider, CornerCoachRequest, DeterministicRuleCoach, RoleModelCatalog, RoleModelEntry,
    DEFAULT_MIN_HANGUL_RATIO,
};
use boxing_domain::{
    validate_report_refs, AiProviderType, ConfidenceLevel, Corner, KeyEvent, PunchType,
    RoundMetrics,
};

const SEED_CATALOG_JSON: &str = include_str!("../../../catalog/role_models.seed.json");

fn sample_metrics(corner: Corner, guard_keep_pct: f32, guard_drop_count: u32, recoil_avg_ms: f32, center_control_pct: f32, slip_weave_count: u32, fatigue_delta_pct: Option<f32>) -> RoundMetrics {
    let mut punch_breakdown = BTreeMap::new();
    punch_breakdown.insert(PunchType::Jab, 14);
    punch_breakdown.insert(PunchType::Cross, 8);
    punch_breakdown.insert(PunchType::Hook, 4);
    punch_breakdown.insert(PunchType::Body, 3);
    RoundMetrics {
        round_id: "r1".to_string(),
        corner,
        punch_total: 29,
        punches_per_min: 9.7,
        punch_breakdown,
        wrist_speed_avg_mps: 6.4,
        wrist_speed_max_mps: 9.8,
        speed_unit: "m/s".to_string(),
        distance_moved_m: 42.5,
        center_control_pct,
        range_dist_pct: [35.0, 45.0, 20.0],
        guard_keep_pct,
        guard_drop_count,
        recoil_avg_ms,
        slip_weave_count,
        near_exchange_rate: 52.0,
        fatigue_delta_pct,
        offense_score: 68.0,
        defense_score: 62.0,
        total_score: 65.0,
        score_breakdown: serde_json::json!({}),
        confidence: ConfidenceLevel::High,
    }
}

fn sample_event(id: &str, corner: Corner, event_type: &str, severity: &str, hint: &str) -> KeyEvent {
    KeyEvent {
        id: id.to_string(),
        round_id: "r1".to_string(),
        corner,
        event_type: event_type.to_string(),
        start_ms: 12_000,
        end_ms: 13_200,
        peak_ms: 12_500,
        metric_value: 280.0,
        severity: severity.to_string(),
        summary_hint: hint.to_string(),
        keyframe_path: None,
    }
}

fn sample_catalog_entries() -> Vec<RoleModelEntry> {
    vec![
        RoleModelEntry {
            id: "high_guard".to_string(),
            boxer_name: "하이 가드 시드".to_string(),
            style_tags: vec!["pressure".to_string(), "orthodox".to_string()],
            skill_tags: vec!["guard_drop".to_string(), "guard_keep".to_string(), "high_guard".to_string()],
            youtube_video_id: String::new(),
            title: "[시드] 하이 가드 유지".to_string(),
            start_sec: 0,
            coaching_focus_ko: "펀치 후 반대손을 턱 옆으로 즉시 복귀시키는 습관을 점검합니다.".to_string(),
            embed_allowed: false,
        },
        RoleModelEntry {
            id: "jab_control".to_string(),
            boxer_name: "잽 컨트롤 시드".to_string(),
            style_tags: vec!["outboxer".to_string()],
            skill_tags: vec!["jab".to_string(), "recoil_delay".to_string()],
            youtube_video_id: String::new(),
            title: "[시드] 잽 회수와 거리 유지".to_string(),
            start_sec: 0,
            coaching_focus_ko: "잽 직후 팔꿈치를 닫으며 빠르게 회수해 카운터 노출을 줄입니다.".to_string(),
            embed_allowed: false,
        },
        RoleModelEntry {
            id: "pivot_angle".to_string(),
            boxer_name: "피벗 앵글 시드".to_string(),
            style_tags: vec!["footwork".to_string()],
            skill_tags: vec!["corner_trapped".to_string(), "ring_control".to_string()],
            youtube_video_id: String::new(),
            title: "[시드] 코너 탈출 피벗".to_string(),
            start_sec: 0,
            coaching_focus_ko: "로프 근처에서 측면 피벗으로 중앙 주도권을 회복합니다.".to_string(),
            embed_allowed: false,
        },
    ]
}

fn valid_korean_json(corner: &str, event_id: &str, catalog_id: &str) -> String {
    format!(
        r#"{{
  "corner": "{corner}",
  "summary_ko": "전반적으로 잽 활용이 안정적이었으나 근접전 이후 반대손 가드 복귀 속도가 느렸습니다. 라운드 후반에는 체력 저하로 회수 지연이 늘었습니다. 다음 스파링에서는 턱 보호와 측면 스텝을 우선 점검하세요.",
  "offense_review_ko": "잽으로 거리를 잡고 스트레이트 연결을 시도한 점이 좋았습니다. 다만 펀치 마무리 뒤 팔 회수가 늦어 상대 반격 타이밍이 열렸습니다.",
  "defense_review_ko": "중거리 가드 유지율은 준수했지만 근접 교전 직후 반대손 가드 드롭이 반복되었습니다. 회피 후 중심을 낮게 유지하며 각도를 빼야 합니다.",
  "strengths": [
    {{
      "title_ko": "안정적인 잽과 연타 연결",
      "detail_ko": "초반 구간에서 잽 이후 스트레이트로 이어지는 기본 콤비네이션이 매끄럽게 들어갔습니다.",
      "solution_ko": "현재 리듬을 유지하되 2타 이후 즉시 측면 스텝을 덧붙여 반격을 차단하세요.",
      "event_ids": ["{event_id}"]
    }}
  ],
  "weaknesses": [
    {{
      "title_ko": "펀치 직후 반대손 가드 드롭",
      "detail_ko": "스트레이트를 뻗을 때 반대손이 광대뼈 아래로 떨어지며 안면이 노출되었습니다.",
      "solution_ko": "미트 훈련 시 반대손을 볼에 고정하고 펀치 회수와 동시에 원래 위치로 당기세요.",
      "event_ids": ["{event_id}"]
    }}
  ],
  "drills": [
    {{
      "category": "방어",
      "name_ko": "거울 앞 잽 회수 및 반대손 고정 드릴",
      "sets_rounds": "3라운드 x 2분",
      "focus_ko": "모든 잽과 스트레이트 순간에 반대손 가드 위치를 눈으로 확인합니다."
    }}
  ],
  "missions": [
    {{
      "title_ko": "반대손 가드 드롭률 낮추기",
      "metric_key": "guard_drop_rate",
      "operator": "Lte",
      "target_value": 12.0,
      "baseline_value": 24.0
    }}
  ],
  "role_model_ids": ["{catalog_id}"]
}}"#
    )
}

fn sample_request(
    corner: Corner,
    display_name: &str,
    opponent_name: &str,
    events: Vec<KeyEvent>,
    metrics: RoundMetrics,
    use_english_glossary: bool,
) -> CornerCoachRequest {
    CornerCoachRequest {
        corner,
        display_name: display_name.to_string(),
        opponent_name: opponent_name.to_string(),
        metrics: vec![metrics],
        opponent_metrics: vec![sample_metrics(
            if corner == Corner::Red {
                Corner::Blue
            } else {
                Corner::Red
            },
            78.0,
            2,
            210.0,
            55.0,
            4,
            Some(-5.0),
        )],
        events,
        catalog_candidates: sample_catalog_entries(),
        keyframe_jpegs: vec![],
        use_english_glossary,
    }
}

#[test]
fn strip_think_and_validate_korean_json() {
    let raw = format!(
        "<think>\nAnalyze guard_drop events first.\nCheck Korean formatting.\n</think>\n참고 응답입니다.\n```json\n{}\n```\n끝.",
        valid_korean_json("Red", "ev-red-1", "high_guard")
    );
    let valid_events: HashSet<String> = ["ev-red-1".to_string()].into_iter().collect();
    let valid_catalog: HashSet<String> = ["high_guard".to_string()].into_iter().collect();

    let (report, think) = extract_and_validate_corner_report(
        &raw,
        Corner::Red,
        &valid_events,
        &valid_catalog,
        DEFAULT_MIN_HANGUL_RATIO,
    )
    .expect("valid wrapped Korean report must parse");

    assert_eq!(report.corner, Corner::Red);
    assert_eq!(report.role_model_ids, vec!["high_guard"]);
    assert_eq!(report.strengths[0].event_ids, vec!["ev-red-1"]);
    assert_eq!(report.missions[0].metric_key, "guard_drop_rate");
    let excerpt = think.expect("think excerpt must be preserved");
    assert!(excerpt.contains("Analyze guard_drop events first."));
    assert!(!excerpt.contains("<think>"));
}

#[test]
fn parser_rejects_english_drift_and_fake_ids() {
    let valid_events: HashSet<String> = ["ev-red-1".to_string()].into_iter().collect();
    let valid_catalog: HashSet<String> = ["high_guard".to_string()].into_iter().collect();

    // 1. English drift (hangul_ratio < 0.40)
    let english_json = r#"{
  "corner": "Red",
  "summary_ko": "The fighter kept a strong jab rhythm in round one but dropped the rear hand repeatedly during close exchanges and slowed down significantly late.",
  "offense_review_ko": "Offense relied heavily on single jabs without stepping off the center line after throwing the cross combination.",
  "defense_review_ko": "Defense deteriorated whenever the opponent stepped inside with hooks because the guard stayed too low after punches.",
  "strengths": [
    {
      "title_ko": "Consistent jab pressure",
      "detail_ko": "Used the lead hand well to measure distance throughout the opening minute.",
      "solution_ko": "Keep doubling the jab and pivot out immediately after landing.",
      "event_ids": ["ev-red-1"]
    }
  ],
  "weaknesses": [
    {
      "title_ko": "Rear hand guard drop",
      "detail_ko": "The rear hand fell below the jaw line right after extending the cross.",
      "solution_ko": "Glue the rear glove back to the cheek on every straight punch.",
      "event_ids": ["ev-red-1"]
    }
  ],
  "drills": [
    {
      "category": "defense",
      "name_ko": "Mirror jab recovery drill",
      "sets_rounds": "3 x 2m",
      "focus_ko": "Focus on retracting fast with tight guard discipline."
    }
  ],
  "missions": [
    {
      "title_ko": "Reduce guard drop rate",
      "metric_key": "guard_drop_rate",
      "operator": "Lte",
      "target_value": 10.0,
      "baseline_value": 25.0
    }
  ],
  "role_model_ids": ["high_guard"]
}"#;
    assert!(hangul_ratio("The fighter kept 가드 up") < 0.40);
    assert!(extract_and_validate_corner_report(
        english_json,
        Corner::Red,
        &valid_events,
        &valid_catalog,
        DEFAULT_MIN_HANGUL_RATIO,
    )
    .is_err());

    // 2. Fake event_id
    let fake_event_raw = valid_korean_json("Red", "ev-nonexistent", "high_guard");
    assert!(extract_and_validate_corner_report(
        &fake_event_raw,
        Corner::Red,
        &valid_events,
        &valid_catalog,
        DEFAULT_MIN_HANGUL_RATIO,
    )
    .is_err());

    // 3. Fake catalog_id
    let fake_catalog_raw = valid_korean_json("Red", "ev-red-1", "fake_legend_999");
    assert!(extract_and_validate_corner_report(
        &fake_catalog_raw,
        Corner::Red,
        &valid_events,
        &valid_catalog,
        DEFAULT_MIN_HANGUL_RATIO,
    )
    .is_err());

    // 4. Swapped corner
    let swapped_raw = valid_korean_json("Blue", "ev-red-1", "high_guard");
    assert!(extract_and_validate_corner_report(
        &swapped_raw,
        Corner::Red,
        &valid_events,
        &valid_catalog,
        DEFAULT_MIN_HANGUL_RATIO,
    )
    .is_err());
}

#[test]
fn prompt_injects_korean_glossary_for_dory_mode() {
    let req = sample_request(
        Corner::Red,
        "홍프로",
        "청프로",
        vec![sample_event("ev-red-1", Corner::Red, "guard_drop", "warn", "반대손 가드 드롭")],
        sample_metrics(Corner::Red, 66.0, 5, 295.0, 42.0, 2, Some(-14.0)),
        true,
    );

    let (system, user) = build_corner_prompt(&req);
    for (en, ko) in [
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
    ] {
        assert!(
            system.contains(&format!("{en}→{ko}")),
            "system prompt missing glossary mapping {en}→{ko}"
        );
    }
    assert!(system.contains("\"Red\"") && system.contains("\"Blue\""));
    assert!(system.contains("\"Lte\"") && system.contains("\"Gte\""));
    assert!(user.contains("ev-red-1"));
    assert!(user.contains("high_guard"));
    assert!(user.contains("guard_drop"));
}

#[test]
fn rule_coach_produces_valid_both_corners() {
    let red_events = vec![
        sample_event("ev-r-combo", Corner::Red, "combo", "strength", "연타 속도 우수"),
        sample_event("ev-r-drop", Corner::Red, "guard_drop", "warn", "반대손 가드 드롭"),
    ];
    let blue_events = vec![
        sample_event("ev-b-slip", Corner::Blue, "slip_weave", "strength", "회피 반응 양호"),
        sample_event("ev-b-recoil", Corner::Blue, "recoil_delay", "warn", "회수 지연"),
        sample_event("ev-b-corner", Corner::Blue, "corner_trapped", "warn", "코너 몰림"),
    ];
    let red_req = sample_request(
        Corner::Red,
        "김레드",
        "박블루",
        red_events.clone(),
        sample_metrics(Corner::Red, 68.0, 6, 285.0, 44.0, 2, Some(-14.0)),
        false,
    );
    let blue_req = sample_request(
        Corner::Blue,
        "박블루",
        "김레드",
        blue_events.clone(),
        sample_metrics(Corner::Blue, 82.0, 1, 275.0, 38.0, 2, Some(-14.0)),
        false,
    );

    let coach = DeterministicRuleCoach;
    let report = coach.generate_report(&red_req, &blue_req);

    assert_eq!(report.schema_version, 1);
    assert_eq!(report.red.corner, Corner::Red);
    assert_eq!(report.blue.corner, Corner::Blue);

    let allowed_keys: HashSet<&str> = [
        "guard_drop_rate",
        "recoil_avg_ms",
        "center_control_pct",
        "punches_per_min",
        "guard_keep_pct",
        "slip_weave_count",
        "near_exchange_rate",
    ]
    .into_iter()
    .collect();

    for corner_report in [&report.red, &report.blue] {
        assert!(!corner_report.summary_ko.is_empty());
        assert!(!corner_report.offense_review_ko.is_empty());
        assert!(!corner_report.defense_review_ko.is_empty());
        assert!(!corner_report.strengths.is_empty());
        assert!(!corner_report.weaknesses.is_empty());
        assert!(!corner_report.drills.is_empty());
        assert_eq!(corner_report.missions.len(), 3);
        for mission in &corner_report.missions {
            assert!(!mission.title_ko.is_empty());
            assert!(
                allowed_keys.contains(mission.metric_key.as_str()),
                "unexpected metric_key: {}",
                mission.metric_key
            );
        }
        assert!(!corner_report.role_model_ids.is_empty());
    }

    let valid_events: HashSet<String> = red_events
        .iter()
        .chain(blue_events.iter())
        .map(|e| e.id.clone())
        .collect();
    let valid_catalog: HashSet<String> = sample_catalog_entries()
        .into_iter()
        .map(|c| c.id)
        .collect();
    validate_report_refs(&report, &valid_events, &valid_catalog)
        .expect("rule coach report must pass validate_report_refs");

    // Each corner's serialized JSON must also satisfy the strict LLM parser.
    let red_json = serde_json::to_string(&report.red).unwrap();
    extract_and_validate_corner_report(
        &red_json,
        Corner::Red,
        &valid_events,
        &valid_catalog,
        DEFAULT_MIN_HANGUL_RATIO,
    )
    .expect("red rule report must satisfy parser validation");
    let blue_json = serde_json::to_string(&report.blue).unwrap();
    extract_and_validate_corner_report(
        &blue_json,
        Corner::Blue,
        &valid_events,
        &valid_catalog,
        DEFAULT_MIN_HANGUL_RATIO,
    )
    .expect("blue rule report must satisfy parser validation");
}

#[test]
fn seed_catalog_parses_with_six_verified_archetypes() {
    let catalog = RoleModelCatalog::from_json_str(SEED_CATALOG_JSON)
        .expect("seed catalog JSON must parse cleanly");
    let ids = catalog.valid_ids();
    assert_eq!(ids.len(), 6);
    for expected in [
        "high_guard",
        "jab_control",
        "slip_counter",
        "pivot_angle",
        "body_shot",
        "outboxer_footwork",
    ] {
        assert!(ids.contains(expected), "missing seed archetype {expected}");
    }
    for entry in catalog.entries() {
        assert_eq!(
            entry.youtube_video_id.len(),
            11,
            "entry {} must have an 11-char YouTube ID, got {:?}",
            entry.id,
            entry.youtube_video_id
        );
        assert!(
            entry
                .youtube_video_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'),
            "entry {} has invalid YouTube ID characters: {:?}",
            entry.id,
            entry.youtube_video_id
        );
        assert!(
            entry.embed_allowed,
            "entry {} should be marked embed_allowed=true after oEmbed verification",
            entry.id
        );
        assert!(
            !entry.boxer_name.contains("검증 대기") && !entry.title.contains("검증 대기"),
            "entry {} still contains placeholder copy",
            entry.id
        );
    }

    let matched = catalog.match_tags(&["guard_drop".to_string()], 2);
    assert!(!matched.is_empty());
    assert_eq!(matched[0].id, "high_guard");
    assert!(catalog.match_tags(&["totally_unknown_tag".to_string()], 3).is_empty());
}

#[test]
fn strip_think_handles_multiple_multiline_blocks_and_unclosed_tag() {
    let raw = "<think>\nfirst\nblock\n</think> hello <THINK>second</THINK> world";
    let (cleaned, excerpt) = strip_think_blocks(raw);
    assert_eq!(cleaned.trim(), "hello  world");
    let excerpt = excerpt.expect("excerpt expected");
    assert!(excerpt.contains("first\nblock"));
    assert!(excerpt.contains("second"));

    let unclosed = "<think>cut off reasoning";
    let (cleaned2, excerpt2) = strip_think_blocks(unclosed);
    assert!(cleaned2.trim().is_empty());
    assert!(excerpt2.unwrap().contains("cut off reasoning"));
}

#[test]
fn parser_enforces_structural_completeness_and_handles_braces_in_strings() {
    let valid_events: HashSet<String> = ["ev-red-1".to_string()].into_iter().collect();
    let valid_catalog: HashSet<String> = ["high_guard".to_string()].into_iter().collect();

    // Braces inside JSON string value + surrounding prose must succeed.
    let raw_with_braces = format!(
        "설명 {{참고}} 입니다.\n{}",
        valid_korean_json("Red", "ev-red-1", "high_guard")
            .replace("안정적이었으나", "안정적 {패턴} 이었으나")
    );
    let (parsed, _) = extract_and_validate_corner_report(
        &raw_with_braces,
        Corner::Red,
        &valid_events,
        &valid_catalog,
        DEFAULT_MIN_HANGUL_RATIO,
    )
    .expect("braces inside JSON strings must not break extraction");
    assert!(parsed.summary_ko.contains("{패턴}"));

    // Missing mission metric_key must fail.
    let bad_mission = valid_korean_json("Red", "ev-red-1", "high_guard")
        .replace(r#""metric_key": "guard_drop_rate""#, r#""metric_key": """#);
    assert!(extract_and_validate_corner_report(
        &bad_mission,
        Corner::Red,
        &valid_events,
        &valid_catalog,
        DEFAULT_MIN_HANGUL_RATIO,
    )
    .is_err());

    // Empty event_ids must fail.
    let empty_event_ids = valid_korean_json("Red", "ev-red-1", "high_guard")
        .replace(
            r#""event_ids": ["ev-red-1"]"#,
            r#""event_ids": []"#,
        );
    assert!(extract_and_validate_corner_report(
        &empty_event_ids,
        Corner::Red,
        &valid_events,
        &valid_catalog,
        DEFAULT_MIN_HANGUL_RATIO,
    )
    .is_err());

    // Empty strengths, drills, and missions arrays must fail.
    for key in ["strengths", "weaknesses", "drills", "missions"] {
        let mut val: serde_json::Value =
            serde_json::from_str(&valid_korean_json("Red", "ev-red-1", "high_guard")).unwrap();
        val[key] = serde_json::json!([]);
        assert!(
            extract_and_validate_corner_report(
                &val.to_string(),
                Corner::Red,
                &valid_events,
                &valid_catalog,
                DEFAULT_MIN_HANGUL_RATIO,
            )
            .is_err(),
            "expected empty {key} to be rejected"
        );
    }

    // Empty summary_ko must fail.
    let mut val2: serde_json::Value =
        serde_json::from_str(&valid_korean_json("Red", "ev-red-1", "high_guard")).unwrap();
    val2["summary_ko"] = serde_json::json!("   ");
    assert!(extract_and_validate_corner_report(
        &val2.to_string(),
        Corner::Red,
        &valid_events,
        &valid_catalog,
        DEFAULT_MIN_HANGUL_RATIO,
    )
    .is_err());
}

#[test]
fn rule_coach_handles_empty_events_without_fabricating_ids() {
    let red_req = sample_request(
        Corner::Red,
        "홍프로",
        "청프로",
        vec![],
        sample_metrics(Corner::Red, 72.0, 2, 240.0, 50.0, 2, Some(-14.0)),
        false,
    );
    let blue_req = sample_request(
        Corner::Blue,
        "청프로",
        "홍프로",
        vec![],
        sample_metrics(Corner::Blue, 75.0, 1, 220.0, 50.0, 2, Some(-14.0)),
        false,
    );

    let report = DeterministicRuleCoach.generate_report(&red_req, &blue_req);
    let empty_events = HashSet::new();
    let valid_catalog: HashSet<String> = sample_catalog_entries()
        .into_iter()
        .map(|c| c.id)
        .collect();

    validate_report_refs(&report, &empty_events, &valid_catalog)
        .expect("empty events must not produce fabricated event_ids");
    assert!(report.red.strengths.is_empty());
    assert!(report.red.weaknesses.is_empty());
    assert!(report.red.summary_ko.contains("이벤트"));
    assert_eq!(report.red.missions.len(), 3);
    assert_eq!(report.blue.missions.len(), 3);

    // Ensure CoachProvider trait is object-safe and usable via Box<dyn CoachProvider>.
    fn _assert_object_safe(_p: &dyn CoachProvider) -> AiProviderType {
        _p.provider_type()
    }
}

#[test]
fn prompt_prioritizes_boxing_metrics_severities_over_30_events() {
    let mut events = Vec::new();
    for idx in 0..35u64 {
        let mut ev = sample_event(
            &format!("ev-punch-{idx:02}"),
            Corner::Red,
            "punch",
            "info",
            "일반 펀치",
        );
        ev.start_ms = idx * 1_000;
        ev.end_ms = ev.start_ms + 400;
        ev.peak_ms = ev.start_ms + 200;
        events.push(ev);
    }

    let mut late_drop = sample_event("ev-late-drop", Corner::Red, "guard_drop", "high", "반대손 가드 드롭");
    late_drop.start_ms = 60_000;
    late_drop.end_ms = 60_500;
    late_drop.peak_ms = 60_250;

    let mut late_recoil = sample_event("ev-late-recoil", Corner::Red, "recoil_delay", "medium", "회수 지연");
    late_recoil.start_ms = 65_000;
    late_recoil.end_ms = 65_400;
    late_recoil.peak_ms = 65_200;

    let mut late_slip = sample_event("ev-late-slip", Corner::Red, "slip_weave", "info", "슬립 회피");
    late_slip.start_ms = 70_000;
    late_slip.end_ms = 70_500;
    late_slip.peak_ms = 70_250;

    let mut late_combo = sample_event("ev-late-combo", Corner::Red, "combo", "info", "연타 연결");
    late_combo.start_ms = 75_000;
    late_combo.end_ms = 76_000;
    late_combo.peak_ms = 75_500;

    events.extend([late_drop, late_recoil, late_slip, late_combo]);

    let req = sample_request(
        Corner::Red,
        "홍프로",
        "청프로",
        events,
        sample_metrics(Corner::Red, 70.0, 4, 280.0, 45.0, 2, Some(-15.0)),
        false,
    );

    let (_system, user) = build_corner_prompt(&req);
    let json_part = user.split_once('\n').expect("telemetry JSON on second line").1;
    let payload: serde_json::Value = serde_json::from_str(json_part).expect("valid telemetry JSON");
    let selected = payload["events"].as_array().expect("events array");
    assert_eq!(selected.len(), 30);

    let selected_ids: HashSet<&str> = selected
        .iter()
        .map(|ev| ev["id"].as_str().expect("event id"))
        .collect();

    for must_keep in ["ev-late-drop", "ev-late-recoil", "ev-late-slip", "ev-late-combo"] {
        assert!(
            selected_ids.contains(must_keep),
            "expected priority event {must_keep} to survive truncation"
        );
    }
    let punch_kept = selected_ids
        .iter()
        .filter(|id| id.starts_with("ev-punch-"))
        .count();
    assert_eq!(punch_kept, 26);
    assert!(
        !selected_ids.contains("ev-punch-34"),
        "expected late plain punch events to be dropped first"
    );

    // Also verify rule coach classifies boxing-metrics "high"/"medium" severities as weaknesses
    // even for generic event types not hardcoded in the event_type fallback list.
    let severity_red = sample_request(
        Corner::Red,
        "홍프로",
        "청프로",
        vec![
            sample_event("ev-high-custom", Corner::Red, "exposure_spike", "high", "위험 노출"),
            sample_event("ev-info-combo", Corner::Red, "combo", "info", "깔끔한 연타"),
        ],
        sample_metrics(Corner::Red, 72.0, 2, 240.0, 50.0, 2, None),
        false,
    );
    let severity_blue = sample_request(
        Corner::Blue,
        "청프로",
        "홍프로",
        vec![
            sample_event("ev-med-custom", Corner::Blue, "exposure_spike", "medium", "주의 노출"),
            sample_event("ev-info-slip", Corner::Blue, "slip_weave", "info", "회피 성공"),
        ],
        sample_metrics(Corner::Blue, 75.0, 1, 220.0, 50.0, 3, None),
        false,
    );
    let report = DeterministicRuleCoach.generate_report(&severity_red, &severity_blue);
    assert_eq!(report.red.weaknesses[0].event_ids, vec!["ev-high-custom"]);
    assert_eq!(report.red.strengths[0].event_ids, vec!["ev-info-combo"]);
    assert_eq!(report.blue.weaknesses[0].event_ids, vec!["ev-med-custom"]);
    assert_eq!(report.blue.strengths[0].event_ids, vec!["ev-info-slip"]);
}

#[test]
fn rule_coach_uses_pct_near_exchange_neutral_zero_round_and_no_polarity_fallback() {
    let valid_catalog: HashSet<String> = sample_catalog_entries()
        .into_iter()
        .map(|c| c.id)
        .collect();

    // 1. near_exchange_rate = 0.8 must be treated as 0.8% (target 8.8), not fraction capped at 1.0.
    let mut pct_metrics = sample_metrics(Corner::Red, 85.0, 0, 200.0, 60.0, 6, None);
    pct_metrics.near_exchange_rate = 0.8;
    let red_pct = sample_request(Corner::Red, "홍프로", "청프로", vec![], pct_metrics.clone(), false);
    let blue_pct = sample_request(Corner::Blue, "청프로", "홍프로", vec![], pct_metrics, false);
    let report_pct = DeterministicRuleCoach.generate_report(&red_pct, &blue_pct);
    let near_mission = report_pct
        .red
        .missions
        .iter()
        .find(|m| m.metric_key == "near_exchange_rate")
        .expect("expected near_exchange_rate mission");
    assert!((near_mission.baseline_value - 0.8).abs() < 1e-3);
    assert!(
        (near_mission.target_value - 8.8).abs() < 1e-3,
        "expected target 8.8, got {}",
        near_mission.target_value
    );

    // 2. round_count == 0 must return neutral Korean copy (no "0.0회 ... 무난" / "0.0% ... 안정적").
    let mut red_empty = sample_request(
        Corner::Red,
        "홍프로",
        "청프로",
        vec![],
        sample_metrics(Corner::Red, 80.0, 0, 200.0, 50.0, 2, None),
        false,
    );
    red_empty.metrics.clear();
    let mut blue_empty = sample_request(
        Corner::Blue,
        "청프로",
        "홍프로",
        vec![],
        sample_metrics(Corner::Blue, 80.0, 0, 200.0, 50.0, 2, None),
        false,
    );
    blue_empty.metrics.clear();
    let report_empty = DeterministicRuleCoach.generate_report(&red_empty, &blue_empty);
    assert!(report_empty.red.offense_review_ko.contains("라운드 데이터가 아직 없어"));
    assert!(report_empty.red.defense_review_ko.contains("라운드 데이터가 아직 없어"));
    assert!(!report_empty.red.offense_review_ko.contains("무난"));
    assert!(!report_empty.red.defense_review_ko.contains("안정적"));

    // 3. No opposite-polarity fallback: only weakness events -> empty strengths; only strength events -> empty weaknesses.
    let only_weak = vec![sample_event(
        "ev-weak-only",
        Corner::Red,
        "guard_drop",
        "high",
        "가드 드롭",
    )];
    let only_strong = vec![sample_event(
        "ev-strong-only",
        Corner::Blue,
        "slip_weave",
        "strength",
        "슬립 회피",
    )];
    let red_w = sample_request(
        Corner::Red,
        "홍프로",
        "청프로",
        only_weak,
        sample_metrics(Corner::Red, 70.0, 2, 220.0, 50.0, 2, None),
        false,
    );
    let blue_s = sample_request(
        Corner::Blue,
        "청프로",
        "홍프로",
        only_strong,
        sample_metrics(Corner::Blue, 90.0, 0, 200.0, 60.0, 5, None),
        false,
    );
    let report_pol = DeterministicRuleCoach.generate_report(&red_w, &blue_s);
    assert!(report_pol.red.strengths.is_empty());
    assert_eq!(report_pol.red.weaknesses.len(), 1);
    assert_eq!(report_pol.red.weaknesses[0].event_ids, vec!["ev-weak-only"]);
    assert_eq!(report_pol.blue.strengths.len(), 1);
    assert_eq!(report_pol.blue.strengths[0].event_ids, vec!["ev-strong-only"]);
    assert!(report_pol.blue.weaknesses.is_empty());

    let valid_events: HashSet<String> = ["ev-weak-only", "ev-strong-only"]
        .into_iter()
        .map(str::to_string)
        .collect();
    validate_report_refs(&report_pol, &valid_events, &valid_catalog)
        .expect("single-polarity report must pass validate_report_refs");
}

#[test]
fn rule_coach_produces_multi_point_evidence_tactical_plan_round_notes_and_tailored_drills() {
    let mut r1_red = sample_metrics(Corner::Red, 58.0, 5, 310.0, 44.0, 1, None);
    r1_red.round_id = "r1".to_string();
    r1_red.total_score = 62.0;
    r1_red.punch_total = 30;
    r1_red.punch_breakdown.clear();
    r1_red.punch_breakdown.insert(PunchType::Body, 22);
    r1_red.punch_breakdown.insert(PunchType::Hook, 6);
    r1_red.punch_breakdown.insert(PunchType::Jab, 2);

    let mut r2_red = sample_metrics(Corner::Red, 52.0, 6, 330.0, 42.0, 1, Some(-12.5));
    r2_red.round_id = "r2".to_string();
    r2_red.total_score = 59.0;

    let mut r1_blue = sample_metrics(Corner::Blue, 76.0, 1, 220.0, 56.0, 5, None);
    r1_blue.round_id = "r1".to_string();
    r1_blue.total_score = 68.0;

    let mut r2_blue = sample_metrics(Corner::Blue, 74.0, 2, 235.0, 58.0, 4, Some(-4.0));
    r2_blue.round_id = "r2".to_string();
    r2_blue.total_score = 67.0;

    let red_events = vec![
        sample_event("ev-r-slip", Corner::Red, "slip_weave", "info", "슬립 회피"),
        sample_event("ev-r-combo", Corner::Red, "combo", "info", "바디 연타"),
        sample_event("ev-r-punch", Corner::Red, "punch", "info", "왼손 훅"),
        sample_event("ev-r-drop", Corner::Red, "guard_drop", "high", "반대손 가드 드롭"),
        sample_event("ev-r-recoil", Corner::Red, "recoil_delay", "medium", "회수 지연"),
        sample_event("ev-r-corner", Corner::Red, "corner_trapped", "medium", "코너 몰림"),
    ];

    let red_req = CornerCoachRequest {
        corner: Corner::Red,
        display_name: "홍길동".to_string(),
        opponent_name: "박철수".to_string(),
        metrics: vec![r1_red.clone(), r2_red.clone()],
        opponent_metrics: vec![r1_blue.clone(), r2_blue.clone()],
        events: red_events.clone(),
        catalog_candidates: sample_catalog_entries(),
        keyframe_jpegs: vec![],
        use_english_glossary: false,
    };
    let blue_req = CornerCoachRequest {
        corner: Corner::Blue,
        display_name: "박철수".to_string(),
        opponent_name: "홍길동".to_string(),
        metrics: vec![r1_blue, r2_blue],
        opponent_metrics: vec![r1_red, r2_red],
        events: vec![sample_event("ev-b-combo", Corner::Blue, "combo", "info", "원투 연결")],
        catalog_candidates: sample_catalog_entries(),
        keyframe_jpegs: vec![],
        use_english_glossary: false,
    };

    let report = DeterministicRuleCoach.generate_report(&red_req, &blue_req);
    assert_eq!(report.red.strengths.len(), 3);
    assert_eq!(report.red.weaknesses.len(), 3);
    assert_eq!(report.red.missions.len(), 3);
    assert!(report.red.drills.len() >= 3 && report.red.drills.len() <= 4);

    let plan = report.red.tactical_plan.as_ref().expect("tactical_plan required");
    assert!(!plan.fighter_style_ko.is_empty());
    assert!(plan.vs_opponent_risk_ko.contains("가드") || plan.vs_opponent_risk_ko.contains("박철수"));
    assert!(!plan.priority_cue_ko.is_empty());

    assert_eq!(report.red.round_notes.len(), 2);
    assert_eq!(report.red.round_notes[0].round_label, "1R");
    assert_eq!(report.red.round_notes[0].focus_tag, "열세");
    assert_eq!(report.red.round_notes[1].round_label, "2R");
    assert!(report.red.round_notes[1].summary_ko.contains("체력"));

    let valid_events: HashSet<String> = red_events
        .into_iter()
        .map(|e| e.id)
        .chain(std::iter::once("ev-b-combo".to_string()))
        .collect();
    let valid_catalog: HashSet<String> = sample_catalog_entries()
        .into_iter()
        .map(|c| c.id)
        .collect();
    validate_report_refs(&report, &valid_events, &valid_catalog)
        .expect("multi-point report must have valid references");
}

#[test]
fn parser_accepts_legacy_report_without_tactical_plan_or_round_notes() {
    let raw = valid_korean_json("Red", "ev-red-1", "high_guard");
    let valid_events: HashSet<String> = ["ev-red-1".to_string()].into_iter().collect();
    let valid_catalog: HashSet<String> = ["high_guard".to_string()].into_iter().collect();

    let (parsed, _) = extract_and_validate_corner_report(
        &raw,
        Corner::Red,
        &valid_events,
        &valid_catalog,
        DEFAULT_MIN_HANGUL_RATIO,
    )
    .expect("legacy JSON without tactical_plan/round_notes must still parse");

    assert!(parsed.tactical_plan.is_none());
    assert!(parsed.round_notes.is_empty());
}
