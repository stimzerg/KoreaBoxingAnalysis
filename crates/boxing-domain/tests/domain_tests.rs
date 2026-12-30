use std::collections::{BTreeMap, HashSet};

use boxing_domain::{
    normalize_corner_name, validate_report_refs, AiProviderType, CoachingReportV1, ConfidenceLevel,
    Corner, CornerCoachingReport, DateSource, DetectedPerson, DrillPrescription, EvidencedPoint,
    JobStage, KeyEvent, Keypoint, MissionOperator, MissionSpec, Point2D, PoseFrame, PunchType,
    RingCalibration, RoundMetrics, RoundSegment, DEFAULT_BLUE_NAME, DEFAULT_RED_NAME,
};

fn empty_corner_report(corner: Corner) -> CornerCoachingReport {
    CornerCoachingReport {
        corner,
        summary_ko: "요약".to_string(),
        offense_review_ko: "공격 리뷰".to_string(),
        defense_review_ko: "방어 리뷰".to_string(),
        strengths: vec![],
        weaknesses: vec![],
        drills: vec![DrillPrescription {
            category: "defense".to_string(),
            name_ko: "가드 복귀 드릴".to_string(),
            sets_rounds: "3라운드 x 3분".to_string(),
            focus_ko: "반대손 턱 고정".to_string(),
        }],
        missions: vec![MissionSpec {
            title_ko: "가드 유지율 개선".to_string(),
            metric_key: "guard_keep_pct".to_string(),
            operator: MissionOperator::Gte,
            target_value: 80.0,
            baseline_value: 72.0,
        }],
        role_model_ids: vec![],
        tactical_plan: None,
        round_notes: vec![],
    }
}

#[test]
fn normalize_corner_name_defaults() {
    assert_eq!(DEFAULT_RED_NAME, "홍프로");
    assert_eq!(DEFAULT_BLUE_NAME, "청프로");

    assert_eq!(normalize_corner_name(None, Corner::Red), "홍프로");
    assert_eq!(normalize_corner_name(Some(""), Corner::Red), "홍프로");
    assert_eq!(normalize_corner_name(Some("   "), Corner::Red), "홍프로");

    assert_eq!(normalize_corner_name(None, Corner::Blue), "청프로");
    assert_eq!(normalize_corner_name(Some(""), Corner::Blue), "청프로");
    assert_eq!(normalize_corner_name(Some("   "), Corner::Blue), "청프로");

    assert_eq!(
        normalize_corner_name(Some(" 김복서 "), Corner::Red),
        "김복서"
    );
    assert_eq!(
        normalize_corner_name(Some("\t박복서\n"), Corner::Blue),
        "박복서"
    );
}

#[test]
fn ring_calibration_default_size() {
    let cal = RingCalibration::default();
    assert_eq!(cal.width_m, 5.5);
    assert_eq!(cal.height_m, 5.5);
    assert_ne!(cal.red_post, cal.blue_post);
    assert_eq!(
        cal.corners,
        [
            Point2D { x: 0.0, y: 0.0 },
            Point2D { x: 1.0, y: 0.0 },
            Point2D { x: 1.0, y: 1.0 },
            Point2D { x: 0.0, y: 1.0 },
        ]
    );
}

#[test]
fn ring_calibration_to_pixel_space_scales_only_normalized_coords() {
    let norm = RingCalibration {
        corners: [
            Point2D { x: -0.02, y: 0.1 },
            Point2D { x: 1.02, y: 0.1 },
            Point2D { x: 0.9, y: 0.95 },
            Point2D { x: 0.1, y: 0.95 },
        ],
        width_m: 5.5,
        height_m: 5.5,
        red_post: Point2D { x: 0.1, y: 0.2 },
        blue_post: Point2D { x: 0.9, y: 0.8 },
    };
    let scaled = norm.to_pixel_space(1280, 720);
    assert!((scaled.corners[0].x - (-25.6)).abs() < 1e-3);
    assert!((scaled.corners[0].y - 72.0).abs() < 1e-3);
    assert!((scaled.corners[1].x - 1305.6).abs() < 1e-3);
    assert!((scaled.corners[2].x - 1152.0).abs() < 1e-3);
    assert!((scaled.corners[2].y - 684.0).abs() < 1e-3);
    assert!((scaled.red_post.x - 128.0).abs() < 1e-3);
    assert!((scaled.red_post.y - 144.0).abs() < 1e-3);
    assert!((scaled.blue_post.x - 1152.0).abs() < 1e-3);
    assert!((scaled.blue_post.y - 576.0).abs() < 1e-3);
    assert_eq!(scaled.width_m, 5.5);
    assert_eq!(scaled.height_m, 5.5);

    // Zero dimensions leave calibration unchanged.
    assert_eq!(norm.to_pixel_space(0, 720), norm);
    assert_eq!(norm.to_pixel_space(1280, 0), norm);

    // Pixel-space calibrations are returned unchanged.
    let px = RingCalibration {
        corners: [
            Point2D { x: 100.0, y: 120.0 },
            Point2D { x: 1100.0, y: 120.0 },
            Point2D { x: 1180.0, y: 680.0 },
            Point2D { x: 60.0, y: 680.0 },
        ],
        width_m: 6.0,
        height_m: 6.0,
        red_post: Point2D { x: 100.0, y: 120.0 },
        blue_post: Point2D { x: 1180.0, y: 680.0 },
    };
    assert_eq!(px.to_pixel_space(1280, 720), px);

    // Out-of-slack or non-finite values leave calibration unchanged.
    let mut out_of_slack = norm.clone();
    out_of_slack.blue_post.x = 1.06;
    assert_eq!(out_of_slack.to_pixel_space(1280, 720), out_of_slack);

    let mut non_finite = norm;
    non_finite.red_post.y = f32::NAN;
    let untouched = non_finite.to_pixel_space(1280, 720);
    assert!(untouched.red_post.y.is_nan());
    assert_eq!(untouched.corners, non_finite.corners);
}

#[test]
fn validate_report_refs_rejects_hallucinated_ids() {
    let valid_events: HashSet<String> = ["ev-red-1", "ev-red-2", "ev-blue-1", "ev-blue-2"]
        .into_iter()
        .map(str::to_string)
        .collect();
    let valid_catalog: HashSet<String> = ["rm-inoue", "rm-usyk"]
        .into_iter()
        .map(str::to_string)
        .collect();

    let mut red = empty_corner_report(Corner::Red);
    red.strengths.push(EvidencedPoint {
        title_ko: "빠른 잽".to_string(),
        detail_ko: "거리 제어 우수".to_string(),
        solution_ko: "리듬 유지".to_string(),
        event_ids: vec!["ev-red-1".to_string()],
    });
    red.weaknesses.push(EvidencedPoint {
        title_ko: "가드 드롭".to_string(),
        detail_ko: "오른손 하강".to_string(),
        solution_ko: "턱 붙이기".to_string(),
        event_ids: vec!["ev-red-2".to_string()],
    });
    red.role_model_ids = vec!["rm-inoue".to_string()];

    let mut blue = empty_corner_report(Corner::Blue);
    blue.strengths.push(EvidencedPoint {
        title_ko: "사이드 스텝".to_string(),
        detail_ko: "각도 전환 우수".to_string(),
        solution_ko: "연계 강화".to_string(),
        event_ids: vec!["ev-blue-1".to_string()],
    });
    blue.weaknesses.push(EvidencedPoint {
        title_ko: "리코일 지연".to_string(),
        detail_ko: "회수 느림".to_string(),
        solution_ko: "스냅 복귀".to_string(),
        event_ids: vec!["ev-blue-2".to_string()],
    });
    blue.role_model_ids = vec!["rm-usyk".to_string()];

    let valid_report = CoachingReportV1 {
        schema_version: 1,
        red: red.clone(),
        blue: blue.clone(),
    };
    assert_eq!(
        validate_report_refs(&valid_report, &valid_events, &valid_catalog),
        Ok(())
    );

    let mut invalid_report = valid_report;
    invalid_report.red.strengths[0]
        .event_ids
        .push("ev-hallucinated-red-str".to_string());
    invalid_report.red.weaknesses[0]
        .event_ids
        .push("ev-hallucinated-red-wk".to_string());
    invalid_report
        .red
        .role_model_ids
        .push("rm-fake-red".to_string());
    invalid_report.blue.strengths[0]
        .event_ids
        .push("ev-hallucinated-blue-str".to_string());
    invalid_report.blue.weaknesses[0].event_ids.clear();
    invalid_report
        .blue
        .role_model_ids
        .push("rm-fake-blue".to_string());

    let errors = validate_report_refs(&invalid_report, &valid_events, &valid_catalog)
        .expect_err("hallucinated and empty event refs must fail validation");

    for expected in [
        "ev-hallucinated-red-str",
        "ev-hallucinated-red-wk",
        "rm-fake-red",
        "ev-hallucinated-blue-str",
        "rm-fake-blue",
    ] {
        assert!(
            errors.iter().any(|e| e.contains(expected)),
            "expected error containing '{expected}', got: {errors:?}"
        );
    }
    assert!(
        errors.iter().any(|e| e.contains("event_id") && e.contains("blue")),
        "expected empty event_ids error for blue weakness, got: {errors:?}"
    );
}

#[test]
fn domain_types_serde_roundtrip() {
    let mut punch_breakdown = BTreeMap::new();
    punch_breakdown.insert(PunchType::Jab, 12);
    punch_breakdown.insert(PunchType::Cross, 5);
    punch_breakdown.insert(PunchType::Hook, 3);
    punch_breakdown.insert(PunchType::Uppercut, 1);
    punch_breakdown.insert(PunchType::Body, 2);

    let metrics = RoundMetrics {
        round_id: "r1".to_string(),
        corner: Corner::Red,
        punch_total: 23,
        punches_per_min: 7.7,
        punch_breakdown,
        wrist_speed_avg_mps: 6.2,
        wrist_speed_max_mps: 11.4,
        speed_unit: "m/s".to_string(),
        distance_moved_m: 42.5,
        center_control_pct: 58.0,
        range_dist_pct: [20.0, 50.0, 30.0],
        guard_keep_pct: 81.5,
        guard_drop_count: 3,
        recoil_avg_ms: 280.0,
        slip_weave_count: 4,
        near_exchange_rate: 0.42,
        fatigue_delta_pct: Some(-4.5),
        offense_score: 76.0,
        defense_score: 78.0,
        total_score: 77.0,
        score_breakdown: serde_json::json!({ "exchange_rate": 24.0 }),
        confidence: ConfidenceLevel::High,
    };
    let json = serde_json::to_string(&metrics).unwrap();
    let decoded: RoundMetrics = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, metrics);

    let kp = Keypoint {
        x: 0.5,
        y: 0.4,
        conf: 0.95,
    };
    let frame = PoseFrame {
        frame_idx: 1,
        pts_ms: 17,
        persons: vec![DetectedPerson {
            corner: Some(Corner::Blue),
            track_id: 7,
            bbox: [0.1, 0.2, 0.3, 0.8],
            conf: 0.9,
            kpts: [kp; 17],
            smooth_kpts: [kp; 17],
        }],
    };
    let frame_json = serde_json::to_string(&frame).unwrap();
    let frame_decoded: PoseFrame = serde_json::from_str(&frame_json).unwrap();
    assert_eq!(frame_decoded, frame);

    let round = RoundSegment {
        id: "r1".to_string(),
        round_number: 1,
        label: "R1".to_string(),
        start_ms: 0,
        end_ms: 180_000,
        is_partial: true,
        detect_source: "audio_bell".to_string(),
        confidence: 0.92,
        corner_swapped: false,
    };
    let round_decoded: RoundSegment =
        serde_json::from_str(&serde_json::to_string(&round).unwrap()).unwrap();
    assert_eq!(round_decoded, round);

    let event = KeyEvent {
        id: "ev-1".to_string(),
        round_id: "r1".to_string(),
        corner: Corner::Red,
        event_type: "guard_drop".to_string(),
        start_ms: 1000,
        end_ms: 1200,
        peak_ms: 1100,
        metric_value: 0.18,
        severity: "medium".to_string(),
        summary_hint: "오른손 가드 드롭".to_string(),
        keyframe_path: None,
    };
    let event_decoded: KeyEvent =
        serde_json::from_str(&serde_json::to_string(&event).unwrap()).unwrap();
    assert_eq!(event_decoded, event);

    let date_src = DateSource::Filename;
    assert_eq!(
        serde_json::from_str::<DateSource>(&serde_json::to_string(&date_src).unwrap()).unwrap(),
        date_src
    );
    let stage = JobStage::TrackingPose;
    assert_eq!(
        serde_json::from_str::<JobStage>(&serde_json::to_string(&stage).unwrap()).unwrap(),
        stage
    );
    let provider = AiProviderType::Ollama;
    assert_eq!(
        serde_json::from_str::<AiProviderType>(&serde_json::to_string(&provider).unwrap()).unwrap(),
        provider
    );
}
