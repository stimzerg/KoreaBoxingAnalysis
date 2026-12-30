use boxing_domain::{
    ConfidenceLevel, Corner, DetectedPerson, Keypoint, Point2D, PoseFrame, PunchType,
    RingCalibration, RoundSegment,
};
use boxing_metrics::{
    compute_session_metrics, estimate_stance, smooth_pose_frames, Homography, OneEuroFilter,
    Stance, DEFAULT_RING_HEIGHT_M, DEFAULT_RING_WIDTH_M,
};

fn kpt(x: f32, y: f32) -> Keypoint {
    Keypoint { x, y, conf: 0.95 }
}

/// Builds an orthodox boxer facing right (+x) centered around `(base_x, foot_y)`
/// with body height ~400px (head top ~`foot_y - 400`, shoulders at `foot_y - 310`).
fn make_orthodox_person(
    corner: Corner,
    track_id: u32,
    base_x: f32,
    foot_y: f32,
    left_wrist: (f32, f32),
    right_wrist: (f32, f32),
    head_offset: (f32, f32),
) -> DetectedPerson {
    let sh_y = foot_y - 310.0;
    let hip_y = foot_y - 190.0;
    let knee_y = foot_y - 95.0;

    let left_sh = (base_x + 25.0, sh_y);
    let right_sh = (base_x - 25.0, sh_y);

    // Midpoint elbow slightly bent when guarding, straight when extended.
    let left_el = (
        (left_sh.0 + left_wrist.0) * 0.5,
        (left_sh.1 + left_wrist.1) * 0.5 + 8.0,
    );
    let right_el = (
        (right_sh.0 + right_wrist.0) * 0.5,
        (right_sh.1 + right_wrist.1) * 0.5 + 8.0,
    );

    let nose = (base_x + 12.0 + head_offset.0, foot_y - 355.0 + head_offset.1);
    let kpts = [
        kpt(nose.0, nose.1),                        // 0: nose
        kpt(nose.0 - 8.0, nose.1 - 10.0),           // 1: left_eye
        kpt(nose.0 + 8.0, nose.1 - 10.0),           // 2: right_eye
        kpt(nose.0 - 18.0, nose.1 - 6.0),           // 3: left_ear
        kpt(nose.0 + 18.0, nose.1 - 6.0),           // 4: right_ear
        kpt(left_sh.0, left_sh.1),                  // 5: left_shoulder (lead)
        kpt(right_sh.0, right_sh.1),                // 6: right_shoulder (rear)
        kpt(left_el.0, left_el.1),                  // 7: left_elbow
        kpt(right_el.0, right_el.1),                // 8: right_elbow
        kpt(left_wrist.0, left_wrist.1),            // 9: left_wrist
        kpt(right_wrist.0, right_wrist.1),          // 10: right_wrist
        kpt(base_x + 18.0, hip_y),                  // 11: left_hip
        kpt(base_x - 18.0, hip_y),                  // 12: right_hip
        kpt(base_x + 30.0, knee_y),                 // 13: left_knee
        kpt(base_x - 30.0, knee_y),                 // 14: right_knee
        kpt(base_x + 42.0, foot_y),                 // 15: left_ankle (lead foot)
        kpt(base_x - 42.0, foot_y),                 // 16: right_ankle (rear foot)
    ];

    DetectedPerson {
        corner: Some(corner),
        track_id,
        bbox: [base_x - 60.0, foot_y - 400.0, base_x + 60.0, foot_y],
        conf: 0.95,
        kpts,
        smooth_kpts: kpts,
    }
}

/// Builds a southpaw boxer facing left (-x) around `(base_x, foot_y)`.
fn make_southpaw_person(
    corner: Corner,
    track_id: u32,
    base_x: f32,
    foot_y: f32,
) -> DetectedPerson {
    let sh_y = foot_y - 310.0;
    let hip_y = foot_y - 190.0;
    let knee_y = foot_y - 95.0;
    let nose = (base_x - 12.0, foot_y - 355.0);
    let kpts = [
        kpt(nose.0, nose.1),
        kpt(nose.0 + 8.0, nose.1 - 10.0),
        kpt(nose.0 - 8.0, nose.1 - 10.0),
        kpt(nose.0 + 18.0, nose.1 - 6.0),
        kpt(nose.0 - 18.0, nose.1 - 6.0),
        kpt(base_x + 25.0, sh_y), // 5: left_shoulder (rear)
        kpt(base_x - 25.0, sh_y), // 6: right_shoulder (lead)
        kpt(base_x + 20.0, sh_y + 35.0),
        kpt(base_x - 30.0, sh_y + 30.0),
        kpt(base_x + 10.0, sh_y - 25.0),
        kpt(base_x - 38.0, sh_y - 25.0),
        kpt(base_x + 18.0, hip_y),
        kpt(base_x - 18.0, hip_y),
        kpt(base_x + 30.0, knee_y),
        kpt(base_x - 30.0, knee_y),
        kpt(base_x + 42.0, foot_y), // 15: left_ankle (rear)
        kpt(base_x - 42.0, foot_y), // 16: right_ankle (lead)
    ];

    DetectedPerson {
        corner: Some(corner),
        track_id,
        bbox: [base_x - 60.0, foot_y - 400.0, base_x + 60.0, foot_y],
        conf: 0.95,
        kpts,
        smooth_kpts: kpts,
    }
}

fn make_round(id: &str, round_number: u32, start_ms: u64, end_ms: u64) -> RoundSegment {
    RoundSegment {
        id: id.to_string(),
        round_number,
        label: format!("{round_number}R"),
        start_ms,
        end_ms,
        is_partial: false,
        detect_source: "manual".to_string(),
        confidence: 1.0,
        corner_swapped: false,
    }
}

fn sample_calibration() -> RingCalibration {
    RingCalibration {
        corners: [
            Point2D { x: 260.0, y: 260.0 },
            Point2D { x: 1020.0, y: 260.0 },
            Point2D { x: 1180.0, y: 660.0 },
            Point2D { x: 100.0, y: 660.0 },
        ],
        width_m: DEFAULT_RING_WIDTH_M,
        height_m: DEFAULT_RING_HEIGHT_M,
        red_post: Point2D { x: 260.0, y: 260.0 },
        blue_post: Point2D { x: 1180.0, y: 660.0 },
    }
}

#[test]
fn homography_maps_ring_corners_to_5_5m_square() {
    let corners = [
        Point2D { x: 260.0, y: 260.0 },
        Point2D { x: 1020.0, y: 260.0 },
        Point2D { x: 1180.0, y: 660.0 },
        Point2D { x: 100.0, y: 660.0 },
    ];
    let h = Homography::from_ring_corners(&corners, 5.5, 5.5).expect("valid trapezoid corners");
    let expected = [
        Point2D { x: 0.0, y: 0.0 },
        Point2D { x: 5.5, y: 0.0 },
        Point2D { x: 5.5, y: 5.5 },
        Point2D { x: 0.0, y: 5.5 },
    ];

    for (src, exp) in corners.iter().zip(expected.iter()) {
        let got = h.project(*src).expect("projection succeeds");
        let err = ((got.x - exp.x).powi(2) + (got.y - exp.y).powi(2)).sqrt();
        assert!(err < 1e-3, "corner {src:?} mapped to {got:?}, expected {exp:?} (err={err})");
    }

    // Collinear corners must return Err.
    let collinear = [
        Point2D { x: 0.0, y: 0.0 },
        Point2D { x: 100.0, y: 100.0 },
        Point2D { x: 200.0, y: 200.0 },
        Point2D { x: 300.0, y: 300.0 },
    ];
    assert!(Homography::from_ring_corners(&collinear, 5.5, 5.5).is_err());

    // Self-intersecting bowtie corners must return Err.
    let bowtie = [
        Point2D { x: 0.0, y: 0.0 },
        Point2D { x: 100.0, y: 100.0 },
        Point2D { x: 100.0, y: 0.0 },
        Point2D { x: 0.0, y: 100.0 },
    ];
    assert!(Homography::from_ring_corners(&bowtie, 5.5, 5.5).is_err());
}

#[test]
fn homography_none_falls_back_to_body_height_unit() {
    let mut frames = Vec::new();
    for i in 0..30u32 {
        let pts_ms = u64::from(i) * 33;
        let red = make_orthodox_person(
            Corner::Red,
            1,
            400.0,
            600.0,
            (450.0, 265.0),
            (395.0, 265.0),
            (0.0, 0.0),
        );
        let blue = make_southpaw_person(Corner::Blue, 2, 620.0, 600.0);
        frames.push(PoseFrame {
            frame_idx: i,
            pts_ms,
            persons: vec![red, blue],
        });
    }
    let rounds = vec![make_round("r1", 1, 0, 1000)];
    let out = compute_session_metrics(&frames, &rounds, None);
    assert_eq!(out.round_metrics.len(), 2);
    for rm in &out.round_metrics {
        assert_eq!(rm.speed_unit, "체고/s");
    }

    let calib = sample_calibration();
    let out_cal = compute_session_metrics(&frames, &rounds, Some(&calib));
    for rm in &out_cal.round_metrics {
        assert_eq!(rm.speed_unit, "m/s");
    }
}

fn variance(xs: &[f32]) -> f32 {
    let n = xs.len() as f32;
    let mean = xs.iter().sum::<f32>() / n;
    xs.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n
}

#[test]
fn one_euro_dampens_jitter_preserves_fast_punch() {
    let def = OneEuroFilter::default();
    assert!((def.min_cutoff - 1.2).abs() < 1e-6);
    assert!((def.beta - 0.05).abs() < 1e-6);

    let mut frames = Vec::new();
    let mut raw_idle_xs = Vec::new();
    let mut raw_xs = Vec::new();

    // 60 frames idle with high-frequency jitter, then a fast punch peaking at frame 65.
    let mut seed: u32 = 0x1234_5678;
    let mut next_jitter = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = (seed >> 16) as f32 / 65535.0; // [0, 1]
        (u * 2.0 - 1.0) * 6.0 // +/- 6px jitter
    };

    for i in 0..80u32 {
        let pts_ms = u64::from(i) * 33; // ~30 fps
        let punch_dx = match i {
            61 => 36.0,
            62 => 72.0,
            63 => 108.0,
            64 => 144.0,
            65 => 180.0, // true peak
            66 => 144.0,
            67 => 108.0,
            68 => 72.0,
            69 => 36.0,
            _ => 0.0,
        };
        let jitter = if i < 60 { next_jitter() } else { 0.0 };
        let wrist_x = 450.0 + punch_dx + jitter;
        if (10..60).contains(&i) {
            raw_idle_xs.push(wrist_x);
        }
        raw_xs.push(wrist_x);
        let person = make_orthodox_person(
            Corner::Red,
            1,
            400.0,
            600.0,
            (wrist_x, 265.0),
            (395.0, 265.0),
            (0.0, 0.0),
        );
        frames.push(PoseFrame {
            frame_idx: i,
            pts_ms,
            persons: vec![person],
        });
    }

    smooth_pose_frames(&mut frames);

    let smooth_idle_xs: Vec<f32> = frames[10..60]
        .iter()
        .map(|f| f.persons[0].smooth_kpts[9].x)
        .collect();
    let var_raw = variance(&raw_idle_xs);
    let var_smooth = variance(&smooth_idle_xs);
    let reduction = 1.0 - var_smooth / var_raw;
    assert!(
        reduction >= 0.60,
        "expected >= 60% variance reduction, got {:.1}% (raw={var_raw}, smooth={var_smooth})",
        reduction * 100.0
    );

    // Ensure raw kpts were preserved unmodified.
    for (i, frame) in frames.iter().enumerate() {
        assert!((frame.persons[0].kpts[9].x - raw_xs[i]).abs() < 1e-5);
    }

    let raw_peak_idx = 65usize;
    let smooth_peak_idx = frames
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            a.persons[0].smooth_kpts[9]
                .x
                .total_cmp(&b.persons[0].smooth_kpts[9].x)
        })
        .map(|(idx, _)| idx)
        .unwrap();
    let lag = smooth_peak_idx.abs_diff(raw_peak_idx);
    assert!(
        lag <= 2,
        "expected peak lag <= 2 frames, got {lag} (raw={raw_peak_idx}, smooth={smooth_peak_idx})"
    );
}

#[test]
fn punch_and_guard_drop_detection() {
    let mut frames = Vec::new();
    // 50 fps (20ms steps), 0..=1400ms.
    // Red (orthodox) throws 1 straight lead Jab peaking at 460ms,
    // retracting linearly over 450ms (460ms -> 910ms),
    // while right (rear/non-attacking) wrist drops below right shoulder (y=290 -> y=340)
    // for 0.20s (360ms..=560ms).
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0; // 290.0
    let left_sh_x = 425.0;
    let guard_lx = left_sh_x + 25.0; // 450.0 (ext ~ 35px)
    let guard_ly = sh_y - 25.0; // 265.0
    let peak_lx = left_sh_x + 165.0; // 590.0 (ext ~ 165px)
    let peak_ly = sh_y - 2.0; // 288.0 (straight shoulder level)

    for step in 0..=70u32 {
        let pts_ms = u64::from(step) * 20;
        let t = pts_ms as f32;

        let (lx, ly) = if (300..=460).contains(&pts_ms) {
            let alpha = (t - 300.0) / 160.0;
            (
                guard_lx + (peak_lx - guard_lx) * alpha,
                guard_ly + (peak_ly - guard_ly) * alpha,
            )
        } else if (460..=910).contains(&pts_ms) {
            let alpha = (t - 460.0) / 450.0;
            (
                peak_lx + (guard_lx - peak_lx) * alpha,
                peak_ly + (guard_ly - peak_ly) * alpha,
            )
        } else {
            (guard_lx, guard_ly)
        };

        // Non-attacking right wrist drops below shoulder (y > 290) for 200ms (360..=560ms).
        let ry = if (360..=560).contains(&pts_ms) {
            sh_y + 45.0
        } else {
            sh_y - 25.0
        };
        let rx = 395.0;

        let red = make_orthodox_person(Corner::Red, 1, 400.0, foot_y, (lx, ly), (rx, ry), (0.0, 0.0));
        // Blue positioned far enough to not confuse jab target, static guard.
        let blue = make_southpaw_person(Corner::Blue, 2, 700.0, foot_y);
        frames.push(PoseFrame {
            frame_idx: step,
            pts_ms,
            persons: vec![red, blue],
        });
    }

    let rounds = vec![make_round("r1", 1, 0, 1400)];
    let calib = sample_calibration();
    let out = compute_session_metrics(&frames, &rounds, Some(&calib));

    let red_m = out
        .round_metrics
        .iter()
        .find(|m| m.corner == Corner::Red)
        .expect("red metrics present");
    assert_eq!(red_m.punch_total, 1, "expected 1 punch, got {}", red_m.punch_total);
    assert_eq!(
        red_m.punch_breakdown.get(&PunchType::Jab).copied().unwrap_or(0),
        1,
        "expected 1 Jab, got {:?}",
        red_m.punch_breakdown
    );
    assert_eq!(
        red_m.guard_drop_count, 1,
        "expected 1 guard drop, got {}",
        red_m.guard_drop_count
    );

    let guard_drops: Vec<_> = out
        .key_events
        .iter()
        .filter(|e| e.corner == Corner::Red && e.event_type == "guard_drop")
        .collect();
    assert_eq!(guard_drops.len(), 1, "expected 1 guard_drop KeyEvent, got {guard_drops:?}");
    assert!(
        guard_drops[0].metric_value > 120.0,
        "expected guard_drop duration > 120ms, got {}",
        guard_drops[0].metric_value
    );

    let recoil_delays: Vec<_> = out
        .key_events
        .iter()
        .filter(|e| e.corner == Corner::Red && e.event_type == "recoil_delay")
        .collect();
    assert_eq!(
        recoil_delays.len(),
        1,
        "expected 1 recoil_delay KeyEvent, got {recoil_delays:?}"
    );
    assert!(
        recoil_delays[0].metric_value > 350.0,
        "expected recoil_delay > 350ms, got {}",
        recoil_delays[0].metric_value
    );
}

#[test]
fn scoring_formula_is_deterministic_and_matches_weights() {
    let mut frames = Vec::new();
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0;

    for step in 0..=80u32 {
        let pts_ms = u64::from(step) * 25; // 0..=2000ms
        // Throw a jab peaking at 500ms intersecting blue's expanded head/torso box.
        let (lx, ly) = if (350..=500).contains(&pts_ms) {
            let a = (pts_ms - 350) as f32 / 150.0;
            (450.0 + 165.0 * a, sh_y - 25.0 + 10.0 * a)
        } else if (500..=700).contains(&pts_ms) {
            let a = (pts_ms - 500) as f32 / 200.0;
            (615.0 - 165.0 * a, sh_y - 15.0 - 10.0 * a)
        } else {
            (450.0, sh_y - 25.0)
        };
        let red = make_orthodox_person(Corner::Red, 1, 430.0, foot_y, (lx, ly), (425.0, sh_y - 25.0), (0.0, 0.0));
        let blue_head_off = if (450..=750).contains(&pts_ms) {
            (0.0, 45.0) // slip/weave duck
        } else {
            (0.0, 0.0)
        };
        let mut blue = make_southpaw_person(Corner::Blue, 2, 610.0, foot_y);
        blue.kpts[0].y += blue_head_off.1;
        blue.smooth_kpts[0].y += blue_head_off.1;
        frames.push(PoseFrame {
            frame_idx: step,
            pts_ms,
            persons: vec![red, blue],
        });
    }

    let rounds = vec![make_round("r1", 1, 0, 2000)];
    let calib = sample_calibration();

    let out1 = compute_session_metrics(&frames, &rounds, Some(&calib));
    let out2 = compute_session_metrics(&frames, &rounds, Some(&calib));

    // Bit-identical JSON serialization across repeated runs.
    let j1_m = serde_json::to_string(&out1.round_metrics).unwrap();
    let j2_m = serde_json::to_string(&out2.round_metrics).unwrap();
    assert_eq!(j1_m, j2_m);
    let j1_e = serde_json::to_string(&out1.key_events).unwrap();
    let j2_e = serde_json::to_string(&out2.key_events).unwrap();
    assert_eq!(j1_e, j2_e);
    assert_eq!(out1.heatmap_grid_red, out2.heatmap_grid_red);
    assert_eq!(out1.heatmap_grid_blue, out2.heatmap_grid_blue);

    for rm in &out1.round_metrics {
        assert!((0.0..=100.0).contains(&rm.offense_score));
        assert!((0.0..=100.0).contains(&rm.defense_score));
        assert!((0.0..=100.0).contains(&rm.total_score));

        let off = &rm.score_breakdown["offense"];
        let expected_off = 0.30 * off["near_exchange_norm"].as_f64().unwrap()
            + 0.20 * off["diversity_entropy"].as_f64().unwrap()
            + 0.20 * off["activity_rate_norm"].as_f64().unwrap()
            + 0.15 * off["speed_recoil_norm"].as_f64().unwrap()
            + 0.15 * off["ring_control_norm"].as_f64().unwrap();
        assert!(
            (f64::from(rm.offense_score) - expected_off).abs() < 1e-3,
            "offense mismatch: {} vs {expected_off}",
            rm.offense_score
        );

        let def = &rm.score_breakdown["defense"];
        let expected_def = 0.30 * def["guard_keep_pct"].as_f64().unwrap()
            + 0.25 * def["evasion_norm"].as_f64().unwrap()
            + 0.25 * (100.0 - def["exposure_pct"].as_f64().unwrap())
            + 0.20 * (100.0 - def["corner_trapped_pct"].as_f64().unwrap());
        assert!(
            (f64::from(rm.defense_score) - expected_def).abs() < 1e-3,
            "defense mismatch: {} vs {expected_def}",
            rm.defense_score
        );

        let expected_total = 0.5 * f64::from(rm.offense_score) + 0.5 * f64::from(rm.defense_score);
        assert!(
            (f64::from(rm.total_score) - expected_total).abs() < 1e-3,
            "total mismatch: {} vs {expected_total}",
            rm.total_score
        );
    }
}

#[test]
fn fatigue_curve_compares_later_round_against_r1() {
    let mut frames = Vec::new();
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0;

    // Helper generating the exact same sequence of wrist positions, parameterized by step_ms.
    let mut push_round_poses = |start_ms: u64, step_ms: u64, base_idx: u32| {
        for i in 0..=40u32 {
            let pts_ms = start_ms + u64::from(i) * step_ms;
            let lx = if (10..=20).contains(&i) {
                450.0 + 160.0 * ((i - 10) as f32 / 10.0)
            } else if (20..=30).contains(&i) {
                610.0 - 160.0 * ((i - 20) as f32 / 10.0)
            } else {
                450.0
            };
            let red = make_orthodox_person(
                Corner::Red,
                1,
                400.0,
                foot_y,
                (lx, sh_y - 20.0),
                (395.0, sh_y - 25.0),
                (0.0, 0.0),
            );
            let blue = make_southpaw_person(Corner::Blue, 2, 700.0, foot_y);
            frames.push(PoseFrame {
                frame_idx: base_idx + i,
                pts_ms,
                persons: vec![red, blue],
            });
        }
    };

    // Round 1: step_ms = 20ms (0..=800ms)
    push_round_poses(0, 20, 0);
    // Round 2: step_ms = 25ms (2000..=3000ms) -> exact 20/25 = 0.80 speed (-20.0%)
    push_round_poses(2000, 25, 100);

    let rounds = vec![
        make_round("r1", 1, 0, 1000),
        make_round("r2", 2, 2000, 3200),
    ];
    let calib = sample_calibration();
    let out = compute_session_metrics(&frames, &rounds, Some(&calib));

    let r1_red = out
        .round_metrics
        .iter()
        .find(|m| m.round_id == "r1" && m.corner == Corner::Red)
        .unwrap();
    let r2_red = out
        .round_metrics
        .iter()
        .find(|m| m.round_id == "r2" && m.corner == Corner::Red)
        .unwrap();

    assert_eq!(r1_red.fatigue_delta_pct, None);
    let delta = r2_red.fatigue_delta_pct.expect("r2 has fatigue_delta_pct");
    assert!(
        (delta - (-20.0)).abs() < 0.5,
        "expected fatigue_delta_pct ≈ -20.0, got {delta}"
    );

    // Fatigue drop warning event should also be emitted for >= 15% drop.
    assert!(out
        .key_events
        .iter()
        .any(|e| e.round_id == "r2" && e.corner == Corner::Red && e.event_type == "fatigue_drop"));
}

#[test]
fn stance_estimation_distinguishes_orthodox_southpaw_and_unknown() {
    let frames = vec![PoseFrame {
        frame_idx: 0,
        pts_ms: 0,
        persons: vec![
            make_orthodox_person(
                Corner::Red,
                1,
                400.0,
                600.0,
                (450.0, 265.0),
                (395.0, 265.0),
                (0.0, 0.0),
            ),
            make_southpaw_person(Corner::Blue, 2, 700.0, 600.0),
        ],
    }];

    assert_eq!(estimate_stance(&frames, Corner::Red), Stance::Orthodox);
    assert_eq!(estimate_stance(&frames, Corner::Blue), Stance::Southpaw);
    assert_eq!(estimate_stance(&[], Corner::Red), Stance::Unknown);
}

#[test]
fn near_exchange_slip_combo_and_empty_inputs() {
    // Empty inputs do not panic.
    let empty = compute_session_metrics(&[], &[], None);
    assert!(empty.round_metrics.is_empty());
    assert!(empty.key_events.is_empty());

    // Two punches 500ms apart intersecting Blue's expanded head/torso bbox, with Blue slipping.
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0;
    let mut frames = Vec::new();
    for step in 0..=80u32 {
        let pts_ms = u64::from(step) * 20; // 0..=1600ms
        let punch_wave = |center: f32| -> f32 {
            let d = (pts_ms as f32 - center).abs();
            if d < 120.0 {
                1.0 - d / 120.0
            } else {
                0.0
            }
        };
        let ext = punch_wave(360.0).max(punch_wave(860.0));
        let lx = 450.0 + 160.0 * ext;
        let ly = sh_y - 20.0 + 5.0 * ext;
        let red = make_orthodox_person(
            Corner::Red,
            1,
            430.0,
            foot_y,
            (lx, ly),
            (425.0, sh_y - 25.0),
            (0.0, 0.0),
        );
        let mut blue = make_southpaw_person(Corner::Blue, 2, 620.0, foot_y);
        if (320..=620).contains(&pts_ms) {
            // Head slip by 45px (> 8% of 400px body height).
            blue.kpts[0].y += 45.0;
            blue.smooth_kpts[0].y += 45.0;
        }
        frames.push(PoseFrame {
            frame_idx: step,
            pts_ms,
            persons: vec![red, blue],
        });
    }

    let rounds = vec![make_round("r1", 1, 0, 1600)];
    let out = compute_session_metrics(&frames, &rounds, Some(&sample_calibration()));
    let red_m = out
        .round_metrics
        .iter()
        .find(|m| m.corner == Corner::Red)
        .unwrap();
    let blue_m = out
        .round_metrics
        .iter()
        .find(|m| m.corner == Corner::Blue)
        .unwrap();

    assert_eq!(red_m.punch_total, 2);
    assert!(red_m.near_exchange_rate > 90.0);
    assert!(blue_m.slip_weave_count >= 1);
    assert!(out
        .key_events
        .iter()
        .any(|e| e.corner == Corner::Red && e.event_type == "combo"));
    assert!(out
        .key_events
        .iter()
        .any(|e| e.corner == Corner::Red && e.event_type == "near_exchange"));
    assert!(out
        .key_events
        .iter()
        .any(|e| e.corner == Corner::Blue && e.event_type == "slip_weave"));
}

#[test]
fn exposure_pct_is_decoupled_from_guard_keep_pct() {
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0;

    // Case A: Blue holds guard UP (100%) with static head during Red's near-exchange jab.
    // Exposure must be > 0 (not equal to 100 - guard_keep_pct == 0).
    let mut frames_a = Vec::new();
    for step in 0..=60u32 {
        let pts_ms = u64::from(step) * 20; // 0..=1200ms
        let ext = {
            let d = (pts_ms as f32 - 500.0).abs();
            if d < 140.0 {
                1.0 - d / 140.0
            } else {
                0.0
            }
        };
        let lx = 450.0 + 165.0 * ext;
        let ly = sh_y - 20.0 + 5.0 * ext;
        let red = make_orthodox_person(
            Corner::Red,
            1,
            430.0,
            foot_y,
            (lx, ly),
            (425.0, sh_y - 25.0),
            (0.0, 0.0),
        );
        let blue = make_southpaw_person(Corner::Blue, 2, 620.0, foot_y);
        frames_a.push(PoseFrame {
            frame_idx: step,
            pts_ms,
            persons: vec![red, blue],
        });
    }
    let out_a = compute_session_metrics(
        &frames_a,
        &[make_round("r1", 1, 0, 1200)],
        Some(&sample_calibration()),
    );
    let blue_a = out_a
        .round_metrics
        .iter()
        .find(|m| m.corner == Corner::Blue)
        .unwrap();
    let def_a = &blue_a.score_breakdown["defense"];
    let exp_a = def_a["exposure_pct"].as_f64().unwrap();
    let eval_a = def_a["exposure_eval_frames"].as_u64().unwrap();
    assert!((blue_a.guard_keep_pct - 100.0).abs() < 1e-3);
    assert!(eval_a > 0);
    assert!(
        exp_a > 50.0,
        "expected static head under near-exchange to trigger exposure_pct > 50, got {exp_a}"
    );
    assert!(
        (exp_a - (100.0 - f64::from(blue_a.guard_keep_pct))).abs() > 10.0,
        "exposure_pct must be decoupled from 100 - guard_keep_pct"
    );

    // Case B: Red drops both hands below shoulders (guard_keep_pct == 0%), no opponent punches.
    // Exposure must remain 0.0 with exposure_eval_frames == 0.
    let mut frames_b = Vec::new();
    for step in 0..=20u32 {
        let pts_ms = u64::from(step) * 30;
        let red = make_orthodox_person(
            Corner::Red,
            1,
            430.0,
            foot_y,
            (455.0, sh_y + 60.0),
            (405.0, sh_y + 60.0),
            (0.0, 0.0),
        );
        let blue = make_southpaw_person(Corner::Blue, 2, 700.0, foot_y);
        frames_b.push(PoseFrame {
            frame_idx: step,
            pts_ms,
            persons: vec![red, blue],
        });
    }
    let out_b = compute_session_metrics(
        &frames_b,
        &[make_round("r1", 1, 0, 600)],
        Some(&sample_calibration()),
    );
    let red_b = out_b
        .round_metrics
        .iter()
        .find(|m| m.corner == Corner::Red)
        .unwrap();
    let def_b = &red_b.score_breakdown["defense"];
    assert!(red_b.guard_keep_pct.abs() < 1e-3);
    assert_eq!(def_b["exposure_eval_frames"].as_u64().unwrap(), 0);
    assert!(def_b["exposure_pct"].as_f64().unwrap().abs() < 1e-6);
}

#[test]
fn empty_and_zero_guard_corners_score_zero_defense() {
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0;

    // Case A: Blue completely absent.
    let mut frames_absent = Vec::new();
    for step in 0..=20u32 {
        let pts_ms = u64::from(step) * 30;
        let red = make_orthodox_person(
            Corner::Red,
            1,
            640.0,
            460.0,
            (690.0, 125.0),
            (635.0, 125.0),
            (0.0, 0.0),
        );
        frames_absent.push(PoseFrame {
            frame_idx: step,
            pts_ms,
            persons: vec![red],
        });
    }
    let out_a = compute_session_metrics(
        &frames_absent,
        &[make_round("r1", 1, 0, 600)],
        Some(&sample_calibration()),
    );
    let blue_a = out_a
        .round_metrics
        .iter()
        .find(|m| m.corner == Corner::Blue)
        .unwrap();
    assert_eq!(blue_a.offense_score, 0.0);
    assert_eq!(blue_a.defense_score, 0.0);
    assert_eq!(blue_a.total_score, 0.0);
    assert_eq!(blue_a.confidence, ConfidenceLevel::Low);
    assert_eq!(blue_a.score_breakdown["has_data"], false);

    // Case B: Blue present in center with valid ankles/bbox, but all arm/wrist keypoints occluded (conf=0).
    let mut frames_no_guard = Vec::new();
    for step in 0..=20u32 {
        let pts_ms = u64::from(step) * 30;
        let red = make_orthodox_person(
            Corner::Red,
            1,
            430.0,
            foot_y,
            (450.0, sh_y - 25.0),
            (425.0, sh_y - 25.0),
            (0.0, 0.0),
        );
        let mut blue = make_southpaw_person(Corner::Blue, 2, 640.0, 460.0);
        for idx in [5usize, 6, 7, 8, 9, 10] {
            blue.kpts[idx].conf = 0.0;
            blue.smooth_kpts[idx].conf = 0.0;
        }
        frames_no_guard.push(PoseFrame {
            frame_idx: step,
            pts_ms,
            persons: vec![red, blue],
        });
    }
    let out_b = compute_session_metrics(
        &frames_no_guard,
        &[make_round("r1", 1, 0, 600)],
        Some(&sample_calibration()),
    );
    let blue_b = out_b
        .round_metrics
        .iter()
        .find(|m| m.corner == Corner::Blue)
        .unwrap();
    assert_eq!(blue_b.score_breakdown["defense"]["guard_eval_frames"], 0);
    assert_eq!(blue_b.defense_score, 0.0);
    assert!(
        (blue_b.total_score - 0.5 * blue_b.offense_score).abs() < 1e-4,
        "expected total_score = 0.5 * offense_score when guard_eval_frames == 0"
    );
    assert_eq!(blue_b.confidence, ConfidenceLevel::Low);
}

#[test]
fn uncalibrated_floor_ignores_unassigned_persons_and_suppresses_corner_trapped() {
    let mut frames_base = Vec::new();
    let mut frames_with_spectators = Vec::new();
    for step in 0..=30u32 {
        let pts_ms = u64::from(step) * 30; // 0..=900ms (>= 500ms corner trap threshold)
        let red = make_orthodox_person(
            Corner::Red,
            1,
            400.0,
            600.0,
            (450.0, 265.0),
            (395.0, 265.0),
            (0.0, 0.0),
        );
        let blue = make_southpaw_person(Corner::Blue, 2, 600.0, 600.0);
        frames_base.push(PoseFrame {
            frame_idx: step,
            pts_ms,
            persons: vec![red.clone(), blue.clone()],
        });

        let mut spec1 = make_orthodox_person(
            Corner::Red,
            99,
            0.0,
            0.0,
            (0.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
        );
        spec1.corner = None;
        let mut spec2 = make_orthodox_person(
            Corner::Blue,
            100,
            3000.0,
            3000.0,
            (3000.0, 3000.0),
            (3000.0, 3000.0),
            (0.0, 0.0),
        );
        spec2.corner = None;
        frames_with_spectators.push(PoseFrame {
            frame_idx: step,
            pts_ms,
            persons: vec![red, blue, spec1, spec2],
        });
    }

    let rounds = vec![make_round("r1", 1, 0, 900)];
    let out_base = compute_session_metrics(&frames_base, &rounds, None);
    let out_spec = compute_session_metrics(&frames_with_spectators, &rounds, None);

    assert!(
        out_spec
            .key_events
            .iter()
            .all(|e| e.event_type != "corner_trapped"),
        "uncalibrated mode must not emit corner_trapped events"
    );
    assert_eq!(out_base.heatmap_grid_red, out_spec.heatmap_grid_red);
    assert_eq!(out_base.heatmap_grid_blue, out_spec.heatmap_grid_blue);
    for rm in &out_spec.round_metrics {
        assert_eq!(rm.score_breakdown["defense"]["corner_trapped_pct"], 0.0);
    }
}

#[test]
fn missing_floor_point_does_not_teleport_to_origin() {
    // Center of sample_calibration trapezoid is around (640, 460).
    let mut frames = Vec::new();
    let total_steps = 10u32;
    for step in 0..total_steps {
        let pts_ms = u64::from(step) * 50;
        let mut red = make_orthodox_person(
            Corner::Red,
            1,
            640.0,
            460.0,
            (690.0, 125.0),
            (635.0, 125.0),
            (0.0, 0.0),
        );
        if step == 5 {
            // Invalidate ankles and bbox on one frame.
            red.kpts[15].conf = 0.0;
            red.kpts[16].conf = 0.0;
            red.smooth_kpts[15].conf = 0.0;
            red.smooth_kpts[16].conf = 0.0;
            red.bbox = [0.0, 0.0, 0.0, 0.0];
        }
        let blue = make_southpaw_person(Corner::Blue, 2, 760.0, 460.0);
        frames.push(PoseFrame {
            frame_idx: step,
            pts_ms,
            persons: vec![red, blue],
        });
    }

    let out = compute_session_metrics(
        &frames,
        &[make_round("r1", 1, 0, 500)],
        Some(&sample_calibration()),
    );
    let red_m = out
        .round_metrics
        .iter()
        .find(|m| m.corner == Corner::Red)
        .unwrap();

    assert!(
        red_m.distance_moved_m < 1e-3,
        "missing floor frame must not teleport to origin (distance_moved_m={})",
        red_m.distance_moved_m
    );
    assert!(
        red_m.center_control_pct > 99.0,
        "missing floor frame must be excluded from center_control_pct denominator, got {}",
        red_m.center_control_pct
    );
    let red_heatmap_sum: u32 = out
        .heatmap_grid_red
        .iter()
        .flat_map(|row| row.iter())
        .sum();
    assert_eq!(red_heatmap_sum, total_steps - 1);
    assert_eq!(out.heatmap_grid_red[0][0], 0);
}

#[test]
fn single_punch_type_diversity_entropy_is_not_negative_zero() {
    let mut breakdown = std::collections::BTreeMap::new();
    breakdown.insert(PunchType::Body, 7u32);
    let score = boxing_metrics::compute_scores(&boxing_metrics::scoring::ScoreInputs {
        has_data: true,
        guard_eval_frames: 10,
        exposure_eval_frames: 0,
        near_exchange_rate: 0.0,
        punch_total: 7,
        punch_breakdown: &breakdown,
        punches_per_min: 16.8,
        wrist_speed_avg: 1.0,
        speed_is_calibrated: false,
        recoil_avg_ms: 400.0,
        center_control_pct: 0.0,
        guard_keep_pct: 0.0,
        slip_weave_count: 0,
        opp_punch_total: 0,
        exposure_pct: 0.0,
        corner_trapped_pct: 0.0,
    });
    let div = score.score_breakdown["offense"]["diversity_entropy"]
        .as_f64()
        .expect("diversity_entropy must be a number");
    assert_eq!(div, 0.0);
    assert!(
        !div.is_sign_negative(),
        "diversity_entropy must be +0.0, got {div:?}"
    );
}

#[test]
fn hanging_arm_is_rejected_while_outward_body_shot_is_classified_as_body() {
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0; // 290.0, hip_y = 410.0 (torso_h = 120.0)
    let left_sh_x = 425.0;

    // Case A: arm swings straight downward (dx ~ 10px, dy = 110px > 0.55 * 120 = 66px) -> rejected.
    let mut frames_hang = Vec::new();
    for step in 0..=40u32 {
        let pts_ms = u64::from(step) * 30;
        let alpha = {
            let d = (pts_ms as f32 - 540.0).abs();
            if d < 180.0 { 1.0 - d / 180.0 } else { 0.0 }
        };
        let lx = left_sh_x + 10.0;
        let ly = sh_y + 10.0 + 100.0 * alpha;
        let red = make_orthodox_person(Corner::Red, 1, 400.0, foot_y, (lx, ly), (395.0, sh_y - 10.0), (0.0, 0.0));
        let blue = make_southpaw_person(Corner::Blue, 2, 750.0, foot_y);
        frames_hang.push(PoseFrame { frame_idx: step, pts_ms, persons: vec![red, blue] });
    }
    let out_hang = compute_session_metrics(&frames_hang, &[make_round("r1", 1, 0, 1200)], Some(&sample_calibration()));
    let red_hang = out_hang.round_metrics.iter().find(|m| m.corner == Corner::Red).unwrap();
    assert_eq!(red_hang.punch_total, 0, "hanging arm must not be counted as a punch");

    // Case B: outward body shot (dx = 125px, dy = 70px > 0.45 * 120 = 54px, dx >= 0.85 * dy) -> Body.
    let mut frames_body = Vec::new();
    for step in 0..=40u32 {
        let pts_ms = u64::from(step) * 30;
        let alpha = {
            let d = (pts_ms as f32 - 540.0).abs();
            if d < 180.0 { 1.0 - d / 180.0 } else { 0.0 }
        };
        let lx = left_sh_x + 25.0 + 100.0 * alpha;
        let ly = sh_y - 10.0 + 80.0 * alpha; // peaks at sh_y + 70 (+0.58 * torso_h)
        let red = make_orthodox_person(Corner::Red, 1, 400.0, foot_y, (lx, ly), (395.0, sh_y - 10.0), (0.0, 0.0));
        let blue = make_southpaw_person(Corner::Blue, 2, 750.0, foot_y);
        frames_body.push(PoseFrame { frame_idx: step, pts_ms, persons: vec![red, blue] });
    }
    let out_body = compute_session_metrics(&frames_body, &[make_round("r1", 1, 0, 1200)], Some(&sample_calibration()));
    let red_body = out_body.round_metrics.iter().find(|m| m.corner == Corner::Red).unwrap();
    assert_eq!(red_body.punch_total, 1);
    assert_eq!(red_body.punch_breakdown.get(&PunchType::Body).copied().unwrap_or(0), 1);
}

#[test]
fn elevated_camera_high_guard_keeps_100_pct_while_dropped_guard_triggers_drop() {
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0; // 290.0, hip_y = 410.0 (torso_h = 120.0)

    // Case A: Hands at +0.18 * torso_h (21.6px below shoulder) with elbows clearly lower (wr.y < el.y).
    let mut frames_high = Vec::new();
    for step in 0..=30u32 {
        let pts_ms = u64::from(step) * 30;
        let mut red = make_orthodox_person(
            Corner::Red,
            1,
            400.0,
            foot_y,
            (450.0, sh_y + 21.6),
            (395.0, sh_y + 21.6),
            (0.0, 0.0),
        );
        // Realistic elbow below wrist when hands are raised to guard chin/cheeks
        red.kpts[7].y = sh_y + 65.0;
        red.smooth_kpts[7].y = sh_y + 65.0;
        red.kpts[8].y = sh_y + 65.0;
        red.smooth_kpts[8].y = sh_y + 65.0;
        let blue = make_southpaw_person(Corner::Blue, 2, 750.0, foot_y);
        frames_high.push(PoseFrame { frame_idx: step, pts_ms, persons: vec![red, blue] });
    }
    let out_high = compute_session_metrics(&frames_high, &[make_round("r1", 1, 0, 900)], Some(&sample_calibration()));
    let red_high = out_high.round_metrics.iter().find(|m| m.corner == Corner::Red).unwrap();
    assert!((red_high.guard_keep_pct - 100.0).abs() < 1e-3, "got {}", red_high.guard_keep_pct);
    assert_eq!(red_high.guard_drop_count, 0);

    // Case B: Rear wrist drops to +0.45 * torso_h (54px below shoulder, below elbow) during jab.
    let mut frames_drop = Vec::new();
    for step in 0..=60u32 {
        let pts_ms = u64::from(step) * 20;
        let alpha = {
            let d = (pts_ms as f32 - 500.0).abs();
            if d < 160.0 { 1.0 - d / 160.0 } else { 0.0 }
        };
        let lx = 450.0 + 150.0 * alpha;
        let ly = sh_y - 10.0 + 10.0 * alpha;
        let ry = if (340..=600).contains(&pts_ms) { sh_y + 54.0 } else { sh_y - 10.0 };
        let red = make_orthodox_person(Corner::Red, 1, 400.0, foot_y, (lx, ly), (395.0, ry), (0.0, 0.0));
        let blue = make_southpaw_person(Corner::Blue, 2, 750.0, foot_y);
        frames_drop.push(PoseFrame { frame_idx: step, pts_ms, persons: vec![red, blue] });
    }
    let out_drop = compute_session_metrics(&frames_drop, &[make_round("r1", 1, 0, 1200)], Some(&sample_calibration()));
    let red_drop = out_drop.round_metrics.iter().find(|m| m.corner == Corner::Red).unwrap();
    assert_eq!(red_drop.punch_total, 1);
    assert_eq!(red_drop.guard_drop_count, 1);
}

#[test]
fn bladed_stance_defender_registers_near_exchange_while_distant_punch_does_not() {
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0;

    let build_scene = |blue_x: f32| {
        let mut frames = Vec::new();
        for step in 0..=8u32 {
            let pts_ms = u64::from(step) * 200; // 5fps cadence
            let alpha = match step {
                3 => 1.0, // peak at 600ms
                _ => 0.0,
            };
            let lx = 450.0 + 160.0 * alpha; // peaks at x=610
            let ly = sh_y + 10.0;
            let red = make_orthodox_person(Corner::Red, 1, 425.0, foot_y, (lx, ly), (400.0, sh_y - 15.0), (0.0, 0.0));
            // Collapse defender head/shoulder/hip X tightly to simulate a bladed side-on stance.
            let mut blue = make_southpaw_person(Corner::Blue, 2, blue_x, foot_y);
            for i in [0, 1, 2, 3, 4, 5, 6, 11, 12] {
                blue.kpts[i].x = blue_x;
                blue.smooth_kpts[i].x = blue_x;
            }
            frames.push(PoseFrame { frame_idx: step, pts_ms, persons: vec![red, blue] });
        }
        compute_session_metrics(&frames, &[make_round("r1", 1, 0, 1600)], Some(&sample_calibration()))
    };

    // Defender at x=665 (55px away from x=610 punch peak; min hw floor = 400*0.16 = 64px).
    let out_close = build_scene(665.0);
    let red_close = out_close.round_metrics.iter().find(|m| m.corner == Corner::Red).unwrap();
    assert_eq!(red_close.punch_total, 1);
    assert!(red_close.near_exchange_rate > 90.0, "expected near_exchange hit, got {}", red_close.near_exchange_rate);

    // Distant shadow punch (defender at x=900).
    let out_far = build_scene(900.0);
    let red_far = out_far.round_metrics.iter().find(|m| m.corner == Corner::Red).unwrap();
    assert_eq!(red_far.punch_total, 1);
    assert!(red_far.near_exchange_rate.abs() < 1e-3, "distant punch must not register near_exchange");
}

#[test]
fn distant_slow_and_teleport_false_punches_are_rejected_and_occlusion_recoil_suppressed() {
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0;

    // 1. Out-of-range punch (Blue at x=1050, distance = 650/400 = 1.625 bh > 1.35) -> rejected.
    let mut frames_far = Vec::new();
    for step in 0..=10u32 {
        let pts_ms = u64::from(step) * 125;
        let ext = if step == 4 { 1.0 } else { 0.0 };
        let red = make_orthodox_person(
            Corner::Red,
            1,
            400.0,
            foot_y,
            (450.0 + 160.0 * ext, sh_y + 10.0),
            (395.0, sh_y - 15.0),
            (0.0, 0.0),
        );
        let blue = make_southpaw_person(Corner::Blue, 2, 1050.0, foot_y);
        frames_far.push(PoseFrame {
            frame_idx: step,
            pts_ms,
            persons: vec![red, blue],
        });
    }
    let out_far = compute_session_metrics(&frames_far, &[make_round("r1", 1, 0, 1500)], None);
    let red_far = out_far.round_metrics.iter().find(|m| m.corner == Corner::Red).unwrap();
    assert_eq!(red_far.punch_total, 0, "out-of-range shadow punch must be rejected");

    // 2. Occlusion immediately after peak (gap > 350ms) -> no fake recoil_delay event.
    let mut frames_occ = Vec::new();
    for (idx, pts_ms) in [0u64, 125, 250, 375, 500, 1100, 1225].into_iter().enumerate() {
        let ext = if pts_ms == 375 { 1.0 } else { 0.0 };
        let red = make_orthodox_person(
            Corner::Red,
            1,
            420.0,
            foot_y,
            (450.0 + 160.0 * ext, sh_y + 5.0),
            (395.0, sh_y - 15.0),
            (0.0, 0.0),
        );
        let blue = make_southpaw_person(Corner::Blue, 2, 680.0, foot_y);
        frames_occ.push(PoseFrame {
            frame_idx: idx as u32,
            pts_ms,
            persons: vec![red, blue],
        });
    }
    let out_occ = compute_session_metrics(&frames_occ, &[make_round("r1", 1, 0, 1500)], None);
    assert!(
        !out_occ
            .key_events
            .iter()
            .any(|e| e.corner == Corner::Red && e.event_type == "recoil_delay"),
        "occlusion gap must not emit fake recoil_delay: {:?}",
        out_occ.key_events
    );
}

#[test]
fn swept_fast_punch_registers_near_exchange_and_recoil_peak_is_midpoint() {
    let foot_y = 600.0;
    let sh_y = foot_y - 310.0;
    let mut frames = Vec::new();
    // Red extends across Blue's torso between steps (step 2 x=460 -> step 3 x=710 skipping Blue box center ~620).
    // Holds extended through 375..=900ms so recoil_delay fires with peak_ms at mid-retraction.
    for (i, (pts_ms, lx)) in [
        (0u64, 450.0f32),
        (125, 450.0),
        (250, 460.0),
        (375, 710.0),
        (500, 705.0),
        (625, 695.0),
        (750, 685.0),
        (875, 675.0),
        (1000, 450.0),
    ]
    .into_iter()
    .enumerate()
    {
        let red = make_orthodox_person(
            Corner::Red,
            1,
            430.0,
            foot_y,
            (lx, sh_y + 10.0),
            (400.0, sh_y - 15.0),
            (0.0, 0.0),
        );
        let blue = make_southpaw_person(Corner::Blue, 2, 620.0, foot_y);
        frames.push(PoseFrame {
            frame_idx: i as u32,
            pts_ms,
            persons: vec![red, blue],
        });
    }
    let out = compute_session_metrics(&frames, &[make_round("r1", 1, 0, 1200)], None);
    let red_m = out.round_metrics.iter().find(|m| m.corner == Corner::Red).unwrap();
    assert_eq!(red_m.punch_total, 1);
    assert!(
        red_m.near_exchange_rate > 90.0,
        "swept punch crossing defender torso should trigger near_exchange, got {}",
        red_m.near_exchange_rate
    );
    let rd = out
        .key_events
        .iter()
        .find(|e| e.corner == Corner::Red && e.event_type == "recoil_delay")
        .expect("expected recoil_delay event");
    assert!(
        rd.peak_ms > rd.start_ms && rd.peak_ms < rd.end_ms,
        "recoil_delay peak_ms should be mid-retraction, got {:?}",
        rd
    );
}
