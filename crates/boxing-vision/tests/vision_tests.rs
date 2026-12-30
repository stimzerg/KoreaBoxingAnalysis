use boxing_domain::{
    Corner, DetectedPerson, Keypoint, Point2D, PoseFrame, RingCalibration, RoundSegment,
};
use boxing_vision::{
    ankle_midpoint, appearance_distance, assign_corners_and_backpropagate,
    extract_appearance_embed, filter_inside_ring, parse_yolo11_output_with_nms,
    parse_yolo26_output, point_in_polygon, swap_corners_in_frames, AppearanceEmbed,
    FighterTracker, MockPoseDetector, PoseDetector,
};

fn make_kpts(ankle_l: (f32, f32, f32), ankle_r: (f32, f32, f32)) -> [Keypoint; 17] {
    let mut kpts = [Keypoint {
        x: 0.0,
        y: 0.0,
        conf: 0.9,
    }; 17];
    kpts[15] = Keypoint {
        x: ankle_l.0,
        y: ankle_l.1,
        conf: ankle_l.2,
    };
    kpts[16] = Keypoint {
        x: ankle_r.0,
        y: ankle_r.1,
        conf: ankle_r.2,
    };
    kpts
}

fn make_person(
    track_id: u32,
    bbox: [f32; 4],
    conf: f32,
    ankle_l: (f32, f32, f32),
    ankle_r: (f32, f32, f32),
) -> DetectedPerson {
    let kpts = make_kpts(ankle_l, ankle_r);
    DetectedPerson {
        corner: None,
        track_id,
        bbox,
        conf,
        kpts,
        smooth_kpts: kpts,
    }
}

fn make_embed(
    head: Vec<f32>,
    legs: Vec<f32>,
    gloves: Vec<f32>,
    torso: Vec<f32>,
    height_ratio: f32,
) -> AppearanceEmbed {
    AppearanceEmbed {
        head_lab: head,
        legs_lab: legs,
        gloves_lab: gloves,
        torso_lab: torso,
        height_ratio,
    }
}

#[test]
fn parse_yolo26_and_yolo11_outputs() {
    let scale = 0.5_f32;
    let pad = (10.0_f32, 20.0_f32);

    // YOLO26 end-to-end: (1, 2, 57) -> [x1, y1, x2, y2, score, class, 17 * (x, y, conf)]
    let mut yolo26 = vec![0.0_f32; 2 * 57];
    // Det 0: valid person
    yolo26[0] = 60.0; // (60 - 10) / 0.5 = 100
    yolo26[1] = 70.0; // (70 - 20) / 0.5 = 100
    yolo26[2] = 160.0; // (160 - 10) / 0.5 = 300
    yolo26[3] = 270.0; // (270 - 20) / 0.5 = 500
    yolo26[4] = 0.92;
    yolo26[5] = 0.0; // person class
    for k in 0..17 {
        let base = 6 + k * 3;
        yolo26[base] = 110.0 + k as f32; // (110 + k - 10) / 0.5 = 200 + 2k
        yolo26[base + 1] = 80.0 + k as f32 * 2.0; // (80 + 2k - 20) / 0.5 = 120 + 4k
        yolo26[base + 2] = 0.85;
    }
    // Det 1: below conf threshold
    yolo26[57] = 100.0;
    yolo26[58] = 100.0;
    yolo26[59] = 200.0;
    yolo26[60] = 300.0;
    yolo26[61] = 0.15;
    yolo26[62] = 0.0;

    let dets26 = parse_yolo26_output(&yolo26, 2, scale, pad, 0.5);
    assert_eq!(dets26.len(), 1);
    assert!((dets26[0].bbox[0] - 100.0).abs() < 1e-3);
    assert!((dets26[0].bbox[1] - 100.0).abs() < 1e-3);
    assert!((dets26[0].bbox[2] - 300.0).abs() < 1e-3);
    assert!((dets26[0].bbox[3] - 500.0).abs() < 1e-3);
    assert!((dets26[0].conf - 0.92).abs() < 1e-5);
    assert!((dets26[0].kpts[0].x - 200.0).abs() < 1e-3);
    assert!((dets26[0].kpts[0].y - 120.0).abs() < 1e-3);
    assert!((dets26[0].kpts[16].x - 232.0).abs() < 1e-3);
    assert!((dets26[0].kpts[16].y - 184.0).abs() < 1e-3);

    // YOLO11: (1, 56, 8400) channel-first [cx, cy, w, h, score, 17 * (x, y, conf)]
    let num_anchors = 8400_usize;
    let mut yolo11 = vec![0.0_f32; 56 * num_anchors];
    let set_anchor = |buf: &mut [f32], a: usize, cx: f32, cy: f32, w: f32, h: f32, score: f32| {
        buf[a] = cx;
        buf[num_anchors + a] = cy;
        buf[2 * num_anchors + a] = w;
        buf[3 * num_anchors + a] = h;
        buf[4 * num_anchors + a] = score;
        for k in 0..17 {
            let c = 5 + k * 3;
            buf[c * num_anchors + a] = cx + k as f32;
            buf[(c + 1) * num_anchors + a] = cy;
            buf[(c + 2) * num_anchors + a] = 0.8;
        }
    };
    // Anchor 10: high-conf person 1
    set_anchor(&mut yolo11, 10, 110.0, 170.0, 100.0, 200.0, 0.95);
    // Anchor 11: overlapping duplicate of person 1 (lower conf -> suppressed by NMS)
    set_anchor(&mut yolo11, 11, 112.0, 172.0, 100.0, 200.0, 0.70);
    // Anchor 200: distinct person 2
    set_anchor(&mut yolo11, 200, 310.0, 170.0, 80.0, 180.0, 0.88);
    // Anchor 300: degenerate NaN bbox (safely skipped)
    yolo11[300] = f32::NAN;
    yolo11[4 * num_anchors + 300] = 0.99;

    let dets11 = parse_yolo11_output_with_nms(&yolo11, num_anchors, scale, pad, 0.5, 0.5);
    assert_eq!(dets11.len(), 2);
    assert!((dets11[0].conf - 0.95).abs() < 1e-5);
    // (110 - 50 - 10) / 0.5 = 100, (170 - 100 - 20) / 0.5 = 100, x2 = 300, y2 = 500
    assert!((dets11[0].bbox[0] - 100.0).abs() < 1e-3);
    assert!((dets11[0].bbox[1] - 100.0).abs() < 1e-3);
    assert!((dets11[0].bbox[2] - 300.0).abs() < 1e-3);
    assert!((dets11[0].bbox[3] - 500.0).abs() < 1e-3);
    assert!((dets11[0].kpts[16].x - ((110.0 + 16.0 - 10.0) / 0.5)).abs() < 1e-3);
    assert!((dets11[1].conf - 0.88).abs() < 1e-5);

    // Ensure non-finite scale safely yields empty output
    assert!(parse_yolo26_output(&yolo26, 2, 0.0, pad, 0.5).is_empty());
    assert!(parse_yolo11_output_with_nms(&yolo11, num_anchors, f32::NAN, pad, 0.5, 0.5).is_empty());

    // Ensure PoseDetector trait works with MockPoseDetector
    let mut mock = MockPoseDetector::new("mock-pose", vec![dets26.clone()]);
    assert_eq!(mock.model_id(), "mock-pose");
    let frame_dets = mock.detect(&[], 0, 0).expect("mock detect succeeds");
    assert_eq!(frame_dets.len(), 1);
}

#[test]
fn filter_inside_ring_drops_apron_spectator_overlapping_rope() {
    let poly = [
        Point2D { x: 100.0, y: 200.0 },
        Point2D { x: 500.0, y: 200.0 },
        Point2D { x: 560.0, y: 450.0 },
        Point2D { x: 40.0, y: 450.0 },
    ];

    // Fighter 1: inside canvas
    let f1 = make_person(
        1,
        [180.0, 140.0, 250.0, 360.0],
        0.95,
        (205.0, 355.0, 0.9),
        (225.0, 355.0, 0.9),
    );
    // Fighter 2: inside canvas (ankles occluded -> falls back to bbox bottom midpoint inside ring)
    let f2 = make_person(
        2,
        [340.0, 150.0, 410.0, 380.0],
        0.91,
        (0.0, 0.0, 0.05),
        (0.0, 0.0, 0.05),
    );
    // Spectator on apron: upper torso overlaps ring polygon, but ankles are outside below y=450
    let apron = make_person(
        3,
        [240.0, 230.0, 320.0, 490.0],
        0.89,
        (265.0, 485.0, 0.9),
        (295.0, 485.0, 0.9),
    );
    // Degenerate NaN person: dropped safely
    let mut bad = make_person(
        4,
        [f32::NAN, 100.0, 200.0, 300.0],
        0.9,
        (f32::NAN, 300.0, 0.9),
        (200.0, 300.0, 0.9),
    );
    bad.bbox = [f32::NAN, 0.0, 0.0, 0.0];

    assert_eq!(ankle_midpoint(&f1), Some((215.0, 355.0)));
    assert_eq!(ankle_midpoint(&f2), Some((375.0, 380.0)));
    assert_eq!(ankle_midpoint(&bad), None);
    assert!(point_in_polygon((215.0, 355.0), &poly));
    assert!(!point_in_polygon((280.0, 485.0), &poly));
    assert!(!point_in_polygon((f32::NAN, 300.0), &poly));

    let kept = filter_inside_ring(vec![f1, f2, apron, bad], &poly);
    let ids: Vec<u32> = kept.iter().map(|p| p.track_id).collect();
    assert_eq!(ids, vec![1, 2]);
}

#[test]
fn appearance_distance_prefers_headgear_socks_gloves_over_identical_black_torso() {
    let black_torso = vec![0.9, 0.1, 0.0];
    let red_head = vec![1.0, 0.0, 0.0];
    let blue_head = vec![0.0, 1.0, 0.0];
    let white_legs = vec![1.0, 0.0, 0.0];
    let black_legs = vec![0.0, 1.0, 0.0];
    let red_gloves = vec![1.0, 0.0, 0.0];
    let blue_gloves = vec![0.0, 1.0, 0.0];

    let anchor = make_embed(
        red_head.clone(),
        white_legs.clone(),
        red_gloves.clone(),
        black_torso.clone(),
        0.60,
    );
    let same_fighter = make_embed(
        vec![0.95, 0.05, 0.0],
        vec![0.95, 0.05, 0.0],
        vec![0.95, 0.05, 0.0],
        black_torso.clone(),
        0.60,
    );
    let other_same_torso = make_embed(
        blue_head.clone(),
        black_legs.clone(),
        blue_gloves.clone(),
        black_torso.clone(),
        0.60,
    );

    let d_same = appearance_distance(&anchor, &same_fighter);
    let d_other = appearance_distance(&anchor, &other_same_torso);
    assert!(
        d_same < 0.25,
        "expected same fighter distance to be small, got {d_same}"
    );
    assert!(
        d_other > 0.85,
        "expected different head/legs/gloves distance > 0.85, got {d_other}"
    );
    assert!(d_same * 3.0 < d_other);

    // Check exact component weights: head 0.40 + legs 0.30 + gloves 0.20 + torso 0.05 + height 0.05
    let e_base = make_embed(
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        1.0,
    );
    let e_head = make_embed(
        vec![0.0, 1.0],
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        1.0,
    );
    let e_legs = make_embed(
        vec![1.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        1.0,
    );
    let e_gloves = make_embed(
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 0.0],
        1.0,
    );
    let e_torso = make_embed(
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        vec![0.0, 1.0],
        1.0,
    );
    assert!((appearance_distance(&e_base, &e_head) - 0.40).abs() < 1e-4);
    assert!((appearance_distance(&e_base, &e_legs) - 0.30).abs() < 1e-4);
    assert!((appearance_distance(&e_base, &e_gloves) - 0.20).abs() < 1e-4);
    assert!((appearance_distance(&e_base, &e_torso) - 0.05).abs() < 1e-4);

    let e_all_diff = make_embed(
        vec![0.0, 1.0],
        vec![0.0, 1.0],
        vec![0.0, 1.0],
        vec![0.0, 1.0],
        0.0,
    );
    assert!((appearance_distance(&e_base, &e_all_diff) - 1.0).abs() < 1e-4);

    // Smoke-test RGB crop extraction helper
    let rgb = vec![180_u8; 64 * 64 * 3];
    let p = make_person(
        1,
        [10.0, 5.0, 50.0, 60.0],
        0.9,
        (22.0, 58.0, 0.9),
        (38.0, 58.0, 0.9),
    );
    let emb = extract_appearance_embed(&rgb, 64, 64, &p);
    assert!(!emb.head_lab.is_empty());
    assert!(emb.height_ratio > 0.0 && emb.height_ratio <= 1.0);
}

#[test]
fn clinch_freezes_appearance_update_and_handles_rope_gap() {
    let mut tracker = FighterTracker::new();

    let red_emb = make_embed(
        vec![1.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0],
        vec![0.5, 0.5, 0.0],
        0.60,
    );
    let blue_emb = make_embed(
        vec![0.0, 1.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.5, 0.5, 0.0],
        0.58,
    );
    // Corrupted / contaminated embedding during clinch (swapped/mixed)
    let corrupt_a = make_embed(
        vec![0.0, 1.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.5, 0.5, 0.0],
        0.60,
    );
    let corrupt_b = make_embed(
        vec![1.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0],
        vec![0.5, 0.5, 0.0],
        0.58,
    );

    // Frame 0-1: clearly separated fighters
    let out0 = tracker.step(
        0,
        0,
        vec![
            make_person(0, [100.0, 100.0, 180.0, 300.0], 0.95, (125.0, 295.0, 0.9), (155.0, 295.0, 0.9)),
            make_person(0, [300.0, 100.0, 380.0, 300.0], 0.95, (325.0, 295.0, 0.9), (355.0, 295.0, 0.9)),
        ],
        &[red_emb.clone(), blue_emb.clone()],
    );
    assert_eq!(out0.len(), 2);
    let id_red = out0[0].track_id;
    let id_blue = out0[1].track_id;
    assert_ne!(id_red, id_blue);

    let out1 = tracker.step(
        1,
        67,
        vec![
            make_person(0, [130.0, 100.0, 210.0, 300.0], 0.95, (155.0, 295.0, 0.9), (185.0, 295.0, 0.9)),
            make_person(0, [270.0, 100.0, 350.0, 300.0], 0.95, (295.0, 295.0, 0.9), (325.0, 295.0, 0.9)),
        ],
        &[red_emb.clone(), blue_emb.clone()],
    );
    assert_eq!(out1[0].track_id, id_red);
    assert_eq!(out1[1].track_id, id_blue);

    // Frames 2..=6: clinch (IoU > 0.45) for 5 frames with heavily corrupted embeddings
    for i in 0..5_u32 {
        let frame_idx = 2 + i;
        let out = tracker.step(
            frame_idx,
            frame_idx as u64 * 67,
            vec![
                make_person(0, [200.0, 100.0, 280.0, 300.0], 0.90, (220.0, 295.0, 0.9), (260.0, 295.0, 0.9)),
                make_person(0, [215.0, 102.0, 295.0, 302.0], 0.89, (235.0, 297.0, 0.9), (275.0, 297.0, 0.9)),
            ],
            &[corrupt_a.clone(), corrupt_b.clone()],
        );
        assert_eq!(out.len(), 2);
    }

    // Frames 7..=8: 2-frame white rope occlusion (empty detections)
    assert!(tracker.step(7, 7 * 67, vec![], &[]).is_empty());
    assert!(tracker.step(8, 8 * 67, vec![], &[]).is_empty());

    // Frame 9: re-appearance separated with TRUE original embeddings (placed in swapped x-order)
    // If clinch had corrupted embeddings, IDs would swap or fail to match!
    let out9 = tracker.step(
        9,
        9 * 67,
        vec![
            make_person(0, [310.0, 100.0, 390.0, 300.0], 0.94, (335.0, 295.0, 0.9), (365.0, 295.0, 0.9)),
            make_person(0, [110.0, 100.0, 190.0, 300.0], 0.94, (135.0, 295.0, 0.9), (165.0, 295.0, 0.9)),
        ],
        &[red_emb.clone(), blue_emb.clone()],
    );
    assert_eq!(out9.len(), 2);
    assert_eq!(out9[0].track_id, id_red);
    assert_eq!(out9[1].track_id, id_blue);
}

#[test]
fn backward_propagation_assigns_mismatched_headgear_by_corner_post() {
    let calib = RingCalibration {
        corners: [
            Point2D { x: 0.0, y: 0.0 },
            Point2D { x: 600.0, y: 0.0 },
            Point2D { x: 600.0, y: 400.0 },
            Point2D { x: 0.0, y: 400.0 },
        ],
        width_m: 5.5,
        height_m: 5.5,
        red_post: Point2D { x: 20.0, y: 20.0 },
        blue_post: Point2D { x: 580.0, y: 380.0 },
    };

    let rounds = vec![
        RoundSegment {
            id: "r1".to_string(),
            round_number: 1,
            label: "PARTIAL_R1".to_string(),
            start_ms: 0,
            end_ms: 160_000,
            is_partial: true,
            detect_source: "audio".to_string(),
            confidence: 0.9,
            corner_swapped: false,
        },
        RoundSegment {
            id: "rest1".to_string(),
            round_number: 1,
            label: "REST".to_string(),
            start_ms: 160_000,
            end_ms: 190_000,
            is_partial: false,
            detect_source: "audio".to_string(),
            confidence: 0.9,
            corner_swapped: false,
        },
        RoundSegment {
            id: "r2".to_string(),
            round_number: 2,
            label: "2라운드".to_string(),
            start_ms: 190_000,
            end_ms: 370_000,
            is_partial: false,
            detect_source: "audio".to_string(),
            confidence: 0.9,
            corner_swapped: false,
        },
        RoundSegment {
            id: "rest2".to_string(),
            round_number: 2,
            label: "REST".to_string(),
            start_ms: 370_000,
            end_ms: 400_000,
            is_partial: false,
            detect_source: "audio".to_string(),
            confidence: 0.9,
            corner_swapped: false,
        },
    ];

    let mut frames = vec![
        // Partial Round 1 frames (track 2 is on the far side during combat)
        PoseFrame {
            frame_idx: 0,
            pts_ms: 0,
            persons: vec![
                make_person(1, [50.0, 50.0, 120.0, 200.0], 0.9, (70.0, 195.0, 0.9), (90.0, 195.0, 0.9)),
                make_person(2, [450.0, 180.0, 520.0, 350.0], 0.9, (470.0, 345.0, 0.9), (490.0, 345.0, 0.9)),
            ],
        },
        PoseFrame {
            frame_idx: 1,
            pts_ms: 80_000,
            persons: vec![
                make_person(1, [200.0, 100.0, 270.0, 280.0], 0.9, (220.0, 275.0, 0.9), (240.0, 275.0, 0.9)),
                make_person(2, [280.0, 100.0, 350.0, 280.0], 0.9, (300.0, 275.0, 0.9), (320.0, 275.0, 0.9)),
            ],
        },
        // REST 1 (160..190s): track 2 (blue/white headgear) is at RED corner post!
        PoseFrame {
            frame_idx: 2,
            pts_ms: 170_000,
            persons: vec![
                make_person(2, [10.0, 10.0, 60.0, 120.0], 0.95, (25.0, 40.0, 0.9), (45.0, 40.0, 0.9)),
                make_person(1, [510.0, 260.0, 570.0, 385.0], 0.95, (550.0, 365.0, 0.9), (570.0, 365.0, 0.9)),
            ],
        },
        // Round 2
        PoseFrame {
            frame_idx: 3,
            pts_ms: 200_000,
            persons: vec![
                make_person(2, [250.0, 100.0, 310.0, 260.0], 0.9, (270.0, 255.0, 0.9), (290.0, 255.0, 0.9)),
                make_person(1, [330.0, 100.0, 390.0, 260.0], 0.9, (350.0, 255.0, 0.9), (370.0, 255.0, 0.9)),
            ],
        },
        // REST 2 (370..400s): swapped positions -> suspected ID swap!
        PoseFrame {
            frame_idx: 4,
            pts_ms: 380_000,
            persons: vec![
                make_person(1, [10.0, 10.0, 60.0, 120.0], 0.95, (25.0, 40.0, 0.9), (45.0, 40.0, 0.9)),
                make_person(2, [510.0, 260.0, 570.0, 385.0], 0.95, (550.0, 365.0, 0.9), (570.0, 365.0, 0.9)),
            ],
        },
    ];

    let warnings = assign_corners_and_backpropagate(&mut frames, &rounds, &calib);

    // Backpropagated all the way to t=0: track 2 is Red, track 1 is Blue
    for frame in &frames[0..=3] {
        for p in &frame.persons {
            if p.track_id == 2 {
                assert_eq!(p.corner, Some(Corner::Red), "frame {} track 2", frame.pts_ms);
            } else {
                assert_eq!(p.corner, Some(Corner::Blue), "frame {} track 1", frame.pts_ms);
            }
        }
    }

    // REST 2 disagrees -> warning emitted at REST 2 timestamp
    assert_eq!(warnings, vec![380_000]);
    // And frames from REST 2 onward reflect the new corner-post observation
    for p in &frames[4].persons {
        if p.track_id == 1 {
            assert_eq!(p.corner, Some(Corner::Red));
        } else {
            assert_eq!(p.corner, Some(Corner::Blue));
        }
    }
}

#[test]
fn swap_corners_from_ms_flips_only_target_range() {
    let mut p1_before = make_person(1, [0.0, 0.0, 10.0, 20.0], 0.9, (2.0, 19.0, 0.9), (8.0, 19.0, 0.9));
    p1_before.corner = Some(Corner::Red);
    let mut p2_before = make_person(2, [20.0, 0.0, 30.0, 20.0], 0.9, (22.0, 19.0, 0.9), (28.0, 19.0, 0.9));
    p2_before.corner = Some(Corner::Blue);

    let mut p1_at = p1_before.clone();
    p1_at.corner = Some(Corner::Red);
    let mut p2_at = p2_before.clone();
    p2_at.corner = Some(Corner::Blue);
    let mut p3_none = make_person(3, [40.0, 0.0, 50.0, 20.0], 0.9, (42.0, 19.0, 0.9), (48.0, 19.0, 0.9));
    p3_none.corner = None;

    let mut frames = vec![
        PoseFrame {
            frame_idx: 0,
            pts_ms: 189_999,
            persons: vec![p1_before, p2_before],
        },
        PoseFrame {
            frame_idx: 1,
            pts_ms: 190_000,
            persons: vec![p1_at.clone(), p2_at.clone(), p3_none],
        },
        PoseFrame {
            frame_idx: 2,
            pts_ms: 250_000,
            persons: vec![p1_at, p2_at],
        },
    ];

    swap_corners_in_frames(&mut frames, 190_000);

    assert_eq!(frames[0].persons[0].corner, Some(Corner::Red));
    assert_eq!(frames[0].persons[1].corner, Some(Corner::Blue));
    assert_eq!(frames[1].persons[0].corner, Some(Corner::Blue));
    assert_eq!(frames[1].persons[1].corner, Some(Corner::Red));
    assert_eq!(frames[1].persons[2].corner, None);
    assert_eq!(frames[2].persons[0].corner, Some(Corner::Blue));
    assert_eq!(frames[2].persons[1].corner, Some(Corner::Red));
}

#[test]
fn explicit_final_rest_ignores_post_rest_frames() {
    let calib = RingCalibration {
        corners: [
            Point2D { x: 0.0, y: 0.0 },
            Point2D { x: 600.0, y: 0.0 },
            Point2D { x: 600.0, y: 400.0 },
            Point2D { x: 0.0, y: 400.0 },
        ],
        width_m: 5.5,
        height_m: 5.5,
        red_post: Point2D { x: 20.0, y: 20.0 },
        blue_post: Point2D { x: 580.0, y: 380.0 },
    };

    let rounds = vec![
        RoundSegment {
            id: "r1".to_string(),
            round_number: 1,
            label: "PARTIAL_R1".to_string(),
            start_ms: 0,
            end_ms: 160_000,
            is_partial: true,
            detect_source: "audio".to_string(),
            confidence: 0.9,
            corner_swapped: false,
        },
        RoundSegment {
            id: "rest1".to_string(),
            round_number: 1,
            label: "REST".to_string(),
            start_ms: 160_000,
            end_ms: 190_000,
            is_partial: false,
            detect_source: "audio".to_string(),
            confidence: 0.9,
            corner_swapped: false,
        },
        RoundSegment {
            id: "r2".to_string(),
            round_number: 2,
            label: "2라운드".to_string(),
            start_ms: 190_000,
            end_ms: 370_000,
            is_partial: false,
            detect_source: "audio".to_string(),
            confidence: 0.9,
            corner_swapped: false,
        },
        RoundSegment {
            id: "rest2".to_string(),
            round_number: 2,
            label: "REST".to_string(),
            start_ms: 370_000,
            end_ms: 400_000,
            is_partial: false,
            detect_source: "audio".to_string(),
            confidence: 0.9,
            corner_swapped: false,
        },
    ];

    let mut frames = vec![
        // REST 1: track 2 at Red post, track 1 at Blue post
        PoseFrame {
            frame_idx: 0,
            pts_ms: 170_000,
            persons: vec![
                make_person(2, [10.0, 10.0, 60.0, 120.0], 0.95, (25.0, 40.0, 0.9), (45.0, 40.0, 0.9)),
                make_person(1, [510.0, 260.0, 570.0, 385.0], 0.95, (550.0, 365.0, 0.9), (570.0, 365.0, 0.9)),
            ],
        },
        // REST 2 (370..400s): consistent with REST 1
        PoseFrame {
            frame_idx: 1,
            pts_ms: 380_000,
            persons: vec![
                make_person(2, [10.0, 10.0, 60.0, 120.0], 0.95, (25.0, 40.0, 0.9), (45.0, 40.0, 0.9)),
                make_person(1, [510.0, 260.0, 570.0, 385.0], 0.95, (550.0, 365.0, 0.9), (570.0, 365.0, 0.9)),
            ],
        },
        // Post-final-rest walking / handshake frames (2 frames opposite corner would flip median if included!)
        PoseFrame {
            frame_idx: 2,
            pts_ms: 410_000,
            persons: vec![
                make_person(1, [10.0, 10.0, 60.0, 120.0], 0.95, (25.0, 40.0, 0.9), (45.0, 40.0, 0.9)),
                make_person(2, [510.0, 260.0, 570.0, 385.0], 0.95, (550.0, 365.0, 0.9), (570.0, 365.0, 0.9)),
            ],
        },
        PoseFrame {
            frame_idx: 3,
            pts_ms: 415_000,
            persons: vec![
                make_person(1, [10.0, 10.0, 60.0, 120.0], 0.95, (25.0, 40.0, 0.9), (45.0, 40.0, 0.9)),
                make_person(2, [510.0, 260.0, 570.0, 385.0], 0.95, (550.0, 365.0, 0.9), (570.0, 365.0, 0.9)),
            ],
        },
    ];

    let warnings = assign_corners_and_backpropagate(&mut frames, &rounds, &calib);
    assert!(warnings.is_empty(), "post-rest frames must not trigger swap warning: {warnings:?}");
    for frame in &frames {
        for p in &frame.persons {
            let expected = if p.track_id == 2 {
                Corner::Red
            } else {
                Corner::Blue
            };
            assert_eq!(p.corner, Some(expected), "frame {} track {}", frame.pts_ms, p.track_id);
        }
    }

    // Without explicit final REST, fallback trailing window is bounded to +30s (ignores 420s).
    let rounds_no_final_rest = &rounds[..3];
    let mut frames_fallback = frames.clone();
    frames_fallback[2].pts_ms = 420_000;
    frames_fallback[3].pts_ms = 425_000;
    let fallback_warnings = assign_corners_and_backpropagate(&mut frames_fallback, rounds_no_final_rest, &calib);
    assert!(fallback_warnings.is_empty(), "frames past bounded +30s fallback must not corrupt median: {fallback_warnings:?}");
}

#[test]
fn appearance_distance_renormalizes_occluded_body_parts() {
    let full = make_embed(
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        vec![0.9, 0.1],
        0.60,
    );
    let same_occluded = make_embed(
        vec![1.0, 0.0],
        Vec::new(), // occluded legs/socks
        Vec::new(), // occluded gloves
        vec![0.9, 0.1],
        0.60,
    );
    let diff_head_occluded = make_embed(
        vec![0.0, 1.0],
        Vec::new(),
        Vec::new(),
        vec![0.9, 0.1],
        0.60,
    );
    let empty = make_embed(Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0.0);

    let d_same = appearance_distance(&full, &same_occluded);
    let d_diff_head = appearance_distance(&full, &diff_head_occluded);
    assert!(d_same < 1e-4, "expected occluded same fighter distance ~0, got {d_same}");
    // Remaining weights: head 0.40 + torso 0.05 + height 0.05 = 0.50 -> 0.40 / 0.50 = 0.80
    assert!(
        (d_diff_head - 0.80).abs() < 1e-4,
        "expected renormalized headgear mismatch 0.80, got {d_diff_head}"
    );
    assert!((appearance_distance(&full, &empty) - 1.0).abs() < 1e-4);
    assert!((appearance_distance(&empty, &empty) - 1.0).abs() < 1e-4);
}

#[test]
fn clinch_exit_uses_clean_appearance_to_prevent_swap() {
    let mut tracker = FighterTracker::new();

    let red_emb = make_embed(
        vec![1.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0],
        vec![0.5, 0.5, 0.0],
        0.60,
    );
    let blue_emb = make_embed(
        vec![0.0, 1.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.5, 0.5, 0.0],
        0.58,
    );
    let corrupt_emb = make_embed(
        vec![0.0, 0.0, 1.0],
        vec![0.0, 0.0, 1.0],
        vec![0.0, 0.0, 1.0],
        vec![0.5, 0.5, 0.0],
        0.60,
    );

    // Frame 0: non-clinch (IoU = 45/115 = 0.391 <= 0.45) to record clean pre-clinch embeddings.
    let out0 = tracker.step(
        0,
        0,
        vec![
            make_person(0, [190.0, 100.0, 270.0, 300.0], 0.95, (215.0, 295.0, 0.9), (245.0, 295.0, 0.9)),
            make_person(0, [225.0, 100.0, 305.0, 300.0], 0.95, (250.0, 295.0, 0.9), (280.0, 295.0, 0.9)),
        ],
        &[red_emb.clone(), blue_emb.clone()],
    );
    let id_red = out0[0].track_id;
    let id_blue = out0[1].track_id;
    assert_ne!(id_red, id_blue);

    // Frame 1: clinch (IoU = 65/95 = 0.684 > 0.45) with corrupted embeddings.
    // id_red matches D0 [200..280] -> vel = +10, pred on Frame 2 = [210..290] (right).
    // id_blue matches D1 [215..295] -> vel = -10, pred on Frame 2 = [205..285] (left).
    // Both tracks remain in track_clinch = true when entering Frame 2.
    let out1 = tracker.step(
        1,
        67,
        vec![
            make_person(0, [200.0, 100.0, 280.0, 300.0], 0.92, (225.0, 295.0, 0.9), (255.0, 295.0, 0.9)),
            make_person(0, [215.0, 100.0, 295.0, 300.0], 0.91, (240.0, 295.0, 0.9), (270.0, 295.0, 0.9)),
        ],
        &[corrupt_emb.clone(), corrupt_emb.clone()],
    );
    assert_eq!(out1[0].track_id, id_red);
    assert_eq!(out1[1].track_id, id_blue);

    // Frame 2: immediate clinch exit (det-det IoU = 15/145 = 0.103 <= 0.45 -> valid.in_clinch == false).
    // Exact IoU vs predicted boxes:
    //   pred(id_red)=[210..290]  vs D0=[175..255] (red_emb):  45/115 = 0.3913 (cost 0.6087)
    //   pred(id_red)=[210..290]  vs D1=[240..320] (blue_emb): 50/110 = 0.4545 (cost 0.5455)
    //   pred(id_blue)=[205..285] vs D0=[175..255] (red_emb):  50/110 = 0.4545 (cost 0.5455)
    //   pred(id_blue)=[205..285] vs D1=[240..320] (blue_emb): 45/115 = 0.3913 (cost 0.6087)
    // Pure IoU picks swapped (1.0910 < 1.2174); IoU + Re-ID picks correct (0.6696 < 1.4116).
    let out2 = tracker.step(
        2,
        134,
        vec![
            make_person(0, [175.0, 100.0, 255.0, 300.0], 0.95, (200.0, 295.0, 0.9), (230.0, 295.0, 0.9)),
            make_person(0, [240.0, 100.0, 320.0, 300.0], 0.95, (265.0, 295.0, 0.9), (295.0, 295.0, 0.9)),
        ],
        &[red_emb.clone(), blue_emb.clone()],
    );
    assert_eq!(out2.len(), 2);
    assert_eq!(out2[0].track_id, id_red);
    assert_eq!(out2[1].track_id, id_blue);

    // Secondary check: verify allow_update stayed frozen on clinch exit while track_clinch == true.
    let mut freeze_tracker = FighterTracker::new();
    let f0 = freeze_tracker.step(
        0,
        0,
        vec![
            make_person(0, [190.0, 100.0, 270.0, 300.0], 0.95, (215.0, 295.0, 0.9), (245.0, 295.0, 0.9)),
            make_person(0, [225.0, 100.0, 305.0, 300.0], 0.95, (250.0, 295.0, 0.9), (280.0, 295.0, 0.9)),
        ],
        &[red_emb, blue_emb],
    );
    let fid_red = f0[0].track_id;
    let fid_blue = f0[1].track_id;
    // Frame 1: clinch enters track_clinch = true.
    let _ = freeze_tracker.step(
        1,
        67,
        vec![
            make_person(0, [200.0, 100.0, 280.0, 300.0], 0.92, (225.0, 295.0, 0.9), (255.0, 295.0, 0.9)),
            make_person(0, [215.0, 100.0, 295.0, 300.0], 0.91, (240.0, 295.0, 0.9), (270.0, 295.0, 0.9)),
        ],
        &[corrupt_emb.clone(), corrupt_emb.clone()],
    );
    // Frame 2: clean non-overlapping exit feeding corrupt_emb; embed must stay frozen.
    let _ = freeze_tracker.step(
        2,
        134,
        vec![
            make_person(0, [175.0, 100.0, 255.0, 300.0], 0.95, (200.0, 295.0, 0.9), (230.0, 295.0, 0.9)),
            make_person(0, [240.0, 100.0, 320.0, 300.0], 0.95, (265.0, 295.0, 0.9), (295.0, 295.0, 0.9)),
        ],
        &[corrupt_emb.clone(), corrupt_emb],
    );
    // Frame 3: 1-frame occlusion gap so Stage 1 (IoU) does not match on Frame 4.
    assert!(freeze_tracker.step(3, 201, vec![], &[]).is_empty());
    // Frame 4: probe=[0.55, 0.0, 0.45] has dist 0.4575 (> 0.45) vs frozen red=[1,0,0],
    // but would have dist 0.2139 (<= 0.45) if Frame 2 had EMA-blended 0.15 * corrupt=[0,0,1].
    let probe = make_embed(
        vec![0.55, 0.0, 0.45],
        vec![0.55, 0.0, 0.45],
        vec![0.55, 0.0, 0.45],
        vec![0.5, 0.5, 0.0],
        0.60,
    );
    let f4 = freeze_tracker.step(
        4,
        268,
        vec![make_person(0, [360.0, 100.0, 440.0, 300.0], 0.95, (385.0, 295.0, 0.9), (415.0, 295.0, 0.9))],
        &[probe],
    );
    assert_eq!(f4.len(), 1);
    assert_ne!(f4[0].track_id, fid_red, "clinch-exit corrupt embed must not overwrite track embed");
    assert_ne!(f4[0].track_id, fid_blue);
}

#[test]
fn yolo26_300_and_yolo11_8400_parse_at_640_letterbox() {
    // 1280x720 letterboxed to 640x640 -> scale = 0.5, pad = (0.0, 140.0)
    let scale = 0.5_f32;
    let pad = (0.0_f32, 140.0_f32);

    // YOLO26n/s/m end-to-end tensor shape: (1, 300, 57)
    let num_det = 300_usize;
    let mut yolo26 = vec![0.0_f32; num_det * 57];
    // Slot 0: Red fighter
    let set_y26 = |buf: &mut [f32], i: usize, x1: f32, y1: f32, x2: f32, y2: f32, score: f32| {
        let base = i * 57;
        buf[base] = x1;
        buf[base + 1] = y1;
        buf[base + 2] = x2;
        buf[base + 3] = y2;
        buf[base + 4] = score;
        buf[base + 5] = 0.0;
        for k in 0..17 {
            let kb = base + 6 + k * 3;
            buf[kb] = 0.5 * (x1 + x2);
            buf[kb + 1] = y2 - 5.0;
            buf[kb + 2] = 0.9;
        }
    };
    set_y26(&mut yolo26, 0, 120.0, 220.0, 220.0, 440.0, 0.93);
    set_y26(&mut yolo26, 17, 360.0, 230.0, 460.0, 450.0, 0.89);
    // Non-person class with high score must be ignored.
    let base_non_person = 200 * 57;
    yolo26[base_non_person..base_non_person + 6]
        .copy_from_slice(&[50.0, 200.0, 150.0, 400.0, 0.99, 1.0]);

    let dets26 = parse_yolo26_output(&yolo26, num_det, scale, pad, 0.25);
    assert_eq!(dets26.len(), 2);
    assert!((dets26[0].bbox[0] - 240.0).abs() < 1e-3);
    assert!((dets26[0].bbox[1] - 160.0).abs() < 1e-3);
    assert!((dets26[0].bbox[2] - 440.0).abs() < 1e-3);
    assert!((dets26[0].bbox[3] - 600.0).abs() < 1e-3);
    assert!((dets26[1].bbox[0] - 720.0).abs() < 1e-3);
    assert!((dets26[1].bbox[3] - 620.0).abs() < 1e-3);

    // YOLO11n channel-first tensor shape: (1, 56, 8400)
    let num_anchors = 8400_usize;
    let mut yolo11 = vec![0.0_f32; 56 * num_anchors];
    let set_y11 = |buf: &mut [f32], a: usize, cx: f32, cy: f32, w: f32, h: f32, score: f32| {
        buf[a] = cx;
        buf[num_anchors + a] = cy;
        buf[2 * num_anchors + a] = w;
        buf[3 * num_anchors + a] = h;
        buf[4 * num_anchors + a] = score;
        for k in 0..17 {
            let c = 5 + k * 3;
            buf[c * num_anchors + a] = cx;
            buf[(c + 1) * num_anchors + a] = cy + h * 0.45;
            buf[(c + 2) * num_anchors + a] = 0.85;
        }
    };
    set_y11(&mut yolo11, 5, 170.0, 330.0, 100.0, 220.0, 0.91);
    set_y11(&mut yolo11, 6, 172.0, 332.0, 100.0, 220.0, 0.65); // suppressed by NMS
    set_y11(&mut yolo11, 7000, 410.0, 340.0, 100.0, 220.0, 0.84);

    let dets11 = parse_yolo11_output_with_nms(&yolo11, num_anchors, scale, pad, 0.25, 0.45);
    assert_eq!(dets11.len(), 2);
    assert!((dets11[0].bbox[0] - 240.0).abs() < 1e-3);
    assert!((dets11[0].bbox[1] - 160.0).abs() < 1e-3);
    assert!((dets11[1].bbox[0] - 720.0).abs() < 1e-3);
    assert!((dets11[1].bbox[1] - 180.0).abs() < 1e-3);
}

#[test]
fn filter_inside_ring_drops_foreground_offscreen_spectator() {
    let calib = RingCalibration {
        corners: [
            Point2D { x: 0.12, y: 0.18 },
            Point2D { x: 0.88, y: 0.18 },
            Point2D { x: 0.92, y: 0.88 },
            Point2D { x: 0.08, y: 0.88 },
        ],
        width_m: 5.5,
        height_m: 5.5,
        red_post: Point2D { x: 0.14, y: 0.82 },
        blue_post: Point2D { x: 0.86, y: 0.82 },
    }
    .to_pixel_space(1280, 720);

    let fighter_a = make_person(
        1,
        [260.0, 180.0, 360.0, 560.0],
        0.92,
        (295.0, 555.0, 0.9),
        (325.0, 555.0, 0.9),
    );
    let fighter_b = make_person(
        2,
        [760.0, 190.0, 860.0, 570.0],
        0.90,
        (795.0, 565.0, 0.9),
        (825.0, 565.0, 0.9),
    );
    // Foreground spectator standing close to camera: ankles occluded off-screen below y=720.
    let fg_spectator = make_person(
        3,
        [520.0, 120.0, 690.0, 745.0],
        0.96,
        (0.0, 0.0, 0.05),
        (0.0, 0.0, 0.05),
    );

    let kept = filter_inside_ring(vec![fighter_a, fg_spectator, fighter_b], &calib.corners);
    let ids: Vec<u32> = kept.iter().map(|p| p.track_id).collect();
    assert_eq!(ids, vec![1, 2]);
}

#[test]
fn identical_all_black_pair_tracks_and_assigns_corners_across_five_rounds() {
    let calib = RingCalibration {
        corners: [
            Point2D { x: 0.05, y: 0.10 },
            Point2D { x: 0.95, y: 0.10 },
            Point2D { x: 0.95, y: 0.92 },
            Point2D { x: 0.05, y: 0.92 },
        ],
        width_m: 5.5,
        height_m: 5.5,
        red_post: Point2D { x: 0.12, y: 0.85 },
        blue_post: Point2D { x: 0.88, y: 0.85 },
    }
    .to_pixel_space(1280, 720);

    // Identical all-black outfit embeddings.
    let black = make_embed(
        vec![0.05, 0.05, 0.05],
        vec![0.05, 0.05, 0.05],
        vec![0.05, 0.05, 0.05],
        vec![0.05, 0.05, 0.05],
        0.55,
    );

    let mut tracker = FighterTracker::new();
    let mut frames = Vec::new();
    let mut rounds = Vec::new();
    let mut frame_idx = 0u32;

    // 5 rounds of 180s with 30s rest gaps (starting at 47.5s like 2026-12-09).
    let round_starts_ms = [47_540u64, 258_160, 468_240, 678_830, 888_960];
    let round_ends_ms = [227_540u64, 437_900, 649_140, 858_830, 1_067_100];

    let push_pair = |tracker: &mut FighterTracker,
                     frames: &mut Vec<PoseFrame>,
                     frame_idx: &mut u32,
                     pts_ms: u64,
                     left_x: f32,
                     right_x: f32| {
        let dets = vec![
            make_person(
                0,
                [left_x, 260.0, left_x + 100.0, 620.0],
                0.94,
                (left_x + 30.0, 615.0, 0.9),
                (left_x + 60.0, 615.0, 0.9),
            ),
            make_person(
                0,
                [right_x, 260.0, right_x + 100.0, 620.0],
                0.94,
                (right_x + 30.0, 615.0, 0.9),
                (right_x + 60.0, 615.0, 0.9),
            ),
        ];
        let tracked = tracker.step(*frame_idx, pts_ms, dets, &[black.clone(), black.clone()]);
        frames.push(PoseFrame {
            frame_idx: *frame_idx,
            pts_ms,
            persons: tracked,
        });
        *frame_idx += 1;
    };

    for r in 0..5 {
        rounds.push(RoundSegment {
            id: format!("round-{}", r + 1),
            round_number: (r + 1) as u32,
            label: format!("{}라운드", r + 1),
            start_ms: round_starts_ms[r],
            end_ms: round_ends_ms[r],
            is_partial: r == 4,
            detect_source: "audio".to_string(),
            confidence: 0.95,
            corner_swapped: false,
        });

        let rest_pts = if r == 0 {
            10_000u64
        } else {
            round_ends_ms[r - 1] + 15_000
        };
        let mid_pts = (round_starts_ms[r] + round_ends_ms[r]) / 2;

        // Smooth walk from corners (110, 1060) to center (480, 700) and back with IoU overlap.
        const STEPS: usize = 8;
        for s in 0..=STEPS {
            let t = s as f32 / STEPS as f32;
            let pts = rest_pts + ((mid_pts - rest_pts) as f32 * t) as u64;
            push_pair(
                &mut tracker,
                &mut frames,
                &mut frame_idx,
                pts,
                110.0 + (480.0 - 110.0) * t,
                1060.0 + (700.0 - 1060.0) * t,
            );
        }
        let return_pts = if r < 4 {
            round_ends_ms[r] + 14_000
        } else {
            round_ends_ms[r] - 1_000
        };
        for s in 1..=STEPS {
            let t = s as f32 / STEPS as f32;
            let pts = mid_pts + ((return_pts - mid_pts) as f32 * t) as u64;
            push_pair(
                &mut tracker,
                &mut frames,
                &mut frame_idx,
                pts,
                480.0 + (110.0 - 480.0) * t,
                700.0 + (1060.0 - 700.0) * t,
            );
        }
    }

    let warnings = assign_corners_and_backpropagate(&mut frames, &rounds, &calib);
    assert!(warnings.is_empty(), "expected consistent corner assignments across all 5 rounds, got swaps: {warnings:?}");
    assert_eq!(frames.len(), 5 * 17);
    for frame in &frames {
        assert_eq!(frame.persons.len(), 2);
        let mut by_x = frame.persons.clone();
        by_x.sort_by(|a, b| a.bbox[0].total_cmp(&b.bbox[0]));
        assert_eq!(by_x[0].corner, Some(Corner::Red), "frame {}", frame.pts_ms);
        assert_eq!(by_x[1].corner, Some(Corner::Blue), "frame {}", frame.pts_ms);
    }
}

#[test]
fn rtmpose_center_scale_and_simcc_roundtrip() {
    use boxing_vision::{compute_bbox_center_scale, decode_simcc_keypoints};

    // Degenerate or non-finite boxes return None
    assert!(compute_bbox_center_scale([10.0, 20.0, 10.0, 80.0], 192, 256, 1.25).is_none());
    assert!(compute_bbox_center_scale([f32::NAN, 20.0, 50.0, 80.0], 192, 256, 1.25).is_none());
    assert!(compute_bbox_center_scale([10.0, 20.0, 50.0, 80.0], 0, 256, 1.25).is_none());
    assert!(compute_bbox_center_scale([10.0, 20.0, 50.0, 80.0], 192, 256, 0.0).is_none());

    // Tall box [100, 50, 200, 350] => center (150, 200), padded w=125, h=375.
    // aspect = 192 / 256 = 0.75 => w < 0.75 * 375 (281.25), so w expands to 281.25.
    let (center, scale) = compute_bbox_center_scale([100.0, 50.0, 200.0, 350.0], 192, 256, 1.25)
        .expect("valid bbox center/scale");
    assert!((center[0] - 150.0).abs() < 1e-4);
    assert!((center[1] - 200.0).abs() < 1e-4);
    assert!((scale[1] - 375.0).abs() < 1e-4);
    assert!((scale[0] - 281.25).abs() < 1e-4);

    // SimCC bins at split_ratio = 2.0 => x_bins=384, y_bins=512
    let x_bins = 384_usize;
    let y_bins = 512_usize;
    let mut sx = vec![-1.0_f32; 17 * x_bins];
    let mut sy = vec![-1.0_f32; 17 * y_bins];

    // Keypoint 0 right at crop center: in_x=96 (bin 192), in_y=128 (bin 256)
    sx[192] = 0.94;
    sy[256] = 0.88;

    // Keypoint 1 at clamped confidence (> 1.0) and NaN bin ignored
    sx[x_bins + 10] = f32::NAN;
    sx[x_bins] = 1.4; // bin 0 => x0 = 150 - 281.25/2 = 9.375
    sy[y_bins + 511] = 0.72; // bin 511 => y_in = 255.5

    // Keypoint 2 all negative => confidence clamped to 0.0
    sx[2 * x_bins + 5] = -0.2;
    sy[2 * y_bins + 5] = -0.1;

    // Keypoint 3 all NaN => zeroed keypoint
    sx[3 * x_bins..4 * x_bins].fill(f32::NAN);

    let kpts = decode_simcc_keypoints(
        &sx, &sy, x_bins, y_bins, 2.0, 2.0, center, scale, 192, 256,
    )
    .expect("decode SimCC");

    assert!((kpts[0].x - 150.0).abs() < 1e-3);
    assert!((kpts[0].y - 200.0).abs() < 1e-3);
    assert!((kpts[0].conf - 0.88).abs() < 1e-4);

    let expected_x1 = center[0] - scale[0] * 0.5;
    let expected_y1 = center[1] - scale[1] * 0.5 + (255.5 / 256.0) * scale[1];
    assert!((kpts[1].x - expected_x1).abs() < 1e-3);
    assert!((kpts[1].y - expected_y1).abs() < 1e-3);
    assert!((kpts[1].conf - 0.72).abs() < 1e-4);

    assert_eq!(kpts[2].conf, 0.0);
    assert_eq!(kpts[3].conf, 0.0);
    assert_eq!(kpts[3].x, 0.0);

    // Undersized buffer returns error
    assert!(decode_simcc_keypoints(&sx[..10], &sy, x_bins, y_bins, 2.0, 2.0, center, scale, 192, 256).is_err());
}

#[test]
fn rtmpose_crop_resize_imagenet_normalization_and_bounds() {
    use boxing_vision::crop_resize_rgb_imagenet_nchw;

    // 4x4 uniform RGB image with (200, 100, 50)
    let mut rgb = Vec::with_capacity(4 * 4 * 3);
    for _ in 0..16 {
        rgb.extend_from_slice(&[200, 100, 50]);
    }

    // Center crop strictly inside image: every pixel equals normalized (200, 100, 50)
    let crop = crop_resize_rgb_imagenet_nchw(&rgb, 4, 4, [2.0, 2.0], [2.0, 2.0], 2, 2)
        .expect("inside crop");
    assert_eq!(crop.len(), 3 * 4);
    let exp_r = (200.0_f32 - 123.675) / 58.395;
    let exp_g = (100.0_f32 - 116.28) / 57.12;
    let exp_b = (50.0_f32 - 103.53) / 57.375;
    for i in 0..4 {
        assert!((crop[i] - exp_r).abs() < 1e-4);
        assert!((crop[4 + i] - exp_g).abs() < 1e-4);
        assert!((crop[8 + i] - exp_b).abs() < 1e-4);
    }

    // Crop completely outside image: zero-filled before ImageNet normalization
    let oob = crop_resize_rgb_imagenet_nchw(&rgb, 4, 4, [20.0, 20.0], [2.0, 2.0], 2, 2)
        .expect("oob crop");
    let zero_r = (0.0_f32 - 123.675) / 58.395;
    let zero_g = (0.0_f32 - 116.28) / 57.12;
    let zero_b = (0.0_f32 - 103.53) / 57.375;
    assert!((oob[0] - zero_r).abs() < 1e-4);
    assert!((oob[4] - zero_g).abs() < 1e-4);
    assert!((oob[8] - zero_b).abs() < 1e-4);

    // Invalid inputs rejected
    assert!(crop_resize_rgb_imagenet_nchw(&rgb[..3], 4, 4, [2.0, 2.0], [2.0, 2.0], 2, 2).is_err());
    assert!(crop_resize_rgb_imagenet_nchw(&rgb, 4, 4, [2.0, 2.0], [0.0, 2.0], 2, 2).is_err());
}

#[test]
fn rtmdet_and_yolox_person_detectors_filter_and_nms() {
    use boxing_vision::{
        assemble_top_down_detections, letterbox_top_left_rgb_nchw, parse_rtmdet_person_output,
        parse_yolox_person_output, PersonDetectorPreprocess,
    };

    // 1. Top-left letterbox sets pad=(0, 0) and scales 1280x720 -> 640 => scale=0.5
    let img = vec![128u8; 4 * 2 * 3];
    let (lb, scale_lb, pad_lb) =
        letterbox_top_left_rgb_nchw(&img, 4, 2, 8, PersonDetectorPreprocess::YoloxRaw255)
            .expect("letterbox");
    assert_eq!(pad_lb, (0.0, 0.0));
    assert!((scale_lb - 2.0).abs() < 1e-5);
    assert_eq!(lb.len(), 3 * 64);
    assert!((lb[0] - 128.0).abs() < 1e-4);
    // Bottom padded region uses 114.0 fill
    assert!((lb[7 * 8] - 114.0).abs() < 1e-4);

    // 2. RTMDet (1, 4, 5) + labels [0, 0, 2, 0]
    let rtm_dets: Vec<f32> = vec![
        50.0, 100.0, 150.0, 300.0, 0.90, // person A
        52.0, 102.0, 152.0, 302.0, 0.70, // duplicate of A -> NMS suppressed
        10.0, 10.0, 100.0, 200.0, 0.99,  // label=2 (car) -> ignored
        200.0, 80.0, 280.0, 260.0, 0.80, // person B
    ];
    let rtm_labels = [0_i64, 0, 2, 0];
    let rtm_boxes = parse_rtmdet_person_output(
        &rtm_dets,
        4,
        Some(&rtm_labels),
        0.5,
        (0.0, 0.0),
        0.5,
        0.45,
    );
    assert_eq!(rtm_boxes.len(), 2);
    assert!((rtm_boxes[0].bbox[0] - 100.0).abs() < 1e-3);
    assert!((rtm_boxes[0].bbox[2] - 300.0).abs() < 1e-3);
    assert!((rtm_boxes[1].bbox[0] - 400.0).abs() < 1e-3);

    // 3. YOLOX end-to-end (1, 3, 6)
    let yx6: Vec<f32> = vec![
        10.0, 20.0, 60.0, 120.0, 0.85, 0.0, // person
        10.0, 20.0, 60.0, 120.0, 0.95, 1.0, // bicycle (class 1) -> ignored
        100.0, 30.0, 160.0, 150.0, 0.20, 0.0, // below threshold
    ];
    let yx6_boxes = parse_yolox_person_output(&yx6, 3, 6, 1.0, (0.0, 0.0), 0.5, 0.45);
    assert_eq!(yx6_boxes.len(), 1);
    assert!((yx6_boxes[0].score - 0.85).abs() < 1e-4);

    // 4. YOLOX decoded (1, 3, 7): [cx, cy, w, h, obj, cls0, cls1]
    let yx7: Vec<f32> = vec![
        100.0, 150.0, 60.0, 120.0, 0.9, 0.8, 0.1, // person score=0.72
        102.0, 151.0, 60.0, 120.0, 0.8, 0.7, 0.1, // overlapping duplicate -> suppressed
        200.0, 150.0, 60.0, 120.0, 0.9, 0.3, 0.9, // cls1 > cls0 -> ignored
    ];
    let yx7_boxes = parse_yolox_person_output(&yx7, 3, 7, 1.0, (0.0, 0.0), 0.5, 0.45);
    assert_eq!(yx7_boxes.len(), 1);
    assert!((yx7_boxes[0].bbox[0] - 70.0).abs() < 1e-3);
    assert!((yx7_boxes[0].score - 0.72).abs() < 1e-4);

    // 5. Assemble top-down DetectedPerson list
    let kpts = vec![make_kpts((100.0, 200.0, 0.9), (120.0, 200.0, 0.9))];
    let dets = assemble_top_down_detections(&yx7_boxes, &kpts);
    assert_eq!(dets.len(), 1);
    assert_eq!(dets[0].corner, None);
    assert_eq!(dets[0].bbox, yx7_boxes[0].bbox);
    assert_eq!(dets[0].kpts[15].x, 100.0);
    assert_eq!(dets[0].smooth_kpts[16].x, 120.0);
}

#[test]
fn assign_corners_falls_back_to_full_round_span_when_fighters_enter_late() {
    let calib = RingCalibration {
        corners: [
            Point2D { x: 0.0, y: 0.0 },
            Point2D { x: 1280.0, y: 0.0 },
            Point2D { x: 1280.0, y: 720.0 },
            Point2D { x: 0.0, y: 720.0 },
        ],
        width_m: 5.5,
        height_m: 5.5,
        red_post: Point2D { x: 192.0, y: 360.0 },
        blue_post: Point2D { x: 1088.0, y: 360.0 },
    };

    let rounds = vec![RoundSegment {
        id: "r1".to_string(),
        round_number: 1,
        label: "1라운드".to_string(),
        start_ms: 0,
        end_ms: 6_000,
        is_partial: false,
        detect_source: "fallback".to_string(),
        confidence: 0.3,
        corner_swapped: false,
    }];

    // Fighters only appear starting at 3.0s (past the initial 2.0s start window).
    let mut frames = vec![
        PoseFrame {
            frame_idx: 0,
            pts_ms: 3_000,
            persons: vec![
                make_person(10, [150.0, 150.0, 250.0, 500.0], 0.9, (190.0, 480.0, 0.9), (210.0, 480.0, 0.9)),
                make_person(20, [1000.0, 150.0, 1100.0, 500.0], 0.9, (1040.0, 480.0, 0.9), (1060.0, 480.0, 0.9)),
            ],
        },
        PoseFrame {
            frame_idx: 1,
            pts_ms: 4_000,
            persons: vec![
                make_person(10, [160.0, 150.0, 260.0, 500.0], 0.9, (200.0, 480.0, 0.9), (220.0, 480.0, 0.9)),
                make_person(20, [990.0, 150.0, 1090.0, 500.0], 0.9, (1030.0, 480.0, 0.9), (1050.0, 480.0, 0.9)),
            ],
        },
    ];

    let warnings = assign_corners_and_backpropagate(&mut frames, &rounds, &calib);
    assert!(warnings.is_empty());
    for frame in &frames {
        let p10 = frame.persons.iter().find(|p| p.track_id == 10).unwrap();
        let p20 = frame.persons.iter().find(|p| p.track_id == 20).unwrap();
        assert_eq!(p10.corner, Some(Corner::Red));
        assert_eq!(p20.corner, Some(Corner::Blue));
    }
}

#[test]
fn recover_missing_round_corners_fills_fragmented_track_ignoring_edge_spectator() {
    let calib = RingCalibration {
        corners: [
            Point2D { x: 0.0, y: 0.0 },
            Point2D { x: 1280.0, y: 0.0 },
            Point2D { x: 1280.0, y: 720.0 },
            Point2D { x: 0.0, y: 720.0 },
        ],
        width_m: 5.5,
        height_m: 5.5,
        red_post: Point2D { x: 192.0, y: 360.0 },
        blue_post: Point2D { x: 1088.0, y: 360.0 },
    };

    let rounds = vec![
        RoundSegment {
            id: "r1".to_string(),
            round_number: 1,
            label: "1라운드".to_string(),
            start_ms: 0,
            end_ms: 20_000,
            is_partial: true,
            detect_source: "audio".to_string(),
            confidence: 0.9,
            corner_swapped: false,
        },
        RoundSegment {
            id: "rest1".to_string(),
            round_number: 1,
            label: "REST".to_string(),
            start_ms: 20_000,
            end_ms: 30_000,
            is_partial: false,
            detect_source: "audio".to_string(),
            confidence: 0.9,
            corner_swapped: false,
        },
    ];

    let mut frames = Vec::new();
    // Frames 0..8: Red is tid=2, fragmented Blue is tid=3 (unassigned during REST),
    // and a far-edge bystander tid=99 stands at x=1220 (farther away than tid=3).
    for i in 0..8u32 {
        frames.push(PoseFrame {
            frame_idx: i,
            pts_ms: u64::from(i) * 1_000,
            persons: vec![
                make_person(2, [500.0, 200.0, 600.0, 500.0], 0.95, (530.0, 495.0, 0.9), (570.0, 495.0, 0.9)),
                make_person(3, [640.0, 200.0, 740.0, 500.0], 0.92, (670.0, 495.0, 0.9), (710.0, 495.0, 0.9)),
                make_person(99, [1180.0, 120.0, 1270.0, 620.0], 0.85, (1210.0, 615.0, 0.9), (1240.0, 615.0, 0.9)),
            ],
        });
    }
    // Frames 8..10: Blue re-appears as tid=9 before REST.
    for i in 8..10u32 {
        frames.push(PoseFrame {
            frame_idx: i,
            pts_ms: u64::from(i) * 1_000,
            persons: vec![
                make_person(2, [480.0, 200.0, 580.0, 500.0], 0.95, (510.0, 495.0, 0.9), (550.0, 495.0, 0.9)),
                make_person(9, [720.0, 200.0, 820.0, 500.0], 0.94, (750.0, 495.0, 0.9), (790.0, 495.0, 0.9)),
            ],
        });
    }
    // REST window (20..30s): tid=2 at Red post, tid=9 at Blue post.
    frames.push(PoseFrame {
        frame_idx: 10,
        pts_ms: 25_000,
        persons: vec![
            make_person(2, [150.0, 200.0, 250.0, 500.0], 0.95, (180.0, 495.0, 0.9), (220.0, 495.0, 0.9)),
            make_person(9, [1030.0, 200.0, 1130.0, 500.0], 0.95, (1060.0, 495.0, 0.9), (1100.0, 495.0, 0.9)),
        ],
    });

    let warnings = assign_corners_and_backpropagate(&mut frames, &rounds, &calib);
    assert!(warnings.is_empty());

    for frame in &frames[0..8] {
        let p2 = frame.persons.iter().find(|p| p.track_id == 2).unwrap();
        let p3 = frame.persons.iter().find(|p| p.track_id == 3).unwrap();
        let p99 = frame.persons.iter().find(|p| p.track_id == 99).unwrap();
        assert_eq!(p2.corner, Some(Corner::Red), "frame {}", frame.pts_ms);
        assert_eq!(p3.corner, Some(Corner::Blue), "fragmented tid=3 must recover as Blue at {}", frame.pts_ms);
        assert_eq!(p99.corner, None, "edge spectator tid=99 must stay unassigned at {}", frame.pts_ms);
    }
}

#[test]
fn assign_corners_uncalibrated_ignores_edge_spectators_in_rest_window() {
    use boxing_vision::assign_corners_uncalibrated;

    let rounds = vec![
        RoundSegment {
            id: "r1".to_string(),
            round_number: 1,
            label: "1라운드".to_string(),
            start_ms: 0,
            end_ms: 10_000,
            is_partial: false,
            detect_source: "audio".to_string(),
            confidence: 0.9,
            corner_swapped: false,
        },
        RoundSegment {
            id: "rest1".to_string(),
            round_number: 1,
            label: "REST".to_string(),
            start_ms: 10_000,
            end_ms: 20_000,
            is_partial: false,
            detect_source: "audio".to_string(),
            confidence: 0.9,
            corner_swapped: false,
        },
    ];

    let mut frames = vec![
        PoseFrame {
            frame_idx: 0,
            pts_ms: 1_000,
            persons: vec![
                // Real fighters inside frame
                make_person(1, [400.0, 200.0, 500.0, 520.0], 0.95, (430.0, 515.0, 0.9), (470.0, 515.0, 0.9)),
                make_person(2, [760.0, 200.0, 860.0, 520.0], 0.94, (790.0, 515.0, 0.9), (830.0, 515.0, 0.9)),
                // Edge spectator pinned at x=1220 (> 92% of 1280 = 1177.6)
                make_person(22, [1190.0, 180.0, 1260.0, 560.0], 0.96, (1215.0, 555.0, 0.9), (1235.0, 555.0, 0.9)),
            ],
        },
        // REST window where edge spectator appears more times than tid=2
        PoseFrame {
            frame_idx: 1,
            pts_ms: 12_000,
            persons: vec![
                make_person(1, [350.0, 200.0, 450.0, 520.0], 0.95, (380.0, 515.0, 0.9), (420.0, 515.0, 0.9)),
                make_person(22, [1190.0, 180.0, 1260.0, 560.0], 0.96, (1215.0, 555.0, 0.9), (1235.0, 555.0, 0.9)),
            ],
        },
        PoseFrame {
            frame_idx: 2,
            pts_ms: 14_000,
            persons: vec![
                make_person(1, [350.0, 200.0, 450.0, 520.0], 0.95, (380.0, 515.0, 0.9), (420.0, 515.0, 0.9)),
                make_person(2, [820.0, 200.0, 920.0, 520.0], 0.94, (850.0, 515.0, 0.9), (890.0, 515.0, 0.9)),
                make_person(22, [1190.0, 180.0, 1260.0, 560.0], 0.96, (1215.0, 555.0, 0.9), (1235.0, 555.0, 0.9)),
            ],
        },
        PoseFrame {
            frame_idx: 3,
            pts_ms: 16_000,
            persons: vec![
                make_person(1, [350.0, 200.0, 450.0, 520.0], 0.95, (380.0, 515.0, 0.9), (420.0, 515.0, 0.9)),
                make_person(22, [1190.0, 180.0, 1260.0, 560.0], 0.96, (1215.0, 555.0, 0.9), (1235.0, 555.0, 0.9)),
            ],
        },
    ];

    let warnings = assign_corners_uncalibrated(&mut frames, &rounds, 1280, 720);
    assert!(warnings.is_empty());
    for frame in &frames {
        let p1 = frame.persons.iter().find(|p| p.track_id == 1).unwrap();
        let p22 = frame.persons.iter().find(|p| p.track_id == 22).unwrap();
        assert_eq!(p1.corner, Some(Corner::Red));
        assert_eq!(p22.corner, None, "edge spectator tid=22 must be ignored");
        if let Some(p2) = frame.persons.iter().find(|p| p.track_id == 2) {
            assert_eq!(p2.corner, Some(Corner::Blue));
        }
    }
}

#[test]
fn extract_appearance_embed_lut_is_deterministic_and_distinguishes_colors() {
    use boxing_vision::extract_appearance_embed;

    let w = 160u32;
    let h = 240u32;
    let make_frame = |r: u8, g: u8, b: u8| -> Vec<u8> {
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for px in rgb.as_chunks_mut::<3>().0 {
            px[0] = r;
            px[1] = g;
            px[2] = b;
        }
        rgb
    };

    let red_img = make_frame(220, 40, 40);
    let blue_img = make_frame(35, 90, 235);
    let person = make_person(
        1,
        [40.0, 20.0, 120.0, 220.0],
        0.95,
        (65.0, 210.0, 0.9),
        (95.0, 210.0, 0.9),
    );

    let e_red_1 = extract_appearance_embed(&red_img, w, h, &person);
    let e_red_2 = extract_appearance_embed(&red_img, w, h, &person);
    let e_blue = extract_appearance_embed(&blue_img, w, h, &person);

    assert_eq!(e_red_1, e_red_2);
    assert!(appearance_distance(&e_red_1, &e_red_2) < 1e-6);
    assert!(
        appearance_distance(&e_red_1, &e_blue) > 0.5,
        "red vs blue appearance distance should stay well separated"
    );
}

#[test]
fn assign_corners_with_appearance_locks_initial_identity_across_clinch_swap_and_ignores_corner_post() {
    use boxing_vision::assign_corners_with_appearance;

    let rounds = vec![
        RoundSegment {
            id: "r1".to_string(),
            round_number: 1,
            label: "1라운드".to_string(),
            start_ms: 0,
            end_ms: 20_000,
            is_partial: false,
            detect_source: "audio".to_string(),
            confidence: 0.9,
            corner_swapped: false,
        },
        RoundSegment {
            id: "rest1".to_string(),
            round_number: 1,
            label: "REST".to_string(),
            start_ms: 20_000,
            end_ms: 30_000,
            is_partial: false,
            detect_source: "audio".to_string(),
            confidence: 0.9,
            corner_swapped: false,
        },
    ];

    let emb_red = make_embed(
        vec![1.0, 0.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.5, 0.5, 0.0, 0.0],
        0.45,
    );
    let emb_blue = make_embed(
        vec![0.0, 0.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
        vec![0.5, 0.5, 0.0, 0.0],
        0.45,
    );
    let emb_post = make_embed(
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        0.50,
    );

    let mut frames = Vec::new();
    let mut frame_embeds = Vec::new();

    // Frames 0..10: clean separated boxers (tid=1 left=Red, tid=2 right=Blue) + static edge corner post (tid=99)
    for i in 0..10u32 {
        let pts = u64::from(i) * 200;
        frames.push(PoseFrame {
            frame_idx: i,
            pts_ms: pts,
            persons: vec![
                make_person(1, [200.0, 100.0, 260.0, 260.0], 0.90, (220.0, 255.0, 0.9), (240.0, 255.0, 0.9)),
                make_person(2, [380.0, 100.0, 440.0, 260.0], 0.90, (400.0, 255.0, 0.9), (420.0, 255.0, 0.9)),
                make_person(99, [585.0, 90.0, 635.0, 290.0], 0.45, (600.0, 285.0, 0.9), (620.0, 285.0, 0.9)),
            ],
        });
        frame_embeds.push(vec![
            Some(emb_red.clone()),
            Some(emb_blue.clone()),
            Some(emb_post.clone()),
        ]);
    }
    // Frames 10..12: brief clinch overlap
    for i in 10..12u32 {
        let pts = u64::from(i) * 200;
        frames.push(PoseFrame {
            frame_idx: i,
            pts_ms: pts,
            persons: vec![
                make_person(1, [295.0, 100.0, 355.0, 260.0], 0.85, (315.0, 255.0, 0.9), (335.0, 255.0, 0.9)),
                make_person(2, [305.0, 100.0, 365.0, 260.0], 0.85, (325.0, 255.0, 0.9), (345.0, 255.0, 0.9)),
            ],
        });
        frame_embeds.push(vec![Some(emb_red.clone()), Some(emb_blue.clone())]);
    }
    // Frames 12..25: tracker IDs SWAPPED post-clinch (tid=1 now wears blue embed, tid=2 now wears red embed!)
    for i in 12..25u32 {
        let pts = u64::from(i) * 200;
        frames.push(PoseFrame {
            frame_idx: i,
            pts_ms: pts,
            persons: vec![
                make_person(1, [400.0, 100.0, 460.0, 260.0], 0.90, (420.0, 255.0, 0.9), (440.0, 255.0, 0.9)),
                make_person(2, [190.0, 100.0, 250.0, 260.0], 0.90, (210.0, 255.0, 0.9), (230.0, 255.0, 0.9)),
                make_person(99, [585.0, 90.0, 635.0, 290.0], 0.45, (600.0, 285.0, 0.9), (620.0, 285.0, 0.9)),
            ],
        });
        frame_embeds.push(vec![
            Some(emb_blue.clone()),
            Some(emb_red.clone()),
            Some(emb_post.clone()),
        ]);
    }

    let _ = assign_corners_with_appearance(&mut frames, &frame_embeds, &rounds, None, 640, 360);

    // Post-clinch: tid=2 (wearing emb_red) MUST be locked to Red, tid=1 (wearing emb_blue) MUST be Blue,
    // and edge corner post tid=99 MUST stay None!
    for f in &frames[12..25] {
        let p_red = f.persons.iter().find(|p| p.track_id == 2).unwrap();
        let p_blue = f.persons.iter().find(|p| p.track_id == 1).unwrap();
        let p_post = f.persons.iter().find(|p| p.track_id == 99).unwrap();
        assert_eq!(p_red.corner, Some(Corner::Red), "frame {} swapped tid=2", f.pts_ms);
        assert_eq!(p_blue.corner, Some(Corner::Blue), "frame {} swapped tid=1", f.pts_ms);
        assert_eq!(p_post.corner, None, "frame {} assigned corner post", f.pts_ms);
    }
}

#[test]
fn tracker_rejects_cross_ring_teleport_and_retires_static_low_conf_ghost() {
    let mut tracker = FighterTracker::new();
    let emb = make_embed(
        vec![1.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0],
        vec![0.5, 0.5, 0.0],
        0.45,
    );

    let (f0, _) = tracker.step_with_embeds(
        0,
        0,
        vec![make_person(0, [100.0, 100.0, 160.0, 260.0], 0.90, (120.0, 255.0, 0.9), (140.0, 255.0, 0.9))],
        std::slice::from_ref(&emb),
    );
    let orig_tid = f0[0].track_id;

    // Frame 1: detection teleports 420px (Stage 3 cap for dt=1 is 0.9 * 160 = 144px)
    let (f1, _) = tracker.step_with_embeds(
        1,
        125,
        vec![make_person(0, [520.0, 100.0, 580.0, 260.0], 0.90, (540.0, 255.0, 0.9), (560.0, 255.0, 0.9))],
        std::slice::from_ref(&emb),
    );
    assert_ne!(f1[0].track_id, orig_tid, "cross-ring teleport must spawn a new track_id");

    // Low-conf streak retires track after 15 consecutive low-conf matches.
    let mut ghost_tracker = FighterTracker::new();
    let (g0, _) = ghost_tracker.step_with_embeds(
        0,
        0,
        vec![make_person(0, [550.0, 100.0, 610.0, 260.0], 0.85, (570.0, 255.0, 0.9), (590.0, 255.0, 0.9))],
        std::slice::from_ref(&emb),
    );
    let ghost_tid = g0[0].track_id;
    for i in 1..=16u32 {
        let _ = ghost_tracker.step_with_embeds(
            i,
            u64::from(i) * 125,
            vec![make_person(0, [550.0, 100.0, 610.0, 260.0], 0.35, (570.0, 255.0, 0.9), (590.0, 255.0, 0.9))],
            std::slice::from_ref(&emb),
        );
    }
    let (g_after, _) = ghost_tracker.step_with_embeds(
        17,
        17 * 125,
        vec![make_person(0, [550.0, 100.0, 610.0, 260.0], 0.85, (570.0, 255.0, 0.9), (590.0, 255.0, 0.9))],
        &[emb],
    );
    assert_ne!(g_after[0].track_id, ghost_tid, "low-conf streak track must retire");
}

#[cfg(feature = "onnx-dynamic")]
#[test]
#[ignore = "requires KBA_TEST_ORT_LIB and KBA_TEST_YOLO26_DIR pointing to real ONNX Runtime 1.20.1 and yolo26n/s/m-pose.onnx files"]
fn real_ort_loads_and_runs_yolo26_onnx_models_from_env() {
    use boxing_vision::{PoseDetector, YoloPoseOnnxDetector};
    use std::path::PathBuf;

    let ort_lib = PathBuf::from(
        std::env::var("KBA_TEST_ORT_LIB").expect("KBA_TEST_ORT_LIB env var required"),
    );
    let model_dir = PathBuf::from(
        std::env::var("KBA_TEST_YOLO26_DIR").expect("KBA_TEST_YOLO26_DIR env var required"),
    );

    let rgb = vec![127u8; 640 * 360 * 3];
    let target_model = std::env::var("KBA_TEST_YOLO26_MODEL").ok();
    let models: Vec<&str> = match target_model.as_deref() {
        Some(m) if !m.trim().is_empty() => vec![m.trim()],
        _ => vec!["yolo26n-pose", "yolo26s-pose", "yolo26m-pose"],
    };
    for model_id in models {
        let model_path = model_dir.join(format!("{model_id}.onnx"));
        assert!(
            model_path.is_file(),
            "missing model file: {}",
            model_path.display()
        );
        let mut detector =
            YoloPoseOnnxDetector::load_with_runtime(&ort_lib, &model_path, model_id, 640, 0.25)
                .unwrap_or_else(|e| panic!("failed to load {model_id}: {e}"));
        let dets = detector
            .detect(&rgb, 640, 360)
            .unwrap_or_else(|e| panic!("failed to run {model_id}: {e}"));
        eprintln!("{model_id}: loaded & ran cleanly (detections={})", dets.len());
        drop(detector);
    }
}
