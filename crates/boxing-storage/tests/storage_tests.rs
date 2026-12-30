use std::collections::BTreeMap;

use boxing_domain::{
    AiProviderType, CoachingReportV1, ConfidenceLevel, Corner, CornerCoachingReport, DateSource,
    DetectedPerson, EvidencedPoint, KeyEvent, Keypoint, MissionOperator, PoseFrame, PunchType,
    RingCalibration, RoundMetrics, RoundSegment,
};
use boxing_storage::{
    lookup_frame_by_pts, read_bpose, write_bpose, BposeFile, BposeHeader, MemorySecretStore,
    NewAiProviderConfig, NewBoxerProfile, NewCoachingReport, NewMission, NewRingPreset, NewSession,
    SecretStore, StorageRepo, BPOSE_VERSION, DEFAULT_BLUE_NAME, DEFAULT_BLUE_PROFILE_ID,
    DEFAULT_RED_NAME, DEFAULT_RED_PROFILE_ID, DEFAULT_TENANT_ID, DEFAULT_USER_ID,
};
use serde_json::json;
use tempfile::tempdir;

fn make_keypoint(x: f32, y: f32) -> Keypoint {
    Keypoint { x, y, conf: 0.9 }
}

fn make_sample_frame(frame_idx: u32, pts_ms: u64) -> PoseFrame {
    let kpts = [make_keypoint(frame_idx as f32 * 0.5, 10.0); 17];
    let smooth_kpts = [make_keypoint(frame_idx as f32 * 0.5 + 0.1, 10.1); 17];
    PoseFrame {
        frame_idx,
        pts_ms,
        persons: vec![
            DetectedPerson {
                corner: Some(Corner::Red),
                track_id: 1,
                bbox: [10.0, 20.0, 110.0, 220.0],
                conf: 0.95,
                kpts,
                smooth_kpts,
            },
            DetectedPerson {
                corner: Some(Corner::Blue),
                track_id: 2,
                bbox: [200.0, 20.0, 300.0, 220.0],
                conf: 0.92,
                kpts,
                smooth_kpts,
            },
        ],
    }
}

fn make_sample_report(corner_red: Corner, corner_blue: Corner) -> CoachingReportV1 {
    CoachingReportV1 {
        schema_version: 1,
        red: CornerCoachingReport {
            corner: corner_red,
            summary_ko: "홍코너 요약".to_string(),
            offense_review_ko: "공격 리뷰".to_string(),
            defense_review_ko: "수비 리뷰".to_string(),
            strengths: vec![EvidencedPoint {
                title_ko: "잽 속도".to_string(),
                detail_ko: "초반 잽이 빠름".to_string(),
                solution_ko: "원투 연결 유지".to_string(),
                event_ids: vec!["evt-1".to_string()],
            }],
            weaknesses: vec![],
            drills: vec![],
            missions: vec![],
            role_model_ids: vec![],
            tactical_plan: None,
            round_notes: vec![],
        },
        blue: CornerCoachingReport {
            corner: corner_blue,
            summary_ko: "청코너 요약".to_string(),
            offense_review_ko: "공격 리뷰".to_string(),
            defense_review_ko: "수비 리뷰".to_string(),
            strengths: vec![],
            weaknesses: vec![],
            drills: vec![],
            missions: vec![],
            role_model_ids: vec![],
            tactical_plan: None,
            round_notes: vec![],
        },
    }
}

#[test]
fn bpose_roundtrip_and_pts_binary_search() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("poses").join("session-1.bpose");

    // First 4 non-uniform VFR timestamps: 0, 17, 50, 66, then alternating 17/33/16ms steps.
    let mut pts_values = vec![0_u64, 17, 50, 66];
    let mut cur = 66_u64;
    for i in 4..100 {
        let step = match i % 3 {
            0 => 17,
            1 => 33,
            _ => 16,
        };
        cur += step;
        pts_values.push(cur);
    }
    assert_eq!(pts_values.len(), 100);

    let frames: Vec<PoseFrame> = pts_values
        .iter()
        .enumerate()
        .map(|(i, &pts_ms)| make_sample_frame(i as u32, pts_ms))
        .collect();

    let file = BposeFile {
        header: BposeHeader {
            version: BPOSE_VERSION,
            fps: 30.0,
            width: 1920,
            height: 1080,
            model_id: "yolo26n-pose".to_string(),
            frame_count: frames.len() as u32,
            ring_json: serde_json::to_string(&RingCalibration::default()).expect("ring json"),
        },
        frames,
    };

    write_bpose(&path, &file).expect("write_bpose");

    // Verify wire prefix: b"BPOS" + u16 LE version + u32 LE header length.
    let raw = std::fs::read(&path).expect("read raw bytes");
    assert_eq!(&raw[0..4], b"BPOS");
    assert_eq!(u16::from_le_bytes([raw[4], raw[5]]), BPOSE_VERSION);
    let header_len = u32::from_le_bytes([raw[6], raw[7], raw[8], raw[9]]);
    assert!(header_len > 0);
    assert!(raw.len() > 10 + header_len as usize);

    let loaded = read_bpose(&path).expect("read_bpose");
    assert_eq!(loaded, file);

    // Binary search nearest frame checks.
    assert_eq!(
        lookup_frame_by_pts(&loaded.frames, 48).map(|f| f.pts_ms),
        Some(50)
    );
    assert_eq!(
        lookup_frame_by_pts(&loaded.frames, 0).map(|f| f.pts_ms),
        Some(0)
    );
    assert_eq!(
        lookup_frame_by_pts(&loaded.frames, 17).map(|f| f.pts_ms),
        Some(17)
    );
    assert_eq!(
        lookup_frame_by_pts(&loaded.frames, u64::MAX).map(|f| f.pts_ms),
        Some(cur)
    );
    assert_eq!(lookup_frame_by_pts(&[], 48), None);
}

#[tokio::test]
async fn sqlite_wal_and_no_plaintext_secret_column() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("boxing.db");

    let repo = StorageRepo::open_sqlite(&db_path)
        .await
        .expect("open_sqlite");

    let journal_mode: String = sqlx::query_scalar("PRAGMA journal_mode;")
        .fetch_one(repo.pool())
        .await
        .expect("journal_mode");
    assert_eq!(journal_mode.to_lowercase(), "wal");

    let foreign_keys: i64 = sqlx::query_scalar("PRAGMA foreign_keys;")
        .fetch_one(repo.pool())
        .await
        .expect("foreign_keys");
    assert_eq!(foreign_keys, 1);

    // Verify all 11 tables exist and have tenant_id column.
    let expected_tables = [
        "users",
        "boxer_profiles",
        "ring_presets",
        "sparring_sessions",
        "rounds",
        "round_metrics",
        "key_events",
        "coaching_reports",
        "training_missions",
        "role_model_catalog",
        "ai_provider_configs",
    ];
    for table in expected_tables {
        let sql = format!("PRAGMA table_info({table});");
        let rows: Vec<(i64, String, String, i64, Option<String>, i64)> = sqlx::query_as(&sql)
            .fetch_all(repo.pool())
            .await
            .expect("table_info");
        let cols: Vec<&str> = rows.iter().map(|r| r.1.as_str()).collect();
        assert!(
            cols.contains(&"tenant_id"),
            "table {table} must contain tenant_id, got {cols:?}"
        );
        if table == "ai_provider_configs" {
            assert!(cols.contains(&"secret_ref"));
            assert!(!cols.contains(&"api_key"));
            assert!(!cols.contains(&"api_key_plaintext"));
            assert!(!cols.contains(&"secret"));
        }
        if table == "boxer_profiles" {
            assert!(cols.contains(&"is_anonymous"));
        }
        if table == "sparring_sessions" {
            assert!(cols.contains(&"primary_corner"));
        }
        if table == "rounds" {
            assert!(cols.contains(&"is_partial"));
        }
    }

    // Verify default seeds.
    let user_tenant: String = sqlx::query_scalar("SELECT tenant_id FROM users WHERE id = ?")
        .bind(DEFAULT_USER_ID)
        .fetch_one(repo.pool())
        .await
        .expect("default user");
    assert_eq!(user_tenant, DEFAULT_TENANT_ID);

    let profiles = repo.list_boxer_profiles().await.expect("list profiles");
    let red = profiles
        .iter()
        .find(|p| p.id == DEFAULT_RED_PROFILE_ID)
        .expect("default red");
    let blue = profiles
        .iter()
        .find(|p| p.id == DEFAULT_BLUE_PROFILE_ID)
        .expect("default blue");
    assert_eq!(red.name, DEFAULT_RED_NAME);
    assert!(red.is_anonymous);
    assert_eq!(blue.name, DEFAULT_BLUE_NAME);
    assert!(blue.is_anonymous);

    // Verify secrets live in SecretStore, not ai_provider_configs.
    let secrets = MemorySecretStore::new();
    secrets
        .set_secret("provider/anthropic", "sk-test-123")
        .expect("set secret");
    assert_eq!(
        secrets.get_secret("provider/anthropic").expect("get"),
        Some("sk-test-123".to_string())
    );
    repo.upsert_ai_provider_config(&NewAiProviderConfig {
        id: "anthropic-main".to_string(),
        provider_type: AiProviderType::Anthropic,
        display_name: "Anthropic Claude".to_string(),
        base_url: None,
        default_model: Some("claude-sonnet-4".to_string()),
        supports_vision: true,
        default_params_json: json!({ "temperature": 0.3 }).to_string(),
        secret_ref: Some("provider/anthropic".to_string()),
        enabled: true,
        priority: 10,
    })
    .await
    .expect("upsert provider config");
    let configs = repo.list_ai_provider_configs().await.expect("list configs");
    assert_eq!(configs.len(), 1);
    assert_eq!(configs[0].secret_ref.as_deref(), Some("provider/anthropic"));

    secrets
        .delete_secret("provider/anthropic")
        .expect("delete secret");
    assert_eq!(secrets.get_secret("provider/anthropic").expect("get"), None);
}

#[tokio::test]
async fn anonymous_profile_excluded_from_pending_missions() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("missions.db");
    let repo = StorageRepo::open_sqlite(&db_path)
        .await
        .expect("open_sqlite");

    let kim = repo
        .upsert_boxer_profile(&NewBoxerProfile {
            id: "profile-kim".to_string(),
            name: "김복서".to_string(),
            stance: "orthodox".to_string(),
            weight_class: Some("welter".to_string()),
            notes: None,
            is_anonymous: false,
        })
        .await
        .expect("upsert kim");
    assert!(!kim.is_anonymous);

    // Session 1: anonymous 홍프로 on Red, plus real boxer 김복서 on Red in a separate session.
    let anon_s1 = repo
        .create_session(&NewSession {
            id: "sess-anon-1".to_string(),
            video_path: "/videos/anon1.mp4".to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-01".to_string(),
            date_source: DateSource::Manual,
            duration_ms: 180_000,
            fps: 30.0,
            width: 1280,
            height: 720,
            red_profile_id: Some(DEFAULT_RED_PROFILE_ID.to_string()),
            blue_profile_id: Some(DEFAULT_BLUE_PROFILE_ID.to_string()),
            red_display_name: None,
            blue_display_name: None,
            primary_corner: Some(Corner::Red),
            ring_preset_id: None,
            calibration_json: None,
            pose_cache_path: None,
            pose_model_id: None,
            status: "completed".to_string(),
        })
        .await
        .expect("create anon_s1");
    assert_eq!(anon_s1.red_display_name, DEFAULT_RED_NAME);
    assert_eq!(anon_s1.blue_display_name, DEFAULT_BLUE_NAME);

    let kim_s1 = repo
        .create_session(&NewSession {
            id: "sess-kim-1".to_string(),
            video_path: "/videos/kim1.mp4".to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-10".to_string(),
            date_source: DateSource::Metadata,
            duration_ms: 180_000,
            fps: 30.0,
            width: 1280,
            height: 720,
            red_profile_id: Some(kim.id.clone()),
            blue_profile_id: Some(DEFAULT_BLUE_PROFILE_ID.to_string()),
            red_display_name: Some("김복서".to_string()),
            blue_display_name: None,
            primary_corner: Some(Corner::Red),
            ring_preset_id: None,
            calibration_json: None,
            pose_cache_path: None,
            pose_model_id: None,
            status: "completed".to_string(),
        })
        .await
        .expect("create kim_s1");

    // Session 2 on the same day with 김복서 moved from Red -> Blue.
    let kim_s2 = repo
        .create_session(&NewSession {
            id: "sess-kim-2".to_string(),
            video_path: "/videos/kim2.mp4".to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-10".to_string(),
            date_source: DateSource::Metadata,
            duration_ms: 180_000,
            fps: 30.0,
            width: 1280,
            height: 720,
            red_profile_id: Some(DEFAULT_RED_PROFILE_ID.to_string()),
            blue_profile_id: Some(kim.id.clone()),
            red_display_name: None,
            blue_display_name: Some("김복서".to_string()),
            primary_corner: Some(Corner::Blue),
            ring_preset_id: None,
            calibration_json: None,
            pose_cache_path: None,
            pose_model_id: None,
            status: "registered".to_string(),
        })
        .await
        .expect("create kim_s2");

    repo.insert_missions(&[
        NewMission {
            id: "m-anon".to_string(),
            session_id: anon_s1.id.clone(),
            profile_id: DEFAULT_RED_PROFILE_ID.to_string(),
            corner: Corner::Red,
            title: "익명 가드 유지".to_string(),
            metric_key: "guard_drop_rate".to_string(),
            operator: MissionOperator::Lte,
            target_value: 15.0,
            baseline_value: 25.0,
        },
        NewMission {
            id: "m-kim".to_string(),
            session_id: kim_s1.id.clone(),
            profile_id: kim.id.clone(),
            corner: Corner::Red,
            title: "가드 드롭 줄이기".to_string(),
            metric_key: "guard_drop_rate".to_string(),
            operator: MissionOperator::Lte,
            target_value: 18.0,
            baseline_value: 30.0,
        },
    ])
    .await
    .expect("insert missions");

    // Anonymous profile must always return empty.
    let anon_pending = repo
        .find_pending_missions_for_profile(DEFAULT_RED_PROFILE_ID, "2026-12-31", "sess-other")
        .await
        .expect("anon pending");
    assert!(anon_pending.is_empty());

    // Named profile finds pending mission even on same-day follow-up and when corner flips Red -> Blue.
    let kim_pending = repo
        .find_pending_missions_for_profile(&kim.id, &kim_s2.recorded_date, &kim_s2.id)
        .await
        .expect("kim pending");
    assert_eq!(kim_pending.len(), 1);
    assert_eq!(kim_pending[0].id, "m-kim");
    assert_eq!(kim_pending[0].profile_id, kim.id);
    assert_eq!(kim_pending[0].corner, Corner::Red);
    assert_eq!(kim_pending[0].operator, MissionOperator::Lte);
    assert_eq!(kim_pending[0].status, "pending");

    // Excluding the mission's own session excludes it.
    let excluded = repo
        .find_pending_missions_for_profile(&kim.id, "2026-12-10", &kim_s1.id)
        .await
        .expect("kim excluded");
    assert!(excluded.is_empty());

    // Once evaluated, it no longer appears as pending.
    repo.update_mission_eval("m-kim", &kim_s2.id, 16.0, "achieved")
        .await
        .expect("eval mission");
    let after_eval = repo
        .find_pending_missions_for_profile(&kim.id, "2026-12-31", "sess-future")
        .await
        .expect("after eval");
    assert!(after_eval.is_empty());
}

#[tokio::test]
async fn repository_crud_reports_and_calendar_summary() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("crud.db");
    let repo = StorageRepo::open_sqlite(&db_path)
        .await
        .expect("open_sqlite");

    let preset = repo
        .upsert_ring_preset(&NewRingPreset {
            id: "ring-1".to_string(),
            name: "체육관 A링".to_string(),
            calibration: RingCalibration::default(),
            roi_polygon_json: Some("[]".to_string()),
            timer_fingerprint_blob: Some(vec![1, 2, 3, 4]),
        })
        .await
        .expect("upsert preset");
    assert_eq!(repo.list_ring_presets().await.expect("list presets"), vec![preset.clone()]);

    repo.create_session(&NewSession {
        id: "s-1".to_string(),
        video_path: "/videos/old.mp4".to_string(),
        proxy_path: None,
        video_hash: Some("abc".to_string()),
        recorded_date: "2026-12-15".to_string(),
        date_source: DateSource::Filename,
        duration_ms: 180_000,
        fps: 30.0,
        width: 1920,
        height: 1080,
        red_profile_id: None,
        blue_profile_id: None,
        red_display_name: None,
        blue_display_name: None,
        primary_corner: None,
        ring_preset_id: Some(preset.id),
        calibration_json: None,
        pose_cache_path: Some("data/poses/s-1.bpose".to_string()),
        pose_model_id: Some("yolo26n-pose".to_string()),
        status: "completed".to_string(),
    })
    .await
    .expect("create session");

    repo.update_session_video_path("s-1", "/videos/moved.mp4", Some("/proxy/s-1.mp4"))
        .await
        .expect("update path");
    let s = repo.get_session("s-1").await.expect("get").expect("some");
    assert_eq!(s.video_path, "/videos/moved.mp4");
    assert_eq!(s.proxy_path.as_deref(), Some("/proxy/s-1.mp4"));

    let range = repo
        .list_sessions_by_date_range("2026-12-01", "2026-12-31")
        .await
        .expect("range");
    assert_eq!(range.len(), 1);

    let rounds = vec![RoundSegment {
        id: "r-1".to_string(),
        round_number: 1,
        label: "R1".to_string(),
        start_ms: 0,
        end_ms: 180_000,
        is_partial: true,
        detect_source: "audio".to_string(),
        confidence: 0.9,
        corner_swapped: false,
    }];
    repo.replace_rounds("s-1", &rounds)
        .await
        .expect("replace rounds");
    assert_eq!(repo.list_rounds("s-1").await.expect("list rounds"), rounds);

    let mut breakdown = BTreeMap::new();
    breakdown.insert(PunchType::Jab, 12);
    let metrics = vec![
        RoundMetrics {
            round_id: "r-1".to_string(),
            corner: Corner::Red,
            punch_total: 12,
            punches_per_min: 4.0,
            punch_breakdown: breakdown.clone(),
            wrist_speed_avg_mps: 6.1,
            wrist_speed_max_mps: 9.2,
            speed_unit: "m/s".to_string(),
            distance_moved_m: 45.0,
            center_control_pct: 58.0,
            range_dist_pct: [0.3, 0.5, 0.2],
            guard_keep_pct: 75.0,
            guard_drop_count: 3,
            recoil_avg_ms: 180.0,
            slip_weave_count: 4,
            near_exchange_rate: 0.4,
            fatigue_delta_pct: None,
            offense_score: 70.0,
            defense_score: 80.0,
            total_score: 75.0,
            score_breakdown: json!({ "jab": 12 }),
            confidence: ConfidenceLevel::High,
        },
        RoundMetrics {
            round_id: "r-1".to_string(),
            corner: Corner::Blue,
            punch_total: 9,
            punches_per_min: 3.0,
            punch_breakdown: breakdown,
            wrist_speed_avg_mps: 5.5,
            wrist_speed_max_mps: 8.8,
            speed_unit: "m/s".to_string(),
            distance_moved_m: 42.0,
            center_control_pct: 42.0,
            range_dist_pct: [0.25, 0.5, 0.25],
            guard_keep_pct: 68.0,
            guard_drop_count: 5,
            recoil_avg_ms: 210.0,
            slip_weave_count: 2,
            near_exchange_rate: 0.35,
            fatigue_delta_pct: Some(-5.0),
            offense_score: 62.0,
            defense_score: 68.0,
            total_score: 65.0,
            score_breakdown: json!({ "jab": 9 }),
            confidence: ConfidenceLevel::Medium,
        },
    ];
    let events = vec![KeyEvent {
        id: "evt-1".to_string(),
        round_id: "r-1".to_string(),
        corner: Corner::Red,
        event_type: "guard_drop".to_string(),
        start_ms: 1000,
        end_ms: 2000,
        peak_ms: 1500,
        metric_value: 0.42,
        severity: "warn".to_string(),
        summary_hint: "가드 하강".to_string(),
        keyframe_path: Some("keyframes/evt-1.jpg".to_string()),
    }];
    repo.replace_round_metrics_and_events("s-1", &metrics, &events)
        .await
        .expect("replace metrics and events");
    assert_eq!(
        repo.list_round_metrics("s-1").await.expect("list metrics"),
        metrics
    );
    assert_eq!(
        repo.list_key_events("s-1").await.expect("list events"),
        events
    );

    // Coaching report versioning: second active report deactivates the first.
    repo.insert_coaching_report(&NewCoachingReport {
        id: "rep-1".to_string(),
        session_id: "s-1".to_string(),
        provider_id: "rule".to_string(),
        model_name: "rule-v1".to_string(),
        inference_params_json: "{}".to_string(),
        raw_think_excerpt: None,
        report: make_sample_report(Corner::Red, Corner::Blue),
        language_check_passed: true,
        is_active: true,
    })
    .await
    .expect("insert rep-1");
    repo.insert_coaching_report(&NewCoachingReport {
        id: "rep-2".to_string(),
        session_id: "s-1".to_string(),
        provider_id: "ollama".to_string(),
        model_name: "gemma4:e4b".to_string(),
        inference_params_json: json!({ "vision_keyframes": 6 }).to_string(),
        raw_think_excerpt: Some("thinking".to_string()),
        report: make_sample_report(Corner::Red, Corner::Blue),
        language_check_passed: true,
        is_active: true,
    })
    .await
    .expect("insert rep-2");

    let active = repo
        .get_active_coaching_report("s-1")
        .await
        .expect("get active")
        .expect("some active");
    assert_eq!(active.id, "rep-2");
    assert!(active.is_active);
    let all_reports = repo.list_coaching_reports("s-1").await.expect("all reports");
    assert_eq!(all_reports.len(), 2);
    assert_eq!(all_reports.iter().filter(|r| r.is_active).count(), 1);

    let month = repo.get_calendar_month("2026-12").await.expect("calendar");
    assert_eq!(month.len(), 1);
    assert_eq!(month[0].date, "2026-12-15");
    assert_eq!(month[0].session_count, 1);
    assert_eq!(month[0].sessions[0].red_avg_score, Some(75.0));
    assert_eq!(month[0].sessions[0].blue_avg_score, Some(65.0));
}

#[tokio::test]
async fn in_memory_sqlite_shares_schema_across_concurrent_queries() {
    let repo = StorageRepo::open_sqlite(std::path::Path::new(":memory:"))
        .await
        .expect("open in-memory sqlite");

    assert_eq!(repo.pool().options().get_max_connections(), 1);

    // Run concurrent reads against the pool; with >1 connection on `:memory:`,
    // SQLite would open fresh empty DBs missing the migrated schema and seeds.
    let (r1, r2, r3, r4, r5, r6) = tokio::try_join!(
        repo.list_boxer_profiles(),
        repo.list_boxer_profiles(),
        repo.list_boxer_profiles(),
        repo.list_boxer_profiles(),
        repo.list_boxer_profiles(),
        repo.list_boxer_profiles(),
    )
    .expect("concurrent profile reads on :memory:");

    for profiles in [r1, r2, r3, r4, r5, r6] {
        assert!(profiles.iter().any(|p| p.id == DEFAULT_RED_PROFILE_ID));
        assert!(profiles.iter().any(|p| p.id == DEFAULT_BLUE_PROFILE_ID));
    }

    // Verify writes are visible to subsequent queries on the same in-memory DB.
    repo.create_session(&NewSession {
        id: "mem-s1".to_string(),
        video_path: "/videos/mem.mp4".to_string(),
        proxy_path: None,
        video_hash: None,
        recorded_date: "2026-12-28".to_string(),
        date_source: DateSource::Manual,
        duration_ms: 60_000,
        fps: 30.0,
        width: 1280,
        height: 720,
        red_profile_id: Some(DEFAULT_RED_PROFILE_ID.to_string()),
        blue_profile_id: Some(DEFAULT_BLUE_PROFILE_ID.to_string()),
        red_display_name: None,
        blue_display_name: None,
        primary_corner: None,
        ring_preset_id: None,
        calibration_json: None,
        pose_cache_path: None,
        pose_model_id: None,
        status: "registered".to_string(),
    })
    .await
    .expect("create session on :memory:");

    let (g1, g2, g3, g4) = tokio::try_join!(
        repo.get_session("mem-s1"),
        repo.get_session("mem-s1"),
        repo.get_session("mem-s1"),
        repo.get_session("mem-s1"),
    )
    .expect("concurrent session reads on :memory:");
    for got in [g1, g2, g3, g4] {
        assert_eq!(got.map(|s| s.id), Some("mem-s1".to_string()));
    }
}
