use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Duration;

use boxing_domain::{
    normalize_corner_name, AiProviderType, CoachingReportV1, ConfidenceLevel, Corner, DateSource,
    KeyEvent, MissionOperator, PunchType, RingCalibration, RoundMetrics, RoundSegment,
};
use serde::{Deserialize, Serialize};
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteRow};
use sqlx::{Row, SqlitePool};

use crate::{Result, StorageError};

pub const DEFAULT_TENANT_ID: &str = "local";
pub const DEFAULT_USER_ID: &str = "local-user";
pub const DEFAULT_RED_PROFILE_ID: &str = "default-red";
pub const DEFAULT_BLUE_PROFILE_ID: &str = "default-blue";

pub use boxing_domain::{DEFAULT_BLUE_NAME, DEFAULT_RED_NAME};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoxerProfileRow {
    pub id: String,
    pub tenant_id: String,
    pub owner_user_id: Option<String>,
    pub name: String,
    pub stance: String,
    pub weight_class: Option<String>,
    pub notes: Option<String>,
    pub is_anonymous: bool,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewBoxerProfile {
    pub id: String,
    pub name: String,
    pub stance: String,
    pub weight_class: Option<String>,
    pub notes: Option<String>,
    pub is_anonymous: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RingPresetRow {
    pub id: String,
    pub tenant_id: String,
    pub name: String,
    pub calibration: RingCalibration,
    pub roi_polygon_json: Option<String>,
    pub timer_fingerprint_blob: Option<Vec<u8>>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewRingPreset {
    pub id: String,
    pub name: String,
    pub calibration: RingCalibration,
    pub roi_polygon_json: Option<String>,
    pub timer_fingerprint_blob: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionRow {
    pub id: String,
    pub tenant_id: String,
    pub owner_user_id: Option<String>,
    pub video_path: String,
    pub proxy_path: Option<String>,
    pub video_hash: Option<String>,
    pub recorded_date: String,
    pub date_source: DateSource,
    pub duration_ms: u64,
    pub fps: f32,
    pub width: u32,
    pub height: u32,
    pub red_profile_id: Option<String>,
    pub blue_profile_id: Option<String>,
    pub red_display_name: String,
    pub blue_display_name: String,
    pub primary_corner: Option<Corner>,
    pub ring_preset_id: Option<String>,
    pub calibration_json: Option<String>,
    pub pose_cache_path: Option<String>,
    pub pose_model_id: Option<String>,
    pub status: String,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewSession {
    pub id: String,
    pub video_path: String,
    pub proxy_path: Option<String>,
    pub video_hash: Option<String>,
    pub recorded_date: String,
    pub date_source: DateSource,
    pub duration_ms: u64,
    pub fps: f32,
    pub width: u32,
    pub height: u32,
    pub red_profile_id: Option<String>,
    pub blue_profile_id: Option<String>,
    pub red_display_name: Option<String>,
    pub blue_display_name: Option<String>,
    pub primary_corner: Option<Corner>,
    pub ring_preset_id: Option<String>,
    pub calibration_json: Option<String>,
    pub pose_cache_path: Option<String>,
    pub pose_model_id: Option<String>,
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoachingReportRow {
    pub id: String,
    pub tenant_id: String,
    pub session_id: String,
    pub provider_id: String,
    pub model_name: String,
    pub inference_params_json: String,
    pub raw_think_excerpt: Option<String>,
    pub report: CoachingReportV1,
    pub language_check_passed: bool,
    pub is_active: bool,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewCoachingReport {
    pub id: String,
    pub session_id: String,
    pub provider_id: String,
    pub model_name: String,
    pub inference_params_json: String,
    pub raw_think_excerpt: Option<String>,
    pub report: CoachingReportV1,
    pub language_check_passed: bool,
    pub is_active: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MissionRow {
    pub id: String,
    pub tenant_id: String,
    pub session_id: String,
    pub profile_id: String,
    pub corner: Corner,
    pub title: String,
    pub metric_key: String,
    pub operator: MissionOperator,
    pub target_value: f32,
    pub baseline_value: f32,
    pub eval_session_id: Option<String>,
    pub eval_value: Option<f32>,
    pub status: String,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewMission {
    pub id: String,
    pub session_id: String,
    pub profile_id: String,
    pub corner: Corner,
    pub title: String,
    pub metric_key: String,
    pub operator: MissionOperator,
    pub target_value: f32,
    pub baseline_value: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MissionEvalUpdate {
    pub mission_id: String,
    pub eval_session_id: String,
    pub eval_value: f32,
    pub status: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SessionPoseUpdate {
    pub session_id: String,
    pub pose_cache_path: String,
    pub pose_model_id: String,
    pub duration_ms: u64,
    pub fps: f32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AiProviderConfigRow {
    pub id: String,
    pub tenant_id: String,
    pub provider_type: AiProviderType,
    pub display_name: String,
    pub base_url: Option<String>,
    pub default_model: Option<String>,
    pub supports_vision: bool,
    pub default_params_json: String,
    pub secret_ref: Option<String>,
    pub enabled: bool,
    pub priority: i32,
    pub updated_at: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewAiProviderConfig {
    pub id: String,
    pub provider_type: AiProviderType,
    pub display_name: String,
    pub base_url: Option<String>,
    pub default_model: Option<String>,
    pub supports_vision: bool,
    pub default_params_json: String,
    pub secret_ref: Option<String>,
    pub enabled: bool,
    pub priority: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalendarSessionSummary {
    pub session_id: String,
    pub red_display_name: String,
    pub blue_display_name: String,
    pub primary_corner: Option<Corner>,
    pub red_avg_score: Option<f32>,
    pub blue_avg_score: Option<f32>,
    pub status: String,
    pub pending_mission_count: u32,
    pub achieved_mission_count: u32,
    pub partial_mission_count: u32,
    pub missed_mission_count: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalendarDaySummary {
    pub date: String,
    pub session_count: u32,
    pub sessions: Vec<CalendarSessionSummary>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionCornerTrendAggregate {
    pub session_id: String,
    pub recorded_date: String,
    pub corner: Corner,
    pub display_name: String,
    pub round_count: u32,
    pub avg_offense_score: f32,
    pub avg_defense_score: f32,
    pub avg_total_score: f32,
    pub total_punches: u32,
    pub avg_guard_keep_pct: f32,
    pub avg_wrist_speed_mps: f32,
}

#[derive(Debug, Clone)]
pub struct StorageRepo {
    pool: SqlitePool,
}

impl StorageRepo {
    /// Opens (or creates) a SQLite database in WAL mode with foreign keys enabled,
    /// runs schema migrations, and ensures default local tenant seeds exist.
    pub async fn open_sqlite(db_path: &Path) -> Result<Self> {
        let is_memory = db_path == Path::new(":memory:");
        if !is_memory {
            if let Some(parent) = db_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
        }

        let options = SqliteConnectOptions::new()
            .filename(db_path)
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal)
            .foreign_keys(true)
            .busy_timeout(Duration::from_secs(5));

        // Each `:memory:` SQLite connection creates an isolated empty database,
        // so keep a single pooled connection so all queries share schema and seeds.
        let max_connections = if is_memory { 1 } else { 5 };
        let pool = SqlitePoolOptions::new()
            .max_connections(max_connections)
            .connect_with(options)
            .await?;

        sqlx::migrate!("./migrations").run(&pool).await?;

        Ok(Self { pool })
    }

    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    pub async fn upsert_boxer_profile(&self, input: &NewBoxerProfile) -> Result<BoxerProfileRow> {
        let is_anon = i64::from(input.is_anonymous);
        sqlx::query(
            r#"
            INSERT INTO boxer_profiles (
                id, tenant_id, owner_user_id, name, stance, weight_class, notes, is_anonymous
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                stance = excluded.stance,
                weight_class = excluded.weight_class,
                notes = excluded.notes,
                is_anonymous = excluded.is_anonymous
            "#,
        )
        .bind(&input.id)
        .bind(DEFAULT_TENANT_ID)
        .bind(DEFAULT_USER_ID)
        .bind(&input.name)
        .bind(&input.stance)
        .bind(&input.weight_class)
        .bind(&input.notes)
        .bind(is_anon)
        .execute(&self.pool)
        .await?;

        let row = sqlx::query(
            r#"
            SELECT id, tenant_id, owner_user_id, name, stance, weight_class, notes, is_anonymous, created_at
            FROM boxer_profiles
            WHERE id = ?
            "#,
        )
        .bind(&input.id)
        .fetch_one(&self.pool)
        .await?;

        decode_boxer_profile_row(&row)
    }

    pub async fn list_boxer_profiles(&self) -> Result<Vec<BoxerProfileRow>> {
        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, owner_user_id, name, stance, weight_class, notes, is_anonymous, created_at
            FROM boxer_profiles
            WHERE tenant_id = ?
            ORDER BY is_anonymous DESC, name ASC, id ASC
            "#,
        )
        .bind(DEFAULT_TENANT_ID)
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(decode_boxer_profile_row).collect()
    }

    pub async fn create_session(&self, input: &NewSession) -> Result<SessionRow> {
        let red_name = normalize_corner_name(input.red_display_name.as_deref(), Corner::Red);
        let blue_name = normalize_corner_name(input.blue_display_name.as_deref(), Corner::Blue);
        let duration_ms = u64_to_i64(input.duration_ms, "duration_ms")?;

        sqlx::query(
            r#"
            INSERT INTO sparring_sessions (
                id, tenant_id, owner_user_id, video_path, proxy_path, video_hash,
                recorded_date, date_source, duration_ms, fps, width, height,
                red_profile_id, blue_profile_id, red_display_name, blue_display_name,
                primary_corner, ring_preset_id, calibration_json, pose_cache_path,
                pose_model_id, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            "#,
        )
        .bind(&input.id)
        .bind(DEFAULT_TENANT_ID)
        .bind(DEFAULT_USER_ID)
        .bind(&input.video_path)
        .bind(&input.proxy_path)
        .bind(&input.video_hash)
        .bind(&input.recorded_date)
        .bind(date_source_to_db(input.date_source))
        .bind(duration_ms)
        .bind(f64::from(input.fps))
        .bind(i64::from(input.width))
        .bind(i64::from(input.height))
        .bind(&input.red_profile_id)
        .bind(&input.blue_profile_id)
        .bind(&red_name)
        .bind(&blue_name)
        .bind(input.primary_corner.map(corner_to_db))
        .bind(&input.ring_preset_id)
        .bind(&input.calibration_json)
        .bind(&input.pose_cache_path)
        .bind(&input.pose_model_id)
        .bind(&input.status)
        .execute(&self.pool)
        .await?;

        self.get_session(&input.id)
            .await?
            .ok_or_else(|| StorageError::NotFound(format!("session {}", input.id)))
    }

    pub async fn get_session(&self, session_id: &str) -> Result<Option<SessionRow>> {
        let row = sqlx::query(
            r#"
            SELECT
                id, tenant_id, owner_user_id, video_path, proxy_path, video_hash,
                recorded_date, date_source, duration_ms, fps, width, height,
                red_profile_id, blue_profile_id, red_display_name, blue_display_name,
                primary_corner, ring_preset_id, calibration_json, pose_cache_path,
                pose_model_id, status, created_at
            FROM sparring_sessions
            WHERE id = ?
            "#,
        )
        .bind(session_id)
        .fetch_optional(&self.pool)
        .await?;

        row.as_ref().map(decode_session_row).transpose()
    }

    pub async fn list_sessions_by_date_range(
        &self,
        from_date: &str,
        to_date: &str,
    ) -> Result<Vec<SessionRow>> {
        let rows = sqlx::query(
            r#"
            SELECT
                id, tenant_id, owner_user_id, video_path, proxy_path, video_hash,
                recorded_date, date_source, duration_ms, fps, width, height,
                red_profile_id, blue_profile_id, red_display_name, blue_display_name,
                primary_corner, ring_preset_id, calibration_json, pose_cache_path,
                pose_model_id, status, created_at
            FROM sparring_sessions
            WHERE tenant_id = ?
              AND recorded_date >= ?
              AND recorded_date <= ?
            ORDER BY recorded_date ASC, created_at ASC, id ASC
            "#,
        )
        .bind(DEFAULT_TENANT_ID)
        .bind(from_date)
        .bind(to_date)
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(decode_session_row).collect()
    }

    pub async fn update_session_video_path(
        &self,
        session_id: &str,
        video_path: &str,
        proxy_path: Option<&str>,
    ) -> Result<()> {
        let res = sqlx::query(
            r#"
            UPDATE sparring_sessions
            SET video_path = ?, proxy_path = COALESCE(?, proxy_path)
            WHERE id = ?
            "#,
        )
        .bind(video_path)
        .bind(proxy_path)
        .bind(session_id)
        .execute(&self.pool)
        .await?;

        if res.rows_affected() == 0 {
            return Err(StorageError::NotFound(format!("session {session_id}")));
        }
        Ok(())
    }

    pub async fn update_session_media_meta(
        &self,
        session_id: &str,
        duration_ms: u64,
        fps: f32,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let res = sqlx::query(
            r#"
            UPDATE sparring_sessions
            SET duration_ms = ?, fps = ?, width = ?, height = ?
            WHERE id = ?
            "#,
        )
        .bind(duration_ms as i64)
        .bind(fps as f64)
        .bind(width as i64)
        .bind(height as i64)
        .bind(session_id)
        .execute(&self.pool)
        .await?;

        if res.rows_affected() == 0 {
            return Err(StorageError::NotFound(format!("session {session_id}")));
        }
        Ok(())
    }

    pub async fn upsert_ring_preset(&self, preset: &NewRingPreset) -> Result<RingPresetRow> {
        let corners_json = serde_json::to_string(&preset.calibration.corners)
            .map_err(|e| StorageError::Serialize(format!("encode ring corners: {e}")))?;
        let red_post_json = serde_json::to_string(&preset.calibration.red_post)
            .map_err(|e| StorageError::Serialize(format!("encode red_post: {e}")))?;
        let blue_post_json = serde_json::to_string(&preset.calibration.blue_post)
            .map_err(|e| StorageError::Serialize(format!("encode blue_post: {e}")))?;

        sqlx::query(
            r#"
            INSERT INTO ring_presets (
                id, tenant_id, name, corners_json, roi_polygon_json,
                ring_width_m, ring_height_m, red_post_json, blue_post_json,
                timer_fingerprint_blob, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                corners_json = excluded.corners_json,
                roi_polygon_json = excluded.roi_polygon_json,
                ring_width_m = excluded.ring_width_m,
                ring_height_m = excluded.ring_height_m,
                red_post_json = excluded.red_post_json,
                blue_post_json = excluded.blue_post_json,
                timer_fingerprint_blob = excluded.timer_fingerprint_blob,
                updated_at = datetime('now')
            "#,
        )
        .bind(&preset.id)
        .bind(DEFAULT_TENANT_ID)
        .bind(&preset.name)
        .bind(corners_json)
        .bind(&preset.roi_polygon_json)
        .bind(f64::from(preset.calibration.width_m))
        .bind(f64::from(preset.calibration.height_m))
        .bind(red_post_json)
        .bind(blue_post_json)
        .bind(&preset.timer_fingerprint_blob)
        .execute(&self.pool)
        .await?;

        let row = sqlx::query(
            r#"
            SELECT
                id, tenant_id, name, corners_json, roi_polygon_json,
                ring_width_m, ring_height_m, red_post_json, blue_post_json,
                timer_fingerprint_blob, created_at, updated_at
            FROM ring_presets
            WHERE id = ?
            "#,
        )
        .bind(&preset.id)
        .fetch_one(&self.pool)
        .await?;

        decode_ring_preset_row(&row)
    }

    pub async fn list_ring_presets(&self) -> Result<Vec<RingPresetRow>> {
        let rows = sqlx::query(
            r#"
            SELECT
                id, tenant_id, name, corners_json, roi_polygon_json,
                ring_width_m, ring_height_m, red_post_json, blue_post_json,
                timer_fingerprint_blob, created_at, updated_at
            FROM ring_presets
            WHERE tenant_id = ?
            ORDER BY name ASC, id ASC
            "#,
        )
        .bind(DEFAULT_TENANT_ID)
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(decode_ring_preset_row).collect()
    }

    pub async fn replace_rounds(&self, session_id: &str, rounds: &[RoundSegment]) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        replace_rounds_in_tx(&mut tx, session_id, rounds).await?;
        tx.commit().await?;
        Ok(())
    }

    pub async fn replace_rounds_and_metrics_and_events(
        &self,
        session_id: &str,
        rounds: &[RoundSegment],
        metrics: &[RoundMetrics],
        events: &[KeyEvent],
    ) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        replace_rounds_in_tx(&mut tx, session_id, rounds).await?;
        replace_round_metrics_and_events_in_tx(&mut tx, session_id, metrics, events).await?;
        tx.commit().await?;
        Ok(())
    }

    pub async fn update_session_pose_and_replace_analysis(
        &self,
        pose: &SessionPoseUpdate,
        rounds: &[RoundSegment],
        metrics: &[RoundMetrics],
        events: &[KeyEvent],
    ) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        let res = sqlx::query(
            r#"
            UPDATE sparring_sessions
            SET pose_cache_path = ?, pose_model_id = ?, duration_ms = ?, fps = ?, width = ?, height = ?
            WHERE id = ? AND tenant_id = ?
            "#,
        )
        .bind(&pose.pose_cache_path)
        .bind(&pose.pose_model_id)
        .bind(u64_to_i64(pose.duration_ms, "duration_ms")?)
        .bind(f64::from(pose.fps))
        .bind(i64::from(pose.width))
        .bind(i64::from(pose.height))
        .bind(&pose.session_id)
        .bind(DEFAULT_TENANT_ID)
        .execute(&mut *tx)
        .await?;
        if res.rows_affected() == 0 {
            return Err(StorageError::NotFound(format!("session {}", pose.session_id)));
        }
        replace_rounds_in_tx(&mut tx, &pose.session_id, rounds).await?;
        replace_round_metrics_and_events_in_tx(&mut tx, &pose.session_id, metrics, events).await?;
        tx.commit().await?;
        Ok(())
    }

    pub async fn list_rounds(&self, session_id: &str) -> Result<Vec<RoundSegment>> {
        let rows = sqlx::query(
            r#"
            SELECT
                id, round_number, label, start_ms, end_ms,
                is_partial, detect_source, confidence, corner_swapped
            FROM rounds
            WHERE session_id = ?
            ORDER BY round_number ASC, start_ms ASC, id ASC
            "#,
        )
        .bind(session_id)
        .fetch_all(&self.pool)
        .await?;

        rows.iter()
            .map(|r| {
                Ok(RoundSegment {
                    id: r.get("id"),
                    round_number: i64_to_u32(r.get("round_number"), "round_number")?,
                    label: r.get("label"),
                    start_ms: i64_to_u64(r.get("start_ms"), "start_ms")?,
                    end_ms: i64_to_u64(r.get("end_ms"), "end_ms")?,
                    is_partial: r.get::<i64, _>("is_partial") != 0,
                    detect_source: r.get("detect_source"),
                    confidence: r.get::<f64, _>("confidence") as f32,
                    corner_swapped: r.get::<i64, _>("corner_swapped") != 0,
                })
            })
            .collect()
    }

    pub async fn replace_round_metrics_and_events(
        &self,
        session_id: &str,
        metrics: &[RoundMetrics],
        events: &[KeyEvent],
    ) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        replace_round_metrics_and_events_in_tx(&mut tx, session_id, metrics, events).await?;
        tx.commit().await?;
        Ok(())
    }

    pub async fn list_round_metrics(&self, session_id: &str) -> Result<Vec<RoundMetrics>> {
        let rows = sqlx::query(
            r#"
            SELECT
                rm.round_id, rm.corner,
                rm.punch_total, rm.punches_per_min, rm.punch_breakdown_json,
                rm.wrist_speed_avg_mps, rm.wrist_speed_max_mps, rm.speed_unit,
                rm.distance_moved_m, rm.center_control_pct, rm.range_dist_json,
                rm.guard_keep_pct, rm.guard_drop_count, rm.recoil_avg_ms,
                rm.slip_weave_count, rm.near_exchange_rate, rm.fatigue_delta_pct,
                rm.offense_score, rm.defense_score, rm.total_score,
                rm.score_breakdown_json, rm.confidence
            FROM round_metrics rm
            INNER JOIN rounds r ON r.id = rm.round_id
            WHERE r.session_id = ?
            ORDER BY r.round_number ASC, CASE rm.corner WHEN 'red' THEN 0 ELSE 1 END ASC
            "#,
        )
        .bind(session_id)
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(decode_round_metrics_row).collect()
    }

    pub async fn list_key_events(&self, session_id: &str) -> Result<Vec<KeyEvent>> {
        let rows = sqlx::query(
            r#"
            SELECT
                id, round_id, corner, event_type,
                start_ms, end_ms, peak_ms, metric_value,
                severity, summary_hint, keyframe_path
            FROM key_events
            WHERE session_id = ?
            ORDER BY start_ms ASC, peak_ms ASC, id ASC
            "#,
        )
        .bind(session_id)
        .fetch_all(&self.pool)
        .await?;

        rows.iter()
            .map(|r| {
                Ok(KeyEvent {
                    id: r.get("id"),
                    round_id: r.get("round_id"),
                    corner: corner_from_db(r.get::<String, _>("corner").as_str())?,
                    event_type: r.get("event_type"),
                    start_ms: i64_to_u64(r.get("start_ms"), "start_ms")?,
                    end_ms: i64_to_u64(r.get("end_ms"), "end_ms")?,
                    peak_ms: i64_to_u64(r.get("peak_ms"), "peak_ms")?,
                    metric_value: r.get::<f64, _>("metric_value") as f32,
                    severity: r.get("severity"),
                    summary_hint: r.get("summary_hint"),
                    keyframe_path: r.get("keyframe_path"),
                })
            })
            .collect()
    }

    pub async fn insert_coaching_report(
        &self,
        input: &NewCoachingReport,
    ) -> Result<CoachingReportRow> {
        let mut tx = self.pool.begin().await?;
        let report = insert_coaching_report_in_tx(&mut tx, input).await?;
        tx.commit().await?;
        Ok(report)
    }

    pub async fn commit_coaching_report_and_missions(
        &self,
        report: &NewCoachingReport,
        eval_updates: &[MissionEvalUpdate],
        replace_pending_missions: bool,
        new_missions: &[NewMission],
    ) -> Result<CoachingReportRow> {
        let mut tx = self.pool.begin().await?;
        let saved = insert_coaching_report_in_tx(&mut tx, report).await?;
        for upd in eval_updates {
            apply_mission_eval_in_tx(
                &mut tx,
                &upd.mission_id,
                &upd.eval_session_id,
                upd.eval_value,
                &upd.status,
                true,
            )
            .await?;
        }
        if replace_pending_missions {
            sqlx::query(
                "DELETE FROM training_missions WHERE session_id = ? AND status = 'pending'",
            )
            .bind(&report.session_id)
            .execute(&mut *tx)
            .await?;
        }
        if !new_missions.is_empty() {
            insert_missions_in_tx(&mut tx, new_missions).await?;
        }
        tx.commit().await?;
        Ok(saved)
    }

    pub async fn get_active_coaching_report(
        &self,
        session_id: &str,
    ) -> Result<Option<CoachingReportRow>> {
        let row = sqlx::query(
            r#"
            SELECT
                id, tenant_id, session_id, provider_id, model_name,
                inference_params_json, raw_think_excerpt, report_json,
                language_check_passed, is_active, created_at
            FROM coaching_reports
            WHERE session_id = ? AND is_active = 1
            ORDER BY created_at DESC, rowid DESC
            LIMIT 1
            "#,
        )
        .bind(session_id)
        .fetch_optional(&self.pool)
        .await?;

        row.as_ref().map(decode_coaching_report_row).transpose()
    }

    pub async fn list_coaching_reports(&self, session_id: &str) -> Result<Vec<CoachingReportRow>> {
        let rows = sqlx::query(
            r#"
            SELECT
                id, tenant_id, session_id, provider_id, model_name,
                inference_params_json, raw_think_excerpt, report_json,
                language_check_passed, is_active, created_at
            FROM coaching_reports
            WHERE session_id = ?
            ORDER BY created_at DESC, rowid DESC
            "#,
        )
        .bind(session_id)
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(decode_coaching_report_row).collect()
    }

    pub async fn insert_missions(&self, missions: &[NewMission]) -> Result<Vec<MissionRow>> {
        let mut tx = self.pool.begin().await?;
        let inserted = insert_missions_in_tx(&mut tx, missions).await?;
        tx.commit().await?;
        Ok(inserted)
    }

    /// Finds pending missions for a named (non-anonymous) boxer profile from sessions
    /// recorded on or before `before_date`, excluding `exclude_session_id`.
    /// Corner changes between sessions are handled transparently because filtering
    /// matches `profile_id`, not `corner`.
    pub async fn find_pending_missions_for_profile(
        &self,
        profile_id: &str,
        before_date: &str,
        exclude_session_id: &str,
    ) -> Result<Vec<MissionRow>> {
        let rows = sqlx::query(
            r#"
            SELECT
                m.id, m.tenant_id, m.session_id, m.profile_id, m.corner, m.title,
                m.metric_key, m.operator, m.target_value, m.baseline_value,
                m.eval_session_id, m.eval_value, m.status, m.created_at
            FROM training_missions m
            INNER JOIN boxer_profiles p ON p.id = m.profile_id
            INNER JOIN sparring_sessions s ON s.id = m.session_id
            WHERE m.profile_id = ?
              AND m.status = 'pending'
              AND p.is_anonymous = 0
              AND s.recorded_date <= ?
              AND m.session_id != ?
            ORDER BY s.recorded_date ASC, m.created_at ASC, m.id ASC
            "#,
        )
        .bind(profile_id)
        .bind(before_date)
        .bind(exclude_session_id)
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(decode_mission_row).collect()
    }

    pub async fn update_mission_eval(
        &self,
        mission_id: &str,
        eval_session_id: &str,
        eval_value: f32,
        status: &str,
    ) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        apply_mission_eval_in_tx(&mut tx, mission_id, eval_session_id, eval_value, status, false)
            .await?;
        tx.commit().await?;
        Ok(())
    }

    pub async fn upsert_ai_provider_config(
        &self,
        config: &NewAiProviderConfig,
    ) -> Result<AiProviderConfigRow> {
        sqlx::query(
            r#"
            INSERT INTO ai_provider_configs (
                id, tenant_id, provider_type, display_name, base_url, default_model,
                supports_vision, default_params_json, secret_ref, enabled, priority, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(id) DO UPDATE SET
                provider_type = excluded.provider_type,
                display_name = excluded.display_name,
                base_url = excluded.base_url,
                default_model = excluded.default_model,
                supports_vision = excluded.supports_vision,
                default_params_json = excluded.default_params_json,
                secret_ref = excluded.secret_ref,
                enabled = excluded.enabled,
                priority = excluded.priority,
                updated_at = datetime('now')
            "#,
        )
        .bind(&config.id)
        .bind(DEFAULT_TENANT_ID)
        .bind(ai_provider_type_to_db(config.provider_type))
        .bind(&config.display_name)
        .bind(&config.base_url)
        .bind(&config.default_model)
        .bind(i64::from(config.supports_vision))
        .bind(&config.default_params_json)
        .bind(&config.secret_ref)
        .bind(i64::from(config.enabled))
        .bind(i64::from(config.priority))
        .execute(&self.pool)
        .await?;

        let row = sqlx::query(
            r#"
            SELECT
                id, tenant_id, provider_type, display_name, base_url, default_model,
                supports_vision, default_params_json, secret_ref, enabled, priority, updated_at
            FROM ai_provider_configs
            WHERE id = ?
            "#,
        )
        .bind(&config.id)
        .fetch_one(&self.pool)
        .await?;

        decode_ai_provider_config_row(&row)
    }

    pub async fn list_ai_provider_configs(&self) -> Result<Vec<AiProviderConfigRow>> {
        let rows = sqlx::query(
            r#"
            SELECT
                id, tenant_id, provider_type, display_name, base_url, default_model,
                supports_vision, default_params_json, secret_ref, enabled, priority, updated_at
            FROM ai_provider_configs
            WHERE tenant_id = ?
            ORDER BY priority ASC, id ASC
            "#,
        )
        .bind(DEFAULT_TENANT_ID)
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(decode_ai_provider_config_row).collect()
    }

    /// Returns day-grouped session summaries for `ym` formatted as `YYYY-MM`.
    pub async fn get_calendar_month(&self, ym: &str) -> Result<Vec<CalendarDaySummary>> {
        validate_year_month(ym)?;
        let prefix = format!("{ym}-%");

        let rows = sqlx::query(
            r#"
            SELECT
                s.id AS session_id,
                s.recorded_date,
                s.red_display_name,
                s.blue_display_name,
                s.primary_corner,
                s.status,
                rm_agg.red_avg_score AS red_avg_score,
                rm_agg.blue_avg_score AS blue_avg_score,
                COALESCE(m_agg.pending_cnt, 0) AS pending_cnt,
                COALESCE(m_agg.achieved_cnt, 0) AS achieved_cnt,
                COALESCE(m_agg.partial_cnt, 0) AS partial_cnt,
                COALESCE(m_agg.missed_cnt, 0) AS missed_cnt
            FROM sparring_sessions s
            LEFT JOIN (
                SELECT
                    r.session_id,
                    AVG(CASE WHEN rm.corner = 'red' THEN rm.total_score END) AS red_avg_score,
                    AVG(CASE WHEN rm.corner = 'blue' THEN rm.total_score END) AS blue_avg_score
                FROM rounds r
                INNER JOIN round_metrics rm ON rm.round_id = r.id
                GROUP BY r.session_id
            ) rm_agg ON rm_agg.session_id = s.id
            LEFT JOIN (
                SELECT
                    session_id,
                    SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending_cnt,
                    SUM(CASE WHEN status = 'achieved' THEN 1 ELSE 0 END) AS achieved_cnt,
                    SUM(CASE WHEN status = 'partial' THEN 1 ELSE 0 END) AS partial_cnt,
                    SUM(CASE WHEN status = 'missed' THEN 1 ELSE 0 END) AS missed_cnt
                FROM training_missions
                GROUP BY session_id
            ) m_agg ON m_agg.session_id = s.id
            WHERE s.tenant_id = ?
              AND s.recorded_date LIKE ?
            ORDER BY s.recorded_date ASC, s.created_at ASC, s.id ASC
            "#,
        )
        .bind(DEFAULT_TENANT_ID)
        .bind(prefix)
        .fetch_all(&self.pool)
        .await?;

        let mut by_day: BTreeMap<String, Vec<CalendarSessionSummary>> = BTreeMap::new();
        for row in &rows {
            let date: String = row.get("recorded_date");
            let primary_corner = row
                .get::<Option<String>, _>("primary_corner")
                .as_deref()
                .map(corner_from_db)
                .transpose()?;
            let summary = CalendarSessionSummary {
                session_id: row.get("session_id"),
                red_display_name: row.get("red_display_name"),
                blue_display_name: row.get("blue_display_name"),
                primary_corner,
                red_avg_score: row.get::<Option<f64>, _>("red_avg_score").map(|v| v as f32),
                blue_avg_score: row
                    .get::<Option<f64>, _>("blue_avg_score")
                    .map(|v| v as f32),
                status: row.get("status"),
                pending_mission_count: i64_to_u32(row.get("pending_cnt"), "pending_cnt")?,
                achieved_mission_count: i64_to_u32(row.get("achieved_cnt"), "achieved_cnt")?,
                partial_mission_count: i64_to_u32(row.get("partial_cnt"), "partial_cnt")?,
                missed_mission_count: i64_to_u32(row.get("missed_cnt"), "missed_cnt")?,
            };
            by_day.entry(date).or_default().push(summary);
        }

        Ok(by_day
            .into_iter()
            .map(|(date, sessions)| CalendarDaySummary {
                session_count: sessions.len() as u32,
                date,
                sessions,
            })
            .collect())
    }

    /// Aggregates per-(session, corner) trend metrics across `[from_date, to_date]`
    /// in a single SQL query without loading or parsing JSON breakdown columns.
    pub async fn list_session_trend_aggregates(
        &self,
        from_date: &str,
        to_date: &str,
        profile_id: Option<&str>,
    ) -> Result<Vec<SessionCornerTrendAggregate>> {
        let rows = sqlx::query(
            r#"
            SELECT
                s.id AS session_id,
                s.recorded_date,
                rm.corner AS corner,
                CASE rm.corner WHEN 'red' THEN s.red_display_name ELSE s.blue_display_name END AS display_name,
                COUNT(*) AS round_count,
                AVG(rm.offense_score) AS avg_offense_score,
                AVG(rm.defense_score) AS avg_defense_score,
                AVG(rm.total_score) AS avg_total_score,
                SUM(rm.punch_total) AS total_punches,
                AVG(rm.guard_keep_pct) AS avg_guard_keep_pct,
                AVG(rm.wrist_speed_avg_mps) AS avg_wrist_speed_mps
            FROM sparring_sessions s
            INNER JOIN rounds r ON r.session_id = s.id
            INNER JOIN round_metrics rm ON rm.round_id = r.id
            WHERE s.tenant_id = ?
              AND s.recorded_date >= ?
              AND s.recorded_date <= ?
              AND (
                ? IS NULL
                OR (rm.corner = 'red' AND s.red_profile_id = ?)
                OR (rm.corner = 'blue' AND s.blue_profile_id = ?)
              )
            GROUP BY s.id, rm.corner
            ORDER BY s.recorded_date ASC, s.created_at ASC, s.id ASC,
                     CASE rm.corner WHEN 'red' THEN 0 ELSE 1 END ASC
            "#,
        )
        .bind(DEFAULT_TENANT_ID)
        .bind(from_date)
        .bind(to_date)
        .bind(profile_id)
        .bind(profile_id)
        .bind(profile_id)
        .fetch_all(&self.pool)
        .await?;

        rows.iter()
            .map(|row| {
                Ok(SessionCornerTrendAggregate {
                    session_id: row.get("session_id"),
                    recorded_date: row.get("recorded_date"),
                    corner: corner_from_db(row.get::<String, _>("corner").as_str())?,
                    display_name: row.get("display_name"),
                    round_count: i64_to_u32(row.get("round_count"), "round_count")?,
                    avg_offense_score: row.get::<f64, _>("avg_offense_score") as f32,
                    avg_defense_score: row.get::<f64, _>("avg_defense_score") as f32,
                    avg_total_score: row.get::<f64, _>("avg_total_score") as f32,
                    total_punches: i64_to_u32(row.get("total_punches"), "total_punches")?,
                    avg_guard_keep_pct: row.get::<f64, _>("avg_guard_keep_pct") as f32,
                    avg_wrist_speed_mps: row.get::<f64, _>("avg_wrist_speed_mps") as f32,
                })
            })
            .collect()
    }
}

fn validate_year_month(ym: &str) -> Result<()> {
    let bytes = ym.as_bytes();
    let valid_shape = bytes.len() == 7
        && bytes[4] == b'-'
        && bytes[0..4].iter().all(u8::is_ascii_digit)
        && bytes[5..7].iter().all(u8::is_ascii_digit);
    if !valid_shape {
        return Err(StorageError::InvalidData(format!(
            "invalid year-month '{ym}'; expected YYYY-MM"
        )));
    }
    let month: u32 = ym[5..7]
        .parse()
        .map_err(|_| StorageError::InvalidData(format!("invalid month in '{ym}'")))?;
    if !(1..=12).contains(&month) {
        return Err(StorageError::InvalidData(format!(
            "month out of range in '{ym}'; expected 01..=12"
        )));
    }
    Ok(())
}

fn corner_to_db(corner: Corner) -> &'static str {
    match corner {
        Corner::Red => "red",
        Corner::Blue => "blue",
    }
}

fn corner_from_db(raw: &str) -> Result<Corner> {
    match raw {
        "red" => Ok(Corner::Red),
        "blue" => Ok(Corner::Blue),
        other => Err(StorageError::InvalidData(format!(
            "unknown corner value '{other}'"
        ))),
    }
}

fn date_source_to_db(src: DateSource) -> &'static str {
    match src {
        DateSource::Metadata => "metadata",
        DateSource::Filename => "filename",
        DateSource::Mtime => "mtime",
        DateSource::Manual => "manual",
    }
}

fn date_source_from_db(raw: &str) -> Result<DateSource> {
    match raw {
        "metadata" => Ok(DateSource::Metadata),
        "filename" => Ok(DateSource::Filename),
        "mtime" => Ok(DateSource::Mtime),
        "manual" => Ok(DateSource::Manual),
        other => Err(StorageError::InvalidData(format!(
            "unknown date_source value '{other}'"
        ))),
    }
}

fn confidence_to_db(level: ConfidenceLevel) -> &'static str {
    match level {
        ConfidenceLevel::High => "high",
        ConfidenceLevel::Medium => "medium",
        ConfidenceLevel::Low => "low",
    }
}

fn confidence_from_db(raw: &str) -> Result<ConfidenceLevel> {
    match raw {
        "high" => Ok(ConfidenceLevel::High),
        "medium" => Ok(ConfidenceLevel::Medium),
        "low" => Ok(ConfidenceLevel::Low),
        other => Err(StorageError::InvalidData(format!(
            "unknown confidence value '{other}'"
        ))),
    }
}

fn operator_to_db(op: MissionOperator) -> &'static str {
    match op {
        MissionOperator::Lte => "<=",
        MissionOperator::Gte => ">=",
    }
}

fn operator_from_db(raw: &str) -> Result<MissionOperator> {
    match raw {
        "<=" => Ok(MissionOperator::Lte),
        ">=" => Ok(MissionOperator::Gte),
        other => Err(StorageError::InvalidData(format!(
            "unknown mission operator '{other}'"
        ))),
    }
}

fn ai_provider_type_to_db(t: AiProviderType) -> &'static str {
    match t {
        AiProviderType::Ollama => "ollama",
        AiProviderType::ManagedLlama => "managed_llama",
        AiProviderType::LmStudio => "lmstudio",
        AiProviderType::LocalGguf => "local_gguf",
        AiProviderType::Cli => "cli",
        AiProviderType::Anthropic => "anthropic",
        AiProviderType::OpenAi => "openai",
        AiProviderType::Gemini => "gemini",
        AiProviderType::OpenAiCompat => "openai_compat",
        AiProviderType::Rule => "rule",
    }
}

fn ai_provider_type_from_db(raw: &str) -> Result<AiProviderType> {
    match raw {
        "ollama" => Ok(AiProviderType::Ollama),
        "managed_llama" => Ok(AiProviderType::ManagedLlama),
        "lmstudio" => Ok(AiProviderType::LmStudio),
        "local_gguf" => Ok(AiProviderType::LocalGguf),
        "cli" => Ok(AiProviderType::Cli),
        "anthropic" => Ok(AiProviderType::Anthropic),
        "openai" => Ok(AiProviderType::OpenAi),
        "gemini" => Ok(AiProviderType::Gemini),
        "openai_compat" => Ok(AiProviderType::OpenAiCompat),
        "rule" => Ok(AiProviderType::Rule),
        other => Err(StorageError::InvalidData(format!(
            "unknown ai provider_type '{other}'"
        ))),
    }
}

fn u64_to_i64(value: u64, field: &str) -> Result<i64> {
    i64::try_from(value)
        .map_err(|_| StorageError::InvalidData(format!("{field} ({value}) exceeds i64::MAX")))
}

fn i64_to_u64(value: i64, field: &str) -> Result<u64> {
    u64::try_from(value)
        .map_err(|_| StorageError::InvalidData(format!("{field} ({value}) is negative")))
}

fn i64_to_u32(value: i64, field: &str) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| StorageError::InvalidData(format!("{field} ({value}) out of u32 range")))
}

fn i64_to_i32(value: i64, field: &str) -> Result<i32> {
    i32::try_from(value)
        .map_err(|_| StorageError::InvalidData(format!("{field} ({value}) out of i32 range")))
}

fn decode_boxer_profile_row(row: &SqliteRow) -> Result<BoxerProfileRow> {
    Ok(BoxerProfileRow {
        id: row.get("id"),
        tenant_id: row.get("tenant_id"),
        owner_user_id: row.get("owner_user_id"),
        name: row.get("name"),
        stance: row.get("stance"),
        weight_class: row.get("weight_class"),
        notes: row.get("notes"),
        is_anonymous: row.get::<i64, _>("is_anonymous") != 0,
        created_at: row.get("created_at"),
    })
}

fn decode_ring_preset_row(row: &SqliteRow) -> Result<RingPresetRow> {
    let corners_json: String = row.get("corners_json");
    let red_post_json: String = row.get("red_post_json");
    let blue_post_json: String = row.get("blue_post_json");
    let calibration = RingCalibration {
        corners: serde_json::from_str(&corners_json)
            .map_err(|e| StorageError::Serialize(format!("decode ring corners: {e}")))?,
        width_m: row.get::<f64, _>("ring_width_m") as f32,
        height_m: row.get::<f64, _>("ring_height_m") as f32,
        red_post: serde_json::from_str(&red_post_json)
            .map_err(|e| StorageError::Serialize(format!("decode red_post: {e}")))?,
        blue_post: serde_json::from_str(&blue_post_json)
            .map_err(|e| StorageError::Serialize(format!("decode blue_post: {e}")))?,
    };
    Ok(RingPresetRow {
        id: row.get("id"),
        tenant_id: row.get("tenant_id"),
        name: row.get("name"),
        calibration,
        roi_polygon_json: row.get("roi_polygon_json"),
        timer_fingerprint_blob: row.get("timer_fingerprint_blob"),
        created_at: row.get("created_at"),
        updated_at: row.get("updated_at"),
    })
}

fn decode_session_row(row: &SqliteRow) -> Result<SessionRow> {
    let date_source_raw: String = row.get("date_source");
    let primary_corner = row
        .get::<Option<String>, _>("primary_corner")
        .as_deref()
        .map(corner_from_db)
        .transpose()?;

    Ok(SessionRow {
        id: row.get("id"),
        tenant_id: row.get("tenant_id"),
        owner_user_id: row.get("owner_user_id"),
        video_path: row.get("video_path"),
        proxy_path: row.get("proxy_path"),
        video_hash: row.get("video_hash"),
        recorded_date: row.get("recorded_date"),
        date_source: date_source_from_db(&date_source_raw)?,
        duration_ms: i64_to_u64(row.get("duration_ms"), "duration_ms")?,
        fps: row.get::<f64, _>("fps") as f32,
        width: i64_to_u32(row.get("width"), "width")?,
        height: i64_to_u32(row.get("height"), "height")?,
        red_profile_id: row.get("red_profile_id"),
        blue_profile_id: row.get("blue_profile_id"),
        red_display_name: row.get("red_display_name"),
        blue_display_name: row.get("blue_display_name"),
        primary_corner,
        ring_preset_id: row.get("ring_preset_id"),
        calibration_json: row.get("calibration_json"),
        pose_cache_path: row.get("pose_cache_path"),
        pose_model_id: row.get("pose_model_id"),
        status: row.get("status"),
        created_at: row.get("created_at"),
    })
}

fn decode_round_metrics_row(row: &SqliteRow) -> Result<RoundMetrics> {
    let punch_breakdown_json: String = row.get("punch_breakdown_json");
    let punch_breakdown: BTreeMap<PunchType, u32> = serde_json::from_str(&punch_breakdown_json)
        .map_err(|e| StorageError::Serialize(format!("decode punch_breakdown: {e}")))?;
    let range_dist_json: String = row.get("range_dist_json");
    let range_dist_pct: [f32; 3] = serde_json::from_str(&range_dist_json)
        .map_err(|e| StorageError::Serialize(format!("decode range_dist_pct: {e}")))?;
    let score_breakdown_json: String = row.get("score_breakdown_json");
    let score_breakdown: serde_json::Value = serde_json::from_str(&score_breakdown_json)
        .map_err(|e| StorageError::Serialize(format!("decode score_breakdown: {e}")))?;
    let corner_raw: String = row.get("corner");
    let confidence_raw: String = row.get("confidence");

    Ok(RoundMetrics {
        round_id: row.get("round_id"),
        corner: corner_from_db(&corner_raw)?,
        punch_total: i64_to_u32(row.get("punch_total"), "punch_total")?,
        punches_per_min: row.get::<f64, _>("punches_per_min") as f32,
        punch_breakdown,
        wrist_speed_avg_mps: row.get::<f64, _>("wrist_speed_avg_mps") as f32,
        wrist_speed_max_mps: row.get::<f64, _>("wrist_speed_max_mps") as f32,
        speed_unit: row.get("speed_unit"),
        distance_moved_m: row.get::<f64, _>("distance_moved_m") as f32,
        center_control_pct: row.get::<f64, _>("center_control_pct") as f32,
        range_dist_pct,
        guard_keep_pct: row.get::<f64, _>("guard_keep_pct") as f32,
        guard_drop_count: i64_to_u32(row.get("guard_drop_count"), "guard_drop_count")?,
        recoil_avg_ms: row.get::<f64, _>("recoil_avg_ms") as f32,
        slip_weave_count: i64_to_u32(row.get("slip_weave_count"), "slip_weave_count")?,
        near_exchange_rate: row.get::<f64, _>("near_exchange_rate") as f32,
        fatigue_delta_pct: row
            .get::<Option<f64>, _>("fatigue_delta_pct")
            .map(|v| v as f32),
        offense_score: row.get::<f64, _>("offense_score") as f32,
        defense_score: row.get::<f64, _>("defense_score") as f32,
        total_score: row.get::<f64, _>("total_score") as f32,
        score_breakdown,
        confidence: confidence_from_db(&confidence_raw)?,
    })
}

fn decode_coaching_report_row(row: &SqliteRow) -> Result<CoachingReportRow> {
    let report_json: String = row.get("report_json");
    let report: CoachingReportV1 = serde_json::from_str(&report_json)
        .map_err(|e| StorageError::Serialize(format!("decode coaching report: {e}")))?;

    Ok(CoachingReportRow {
        id: row.get("id"),
        tenant_id: row.get("tenant_id"),
        session_id: row.get("session_id"),
        provider_id: row.get("provider_id"),
        model_name: row.get("model_name"),
        inference_params_json: row.get("inference_params_json"),
        raw_think_excerpt: row.get("raw_think_excerpt"),
        report,
        language_check_passed: row.get::<i64, _>("language_check_passed") != 0,
        is_active: row.get::<i64, _>("is_active") != 0,
        created_at: row.get("created_at"),
    })
}

fn decode_mission_row(row: &SqliteRow) -> Result<MissionRow> {
    let corner_raw: String = row.get("corner");
    let operator_raw: String = row.get("operator");

    Ok(MissionRow {
        id: row.get("id"),
        tenant_id: row.get("tenant_id"),
        session_id: row.get("session_id"),
        profile_id: row.get("profile_id"),
        corner: corner_from_db(&corner_raw)?,
        title: row.get("title"),
        metric_key: row.get("metric_key"),
        operator: operator_from_db(&operator_raw)?,
        target_value: row.get::<f64, _>("target_value") as f32,
        baseline_value: row.get::<f64, _>("baseline_value") as f32,
        eval_session_id: row.get("eval_session_id"),
        eval_value: row.get::<Option<f64>, _>("eval_value").map(|v| v as f32),
        status: row.get("status"),
        created_at: row.get("created_at"),
    })
}

fn decode_ai_provider_config_row(row: &SqliteRow) -> Result<AiProviderConfigRow> {
    let provider_raw: String = row.get("provider_type");

    Ok(AiProviderConfigRow {
        id: row.get("id"),
        tenant_id: row.get("tenant_id"),
        provider_type: ai_provider_type_from_db(&provider_raw)?,
        display_name: row.get("display_name"),
        base_url: row.get("base_url"),
        default_model: row.get("default_model"),
        supports_vision: row.get::<i64, _>("supports_vision") != 0,
        default_params_json: row.get("default_params_json"),
        secret_ref: row.get("secret_ref"),
        enabled: row.get::<i64, _>("enabled") != 0,
        priority: i64_to_i32(row.get("priority"), "priority")?,
        updated_at: row.get("updated_at"),
    })
}

async fn replace_rounds_in_tx(
    tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    session_id: &str,
    rounds: &[RoundSegment],
) -> Result<()> {
    sqlx::query("DELETE FROM rounds WHERE session_id = ?")
        .bind(session_id)
        .execute(&mut **tx)
        .await?;

    for round in rounds {
        sqlx::query(
            r#"
            INSERT INTO rounds (
                id, tenant_id, session_id, round_number, label,
                start_ms, end_ms, is_partial, detect_source, confidence, corner_swapped
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            "#,
        )
        .bind(&round.id)
        .bind(DEFAULT_TENANT_ID)
        .bind(session_id)
        .bind(i64::from(round.round_number))
        .bind(&round.label)
        .bind(u64_to_i64(round.start_ms, "round.start_ms")?)
        .bind(u64_to_i64(round.end_ms, "round.end_ms")?)
        .bind(i64::from(round.is_partial))
        .bind(&round.detect_source)
        .bind(f64::from(round.confidence))
        .bind(i64::from(round.corner_swapped))
        .execute(&mut **tx)
        .await?;
    }

    Ok(())
}

async fn replace_round_metrics_and_events_in_tx(
    tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    session_id: &str,
    metrics: &[RoundMetrics],
    events: &[KeyEvent],
) -> Result<()> {
    let valid_round_ids: Vec<String> =
        sqlx::query_scalar("SELECT id FROM rounds WHERE session_id = ?")
            .bind(session_id)
            .fetch_all(&mut **tx)
            .await?;
    for m in metrics {
        if !valid_round_ids.iter().any(|id| id == &m.round_id) {
            return Err(StorageError::InvalidData(format!(
                "round_metrics references round_id '{}' not belonging to session '{session_id}'",
                m.round_id
            )));
        }
    }
    for e in events {
        if !valid_round_ids.iter().any(|id| id == &e.round_id) {
            return Err(StorageError::InvalidData(format!(
                "key_events references round_id '{}' not belonging to session '{session_id}'",
                e.round_id
            )));
        }
    }

    sqlx::query(
        r#"
        DELETE FROM round_metrics
        WHERE round_id IN (SELECT id FROM rounds WHERE session_id = ?)
        "#,
    )
    .bind(session_id)
    .execute(&mut **tx)
    .await?;

    sqlx::query("DELETE FROM key_events WHERE session_id = ?")
        .bind(session_id)
        .execute(&mut **tx)
        .await?;

    for m in metrics {
        let corner_str = corner_to_db(m.corner);
        let metric_id = format!("{}:{corner_str}", m.round_id);
        let punch_breakdown_json = serde_json::to_string(&m.punch_breakdown)
            .map_err(|e| StorageError::Serialize(format!("encode punch_breakdown: {e}")))?;
        let range_dist_json = serde_json::to_string(&m.range_dist_pct)
            .map_err(|e| StorageError::Serialize(format!("encode range_dist_pct: {e}")))?;
        let score_breakdown_json = serde_json::to_string(&m.score_breakdown)
            .map_err(|e| StorageError::Serialize(format!("encode score_breakdown: {e}")))?;

        sqlx::query(
            r#"
            INSERT INTO round_metrics (
                id, tenant_id, round_id, corner,
                punch_total, punches_per_min, punch_breakdown_json,
                wrist_speed_avg_mps, wrist_speed_max_mps, speed_unit,
                distance_moved_m, center_control_pct, range_dist_json,
                guard_keep_pct, guard_drop_count, recoil_avg_ms,
                slip_weave_count, near_exchange_rate, fatigue_delta_pct,
                offense_score, defense_score, total_score,
                score_breakdown_json, confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            "#,
        )
        .bind(metric_id)
        .bind(DEFAULT_TENANT_ID)
        .bind(&m.round_id)
        .bind(corner_str)
        .bind(i64::from(m.punch_total))
        .bind(f64::from(m.punches_per_min))
        .bind(punch_breakdown_json)
        .bind(f64::from(m.wrist_speed_avg_mps))
        .bind(f64::from(m.wrist_speed_max_mps))
        .bind(&m.speed_unit)
        .bind(f64::from(m.distance_moved_m))
        .bind(f64::from(m.center_control_pct))
        .bind(range_dist_json)
        .bind(f64::from(m.guard_keep_pct))
        .bind(i64::from(m.guard_drop_count))
        .bind(f64::from(m.recoil_avg_ms))
        .bind(i64::from(m.slip_weave_count))
        .bind(f64::from(m.near_exchange_rate))
        .bind(m.fatigue_delta_pct.map(f64::from))
        .bind(f64::from(m.offense_score))
        .bind(f64::from(m.defense_score))
        .bind(f64::from(m.total_score))
        .bind(score_breakdown_json)
        .bind(confidence_to_db(m.confidence))
        .execute(&mut **tx)
        .await?;
    }

    for ev in events {
        sqlx::query(
            r#"
            INSERT INTO key_events (
                id, tenant_id, session_id, round_id, corner, event_type,
                start_ms, end_ms, peak_ms, metric_value, severity,
                summary_hint, keyframe_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            "#,
        )
        .bind(&ev.id)
        .bind(DEFAULT_TENANT_ID)
        .bind(session_id)
        .bind(&ev.round_id)
        .bind(corner_to_db(ev.corner))
        .bind(&ev.event_type)
        .bind(u64_to_i64(ev.start_ms, "event.start_ms")?)
        .bind(u64_to_i64(ev.end_ms, "event.end_ms")?)
        .bind(u64_to_i64(ev.peak_ms, "event.peak_ms")?)
        .bind(f64::from(ev.metric_value))
        .bind(&ev.severity)
        .bind(&ev.summary_hint)
        .bind(&ev.keyframe_path)
        .execute(&mut **tx)
        .await?;
    }

    Ok(())
}

async fn insert_coaching_report_in_tx(
    tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    input: &NewCoachingReport,
) -> Result<CoachingReportRow> {
    let report_json = serde_json::to_string(&input.report)
        .map_err(|e| StorageError::Serialize(format!("encode coaching report: {e}")))?;

    if input.is_active {
        sqlx::query("UPDATE coaching_reports SET is_active = 0 WHERE session_id = ?")
            .bind(&input.session_id)
            .execute(&mut **tx)
            .await?;
    }

    sqlx::query(
        r#"
        INSERT INTO coaching_reports (
            id, tenant_id, session_id, provider_id, model_name,
            inference_params_json, raw_think_excerpt, report_json,
            language_check_passed, is_active
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        "#,
    )
    .bind(&input.id)
    .bind(DEFAULT_TENANT_ID)
    .bind(&input.session_id)
    .bind(&input.provider_id)
    .bind(&input.model_name)
    .bind(&input.inference_params_json)
    .bind(&input.raw_think_excerpt)
    .bind(report_json)
    .bind(i64::from(input.language_check_passed))
    .bind(i64::from(input.is_active))
    .execute(&mut **tx)
    .await?;

    let row = sqlx::query(
        r#"
        SELECT
            id, tenant_id, session_id, provider_id, model_name,
            inference_params_json, raw_think_excerpt, report_json,
            language_check_passed, is_active, created_at
        FROM coaching_reports
        WHERE id = ?
        "#,
    )
    .bind(&input.id)
    .fetch_one(&mut **tx)
    .await?;

    decode_coaching_report_row(&row)
}

async fn insert_missions_in_tx(
    tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    missions: &[NewMission],
) -> Result<Vec<MissionRow>> {
    let mut inserted = Vec::with_capacity(missions.len());

    for mission in missions {
        sqlx::query(
            r#"
            INSERT INTO training_missions (
                id, tenant_id, session_id, profile_id, corner, title,
                metric_key, operator, target_value, baseline_value, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
            "#,
        )
        .bind(&mission.id)
        .bind(DEFAULT_TENANT_ID)
        .bind(&mission.session_id)
        .bind(&mission.profile_id)
        .bind(corner_to_db(mission.corner))
        .bind(&mission.title)
        .bind(&mission.metric_key)
        .bind(operator_to_db(mission.operator))
        .bind(f64::from(mission.target_value))
        .bind(f64::from(mission.baseline_value))
        .execute(&mut **tx)
        .await?;

        let row = sqlx::query(
            r#"
            SELECT
                id, tenant_id, session_id, profile_id, corner, title,
                metric_key, operator, target_value, baseline_value,
                eval_session_id, eval_value, status, created_at
            FROM training_missions
            WHERE id = ?
            "#,
        )
        .bind(&mission.id)
        .fetch_one(&mut **tx)
        .await?;
        inserted.push(decode_mission_row(&row)?);
    }

    Ok(inserted)
}

async fn apply_mission_eval_in_tx(
    tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    mission_id: &str,
    eval_session_id: &str,
    eval_value: f32,
    status: &str,
    only_if_pending: bool,
) -> Result<()> {
    if !matches!(status, "pending" | "achieved" | "partial" | "missed") {
        return Err(StorageError::InvalidData(format!(
            "invalid mission status '{status}'"
        )));
    }

    let sql = if only_if_pending {
        r#"
        UPDATE training_missions
        SET eval_session_id = ?, eval_value = ?, status = ?
        WHERE id = ? AND status = 'pending'
        "#
    } else {
        r#"
        UPDATE training_missions
        SET eval_session_id = ?, eval_value = ?, status = ?
        WHERE id = ?
        "#
    };

    let res = sqlx::query(sql)
        .bind(eval_session_id)
        .bind(f64::from(eval_value))
        .bind(status)
        .bind(mission_id)
        .execute(&mut **tx)
        .await?;

    if res.rows_affected() == 0 && !only_if_pending {
        return Err(StorageError::NotFound(format!("mission {mission_id}")));
    }
    Ok(())
}
