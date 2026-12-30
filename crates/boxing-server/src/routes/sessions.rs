use std::collections::{HashMap, HashSet};
use std::io::SeekFrom;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use axum::Json;
use boxing_domain::{
    normalize_corner_name, Corner, DateSource, KeyEvent, MissionOperator, PoseFrame,
    RingCalibration, RoundMetrics, RoundSegment,
};
use boxing_media::{export_highlight_clip_mp4, probe_video, resolve_recorded_date};
use boxing_metrics::compute_session_metrics;
use boxing_storage::{
    read_bpose, write_bpose, BposeHeader, CoachingReportRow, MissionRow, NewSession, SessionRow,
    DEFAULT_TENANT_ID,
};
use boxing_vision::swap_corners_in_frames;
use serde::{Deserialize, Serialize};
use sqlx::Row;
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};
use tokio_util::io::ReaderStream;
use uuid::Uuid;

use crate::{
    validate_iso_date, validate_no_parent_traversal, validate_regular_file_not_symlink, ApiError,
    ApiResult, AppJson, AppMultipart, AppPath, AppQuery, AppState, OptionalAppJson,
};

#[derive(Debug, Deserialize)]
pub struct CreateSessionRequest {
    pub video_path: String,
    pub proxy_path: Option<String>,
    pub red_profile_id: Option<String>,
    pub blue_profile_id: Option<String>,
    pub red_display_name: Option<String>,
    pub blue_display_name: Option<String>,
    pub primary_corner: Option<Corner>,
    pub ring_preset_id: Option<String>,
    pub calibration: Option<RingCalibration>,
    pub recorded_date: Option<String>,
    pub creation_time: Option<String>,
    pub duration_ms: Option<u64>,
    pub fps: Option<f32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub pose_cache_path: Option<String>,
    pub pose_model_id: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ListSessionsQuery {
    pub from: Option<String>,
    pub to: Option<String>,
    pub name: Option<String>,
    pub profile_id: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct SessionDetailResponse {
    pub session: SessionRow,
    pub rounds: Vec<RoundSegment>,
    pub round_metrics: Vec<RoundMetrics>,
    pub key_events: Vec<KeyEvent>,
    pub active_report: Option<CoachingReportRow>,
    pub missions: Vec<MissionRow>,
}

#[derive(Debug, Deserialize)]
pub struct PosesQuery {
    pub round_id: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct PosesResponse {
    pub header: BposeHeader,
    pub frames: Vec<PoseFrame>,
}

#[derive(Debug, Deserialize)]
pub struct PatchRoundsRequest {
    pub rounds: Vec<RoundSegment>,
}

#[derive(Debug, Serialize)]
pub struct RecomputeResponse {
    pub session_id: String,
    pub rounds: Vec<RoundSegment>,
    pub round_metrics: Vec<RoundMetrics>,
    pub key_events: Vec<KeyEvent>,
    pub heatmap_grid_red: [[u32; 6]; 6],
    pub heatmap_grid_blue: [[u32; 6]; 6],
}

#[derive(Debug, Deserialize, Default)]
pub struct SwapCornersRequest {
    #[serde(default)]
    pub from_ms: u64,
}

#[derive(Debug, Serialize)]
pub struct SwapCornersResponse {
    pub session_id: String,
    pub from_ms: u64,
    pub rounds: Vec<RoundSegment>,
    pub round_metrics: Vec<RoundMetrics>,
    pub key_events: Vec<KeyEvent>,
    pub heatmap_grid_red: [[u32; 6]; 6],
    pub heatmap_grid_blue: [[u32; 6]; 6],
}

#[derive(Debug, Deserialize)]
pub struct ExportClipRequest {
    pub start_ms: u64,
    pub end_ms: u64,
    pub label: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ExportClipResponse {
    pub clip_path: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub label: Option<String>,
}

#[cfg(target_os = "windows")]
#[derive(Debug, Serialize)]
pub struct PickVideoResponse {
    pub video_path: Option<String>,
    pub cancelled: bool,
}

const MAX_UPLOAD_FILENAME_BYTES: usize = 120;

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn sanitize_upload_filename(raw: &str) -> String {
    let base = raw
        .split(['/', '\\'])
        .rfind(|seg| !seg.trim().is_empty())
        .unwrap_or("upload.mp4");
    let mut cleaned: String = base
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    while cleaned.contains("..") {
        cleaned = cleaned.replace("..", "_");
    }
    let trimmed = cleaned.trim_matches(|c| c == '.' || c == ' ' || c == '_');
    if trimmed.is_empty() {
        return "upload.mp4".to_string();
    }
    if trimmed.len() <= MAX_UPLOAD_FILENAME_BYTES {
        return trimmed.to_string();
    }
    if let Some((stem, ext)) = trimmed.rsplit_once('.') {
        let ext_bytes = ext.len().min(16);
        let safe_ext = truncate_utf8_bytes(ext, ext_bytes);
        let stem_budget = MAX_UPLOAD_FILENAME_BYTES.saturating_sub(safe_ext.len() + 1);
        let safe_stem = truncate_utf8_bytes(stem, stem_budget).trim_end_matches(['.', '_']);
        if !safe_stem.is_empty() && !safe_ext.is_empty() {
            return format!("{safe_stem}.{safe_ext}");
        }
    }
    let truncated = truncate_utf8_bytes(trimmed, MAX_UPLOAD_FILENAME_BYTES)
        .trim_matches(|c| c == '.' || c == ' ' || c == '_');
    if truncated.is_empty() {
        "upload.mp4".to_string()
    } else {
        truncated.to_string()
    }
}

async fn register_session_internal(
    state: &AppState,
    req: CreateSessionRequest,
) -> ApiResult<SessionRow> {
    validate_no_parent_traversal(&req.video_path, "INVALID_VIDEO_PATH")?;
    if let Some(proxy) = req.proxy_path.as_deref() {
        validate_no_parent_traversal(proxy, "INVALID_VIDEO_PATH")?;
    }
    if let Some(pose_path) = req.pose_cache_path.as_deref() {
        validate_no_parent_traversal(pose_path, "INVALID_POSE_PATH")?;
    }

    let video_path = Path::new(&req.video_path);
    let ffprobe_bin = state.effective_ffprobe_bin();
    let probe = probe_video(&ffprobe_bin, video_path).await.ok();
    let mtime_unix = tokio::fs::metadata(video_path)
        .await
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64);

    let (recorded_date, date_source) = match req.recorded_date.as_deref().map(str::trim) {
        Some(date) if !date.is_empty() => {
            validate_iso_date(date, "recorded_date")?;
            (date.to_string(), DateSource::Manual)
        }
        _ => {
            let creation_time = probe
                .as_ref()
                .and_then(|p| p.creation_time_iso.as_deref())
                .or(req.creation_time.as_deref());
            resolve_recorded_date(creation_time, video_path, mtime_unix)
        }
    };

    let calibration_json = if let Some(calib) = req.calibration.as_ref() {
        Some(
            serde_json::to_string(calib)
                .map_err(|e| ApiError::bad_request("INVALID_CALIBRATION", e.to_string()))?,
        )
    } else if let Some(preset_id) = req.ring_preset_id.as_deref() {
        let presets = state.repo.list_ring_presets().await?;
        let found = presets.into_iter().find(|p| p.id == preset_id);
        match found {
            Some(preset) => Some(
                serde_json::to_string(&preset.calibration)
                    .map_err(|e| ApiError::internal(e.to_string()))?,
            ),
            None => {
                return Err(ApiError::not_found(
                    "PRESET_NOT_FOUND",
                    format!("Ring preset '{preset_id}' not found"),
                ));
            }
        }
    } else {
        None
    };

    let red_display_name = Some(normalize_corner_name(
        req.red_display_name.as_deref(),
        Corner::Red,
    ));
    let blue_display_name = Some(normalize_corner_name(
        req.blue_display_name.as_deref(),
        Corner::Blue,
    ));

    let duration_ms = req
        .duration_ms
        .or_else(|| probe.as_ref().map(|p| p.duration_ms))
        .unwrap_or(0);
    let fps = req
        .fps
        .or_else(|| probe.as_ref().map(|p| p.fps))
        .unwrap_or(0.0);
    let width = req
        .width
        .or_else(|| probe.as_ref().map(|p| p.width))
        .unwrap_or(0);
    let height = req
        .height
        .or_else(|| probe.as_ref().map(|p| p.height))
        .unwrap_or(0);

    let session = state
        .repo
        .create_session(&NewSession {
            id: Uuid::new_v4().to_string(),
            video_path: req.video_path,
            proxy_path: req.proxy_path,
            video_hash: None,
            recorded_date,
            date_source,
            duration_ms,
            fps,
            width,
            height,
            red_profile_id: req.red_profile_id,
            blue_profile_id: req.blue_profile_id,
            red_display_name,
            blue_display_name,
            primary_corner: req.primary_corner,
            ring_preset_id: req.ring_preset_id,
            calibration_json,
            pose_cache_path: req.pose_cache_path,
            pose_model_id: req.pose_model_id,
            status: "registered".to_string(),
        })
        .await?;

    Ok(session)
}

pub async fn create_session(
    State(state): State<AppState>,
    AppJson(req): AppJson<CreateSessionRequest>,
) -> ApiResult<(StatusCode, Json<SessionRow>)> {
    let session = register_session_internal(&state, req).await?;
    Ok((StatusCode::CREATED, Json(session)))
}

#[cfg(target_os = "windows")]
pub async fn pick_video_dialog() -> ApiResult<Json<PickVideoResponse>> {
    let picked = tokio::task::spawn_blocking(|| {
        rfd::FileDialog::new()
            .add_filter("Video", &["mp4", "mov", "mkv", "avi", "webm"])
            .pick_file()
    })
    .await
    .map_err(|e| ApiError::internal(format!("dialog task failed: {e}")))?;

    Ok(Json(match picked {
        Some(path) => PickVideoResponse {
            video_path: Some(path.to_string_lossy().to_string()),
            cancelled: false,
        },
        None => PickVideoResponse {
            video_path: None,
            cancelled: true,
        },
    }))
}

#[cfg(not(target_os = "windows"))]
pub async fn pick_video_dialog() -> ApiResult<Json<serde_json::Value>> {
    Err(ApiError::not_implemented(
        "NATIVE_DIALOG_UNSUPPORTED",
        "Native file dialog is only available on Windows; supply video_path to POST /api/sessions or upload via POST /api/sessions/upload.",
    ))
}

const MAX_MULTIPART_TEXT_FIELD_BYTES: usize = 64 * 1024;

struct UploadCleanupGuard {
    path: Option<PathBuf>,
}

impl UploadCleanupGuard {
    fn new() -> Self {
        Self { path: None }
    }

    fn track(&mut self, path: PathBuf) {
        self.path = Some(path);
    }

    fn has_file(&self) -> bool {
        self.path.is_some()
    }

    fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for UploadCleanupGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

async fn read_limited_text_field(
    field: &mut axum::extract::multipart::Field<'_>,
    max_bytes: usize,
) -> ApiResult<String> {
    let mut buf = Vec::new();
    while let Some(chunk) = field
        .chunk()
        .await
        .map_err(|e| ApiError::bad_request("INVALID_MULTIPART", e.to_string()))?
    {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(ApiError::payload_too_large(
                "MULTIPART_FIELD_TOO_LARGE",
                format!("Multipart text field exceeds {max_bytes} bytes limit"),
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    String::from_utf8(buf)
        .map_err(|e| ApiError::bad_request("INVALID_MULTIPART", format!("Field must be UTF-8: {e}")))
}

pub async fn upload_session_video(
    State(state): State<AppState>,
    AppMultipart(mut multipart): AppMultipart,
) -> ApiResult<(StatusCode, Json<SessionRow>)> {
    let videos_dir = state.data_dir.join("videos");
    tokio::fs::create_dir_all(&videos_dir)
        .await
        .map_err(|e| ApiError::internal(format!("create videos dir: {e}")))?;

    let mut upload_guard = UploadCleanupGuard::new();
    let mut red_display_name: Option<String> = None;
    let mut blue_display_name: Option<String> = None;
    let mut red_profile_id: Option<String> = None;
    let mut blue_profile_id: Option<String> = None;
    let mut primary_corner: Option<Corner> = None;
    let mut ring_preset_id: Option<String> = None;
    let mut recorded_date: Option<String> = None;

    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::bad_request("INVALID_MULTIPART", e.to_string()))?
    {
        let field_name = field.name().unwrap_or_default().to_string();
        let has_file = field.file_name().is_some();

        let is_file_field = field_name == "file" || field_name == "video" || has_file;
        if is_file_field {
            if upload_guard.has_file() {
                return Err(ApiError::bad_request(
                    "MULTIPLE_FILES_NOT_ALLOWED",
                    "Multipart upload accepts only a single video file",
                ));
            }
            let original = field.file_name().unwrap_or("upload.mp4");
            let sanitized = sanitize_upload_filename(original);
            let dest_name = format!("{}_{}", Uuid::new_v4(), sanitized);
            let dest_path = videos_dir.join(dest_name);
            if dest_path.parent() != Some(videos_dir.as_path()) {
                return Err(ApiError::forbidden(
                    "INVALID_UPLOAD_PATH",
                    "Upload destination escaped videos directory",
                ));
            }

            let mut file = tokio::fs::File::create(&dest_path)
                .await
                .map_err(|e| ApiError::internal(format!("create upload file: {e}")))?;
            // Track immediately after creation so disconnects or subsequent errors delete partial files.
            upload_guard.track(dest_path);

            while let Some(chunk) = field
                .chunk()
                .await
                .map_err(|e| ApiError::bad_request("INVALID_MULTIPART", e.to_string()))?
            {
                file.write_all(&chunk)
                    .await
                    .map_err(|e| ApiError::internal(format!("write upload chunk: {e}")))?;
            }
            file.flush()
                .await
                .map_err(|e| ApiError::internal(format!("flush upload file: {e}")))?;
        } else {
            let text = read_limited_text_field(&mut field, MAX_MULTIPART_TEXT_FIELD_BYTES).await?;
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            match field_name.as_str() {
                "red_display_name" => red_display_name = Some(trimmed.to_string()),
                "blue_display_name" => blue_display_name = Some(trimmed.to_string()),
                "red_profile_id" => red_profile_id = Some(trimmed.to_string()),
                "blue_profile_id" => blue_profile_id = Some(trimmed.to_string()),
                "ring_preset_id" => ring_preset_id = Some(trimmed.to_string()),
                "recorded_date" => recorded_date = Some(trimmed.to_string()),
                "primary_corner" => {
                    primary_corner = match trimmed.to_ascii_lowercase().as_str() {
                        "red" => Some(Corner::Red),
                        "blue" => Some(Corner::Blue),
                        _ => {
                            return Err(ApiError::bad_request(
                                "INVALID_PRIMARY_CORNER",
                                format!("Invalid primary_corner '{trimmed}'; expected Red or Blue"),
                            ));
                        }
                    };
                }
                _ => {}
            }
        }
    }

    let video_path = upload_guard
        .path()
        .ok_or_else(|| {
            ApiError::bad_request(
                "MISSING_VIDEO_FILE",
                "Multipart form must include a video file field",
            )
        })?
        .to_string_lossy()
        .to_string();

    let session = register_session_internal(
        &state,
        CreateSessionRequest {
            video_path,
            proxy_path: None,
            red_profile_id,
            blue_profile_id,
            red_display_name,
            blue_display_name,
            primary_corner,
            ring_preset_id,
            calibration: None,
            recorded_date,
            creation_time: None,
            duration_ms: None,
            fps: None,
            width: None,
            height: None,
            pose_cache_path: None,
            pose_model_id: None,
        },
    )
    .await?;

    upload_guard.disarm();
    Ok((StatusCode::CREATED, Json(session)))
}

pub async fn list_sessions(
    State(state): State<AppState>,
    AppQuery(query): AppQuery<ListSessionsQuery>,
) -> ApiResult<Json<Vec<SessionRow>>> {
    let from = match query.from.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(date) => {
            validate_iso_date(date, "from")?;
            date
        }
        None => "0000-01-01",
    };
    let to = match query.to.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(date) => {
            validate_iso_date(date, "to")?;
            date
        }
        None => "9999-12-31",
    };

    let mut sessions = state.repo.list_sessions_by_date_range(from, to).await?;
    if let Some(name) = query.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let needle = name.to_lowercase();
        sessions.retain(|s| {
            s.red_display_name.to_lowercase().contains(&needle)
                || s.blue_display_name.to_lowercase().contains(&needle)
        });
    }
    if let Some(pid) = query
        .profile_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        sessions.retain(|s| {
            s.red_profile_id.as_deref() == Some(pid) || s.blue_profile_id.as_deref() == Some(pid)
        });
    }

    Ok(Json(sessions))
}

async fn load_session_missions(state: &AppState, session_id: &str) -> ApiResult<Vec<MissionRow>> {
    let rows = sqlx::query(
        r#"
        SELECT
            id, tenant_id, session_id, profile_id, corner, title,
            metric_key, operator, target_value, baseline_value,
            eval_session_id, eval_value, status, created_at
        FROM training_missions
        WHERE tenant_id = ? AND session_id = ?
        ORDER BY created_at ASC, id ASC
        "#,
    )
    .bind(DEFAULT_TENANT_ID)
    .bind(session_id)
    .fetch_all(state.repo.pool())
    .await
    .map_err(|e| ApiError::internal(format!("load missions: {e}")))?;

    let mut missions = Vec::with_capacity(rows.len());
    for row in rows {
        let corner = match row.get::<String, _>("corner").as_str() {
            "red" => Corner::Red,
            "blue" => Corner::Blue,
            other => {
                return Err(ApiError::internal(format!(
                    "unknown mission corner '{other}'"
                )))
            }
        };
        let operator = match row.get::<String, _>("operator").as_str() {
            "<=" => MissionOperator::Lte,
            ">=" => MissionOperator::Gte,
            other => {
                return Err(ApiError::internal(format!(
                    "unknown mission operator '{other}'"
                )))
            }
        };
        missions.push(MissionRow {
            id: row.get("id"),
            tenant_id: row.get("tenant_id"),
            session_id: row.get("session_id"),
            profile_id: row.get("profile_id"),
            corner,
            title: row.get("title"),
            metric_key: row.get("metric_key"),
            operator,
            target_value: row.get::<f64, _>("target_value") as f32,
            baseline_value: row.get::<f64, _>("baseline_value") as f32,
            eval_session_id: row.get("eval_session_id"),
            eval_value: row.get::<Option<f64>, _>("eval_value").map(|v| v as f32),
            status: row.get("status"),
            created_at: row.get("created_at"),
        });
    }
    Ok(missions)
}

pub async fn get_session_detail(
    State(state): State<AppState>,
    AppPath(id): AppPath<String>,
) -> ApiResult<Json<SessionDetailResponse>> {
    let session = state
        .repo
        .get_session(&id)
        .await?
        .ok_or_else(|| ApiError::not_found("SESSION_NOT_FOUND", format!("Session '{id}' not found")))?;
    let rounds = state.repo.list_rounds(&id).await?;
    let round_metrics = state.repo.list_round_metrics(&id).await?;
    let key_events = state.repo.list_key_events(&id).await?;
    let active_report = state.repo.get_active_coaching_report(&id).await?;
    let missions = load_session_missions(&state, &id).await?;

    Ok(Json(SessionDetailResponse {
        session,
        rounds,
        round_metrics,
        key_events,
        active_report,
        missions,
    }))
}

fn guess_video_mime(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("mp4") | Some("m4v") => "video/mp4",
        Some("webm") => "video/webm",
        Some("mov") => "video/quicktime",
        Some("mkv") => "video/x-matroska",
        Some("avi") => "video/x-msvideo",
        _ => "application/octet-stream",
    }
}

fn parse_ascii_u64(raw: &str) -> Option<u64> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    raw.parse::<u64>().ok()
}

fn parse_byte_range(header_val: &str, file_len: u64) -> ApiResult<(u64, u64)> {
    let trimmed = header_val.trim();
    let spec = trimmed
        .strip_prefix("bytes=")
        .ok_or_else(|| ApiError::range_not_satisfiable("Only bytes Range unit is supported", file_len))?;
    if spec.contains(',') {
        return Err(ApiError::range_not_satisfiable(
            "Multiple byte ranges are not supported",
            file_len,
        ));
    }
    if file_len == 0 {
        return Err(ApiError::range_not_satisfiable("Empty video file", 0));
    }

    let (start_str, end_str) = spec
        .split_once('-')
        .ok_or_else(|| ApiError::range_not_satisfiable("Malformed Range header", file_len))?;
    let start_str = start_str.trim();
    let end_str = end_str.trim();

    if start_str.is_empty() {
        let suffix = parse_ascii_u64(end_str)
            .ok_or_else(|| ApiError::range_not_satisfiable("Malformed suffix Range", file_len))?;
        if suffix == 0 {
            return Err(ApiError::range_not_satisfiable("Zero-length suffix Range", file_len));
        }
        let start = file_len.saturating_sub(suffix);
        return Ok((start, file_len - 1));
    }

    let start = parse_ascii_u64(start_str)
        .ok_or_else(|| ApiError::range_not_satisfiable("Malformed Range start", file_len))?;
    if start >= file_len {
        return Err(ApiError::range_not_satisfiable(
            format!("Range start {start} exceeds file length {file_len}"),
            file_len,
        ));
    }

    let end = if end_str.is_empty() {
        file_len - 1
    } else {
        let parsed = parse_ascii_u64(end_str)
            .ok_or_else(|| ApiError::range_not_satisfiable("Malformed Range end", file_len))?;
        if parsed < start {
            return Err(ApiError::range_not_satisfiable(
                "Range end is smaller than Range start",
                file_len,
            ));
        }
        parsed.min(file_len - 1)
    };

    Ok((start, end))
}

pub async fn stream_session_video(
    State(state): State<AppState>,
    AppPath(id): AppPath<String>,
    AppQuery(query): AppQuery<HashMap<String, String>>,
    headers: HeaderMap,
) -> ApiResult<Response> {
    // Strictly forbid any query-string path override or traversal attempt.
    if query.keys().any(|k| k.eq_ignore_ascii_case("path")) {
        return Err(ApiError::forbidden(
            "PATH_OVERRIDE_FORBIDDEN",
            "Query path override is forbidden; video streaming only serves DB-registered session paths.",
        ));
    }

    let session = state
        .repo
        .get_session(&id)
        .await?
        .ok_or_else(|| ApiError::not_found("SESSION_NOT_FOUND", format!("Session '{id}' not found")))?;

    let selected = match query.get("variant").map(String::as_str) {
        Some("original") => session.video_path.as_str(),
        Some("proxy") => session.proxy_path.as_deref().ok_or_else(|| {
            ApiError::not_found("VIDEO_MISSING", "Session has no registered proxy video")
        })?,
        Some(other) => {
            return Err(ApiError::bad_request(
                "INVALID_VIDEO_VARIANT",
                format!("Unsupported video variant '{other}'"),
            ));
        }
        None => session
            .proxy_path
            .as_deref()
            .unwrap_or(session.video_path.as_str()),
    };

    // Only allow the DB-registered allowlist entry with no traversal components or symlinks.
    validate_no_parent_traversal(selected, "INVALID_VIDEO_PATH")?;
    let allowed = selected == session.video_path
        || session.proxy_path.as_deref() == Some(selected);
    if !allowed {
        return Err(ApiError::forbidden(
            "INVALID_VIDEO_PATH",
            "Requested path is outside session allowlist",
        ));
    }

    let path = PathBuf::from(selected);
    let videos_dir = state.data_dir.join("videos");
    let file_len = validate_regular_file_not_symlink(
        &path,
        Some(&videos_dir),
        "INVALID_VIDEO_PATH",
        "VIDEO_MISSING",
        "Video file",
    )
    .await?;

    let content_type = guess_video_mime(&path);
    let mut file = tokio::fs::File::open(&path).await.map_err(|_| {
        ApiError::not_found(
            "VIDEO_MISSING",
            format!("Video file could not be opened: {}", path.display()),
        )
    })?;

    if let Some(range_header) = headers.get(header::RANGE) {
        let raw = range_header
            .to_str()
            .map_err(|_| ApiError::range_not_satisfiable("Invalid Range header encoding", file_len))?;
        let (start, end) = parse_byte_range(raw, file_len)?;
        let chunk_len = end - start + 1;

        file.seek(SeekFrom::Start(start))
            .await
            .map_err(|e| ApiError::internal(format!("seek video file: {e}")))?;
        let stream = ReaderStream::new(file.take(chunk_len));

        let resp = Response::builder()
            .status(StatusCode::PARTIAL_CONTENT)
            .header(header::CONTENT_TYPE, HeaderValue::from_static(content_type))
            .header(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"))
            .header(
                header::CONTENT_RANGE,
                format!("bytes {start}-{end}/{file_len}"),
            )
            .header(header::CONTENT_LENGTH, chunk_len.to_string())
            .body(Body::from_stream(stream))
            .map_err(|e| ApiError::internal(format!("build range response: {e}")))?;
        Ok(resp)
    } else {
        let stream = ReaderStream::new(file);
        let resp = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, HeaderValue::from_static(content_type))
            .header(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"))
            .header(header::CONTENT_LENGTH, file_len.to_string())
            .body(Body::from_stream(stream))
            .map_err(|e| ApiError::internal(format!("build video response: {e}")))?;
        Ok(resp)
    }
}

async fn resolve_pose_cache_path(state: &AppState, session: &SessionRow) -> ApiResult<PathBuf> {
    let raw = session.pose_cache_path.as_deref().ok_or_else(|| {
        ApiError::not_found(
            "POSE_CACHE_MISSING",
            format!("Session '{}' has no pose cache file", session.id),
        )
    })?;
    validate_no_parent_traversal(raw, "INVALID_POSE_PATH")?;
    let path = PathBuf::from(raw);
    let poses_dir = state.data_dir.join("poses");
    validate_regular_file_not_symlink(
        &path,
        Some(&poses_dir),
        "INVALID_POSE_PATH",
        "POSE_CACHE_MISSING",
        "Pose cache file",
    )
    .await?;
    Ok(path)
}

fn parse_session_calibration(session: &SessionRow) -> ApiResult<Option<RingCalibration>> {
    match session.calibration_json.as_deref().map(str::trim) {
        Some(raw) if !raw.is_empty() => {
            let calib: RingCalibration = serde_json::from_str(raw)
                .map_err(|e| ApiError::bad_request("INVALID_CALIBRATION", e.to_string()))?;
            Ok(Some(calib))
        }
        _ => Ok(None),
    }
}

pub(crate) fn restore_file_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("pose.bpose");
    let tmp_path = path.with_file_name(format!(".{file_name}.{}.rollback.tmp", Uuid::new_v4()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp_path)?;
        std::io::Write::write_all(&mut f, bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

fn if_none_match_hit(headers: &HeaderMap, etag: &str) -> bool {
    let Some(raw) = headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    raw.split(',').any(|part| {
        let candidate = part.trim();
        candidate == "*"
            || candidate == etag
            || candidate.strip_prefix("W/").is_some_and(|w| w == etag)
    })
}

fn client_accepts_gzip(headers: &HeaderMap) -> bool {
    let Some(raw) = headers.get(header::ACCEPT_ENCODING).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    raw.split(',').any(|part| {
        let mut iter = part.split(';');
        let enc = iter.next().unwrap_or_default().trim();
        if !enc.eq_ignore_ascii_case("gzip") {
            return false;
        }
        for param in iter {
            let p = param.trim();
            if let Some(qval) = p.strip_prefix("q=").or_else(|| p.strip_prefix("Q=")) {
                if let Ok(q) = qval.trim().parse::<f32>() {
                    return q > 0.0;
                }
            }
        }
        true
    })
}

pub async fn get_session_poses(
    State(state): State<AppState>,
    AppPath(id): AppPath<String>,
    AppQuery(query): AppQuery<PosesQuery>,
    headers: HeaderMap,
) -> ApiResult<Response> {
    let session = state
        .repo
        .get_session(&id)
        .await?
        .ok_or_else(|| ApiError::not_found("SESSION_NOT_FOUND", format!("Session '{id}' not found")))?;
    let pose_path = resolve_pose_cache_path(&state, &session).await?;
    let handle = state.read_bpose_handle_cached(&pose_path).await?;

    if let Some(round_id) = query
        .round_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let rounds = state.repo.list_rounds(&id).await?;
        let round = rounds.into_iter().find(|r| r.id == round_id).ok_or_else(|| {
            ApiError::not_found("ROUND_NOT_FOUND", format!("Round '{round_id}' not found"))
        })?;
        let bpose = handle.data;
        let start_ms = round.start_ms;
        let end_ms = round.end_ms;
        let json_vec = tokio::task::spawn_blocking(move || {
            #[derive(Serialize)]
            struct PosesResponseRef<'a> {
                header: &'a BposeHeader,
                frames: Vec<&'a PoseFrame>,
            }
            let frames: Vec<&PoseFrame> = bpose
                .frames
                .iter()
                .filter(|f| f.pts_ms >= start_ms && f.pts_ms <= end_ms)
                .collect();
            serde_json::to_vec(&PosesResponseRef {
                header: &bpose.header,
                frames,
            })
            .map_err(|e| format!("serialize filtered poses json: {e}"))
        })
        .await
        .map_err(|e| ApiError::internal(format!("serialize poses task failed: {e}")))?
        .map_err(ApiError::internal)?;

        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .header(header::CONTENT_LENGTH, json_vec.len().to_string())
            .body(Body::from(json_vec))
            .map_err(|e| ApiError::internal(format!("build poses response: {e}")));
    }

    let etag_val = HeaderValue::from_str(&handle.etag)
        .map_err(|e| ApiError::internal(format!("invalid etag header: {e}")))?;

    if if_none_match_hit(&headers, &handle.etag) {
        return Response::builder()
            .status(StatusCode::NOT_MODIFIED)
            .header(header::ETAG, etag_val)
            .header(header::CACHE_CONTROL, HeaderValue::from_static("private, no-cache"))
            .header(header::VARY, HeaderValue::from_static("accept-encoding"))
            .body(Body::empty())
            .map_err(|e| ApiError::internal(format!("build 304 response: {e}")));
    }

    let payload = handle
        .get_or_build_payload()
        .await
        .map_err(ApiError::internal)?;

    if client_accepts_gzip(&headers) {
        let len = payload.gzip.len();
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .header(header::CONTENT_ENCODING, HeaderValue::from_static("gzip"))
            .header(header::CONTENT_LENGTH, len.to_string())
            .header(header::ETAG, etag_val)
            .header(header::CACHE_CONTROL, HeaderValue::from_static("private, no-cache"))
            .header(header::VARY, HeaderValue::from_static("accept-encoding"))
            .body(Body::from(payload.gzip.clone()))
            .map_err(|e| ApiError::internal(format!("build gzipped poses response: {e}")))
    } else {
        let len = payload.json.len();
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .header(header::CONTENT_LENGTH, len.to_string())
            .header(header::ETAG, etag_val)
            .header(header::CACHE_CONTROL, HeaderValue::from_static("private, no-cache"))
            .header(header::VARY, HeaderValue::from_static("accept-encoding"))
            .body(Body::from(payload.json.clone()))
            .map_err(|e| ApiError::internal(format!("build poses response: {e}")))
    }
}

pub async fn patch_session_rounds(
    State(state): State<AppState>,
    AppPath(id): AppPath<String>,
    AppJson(req): AppJson<PatchRoundsRequest>,
) -> ApiResult<Json<RecomputeResponse>> {
    let _session_guard = state.lock_session(&id).await;
    let session = state
        .repo
        .get_session(&id)
        .await?
        .ok_or_else(|| ApiError::not_found("SESSION_NOT_FOUND", format!("Session '{id}' not found")))?;

    let mut seen_ids = HashSet::with_capacity(req.rounds.len());
    for round in &req.rounds {
        if round.id.trim().is_empty() {
            return Err(ApiError::bad_request(
                "INVALID_ROUNDS",
                "Round id must not be empty",
            ));
        }
        if !seen_ids.insert(round.id.as_str()) {
            return Err(ApiError::bad_request(
                "INVALID_ROUNDS",
                format!("Duplicate round id '{}'", round.id),
            ));
        }
        if round.end_ms <= round.start_ms {
            return Err(ApiError::bad_request(
                "INVALID_ROUNDS",
                format!(
                    "Round '{}' end_ms ({}) must exceed start_ms ({})",
                    round.id, round.end_ms, round.start_ms
                ),
            ));
        }
    }

    if session.pose_cache_path.is_none() {
        state
            .repo
            .replace_rounds_and_metrics_and_events(&id, &req.rounds, &[], &[])
            .await?;
        return Ok(Json(RecomputeResponse {
            session_id: id,
            rounds: req.rounds,
            round_metrics: Vec::new(),
            key_events: Vec::new(),
            heatmap_grid_red: [[0u32; 6]; 6],
            heatmap_grid_blue: [[0u32; 6]; 6],
        }));
    }

    // Validate pose cache and calibration and compute metrics before mutating DB rounds.
    let pose_path = resolve_pose_cache_path(&state, &session).await?;
    let calib = parse_session_calibration(&session)?;
    let bpose = state.read_bpose_cached(&pose_path).await?;
    let rounds_for_compute = req.rounds.clone();
    let metrics = tokio::task::spawn_blocking(move || {
        let scaled_calib = calib
            .map(|c| c.to_pixel_space(u32::from(bpose.header.width), u32::from(bpose.header.height)));
        compute_session_metrics(
            &bpose.frames,
            &rounds_for_compute,
            scaled_calib.as_ref(),
        )
    })
    .await
    .map_err(|e| ApiError::internal(format!("recompute task failed: {e}")))?;

    state
        .repo
        .replace_rounds_and_metrics_and_events(
            &id,
            &req.rounds,
            &metrics.round_metrics,
            &metrics.key_events,
        )
        .await?;

    Ok(Json(RecomputeResponse {
        session_id: id,
        rounds: req.rounds,
        round_metrics: metrics.round_metrics,
        key_events: metrics.key_events,
        heatmap_grid_red: metrics.heatmap_grid_red,
        heatmap_grid_blue: metrics.heatmap_grid_blue,
    }))
}

pub async fn swap_session_corners(
    State(state): State<AppState>,
    AppPath(id): AppPath<String>,
    AppJson(req): AppJson<SwapCornersRequest>,
) -> ApiResult<Json<SwapCornersResponse>> {
    let _session_guard = state.lock_session(&id).await;
    let session = state
        .repo
        .get_session(&id)
        .await?
        .ok_or_else(|| ApiError::not_found("SESSION_NOT_FOUND", format!("Session '{id}' not found")))?;
    let pose_path = resolve_pose_cache_path(&state, &session).await?;
    let calib = parse_session_calibration(&session)?;

    let mut rounds = state.repo.list_rounds(&id).await?;
    for round in &mut rounds {
        if round.start_ms >= req.from_ms {
            round.corner_swapped = !round.corner_swapped;
        }
    }

    let from_ms = req.from_ms;
    let rounds_for_compute = rounds.clone();
    let pose_path_rw = pose_path.clone();
    let (original_bpose_bytes, metrics) = tokio::task::spawn_blocking(move || {
        let original_bytes = std::fs::read(&pose_path_rw)?;
        let mut bpose = read_bpose(&pose_path_rw)?;
        swap_corners_in_frames(&mut bpose.frames, from_ms);
        let scaled_calib = calib
            .map(|c| c.to_pixel_space(u32::from(bpose.header.width), u32::from(bpose.header.height)));
        let metrics = compute_session_metrics(
            &bpose.frames,
            &rounds_for_compute,
            scaled_calib.as_ref(),
        );
        write_bpose(&pose_path_rw, &bpose)?;
        Ok::<_, boxing_storage::StorageError>((original_bytes, metrics))
    })
    .await
    .map_err(|e| ApiError::internal(format!("swap-corners task failed: {e}")))??;
    state.invalidate_bpose_cache(&pose_path);

    if let Err(db_err) = state
        .repo
        .replace_rounds_and_metrics_and_events(
            &id,
            &rounds,
            &metrics.round_metrics,
            &metrics.key_events,
        )
        .await
    {
        let pose_path_rb = pose_path.clone();
        let restore_res =
            tokio::task::spawn_blocking(move || restore_file_atomic(&pose_path_rb, &original_bpose_bytes))
                .await;
        state.invalidate_bpose_cache(&pose_path);
        match restore_res {
            Ok(Ok(())) => return Err(db_err.into()),
            Ok(Err(io_err)) => {
                return Err(ApiError::internal(format!(
                    "DB update failed ({db_err}); .bpose rollback failed ({io_err})"
                )));
            }
            Err(join_err) => {
                return Err(ApiError::internal(format!(
                    "DB update failed ({db_err}); .bpose rollback task failed ({join_err})"
                )));
            }
        }
    }

    Ok(Json(SwapCornersResponse {
        session_id: id,
        from_ms,
        rounds,
        round_metrics: metrics.round_metrics,
        key_events: metrics.key_events,
        heatmap_grid_red: metrics.heatmap_grid_red,
        heatmap_grid_blue: metrics.heatmap_grid_blue,
    }))
}

#[derive(Debug, Deserialize, Default)]
pub struct ExportClipQuery {
    pub variant: Option<String>,
}

async fn resolve_clip_source_path(
    session: &SessionRow,
    videos_dir: &Path,
    prefer_proxy: bool,
) -> ApiResult<PathBuf> {
    let candidates: Vec<&str> = if prefer_proxy {
        session
            .proxy_path
            .as_deref()
            .into_iter()
            .chain(std::iter::once(session.video_path.as_str()))
            .collect()
    } else {
        std::iter::once(session.video_path.as_str())
            .chain(session.proxy_path.as_deref())
            .collect()
    };

    let mut last_missing: Option<ApiError> = None;
    for raw in candidates {
        validate_no_parent_traversal(raw, "INVALID_VIDEO_PATH")?;
        let path = Path::new(raw);
        match validate_regular_file_not_symlink(
            path,
            Some(videos_dir),
            "INVALID_VIDEO_PATH",
            "VIDEO_MISSING",
            "Source video file",
        )
        .await
        {
            Ok(_) => return Ok(path.to_path_buf()),
            Err(err) if err.code == "VIDEO_MISSING" => {
                last_missing = Some(err);
            }
            Err(err) => return Err(err),
        }
    }

    Err(last_missing.unwrap_or_else(|| {
        ApiError::not_found("VIDEO_MISSING", "Source video file not found")
    }))
}

pub async fn export_session_clip(
    State(state): State<AppState>,
    AppPath(id): AppPath<String>,
    AppQuery(query): AppQuery<ExportClipQuery>,
    AppJson(req): AppJson<ExportClipRequest>,
) -> ApiResult<(StatusCode, Json<ExportClipResponse>)> {
    if req.end_ms <= req.start_ms {
        return Err(ApiError::bad_request(
            "INVALID_CLIP_RANGE",
            format!(
                "end_ms ({}) must be greater than start_ms ({})",
                req.end_ms, req.start_ms
            ),
        ));
    }

    let prefer_proxy = match query.variant.as_deref() {
        None | Some("original") => false,
        Some("proxy") => true,
        Some(other) => {
            return Err(ApiError::bad_request(
                "INVALID_CLIP_VARIANT",
                format!("Unsupported clip variant '{other}'; expected 'original' or 'proxy'"),
            ));
        }
    };

    let session = state
        .repo
        .get_session(&id)
        .await?
        .ok_or_else(|| ApiError::not_found("SESSION_NOT_FOUND", format!("Session '{id}' not found")))?;

    let videos_dir = state.data_dir.join("videos");
    let src_path = resolve_clip_source_path(&session, &videos_dir, prefer_proxy).await?;

    let clips_dir = state.data_dir.join("clips");
    tokio::fs::create_dir_all(&clips_dir)
        .await
        .map_err(|e| ApiError::internal(format!("create clips dir: {e}")))?;
    let safe_id = sanitize_upload_filename(&id);
    let out_path = clips_dir.join(format!(
        "{safe_id}_{}_{}_{}.mp4",
        req.start_ms,
        req.end_ms,
        Uuid::new_v4()
    ));
    if out_path.parent() != Some(clips_dir.as_path()) {
        return Err(ApiError::forbidden(
            "INVALID_CLIP_PATH",
            "Clip output escaped clips directory",
        ));
    }

    let ffmpeg_bin = state.effective_ffmpeg_bin();
    export_highlight_clip_mp4(
        &ffmpeg_bin,
        &src_path,
        req.start_ms,
        req.end_ms,
        &out_path,
    )
    .await?;

    Ok((
        StatusCode::CREATED,
        Json(ExportClipResponse {
            clip_path: out_path.to_string_lossy().to_string(),
            start_ms: req.start_ms,
            end_ms: req.end_ms,
            label: req.label,
        }),
    ))
}

#[derive(Debug, Serialize)]
pub struct EnqueueJobResponse {
    pub job_id: String,
    pub session_id: String,
    pub stage: boxing_domain::JobStage,
}

#[derive(Debug, Default, Deserialize)]
pub struct RecoachRequest {
    pub provider_id: Option<String>,
    pub model_name: Option<String>,
    pub inference_params: Option<serde_json::Value>,
    #[serde(default)]
    pub cloud_consent_granted: bool,
    #[serde(default)]
    pub use_english_glossary: bool,
}

pub async fn analyze_session(
    State(state): State<AppState>,
    AppPath(id): AppPath<String>,
    OptionalAppJson(opts): OptionalAppJson<crate::jobs::AnalyzeOptions>,
) -> ApiResult<(StatusCode, Json<EnqueueJobResponse>)> {
    let session = state
        .repo
        .get_session(&id)
        .await?
        .ok_or_else(|| ApiError::not_found("SESSION_NOT_FOUND", format!("Session '{id}' not found")))?;
    validate_no_parent_traversal(&session.video_path, "INVALID_VIDEO_PATH")?;

    let job_id = state.scheduler.enqueue_analyze_with_runtime(
        id.clone(),
        opts,
        Some(state.job_runtime_overrides()),
    );
    Ok((
        StatusCode::ACCEPTED,
        Json(EnqueueJobResponse {
            job_id,
            session_id: id,
            stage: boxing_domain::JobStage::Queued,
        }),
    ))
}

pub async fn recoach_session(
    State(state): State<AppState>,
    AppPath(id): AppPath<String>,
    OptionalAppJson(req): OptionalAppJson<RecoachRequest>,
) -> ApiResult<(StatusCode, Json<EnqueueJobResponse>)> {
    let session = state
        .repo
        .get_session(&id)
        .await?
        .ok_or_else(|| ApiError::not_found("SESSION_NOT_FOUND", format!("Session '{id}' not found")))?;
    // Fail fast if .bpose cache is missing or unsafe instead of returning 202 and failing async.
    let _pose_path = resolve_pose_cache_path(&state, &session).await?;

    let job_id = state.scheduler.enqueue_recoach_with_runtime(
        id.clone(),
        req.provider_id,
        req.model_name,
        req.inference_params,
        req.cloud_consent_granted,
        req.use_english_glossary,
        Some(state.job_runtime_overrides()),
    );
    Ok((
        StatusCode::ACCEPTED,
        Json(EnqueueJobResponse {
            job_id,
            session_id: id,
            stage: boxing_domain::JobStage::Queued,
        }),
    ))
}
