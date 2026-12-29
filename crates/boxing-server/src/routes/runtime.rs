use axum::extract::State;
use axum::http::StatusCode;
use axum::Json;
use serde::{Deserialize, Serialize};

use crate::runtime_mgr::{RuntimeError, RuntimeStatusResponse};
use crate::{ApiError, ApiResult, AppJson, AppState};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DownloadArtifactRequest {
    pub artifact_id: String,
}

#[derive(Debug, Serialize)]
pub struct DownloadArtifactResponse {
    pub job_id: String,
    pub artifact_id: String,
    pub status: &'static str,
    pub dest_path: String,
}

fn map_runtime_error(err: RuntimeError) -> ApiError {
    match err {
        RuntimeError::InvalidArtifactId(msg) => ApiError::bad_request("INVALID_ARTIFACT_ID", msg),
        RuntimeError::InvalidDestPath(msg) => ApiError::bad_request("INVALID_DEST_PATH", msg),
        RuntimeError::InvalidUrl(msg) => ApiError::bad_request("INVALID_DOWNLOAD_URL", msg),
        RuntimeError::InvalidSha256(msg) => ApiError::bad_request("INVALID_SHA256", msg),
        RuntimeError::UnsafePath(msg) => ApiError::forbidden("UNSAFE_PATH", msg),
        RuntimeError::ArtifactNotFound(id) => {
            ApiError::not_found("ARTIFACT_NOT_FOUND", format!("Runtime artifact '{id}' not found"))
        }
        RuntimeError::ArtifactManualOnly(id) => ApiError::bad_request(
            "ARTIFACT_MANUAL_ONLY",
            format!("Runtime artifact '{id}' requires manual setup and cannot be downloaded automatically"),
        ),
        RuntimeError::ArtifactNotPinned(id) => ApiError::bad_request(
            "ARTIFACT_NOT_PINNED",
            format!("Runtime artifact '{id}' is a placeholder entry without a pinned upstream URL and SHA-256"),
        ),
        RuntimeError::AlreadyDownloading(id) => ApiError::conflict(
            "DOWNLOAD_IN_PROGRESS",
            format!("Download already in progress for artifact '{id}'"),
        ),
        other => ApiError::internal(other.to_string()),
    }
}

pub async fn get_runtime_status(
    State(state): State<AppState>,
) -> ApiResult<Json<RuntimeStatusResponse>> {
    let ffmpeg_bin = state.effective_ffmpeg_bin();
    let ffprobe_bin = state.effective_ffprobe_bin();
    let status = state.runtime.status(&ffmpeg_bin, &ffprobe_bin).await;
    Ok(Json(status))
}

pub async fn download_runtime_artifact(
    State(state): State<AppState>,
    AppJson(req): AppJson<DownloadArtifactRequest>,
) -> ApiResult<(StatusCode, Json<DownloadArtifactResponse>)> {
    let artifact_id = req.artifact_id.trim();
    let result = state
        .runtime
        .start_download(artifact_id)
        .map_err(map_runtime_error)?;

    Ok((
        StatusCode::ACCEPTED,
        Json(DownloadArtifactResponse {
            job_id: result.job_id,
            artifact_id: result.artifact_id,
            status: "downloading",
            dest_path: result.dest_path,
        }),
    ))
}
