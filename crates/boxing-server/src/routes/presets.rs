use axum::extract::State;
use axum::http::StatusCode;
use axum::Json;
use boxing_domain::RingCalibration;
use boxing_storage::{NewRingPreset, RingPresetRow};
use serde::Deserialize;
use uuid::Uuid;

use crate::{ApiError, ApiResult, AppJson, AppPath, AppState};

#[derive(Debug, Deserialize)]
pub struct CreateRingPresetRequest {
    pub id: Option<String>,
    pub name: String,
    pub calibration: RingCalibration,
    pub roi_polygon_json: Option<String>,
    pub timer_fingerprint_blob: Option<Vec<u8>>,
}

#[derive(Debug, Deserialize)]
pub struct PatchRingPresetRequest {
    pub id: Option<String>,
    pub name: Option<String>,
    pub calibration: Option<RingCalibration>,
    pub roi_polygon_json: Option<Option<String>>,
    pub timer_fingerprint_blob: Option<Option<Vec<u8>>>,
}

pub async fn list_ring_presets(
    State(state): State<AppState>,
) -> ApiResult<Json<Vec<RingPresetRow>>> {
    let presets = state.repo.list_ring_presets().await?;
    Ok(Json(presets))
}

pub async fn create_ring_preset(
    State(state): State<AppState>,
    AppJson(req): AppJson<CreateRingPresetRequest>,
) -> ApiResult<(StatusCode, Json<RingPresetRow>)> {
    let name = req.name.trim();
    if name.is_empty() {
        return Err(ApiError::bad_request(
            "INVALID_PRESET",
            "Ring preset name must not be empty",
        ));
    }

    let id = req
        .id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| Uuid::new_v4().to_string());

    let preset = state
        .repo
        .upsert_ring_preset(&NewRingPreset {
            id,
            name: name.to_string(),
            calibration: req.calibration,
            roi_polygon_json: req.roi_polygon_json,
            timer_fingerprint_blob: req.timer_fingerprint_blob,
        })
        .await?;

    Ok((StatusCode::CREATED, Json(preset)))
}

async fn apply_preset_patch(
    state: &AppState,
    id: &str,
    req: PatchRingPresetRequest,
) -> ApiResult<Json<RingPresetRow>> {
    let existing = state
        .repo
        .list_ring_presets()
        .await?
        .into_iter()
        .find(|p| p.id == id)
        .ok_or_else(|| {
            ApiError::not_found("PRESET_NOT_FOUND", format!("Ring preset '{id}' not found"))
        })?;

    let name = match req.name {
        Some(n) => {
            let trimmed = n.trim();
            if trimmed.is_empty() {
                return Err(ApiError::bad_request(
                    "INVALID_PRESET",
                    "Ring preset name must not be empty",
                ));
            }
            trimmed.to_string()
        }
        None => existing.name,
    };

    let updated = state
        .repo
        .upsert_ring_preset(&NewRingPreset {
            id: existing.id,
            name,
            calibration: req.calibration.unwrap_or(existing.calibration),
            roi_polygon_json: req.roi_polygon_json.unwrap_or(existing.roi_polygon_json),
            timer_fingerprint_blob: req
                .timer_fingerprint_blob
                .unwrap_or(existing.timer_fingerprint_blob),
        })
        .await?;

    Ok(Json(updated))
}

pub async fn patch_ring_preset(
    State(state): State<AppState>,
    AppJson(req): AppJson<PatchRingPresetRequest>,
) -> ApiResult<Json<RingPresetRow>> {
    let id = req
        .id
        .clone()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| ApiError::bad_request("INVALID_PRESET", "Preset id is required"))?;
    apply_preset_patch(&state, id.trim(), req).await
}

pub async fn patch_ring_preset_by_id(
    State(state): State<AppState>,
    AppPath(id): AppPath<String>,
    AppJson(req): AppJson<PatchRingPresetRequest>,
) -> ApiResult<Json<RingPresetRow>> {
    apply_preset_patch(&state, id.trim(), req).await
}
