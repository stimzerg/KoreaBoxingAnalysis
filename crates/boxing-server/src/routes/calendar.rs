use axum::extract::State;
use axum::Json;
use boxing_coach::RoleModelEntry;
use boxing_domain::Corner;
use boxing_storage::CalendarDaySummary;
use serde::{Deserialize, Serialize};

use crate::{validate_iso_date, AppQuery, ApiResult, AppState};

#[derive(Debug, Deserialize)]
pub struct CalendarQuery {
    pub month: String,
}

#[derive(Debug, Deserialize)]
pub struct TrendsQuery {
    pub profile_id: Option<String>,
    pub from: Option<String>,
    pub to: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct TrendPoint {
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

#[derive(Debug, Serialize)]
pub struct TrendsResponse {
    pub profile_id: Option<String>,
    pub from: String,
    pub to: String,
    pub points: Vec<TrendPoint>,
}

#[derive(Debug, Deserialize)]
pub struct RoleModelsQuery {
    pub tag: Option<String>,
}

pub async fn get_calendar(
    State(state): State<AppState>,
    AppQuery(query): AppQuery<CalendarQuery>,
) -> ApiResult<Json<Vec<CalendarDaySummary>>> {
    let days = state.repo.get_calendar_month(&query.month).await?;
    Ok(Json(days))
}

pub async fn get_trends(
    State(state): State<AppState>,
    AppQuery(query): AppQuery<TrendsQuery>,
) -> ApiResult<Json<TrendsResponse>> {
    let from = match query.from.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(date) => {
            validate_iso_date(date, "from")?;
            date.to_string()
        }
        None => "0000-01-01".to_string(),
    };
    let to = match query.to.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(date) => {
            validate_iso_date(date, "to")?;
            date.to_string()
        }
        None => "9999-12-31".to_string(),
    };
    let profile_id = query
        .profile_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let rows = state
        .repo
        .list_session_trend_aggregates(&from, &to, profile_id.as_deref())
        .await?;
    let points = rows
        .into_iter()
        .map(|row| TrendPoint {
            session_id: row.session_id,
            recorded_date: row.recorded_date,
            corner: row.corner,
            display_name: row.display_name,
            round_count: row.round_count,
            avg_offense_score: row.avg_offense_score,
            avg_defense_score: row.avg_defense_score,
            avg_total_score: row.avg_total_score,
            total_punches: row.total_punches,
            avg_guard_keep_pct: row.avg_guard_keep_pct,
            avg_wrist_speed_mps: row.avg_wrist_speed_mps,
        })
        .collect();

    Ok(Json(TrendsResponse {
        profile_id,
        from,
        to,
        points,
    }))
}

pub async fn get_role_models(
    State(state): State<AppState>,
    AppQuery(query): AppQuery<RoleModelsQuery>,
) -> ApiResult<Json<Vec<RoleModelEntry>>> {
    if let Some(tag) = query.tag.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let tags: Vec<String> = tag
            .split(',')
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect();
        let matched = state
            .catalog
            .match_tags(&tags, 100)
            .into_iter()
            .cloned()
            .collect();
        return Ok(Json(matched));
    }

    Ok(Json(state.catalog.entries().to_vec()))
}
