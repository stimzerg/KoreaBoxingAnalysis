use axum::extract::State;
use axum::Json;
use boxing_coach::RoleModelEntry;
use boxing_domain::{Corner, RoundMetrics};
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

fn aggregate_corner_trend(
    session_id: &str,
    recorded_date: &str,
    corner: Corner,
    display_name: &str,
    metrics: &[RoundMetrics],
) -> Option<TrendPoint> {
    let corner_rows: Vec<&RoundMetrics> = metrics.iter().filter(|m| m.corner == corner).collect();
    if corner_rows.is_empty() {
        return None;
    }
    let n = corner_rows.len() as f32;
    Some(TrendPoint {
        session_id: session_id.to_string(),
        recorded_date: recorded_date.to_string(),
        corner,
        display_name: display_name.to_string(),
        round_count: corner_rows.len() as u32,
        avg_offense_score: corner_rows.iter().map(|m| m.offense_score).sum::<f32>() / n,
        avg_defense_score: corner_rows.iter().map(|m| m.defense_score).sum::<f32>() / n,
        avg_total_score: corner_rows.iter().map(|m| m.total_score).sum::<f32>() / n,
        total_punches: corner_rows.iter().map(|m| m.punch_total).sum(),
        avg_guard_keep_pct: corner_rows.iter().map(|m| m.guard_keep_pct).sum::<f32>() / n,
        avg_wrist_speed_mps: corner_rows
            .iter()
            .map(|m| m.wrist_speed_avg_mps)
            .sum::<f32>()
            / n,
    })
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

    let sessions = state.repo.list_sessions_by_date_range(&from, &to).await?;
    let mut points = Vec::new();

    for session in sessions {
        let mut corners = Vec::new();
        match profile_id.as_deref() {
            Some(pid) => {
                if session.red_profile_id.as_deref() == Some(pid) {
                    corners.push((Corner::Red, session.red_display_name.as_str()));
                }
                if session.blue_profile_id.as_deref() == Some(pid) {
                    corners.push((Corner::Blue, session.blue_display_name.as_str()));
                }
            }
            None => {
                corners.push((Corner::Red, session.red_display_name.as_str()));
                corners.push((Corner::Blue, session.blue_display_name.as_str()));
            }
        }
        if corners.is_empty() {
            continue;
        }
        let metrics = state.repo.list_round_metrics(&session.id).await?;
        for (corner, display_name) in corners {
            if let Some(point) = aggregate_corner_trend(
                &session.id,
                &session.recorded_date,
                corner,
                display_name,
                &metrics,
            ) {
                points.push(point);
            }
        }
    }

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
