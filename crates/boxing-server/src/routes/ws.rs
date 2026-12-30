use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::IntoResponse;
use axum::Json;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast::error::RecvError;

use crate::{ApiError, ApiResult, AppPath, AppQuery, AppState};

#[derive(Debug, Default, Deserialize)]
pub struct WsJobsQuery {
    pub session_id: Option<String>,
    pub job_id: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
pub struct ListJobsQuery {
    pub session_id: Option<String>,
    pub active_only: Option<bool>,
}

#[derive(Debug, Serialize)]
pub struct CancelJobResponse {
    pub job_id: String,
    pub cancelled: bool,
}

pub async fn list_jobs(
    State(state): State<AppState>,
    AppQuery(query): AppQuery<ListJobsQuery>,
) -> Json<Vec<crate::jobs::JobStatus>> {
    let session_filter = query
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let active_only = query.active_only.unwrap_or(false);
    Json(state.scheduler.list_jobs(session_filter, active_only))
}

pub async fn get_job(
    State(state): State<AppState>,
    AppPath(job_id): AppPath<String>,
) -> ApiResult<Json<crate::jobs::JobStatus>> {
    state.scheduler.get_job(&job_id).map(Json).ok_or_else(|| {
        ApiError::not_found("JOB_NOT_FOUND", format!("Job '{job_id}' not found"))
    })
}

pub async fn cancel_job(
    State(state): State<AppState>,
    AppPath(job_id): AppPath<String>,
) -> ApiResult<Json<CancelJobResponse>> {
    if state.scheduler.get_job(&job_id).is_none() {
        return Err(ApiError::not_found(
            "JOB_NOT_FOUND",
            format!("Job '{job_id}' not found"),
        ));
    }
    let cancelled = state.scheduler.cancel(&job_id);
    Ok(Json(CancelJobResponse { job_id, cancelled }))
}

pub async fn ws_jobs(
    State(state): State<AppState>,
    AppQuery(query): AppQuery<WsJobsQuery>,
    ws: WebSocketUpgrade,
) -> impl IntoResponse {
    // Subscribe before capturing snapshots and completing upgrade so events emitted immediately after connect are not missed.
    let rx = state.scheduler.subscribe();
    let session_filter = query
        .session_id
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let job_filter = query
        .job_id
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let initial_events = state
        .scheduler
        .snapshot_events(session_filter.as_deref(), job_filter.as_deref());

    ws.on_upgrade(move |socket| {
        handle_ws_jobs(socket, rx, initial_events, session_filter, job_filter)
    })
}

async fn handle_ws_jobs(
    mut socket: WebSocket,
    mut rx: tokio::sync::broadcast::Receiver<crate::jobs::JobEvent>,
    initial_events: Vec<crate::jobs::JobEvent>,
    session_filter: Option<String>,
    job_filter: Option<String>,
) {
    for event in initial_events {
        let Ok(payload) = serde_json::to_string(&event) else {
            continue;
        };
        if socket.send(Message::Text(payload.into())).await.is_err() {
            return;
        }
    }

    loop {
        tokio::select! {
            recv = rx.recv() => {
                match recv {
                    Ok(event) => {
                        if let Some(ref sid) = session_filter {
                            if &event.session_id != sid {
                                continue;
                            }
                        }
                        if let Some(ref jid) = job_filter {
                            if &event.job_id != jid {
                                continue;
                            }
                        }
                        let Ok(payload) = serde_json::to_string(&event) else {
                            continue;
                        };
                        if socket.send(Message::Text(payload.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(RecvError::Lagged(_)) => continue,
                    Err(RecvError::Closed) => break,
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Ping(payload))) => {
                        if socket.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                    Some(Ok(_)) => {}
                }
            }
        }
    }
}
