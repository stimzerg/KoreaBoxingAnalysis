use axum::extract::DefaultBodyLimit;
use axum::http::{header, HeaderValue, Method};
use axum::routing::{get, patch, post, put};
use axum::Router;
use tower_http::cors::CorsLayer;

use crate::{ApiError, AppState};

pub mod ai;
pub mod calendar;
pub mod presets;
pub mod runtime;
pub mod sessions;
pub mod ws;

async fn api_fallback() -> ApiError {
    ApiError::not_found("ROUTE_NOT_FOUND", "Requested route does not exist")
}

async fn api_method_not_allowed() -> ApiError {
    ApiError::method_not_allowed("HTTP method is not allowed for this route")
}

fn build_cors_layer() -> CorsLayer {
    let origins = [
        HeaderValue::from_static("http://127.0.0.1:5173"),
        HeaderValue::from_static("http://localhost:5173"),
        HeaderValue::from_static("http://127.0.0.1:1420"),
        HeaderValue::from_static("http://localhost:1420"),
    ];
    CorsLayer::new()
        .allow_origin(origins)
        .allow_methods([
            Method::GET,
            Method::POST,
            Method::PUT,
            Method::PATCH,
            Method::DELETE,
            Method::OPTIONS,
        ])
        .allow_headers([
            header::CONTENT_TYPE,
            header::RANGE,
            header::AUTHORIZATION,
            header::ACCEPT,
        ])
        .expose_headers([
            header::CONTENT_RANGE,
            header::ACCEPT_RANGES,
            header::CONTENT_LENGTH,
            header::CONTENT_TYPE,
        ])
}

pub fn build_router(state: AppState) -> Router {
    // Allow large sparring videos to stream directly to disk on the multipart upload endpoint only.
    let upload_route = Router::new()
        .route("/api/sessions/upload", post(sessions::upload_session_video))
        .layer(DefaultBodyLimit::disable());

    Router::new()
        .route(
            "/api/sessions",
            post(sessions::create_session).get(sessions::list_sessions),
        )
        .merge(upload_route)
        .route("/api/dialog/pick-video", post(sessions::pick_video_dialog))
        .route("/api/sessions/{id}", get(sessions::get_session_detail))
        .route("/api/sessions/{id}/video", get(sessions::stream_session_video))
        .route("/api/sessions/{id}/poses", get(sessions::get_session_poses))
        .route("/api/sessions/{id}/rounds", patch(sessions::patch_session_rounds))
        .route(
            "/api/sessions/{id}/swap-corners",
            post(sessions::swap_session_corners),
        )
        .route("/api/sessions/{id}/clips", post(sessions::export_session_clip))
        .route("/api/sessions/{id}/analyze", post(sessions::analyze_session))
        .route("/api/sessions/{id}/recoach", post(sessions::recoach_session))
        .route("/api/jobs/{job_id}/cancel", post(ws::cancel_job))
        .route("/api/ws/jobs", get(ws::ws_jobs))
        .route(
            "/api/ring-presets",
            get(presets::list_ring_presets)
                .post(presets::create_ring_preset)
                .patch(presets::patch_ring_preset),
        )
        .route(
            "/api/ring-presets/{id}",
            patch(presets::patch_ring_preset_by_id),
        )
        .route("/api/calendar", get(calendar::get_calendar))
        .route("/api/trends", get(calendar::get_trends))
        .route("/api/role-models", get(calendar::get_role_models))
        .route("/api/ai/providers", get(ai::list_ai_providers))
        .route("/api/ai/providers/test", post(ai::test_ai_provider))
        .route("/api/ai/providers/{id}", put(ai::upsert_ai_provider))
        .route("/api/runtime/status", get(runtime::get_runtime_status))
        .route(
            "/api/runtime/download",
            post(runtime::download_runtime_artifact),
        )
        .fallback(api_fallback)
        .method_not_allowed_fallback(api_method_not_allowed)
        .layer(build_cors_layer())
        .with_state(state)
}
