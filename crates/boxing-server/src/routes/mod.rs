use axum::extract::{DefaultBodyLimit, Request};
use axum::http::{header, HeaderValue, Method};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, patch, post, put};
use axum::Router;
use tower_http::compression::predicate::{NotForContentType, Predicate};
use tower_http::compression::{CompressionLayer, DefaultPredicate};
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

fn is_allowed_loopback_origin(origin: &str) -> bool {
    let lower = origin.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "tauri://localhost" | "http://tauri.localhost" | "https://tauri.localhost"
    ) {
        return true;
    }

    for prefix in ["http://127.0.0.1", "http://localhost"] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            if rest.is_empty() {
                return true;
            }
            if let Some(port) = rest.strip_prefix(':') {
                return !port.is_empty()
                    && port.bytes().all(|b| b.is_ascii_digit())
                    && port.parse::<u16>().is_ok();
            }
            return false;
        }
    }

    false
}

async fn enforce_loopback_origin(req: Request, next: Next) -> Response {
    let is_mutating = matches!(
        *req.method(),
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    );
    if is_mutating && req.uri().path().starts_with("/api/") {
        if let Some(origin_header) = req.headers().get(header::ORIGIN) {
            let allowed = origin_header
                .to_str()
                .ok()
                .is_some_and(is_allowed_loopback_origin);
            if !allowed {
                return ApiError::forbidden(
                    "FORBIDDEN_ORIGIN",
                    "Cross-origin mutating requests are not allowed on this local API",
                )
                .into_response();
            }
        }
    }
    next.run(req).await
}

fn build_cors_layer() -> CorsLayer {
    let origins = [
        HeaderValue::from_static("http://127.0.0.1:5173"),
        HeaderValue::from_static("http://localhost:5173"),
        HeaderValue::from_static("http://127.0.0.1:1420"),
        HeaderValue::from_static("http://localhost:1420"),
        HeaderValue::from_static("tauri://localhost"),
        HeaderValue::from_static("http://tauri.localhost"),
        HeaderValue::from_static("https://tauri.localhost"),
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
            header::IF_NONE_MATCH,
        ])
        .expose_headers([
            header::CONTENT_RANGE,
            header::ACCEPT_RANGES,
            header::CONTENT_LENGTH,
            header::CONTENT_TYPE,
            header::ETAG,
        ])
}

pub fn build_router(state: AppState) -> Router {
    // Allow large sparring videos to stream directly to disk on the multipart upload endpoint only.
    let upload_route = Router::new()
        .route("/api/sessions/upload", post(sessions::upload_session_video))
        .layer(DefaultBodyLimit::disable());

    let compression_predicate = DefaultPredicate::new().and(NotForContentType::new("video/"));
    let compression_layer = CompressionLayer::new()
        .gzip(true)
        .compress_when(compression_predicate);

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
        .route("/api/jobs", get(ws::list_jobs))
        .route("/api/jobs/{job_id}", get(ws::get_job))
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
        .layer(middleware::from_fn(enforce_loopback_origin))
        .layer(build_cors_layer())
        .layer(compression_layer)
        .with_state(state)
}
