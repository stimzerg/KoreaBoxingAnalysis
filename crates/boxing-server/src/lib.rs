pub mod jobs;
pub mod routes;
pub mod runtime_mgr;
pub mod state;

pub use jobs::{
    evaluate_mission, grade_previous_missions_for_session, JobEvent, JobScheduler,
};
pub use runtime_mgr::{RuntimeArtifact, RuntimeManager, RuntimeManifest};
pub use state::AppState;

use std::path::{Component, Path};

use axum::extract::rejection::{JsonRejection, PathRejection, QueryRejection};
use axum::extract::{FromRequest, FromRequestParts, Multipart, Path as AxumPath, Query, Request};
use axum::http::request::Parts;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use axum::Router;
use boxing_media::MediaError;
use boxing_storage::StorageError;
use serde::de::DeserializeOwned;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct ApiErrorBody {
    pub code: &'static str,
    pub error: String,
}

#[derive(Debug)]
pub struct ApiError {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
    pub content_range: Option<String>,
}

impl ApiError {
    pub fn bad_request(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code,
            message: message.into(),
            content_range: None,
        }
    }

    pub fn forbidden(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            code,
            message: message.into(),
            content_range: None,
        }
    }

    pub fn not_found(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            code,
            message: message.into(),
            content_range: None,
        }
    }

    pub fn conflict(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            code,
            message: message.into(),
            content_range: None,
        }
    }

    pub fn method_not_allowed(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::METHOD_NOT_ALLOWED,
            code: "METHOD_NOT_ALLOWED",
            message: message.into(),
            content_range: None,
        }
    }

    pub fn payload_too_large(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            code,
            message: message.into(),
            content_range: None,
        }
    }

    pub fn range_not_satisfiable(message: impl Into<String>, total_len: u64) -> Self {
        Self {
            status: StatusCode::RANGE_NOT_SATISFIABLE,
            code: "RANGE_NOT_SATISFIABLE",
            message: message.into(),
            content_range: Some(format!("bytes */{total_len}")),
        }
    }

    pub fn not_implemented(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_IMPLEMENTED,
            code,
            message: message.into(),
            content_range: None,
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            code: "INTERNAL_ERROR",
            message: message.into(),
            content_range: None,
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut resp = (
            self.status,
            Json(ApiErrorBody {
                code: self.code,
                error: self.message,
            }),
        )
            .into_response();
        if let Some(range) = self.content_range {
            if let Ok(val) = HeaderValue::from_str(&range) {
                resp.headers_mut().insert(header::CONTENT_RANGE, val);
            }
        }
        resp
    }
}

impl From<StorageError> for ApiError {
    fn from(err: StorageError) -> Self {
        match err {
            StorageError::NotFound(msg) => Self::not_found("NOT_FOUND", msg),
            StorageError::InvalidData(msg)
            | StorageError::InvalidBpose(msg)
            | StorageError::Serialize(msg) => Self::bad_request("INVALID_DATA", msg),
            other => Self::internal(other.to_string()),
        }
    }
}

impl From<MediaError> for ApiError {
    fn from(err: MediaError) -> Self {
        match err {
            MediaError::InvalidInput(msg) => Self::bad_request("INVALID_INPUT", msg),
            other => Self::internal(other.to_string()),
        }
    }
}

pub type ApiResult<T> = std::result::Result<T, ApiError>;

pub struct AppJson<T>(pub T);

impl<S, T> FromRequest<S> for AppJson<T>
where
    S: Send + Sync,
    T: DeserializeOwned,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(val)) => Ok(Self(val)),
            Err(rej) => Err(json_rejection_to_api_error(rej)),
        }
    }
}

fn json_rejection_to_api_error(rej: JsonRejection) -> ApiError {
    let status = rej.status();
    let code = match status {
        StatusCode::UNSUPPORTED_MEDIA_TYPE => "UNSUPPORTED_MEDIA_TYPE",
        StatusCode::PAYLOAD_TOO_LARGE => "PAYLOAD_TOO_LARGE",
        _ => "INVALID_JSON",
    };
    ApiError {
        status,
        code,
        message: rej.body_text(),
        content_range: None,
    }
}

const MAX_OPTIONAL_JSON_BYTES: usize = 1024 * 1024;

pub struct OptionalAppJson<T>(pub T);

impl<S, T> FromRequest<S> for OptionalAppJson<T>
where
    S: Send + Sync,
    T: DeserializeOwned + Default,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, _state: &S) -> Result<Self, Self::Rejection> {
        let content_type = req
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(str::to_ascii_lowercase);
        let bytes = axum::body::to_bytes(req.into_body(), MAX_OPTIONAL_JSON_BYTES)
            .await
            .map_err(|e| ApiError::payload_too_large("PAYLOAD_TOO_LARGE", e.to_string()))?;
        if bytes.iter().all(u8::is_ascii_whitespace) {
            return Ok(Self(T::default()));
        }
        if let Some(ct) = content_type.as_deref() {
            let media_type = ct.split(';').next().unwrap_or("").trim();
            if media_type != "application/json" && !media_type.ends_with("+json") {
                return Err(ApiError {
                    status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    code: "UNSUPPORTED_MEDIA_TYPE",
                    message: format!("Expected application/json content-type, got '{media_type}'"),
                    content_range: None,
                });
            }
        }
        serde_json::from_slice::<T>(&bytes)
            .map(Self)
            .map_err(|e| ApiError::bad_request("INVALID_JSON", e.to_string()))
    }
}

pub struct AppQuery<T>(pub T);

impl<S, T> FromRequestParts<S> for AppQuery<T>
where
    S: Send + Sync,
    T: DeserializeOwned,
{
    type Rejection = ApiError;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        match Query::<T>::from_request_parts(parts, state).await {
            Ok(Query(val)) => Ok(Self(val)),
            Err(rej) => Err(query_rejection_to_api_error(rej)),
        }
    }
}

fn query_rejection_to_api_error(rej: QueryRejection) -> ApiError {
    ApiError {
        status: rej.status(),
        code: "INVALID_QUERY",
        message: rej.body_text(),
        content_range: None,
    }
}

pub struct AppPath<T>(pub T);

impl<S, T> FromRequestParts<S> for AppPath<T>
where
    S: Send + Sync,
    T: DeserializeOwned + Send,
{
    type Rejection = ApiError;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        match AxumPath::<T>::from_request_parts(parts, state).await {
            Ok(AxumPath(val)) => Ok(Self(val)),
            Err(rej) => Err(path_rejection_to_api_error(rej)),
        }
    }
}

fn path_rejection_to_api_error(rej: PathRejection) -> ApiError {
    ApiError {
        status: rej.status(),
        code: "INVALID_PATH",
        message: rej.body_text(),
        content_range: None,
    }
}

pub struct AppMultipart(pub Multipart);

impl<S> FromRequest<S> for AppMultipart
where
    S: Send + Sync,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Multipart::from_request(req, state).await {
            Ok(mp) => Ok(Self(mp)),
            Err(rej) => Err(ApiError {
                status: rej.status(),
                code: "INVALID_MULTIPART",
                message: rej.body_text(),
                content_range: None,
            }),
        }
    }
}

/// Rejects empty paths, NUL bytes, and any `..` traversal component (POSIX or Windows separators).
pub(crate) fn validate_no_parent_traversal(raw_path: &str, code: &'static str) -> ApiResult<()> {
    if raw_path.trim().is_empty() {
        return Err(ApiError::bad_request(code, "Path must not be empty"));
    }
    if raw_path.contains('\0') {
        return Err(ApiError::forbidden(code, "Path contains invalid NUL byte"));
    }
    if Path::new(raw_path)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(ApiError::forbidden(
            code,
            "Path traversal ('..') is forbidden",
        ));
    }
    if raw_path.split(['/', '\\']).any(|seg| seg == "..") {
        return Err(ApiError::forbidden(
            code,
            "Path traversal ('..') is forbidden",
        ));
    }
    Ok(())
}

pub(crate) fn validate_iso_date(raw: &str, field_name: &str) -> ApiResult<()> {
    let b = raw.as_bytes();
    let valid_shape = b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit);
    if !valid_shape {
        return Err(ApiError::bad_request(
            "INVALID_DATE",
            format!("Invalid {field_name} '{raw}'; expected YYYY-MM-DD"),
        ));
    }
    let month: u32 = raw[5..7].parse().unwrap_or(0);
    let day: u32 = raw[8..10].parse().unwrap_or(0);
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(ApiError::bad_request(
            "INVALID_DATE",
            format!("Date component out of range in '{raw}'"),
        ));
    }
    Ok(())
}

/// Ensures `path` exists as a regular file, is not a symlink, and (when inside `managed_dir`)
/// resolves canonically within `managed_dir`.
pub(crate) async fn validate_regular_file_not_symlink(
    path: &Path,
    managed_dir: Option<&Path>,
    forbidden_code: &'static str,
    missing_code: &'static str,
    label: &str,
) -> ApiResult<u64> {
    let meta = match tokio::fs::symlink_metadata(path).await {
        Ok(m) => m,
        Err(_) => {
            return Err(ApiError::not_found(
                missing_code,
                format!("{label} is missing or moved: {}", path.display()),
            ));
        }
    };
    if meta.file_type().is_symlink() {
        return Err(ApiError::forbidden(
            forbidden_code,
            format!("Symlink {label} path is forbidden"),
        ));
    }
    if !meta.is_file() {
        return Err(ApiError::not_found(
            missing_code,
            format!("{label} is missing or not a regular file: {}", path.display()),
        ));
    }
    if let Some(dir) = managed_dir {
        if path.starts_with(dir) {
            let canon_dir = tokio::fs::canonicalize(dir).await.map_err(|_| {
                ApiError::not_found(
                    missing_code,
                    format!("{label} directory is missing: {}", dir.display()),
                )
            })?;
            let canon_path = tokio::fs::canonicalize(path).await.map_err(|_| {
                ApiError::not_found(
                    missing_code,
                    format!("{label} is missing or moved: {}", path.display()),
                )
            })?;
            if !canon_path.starts_with(&canon_dir) {
                return Err(ApiError::forbidden(
                    forbidden_code,
                    format!("{label} escaped managed directory"),
                ));
            }
        }
    }
    Ok(meta.len())
}

pub fn build_router(state: AppState) -> Router {
    routes::build_router(state)
}
