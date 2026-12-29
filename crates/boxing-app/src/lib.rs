use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};

use axum::body::Body;
use axum::extract::Request;
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Router;
use boxing_coach::RoleModelCatalog;
use boxing_server::runtime_mgr::{default_manifest, load_manifest_from_path};
use boxing_server::{ApiError, AppState, RuntimeManifest};
use rust_embed::RustEmbed;

pub const DEFAULT_PORT: u16 = 8765;
pub const APP_DIR_NAME: &str = "KoreaBoxingAnalysis";
const EMBEDDED_CATALOG_JSON: &str = include_str!("../../../catalog/role_models.seed.json");

#[derive(RustEmbed)]
#[folder = "../../web/dist"]
struct WebAssets;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppMode {
    Local,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppConfig {
    pub mode: AppMode,
    pub portable: bool,
    pub port: u16,
    pub port_explicit: bool,
    pub browser: bool,
    pub no_browser: bool,
    pub data_dir_override: Option<PathBuf>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            mode: AppMode::Local,
            portable: false,
            port: DEFAULT_PORT,
            port_explicit: false,
            browser: false,
            no_browser: false,
            data_dir_override: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliOutcome {
    Run(AppConfig),
    Help(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliError {
    pub message: String,
}

impl CliError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

pub fn usage_text() -> String {
    format!(
        "\
KoreaBoxingAnalysis (Phase 1 Local MVP)

USAGE:
    boxing-app [OPTIONS]

OPTIONS:
    --mode <local|server>   Execution mode (default: local; 'server' is planned for Phase 2)
    --portable              Store app data in ./data next to the executable
    --data-dir <PATH>       Override the data directory path
    --port <PORT>           Loopback port on 127.0.0.1 (default: {DEFAULT_PORT}; 0 picks an open port)
    --browser               Open in the external default web browser instead of the native desktop window (Windows)
    --no-browser            Do not automatically open a window or browser on startup
    -h, --help              Show this help message
"
    )
}

fn require_value(flag: &str, iter: &mut impl Iterator<Item = String>) -> Result<String, CliError> {
    iter.next()
        .ok_or_else(|| CliError::new(format!("Missing value for {flag}")))
}

fn parse_mode(raw: &str) -> Result<AppMode, CliError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "local" => Ok(AppMode::Local),
        "server" => Err(CliError::new(
            "Server mode (--mode server) is not yet available in Phase 1; it is planned for Phase 2. Run with --mode local (default).",
        )),
        other => Err(CliError::new(format!(
            "Unsupported mode '{other}'. Only --mode local is supported in Phase 1."
        ))),
    }
}

fn parse_port(raw: &str) -> Result<u16, CliError> {
    raw.trim().parse::<u16>().map_err(|_| {
        CliError::new(format!(
            "Invalid port '{raw}'. Expected an integer between 0 and 65535."
        ))
    })
}

pub fn parse_args<I, S>(args: I) -> Result<CliOutcome, CliError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut cfg = AppConfig::default();
    let mut iter = args.into_iter().map(|s| s.as_ref().to_string());

    while let Some(arg) = iter.next() {
        if arg == "-h" || arg == "--help" {
            return Ok(CliOutcome::Help(usage_text()));
        } else if arg == "--portable" {
            cfg.portable = true;
        } else if arg == "--browser" {
            cfg.browser = true;
        } else if arg == "--no-browser" {
            cfg.no_browser = true;
        } else if arg == "--mode" {
            let val = require_value("--mode", &mut iter)?;
            cfg.mode = parse_mode(&val)?;
        } else if let Some(val) = arg.strip_prefix("--mode=") {
            cfg.mode = parse_mode(val)?;
        } else if arg == "--port" {
            let val = require_value("--port", &mut iter)?;
            cfg.port = parse_port(&val)?;
            cfg.port_explicit = true;
        } else if let Some(val) = arg.strip_prefix("--port=") {
            cfg.port = parse_port(val)?;
            cfg.port_explicit = true;
        } else if arg == "--data-dir" {
            let val = require_value("--data-dir", &mut iter)?;
            if val.trim().is_empty() {
                return Err(CliError::new("Value for --data-dir must not be empty."));
            }
            cfg.data_dir_override = Some(PathBuf::from(val));
        } else if let Some(val) = arg.strip_prefix("--data-dir=") {
            if val.trim().is_empty() {
                return Err(CliError::new("Value for --data-dir must not be empty."));
            }
            cfg.data_dir_override = Some(PathBuf::from(val));
        } else {
            return Err(CliError::new(format!(
                "Unknown argument '{arg}'. Run with --help to see supported options."
            )));
        }
    }

    Ok(CliOutcome::Run(cfg))
}

fn non_empty_path(path: Option<&Path>) -> Option<&Path> {
    path.filter(|p| !p.as_os_str().is_empty())
}

pub fn resolve_data_dir(
    config: &AppConfig,
    exe_dir: Option<&Path>,
    local_app_data: Option<&Path>,
    xdg_data_home: Option<&Path>,
    home_dir: Option<&Path>,
) -> PathBuf {
    if let Some(override_dir) = &config.data_dir_override {
        return override_dir.clone();
    }
    if config.portable {
        return non_empty_path(exe_dir)
            .unwrap_or_else(|| Path::new("."))
            .join("data");
    }
    if let Some(local) = non_empty_path(local_app_data) {
        return local.join(APP_DIR_NAME);
    }
    if let Some(xdg) = non_empty_path(xdg_data_home) {
        return xdg.join(APP_DIR_NAME);
    }
    if let Some(home) = non_empty_path(home_dir) {
        return home.join(".local").join("share").join(APP_DIR_NAME);
    }
    non_empty_path(exe_dir)
        .unwrap_or_else(|| Path::new("."))
        .join("data")
}

/// Strictly binds to loopback `127.0.0.1` in local mode to avoid exposing the app to the LAN.
pub fn bind_addr(port: u16) -> SocketAddr {
    SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)
}

/// Bind loopback listener on `port`, falling back to an ephemeral port only when `port` was not explicitly requested.
pub async fn bind_local_listener(
    port: u16,
    port_explicit: bool,
) -> std::io::Result<tokio::net::TcpListener> {
    match tokio::net::TcpListener::bind(bind_addr(port)).await {
        Ok(listener) => Ok(listener),
        Err(err) if !port_explicit && err.kind() == std::io::ErrorKind::AddrInUse => {
            tokio::net::TcpListener::bind(bind_addr(0)).await
        }
        Err(err) => Err(err),
    }
}

/// Validates that an external link requested by the WebView is safe to hand to the OS shell.
pub fn is_allowed_external_url(url: &str) -> bool {
    !url.is_empty()
        && (url.starts_with("http://") || url.starts_with("https://"))
        && !url.chars().any(|c| c.is_control() || c.is_whitespace())
}

/// Generates a 32x32 RGBA window icon matching the dark canvas with red/blue boxing corner bars.
pub fn build_app_icon_rgba() -> (Vec<u8>, u32, u32) {
    const W: u32 = 32;
    const H: u32 = 32;
    let mut rgba = Vec::with_capacity((W * H * 4) as usize);

    for y in 0..H {
        for x in 0..W {
            let corner_cut = (x < 3 && y < 3 && x + y < 3)
                || (x >= W - 3 && y < 3 && (W - 1 - x) + y < 3)
                || (x < 3 && y >= H - 3 && x + (H - 1 - y) < 3)
                || (x >= W - 3 && y >= H - 3 && (W - 1 - x) + (H - 1 - y) < 3);
            let px = if corner_cut {
                [0u8, 0, 0, 0]
            } else if (6..26).contains(&y) && (5..15).contains(&x) {
                [239u8, 68, 68, 255] // #ef4444 red corner bar
            } else if (6..26).contains(&y) && (17..27).contains(&x) {
                [59u8, 130, 246, 255] // #3b82f6 blue corner bar
            } else {
                [11u8, 15, 23, 255] // #0b0f17 dark canvas
            };
            rgba.extend_from_slice(&px);
        }
    }
    (rgba, W, H)
}

/// Shows a native MessageBoxW only for interactive GUI launches (never in CLI, --no-browser, or CI).
pub fn should_show_native_error_dialog(has_console: bool, no_browser: bool, is_ci: bool) -> bool {
    !has_console && !no_browser && !is_ci
}

fn find_override_file(candidates: &[Option<PathBuf>]) -> Option<PathBuf> {
    candidates
        .iter()
        .filter_map(|opt| opt.as_ref())
        .find(|p| p.is_file())
        .cloned()
}

pub fn load_catalog(data_dir: &Path, exe_dir: Option<&Path>) -> Result<RoleModelCatalog, String> {
    let candidates = [
        Some(data_dir.join("role_models.seed.json")),
        exe_dir.map(|d| d.join("catalog").join("role_models.seed.json")),
    ];
    if let Some(path) = find_override_file(&candidates) {
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read catalog override {}: {e}", path.display()))?;
        return RoleModelCatalog::from_json_str(&raw)
            .map_err(|e| format!("Invalid catalog override {}: {e}", path.display()));
    }
    RoleModelCatalog::from_json_str(EMBEDDED_CATALOG_JSON)
        .map_err(|e| format!("Invalid embedded role model catalog: {e}"))
}

pub fn load_runtime_manifest(
    data_dir: &Path,
    exe_dir: Option<&Path>,
) -> Result<RuntimeManifest, String> {
    let candidates = [
        Some(data_dir.join("manifest.json")),
        exe_dir.map(|d| d.join("manifest").join("manifest.json")),
    ];
    if let Some(path) = find_override_file(&candidates) {
        return load_manifest_from_path(&path).map_err(|e| e.to_string());
    }
    Ok(default_manifest())
}

fn mime_header_value(asset_path: &str) -> String {
    let guessed = mime_guess::from_path(asset_path).first_or_octet_stream();
    match (guessed.type_().as_str(), guessed.subtype().as_str()) {
        ("text", "html") => "text/html; charset=utf-8".to_string(),
        ("text", "css") => "text/css; charset=utf-8".to_string(),
        ("text", "javascript") | ("application", "javascript") => {
            "text/javascript; charset=utf-8".to_string()
        }
        ("application", "json") => "application/json; charset=utf-8".to_string(),
        _ => guessed.as_ref().to_string(),
    }
}

fn build_asset_response(asset_path: &str, bytes: Vec<u8>, is_head: bool) -> Response {
    let content_type = mime_header_value(asset_path);
    let cache_control = if asset_path.starts_with("assets/") {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };
    let content_len = bytes.len();
    let body = if is_head {
        Body::empty()
    } else {
        Body::from(bytes)
    };
    let mut resp = Response::new(body);
    *resp.status_mut() = StatusCode::OK;
    if let Ok(val) = HeaderValue::from_str(&content_type) {
        resp.headers_mut().insert(header::CONTENT_TYPE, val);
    }
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(cache_control),
    );
    resp.headers_mut()
        .insert(header::CONTENT_LENGTH, HeaderValue::from(content_len));
    resp
}

fn is_safe_asset_key(key: &str) -> bool {
    !key.contains('\0') && !key.contains('\\') && !key.split('/').any(|seg| seg == "..")
}

fn serve_spa_or_asset(raw_path: &str, is_head: bool) -> Response {
    let trimmed = raw_path.trim_start_matches('/');
    if !trimmed.is_empty() && is_safe_asset_key(trimmed) {
        if let Some(file) = WebAssets::get(trimmed) {
            return build_asset_response(trimmed, file.data.into_owned(), is_head);
        }
    }

    if let Some(index) = WebAssets::get("index.html") {
        return build_asset_response("index.html", index.data.into_owned(), is_head);
    }

    ApiError::internal("Embedded web UI (index.html) is missing from this build").into_response()
}

async fn static_or_api_fallback(req: Request) -> Response {
    let path = req.uri().path();
    // Preserve unified JSON 404 errors for all unknown /api/* paths instead of serving index.html.
    if path == "/api" || path.starts_with("/api/") {
        return ApiError::not_found("ROUTE_NOT_FOUND", "Requested route does not exist")
            .into_response();
    }
    let method = req.method();
    if method != Method::GET && method != Method::HEAD {
        return ApiError::method_not_allowed("HTTP method is not allowed for this route")
            .into_response();
    }
    serve_spa_or_asset(path, method == Method::HEAD)
}

pub fn build_app_router(state: AppState) -> Router {
    boxing_server::build_router(state).fallback(static_or_api_fallback)
}
