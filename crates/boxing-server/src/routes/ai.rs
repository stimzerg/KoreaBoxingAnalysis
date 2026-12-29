use axum::extract::State;
use axum::Json;
use boxing_coach::{
    discover_providers, discover_providers_with_endpoints, DiscoveredProvider,
    DEFAULT_LM_STUDIO_BASE_URL, DEFAULT_OLLAMA_BASE_URL, SECRET_REF_ANTHROPIC, SECRET_REF_GEMINI,
    SECRET_REF_OPENAI,
};
use boxing_domain::AiProviderType;
use boxing_storage::{AiProviderConfigRow, NewAiProviderConfig};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{ApiError, ApiResult, AppJson, AppPath, AppState};

#[derive(Debug, Serialize)]
pub struct AiProviderConfigView {
    pub id: String,
    pub provider_type: AiProviderType,
    pub display_name: String,
    pub base_url: Option<String>,
    pub default_model: Option<String>,
    pub supports_vision: bool,
    pub default_params_json: String,
    pub has_api_key: bool,
    pub secret_ref: Option<String>,
    pub enabled: bool,
    pub priority: i32,
    pub updated_at: String,
}

#[derive(Debug, Serialize)]
pub struct AiProvidersListResponse {
    pub discovered: Vec<DiscoveredProvider>,
    pub configs: Vec<AiProviderConfigView>,
}

#[derive(Debug, Deserialize)]
pub struct UpsertAiProviderRequest {
    pub provider_type: Option<AiProviderType>,
    pub display_name: Option<String>,
    pub base_url: Option<String>,
    pub default_model: Option<String>,
    pub supports_vision: Option<bool>,
    pub default_params_json: Option<String>,
    pub api_key: Option<String>,
    pub enabled: Option<bool>,
    pub priority: Option<i32>,
}

#[derive(Debug, Deserialize)]
pub struct TestAiProviderRequest {
    pub provider_id: Option<String>,
    pub provider_type: Option<AiProviderType>,
    pub base_url: Option<String>,
    pub model: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct TestAiProviderResponse {
    pub ok: bool,
    pub provider_id: Option<String>,
    pub provider_type: AiProviderType,
    pub status: String,
    pub message: String,
}

fn validate_provider_id(id: &str) -> ApiResult<()> {
    let valid = !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'));
    if !valid {
        return Err(ApiError::bad_request(
            "INVALID_PROVIDER_ID",
            format!("Invalid provider id '{id}'"),
        ));
    }
    Ok(())
}

fn infer_provider_type(id: &str) -> AiProviderType {
    match id.to_ascii_lowercase().as_str() {
        "anthropic" => AiProviderType::Anthropic,
        "openai" => AiProviderType::OpenAi,
        "gemini" => AiProviderType::Gemini,
        "ollama" => AiProviderType::Ollama,
        "lmstudio" | "lm_studio" => AiProviderType::LmStudio,
        "managed_llama" => AiProviderType::ManagedLlama,
        "local_gguf" | "dory" => AiProviderType::LocalGguf,
        "cli" | "claude" | "codex" | "gemini-cli" | "gemini_cli" => AiProviderType::Cli,
        "rule" => AiProviderType::Rule,
        _ => AiProviderType::OpenAiCompat,
    }
}

fn default_secret_ref(id: &str, provider_type: AiProviderType) -> String {
    match (id, provider_type) {
        ("anthropic", AiProviderType::Anthropic) => SECRET_REF_ANTHROPIC.to_string(),
        ("openai", AiProviderType::OpenAi) => SECRET_REF_OPENAI.to_string(),
        ("gemini", AiProviderType::Gemini) => SECRET_REF_GEMINI.to_string(),
        _ => format!("provider:{id}"),
    }
}

fn canonical_provider_id(provider_type: AiProviderType) -> Option<&'static str> {
    match provider_type {
        AiProviderType::Anthropic => Some("anthropic"),
        AiProviderType::OpenAi => Some("openai"),
        AiProviderType::Gemini => Some("gemini"),
        _ => None,
    }
}

fn resolve_optional_string_update(
    incoming: Option<String>,
    existing: Option<&str>,
) -> Option<String> {
    match incoming {
        None => existing.map(str::to_string),
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
    }
}

fn cli_discovery_name(provider_id: &str) -> Option<&'static str> {
    match provider_id.to_ascii_lowercase().as_str() {
        "claude" => Some("Claude CLI"),
        "codex" => Some("Codex CLI"),
        "gemini-cli" | "gemini_cli" | "gemini" => Some("Gemini CLI"),
        _ => None,
    }
}

fn evaluate_cli_test(
    provider_id: Option<&str>,
    discovered: &[DiscoveredProvider],
) -> (bool, String, String) {
    if let Some(pid) = provider_id.map(str::trim).filter(|s| !s.is_empty()) {
        if !pid.eq_ignore_ascii_case("cli") {
            let Some(target_name) = cli_discovery_name(pid) else {
                return (
                    false,
                    "not_installed".to_string(),
                    format!("Unsupported CLI provider id '{pid}'"),
                );
            };
            let entry = discovered
                .iter()
                .find(|d| d.provider_type == AiProviderType::Cli && d.name == target_name);
            return match entry {
                Some(d) if d.status == "installed" => (
                    true,
                    "installed".to_string(),
                    format!("{target_name} found on PATH"),
                ),
                _ => (
                    false,
                    "not_installed".to_string(),
                    format!("{target_name} not found on PATH"),
                ),
            };
        }
    }

    let any_installed = discovered
        .iter()
        .any(|d| d.provider_type == AiProviderType::Cli && d.status == "installed");
    if any_installed {
        (true, "installed".to_string(), "CLI tool found on PATH".to_string())
    } else {
        (
            false,
            "not_installed".to_string(),
            "No supported CLI tool found on PATH".to_string(),
        )
    }
}

async fn restore_ai_provider_config(
    state: &AppState,
    id: &str,
    previous: Option<&AiProviderConfigRow>,
) -> Result<(), String> {
    match previous {
        Some(prev) => state
            .repo
            .upsert_ai_provider_config(&NewAiProviderConfig {
                id: prev.id.clone(),
                provider_type: prev.provider_type,
                display_name: prev.display_name.clone(),
                base_url: prev.base_url.clone(),
                default_model: prev.default_model.clone(),
                supports_vision: prev.supports_vision,
                default_params_json: prev.default_params_json.clone(),
                secret_ref: prev.secret_ref.clone(),
                enabled: prev.enabled,
                priority: prev.priority,
            })
            .await
            .map(|_| ())
            .map_err(|e| e.to_string()),
        None => sqlx::query("DELETE FROM ai_provider_configs WHERE id = ?")
            .bind(id)
            .execute(state.repo.pool())
            .await
            .map(|_| ())
            .map_err(|e| e.to_string()),
    }
}

fn mask_config(state: &AppState, row: AiProviderConfigRow) -> AiProviderConfigView {
    let has_api_key = row
        .secret_ref
        .as_deref()
        .and_then(|r| state.secrets.get_secret(r).ok().flatten())
        .is_some_and(|v| !v.trim().is_empty());

    AiProviderConfigView {
        id: row.id,
        provider_type: row.provider_type,
        display_name: row.display_name,
        base_url: row.base_url,
        default_model: row.default_model,
        supports_vision: row.supports_vision,
        default_params_json: row.default_params_json,
        has_api_key,
        secret_ref: row.secret_ref,
        enabled: row.enabled,
        priority: row.priority,
        updated_at: row.updated_at,
    }
}

fn validate_params_value_no_secret(value: &Value) -> ApiResult<()> {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let lower = key.to_ascii_lowercase();
                if matches!(
                    lower.as_str(),
                    "api_key"
                        | "apikey"
                        | "api-key"
                        | "x-api-key"
                        | "secret"
                        | "client_secret"
                        | "password"
                        | "authorization"
                        | "access_token"
                        | "bearer_token"
                ) {
                    return Err(ApiError::bad_request(
                        "SECRET_IN_PARAMS_FORBIDDEN",
                        format!(
                            "Do not place '{key}' in default_params_json; use top-level api_key so it is stored in SecretStore."
                        ),
                    ));
                }
                validate_params_value_no_secret(child)?;
            }
        }
        Value::Array(items) => {
            for item in items {
                validate_params_value_no_secret(item)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn validate_params_json_no_secret(raw: &str) -> ApiResult<()> {
    let parsed: Value = serde_json::from_str(raw)
        .map_err(|e| ApiError::bad_request("INVALID_PARAMS_JSON", e.to_string()))?;
    validate_params_value_no_secret(&parsed)
}

async fn probe_llama_server_url(raw_url: &str) -> (bool, String, String) {
    let parsed = match reqwest::Url::parse(raw_url) {
        Ok(u) if matches!(u.scheme(), "http" | "https") => u,
        _ => {
            return (
                false,
                "invalid_url".to_string(),
                "base_url must be a valid http or https URL".to_string(),
            );
        }
    };

    let client = match reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_millis(800))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            return (
                false,
                "unavailable".to_string(),
                format!("Failed to build HTTP client: {e}"),
            );
        }
    };

    let base = parsed.as_str().trim_end_matches('/');
    let health_url = format!("{base}/health");
    if let Ok(resp) = client.get(&health_url).send().await {
        if resp.status().is_success() {
            return (
                true,
                "running".to_string(),
                "Connected to llama-server (/health)".to_string(),
            );
        }
    }

    let models_url = if base.ends_with("/v1") {
        format!("{base}/models")
    } else {
        format!("{base}/v1/models")
    };
    if let Ok(resp) = client.get(&models_url).send().await {
        if resp.status().is_success() {
            return (
                true,
                "running".to_string(),
                "Connected to llama-server (/v1/models)".to_string(),
            );
        }
    }

    (
        false,
        "unreachable".to_string(),
        "Local llama-server endpoint unreachable".to_string(),
    )
}

pub async fn list_ai_providers(
    State(state): State<AppState>,
) -> ApiResult<Json<AiProvidersListResponse>> {
    let discovered = discover_providers(
        state.secrets.as_ref(),
        state.custom_dory_llama_bin.as_deref(),
    )
    .await;
    let configs = state
        .repo
        .list_ai_provider_configs()
        .await?
        .into_iter()
        .map(|row| mask_config(&state, row))
        .collect();

    Ok(Json(AiProvidersListResponse {
        discovered,
        configs,
    }))
}

pub async fn upsert_ai_provider(
    State(state): State<AppState>,
    AppPath(id): AppPath<String>,
    AppJson(req): AppJson<UpsertAiProviderRequest>,
) -> ApiResult<Json<AiProviderConfigView>> {
    validate_provider_id(&id)?;

    let existing = state
        .repo
        .list_ai_provider_configs()
        .await?
        .into_iter()
        .find(|c| c.id == id);

    let provider_type = req
        .provider_type
        .or_else(|| existing.as_ref().map(|e| e.provider_type))
        .unwrap_or_else(|| infer_provider_type(&id));

    let display_name = req
        .display_name
        .or_else(|| existing.as_ref().map(|e| e.display_name.clone()))
        .unwrap_or_else(|| id.clone());

    let default_params_json = match req.default_params_json {
        Some(raw) => {
            validate_params_json_no_secret(&raw)?;
            raw
        }
        None => existing
            .as_ref()
            .map(|e| e.default_params_json.clone())
            .unwrap_or_else(|| "{}".to_string()),
    };

    let existing_secret_ref = existing
        .as_ref()
        .and_then(|e| e.secret_ref.clone())
        .filter(|s| !s.trim().is_empty());

    enum SecretOp {
        None,
        Set { target_ref: String, value: String },
        Delete { target_ref: String },
    }

    let (next_secret_ref, secret_op) = match req.api_key {
        None => (existing_secret_ref, SecretOp::None),
        Some(raw_key) => {
            let trimmed = raw_key.trim();
            if trimmed.is_empty() {
                let op = match existing_secret_ref {
                    Some(target_ref) => SecretOp::Delete { target_ref },
                    None => SecretOp::None,
                };
                (None, op)
            } else {
                let target_ref = existing_secret_ref
                    .unwrap_or_else(|| default_secret_ref(&id, provider_type));
                (
                    Some(target_ref.clone()),
                    SecretOp::Set {
                        target_ref,
                        value: trimmed.to_string(),
                    },
                )
            }
        }
    };

    // Persist metadata in SQLite first so failed DB writes never mutate SecretStore.
    let next_base_url = resolve_optional_string_update(
        req.base_url,
        existing.as_ref().and_then(|e| e.base_url.as_deref()),
    );
    let next_default_model = resolve_optional_string_update(
        req.default_model,
        existing.as_ref().and_then(|e| e.default_model.as_deref()),
    );
    let saved = state
        .repo
        .upsert_ai_provider_config(&NewAiProviderConfig {
            id: id.clone(),
            provider_type,
            display_name,
            base_url: next_base_url,
            default_model: next_default_model,
            supports_vision: req
                .supports_vision
                .or_else(|| existing.as_ref().map(|e| e.supports_vision))
                .unwrap_or(false),
            default_params_json,
            secret_ref: next_secret_ref,
            enabled: req
                .enabled
                .or_else(|| existing.as_ref().map(|e| e.enabled))
                .unwrap_or(true),
            priority: req
                .priority
                .or_else(|| existing.as_ref().map(|e| e.priority))
                .unwrap_or(100),
        })
        .await?;

    let secret_res = match secret_op {
        SecretOp::None => Ok(()),
        SecretOp::Set { target_ref, value } => state
            .secrets
            .set_secret(&target_ref, &value)
            .map_err(|e| format!("store secret failed: {e}")),
        SecretOp::Delete { target_ref } => state
            .secrets
            .delete_secret(&target_ref)
            .map_err(|e| format!("delete secret failed: {e}")),
    };
    if let Err(err_msg) = secret_res {
        if let Err(rb_err) = restore_ai_provider_config(&state, &id, existing.as_ref()).await {
            return Err(ApiError::internal(format!(
                "{err_msg}; rollback failed: {rb_err}"
            )));
        }
        return Err(ApiError::internal(err_msg));
    }

    Ok(Json(mask_config(&state, saved)))
}

pub async fn test_ai_provider(
    State(state): State<AppState>,
    AppJson(req): AppJson<TestAiProviderRequest>,
) -> ApiResult<Json<TestAiProviderResponse>> {
    let saved = if let Some(pid) = req.provider_id.as_deref() {
        validate_provider_id(pid)?;
        state
            .repo
            .list_ai_provider_configs()
            .await?
            .into_iter()
            .find(|c| c.id == pid)
    } else {
        None
    };

    let provider_type = req
        .provider_type
        .or_else(|| saved.as_ref().map(|c| c.provider_type))
        .or_else(|| req.provider_id.as_deref().map(infer_provider_type))
        .unwrap_or(AiProviderType::Rule);

    let (ok, status, message) = match provider_type {
        AiProviderType::Rule => (
            true,
            "available".to_string(),
            "Deterministic rule coach ready".to_string(),
        ),
        AiProviderType::Anthropic | AiProviderType::OpenAi | AiProviderType::Gemini => {
            let secret_ref = saved
                .as_ref()
                .and_then(|c| c.secret_ref.clone())
                .unwrap_or_else(|| {
                    let fallback_id = req
                        .provider_id
                        .as_deref()
                        .or_else(|| canonical_provider_id(provider_type))
                        .unwrap_or("cloud");
                    default_secret_ref(fallback_id, provider_type)
                });
            match state.secrets.get_secret(&secret_ref) {
                Ok(Some(v)) if !v.trim().is_empty() => (
                    true,
                    "configured".to_string(),
                    "API key present in SecretStore".to_string(),
                ),
                Ok(_) => (
                    false,
                    "key_missing".to_string(),
                    "API key is not configured in SecretStore".to_string(),
                ),
                Err(_) => (
                    false,
                    "unavailable".to_string(),
                    "SecretStore unavailable".to_string(),
                ),
            }
        }
        AiProviderType::Ollama | AiProviderType::LmStudio => {
            let ollama_url = if provider_type == AiProviderType::Ollama {
                req.base_url
                    .as_deref()
                    .or_else(|| saved.as_ref().and_then(|c| c.base_url.as_deref()))
                    .unwrap_or(DEFAULT_OLLAMA_BASE_URL)
            } else {
                DEFAULT_OLLAMA_BASE_URL
            };
            let lm_url = if provider_type == AiProviderType::LmStudio {
                req.base_url
                    .as_deref()
                    .or_else(|| saved.as_ref().and_then(|c| c.base_url.as_deref()))
                    .unwrap_or(DEFAULT_LM_STUDIO_BASE_URL)
            } else {
                DEFAULT_LM_STUDIO_BASE_URL
            };
            let discovered = discover_providers_with_endpoints(
                state.secrets.as_ref(),
                state.custom_dory_llama_bin.as_deref(),
                ollama_url,
                lm_url,
            )
            .await;
            let entry = discovered
                .into_iter()
                .find(|d| d.provider_type == provider_type);
            match entry {
                Some(d) if d.status == "running" => (
                    true,
                    d.status,
                    format!("Connected ({} models)", d.models.len()),
                ),
                Some(d) => (false, d.status, "Local server unreachable".to_string()),
                None => (
                    false,
                    "unreachable".to_string(),
                    "Provider probe failed".to_string(),
                ),
            }
        }
        AiProviderType::LocalGguf | AiProviderType::ManagedLlama => {
            let req_url = req
                .base_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let saved_url = saved
                .as_ref()
                .and_then(|c| c.base_url.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let configured_url = req_url.or(saved_url);

            if let Some(raw_url) = configured_url {
                probe_llama_server_url(raw_url).await
            } else {
                let saved_bin = saved
                    .as_ref()
                    .and_then(|c| serde_json::from_str::<Value>(&c.default_params_json).ok())
                    .and_then(|v| {
                        v.get("custom_llama_bin")
                            .or_else(|| v.get("custom_dory_llama_bin"))
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(std::path::PathBuf::from)
                    });
                match (saved_bin.as_deref(), state.custom_dory_llama_bin.as_deref()) {
                    (Some(path), _) => match crate::jobs::validate_config_llama_bin(&state.data_dir, path) {
                        Ok(_) => (
                            true,
                            "configured".to_string(),
                            "llama-server binary found".to_string(),
                        ),
                        Err(msg) => (false, "binary_invalid".to_string(), msg),
                    },
                    (None, Some(path)) => match crate::jobs::validate_operator_llama_bin(path) {
                        Ok(_) => (
                            true,
                            "configured".to_string(),
                            "llama-server binary found".to_string(),
                        ),
                        Err(msg) => (false, "binary_invalid".to_string(), msg),
                    },
                    (None, None) => {
                        if provider_type == AiProviderType::ManagedLlama
                            && crate::jobs::find_bundled_llama_bin(&state.data_dir).is_some()
                        {
                            (
                                true,
                                "configured".to_string(),
                                "Bundled llama-server binary found".to_string(),
                            )
                        } else {
                            (
                                false,
                                "not_configured".to_string(),
                                "llama-server binary is not configured".to_string(),
                            )
                        }
                    }
                }
            }
        }
        AiProviderType::Cli => {
            let discovered = discover_providers(
                state.secrets.as_ref(),
                state.custom_dory_llama_bin.as_deref(),
            )
            .await;
            evaluate_cli_test(req.provider_id.as_deref(), &discovered)
        }
        AiProviderType::OpenAiCompat => {
            let has_url = req
                .base_url
                .as_deref()
                .or_else(|| saved.as_ref().and_then(|c| c.base_url.as_deref()))
                .is_some_and(|u| !u.trim().is_empty());
            if has_url {
                (
                    true,
                    "configured".to_string(),
                    "OpenAI-compatible endpoint configured".to_string(),
                )
            } else {
                (
                    false,
                    "unconfigured".to_string(),
                    "base_url is required for OpenAI-compatible provider".to_string(),
                )
            }
        }
    };

    let _ = req.model;
    Ok(Json(TestAiProviderResponse {
        ok,
        provider_id: req.provider_id,
        provider_type,
        status,
        message,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_provider_type_distinguishes_gemini_cli_and_cloud_gemini() {
        assert_eq!(infer_provider_type("gemini-cli"), AiProviderType::Cli);
        assert_eq!(infer_provider_type("gemini_cli"), AiProviderType::Cli);
        assert_eq!(infer_provider_type("gemini"), AiProviderType::Gemini);
        assert_eq!(infer_provider_type("claude"), AiProviderType::Cli);
    }

    #[test]
    fn resolve_optional_string_update_clears_on_empty_and_preserves_on_none() {
        assert_eq!(
            resolve_optional_string_update(None, Some("http://127.0.0.1:8080")),
            Some("http://127.0.0.1:8080".to_string())
        );
        assert_eq!(
            resolve_optional_string_update(Some("".to_string()), Some("http://127.0.0.1:8080")),
            None
        );
        assert_eq!(
            resolve_optional_string_update(Some("   ".to_string()), Some("http://127.0.0.1:8080")),
            None
        );
        assert_eq!(
            resolve_optional_string_update(
                Some(" http://127.0.0.1:9090 ".to_string()),
                Some("http://127.0.0.1:8080")
            ),
            Some("http://127.0.0.1:9090".to_string())
        );
    }

    #[test]
    fn evaluate_cli_test_matches_requested_provider_id() {
        let discovered = vec![
            DiscoveredProvider {
                provider_type: AiProviderType::Cli,
                name: "Claude CLI".to_string(),
                status: "installed".to_string(),
                supports_vision: false,
                models: vec!["claude".to_string()],
                experimental: false,
            },
            DiscoveredProvider {
                provider_type: AiProviderType::Cli,
                name: "Codex CLI".to_string(),
                status: "not_installed".to_string(),
                supports_vision: false,
                models: Vec::new(),
                experimental: false,
            },
            DiscoveredProvider {
                provider_type: AiProviderType::Cli,
                name: "Gemini CLI".to_string(),
                status: "not_installed".to_string(),
                supports_vision: false,
                models: Vec::new(),
                experimental: false,
            },
        ];

        let (ok_claude, st_claude, _) = evaluate_cli_test(Some("claude"), &discovered);
        assert!(ok_claude);
        assert_eq!(st_claude, "installed");

        let (ok_codex, st_codex, _) = evaluate_cli_test(Some("codex"), &discovered);
        assert!(!ok_codex);
        assert_eq!(st_codex, "not_installed");

        let (ok_gem, st_gem, _) = evaluate_cli_test(Some("gemini-cli"), &discovered);
        assert!(!ok_gem);
        assert_eq!(st_gem, "not_installed");

        let (ok_gem2, st_gem2, _) = evaluate_cli_test(Some("gemini_cli"), &discovered);
        assert!(!ok_gem2);
        assert_eq!(st_gem2, "not_installed");

        let (ok_unknown, st_unknown, _) = evaluate_cli_test(Some("other-cli"), &discovered);
        assert!(!ok_unknown);
        assert_eq!(st_unknown, "not_installed");

        let (ok_generic, _, _) = evaluate_cli_test(None, &discovered);
        assert!(ok_generic);
    }
}

