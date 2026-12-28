use axum::extract::{Path as AxumPath, State};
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

use crate::{ApiError, ApiResult, AppState};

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
        "cli" | "claude" | "codex" => AiProviderType::Cli,
        "rule" => AiProviderType::Rule,
        _ => AiProviderType::OpenAiCompat,
    }
}

fn default_secret_ref(id: &str, provider_type: AiProviderType) -> String {
    match provider_type {
        AiProviderType::Anthropic => SECRET_REF_ANTHROPIC.to_string(),
        AiProviderType::OpenAi => SECRET_REF_OPENAI.to_string(),
        AiProviderType::Gemini => SECRET_REF_GEMINI.to_string(),
        _ => format!("provider:{id}"),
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
    AxumPath(id): AxumPath<String>,
    Json(req): Json<UpsertAiProviderRequest>,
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

    let mut secret_ref = existing.as_ref().and_then(|e| e.secret_ref.clone());
    if let Some(raw_key) = req.api_key {
        let trimmed = raw_key.trim();
        if trimmed.is_empty() {
            if let Some(existing_ref) = secret_ref.take() {
                state
                    .secrets
                    .delete_secret(&existing_ref)
                    .map_err(|e| ApiError::internal(format!("delete secret failed: {e}")))?;
            }
        } else {
            let target_ref =
                secret_ref.unwrap_or_else(|| default_secret_ref(&id, provider_type));
            state
                .secrets
                .set_secret(&target_ref, trimmed)
                .map_err(|e| ApiError::internal(format!("store secret failed: {e}")))?;
            secret_ref = Some(target_ref);
        }
    }

    let saved = state
        .repo
        .upsert_ai_provider_config(&NewAiProviderConfig {
            id,
            provider_type,
            display_name,
            base_url: req
                .base_url
                .or_else(|| existing.as_ref().and_then(|e| e.base_url.clone())),
            default_model: req
                .default_model
                .or_else(|| existing.as_ref().and_then(|e| e.default_model.clone())),
            supports_vision: req
                .supports_vision
                .or_else(|| existing.as_ref().map(|e| e.supports_vision))
                .unwrap_or(false),
            default_params_json,
            secret_ref,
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

    Ok(Json(mask_config(&state, saved)))
}

pub async fn test_ai_provider(
    State(state): State<AppState>,
    Json(req): Json<TestAiProviderRequest>,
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
                    default_secret_ref(
                        req.provider_id.as_deref().unwrap_or("cloud"),
                        provider_type,
                    )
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
            match state.custom_dory_llama_bin.as_deref() {
                Some(path) if path.is_file() => (
                    true,
                    "configured".to_string(),
                    "llama-server binary found".to_string(),
                ),
                Some(_) => (
                    false,
                    "binary_missing".to_string(),
                    "Configured llama-server binary does not exist".to_string(),
                ),
                None => (
                    false,
                    "not_configured".to_string(),
                    "llama-server binary is not configured".to_string(),
                ),
            }
        }
        AiProviderType::Cli => {
            let discovered = discover_providers(
                state.secrets.as_ref(),
                state.custom_dory_llama_bin.as_deref(),
            )
            .await;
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
