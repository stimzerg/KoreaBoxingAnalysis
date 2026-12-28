use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use boxing_domain::AiProviderType;
use boxing_storage::SecretStore;
use serde_json::{json, Value};

use crate::provider::{
    build_http_client, build_openai_chat_body, encode_jpeg_base64, openai_chat_url,
    post_openai_chat_with_schema_fallback, prepare_prompts, strip_trailing_slash,
    truncate_error_body, wrap_thinking_if_present, CoachProvider, CornerCoachRequest,
    DEFAULT_PROVIDER_TIMEOUT,
};
use crate::{CoachError, Result};

const DEFAULT_ANTHROPIC_BASE_URL: &str = "https://api.anthropic.com";
const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com";
const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com";
const ANTHROPIC_API_VERSION: &str = "2023-06-01";
const CLOUD_MAX_TOKENS: u32 = 4096;

fn validate_gemini_model_id(model_id: &str) -> Result<()> {
    if model_id.is_empty() || model_id == "." || model_id == ".." {
        return Err(CoachError::Provider(format!(
            "invalid gemini model_id {model_id:?}"
        )));
    }
    if !model_id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err(CoachError::Provider(format!(
            "gemini model_id {model_id:?} contains disallowed characters"
        )));
    }
    Ok(())
}

pub struct CloudApiProvider {
    id: String,
    provider_type: AiProviderType,
    base_url: String,
    model: String,
    secret_ref: String,
    secret_store: Arc<dyn SecretStore>,
    supports_vision: bool,
    cloud_consent_granted: bool,
    client: reqwest::Client,
}

impl CloudApiProvider {
    pub fn new(
        id: impl Into<String>,
        provider_type: AiProviderType,
        base_url: Option<String>,
        model: impl Into<String>,
        secret_ref: impl Into<String>,
        secret_store: Arc<dyn SecretStore>,
        cloud_consent_granted: bool,
    ) -> Result<Self> {
        let resolved_base_url = match provider_type {
            AiProviderType::Anthropic => {
                base_url.unwrap_or_else(|| DEFAULT_ANTHROPIC_BASE_URL.to_string())
            }
            AiProviderType::OpenAi => {
                base_url.unwrap_or_else(|| DEFAULT_OPENAI_BASE_URL.to_string())
            }
            AiProviderType::Gemini => {
                base_url.unwrap_or_else(|| DEFAULT_GEMINI_BASE_URL.to_string())
            }
            AiProviderType::OpenAiCompat => base_url.filter(|u| !u.trim().is_empty()).ok_or_else(
                || CoachError::Provider("OpenAiCompat provider requires a base_url".to_string()),
            )?,
            other => {
                return Err(CoachError::Provider(format!(
                    "unsupported cloud API provider type: {other:?}"
                )));
            }
        };

        let client = build_http_client(DEFAULT_PROVIDER_TIMEOUT)?;
        Ok(Self {
            id: id.into(),
            provider_type,
            base_url: strip_trailing_slash(&resolved_base_url).to_string(),
            model: model.into(),
            secret_ref: secret_ref.into(),
            secret_store,
            supports_vision: true,
            cloud_consent_granted,
            client,
        })
    }

    pub fn with_vision(mut self, supports_vision: bool) -> Self {
        self.supports_vision = supports_vision;
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Result<Self> {
        self.client = build_http_client(timeout)?;
        Ok(self)
    }

    async fn call_anthropic(
        &self,
        api_key: &str,
        req: &CornerCoachRequest,
        temperature: f32,
    ) -> Result<String> {
        let attach_images = self.supports_vision && !req.keyframe_jpegs.is_empty();
        let (system, user) = prepare_prompts(req, attach_images, false);

        let mut content = Vec::with_capacity(1 + req.keyframe_jpegs.len());
        if attach_images {
            for jpeg in &req.keyframe_jpegs {
                content.push(json!({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": encode_jpeg_base64(jpeg)
                    }
                }));
            }
        }
        content.push(json!({ "type": "text", "text": user }));

        let url = if self.base_url.ends_with("/v1") {
            format!("{}/messages", self.base_url)
        } else {
            format!("{}/v1/messages", self.base_url)
        };
        let body = json!({
            "model": self.model,
            "max_tokens": CLOUD_MAX_TOKENS,
            "temperature": temperature,
            "system": system,
            "messages": [{
                "role": "user",
                "content": content
            }]
        });

        let resp = self
            .client
            .post(url)
            .header("x-api-key", api_key)
            .header("anthropic-version", ANTHROPIC_API_VERSION)
            .json(&body)
            .send()
            .await
            .map_err(|e| CoachError::Provider(format!("anthropic request failed: {e}")))?;

        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| CoachError::Provider(format!("anthropic response read failed: {e}")))?;
        if !status.is_success() {
            return Err(CoachError::Provider(format!(
                "anthropic returned HTTP {status}: {}",
                truncate_error_body(&text)
            )));
        }

        let json: Value = serde_json::from_str(&text)
            .map_err(|e| CoachError::Provider(format!("anthropic invalid JSON response: {e}")))?;
        let blocks = json
            .get("content")
            .and_then(Value::as_array)
            .ok_or_else(|| CoachError::Provider("anthropic response missing content array".to_string()))?;

        let mut text_out = String::new();
        let mut thinking_parts = Vec::new();
        for block in blocks {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(t) = block.get("text").and_then(Value::as_str) {
                        text_out.push_str(t);
                    }
                }
                Some("thinking") => {
                    if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                        if !t.trim().is_empty() {
                            thinking_parts.push(t);
                        }
                    }
                }
                _ => {}
            }
        }
        if text_out.trim().is_empty() {
            return Err(CoachError::Provider("anthropic returned empty text content".to_string()));
        }
        let thinking = if thinking_parts.is_empty() {
            None
        } else {
            Some(thinking_parts.join("\n---\n"))
        };
        Ok(wrap_thinking_if_present(&text_out, thinking.as_deref()))
    }

    async fn call_openai_compat(
        &self,
        api_key: &str,
        req: &CornerCoachRequest,
        temperature: f32,
    ) -> Result<String> {
        let label = match self.provider_type {
            AiProviderType::OpenAi => "openai",
            _ => "openai_compat",
        };
        let url = openai_chat_url(&self.base_url);
        let body = build_openai_chat_body(&self.model, req, self.supports_vision, false, temperature);
        let allow_fallback = self.provider_type == AiProviderType::OpenAiCompat;

        post_openai_chat_with_schema_fallback(
            &self.client,
            &url,
            Some(api_key),
            body,
            label,
            allow_fallback,
        )
        .await
    }

    async fn call_gemini(
        &self,
        api_key: &str,
        req: &CornerCoachRequest,
        temperature: f32,
    ) -> Result<String> {
        let attach_images = self.supports_vision && !req.keyframe_jpegs.is_empty();
        let (system, user) = prepare_prompts(req, attach_images, false);

        let mut parts = Vec::with_capacity(1 + req.keyframe_jpegs.len());
        parts.push(json!({ "text": user }));
        if attach_images {
            for jpeg in &req.keyframe_jpegs {
                parts.push(json!({
                    "inlineData": {
                        "mimeType": "image/jpeg",
                        "data": encode_jpeg_base64(jpeg)
                    }
                }));
            }
        }

        let model_id = self.model.strip_prefix("models/").unwrap_or(&self.model);
        validate_gemini_model_id(model_id)?;
        let url = if self.base_url.ends_with("/v1beta") {
            format!("{}/models/{model_id}:generateContent", self.base_url)
        } else {
            format!("{}/v1beta/models/{model_id}:generateContent", self.base_url)
        };
        let body = json!({
            "systemInstruction": {
                "parts": [{ "text": system }]
            },
            "contents": [{
                "role": "user",
                "parts": parts
            }],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json"
            }
        });

        // Pass the Gemini key via header rather than URL query string to avoid leaking it in logs.
        let resp = self
            .client
            .post(url)
            .header("x-goog-api-key", api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| CoachError::Provider(format!("gemini request failed: {e}")))?;

        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| CoachError::Provider(format!("gemini response read failed: {e}")))?;
        if !status.is_success() {
            return Err(CoachError::Provider(format!(
                "gemini returned HTTP {status}: {}",
                truncate_error_body(&text)
            )));
        }

        let json: Value = serde_json::from_str(&text)
            .map_err(|e| CoachError::Provider(format!("gemini invalid JSON response: {e}")))?;
        let resp_parts = json
            .pointer("/candidates/0/content/parts")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                CoachError::Provider("gemini response missing candidates[0].content.parts".to_string())
            })?;

        let mut text_out = String::new();
        let mut thinking_parts = Vec::new();
        for part in resp_parts {
            let is_thought = part.get("thought").and_then(Value::as_bool).unwrap_or(false);
            if let Some(t) = part.get("text").and_then(Value::as_str) {
                if is_thought {
                    if !t.trim().is_empty() {
                        thinking_parts.push(t);
                    }
                } else {
                    text_out.push_str(t);
                }
            }
        }
        if text_out.trim().is_empty() {
            return Err(CoachError::Provider("gemini returned empty text content".to_string()));
        }
        let thinking = if thinking_parts.is_empty() {
            None
        } else {
            Some(thinking_parts.join("\n---\n"))
        };
        Ok(wrap_thinking_if_present(&text_out, thinking.as_deref()))
    }
}

#[async_trait]
impl CoachProvider for CloudApiProvider {
    fn id(&self) -> &str {
        &self.id
    }

    fn provider_type(&self) -> AiProviderType {
        self.provider_type
    }

    fn supports_vision(&self) -> bool {
        self.supports_vision
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    async fn generate_corner(&self, req: &CornerCoachRequest, temperature: f32) -> Result<String> {
        if !self.cloud_consent_granted {
            return Err(CoachError::ConsentRequired(self.id.clone()));
        }

        let api_key = self
            .secret_store
            .get_secret(&self.secret_ref)
            .map_err(|e| {
                CoachError::Provider(format!(
                    "failed to read secret '{}': {e}",
                    self.secret_ref
                ))
            })?
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| {
                CoachError::Provider(format!(
                    "missing API key for secret_ref '{}'",
                    self.secret_ref
                ))
            })?;

        match self.provider_type {
            AiProviderType::Anthropic => self.call_anthropic(&api_key, req, temperature).await,
            AiProviderType::OpenAi | AiProviderType::OpenAiCompat => {
                self.call_openai_compat(&api_key, req, temperature).await
            }
            AiProviderType::Gemini => self.call_gemini(&api_key, req, temperature).await,
            other => Err(CoachError::Provider(format!(
                "unsupported cloud API provider type: {other:?}"
            ))),
        }
    }
}
