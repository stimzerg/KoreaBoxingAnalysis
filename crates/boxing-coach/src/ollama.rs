use std::time::Duration;

use async_trait::async_trait;
use boxing_domain::AiProviderType;
use serde_json::{json, Value};

use crate::llama_server::DEFAULT_LLAMA_CTX_SIZE;
use crate::provider::{
    build_local_http_client, corner_report_json_schema, encode_jpeg_base64, prepare_prompts,
    strip_trailing_slash, truncate_error_body, wrap_thinking_if_present, CoachProvider,
    CornerCoachRequest, DEFAULT_PROVIDER_TIMEOUT,
};
use crate::{CoachError, Result};

pub struct OllamaProvider {
    id: String,
    base_url: String,
    model: String,
    supports_vision: bool,
    num_ctx: Option<u32>,
    client: reqwest::Client,
}

impl OllamaProvider {
    pub fn new(
        id: impl Into<String>,
        base_url: impl Into<String>,
        model: impl Into<String>,
        supports_vision: bool,
    ) -> Result<Self> {
        let client = build_local_http_client(DEFAULT_PROVIDER_TIMEOUT)?;
        Ok(Self {
            id: id.into(),
            base_url: strip_trailing_slash(&base_url.into()).to_string(),
            model: model.into(),
            supports_vision,
            num_ctx: Some(DEFAULT_LLAMA_CTX_SIZE),
            client,
        })
    }

    pub fn with_num_ctx(mut self, num_ctx: u32) -> Self {
        self.num_ctx = Some(num_ctx);
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Result<Self> {
        self.client = build_local_http_client(timeout)?;
        Ok(self)
    }

    pub fn model(&self) -> &str {
        &self.model
    }
}

#[async_trait]
impl CoachProvider for OllamaProvider {
    fn id(&self) -> &str {
        &self.id
    }

    fn provider_type(&self) -> AiProviderType {
        AiProviderType::Ollama
    }

    fn supports_vision(&self) -> bool {
        self.supports_vision
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    async fn generate_corner(&self, req: &CornerCoachRequest, temperature: f32) -> Result<String> {
        let attach_images = self.supports_vision && !req.keyframe_jpegs.is_empty();
        let (system, user) = prepare_prompts(req, attach_images, false);

        let mut user_message = json!({
            "role": "user",
            "content": user,
        });
        if attach_images {
            let images: Vec<String> = req
                .keyframe_jpegs
                .iter()
                .map(|bytes| encode_jpeg_base64(bytes))
                .collect();
            user_message["images"] = json!(images);
        }

        let mut options = json!({
            "temperature": temperature,
        });
        if let Some(ctx) = self.num_ctx {
            options["num_ctx"] = json!(ctx);
        }

        let payload = json!({
            "model": self.model,
            "stream": false,
            "format": corner_report_json_schema(),
            "options": options,
            "messages": [
                { "role": "system", "content": system },
                user_message,
            ],
        });

        let url = format!("{}/api/chat", self.base_url);
        let resp = self
            .client
            .post(url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| CoachError::Provider(format!("ollama request failed: {e}")))?;

        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| CoachError::Provider(format!("ollama response read failed: {e}")))?;
        if !status.is_success() {
            return Err(CoachError::Provider(format!(
                "ollama returned HTTP {status}: {}",
                truncate_error_body(&text)
            )));
        }

        let json: Value = serde_json::from_str(&text)
            .map_err(|e| CoachError::Provider(format!("ollama invalid JSON response: {e}")))?;
        let content = json
            .pointer("/message/content")
            .and_then(Value::as_str)
            .ok_or_else(|| CoachError::Provider("ollama response missing message.content".to_string()))?;
        if content.trim().is_empty() {
            return Err(CoachError::Provider("ollama returned empty message.content".to_string()));
        }

        let thinking = json.pointer("/message/thinking").and_then(Value::as_str);
        Ok(wrap_thinking_if_present(content, thinking))
    }
}
