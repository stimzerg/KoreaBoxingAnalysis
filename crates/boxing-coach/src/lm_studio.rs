use std::time::Duration;

use async_trait::async_trait;
use boxing_domain::AiProviderType;

use crate::discovery::DEFAULT_LM_STUDIO_BASE_URL;
use crate::provider::{
    build_local_http_client, build_openai_chat_body, openai_chat_url,
    post_openai_chat_with_schema_fallback, strip_trailing_slash, CoachProvider, CornerCoachRequest,
    DEFAULT_PROVIDER_TIMEOUT,
};
use crate::Result;

pub struct LmStudioProvider {
    id: String,
    base_url: String,
    model: String,
    supports_vision: bool,
    client: reqwest::Client,
}

impl LmStudioProvider {
    pub fn new(
        id: impl Into<String>,
        base_url: impl Into<String>,
        model: impl Into<String>,
        supports_vision: bool,
    ) -> Result<Self> {
        let client = build_local_http_client(DEFAULT_PROVIDER_TIMEOUT)?;
        let raw_url = base_url.into();
        let trimmed_url = strip_trailing_slash(raw_url.trim());
        let resolved_url = if trimmed_url.is_empty() {
            DEFAULT_LM_STUDIO_BASE_URL
        } else {
            trimmed_url
        };
        let raw_model = model.into();
        let trimmed_model = raw_model.trim();
        let resolved_model = if trimmed_model.is_empty() {
            "default"
        } else {
            trimmed_model
        };

        Ok(Self {
            id: id.into(),
            base_url: resolved_url.to_string(),
            model: resolved_model.to_string(),
            supports_vision,
            client,
        })
    }

    pub fn with_vision(mut self, supports_vision: bool) -> Self {
        self.supports_vision = supports_vision;
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Result<Self> {
        self.client = build_local_http_client(timeout)?;
        Ok(self)
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn model(&self) -> &str {
        &self.model
    }
}

#[async_trait]
impl CoachProvider for LmStudioProvider {
    fn id(&self) -> &str {
        &self.id
    }

    fn provider_type(&self) -> AiProviderType {
        AiProviderType::LmStudio
    }

    fn supports_vision(&self) -> bool {
        self.supports_vision
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    async fn generate_corner(&self, req: &CornerCoachRequest, temperature: f32) -> Result<String> {
        let body = build_openai_chat_body(
            &self.model,
            req,
            self.supports_vision,
            false,
            temperature,
        );
        let url = openai_chat_url(&self.base_url);
        post_openai_chat_with_schema_fallback(&self.client, &url, None, body, "lm_studio", true)
            .await
    }
}
