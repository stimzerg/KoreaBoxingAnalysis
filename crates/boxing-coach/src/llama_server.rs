use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use boxing_domain::AiProviderType;
use serde_json::{json, Value};
use tokio::process::{Child, Command};

use crate::provider::{
    build_local_http_client, build_openai_chat_body, extract_openai_chat_content,
    openai_chat_url, strip_trailing_slash, truncate_error_body, CoachProvider, CornerCoachRequest,
    DEFAULT_INITIAL_TEMPERATURE, DEFAULT_PROVIDER_TIMEOUT,
};
use crate::{CoachError, Result};

pub const DEFAULT_LLAMA_CTX_SIZE: u32 = 16384;
pub const DORY_INITIAL_TEMPERATURE: f32 = 1.0;
pub const DORY_TOP_P: f32 = 0.95;

const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(250);
const HEALTH_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone)]
pub struct LlamaServerSpawnConfig {
    pub llama_bin: PathBuf,
    pub model_path: PathBuf,
    pub mmproj_path: Option<PathBuf>,
    pub host: String,
    pub port: u16,
    pub ctx_size: u32,
    pub dory_loop_count: Option<u8>,
}

pub fn validate_dory_loop_count(loop_count: u8) -> Result<()> {
    if matches!(loop_count, 1 | 2 | 4) {
        Ok(())
    } else {
        Err(CoachError::Provider(format!(
            "invalid Dory2.0 loop_count {loop_count}; expected 1, 2, or 4"
        )))
    }
}

pub fn build_llama_server_args(config: &LlamaServerSpawnConfig) -> Result<Vec<String>> {
    if let Some(loop_count) = config.dory_loop_count {
        validate_dory_loop_count(loop_count)?;
    }

    let ctx_size = if config.ctx_size == 0 {
        DEFAULT_LLAMA_CTX_SIZE
    } else {
        config.ctx_size
    };

    let mut args = vec![
        "-m".to_string(),
        config.model_path.to_string_lossy().into_owned(),
        "--host".to_string(),
        config.host.clone(),
        "--port".to_string(),
        config.port.to_string(),
        "--ctx-size".to_string(),
        ctx_size.to_string(),
    ];

    if config.dory_loop_count.is_none() {
        if let Some(mmproj) = &config.mmproj_path {
            args.push("--mmproj".to_string());
            args.push(mmproj.to_string_lossy().into_owned());
        }
    } else if let Some(loop_count) = config.dory_loop_count {
        args.push("--loop-count".to_string());
        args.push(loop_count.to_string());
    }

    Ok(args)
}

struct ManagedChild {
    child: Mutex<Option<Child>>,
}

impl ManagedChild {
    fn new(child: Child) -> Self {
        Self {
            child: Mutex::new(Some(child)),
        }
    }

    fn kill(&self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.start_kill();
            }
        }
    }

    fn try_exit_status(&self) -> Option<String> {
        let mut guard = self.child.lock().ok()?;
        let child = guard.as_mut()?;
        match child.try_wait() {
            Ok(Some(status)) => Some(status.to_string()),
            _ => None,
        }
    }
}

impl Drop for ManagedChild {
    fn drop(&mut self) {
        self.kill();
    }
}

pub struct ManagedLlamaServerProvider {
    id: String,
    base_url: String,
    model: String,
    supports_vision: bool,
    loop_count: Option<u8>,
    client: reqwest::Client,
    managed_child: Option<Arc<ManagedChild>>,
}

impl ManagedLlamaServerProvider {
    pub fn from_base_url(
        id: impl Into<String>,
        base_url: impl Into<String>,
        model: impl Into<String>,
        supports_vision: bool,
        loop_count: Option<u8>,
    ) -> Result<Self> {
        if let Some(lc) = loop_count {
            validate_dory_loop_count(lc)?;
        }
        let client = build_local_http_client(DEFAULT_PROVIDER_TIMEOUT)?;
        let effective_vision = supports_vision && loop_count.is_none();

        Ok(Self {
            id: id.into(),
            base_url: strip_trailing_slash(&base_url.into()).to_string(),
            model: model.into(),
            supports_vision: effective_vision,
            loop_count,
            client,
            managed_child: None,
        })
    }

    pub async fn spawn(
        id: impl Into<String>,
        model: impl Into<String>,
        config: LlamaServerSpawnConfig,
    ) -> Result<Self> {
        let args = build_llama_server_args(&config)?;
        let supports_vision = config.mmproj_path.is_some() && config.dory_loop_count.is_none();

        let child = Command::new(&config.llama_bin)
            .args(&args)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| {
                CoachError::Provider(format!(
                    "failed to spawn llama-server '{}': {e}",
                    config.llama_bin.display()
                ))
            })?;

        let managed = Arc::new(ManagedChild::new(child));
        let connect_host = if config.host == "0.0.0.0" || config.host == "::" {
            "127.0.0.1"
        } else {
            config.host.as_str()
        };
        let base_url = format!("http://{connect_host}:{}", config.port);
        let health_client = build_local_http_client(Duration::from_millis(500))?;
        let health_url = format!("{base_url}/health");
        let deadline = Instant::now() + HEALTH_WAIT_TIMEOUT;

        loop {
            if let Some(status) = managed.try_exit_status() {
                return Err(CoachError::Provider(format!(
                    "llama-server exited before becoming ready (status: {status})"
                )));
            }
            if let Ok(resp) = health_client.get(&health_url).send().await {
                if resp.status().is_success() {
                    break;
                }
            }
            if Instant::now() >= deadline {
                managed.kill();
                return Err(CoachError::Provider(
                    "timed out waiting for llama-server /health".to_string(),
                ));
            }
            tokio::time::sleep(HEALTH_POLL_INTERVAL).await;
        }

        let mut provider = Self::from_base_url(
            id,
            base_url,
            model,
            supports_vision,
            config.dory_loop_count,
        )?;
        provider.managed_child = Some(managed);
        Ok(provider)
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Result<Self> {
        self.client = build_local_http_client(timeout)?;
        Ok(self)
    }

    pub fn shutdown(&self) {
        if let Some(managed) = &self.managed_child {
            managed.kill();
        }
    }

    pub fn loop_count(&self) -> Option<u8> {
        self.loop_count
    }
}

#[async_trait]
impl CoachProvider for ManagedLlamaServerProvider {
    fn id(&self) -> &str {
        &self.id
    }

    fn provider_type(&self) -> AiProviderType {
        if self.loop_count.is_some() {
            AiProviderType::LocalGguf
        } else {
            AiProviderType::ManagedLlama
        }
    }

    fn supports_vision(&self) -> bool {
        self.supports_vision
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn preferred_initial_temperature(&self) -> f32 {
        if self.loop_count.is_some() {
            DORY_INITIAL_TEMPERATURE
        } else {
            DEFAULT_INITIAL_TEMPERATURE
        }
    }

    async fn generate_corner(&self, req: &CornerCoachRequest, temperature: f32) -> Result<String> {
        let dory_mode = self.loop_count.is_some();
        let mut body = build_openai_chat_body(
            &self.model,
            req,
            self.supports_vision,
            dory_mode,
            temperature,
        );

        if let Some(loop_count) = self.loop_count {
            body["loop_count"] = json!(loop_count);
            if temperature >= 0.9 {
                body["top_p"] = json!(DORY_TOP_P);
            }
        }

        let url = openai_chat_url(&self.base_url);
        let resp = self
            .client
            .post(url)
            .json(&body)
            .send()
            .await
            .map_err(|e| CoachError::Provider(format!("llama-server request failed: {e}")))?;

        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| CoachError::Provider(format!("llama-server response read failed: {e}")))?;
        if !status.is_success() {
            return Err(CoachError::Provider(format!(
                "llama-server returned HTTP {status}: {}",
                truncate_error_body(&text)
            )));
        }

        let json: Value = serde_json::from_str(&text)
            .map_err(|e| CoachError::Provider(format!("llama-server invalid JSON response: {e}")))?;
        extract_openai_chat_content(&json, "llama-server")
    }
}
