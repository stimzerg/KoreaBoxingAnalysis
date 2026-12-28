use std::env;
use std::path::{Path, PathBuf};
use std::time::Duration;

use boxing_domain::AiProviderType;
use boxing_storage::SecretStore;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::provider::{build_local_http_client, strip_trailing_slash};

pub const DEFAULT_OLLAMA_BASE_URL: &str = "http://127.0.0.1:11434";
pub const DEFAULT_LM_STUDIO_BASE_URL: &str = "http://127.0.0.1:1234";
pub const SECRET_REF_ANTHROPIC: &str = "anthropic";
pub const SECRET_REF_OPENAI: &str = "openai";
pub const SECRET_REF_GEMINI: &str = "gemini";

const DISCOVERY_PROBE_TIMEOUT: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub total_ram_gb: f32,
    pub gpu_name: Option<String>,
    pub vram_gb: Option<f32>,
}

pub fn recommend_default_local_model(hw: &HardwareInfo) -> &'static str {
    if hw.vram_gb.unwrap_or(0.0) >= 12.0 && hw.total_ram_gb >= 16.0 {
        "gemma4:12b"
    } else {
        "gemma4:e4b"
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredProvider {
    pub provider_type: AiProviderType,
    pub name: String,
    pub status: String,
    pub supports_vision: bool,
    pub models: Vec<String>,
    pub experimental: bool,
}

fn model_supports_vision(model_name: &str) -> bool {
    let lower = model_name.to_ascii_lowercase();
    [
        "gemma4",
        "gemma-4",
        "qwen3.5",
        "qwen-3.5",
        "qwen3-vl",
        "qwen2.5-vl",
        "qwen2-vl",
        "llava",
        "minicpm-v",
        "llama3.2-vision",
        "vision",
        "-vl",
    ]
    .iter()
    .any(|hint| lower.contains(hint))
}

async fn probe_ollama(client: &reqwest::Client, base_url: &str) -> DiscoveredProvider {
    let url = format!("{}/api/tags", strip_trailing_slash(base_url));
    let mut models = Vec::new();
    let status = match client.get(url).send().await {
        Ok(resp) if resp.status().is_success() => match resp.json::<Value>().await {
            Ok(json) => match json.get("models").and_then(Value::as_array) {
                Some(arr) => {
                    for entry in arr {
                        if let Some(name) = entry.get("name").and_then(Value::as_str) {
                            if !name.trim().is_empty() {
                                models.push(name.to_string());
                            }
                        }
                    }
                    "running"
                }
                None => "unreachable",
            },
            Err(_) => "unreachable",
        },
        _ => "unreachable",
    };

    let supports_vision = if models.is_empty() {
        true
    } else {
        models.iter().any(|m| model_supports_vision(m))
    };

    DiscoveredProvider {
        provider_type: AiProviderType::Ollama,
        name: "Ollama".to_string(),
        status: status.to_string(),
        supports_vision,
        models,
        experimental: false,
    }
}

async fn probe_lm_studio(client: &reqwest::Client, base_url: &str) -> DiscoveredProvider {
    let base = strip_trailing_slash(base_url);
    let url = if base.ends_with("/v1") {
        format!("{base}/models")
    } else {
        format!("{base}/v1/models")
    };

    let mut models = Vec::new();
    let status = match client.get(url).send().await {
        Ok(resp) if resp.status().is_success() => match resp.json::<Value>().await {
            Ok(json) => match json.get("data").and_then(Value::as_array) {
                Some(arr) => {
                    for entry in arr {
                        if let Some(id) = entry.get("id").and_then(Value::as_str) {
                            if !id.trim().is_empty() {
                                models.push(id.to_string());
                            }
                        }
                    }
                    "running"
                }
                None => "unreachable",
            },
            Err(_) => "unreachable",
        },
        _ => "unreachable",
    };

    let supports_vision = models.iter().any(|m| model_supports_vision(m));

    DiscoveredProvider {
        provider_type: AiProviderType::LmStudio,
        name: "LM Studio".to_string(),
        status: status.to_string(),
        supports_vision,
        models,
        experimental: false,
    }
}

fn is_executable_file(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.is_file()
            && path
                .metadata()
                .map(|m| m.permissions().mode() & 0o111 != 0)
                .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        path.is_file()
    }
}

fn find_cli_on_path(binary_name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    #[cfg(windows)]
    let extensions: Vec<String> = env::var("PATHEXT")
        .unwrap_or_else(|_| ".EXE;.CMD;.BAT;.COM".to_string())
        .split(';')
        .filter(|ext| !ext.is_empty())
        .map(|ext| ext.to_string())
        .collect();

    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(binary_name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            for ext in &extensions {
                let with_ext = dir.join(format!("{binary_name}{ext}"));
                if is_executable_file(&with_ext) {
                    return Some(with_ext);
                }
            }
        }
    }
    None
}

fn discover_dory_experimental(custom_dory_llama_bin: Option<&Path>) -> DiscoveredProvider {
    let (status, models) = match custom_dory_llama_bin {
        Some(path) if path.is_file() => ("configured", vec!["dory2.0-4b".to_string()]),
        Some(_) => ("binary_missing", Vec::new()),
        None => ("not_configured", Vec::new()),
    };

    DiscoveredProvider {
        provider_type: AiProviderType::LocalGguf,
        name: "NVIDIA Dory2.0 4B (실험/텍스트 전용)".to_string(),
        status: status.to_string(),
        supports_vision: false,
        models,
        experimental: true,
    }
}

fn discover_secret_provider(
    secret_store: &dyn SecretStore,
    provider_type: AiProviderType,
    name: &str,
    secret_ref: &str,
) -> DiscoveredProvider {
    let status = match secret_store.get_secret(secret_ref) {
        Ok(Some(val)) if !val.trim().is_empty() => "configured",
        Ok(_) => "key_missing",
        Err(_) => "unavailable",
    };

    DiscoveredProvider {
        provider_type,
        name: name.to_string(),
        status: status.to_string(),
        supports_vision: true,
        models: Vec::new(),
        experimental: false,
    }
}

pub async fn discover_providers_with_endpoints(
    secret_store: &dyn SecretStore,
    custom_dory_llama_bin: Option<&Path>,
    ollama_base_url: &str,
    lm_studio_base_url: &str,
) -> Vec<DiscoveredProvider> {
    let client = build_local_http_client(DISCOVERY_PROBE_TIMEOUT).ok();
    let (ollama, lm_studio) = match client.as_ref() {
        Some(c) => {
            tokio::join!(
                probe_ollama(c, ollama_base_url),
                probe_lm_studio(c, lm_studio_base_url)
            )
        }
        None => (
            DiscoveredProvider {
                provider_type: AiProviderType::Ollama,
                name: "Ollama".to_string(),
                status: "unreachable".to_string(),
                supports_vision: true,
                models: Vec::new(),
                experimental: false,
            },
            DiscoveredProvider {
                provider_type: AiProviderType::LmStudio,
                name: "LM Studio".to_string(),
                status: "unreachable".to_string(),
                supports_vision: false,
                models: Vec::new(),
                experimental: false,
            },
        ),
    };

    let mut providers = vec![
        ollama,
        lm_studio,
        discover_dory_experimental(custom_dory_llama_bin),
    ];

    for (bin, label) in [
        ("claude", "Claude CLI"),
        ("codex", "Codex CLI"),
        ("gemini", "Gemini CLI"),
    ] {
        let installed = find_cli_on_path(bin).is_some();
        providers.push(DiscoveredProvider {
            provider_type: AiProviderType::Cli,
            name: label.to_string(),
            status: if installed { "installed" } else { "not_installed" }.to_string(),
            supports_vision: false,
            models: if installed {
                vec![bin.to_string()]
            } else {
                Vec::new()
            },
            experimental: false,
        });
    }

    providers.push(discover_secret_provider(
        secret_store,
        AiProviderType::Anthropic,
        "Anthropic API",
        SECRET_REF_ANTHROPIC,
    ));
    providers.push(discover_secret_provider(
        secret_store,
        AiProviderType::OpenAi,
        "OpenAI API",
        SECRET_REF_OPENAI,
    ));
    providers.push(discover_secret_provider(
        secret_store,
        AiProviderType::Gemini,
        "Gemini API",
        SECRET_REF_GEMINI,
    ));

    providers.push(DiscoveredProvider {
        provider_type: AiProviderType::Rule,
        name: "내장 룰 코치".to_string(),
        status: "available".to_string(),
        supports_vision: false,
        models: vec!["deterministic-rule-v1".to_string()],
        experimental: false,
    });

    providers
}

pub async fn discover_providers(
    secret_store: &dyn SecretStore,
    custom_dory_llama_bin: Option<&Path>,
) -> Vec<DiscoveredProvider> {
    discover_providers_with_endpoints(
        secret_store,
        custom_dory_llama_bin,
        DEFAULT_OLLAMA_BASE_URL,
        DEFAULT_LM_STUDIO_BASE_URL,
    )
    .await
}
