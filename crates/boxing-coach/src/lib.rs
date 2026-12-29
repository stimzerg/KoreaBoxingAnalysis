pub mod catalog;
pub mod cli;
pub mod cloud;
pub mod discovery;
pub mod llama_server;
pub mod lm_studio;
pub mod ollama;
pub mod orchestrator;
pub mod parser;
pub mod prompt;
pub mod provider;
pub mod rule_coach;

use boxing_domain::Corner;

pub use catalog::{RoleModelCatalog, RoleModelEntry};
pub use cli::{validate_cli_model_name, CliCoachProvider, CliTool};
pub use cloud::CloudApiProvider;
pub use discovery::{
    discover_providers, discover_providers_with_endpoints, recommend_default_local_model,
    DiscoveredProvider, HardwareInfo, DEFAULT_LM_STUDIO_BASE_URL, DEFAULT_OLLAMA_BASE_URL,
    SECRET_REF_ANTHROPIC, SECRET_REF_GEMINI, SECRET_REF_OPENAI,
};
pub use llama_server::{
    build_llama_server_args, validate_dory_loop_count, LlamaServerSpawnConfig,
    ManagedLlamaServerProvider, DEFAULT_LLAMA_CTX_SIZE, DORY_INITIAL_TEMPERATURE, DORY_TOP_P,
};
pub use lm_studio::LmStudioProvider;
pub use ollama::OllamaProvider;
pub use orchestrator::{CoachOrchestrator, OrchestratedReport};
pub use parser::{
    extract_and_validate_corner_report, hangul_ratio, strip_think_blocks, DEFAULT_MIN_HANGUL_RATIO,
};
pub use prompt::{build_corner_prompt, BOXING_GLOSSARY_KO};
pub use provider::{
    corner_report_json_schema, is_loopback_http_url, CoachProvider, CornerCoachRequest,
    DEFAULT_INITIAL_TEMPERATURE, DEFAULT_PROVIDER_TIMEOUT,
};
pub use rule_coach::DeterministicRuleCoach;

#[derive(Debug, thiserror::Error)]
pub enum CoachError {
    #[error("invalid role model catalog: {0}")]
    InvalidCatalog(String),
    #[error("no JSON object found in model output")]
    NoJsonFound,
    #[error("failed to parse coaching report JSON: {0}")]
    JsonParse(#[from] serde_json::Error),
    #[error("corner mismatch: expected {expected:?}, got {actual:?}")]
    CornerMismatch { expected: Corner, actual: Corner },
    #[error("incomplete coaching report: {0}")]
    IncompleteReport(String),
    #[error("invalid report reference: {0}")]
    InvalidReference(String),
    #[error("hangul ratio {ratio:.2} is below minimum {min:.2}")]
    LowHangulRatio { ratio: f32, min: f32 },
    #[error("explicit cloud consent is required before using provider '{0}'")]
    ConsentRequired(String),
    #[error("provider error: {0}")]
    Provider(String),
}

pub type Result<T> = std::result::Result<T, CoachError>;

pub(crate) fn hidden_command(program: impl AsRef<std::ffi::OsStr>) -> tokio::process::Command {
    #[cfg(windows)]
    {
        let mut cmd = tokio::process::Command::new(program);
        cmd.creation_flags(0x0800_0000);
        cmd
    }
    #[cfg(not(windows))]
    {
        tokio::process::Command::new(program)
    }
}
