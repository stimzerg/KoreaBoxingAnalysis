use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use boxing_domain::AiProviderType;
use tokio::process::Command;

use crate::provider::{
    prepare_prompts, truncate_error_body, CoachProvider, CornerCoachRequest,
    DEFAULT_PROVIDER_TIMEOUT,
};
use crate::{CoachError, Result};

/// Rejects CLI model names that could be parsed as flags or contain shell/control characters.
pub fn validate_cli_model_name(model: &str) -> Result<()> {
    if model.trim().is_empty() {
        return Err(CoachError::Provider(
            "CLI model name must not be empty or whitespace".to_string(),
        ));
    }
    if model.starts_with('-') {
        return Err(CoachError::Provider(format!(
            "CLI model name {model:?} must not start with '-'"
        )));
    }
    if model.chars().any(|c| {
        c.is_whitespace()
            || c.is_ascii_control()
            || matches!(
                c,
                '&' | '|'
                    | ';'
                    | '<'
                    | '>'
                    | '`'
                    | '$'
                    | '^'
                    | '%'
                    | '"'
                    | '\''
                    | '!'
                    | '('
                    | ')'
                    | '\r'
                    | '\n'
            )
    }) {
        return Err(CoachError::Provider(format!(
            "CLI model name {model:?} contains disallowed whitespace, control, or shell metacharacters"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliTool {
    Claude,
    Codex,
    Gemini,
}

impl CliTool {
    pub fn binary_name(self) -> &'static str {
        match self {
            CliTool::Claude => "claude",
            CliTool::Codex => "codex",
            CliTool::Gemini => "gemini",
        }
    }
}

pub struct CliCoachProvider {
    id: String,
    tool: CliTool,
    binary_path: PathBuf,
    model: Option<String>,
    cloud_consent_granted: bool,
    timeout: Duration,
}

impl CliCoachProvider {
    pub fn new(
        id: impl Into<String>,
        tool: CliTool,
        binary_path: Option<PathBuf>,
        model: Option<String>,
        cloud_consent_granted: bool,
    ) -> Self {
        Self {
            id: id.into(),
            tool,
            binary_path: binary_path.unwrap_or_else(|| PathBuf::from(tool.binary_name())),
            model,
            cloud_consent_granted,
            timeout: DEFAULT_PROVIDER_TIMEOUT,
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn build_cli_args(&self) -> Vec<String> {
        let mut args = Vec::new();
        match self.tool {
            CliTool::Claude => {
                args.push("-p".to_string());
                args.push("--output-format".to_string());
                args.push("text".to_string());
                if let Some(model) = &self.model {
                    args.push("--model".to_string());
                    args.push(model.clone());
                }
            }
            CliTool::Codex => {
                args.push("exec".to_string());
                args.push("--skip-git-repo-check".to_string());
                if let Some(model) = &self.model {
                    args.push("-m".to_string());
                    args.push(model.clone());
                }
                args.push("-".to_string());
            }
            CliTool::Gemini => {
                if let Some(model) = &self.model {
                    args.push("-m".to_string());
                    args.push(model.clone());
                }
                args.push("-p".to_string());
                args.push(String::new());
                args.push("--output-format".to_string());
                args.push("text".to_string());
            }
        }
        args
    }
}

#[async_trait]
impl CoachProvider for CliCoachProvider {
    fn id(&self) -> &str {
        &self.id
    }

    fn provider_type(&self) -> AiProviderType {
        AiProviderType::Cli
    }

    fn supports_vision(&self) -> bool {
        false
    }

    fn model_name(&self) -> &str {
        self.model
            .as_deref()
            .unwrap_or_else(|| self.tool.binary_name())
    }

    async fn generate_corner(&self, req: &CornerCoachRequest, _temperature: f32) -> Result<String> {
        if !self.cloud_consent_granted {
            return Err(CoachError::ConsentRequired(self.id.clone()));
        }
        if let Some(model) = self.model.as_deref() {
            validate_cli_model_name(model)?;
        }

        // Phase 1 official CLI path is strictly text-only JSON telemetry.
        // Pipe the multiline prompt via stdin so Windows `.cmd` shims (CVE-2024-24576)
        // and 32KB argv limits never reject the invocation.
        let (system, user) = prepare_prompts(req, false, false);
        let combined_prompt = format!("{system}\n\n{user}");
        let args = self.build_cli_args();

        let mut child = Command::new(&self.binary_path)
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| {
                CoachError::Provider(format!(
                    "failed to invoke CLI '{}': {e}",
                    self.binary_path.display()
                ))
            })?;

        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let output_fut = async {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};

            let write_fut = async move {
                if let Some(mut stdin) = stdin {
                    match stdin.write_all(combined_prompt.as_bytes()).await {
                        Ok(()) => {}
                        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {}
                        Err(e) => return Err(e),
                    }
                    match stdin.shutdown().await {
                        Ok(()) => {}
                        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {}
                        Err(e) => return Err(e),
                    }
                    drop(stdin);
                }
                Ok::<(), std::io::Error>(())
            };

            let stdout_fut = async move {
                let mut buf = Vec::new();
                if let Some(mut stdout) = stdout {
                    stdout.read_to_end(&mut buf).await?;
                }
                Ok::<Vec<u8>, std::io::Error>(buf)
            };

            let stderr_fut = async move {
                let mut buf = Vec::new();
                if let Some(mut stderr) = stderr {
                    stderr.read_to_end(&mut buf).await?;
                }
                Ok::<Vec<u8>, std::io::Error>(buf)
            };

            let ((), stdout_buf, stderr_buf) =
                tokio::try_join!(write_fut, stdout_fut, stderr_fut)?;
            let status = child.wait().await?;
            Ok::<_, std::io::Error>((status, stdout_buf, stderr_buf))
        };

        let (status, stdout_buf, stderr_buf) = tokio::time::timeout(self.timeout, output_fut)
            .await
            .map_err(|_| {
                CoachError::Provider(format!(
                    "CLI '{}' timed out after {}s",
                    self.tool.binary_name(),
                    self.timeout.as_secs()
                ))
            })?
            .map_err(|e| {
                CoachError::Provider(format!(
                    "failed while running CLI '{}': {e}",
                    self.binary_path.display()
                ))
            })?;

        if !status.success() {
            let stderr = String::from_utf8_lossy(&stderr_buf);
            return Err(CoachError::Provider(format!(
                "CLI '{}' exited with {}: {}",
                self.tool.binary_name(),
                status,
                truncate_error_body(stderr.trim())
            )));
        }

        let stdout = String::from_utf8_lossy(&stdout_buf).to_string();
        if stdout.trim().is_empty() {
            return Err(CoachError::Provider(format!(
                "CLI '{}' returned empty stdout",
                self.tool.binary_name()
            )));
        }
        Ok(stdout)
    }
}
