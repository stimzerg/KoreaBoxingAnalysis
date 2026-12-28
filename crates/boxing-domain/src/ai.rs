use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum JobStage {
    Queued,
    ExtractingAudio,
    DetectingRounds,
    TrackingPose,
    ComputingMetrics,
    ExtractingKeyframes,
    GeneratingCoach,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AiProviderType {
    Ollama,
    ManagedLlama,
    LmStudio,
    LocalGguf,
    Cli,
    Anthropic,
    OpenAi,
    Gemini,
    OpenAiCompat,
    Rule,
}
