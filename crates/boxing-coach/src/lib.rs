pub mod catalog;
pub mod parser;
pub mod prompt;
pub mod provider;
pub mod rule_coach;

use boxing_domain::Corner;

pub use catalog::{RoleModelCatalog, RoleModelEntry};
pub use parser::{
    extract_and_validate_corner_report, hangul_ratio, strip_think_blocks, DEFAULT_MIN_HANGUL_RATIO,
};
pub use prompt::{build_corner_prompt, BOXING_GLOSSARY_KO};
pub use provider::{CoachProvider, CornerCoachRequest};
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
    #[error("provider error: {0}")]
    Provider(String),
}

pub type Result<T> = std::result::Result<T, CoachError>;
