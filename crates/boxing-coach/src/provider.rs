use async_trait::async_trait;
use boxing_domain::{AiProviderType, Corner, KeyEvent, RoundMetrics};
use serde::{Deserialize, Serialize};

use crate::catalog::RoleModelEntry;
use crate::Result;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CornerCoachRequest {
    pub corner: Corner,
    pub display_name: String,
    pub opponent_name: String,
    pub metrics: Vec<RoundMetrics>,
    pub opponent_metrics: Vec<RoundMetrics>,
    pub events: Vec<KeyEvent>,
    pub catalog_candidates: Vec<RoleModelEntry>,
    pub keyframe_jpegs: Vec<Vec<u8>>,
    pub use_english_glossary: bool,
}

#[async_trait]
pub trait CoachProvider: Send + Sync {
    fn id(&self) -> &str;
    fn provider_type(&self) -> AiProviderType;
    fn supports_vision(&self) -> bool;
    async fn generate_corner(&self, req: &CornerCoachRequest, temperature: f32) -> Result<String>;
}
