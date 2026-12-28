use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::session::Corner;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConfidenceLevel {
    High,
    Medium,
    Low,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub enum PunchType {
    Jab,
    Cross,
    Hook,
    Uppercut,
    Body,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoundMetrics {
    pub round_id: String,
    pub corner: Corner,
    pub punch_total: u32,
    pub punches_per_min: f32,
    pub punch_breakdown: BTreeMap<PunchType, u32>,
    pub wrist_speed_avg_mps: f32,
    pub wrist_speed_max_mps: f32,
    pub speed_unit: String,
    pub distance_moved_m: f32,
    pub center_control_pct: f32,
    pub range_dist_pct: [f32; 3],
    pub guard_keep_pct: f32,
    pub guard_drop_count: u32,
    pub recoil_avg_ms: f32,
    pub slip_weave_count: u32,
    pub near_exchange_rate: f32,
    pub fatigue_delta_pct: Option<f32>,
    pub offense_score: f32,
    pub defense_score: f32,
    pub total_score: f32,
    pub score_breakdown: serde_json::Value,
    pub confidence: ConfidenceLevel,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyEvent {
    pub id: String,
    pub round_id: String,
    pub corner: Corner,
    pub event_type: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub peak_ms: u64,
    pub metric_value: f32,
    pub severity: String,
    pub summary_hint: String,
    pub keyframe_path: Option<String>,
}
