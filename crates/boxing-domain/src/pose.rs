use serde::{Deserialize, Serialize};

use crate::session::Corner;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub conf: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectedPerson {
    pub corner: Option<Corner>,
    pub track_id: u32,
    pub bbox: [f32; 4],
    pub conf: f32,
    pub kpts: [Keypoint; 17],
    pub smooth_kpts: [Keypoint; 17],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoseFrame {
    pub frame_idx: u32,
    pub pts_ms: u64,
    pub persons: Vec<DetectedPerson>,
}
