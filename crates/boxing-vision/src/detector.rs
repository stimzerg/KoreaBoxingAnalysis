use std::collections::VecDeque;

use boxing_domain::DetectedPerson;

use crate::Result;

pub trait PoseDetector: Send {
    fn model_id(&self) -> &str;
    fn detect(&mut self, rgb: &[u8], width: u32, height: u32) -> Result<Vec<DetectedPerson>>;
}

/// Deterministic mock pose detector for unit tests and headless pipeline runs.
pub struct MockPoseDetector {
    id: String,
    frames: VecDeque<Vec<DetectedPerson>>,
}

impl MockPoseDetector {
    pub fn new(id: impl Into<String>, frames: Vec<Vec<DetectedPerson>>) -> Self {
        Self {
            id: id.into(),
            frames: VecDeque::from(frames),
        }
    }
}

impl PoseDetector for MockPoseDetector {
    fn model_id(&self) -> &str {
        &self.id
    }

    fn detect(&mut self, _rgb: &[u8], _width: u32, _height: u32) -> Result<Vec<DetectedPerson>> {
        Ok(self.frames.pop_front().unwrap_or_default())
    }
}
