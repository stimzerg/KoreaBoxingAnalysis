use serde::{Deserialize, Serialize};

pub const DEFAULT_RED_NAME: &str = "홍프로";
pub const DEFAULT_BLUE_NAME: &str = "청프로";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Corner {
    Red,
    Blue,
}

pub fn normalize_corner_name(input: Option<&str>, corner: Corner) -> String {
    match input.map(str::trim) {
        Some(name) if !name.is_empty() => name.to_string(),
        _ => match corner {
            Corner::Red => DEFAULT_RED_NAME.to_string(),
            Corner::Blue => DEFAULT_BLUE_NAME.to_string(),
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DateSource {
    Metadata,
    Filename,
    Mtime,
    Manual,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point2D {
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RingCalibration {
    pub corners: [Point2D; 4],
    pub width_m: f32,
    pub height_m: f32,
    pub red_post: Point2D,
    pub blue_post: Point2D,
}

impl Default for RingCalibration {
    fn default() -> Self {
        Self {
            corners: [
                Point2D { x: 0.0, y: 0.0 },
                Point2D { x: 1.0, y: 0.0 },
                Point2D { x: 1.0, y: 1.0 },
                Point2D { x: 0.0, y: 1.0 },
            ],
            width_m: 5.5,
            height_m: 5.5,
            red_post: Point2D { x: 0.0, y: 0.0 },
            blue_post: Point2D { x: 1.0, y: 1.0 },
        }
    }
}

impl RingCalibration {
    /// Scales normalized `[0, 1]` coordinates (with `[-0.05, 1.05]` slack) to
    /// pixel coordinates `(width, height)`. Leaves pixel-space calibrations and
    /// zero-sized frames untouched.
    pub fn to_pixel_space(&self, width: u32, height: u32) -> Self {
        if width == 0 || height == 0 {
            return self.clone();
        }
        let is_normalized = |p: &Point2D| {
            p.x.is_finite()
                && p.y.is_finite()
                && (-0.05..=1.05).contains(&p.x)
                && (-0.05..=1.05).contains(&p.y)
        };
        let all_normalized = self.corners.iter().all(is_normalized)
            && is_normalized(&self.red_post)
            && is_normalized(&self.blue_post);
        if !all_normalized {
            return self.clone();
        }
        let w = width as f32;
        let h = height as f32;
        let scale = |p: Point2D| Point2D {
            x: p.x * w,
            y: p.y * h,
        };
        Self {
            corners: self.corners.map(scale),
            width_m: self.width_m,
            height_m: self.height_m,
            red_post: scale(self.red_post),
            blue_post: scale(self.blue_post),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoundSegment {
    pub id: String,
    pub round_number: u32,
    pub label: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub is_partial: bool,
    pub detect_source: String,
    pub confidence: f32,
    pub corner_swapped: bool,
}
