pub mod corner;
pub mod detector;
pub mod filter;
pub mod reid;
pub mod rtmpose_ort;
pub mod tracker;
pub mod yolo_ort;

pub use corner::{
    assign_corners_and_backpropagate, assign_corners_uncalibrated,
    assign_corners_with_appearance, swap_corners_in_frames,
};
pub use detector::{MockPoseDetector, PoseDetector};
pub use filter::{ankle_midpoint, filter_inside_ring, point_in_polygon};
pub use reid::{appearance_distance, extract_appearance_embed, AppearanceEmbed};
pub use rtmpose_ort::{
    assemble_top_down_detections, compute_bbox_center_scale, crop_resize_rgb_imagenet_nchw,
    decode_simcc_keypoints, letterbox_top_left_rgb_nchw, parse_rtmdet_person_output,
    parse_yolox_person_output, PersonBbox, PersonDetectorPreprocess,
};
pub use tracker::FighterTracker;
pub use yolo_ort::{parse_yolo11_output_with_nms, parse_yolo26_output};

#[cfg(feature = "onnx-dynamic")]
pub(crate) mod ort_env {
    use std::path::Path;
    use std::sync::{Mutex, OnceLock};

    use ort::environment::Environment;

    use crate::{Result, VisionError};

    static SHARED_ENV: OnceLock<Mutex<Option<Environment>>> = OnceLock::new();

    fn shared_slot() -> &'static Mutex<Option<Environment>> {
        SHARED_ENV.get_or_init(|| Mutex::new(None))
    }

    pub(crate) fn get_or_init_default() -> Result<Environment> {
        let mut guard = shared_slot().lock().unwrap_or_else(|p| p.into_inner());
        if let Some(env) = guard.as_ref() {
            return Ok(env.clone());
        }
        let env = ort::init()
            .build()
            .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?;
        *guard = Some(env.clone());
        Ok(env)
    }

    pub(crate) fn get_or_init_from(runtime_lib_path: &Path) -> Result<Environment> {
        let mut guard = shared_slot().lock().unwrap_or_else(|p| p.into_inner());
        if let Some(env) = guard.as_ref() {
            return Ok(env.clone());
        }
        let env = ort::init_from(runtime_lib_path)
            .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?
            .build()
            .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?;
        *guard = Some(env.clone());
        Ok(env)
    }
}

#[cfg(feature = "onnx-dynamic")]
pub use rtmpose_ort::RtmPoseOnnxDetector;
#[cfg(feature = "onnx-dynamic")]
pub use yolo_ort::{OnnxSessionTuning, YoloPoseOnnxDetector};

#[derive(Debug, thiserror::Error)]
pub enum VisionError {
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("onnx runtime error: {0}")]
    OnnxRuntime(String),
}

pub type Result<T> = std::result::Result<T, VisionError>;
