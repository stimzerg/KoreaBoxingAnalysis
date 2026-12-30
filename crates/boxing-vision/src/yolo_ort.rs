use boxing_domain::{DetectedPerson, Keypoint};

const YOLO26_STRIDE: usize = 57;
const YOLO11_CHANNELS: usize = 56;
const NUM_KEYPOINTS: usize = 17;
const DEFAULT_NMS_IOU_THRESH: f32 = 0.45;

pub(crate) fn is_valid_bbox(bbox: [f32; 4]) -> bool {
    bbox.iter().all(|v| v.is_finite()) && bbox[2] > bbox[0] && bbox[3] > bbox[1]
}

/// Computes IoU between two `[x1, y1, x2, y2]` boxes, returning `0.0` for
/// degenerate or non-finite inputs.
pub(crate) fn bbox_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    if !is_valid_bbox(a) || !is_valid_bbox(b) {
        return 0.0;
    }

    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);

    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }

    let area_a = (a[2] - a[0]) * (a[3] - a[1]);
    let area_b = (b[2] - b[0]) * (b[3] - b[1]);
    let union = area_a + area_b - inter;
    if !union.is_finite() || union <= 0.0 {
        return 0.0;
    }

    (inter / union).clamp(0.0, 1.0)
}

fn unscale_params_valid(scale: f32, pad: (f32, f32)) -> bool {
    scale.is_finite() && scale > 0.0 && pad.0.is_finite() && pad.1.is_finite()
}

fn unscale_bbox(x1: f32, y1: f32, x2: f32, y2: f32, scale: f32, pad: (f32, f32)) -> Option<[f32; 4]> {
    if ![x1, y1, x2, y2].iter().all(|v| v.is_finite()) {
        return None;
    }
    let ux1 = (x1 - pad.0) / scale;
    let uy1 = (y1 - pad.1) / scale;
    let ux2 = (x2 - pad.0) / scale;
    let uy2 = (y2 - pad.1) / scale;
    let bbox = [ux1.min(ux2), uy1.min(uy2), ux1.max(ux2), uy1.max(uy2)];
    is_valid_bbox(bbox).then_some(bbox)
}

fn unscale_kpt(x: f32, y: f32, conf: f32, scale: f32, pad: (f32, f32)) -> Keypoint {
    if !x.is_finite() || !y.is_finite() || !conf.is_finite() {
        return Keypoint {
            x: 0.0,
            y: 0.0,
            conf: 0.0,
        };
    }
    Keypoint {
        x: (x - pad.0) / scale,
        y: (y - pad.1) / scale,
        conf: conf.clamp(0.0, 1.0),
    }
}

/// Parses YOLO26 end-to-end pose output `(1, num_det, 57)`:
/// `[x1, y1, x2, y2, score, class, kp0_x, kp0_y, kp0_conf, ...]`.
pub fn parse_yolo26_output(
    tensor: &[f32],
    num_det: usize,
    scale: f32,
    pad: (f32, f32),
    conf_thresh: f32,
) -> Vec<DetectedPerson> {
    if !unscale_params_valid(scale, pad) || !conf_thresh.is_finite() {
        return Vec::new();
    }

    let safe_count = num_det.min(tensor.len() / YOLO26_STRIDE);
    let mut out = Vec::new();

    for i in 0..safe_count {
        let base = i * YOLO26_STRIDE;
        let score = tensor[base + 4];
        let class_id = tensor[base + 5];
        if !score.is_finite() || score < conf_thresh || !class_id.is_finite() {
            continue;
        }
        if class_id.round() as i32 != 0 {
            continue;
        }

        let Some(bbox) = unscale_bbox(
            tensor[base],
            tensor[base + 1],
            tensor[base + 2],
            tensor[base + 3],
            scale,
            pad,
        ) else {
            continue;
        };

        let mut kpts = [Keypoint {
            x: 0.0,
            y: 0.0,
            conf: 0.0,
        }; NUM_KEYPOINTS];
        for (k, slot) in kpts.iter_mut().enumerate() {
            let kb = base + 6 + k * 3;
            *slot = unscale_kpt(tensor[kb], tensor[kb + 1], tensor[kb + 2], scale, pad);
        }

        out.push(DetectedPerson {
            corner: None,
            track_id: 0,
            bbox,
            conf: score,
            kpts,
            smooth_kpts: kpts,
        });
    }

    out.sort_by(|a, b| b.conf.total_cmp(&a.conf));
    out
}

/// Parses YOLO11/v8 pose output `(1, 56, num_anchors)` in channel-first layout:
/// `[cx, cy, w, h, score, kp0_x, kp0_y, kp0_conf, ...]` and applies greedy NMS.
pub fn parse_yolo11_output_with_nms(
    tensor: &[f32],
    num_anchors: usize,
    scale: f32,
    pad: (f32, f32),
    conf_thresh: f32,
    iou_thresh: f32,
) -> Vec<DetectedPerson> {
    if num_anchors == 0 || !unscale_params_valid(scale, pad) || !conf_thresh.is_finite() {
        return Vec::new();
    }
    let Some(required) = YOLO11_CHANNELS.checked_mul(num_anchors) else {
        return Vec::new();
    };
    if tensor.len() < required {
        return Vec::new();
    }
    let nms_iou = if iou_thresh.is_finite() {
        iou_thresh.clamp(0.0, 1.0)
    } else {
        DEFAULT_NMS_IOU_THRESH
    };

    let mut candidates = Vec::new();
    for a in 0..num_anchors {
        let score = tensor[4 * num_anchors + a];
        if !score.is_finite() || score < conf_thresh {
            continue;
        }
        let cx = tensor[a];
        let cy = tensor[num_anchors + a];
        let w = tensor[2 * num_anchors + a];
        let h = tensor[3 * num_anchors + a];
        if ![cx, cy, w, h].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0 {
            continue;
        }

        let Some(bbox) = unscale_bbox(
            cx - w * 0.5,
            cy - h * 0.5,
            cx + w * 0.5,
            cy + h * 0.5,
            scale,
            pad,
        ) else {
            continue;
        };

        let mut kpts = [Keypoint {
            x: 0.0,
            y: 0.0,
            conf: 0.0,
        }; NUM_KEYPOINTS];
        for (k, slot) in kpts.iter_mut().enumerate() {
            let c = 5 + k * 3;
            *slot = unscale_kpt(
                tensor[c * num_anchors + a],
                tensor[(c + 1) * num_anchors + a],
                tensor[(c + 2) * num_anchors + a],
                scale,
                pad,
            );
        }

        candidates.push(DetectedPerson {
            corner: None,
            track_id: 0,
            bbox,
            conf: score,
            kpts,
            smooth_kpts: kpts,
        });
    }

    candidates.sort_by(|a, b| b.conf.total_cmp(&a.conf));

    let mut kept: Vec<DetectedPerson> = Vec::with_capacity(candidates.len());
    for cand in candidates {
        let suppressed = kept
            .iter()
            .any(|existing| bbox_iou(existing.bbox, cand.bbox) > nms_iou);
        if !suppressed {
            kept.push(cand);
        }
    }
    kept
}

#[cfg(feature = "onnx-dynamic")]
pub(crate) fn letterbox_rgb_nchw(
    rgb: &[u8],
    width: u32,
    height: u32,
    dst_size: u32,
) -> crate::Result<(Vec<f32>, f32, (f32, f32))> {
    if width == 0 || height == 0 || dst_size == 0 {
        return Err(crate::VisionError::InvalidInput(
            "image dimensions and target size must be non-zero".to_string(),
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| crate::VisionError::InvalidInput("image dimensions overflow".to_string()))?;
    if rgb.len() < expected {
        return Err(crate::VisionError::InvalidInput(format!(
            "rgb buffer too small: got {}, expected at least {expected}",
            rgb.len()
        )));
    }

    let scale = (dst_size as f32 / width as f32).min(dst_size as f32 / height as f32);
    let new_w = ((width as f32 * scale).round() as u32).clamp(1, dst_size);
    let new_h = ((height as f32 * scale).round() as u32).clamp(1, dst_size);
    let pad_x = (dst_size - new_w) as f32 * 0.5;
    let pad_y = (dst_size - new_h) as f32 * 0.5;
    let pad_x_i = pad_x.floor() as u32;
    let pad_y_i = pad_y.floor() as u32;

    const INV_255: f32 = 1.0 / 255.0;
    let plane = (dst_size as usize) * (dst_size as usize);
    let fill = 114.0_f32 * INV_255;
    let mut out = vec![fill; 3 * plane];

    let max_sx = (width - 1) as f32;
    let max_sy = (height - 1) as f32;
    let sx_lut: Vec<usize> = (0..new_w)
        .map(|dx| ((dx as f32 + 0.5) / scale - 0.5).round().clamp(0.0, max_sx) as usize * 3)
        .collect();
    let sy_lut: Vec<usize> = (0..new_h)
        .map(|dy| ((dy as f32 + 0.5) / scale - 0.5).round().clamp(0.0, max_sy) as usize)
        .collect();
    let row_stride = width as usize * 3;
    let dst_w = dst_size as usize;

    for (dy, &sy) in sy_lut.iter().enumerate() {
        let out_y = (dy + pad_y_i as usize).min(dst_w - 1);
        let row_out_base = out_y * dst_w;
        let src_row = &rgb[sy * row_stride..];
        for (dx, &src_x) in sx_lut.iter().enumerate() {
            let out_x = (dx + pad_x_i as usize).min(dst_w - 1);
            let dst_idx = row_out_base + out_x;
            out[dst_idx] = src_row[src_x] as f32 * INV_255;
            out[plane + dst_idx] = src_row[src_x + 1] as f32 * INV_255;
            out[2 * plane + dst_idx] = src_row[src_x + 2] as f32 * INV_255;
        }
    }

    Ok((out, scale, (pad_x_i as f32, pad_y_i as f32)))
}

#[cfg(feature = "onnx-dynamic")]
mod onnx_impl {
    use std::path::Path;

    use boxing_domain::DetectedPerson;
    use ort::environment::Environment;
    use ort::ep::ExecutionProviderDispatch;
    use ort::session::Session;
    use ort::value::Tensor;

    use crate::detector::PoseDetector;
    use crate::yolo_ort::{
        letterbox_rgb_nchw, parse_yolo11_output_with_nms, parse_yolo26_output,
        DEFAULT_NMS_IOU_THRESH, YOLO11_CHANNELS, YOLO26_STRIDE,
    };
    use crate::{Result, VisionError};

    /// ONNX Runtime dynamic-loaded YOLO pose detector supporting `CUDA -> DirectML -> CPU`
    /// fallback and auto-detecting `(1, N, 57)` YOLO26 vs `(1, 56, 8400)` YOLO11/v8 outputs.
    pub struct YoloPoseOnnxDetector {
        model_id: String,
        _env: Environment,
        session: Session,
        input_size: u32,
        conf_thresh: f32,
        iou_thresh: f32,
    }

    impl YoloPoseOnnxDetector {
        fn build_providers() -> Vec<ExecutionProviderDispatch> {
            vec![
                #[cfg(feature = "cuda")]
                ort::ep::CUDA::default().build(),
                #[cfg(feature = "directml")]
                ort::ep::DirectML::default().build(),
                ort::ep::CPU::default().build(),
            ]
        }

        fn build_from_env(
            env: Environment,
            model_path: &Path,
            model_id: impl Into<String>,
            input_size: u32,
            conf_thresh: f32,
        ) -> Result<Self> {
            let session = Session::builder(&env)
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?
                .with_execution_providers(Self::build_providers())
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?
                .commit_from_file(model_path)
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?;

            Ok(Self {
                model_id: model_id.into(),
                _env: env,
                session,
                input_size: input_size.max(32),
                conf_thresh,
                iou_thresh: DEFAULT_NMS_IOU_THRESH,
            })
        }

        pub fn load(
            model_path: impl AsRef<Path>,
            model_id: impl Into<String>,
            input_size: u32,
            conf_thresh: f32,
        ) -> Result<Self> {
            let env = crate::ort_env::get_or_init_default()?;
            Self::build_from_env(env, model_path.as_ref(), model_id, input_size, conf_thresh)
        }

        pub fn load_with_runtime(
            runtime_lib_path: impl AsRef<Path>,
            model_path: impl AsRef<Path>,
            model_id: impl Into<String>,
            input_size: u32,
            conf_thresh: f32,
        ) -> Result<Self> {
            let env = crate::ort_env::get_or_init_from(runtime_lib_path.as_ref())?;
            Self::build_from_env(env, model_path.as_ref(), model_id, input_size, conf_thresh)
        }

        pub fn with_iou_thresh(mut self, iou_thresh: f32) -> Self {
            self.iou_thresh = iou_thresh;
            self
        }
    }

    impl PoseDetector for YoloPoseOnnxDetector {
        fn model_id(&self) -> &str {
            &self.model_id
        }

        fn detect(&mut self, rgb: &[u8], width: u32, height: u32) -> Result<Vec<DetectedPerson>> {
            let (input_data, scale, pad) =
                letterbox_rgb_nchw(rgb, width, height, self.input_size)?;
            let shape = [
                1usize,
                3usize,
                self.input_size as usize,
                self.input_size as usize,
            ];
            let input_tensor = Tensor::from_array((shape, input_data))
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?;

            let outputs = self
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?;

            let (out_shape, out_data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?;

            if out_shape.len() == 3 && out_shape[0] == 1 && out_shape[1] >= 0 && out_shape[2] >= 0
            {
                let d1 = out_shape[1] as usize;
                let d2 = out_shape[2] as usize;
                if d2 == YOLO26_STRIDE {
                    return Ok(parse_yolo26_output(
                        out_data,
                        d1,
                        scale,
                        pad,
                        self.conf_thresh,
                    ));
                }
                if d1 == YOLO11_CHANNELS {
                    return Ok(parse_yolo11_output_with_nms(
                        out_data,
                        d2,
                        scale,
                        pad,
                        self.conf_thresh,
                        self.iou_thresh,
                    ));
                }
            }

            Err(VisionError::OnnxRuntime(format!(
                "unsupported pose output tensor shape: {out_shape:?}"
            )))
        }
    }
}

#[cfg(feature = "onnx-dynamic")]
pub use onnx_impl::YoloPoseOnnxDetector;
