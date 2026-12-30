use boxing_domain::{DetectedPerson, Keypoint};

use crate::yolo_ort::{bbox_iou, is_valid_bbox};
use crate::{Result, VisionError};

pub const RTMPOSE_DEFAULT_INPUT_W: u32 = 192;
pub const RTMPOSE_DEFAULT_INPUT_H: u32 = 256;
pub const RTMPOSE_DEFAULT_SIMCC_SPLIT_RATIO: f32 = 2.0;
pub const RTMPOSE_DEFAULT_BBOX_PADDING: f32 = 1.25;
pub const IMAGENET_RGB_MEAN: [f32; 3] = [123.675, 116.28, 103.53];
pub const IMAGENET_RGB_STD: [f32; 3] = [58.395, 57.12, 57.375];

const NUM_KEYPOINTS: usize = 17;
const DEFAULT_NMS_IOU_THRESH: f32 = 0.45;
const LETTERBOX_FILL_VALUE: f32 = 114.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PersonBbox {
    pub bbox: [f32; 4],
    pub score: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersonDetectorPreprocess {
    RtmDetImageNet,
    YoloxRaw255,
    UnitScale01,
}

fn validate_rgb_buffer(rgb: &[u8], width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidInput(
            "image dimensions must be non-zero".to_string(),
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| VisionError::InvalidInput("image dimensions overflow".to_string()))?;
    if rgb.len() < expected {
        return Err(VisionError::InvalidInput(format!(
            "rgb buffer too small: got {}, expected at least {expected}",
            rgb.len()
        )));
    }
    Ok(())
}

fn unscale_params_valid(scale: f32, pad: (f32, f32)) -> bool {
    scale.is_finite() && scale > 0.0 && pad.0.is_finite() && pad.1.is_finite()
}

fn unscale_bbox(
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    scale: f32,
    pad: (f32, f32),
) -> Option<[f32; 4]> {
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

fn apply_nms(mut candidates: Vec<PersonBbox>, iou_thresh: f32) -> Vec<PersonBbox> {
    let nms_iou = if iou_thresh.is_finite() {
        iou_thresh.clamp(0.0, 1.0)
    } else {
        DEFAULT_NMS_IOU_THRESH
    };
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<PersonBbox> = Vec::with_capacity(candidates.len());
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

/// Converts `[x1, y1, x2, y2]` bounding box coordinates to MMPose `(center, scale)`
/// with padding and aspect-ratio preservation matching `(input_w, input_h)`.
pub fn compute_bbox_center_scale(
    bbox: [f32; 4],
    input_w: u32,
    input_h: u32,
    padding: f32,
) -> Option<([f32; 2], [f32; 2])> {
    if !is_valid_bbox(bbox) || input_w == 0 || input_h == 0 || !padding.is_finite() || padding <= 0.0
    {
        return None;
    }
    let cx = (bbox[0] + bbox[2]) * 0.5;
    let cy = (bbox[1] + bbox[3]) * 0.5;
    let mut w = (bbox[2] - bbox[0]) * padding;
    let mut h = (bbox[3] - bbox[1]) * padding;
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return None;
    }

    let aspect_ratio = input_w as f32 / input_h as f32;
    if w > aspect_ratio * h {
        h = w / aspect_ratio;
    } else if w < aspect_ratio * h {
        w = h * aspect_ratio;
    }
    Some(([cx, cy], [w, h]))
}

fn sample_rgb_zero_padded(rgb: &[u8], width: i32, height: i32, x: i32, y: i32) -> [f32; 3] {
    if x < 0 || y < 0 || x >= width || y >= height {
        return [0.0, 0.0, 0.0];
    }
    let idx = (y as usize * width as usize + x as usize) * 3;
    [rgb[idx] as f32, rgb[idx + 1] as f32, rgb[idx + 2] as f32]
}

/// Bilinearly crops `[cx - scale[0]/2, cx + scale[0]/2] x [cy - scale[1]/2, cy + scale[1]/2]`
/// into an existing NCHW `[3, input_h, input_w]` buffer normalized with ImageNet RGB mean/std.
#[allow(clippy::too_many_arguments)]
pub(crate) fn crop_resize_rgb_imagenet_nchw_into(
    rgb: &[u8],
    width: u32,
    height: u32,
    center: [f32; 2],
    scale: [f32; 2],
    input_w: u32,
    input_h: u32,
    out: &mut Vec<f32>,
) -> Result<()> {
    validate_rgb_buffer(rgb, width, height)?;
    if input_w == 0 || input_h == 0 {
        return Err(VisionError::InvalidInput(
            "crop target dimensions must be non-zero".to_string(),
        ));
    }
    if !center.iter().all(|v| v.is_finite())
        || !scale.iter().all(|v| v.is_finite() && *v > 0.0)
    {
        return Err(VisionError::InvalidInput(
            "crop center must be finite and scale must be finite and positive".to_string(),
        ));
    }

    let plane = (input_w as usize)
        .checked_mul(input_h as usize)
        .ok_or_else(|| VisionError::InvalidInput("crop target dimensions overflow".to_string()))?;
    let total_len = 3 * plane;
    if out.len() != total_len {
        out.clear();
        out.resize(total_len, 0.0_f32);
    }

    let x0 = center[0] - scale[0] * 0.5;
    let y0 = center[1] - scale[1] * 0.5;
    let step_x = scale[0] / input_w as f32;
    let step_y = scale[1] / input_h as f32;
    let iw = width as i32;
    let ih = height as i32;

    let (r_plane, gb) = out.split_at_mut(plane);
    let (g_plane, b_plane) = gb.split_at_mut(plane);

    for dy in 0..input_h as usize {
        let sy = y0 + (dy as f32 + 0.5) * step_y - 0.5;
        let fy = sy.floor();
        let wy = sy - fy;
        let y_low = fy as i32;
        let y_high = y_low + 1;
        let row_base = dy * input_w as usize;

        for dx in 0..input_w as usize {
            let sx = x0 + (dx as f32 + 0.5) * step_x - 0.5;
            let fx = sx.floor();
            let wx = sx - fx;
            let x_low = fx as i32;
            let x_high = x_low + 1;

            let p00 = sample_rgb_zero_padded(rgb, iw, ih, x_low, y_low);
            let p10 = sample_rgb_zero_padded(rgb, iw, ih, x_high, y_low);
            let p01 = sample_rgb_zero_padded(rgb, iw, ih, x_low, y_high);
            let p11 = sample_rgb_zero_padded(rgb, iw, ih, x_high, y_high);

            let dst_idx = row_base + dx;
            let w0 = 1.0 - wx;
            let wy0 = 1.0 - wy;
            r_plane[dst_idx] = (((p00[0] * w0 + p10[0] * wx) * wy0
                + (p01[0] * w0 + p11[0] * wx) * wy)
                - IMAGENET_RGB_MEAN[0])
                / IMAGENET_RGB_STD[0];
            g_plane[dst_idx] = (((p00[1] * w0 + p10[1] * wx) * wy0
                + (p01[1] * w0 + p11[1] * wx) * wy)
                - IMAGENET_RGB_MEAN[1])
                / IMAGENET_RGB_STD[1];
            b_plane[dst_idx] = (((p00[2] * w0 + p10[2] * wx) * wy0
                + (p01[2] * w0 + p11[2] * wx) * wy)
                - IMAGENET_RGB_MEAN[2])
                / IMAGENET_RGB_STD[2];
        }
    }

    Ok(())
}

/// Bilinearly crops `[cx - scale[0]/2, cx + scale[0]/2] x [cy - scale[1]/2, cy + scale[1]/2]`
/// into NCHW `[3, input_h, input_w]` normalized with ImageNet RGB mean/std.
/// Pixels outside image boundaries are zero-filled before normalization.
pub fn crop_resize_rgb_imagenet_nchw(
    rgb: &[u8],
    width: u32,
    height: u32,
    center: [f32; 2],
    scale: [f32; 2],
    input_w: u32,
    input_h: u32,
) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    crop_resize_rgb_imagenet_nchw_into(
        rgb, width, height, center, scale, input_w, input_h, &mut out,
    )?;
    Ok(out)
}

fn preprocess_channel(val: f32, ch: usize, preprocess: PersonDetectorPreprocess) -> f32 {
    match preprocess {
        PersonDetectorPreprocess::RtmDetImageNet => {
            (val - IMAGENET_RGB_MEAN[ch]) / IMAGENET_RGB_STD[ch]
        }
        PersonDetectorPreprocess::YoloxRaw255 => val,
        PersonDetectorPreprocess::UnitScale01 => val / 255.0,
    }
}

pub(crate) struct TopLeftLetterboxCache {
    width: u32,
    height: u32,
    dst_size: u32,
    preprocess: PersonDetectorPreprocess,
    scale: f32,
    sx_lut: Vec<usize>,
    sy_lut: Vec<usize>,
}

pub(crate) fn letterbox_top_left_rgb_nchw_into(
    rgb: &[u8],
    width: u32,
    height: u32,
    dst_size: u32,
    preprocess: PersonDetectorPreprocess,
    out: &mut Vec<f32>,
    cache: &mut Option<TopLeftLetterboxCache>,
) -> Result<(f32, (f32, f32))> {
    validate_rgb_buffer(rgb, width, height)?;
    if dst_size == 0 {
        return Err(VisionError::InvalidInput(
            "detector target size must be non-zero".to_string(),
        ));
    }

    let plane = (dst_size as usize)
        .checked_mul(dst_size as usize)
        .ok_or_else(|| VisionError::InvalidInput("detector target size overflow".to_string()))?;
    let total_len = 3 * plane;

    let needs_rebuild = !matches!(
        cache.as_ref(),
        Some(c)
            if c.width == width
                && c.height == height
                && c.dst_size == dst_size
                && c.preprocess == preprocess
    );
    let fill_needed = needs_rebuild || out.len() != total_len;
    if out.len() != total_len {
        out.clear();
        out.resize(total_len, 0.0_f32);
    }
    if fill_needed {
        for ch in 0..3 {
            let fill = preprocess_channel(LETTERBOX_FILL_VALUE, ch, preprocess);
            out[ch * plane..(ch + 1) * plane].fill(fill);
        }
    }
    if needs_rebuild {
        let scale = (dst_size as f32 / width as f32).min(dst_size as f32 / height as f32);
        let new_w = ((width as f32 * scale).round() as u32).clamp(1, dst_size);
        let new_h = ((height as f32 * scale).round() as u32).clamp(1, dst_size);
        let max_sx = (width - 1) as f32;
        let max_sy = (height - 1) as f32;
        let sx_lut: Vec<usize> = (0..new_w)
            .map(|dx| ((dx as f32 + 0.5) / scale - 0.5).round().clamp(0.0, max_sx) as usize * 3)
            .collect();
        let sy_lut: Vec<usize> = (0..new_h)
            .map(|dy| ((dy as f32 + 0.5) / scale - 0.5).round().clamp(0.0, max_sy) as usize)
            .collect();
        *cache = Some(TopLeftLetterboxCache {
            width,
            height,
            dst_size,
            preprocess,
            scale,
            sx_lut,
            sy_lut,
        });
    }

    let meta = cache.as_ref().expect("top-left letterbox cache initialized");
    let row_stride = width as usize * 3;
    let dst_w = dst_size as usize;
    let (r_plane, gb) = out.split_at_mut(plane);
    let (g_plane, b_plane) = gb.split_at_mut(plane);

    for (dy, &sy) in meta.sy_lut.iter().enumerate() {
        let row_out_base = dy * dst_w;
        let src_row = &rgb[sy * row_stride..];
        for (dx, &src_x) in meta.sx_lut.iter().enumerate() {
            let dst_idx = row_out_base + dx;
            r_plane[dst_idx] = preprocess_channel(src_row[src_x] as f32, 0, preprocess);
            g_plane[dst_idx] = preprocess_channel(src_row[src_x + 1] as f32, 1, preprocess);
            b_plane[dst_idx] = preprocess_channel(src_row[src_x + 2] as f32, 2, preprocess);
        }
    }

    Ok((meta.scale, (0.0, 0.0)))
}

/// Top-left letterbox resize for OpenMMLab RTMDet / YOLOX person detectors (`pad = (0.0, 0.0)`).
pub fn letterbox_top_left_rgb_nchw(
    rgb: &[u8],
    width: u32,
    height: u32,
    dst_size: u32,
    preprocess: PersonDetectorPreprocess,
) -> Result<(Vec<f32>, f32, (f32, f32))> {
    let mut out = Vec::new();
    let mut cache = None;
    let (scale, pad) =
        letterbox_top_left_rgb_nchw_into(rgb, width, height, dst_size, preprocess, &mut out, &mut cache)?;
    Ok((out, scale, pad))
}

fn finite_argmax(slice: &[f32]) -> Option<(usize, f32)> {
    let mut best_idx = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in slice.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_idx = Some(idx);
        }
    }
    best_idx.map(|i| (i, best_val))
}

/// Decodes OpenMMLab SimCC 1D coordinate distributions (`[1, 17, x_bins]`, `[1, 17, y_bins]`)
/// back into original image pixel coordinates and confidence scores.
#[allow(clippy::too_many_arguments)]
pub fn decode_simcc_keypoints(
    simcc_x: &[f32],
    simcc_y: &[f32],
    x_bins: usize,
    y_bins: usize,
    split_ratio_x: f32,
    split_ratio_y: f32,
    center: [f32; 2],
    scale: [f32; 2],
    input_w: u32,
    input_h: u32,
) -> Result<[Keypoint; 17]> {
    if x_bins == 0 || y_bins == 0 {
        return Err(VisionError::InvalidInput(
            "SimCC bin counts must be non-zero".to_string(),
        ));
    }
    let req_x = NUM_KEYPOINTS
        .checked_mul(x_bins)
        .ok_or_else(|| VisionError::InvalidInput("SimCC x buffer size overflow".to_string()))?;
    let req_y = NUM_KEYPOINTS
        .checked_mul(y_bins)
        .ok_or_else(|| VisionError::InvalidInput("SimCC y buffer size overflow".to_string()))?;
    if simcc_x.len() < req_x || simcc_y.len() < req_y {
        return Err(VisionError::InvalidInput(format!(
            "SimCC buffer too small: got ({}, {}), expected at least ({req_x}, {req_y})",
            simcc_x.len(),
            simcc_y.len()
        )));
    }
    if !split_ratio_x.is_finite()
        || split_ratio_x <= 0.0
        || !split_ratio_y.is_finite()
        || split_ratio_y <= 0.0
        || input_w == 0
        || input_h == 0
        || !center.iter().all(|v| v.is_finite())
        || !scale.iter().all(|v| v.is_finite() && *v > 0.0)
    {
        return Err(VisionError::InvalidInput(
            "invalid SimCC decode parameters".to_string(),
        ));
    }

    let mut out = [Keypoint {
        x: 0.0,
        y: 0.0,
        conf: 0.0,
    }; NUM_KEYPOINTS];

    for (k, slot) in out.iter_mut().enumerate() {
        let xs = &simcc_x[k * x_bins..(k + 1) * x_bins];
        let ys = &simcc_y[k * y_bins..(k + 1) * y_bins];
        let (Some((argmax_x, max_x)), Some((argmax_y, max_y))) =
            (finite_argmax(xs), finite_argmax(ys))
        else {
            continue;
        };

        let in_x = argmax_x as f32 / split_ratio_x;
        let in_y = argmax_y as f32 / split_ratio_y;
        let orig_x = center[0] - scale[0] * 0.5 + (in_x / input_w as f32) * scale[0];
        let orig_y = center[1] - scale[1] * 0.5 + (in_y / input_h as f32) * scale[1];
        let raw_conf = max_x.min(max_y);
        let conf = if raw_conf.is_finite() && raw_conf > 0.0 {
            raw_conf.clamp(0.0, 1.0)
        } else {
            0.0
        };

        if orig_x.is_finite() && orig_y.is_finite() {
            *slot = Keypoint {
                x: orig_x,
                y: orig_y,
                conf,
            };
        }
    }

    Ok(out)
}

/// Parses MMDeploy RTMDet `(1, N, 5)` detections (`[x1, y1, x2, y2, score]`) with optional
/// COCO label tensor filtering (`label == 0` for person), unscales, and applies greedy NMS.
pub fn parse_rtmdet_person_output(
    dets: &[f32],
    num_det: usize,
    labels: Option<&[i64]>,
    scale: f32,
    pad: (f32, f32),
    conf_thresh: f32,
    iou_thresh: f32,
) -> Vec<PersonBbox> {
    if num_det == 0 || !unscale_params_valid(scale, pad) || !conf_thresh.is_finite() {
        return Vec::new();
    }
    let safe_count = num_det.min(dets.len() / 5);
    let mut candidates = Vec::new();

    for i in 0..safe_count {
        if let Some(lbls) = labels {
            let Some(&lbl) = lbls.get(i) else {
                continue;
            };
            if lbl != 0 {
                continue;
            }
        }
        let base = i * 5;
        let score = dets[base + 4];
        if !score.is_finite() || score < conf_thresh {
            continue;
        }
        let Some(bbox) = unscale_bbox(
            dets[base],
            dets[base + 1],
            dets[base + 2],
            dets[base + 3],
            scale,
            pad,
        ) else {
            continue;
        };
        candidates.push(PersonBbox { bbox, score });
    }

    apply_nms(candidates, iou_thresh)
}

/// Parses YOLOX person detections supporting both:
/// - `(1, N, 6)` end-to-end `[x1, y1, x2, y2, score, class_id]` (`class_id == 0`)
/// - `(1, N, stride >= 7)` decoded `[cx, cy, w, h, obj_conf, cls0_conf, ...]` where class 0
///   (person) must be the highest-scoring class and `score = obj_conf * cls0_conf`.
pub fn parse_yolox_person_output(
    tensor: &[f32],
    num_boxes: usize,
    stride: usize,
    scale: f32,
    pad: (f32, f32),
    conf_thresh: f32,
    iou_thresh: f32,
) -> Vec<PersonBbox> {
    if num_boxes == 0
        || stride < 6
        || !unscale_params_valid(scale, pad)
        || !conf_thresh.is_finite()
    {
        return Vec::new();
    }
    let safe_count = num_boxes.min(tensor.len() / stride);
    let mut candidates = Vec::new();

    if stride == 6 {
        for i in 0..safe_count {
            let base = i * 6;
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
            candidates.push(PersonBbox { bbox, score });
        }
    } else {
        for i in 0..safe_count {
            let base = i * stride;
            let cx = tensor[base];
            let cy = tensor[base + 1];
            let w = tensor[base + 2];
            let h = tensor[base + 3];
            let obj_conf = tensor[base + 4];
            if ![cx, cy, w, h, obj_conf].iter().all(|v| v.is_finite())
                || w <= 0.0
                || h <= 0.0
                || obj_conf <= 0.0
            {
                continue;
            }

            let cls_scores = &tensor[base + 5..base + stride];
            let mut best_cls = 0usize;
            let mut best_cls_score = f32::NEG_INFINITY;
            for (cls_idx, &s) in cls_scores.iter().enumerate() {
                if s.is_finite() && s > best_cls_score {
                    best_cls_score = s;
                    best_cls = cls_idx;
                }
            }
            if best_cls != 0 || !best_cls_score.is_finite() {
                continue;
            }
            let score = obj_conf * best_cls_score;
            if !score.is_finite() || score < conf_thresh {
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
            candidates.push(PersonBbox { bbox, score });
        }
    }

    apply_nms(candidates, iou_thresh)
}

/// Pairs top-down person bounding boxes with their decoded 17-keypoint skeletons.
pub fn assemble_top_down_detections(
    bboxes: &[PersonBbox],
    keypoints: &[[Keypoint; 17]],
) -> Vec<DetectedPerson> {
    bboxes
        .iter()
        .zip(keypoints.iter())
        .map(|(det, kpts)| DetectedPerson {
            corner: None,
            track_id: 0,
            bbox: det.bbox,
            conf: det.score,
            kpts: *kpts,
            smooth_kpts: *kpts,
        })
        .collect()
}

#[cfg(feature = "onnx-dynamic")]
mod onnx_impl {
    use std::path::Path;

    use boxing_domain::DetectedPerson;
    use ort::environment::Environment;
    use ort::ep::ExecutionProviderDispatch;
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::Session;
    use ort::value::TensorRef;

    use crate::detector::PoseDetector;
    use crate::rtmpose_ort::{
        apply_nms, assemble_top_down_detections, compute_bbox_center_scale,
        crop_resize_rgb_imagenet_nchw_into, decode_simcc_keypoints,
        letterbox_top_left_rgb_nchw_into, parse_rtmdet_person_output, parse_yolox_person_output,
        unscale_bbox, PersonBbox, PersonDetectorPreprocess, TopLeftLetterboxCache,
        DEFAULT_NMS_IOU_THRESH, NUM_KEYPOINTS, RTMPOSE_DEFAULT_BBOX_PADDING,
        RTMPOSE_DEFAULT_INPUT_H, RTMPOSE_DEFAULT_INPUT_W,
    };
    use crate::{Result, VisionError};

    const DEFAULT_MAX_PERSONS: usize = 16;

    /// Commercial-friendly Apache-2.0 top-down pose detector combining an RTMDet/YOLOX
    /// person detector ONNX model with OpenMMLab `RTMPose-M` SimCC ONNX inference.
    pub struct RtmPoseOnnxDetector {
        model_id: String,
        _env: Environment,
        detector_session: Session,
        pose_session: Session,
        det_input_size: u32,
        det_preprocess: PersonDetectorPreprocess,
        pose_input_w: u32,
        pose_input_h: u32,
        conf_thresh: f32,
        iou_thresh: f32,
        max_persons: usize,
        det_input_buf: Vec<f32>,
        det_cache: Option<TopLeftLetterboxCache>,
        pose_input_buf: Vec<f32>,
    }

    fn parse_channel_first_person_output(
        data: &[f32],
        channels: usize,
        num_anchors: usize,
        scale: f32,
        pad: (f32, f32),
        conf_thresh: f32,
        iou_thresh: f32,
    ) -> Vec<PersonBbox> {
        if num_anchors == 0 || (channels != 5 && channels != 84) {
            return Vec::new();
        }
        let Some(required) = channels.checked_mul(num_anchors) else {
            return Vec::new();
        };
        if data.len() < required {
            return Vec::new();
        }
        let mut candidates = Vec::new();
        for a in 0..num_anchors {
            let cx = data[a];
            let cy = data[num_anchors + a];
            let w = data[2 * num_anchors + a];
            let h = data[3 * num_anchors + a];
            if ![cx, cy, w, h].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0 {
                continue;
            }
            let score = if channels == 5 {
                data[4 * num_anchors + a]
            } else {
                let mut best_cls = 0usize;
                let mut best_score = f32::NEG_INFINITY;
                for c in 4..channels {
                    let s = data[c * num_anchors + a];
                    if s.is_finite() && s > best_score {
                        best_score = s;
                        best_cls = c - 4;
                    }
                }
                if best_cls != 0 {
                    continue;
                }
                best_score
            };
            if !score.is_finite() || score < conf_thresh {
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
            candidates.push(PersonBbox { bbox, score });
        }
        apply_nms(candidates, iou_thresh)
    }

    impl RtmPoseOnnxDetector {
        fn build_providers() -> Vec<ExecutionProviderDispatch> {
            vec![
                #[cfg(feature = "cuda")]
                ort::ep::CUDA::default().build(),
                #[cfg(feature = "directml")]
                ort::ep::DirectML::default().build(),
                ort::ep::CPU::default().build(),
            ]
        }

        fn build_session(env: &Environment, model_path: &Path) -> Result<Session> {
            Session::builder(env)
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?
                .with_optimization_level(GraphOptimizationLevel::All)
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?
                .with_memory_pattern(true)
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?
                .with_inter_threads(1)
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?
                .with_execution_providers(Self::build_providers())
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?
                .commit_from_file(model_path)
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))
        }

        fn build_from_env(
            env: Environment,
            detector_model_path: &Path,
            pose_model_path: &Path,
            model_id: impl Into<String>,
            det_input_size: u32,
            det_preprocess: PersonDetectorPreprocess,
            conf_thresh: f32,
        ) -> Result<Self> {
            let detector_session = Self::build_session(&env, detector_model_path)?;
            let pose_session = Self::build_session(&env, pose_model_path)?;
            Ok(Self {
                model_id: model_id.into(),
                _env: env,
                detector_session,
                pose_session,
                det_input_size: det_input_size.max(32),
                det_preprocess,
                pose_input_w: RTMPOSE_DEFAULT_INPUT_W,
                pose_input_h: RTMPOSE_DEFAULT_INPUT_H,
                conf_thresh,
                iou_thresh: DEFAULT_NMS_IOU_THRESH,
                max_persons: DEFAULT_MAX_PERSONS,
                det_input_buf: Vec::new(),
                det_cache: None,
                pose_input_buf: Vec::new(),
            })
        }

        pub fn load(
            detector_model_path: impl AsRef<Path>,
            pose_model_path: impl AsRef<Path>,
            model_id: impl Into<String>,
            det_input_size: u32,
            det_preprocess: PersonDetectorPreprocess,
            conf_thresh: f32,
        ) -> Result<Self> {
            let env = crate::ort_env::get_or_init_default()?;
            Self::build_from_env(
                env,
                detector_model_path.as_ref(),
                pose_model_path.as_ref(),
                model_id,
                det_input_size,
                det_preprocess,
                conf_thresh,
            )
        }

        pub fn load_with_runtime(
            runtime_lib_path: impl AsRef<Path>,
            detector_model_path: impl AsRef<Path>,
            pose_model_path: impl AsRef<Path>,
            model_id: impl Into<String>,
            det_input_size: u32,
            det_preprocess: PersonDetectorPreprocess,
            conf_thresh: f32,
        ) -> Result<Self> {
            let env = crate::ort_env::get_or_init_from(runtime_lib_path.as_ref())?;
            Self::build_from_env(
                env,
                detector_model_path.as_ref(),
                pose_model_path.as_ref(),
                model_id,
                det_input_size,
                det_preprocess,
                conf_thresh,
            )
        }

        pub fn with_pose_input_size(mut self, width: u32, height: u32) -> Self {
            self.pose_input_w = width.max(32);
            self.pose_input_h = height.max(32);
            self
        }

        pub fn with_iou_thresh(mut self, iou_thresh: f32) -> Self {
            self.iou_thresh = iou_thresh;
            self
        }

        fn run_person_detector(
            &mut self,
            rgb: &[u8],
            width: u32,
            height: u32,
        ) -> Result<Vec<PersonBbox>> {
            let (scale, pad) = letterbox_top_left_rgb_nchw_into(
                rgb,
                width,
                height,
                self.det_input_size,
                self.det_preprocess,
                &mut self.det_input_buf,
                &mut self.det_cache,
            )?;
            let det_shape = [
                1usize,
                3usize,
                self.det_input_size as usize,
                self.det_input_size as usize,
            ];
            let det_tensor = TensorRef::from_array_view((det_shape, self.det_input_buf.as_slice()))
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?;
            let outputs = self
                .detector_session
                .run(ort::inputs![det_tensor])
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?;
            if outputs.len() == 0 {
                return Err(VisionError::OnnxRuntime(
                    "person detector returned zero outputs".to_string(),
                ));
            }

            let (out_shape, out_data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?;
            if out_shape.len() != 3 || out_shape[0] != 1 || out_shape[1] < 0 || out_shape[2] < 0 {
                return Err(VisionError::OnnxRuntime(format!(
                    "unsupported person detector output tensor shape: {out_shape:?}"
                )));
            }

            let d1 = out_shape[1] as usize;
            let d2 = out_shape[2] as usize;
            if d2 == 5 {
                let labels: Option<Vec<i64>> = if outputs.len() >= 2 {
                    if let Ok((_ls, l64)) = outputs[1].try_extract_tensor::<i64>() {
                        Some(l64.to_vec())
                    } else if let Ok((_ls, l32)) = outputs[1].try_extract_tensor::<i32>() {
                        Some(l32.iter().map(|&v| v as i64).collect())
                    } else {
                        None
                    }
                } else {
                    None
                };
                return Ok(parse_rtmdet_person_output(
                    out_data,
                    d1,
                    labels.as_deref(),
                    scale,
                    pad,
                    self.conf_thresh,
                    self.iou_thresh,
                ));
            }
            if d2 == 6 || d2 >= 7 {
                return Ok(parse_yolox_person_output(
                    out_data,
                    d1,
                    d2,
                    scale,
                    pad,
                    self.conf_thresh,
                    self.iou_thresh,
                ));
            }
            if d1 == 5 || d1 == 84 {
                return Ok(parse_channel_first_person_output(
                    out_data,
                    d1,
                    d2,
                    scale,
                    pad,
                    self.conf_thresh,
                    self.iou_thresh,
                ));
            }

            Err(VisionError::OnnxRuntime(format!(
                "unsupported person detector output tensor shape: {out_shape:?}"
            )))
        }
    }

    impl PoseDetector for RtmPoseOnnxDetector {
        fn model_id(&self) -> &str {
            &self.model_id
        }

        fn detect(&mut self, rgb: &[u8], width: u32, height: u32) -> Result<Vec<DetectedPerson>> {
            let mut bboxes = self.run_person_detector(rgb, width, height)?;
            bboxes.truncate(self.max_persons);

            let mut kept_bboxes = Vec::with_capacity(bboxes.len());
            let mut decoded_kpts = Vec::with_capacity(bboxes.len());

            for det in bboxes {
                let Some((center, scale)) = compute_bbox_center_scale(
                    det.bbox,
                    self.pose_input_w,
                    self.pose_input_h,
                    RTMPOSE_DEFAULT_BBOX_PADDING,
                ) else {
                    continue;
                };

                crop_resize_rgb_imagenet_nchw_into(
                    rgb,
                    width,
                    height,
                    center,
                    scale,
                    self.pose_input_w,
                    self.pose_input_h,
                    &mut self.pose_input_buf,
                )?;
                let pose_shape = [
                    1usize,
                    3usize,
                    self.pose_input_h as usize,
                    self.pose_input_w as usize,
                ];
                let pose_tensor =
                    TensorRef::from_array_view((pose_shape, self.pose_input_buf.as_slice()))
                        .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?;
                let outputs = self
                    .pose_session
                    .run(ort::inputs![pose_tensor])
                    .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?;
                if outputs.len() < 2 {
                    return Err(VisionError::OnnxRuntime(format!(
                        "RTMPose SimCC expects 2 outputs (simcc_x, simcc_y), got {}",
                        outputs.len()
                    )));
                }

                let (sx_shape, sx_data) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?;
                let (sy_shape, sy_data) = outputs[1]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| VisionError::OnnxRuntime(e.to_string()))?;

                if sx_shape.len() != 3
                    || sy_shape.len() != 3
                    || sx_shape[0] != 1
                    || sy_shape[0] != 1
                    || sx_shape[1] != NUM_KEYPOINTS as i64
                    || sy_shape[1] != NUM_KEYPOINTS as i64
                    || sx_shape[2] <= 0
                    || sy_shape[2] <= 0
                {
                    return Err(VisionError::OnnxRuntime(format!(
                        "unsupported RTMPose SimCC output shapes: x={sx_shape:?}, y={sy_shape:?}"
                    )));
                }

                let x_bins = sx_shape[2] as usize;
                let y_bins = sy_shape[2] as usize;
                let split_ratio_x = x_bins as f32 / self.pose_input_w as f32;
                let split_ratio_y = y_bins as f32 / self.pose_input_h as f32;
                let kpts = decode_simcc_keypoints(
                    sx_data,
                    sy_data,
                    x_bins,
                    y_bins,
                    split_ratio_x,
                    split_ratio_y,
                    center,
                    scale,
                    self.pose_input_w,
                    self.pose_input_h,
                )?;
                kept_bboxes.push(det);
                decoded_kpts.push(kpts);
            }

            Ok(assemble_top_down_detections(&kept_bboxes, &decoded_kpts))
        }
    }
}

#[cfg(feature = "onnx-dynamic")]
pub use onnx_impl::RtmPoseOnnxDetector;
