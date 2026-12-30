use crate::{MediaError, Result};
use boxing_domain::{Corner, DetectedPerson, Keypoint, PoseFrame};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::{resize, FilterType};
use image::{Rgb, RgbImage};
use std::path::Path;

const KEYPOINT_CONF_MIN: f32 = 0.2;
const JPEG_QUALITY: u8 = 85;

const COCO17_EDGES: [(usize, usize); 16] = [
    // Head
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    // Torso
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    // Left arm
    (5, 7),
    (7, 9),
    // Right arm
    (6, 8),
    (8, 10),
    // Left leg
    (11, 13),
    (13, 15),
    // Right leg
    (12, 14),
    (14, 16),
];

fn corner_color(corner: Option<Corner>) -> Rgb<u8> {
    match corner {
        Some(Corner::Red) => Rgb([239, 68, 68]),
        Some(Corner::Blue) => Rgb([59, 130, 246]),
        None => Rgb([229, 231, 235]),
    }
}

fn corner_label(corner: Option<Corner>) -> &'static str {
    match corner {
        Some(Corner::Red) => "RED",
        Some(Corner::Blue) => "BLUE",
        None => "UNK",
    }
}

fn active_keypoints(person: &DetectedPerson) -> &[Keypoint; 17] {
    if person.smooth_kpts.iter().any(|k| k.conf > 0.0) {
        &person.smooth_kpts
    } else {
        &person.kpts
    }
}

fn set_pixel_safe(img: &mut RgbImage, x: i32, y: i32, color: Rgb<u8>) {
    if x >= 0 && y >= 0 && (x as u32) < img.width() && (y as u32) < img.height() {
        img.put_pixel(x as u32, y as u32, color);
    }
}

fn fill_circle(img: &mut RgbImage, cx: i32, cy: i32, radius: i32, color: Rgb<u8>) {
    let r2 = radius * radius;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy <= r2 {
                set_pixel_safe(img, cx + dx, cy + dy, color);
            }
        }
    }
}

fn draw_line(img: &mut RgbImage, x0: i32, y0: i32, x1: i32, y1: i32, radius: i32, color: Rgb<u8>) {
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut x = x0;
    let mut y = y0;

    loop {
        fill_circle(img, x, y, radius, color);
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

fn draw_dashed_hline(img: &mut RgbImage, x0: i32, x1: i32, y: i32, color: Rgb<u8>) {
    let (start, end) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
    let mut x = start;
    while x <= end {
        if ((x - start) / 6) % 2 == 0 {
            set_pixel_safe(img, x, y, color);
            set_pixel_safe(img, x, y + 1, color);
        }
        x += 1;
    }
}

fn draw_rect_outline(img: &mut RgbImage, x0: i32, y0: i32, x1: i32, y1: i32, color: Rgb<u8>) {
    draw_line(img, x0, y0, x1, y0, 1, color);
    draw_line(img, x1, y0, x1, y1, 1, color);
    draw_line(img, x1, y1, x0, y1, 1, color);
    draw_line(img, x0, y1, x0, y0, 1, color);
}

fn fill_rect(img: &mut RgbImage, x0: i32, y0: i32, w: i32, h: i32, color: Rgb<u8>) {
    for dy in 0..h {
        for dx in 0..w {
            set_pixel_safe(img, x0 + dx, y0 + dy, color);
        }
    }
}

// 3x5 bitmap glyphs for corner label badges (pure Rust, zero font assets).
fn glyph_3x5(ch: char) -> [u8; 5] {
    match ch {
        'R' => [0b110, 0b101, 0b110, 0b101, 0b101],
        'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
        'D' => [0b110, 0b101, 0b101, 0b101, 0b110],
        'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
        'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
        'U' => [0b101, 0b101, 0b101, 0b101, 0b111],
        'N' => [0b101, 0b111, 0b111, 0b101, 0b101],
        'K' => [0b101, 0b110, 0b100, 0b110, 0b101],
        _ => [0; 5],
    }
}

fn draw_badge(img: &mut RgbImage, x: i32, y: i32, text: &str, bg: Rgb<u8>) {
    let scale = 2_i32;
    let char_w = 4 * scale;
    let pad = 3_i32;
    let badge_w = text.chars().count() as i32 * char_w - scale + pad * 2;
    let badge_h = 5 * scale + pad * 2;
    let bx = x.max(0);
    let by = (y - badge_h).max(0);

    fill_rect(img, bx, by, badge_w, badge_h, bg);

    let fg = Rgb([255, 255, 255]);
    for (ci, ch) in text.chars().enumerate() {
        let rows = glyph_3x5(ch);
        let gx = bx + pad + ci as i32 * char_w;
        let gy = by + pad;
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..3_i32 {
                if (bits >> (2 - rx)) & 1 == 1 {
                    fill_rect(img, gx + rx * scale, gy + ry as i32 * scale, scale, scale, fg);
                }
            }
        }
    }
}

fn estimate_chin_y(
    kpts: &[Keypoint; 17],
    bbox_y1: f32,
    bbox_y2: f32,
    sy: f32,
    out_h: u32,
    margin: f32,
) -> Option<i32> {
    let nose = kpts[0];
    let ls = kpts[5];
    let rs = kpts[6];

    let y_orig = if nose.conf >= KEYPOINT_CONF_MIN
        && ls.conf >= KEYPOINT_CONF_MIN
        && rs.conf >= KEYPOINT_CONF_MIN
    {
        let shoulder_mid_y = (ls.y + rs.y) * 0.5;
        Some(nose.y + 0.35 * (shoulder_mid_y - nose.y))
    } else if ls.conf >= KEYPOINT_CONF_MIN && rs.conf >= KEYPOINT_CONF_MIN {
        let shoulder_mid_y = (ls.y + rs.y) * 0.5;
        let shoulder_w = (ls.x - rs.x).abs();
        Some(shoulder_mid_y - 0.15 * shoulder_w)
    } else if bbox_y2 > bbox_y1 {
        Some(bbox_y1 + 0.18 * (bbox_y2 - bbox_y1))
    } else {
        None
    };

    y_orig.and_then(|y| scale_coord(y, sy, out_h, margin))
}

fn scale_coord(v: f32, factor: f32, dim: u32, margin: f32) -> Option<i32> {
    if !v.is_finite() || !factor.is_finite() {
        return None;
    }
    let lo = -(margin as f64);
    let hi = dim as f64 + margin as f64;
    let scaled = (v as f64 * factor as f64).clamp(lo, hi);
    Some(scaled.round() as i32)
}

pub fn render_skeleton_keyframe_jpeg_bytes(
    rgb: Vec<u8>,
    width: u32,
    height: u32,
    pose: &PoseFrame,
    max_dim: u32,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err(MediaError::InvalidInput(
            "image width and height must be non-zero".to_string(),
        ));
    }
    if max_dim == 0 {
        return Err(MediaError::InvalidInput(
            "max_dim must be non-zero".to_string(),
        ));
    }

    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| MediaError::InvalidInput("image dimensions overflow".to_string()))?;
    if rgb.len() != expected_len {
        return Err(MediaError::InvalidInput(format!(
            "rgb buffer length {} does not match {}x{}x3 ({expected_len})",
            rgb.len(),
            width,
            height
        )));
    }

    let src = RgbImage::from_raw(width, height, rgb)
        .ok_or_else(|| MediaError::InvalidInput("failed to construct RGB image".to_string()))?;

    let longest = width.max(height);
    let (out_w, out_h) = if longest > max_dim {
        let ratio = max_dim as f64 / longest as f64;
        (
            ((width as f64 * ratio).round() as u32).max(1).min(max_dim),
            ((height as f64 * ratio).round() as u32).max(1).min(max_dim),
        )
    } else {
        (width, height)
    };

    let mut canvas = if out_w == width && out_h == height {
        src
    } else {
        resize(&src, out_w, out_h, FilterType::Triangle)
    };

    let sx = out_w as f32 / width as f32;
    let sy = out_h as f32 / height as f32;
    let margin = out_w.max(out_h) as f32;
    let guide_color = Rgb([250, 204, 21]);
    let joint_core = Rgb([255, 255, 255]);

    for person in &pose.persons {
        let color = corner_color(person.corner);
        let kpts = active_keypoints(person);

        if person.bbox[2] > person.bbox[0] && person.bbox[3] > person.bbox[1] {
            if let (Some(x0), Some(y0), Some(x1), Some(y1)) = (
                scale_coord(person.bbox[0], sx, out_w, margin),
                scale_coord(person.bbox[1], sy, out_h, margin),
                scale_coord(person.bbox[2], sx, out_w, margin),
                scale_coord(person.bbox[3], sy, out_h, margin),
            ) {
                draw_rect_outline(&mut canvas, x0, y0, x1, y1, color);
                draw_badge(&mut canvas, x0, y0, corner_label(person.corner), color);
                if let Some(chin_y) =
                    estimate_chin_y(kpts, person.bbox[1], person.bbox[3], sy, out_h, margin)
                {
                    draw_dashed_hline(&mut canvas, x0, x1, chin_y, guide_color);
                }
            }
        }

        for &(a, b) in &COCO17_EDGES {
            let ka = kpts[a];
            let kb = kpts[b];
            if ka.conf >= KEYPOINT_CONF_MIN && kb.conf >= KEYPOINT_CONF_MIN {
                if let (Some(ax), Some(ay), Some(bx), Some(by)) = (
                    scale_coord(ka.x, sx, out_w, margin),
                    scale_coord(ka.y, sy, out_h, margin),
                    scale_coord(kb.x, sx, out_w, margin),
                    scale_coord(kb.y, sy, out_h, margin),
                ) {
                    draw_line(&mut canvas, ax, ay, bx, by, 1, color);
                }
            }
        }

        for kp in kpts {
            if kp.conf >= KEYPOINT_CONF_MIN {
                if let (Some(x), Some(y)) = (
                    scale_coord(kp.x, sx, out_w, margin),
                    scale_coord(kp.y, sy, out_h, margin),
                ) {
                    fill_circle(&mut canvas, x, y, 3, color);
                    fill_circle(&mut canvas, x, y, 1, joint_core);
                }
            }
        }
    }

    let mut jpeg_bytes = Vec::new();
    let encoder = JpegEncoder::new_with_quality(&mut jpeg_bytes, JPEG_QUALITY);
    canvas.write_with_encoder(encoder)?;

    Ok(jpeg_bytes)
}

pub fn render_skeleton_keyframe_jpeg(
    rgb: &[u8],
    width: u32,
    height: u32,
    pose: &PoseFrame,
    max_dim: u32,
    out_path: &Path,
) -> Result<()> {
    let jpeg_bytes = render_skeleton_keyframe_jpeg_bytes(rgb.to_vec(), width, height, pose, max_dim)?;
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_path, jpeg_bytes)?;
    Ok(())
}
