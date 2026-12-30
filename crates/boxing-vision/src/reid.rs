use boxing_domain::{DetectedPerson, Keypoint};

const WEIGHT_HEAD: f32 = 0.40;
const WEIGHT_LEGS: f32 = 0.30;
const WEIGHT_GLOVES: f32 = 0.20;
const WEIGHT_TORSO: f32 = 0.05;
const WEIGHT_HEIGHT: f32 = 0.05;

const LAB_BINS_PER_CHANNEL: usize = 12;
const HIST_LEN: usize = LAB_BINS_PER_CHANNEL * 3;
const LAB_AB_MIN: f32 = -64.0;
const LAB_AB_MAX: f32 = 64.0;
const KPT_CONF_THRESH: f32 = 0.30;

#[derive(Debug, Clone, PartialEq)]
pub struct AppearanceEmbed {
    pub head_lab: Vec<f32>,
    pub legs_lab: Vec<f32>,
    pub gloves_lab: Vec<f32>,
    pub torso_lab: Vec<f32>,
    pub height_ratio: f32,
}

fn normalized_sum(hist: &[f32]) -> Option<f32> {
    let sum: f32 = hist
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    (sum > 1e-12 && sum.is_finite()).then_some(sum)
}

/// Bhattacharyya (Hellinger) distance between two non-negative histograms,
/// normalized to `[0.0, 1.0]`. Returns `None` when either histogram is missing,
/// empty, all-zero, or mismatched in length.
fn histogram_distance(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.len() != b.len() {
        return None;
    }

    let (Some(sum_a), Some(sum_b)) = (normalized_sum(a), normalized_sum(b)) else {
        return None;
    };

    let mut bc = 0.0_f32;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let pa = if va.is_finite() && va > 0.0 {
            va / sum_a
        } else {
            0.0
        };
        let pb = if vb.is_finite() && vb > 0.0 {
            vb / sum_b
        } else {
            0.0
        };
        bc += (pa * pb).sqrt();
    }

    Some((1.0 - bc.clamp(0.0, 1.0)).max(0.0).sqrt())
}

fn height_distance(a: f32, b: f32) -> Option<f32> {
    let a_ok = a.is_finite() && a > 0.0;
    let b_ok = b.is_finite() && b > 0.0;
    (a_ok && b_ok).then(|| ((a - b).abs() / a.max(b).max(1e-6)).clamp(0.0, 1.0))
}

/// Weighted appearance distance emphasizing headgear, lower legs/socks/shoes,
/// and gloves over often-identical black gym torsos.
/// Exact weights: `head 0.40 + legs 0.30 + gloves 0.20 + torso 0.05 + height 0.05`,
/// renormalized across parts present in both embeddings (`1.0` when no parts overlap).
pub fn appearance_distance(a: &AppearanceEmbed, b: &AppearanceEmbed) -> f32 {
    let parts = [
        (WEIGHT_HEAD, histogram_distance(&a.head_lab, &b.head_lab)),
        (WEIGHT_LEGS, histogram_distance(&a.legs_lab, &b.legs_lab)),
        (
            WEIGHT_GLOVES,
            histogram_distance(&a.gloves_lab, &b.gloves_lab),
        ),
        (WEIGHT_TORSO, histogram_distance(&a.torso_lab, &b.torso_lab)),
        (
            WEIGHT_HEIGHT,
            height_distance(a.height_ratio, b.height_ratio),
        ),
    ];

    let mut weighted_sum = 0.0_f32;
    let mut weight_total = 0.0_f32;
    for (w, dist_opt) in parts {
        if let Some(d) = dist_opt {
            weighted_sum += w * d;
            weight_total += w;
        }
    }

    if weight_total <= 0.0 {
        return 1.0;
    }

    (weighted_sum / weight_total).clamp(0.0, 1.0)
}

pub(crate) fn is_usable_embed(emb: &AppearanceEmbed) -> bool {
    normalized_sum(&emb.head_lab).is_some()
        || normalized_sum(&emb.legs_lab).is_some()
        || normalized_sum(&emb.gloves_lab).is_some()
        || normalized_sum(&emb.torso_lab).is_some()
        || (emb.height_ratio.is_finite() && emb.height_ratio > 0.0)
}

fn blend_hist(old: &[f32], new: &[f32], alpha: f32) -> Vec<f32> {
    if new.is_empty() || normalized_sum(new).is_none() {
        return old.to_vec();
    }
    if old.len() != new.len() || normalized_sum(old).is_none() {
        return new.to_vec();
    }
    let keep = 1.0 - alpha;
    old.iter()
        .zip(new.iter())
        .map(|(&o, &n)| {
            let ov = if o.is_finite() && o > 0.0 { o } else { 0.0 };
            let nv = if n.is_finite() && n > 0.0 { n } else { 0.0 };
            keep * ov + alpha * nv
        })
        .collect()
}

pub(crate) fn blend_embed(
    old: &AppearanceEmbed,
    new: &AppearanceEmbed,
    alpha: f32,
) -> AppearanceEmbed {
    let a = alpha.clamp(0.0, 1.0);
    let height_ratio = if new.height_ratio.is_finite() && new.height_ratio > 0.0 {
        if old.height_ratio.is_finite() && old.height_ratio > 0.0 {
            (1.0 - a) * old.height_ratio + a * new.height_ratio
        } else {
            new.height_ratio
        }
    } else {
        old.height_ratio
    };

    AppearanceEmbed {
        head_lab: blend_hist(&old.head_lab, &new.head_lab, a),
        legs_lab: blend_hist(&old.legs_lab, &new.legs_lab, a),
        gloves_lab: blend_hist(&old.gloves_lab, &new.gloves_lab, a),
        torso_lab: blend_hist(&old.torso_lab, &new.torso_lab, a),
        height_ratio,
    }
}

fn srgb_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = [0.0_f32; 256];
        for (i, slot) in arr.iter_mut().enumerate() {
            let s = i as f32 / 255.0;
            *slot = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
        }
        arr
    })
}

const LAB_F_LUT_MAX: f32 = 1.05;
const LAB_F_LUT_LEN: usize = 1025;
const LAB_F_INV_STEP: f32 = 1024.0 / LAB_F_LUT_MAX;

fn lab_f_exact(t: f32) -> f32 {
    const DELTA: f32 = 6.0 / 29.0;
    const DELTA_SQ3: f32 = 3.0 * DELTA * DELTA;
    if t > DELTA * DELTA * DELTA {
        t.cbrt()
    } else {
        t / DELTA_SQ3 + 4.0 / 29.0
    }
}

fn lab_f_lut() -> &'static [f32; LAB_F_LUT_LEN] {
    static LUT: std::sync::OnceLock<[f32; LAB_F_LUT_LEN]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = [0.0_f32; LAB_F_LUT_LEN];
        let step = LAB_F_LUT_MAX / 1024.0;
        for (i, slot) in arr.iter_mut().enumerate() {
            *slot = lab_f_exact(i as f32 * step);
        }
        arr
    })
}

#[inline]
fn lab_f_fast(t: f32, lut: &[f32; LAB_F_LUT_LEN]) -> f32 {
    if !(0.0..=LAB_F_LUT_MAX).contains(&t) {
        return lab_f_exact(t);
    }
    let pos = t * LAB_F_INV_STEP;
    let idx = (pos as usize).min(LAB_F_LUT_LEN - 2);
    let frac = pos - idx as f32;
    let v0 = lut[idx];
    v0 + (lut[idx + 1] - v0) * frac
}

#[inline]
fn rgb_to_lab_fast(
    r: u8,
    g: u8,
    b: u8,
    srgb: &[f32; 256],
    lab_lut: &[f32; LAB_F_LUT_LEN],
) -> (f32, f32, f32) {
    let rl = srgb[r as usize];
    let gl = srgb[g as usize];
    let bl = srgb[b as usize];

    // sRGB -> CIE XYZ (D65)
    let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
    let y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
    let z = (0.0193339 * rl + 0.119_192 * gl + 0.9503041 * bl) / 1.08883;

    let fx = lab_f_fast(x, lab_lut);
    let fy = lab_f_fast(y, lab_lut);
    let fz = lab_f_fast(z, lab_lut);

    let l = (116.0 * fy - 16.0).clamp(0.0, 100.0);
    let a = (500.0 * (fx - fy)).clamp(-128.0, 127.0);
    let b_ch = (200.0 * (fy - fz)).clamp(-128.0, 127.0);
    (l, a, b_ch)
}

#[inline]
fn bin_idx(val: f32, min_v: f32, max_v: f32) -> usize {
    let norm = ((val - min_v) / (max_v - min_v)).clamp(0.0, 0.9999);
    (norm * LAB_BINS_PER_CHANNEL as f32) as usize
}

fn accumulate_lab_box(
    rgb: &[u8],
    width: u32,
    height: u32,
    box_f: [f32; 4],
    hist: &mut [f32; HIST_LEN],
) -> usize {
    if box_f.iter().any(|v| !v.is_finite()) {
        return 0;
    }
    let x1 = box_f[0].floor().max(0.0) as u32;
    let y1 = box_f[1].floor().max(0.0) as u32;
    let x2 = box_f[2].ceil().min(width as f32).max(0.0) as u32;
    let y2 = box_f[3].ceil().min(height as f32).max(0.0) as u32;
    if x2 <= x1 || y2 <= y1 {
        return 0;
    }

    let w_px = x2 - x1;
    let h_px = y2 - y1;
    let stride_x = (w_px / 24).max(1);
    let stride_y = (h_px / 24).max(1);
    let row_stride = width as usize * 3;
    let srgb = srgb_lut();
    let lab_lut = lab_f_lut();
    let mut count = 0usize;

    let mut y = y1;
    while y < y2 {
        let row_start = y as usize * row_stride;
        if row_start >= rgb.len() {
            break;
        }
        let src_row = &rgb[row_start..];
        let mut x = x1;
        while x < x2 {
            let offset = x as usize * 3;
            if offset + 2 < src_row.len() {
                let (l, a, b) = rgb_to_lab_fast(
                    src_row[offset],
                    src_row[offset + 1],
                    src_row[offset + 2],
                    srgb,
                    lab_lut,
                );
                hist[bin_idx(l, 0.0, 100.0)] += 1.0;
                hist[LAB_BINS_PER_CHANNEL + bin_idx(a, LAB_AB_MIN, LAB_AB_MAX)] += 1.0;
                hist[2 * LAB_BINS_PER_CHANNEL + bin_idx(b, LAB_AB_MIN, LAB_AB_MAX)] += 1.0;
                count += 1;
            }
            x = x.saturating_add(stride_x);
        }
        y = y.saturating_add(stride_y);
    }

    count
}

fn accumulate_lab_segment(
    rgb: &[u8],
    width: u32,
    height: u32,
    p1: (f32, f32),
    p2: (f32, f32),
    radius: f32,
    hist: &mut [f32; HIST_LEN],
) -> usize {
    if !p1.0.is_finite()
        || !p1.1.is_finite()
        || !p2.0.is_finite()
        || !p2.1.is_finite()
        || !radius.is_finite()
    {
        return 0;
    }
    let w_i = width as i32;
    let h_i = height as i32;
    if w_i <= 0 || h_i <= 0 {
        return 0;
    }
    let row_stride = width as usize * 3;
    let srgb = srgb_lut();
    let lab_lut = lab_f_lut();
    let rad = (radius.round() as i32).max(2);
    let step = (rad / 2).max(1);
    const SEG_STEPS: usize = 9;
    let mut count = 0usize;

    for s in 0..SEG_STEPS {
        let t = s as f32 / (SEG_STEPS - 1) as f32;
        let cx = (p1.0 + (p2.0 - p1.0) * t).round() as i32;
        let cy = (p1.1 + (p2.1 - p1.1) * t).round() as i32;
        let mut dy = -rad;
        while dy <= rad {
            let yy = cy + dy;
            if yy >= 0 && yy < h_i {
                let row_start = yy as usize * row_stride;
                if row_start < rgb.len() {
                    let src_row = &rgb[row_start..];
                    let mut dx = -rad;
                    while dx <= rad {
                        let xx = cx + dx;
                        if xx >= 0 && xx < w_i {
                            let offset = xx as usize * 3;
                            if offset + 2 < src_row.len() {
                                let (l, a, b) = rgb_to_lab_fast(
                                    src_row[offset],
                                    src_row[offset + 1],
                                    src_row[offset + 2],
                                    srgb,
                                    lab_lut,
                                );
                                hist[bin_idx(l, 0.0, 100.0)] += 1.0;
                                hist[LAB_BINS_PER_CHANNEL + bin_idx(a, LAB_AB_MIN, LAB_AB_MAX)] +=
                                    1.0;
                                hist[2 * LAB_BINS_PER_CHANNEL + bin_idx(b, LAB_AB_MIN, LAB_AB_MAX)] +=
                                    1.0;
                                count += 1;
                            }
                        }
                        dx += step;
                    }
                }
            }
            dy += step;
        }
    }

    count
}

fn finalize_hist(hist: [f32; HIST_LEN], count: usize) -> Vec<f32> {
    if count == 0 {
        return Vec::new();
    }
    let denom = (count * 3) as f32;
    hist.into_iter().map(|v| v / denom).collect()
}

fn average_hist_part<'a, I>(parts: I) -> Vec<f32>
where
    I: IntoIterator<Item = &'a [f32]>,
{
    let mut acc: Vec<f32> = Vec::new();
    let mut count = 0usize;
    for part in parts {
        let Some(sum) = normalized_sum(part) else {
            continue;
        };
        if acc.is_empty() {
            acc = vec![0.0; part.len()];
        }
        if acc.len() != part.len() {
            continue;
        }
        for (dst, &val) in acc.iter_mut().zip(part.iter()) {
            if val.is_finite() && val > 0.0 {
                *dst += val / sum;
            }
        }
        count += 1;
    }
    if count == 0 {
        return Vec::new();
    }
    let inv = 1.0 / count as f32;
    for dst in &mut acc {
        *dst *= inv;
    }
    acc
}

/// Averages valid per-part normalized appearance histograms across clean samples
/// and computes the median `height_ratio`.
pub(crate) fn average_embeds(embeds: &[&AppearanceEmbed]) -> Option<AppearanceEmbed> {
    if embeds.is_empty() {
        return None;
    }
    let mut heights: Vec<f32> = embeds
        .iter()
        .map(|e| e.height_ratio)
        .filter(|h| h.is_finite() && *h > 0.0)
        .collect();
    let height_ratio = if heights.is_empty() {
        0.0
    } else {
        heights.sort_by(|a, b| a.total_cmp(b));
        let mid = heights.len() / 2;
        if heights.len().is_multiple_of(2) {
            0.5 * (heights[mid - 1] + heights[mid])
        } else {
            heights[mid]
        }
    };
    let avg = AppearanceEmbed {
        head_lab: average_hist_part(embeds.iter().map(|e| e.head_lab.as_slice())),
        legs_lab: average_hist_part(embeds.iter().map(|e| e.legs_lab.as_slice())),
        gloves_lab: average_hist_part(embeds.iter().map(|e| e.gloves_lab.as_slice())),
        torso_lab: average_hist_part(embeds.iter().map(|e| e.torso_lab.as_slice())),
        height_ratio,
    };
    is_usable_embed(&avg).then_some(avg)
}

fn valid_kpt(k: &Keypoint) -> Option<(f32, f32)> {
    (k.x.is_finite() && k.y.is_finite() && k.conf.is_finite() && k.conf >= KPT_CONF_THRESH)
        .then_some((k.x, k.y))
}

fn box_from_kpts(kpts: &[Keypoint], indices: &[usize], pad_x: f32, pad_y: f32) -> Option<[f32; 4]> {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut found = false;

    for &idx in indices {
        if let Some((x, y)) = valid_kpt(&kpts[idx]) {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
            found = true;
        }
    }

    found.then_some([min_x - pad_x, min_y - pad_y, max_x + pad_x, max_y + pad_y])
}

/// Extracts part-weighted CIE LAB color histograms from an RGB24 frame for a detected person.
/// Uses tight headgear crown crops and limb-aligned knee-to-ankle sampling to exclude background.
pub fn extract_appearance_embed(
    rgb: &[u8],
    width: u32,
    height: u32,
    person: &DetectedPerson,
) -> AppearanceEmbed {
    let empty = AppearanceEmbed {
        head_lab: Vec::new(),
        legs_lab: Vec::new(),
        gloves_lab: Vec::new(),
        torso_lab: Vec::new(),
        height_ratio: 0.0,
    };

    if width == 0 || height == 0 {
        return empty;
    }
    let Some(expected_len) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
    else {
        return empty;
    };
    if rgb.len() < expected_len {
        return empty;
    }

    let [bx1, by1, bx2, by2] = person.bbox;
    if person.bbox.iter().any(|v| !v.is_finite()) || bx2 <= bx1 || by2 <= by1 {
        return empty;
    }

    let bw = bx2 - bx1;
    let bh = by2 - by1;
    let height_ratio = (bh / height as f32).clamp(0.0, 1.0);

    // Tight head / headgear crown crop minimizing dark background bleed
    let head_box = {
        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        let mut n = 0usize;
        for idx in [0usize, 1, 2, 3, 4] {
            if let Some((x, y)) = valid_kpt(&person.kpts[idx]) {
                sx += x;
                sy += y;
                n += 1;
            }
        }
        if n > 0 {
            let hcx = sx / n as f32;
            let hcy = sy / n as f32 - bh * 0.02;
            let hr = (bh * 0.075).max(4.0);
            [hcx - hr, hcy - hr, hcx + hr, hcy + hr]
        } else {
            [bx1 + bw * 0.28, by1, bx2 - bw * 0.28, by1 + bh * 0.18]
        }
    };
    let mut head_hist = [0.0_f32; HIST_LEN];
    let head_cnt = accumulate_lab_box(rgb, width, height, head_box, &mut head_hist);

    // Limb-aligned calves / socks / boxing shoes sampling along knee->ankle segments
    // (avoids sampling ring canvas between the legs).
    let mut legs_hist = [0.0_f32; HIST_LEN];
    let mut legs_cnt = 0usize;
    let leg_rad = (bh * 0.032).max(2.5);
    let mut sampled_segment = false;
    for (k_idx, a_idx) in [(13_usize, 15_usize), (14_usize, 16_usize)] {
        if let (Some(knee), Some(ankle)) = (
            valid_kpt(&person.kpts[k_idx]),
            valid_kpt(&person.kpts[a_idx]),
        ) {
            let dx = ankle.0 - knee.0;
            let dy = ankle.1 - knee.1;
            let len = dx.hypot(dy);
            let end_pt = if len > 1e-3 {
                let ext = bh * 0.03;
                (ankle.0 + (dx / len) * ext, ankle.1 + (dy / len) * ext)
            } else {
                ankle
            };
            legs_cnt += accumulate_lab_segment(
                rgb,
                width,
                height,
                knee,
                end_pt,
                leg_rad,
                &mut legs_hist,
            );
            sampled_segment = true;
        }
    }
    if !sampled_segment {
        let legs_box = [bx1 + bw * 0.15, by1 + bh * 0.68, bx2 - bw * 0.15, by2];
        legs_cnt = accumulate_lab_box(rgb, width, height, legs_box, &mut legs_hist);
    }

    // Gloves crop around left/right wrist keypoints (indices 9, 10)
    let mut gloves_hist = [0.0_f32; HIST_LEN];
    let mut gloves_cnt = 0usize;
    let glove_r = (bh * 0.065).max(4.0);
    for idx in [9_usize, 10] {
        if let Some((wx, wy)) = valid_kpt(&person.kpts[idx]) {
            gloves_cnt += accumulate_lab_box(
                rgb,
                width,
                height,
                [wx - glove_r, wy - glove_r, wx + glove_r, wy + glove_r],
                &mut gloves_hist,
            );
        }
    }

    // Tight torso crop (shoulders to hips)
    let torso_box = box_from_kpts(&person.kpts, &[5, 6, 11, 12], bw * 0.02, bh * 0.02).unwrap_or([
        bx1 + bw * 0.2,
        by1 + bh * 0.22,
        bx2 - bw * 0.2,
        by1 + bh * 0.60,
    ]);
    let mut torso_hist = [0.0_f32; HIST_LEN];
    let torso_cnt = accumulate_lab_box(rgb, width, height, torso_box, &mut torso_hist);

    AppearanceEmbed {
        head_lab: finalize_hist(head_hist, head_cnt),
        legs_lab: finalize_hist(legs_hist, legs_cnt),
        gloves_lab: finalize_hist(gloves_hist, gloves_cnt),
        torso_lab: finalize_hist(torso_hist, torso_cnt),
        height_ratio,
    }
}
