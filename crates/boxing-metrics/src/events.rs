use std::collections::BTreeMap;

use boxing_domain::{
    ConfidenceLevel, Corner, DetectedPerson, KeyEvent, Keypoint, Point2D, PoseFrame, PunchType,
    RingCalibration, RoundMetrics, RoundSegment,
};

use crate::fatigue::{compute_fatigue_deltas, FATIGUE_DROP_WARN_PCT};
use crate::homography::{Homography, DEFAULT_RING_HEIGHT_M, DEFAULT_RING_WIDTH_M};
use crate::scoring::{compute_scores, ScoreInputs};
use crate::stance::{effective_kpts, estimate_stance, is_valid_kpt, Stance};

const NOSE: usize = 0;
const LEFT_EYE: usize = 1;
const RIGHT_EYE: usize = 2;
const LEFT_EAR: usize = 3;
const RIGHT_EAR: usize = 4;
const LEFT_SHOULDER: usize = 5;
const RIGHT_SHOULDER: usize = 6;
const LEFT_ELBOW: usize = 7;
const RIGHT_ELBOW: usize = 8;
const LEFT_WRIST: usize = 9;
const RIGHT_WRIST: usize = 10;
const LEFT_HIP: usize = 11;
const RIGHT_HIP: usize = 12;
const LEFT_ANKLE: usize = 15;
const RIGHT_ANKLE: usize = 16;

const STANDARD_BOXER_HEIGHT_M: f32 = 1.75;
const MIN_PUNCH_INTERVAL_MS: u64 = 180;
const GUARD_DROP_MIN_MS: u64 = 120;
const RECOIL_DELAY_MS: u64 = 350;
const NEAR_EXCHANGE_EXPAND: f32 = 1.20;
const NEAR_EXCHANGE_WINDOW_MS: u64 = 200;
const EVASION_PRE_MS: u64 = 100;
const EVASION_POST_MS: u64 = 300;
const EXPOSURE_PRE_MS: u64 = 100;
const EXPOSURE_POST_MS: u64 = 200;
const EVASION_HEAD_SHIFT_RATIO: f32 = 0.11;
const MAX_SLIP_OPP_DIST_BH: f32 = 1.25;
const MAX_SLIP_OPP_DIST_M: f32 = 2.20;
const COMBO_MAX_GAP_MS: u64 = 900;
const CORNER_MARGIN_FRAC: f32 = 0.15;
const CORNER_TRAPPED_MIN_MS: u64 = 500;
const CENTER_MIN_FRAC: f32 = 0.25;
const CENTER_MAX_FRAC: f32 = 0.75;
const PRE_WINDOW_MS: u64 = 500;
const PUNCH_BACK_SEARCH_MS: u64 = 600;
const PUNCH_RECOIL_SEARCH_MS: u64 = 1000;
const MAX_RECOIL_GAP_MS: u64 = 350;
const MIN_EXT_PROMINENCE: f32 = 0.10;
const MIN_PEAK_EXT: f32 = 0.21;
const MIN_SPEED_CALIBRATED_MPS: f32 = 1.65;
const MIN_SPEED_UNCALIBRATED: f32 = 0.95;
const MIN_EGO_SPEED_CALIBRATED_MPS: f32 = 0.78;
const MIN_EGO_SPEED_UNCALIBRATED: f32 = 0.45;
const MIN_PUNCH_WRIST_CONF: f32 = 0.45;
const MIN_PUNCH_SHOULDER_CONF: f32 = 0.35;
const MAX_FRAME_STEP_MS: u64 = 450;
const MAX_TORSO_JUMP_RATIO: f32 = 0.45;
const MAX_PUNCH_OPP_DIST_BH: f32 = 1.35;
const MAX_PUNCH_OPP_DIST_M: f32 = 2.65;
const MIN_TOWARD_OPP_COS: f32 = 0.15;
const RANGE_CLOSE_M: f32 = 0.9;
const RANGE_MID_M: f32 = 1.6;
const SPEED_UNIT_MPS: &str = "m/s";
const SPEED_UNIT_BODY_HEIGHT: &str = "체고/s";

#[derive(Debug, Clone, PartialEq)]
pub struct MetricsOutput {
    pub round_metrics: Vec<RoundMetrics>,
    pub key_events: Vec<KeyEvent>,
    pub heatmap_grid_red: [[u32; 6]; 6],
    pub heatmap_grid_blue: [[u32; 6]; 6],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArmSide {
    Left,
    Right,
}

impl ArmSide {
    fn joints(self) -> (usize, usize, usize) {
        match self {
            ArmSide::Left => (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
            ArmSide::Right => (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
        }
    }

    fn opposite(self) -> Self {
        match self {
            ArmSide::Left => ArmSide::Right,
            ArmSide::Right => ArmSide::Left,
        }
    }
}

#[derive(Debug, Clone)]
struct FighterSample {
    pts_ms: u64,
    kpts: [Keypoint; 17],
    bbox: [f32; 4],
    avg_kpt_conf: f32,
    body_height_px: f32,
    floor_raw: Option<Point2D>,
    ring_pt: Option<Point2D>,
    head_center: Option<Point2D>,
    hip_mid: Option<Point2D>,
}

#[derive(Debug, Clone)]
struct PunchEvent {
    side: ArmSide,
    punch_type: PunchType,
    start_ms: u64,
    peak_ms: u64,
    end_ms: u64,
    peak_ext: f32,
    peak_speed: f32,
    recoil_ms: f32,
    recoil_observed: bool,
    peak_wrist: Point2D,
}

#[derive(Debug, Clone)]
struct RawKeyEvent {
    round_id: String,
    corner: Corner,
    event_type: &'static str,
    start_ms: u64,
    end_ms: u64,
    peak_ms: u64,
    metric_value: f32,
    severity: &'static str,
    summary_hint: String,
}

struct FloorMapper {
    homography: Option<Homography>,
    width_m: f32,
    height_m: f32,
    min_x: f32,
    min_y: f32,
    span_x: f32,
    span_y: f32,
}

impl FloorMapper {
    fn new(frames: &[PoseFrame], calib: Option<&RingCalibration>) -> Self {
        if let Some(c) = calib {
            if let Ok(h) = Homography::from_calibration(c) {
                return Self {
                    homography: Some(h),
                    width_m: c.width_m,
                    height_m: c.height_m,
                    min_x: 0.0,
                    min_y: 0.0,
                    span_x: 1.0,
                    span_y: 1.0,
                };
            }
        }

        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for f in frames {
            for p in f.persons.iter().filter(|p| p.corner.is_some()) {
                if let Some(pt) = floor_point(p, effective_kpts(p)) {
                    min_x = min_x.min(pt.x);
                    max_x = max_x.max(pt.x);
                    min_y = min_y.min(pt.y);
                    max_y = max_y.max(pt.y);
                }
            }
        }

        let (min_x, max_x, min_y, max_y) = if min_x.is_finite() {
            (min_x, max_x, min_y, max_y)
        } else {
            (0.0, 1.0, 0.0, 1.0)
        };
        Self {
            homography: None,
            width_m: DEFAULT_RING_WIDTH_M,
            height_m: DEFAULT_RING_HEIGHT_M,
            min_x,
            min_y,
            span_x: max_x - min_x,
            span_y: max_y - min_y,
        }
    }

    fn is_calibrated(&self) -> bool {
        self.homography.is_some()
    }

    fn speed_unit(&self) -> &'static str {
        if self.is_calibrated() {
            SPEED_UNIT_MPS
        } else {
            SPEED_UNIT_BODY_HEIGHT
        }
    }

    fn map_to_ring(&self, raw: Point2D) -> Option<Point2D> {
        if let Some(h) = &self.homography {
            return h.project(raw);
        }
        let nx = if self.span_x > 1e-3 {
            ((raw.x - self.min_x) / self.span_x).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let ny = if self.span_y > 1e-3 {
            ((raw.y - self.min_y) / self.span_y).clamp(0.0, 1.0)
        } else {
            0.5
        };
        Some(Point2D {
            x: nx * self.width_m,
            y: ny * self.height_m,
        })
    }

    fn heatmap_cell(&self, ring_pt: Point2D) -> (usize, usize) {
        let col = ((ring_pt.x / self.width_m) * 6.0)
            .floor()
            .clamp(0.0, 5.0) as usize;
        let row = ((ring_pt.y / self.height_m) * 6.0)
            .floor()
            .clamp(0.0, 5.0) as usize;
        (row, col)
    }

    fn is_center(&self, pt: Point2D) -> bool {
        pt.x >= self.width_m * CENTER_MIN_FRAC
            && pt.x <= self.width_m * CENTER_MAX_FRAC
            && pt.y >= self.height_m * CENTER_MIN_FRAC
            && pt.y <= self.height_m * CENTER_MAX_FRAC
    }

    fn is_corner_trapped(&self, pt: Point2D) -> bool {
        pt.x < self.width_m * CORNER_MARGIN_FRAC
            || pt.x > self.width_m * (1.0 - CORNER_MARGIN_FRAC)
            || pt.y < self.height_m * CORNER_MARGIN_FRAC
            || pt.y > self.height_m * (1.0 - CORNER_MARGIN_FRAC)
    }
}

struct CornerAnalysis {
    metrics: RoundMetrics,
    events: Vec<RawKeyEvent>,
}

/// Computes round metrics, key coaching events, fatigue curves, and 6x6 floor
/// heatmaps from pose frames. Assumes `person.corner` already reflects any
/// round-level corner swaps performed upstream.
pub fn compute_session_metrics(
    frames: &[PoseFrame],
    rounds: &[RoundSegment],
    calib: Option<&RingCalibration>,
) -> MetricsOutput {
    let mut heatmap_grid_red = [[0u32; 6]; 6];
    let mut heatmap_grid_blue = [[0u32; 6]; 6];

    if rounds.is_empty() {
        return MetricsOutput {
            round_metrics: Vec::new(),
            key_events: Vec::new(),
            heatmap_grid_red,
            heatmap_grid_blue,
        };
    }

    let mut sorted_frames: Vec<&PoseFrame> = frames.iter().collect();
    sorted_frames.sort_by_key(|f| (f.pts_ms, f.frame_idx));

    let mut sorted_rounds: Vec<&RoundSegment> = rounds.iter().collect();
    sorted_rounds.sort_by(|a, b| a.start_ms.cmp(&b.start_ms).then_with(|| a.id.cmp(&b.id)));

    let mapper = FloorMapper::new(frames, calib);
    let stance_red = estimate_stance(frames, Corner::Red);
    let stance_blue = estimate_stance(frames, Corner::Blue);

    let mut round_order = BTreeMap::new();
    let mut round_metrics = Vec::with_capacity(sorted_rounds.len() * 2);
    let mut raw_events = Vec::new();

    for (ri, round) in sorted_rounds.iter().enumerate() {
        round_order.insert(round.id.clone(), round.round_number);
        let next_start = sorted_rounds.get(ri + 1).map(|r| r.start_ms);

        let r_frames: Vec<&PoseFrame> = sorted_frames
            .iter()
            .copied()
            .filter(|f| {
                f.pts_ms >= round.start_ms
                    && match next_start {
                        Some(ns) if ns == round.end_ms => f.pts_ms < round.end_ms,
                        _ => f.pts_ms <= round.end_ms,
                    }
            })
            .collect();

        let red_samples = extract_samples(&r_frames, Corner::Red, &mapper);
        let blue_samples = extract_samples(&r_frames, Corner::Blue, &mapper);

        for s in &red_samples {
            if let Some(pt) = s.ring_pt {
                let (r, c) = mapper.heatmap_cell(pt);
                heatmap_grid_red[r][c] += 1;
            }
        }
        for s in &blue_samples {
            if let Some(pt) = s.ring_pt {
                let (r, c) = mapper.heatmap_cell(pt);
                heatmap_grid_blue[r][c] += 1;
            }
        }

        let red_punches =
            detect_punches(&red_samples, &blue_samples, stance_red, mapper.is_calibrated());
        let blue_punches =
            detect_punches(&blue_samples, &red_samples, stance_blue, mapper.is_calibrated());
        let red_near_hits = detect_near_exchange_hits(&red_punches, &red_samples, &blue_samples);
        let blue_near_hits = detect_near_exchange_hits(&blue_punches, &blue_samples, &red_samples);

        let red_analysis = analyze_corner(
            round,
            r_frames.len(),
            Corner::Red,
            &red_samples,
            &blue_samples,
            &red_punches,
            &red_near_hits,
            &blue_punches,
            &blue_near_hits,
            &mapper,
        );
        let blue_analysis = analyze_corner(
            round,
            r_frames.len(),
            Corner::Blue,
            &blue_samples,
            &red_samples,
            &blue_punches,
            &blue_near_hits,
            &red_punches,
            &red_near_hits,
            &mapper,
        );

        round_metrics.push(red_analysis.metrics);
        round_metrics.push(blue_analysis.metrics);
        raw_events.extend(red_analysis.events);
        raw_events.extend(blue_analysis.events);
    }

    // Sort metrics deterministically by (round_number, round_id, corner).
    round_metrics.sort_by(|a, b| {
        let ra = round_order.get(&a.round_id).copied().unwrap_or(u32::MAX);
        let rb = round_order.get(&b.round_id).copied().unwrap_or(u32::MAX);
        ra.cmp(&rb)
            .then_with(|| a.round_id.cmp(&b.round_id))
            .then_with(|| corner_rank(a.corner).cmp(&corner_rank(b.corner)))
    });

    compute_fatigue_deltas(&mut round_metrics, &round_order);

    // Emit fatigue_drop warning events for later rounds showing >= 15% speed drop.
    let round_bounds: BTreeMap<&str, (u64, u64)> = sorted_rounds
        .iter()
        .map(|r| (r.id.as_str(), (r.start_ms, r.end_ms)))
        .collect();
    for rm in &round_metrics {
        if let Some(delta) = rm.fatigue_delta_pct {
            if delta <= FATIGUE_DROP_WARN_PCT {
                let (start_ms, end_ms) = round_bounds
                    .get(rm.round_id.as_str())
                    .copied()
                    .unwrap_or((0, 0));
                raw_events.push(RawKeyEvent {
                    round_id: rm.round_id.clone(),
                    corner: rm.corner,
                    event_type: "fatigue_drop",
                    start_ms,
                    end_ms,
                    peak_ms: start_ms.saturating_add((end_ms.saturating_sub(start_ms)) / 2),
                    metric_value: delta,
                    severity: if delta <= -25.0 { "high" } else { "medium" },
                    summary_hint: format!("1라운드 대비 펀치 속도 {:.1}% 저하", delta),
                });
            }
        }
    }

    let key_events = finalize_events(raw_events);

    MetricsOutput {
        round_metrics,
        key_events,
        heatmap_grid_red,
        heatmap_grid_blue,
    }
}

fn corner_rank(c: Corner) -> u8 {
    match c {
        Corner::Red => 0,
        Corner::Blue => 1,
    }
}

fn corner_slug(c: Corner) -> &'static str {
    match c {
        Corner::Red => "red",
        Corner::Blue => "blue",
    }
}

fn finalize_events(mut raw: Vec<RawKeyEvent>) -> Vec<KeyEvent> {
    raw.sort_by(|a, b| {
        a.round_id
            .cmp(&b.round_id)
            .then_with(|| corner_rank(a.corner).cmp(&corner_rank(b.corner)))
            .then_with(|| a.start_ms.cmp(&b.start_ms))
            .then_with(|| a.peak_ms.cmp(&b.peak_ms))
            .then_with(|| a.event_type.cmp(b.event_type))
            .then_with(|| a.end_ms.cmp(&b.end_ms))
    });

    let mut counters: BTreeMap<(String, u8), usize> = BTreeMap::new();
    raw.into_iter()
        .map(|ev| {
            let key = (ev.round_id.clone(), corner_rank(ev.corner));
            let idx = counters.entry(key).or_insert(0);
            let id = format!("{}-{}-{:04}", ev.round_id, corner_slug(ev.corner), *idx);
            *idx += 1;
            KeyEvent {
                id,
                round_id: ev.round_id,
                corner: ev.corner,
                event_type: ev.event_type.to_string(),
                start_ms: ev.start_ms,
                end_ms: ev.end_ms,
                peak_ms: ev.peak_ms,
                metric_value: ev.metric_value,
                severity: ev.severity.to_string(),
                summary_hint: ev.summary_hint,
                keyframe_path: None,
            }
        })
        .collect()
}

fn dist(a: Point2D, b: Point2D) -> f32 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt()
}

fn kpt_pt(k: &Keypoint) -> Point2D {
    Point2D { x: k.x, y: k.y }
}

fn floor_point(person: &DetectedPerson, kpts: &[Keypoint; 17]) -> Option<Point2D> {
    if is_valid_kpt(&kpts[LEFT_ANKLE]) && is_valid_kpt(&kpts[RIGHT_ANKLE]) {
        return Some(Point2D {
            x: (kpts[LEFT_ANKLE].x + kpts[RIGHT_ANKLE].x) * 0.5,
            y: (kpts[LEFT_ANKLE].y + kpts[RIGHT_ANKLE].y) * 0.5,
        });
    }
    if person.bbox.iter().all(|v| v.is_finite()) && person.bbox[2] > person.bbox[0] && person.bbox[3] > person.bbox[1] {
        return Some(Point2D {
            x: (person.bbox[0] + person.bbox[2]) * 0.5,
            y: person.bbox[3],
        });
    }
    None
}

fn body_height_px(bbox: [f32; 4], kpts: &[Keypoint; 17]) -> f32 {
    if bbox.iter().all(|v| v.is_finite()) && bbox[3] > bbox[1] {
        return (bbox[3] - bbox[1]).max(1e-3);
    }
    let ys: Vec<f32> = kpts
        .iter()
        .filter(|k| is_valid_kpt(k))
        .map(|k| k.y)
        .collect();
    if ys.len() >= 2 {
        let min_y = ys.iter().copied().fold(f32::INFINITY, f32::min);
        let max_y = ys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        return (max_y - min_y).max(1e-3);
    }
    1.0
}

fn head_center(kpts: &[Keypoint; 17]) -> Option<Point2D> {
    if is_valid_kpt(&kpts[NOSE]) {
        return Some(kpt_pt(&kpts[NOSE]));
    }
    let head_idxs = [LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR];
    let valid: Vec<Point2D> = head_idxs
        .iter()
        .filter(|&&i| is_valid_kpt(&kpts[i]))
        .map(|&i| kpt_pt(&kpts[i]))
        .collect();
    if !valid.is_empty() {
        let n = valid.len() as f32;
        return Some(Point2D {
            x: valid.iter().map(|p| p.x).sum::<f32>() / n,
            y: valid.iter().map(|p| p.y).sum::<f32>() / n,
        });
    }
    None
}

fn hip_midpoint(kpts: &[Keypoint; 17]) -> Option<Point2D> {
    if is_valid_kpt(&kpts[LEFT_HIP]) && is_valid_kpt(&kpts[RIGHT_HIP]) {
        return Some(Point2D {
            x: (kpts[LEFT_HIP].x + kpts[RIGHT_HIP].x) * 0.5,
            y: (kpts[LEFT_HIP].y + kpts[RIGHT_HIP].y) * 0.5,
        });
    }
    None
}

fn extract_samples(
    frames: &[&PoseFrame],
    corner: Corner,
    mapper: &FloorMapper,
) -> Vec<FighterSample> {
    let mut out = Vec::new();
    for frame in frames {
        let Some(person) = frame.persons.iter().find(|p| p.corner == Some(corner)) else {
            continue;
        };
        let kpts = *effective_kpts(person);
        let floor_raw = floor_point(person, &kpts);
        let ring_pt = floor_raw.and_then(|raw| mapper.map_to_ring(raw));
        let avg_kpt_conf = kpts
            .iter()
            .map(|k| if k.conf.is_finite() { k.conf } else { 0.0 })
            .sum::<f32>()
            / 17.0;

        out.push(FighterSample {
            pts_ms: frame.pts_ms,
            bbox: person.bbox,
            avg_kpt_conf,
            body_height_px: body_height_px(person.bbox, &kpts),
            floor_raw,
            ring_pt,
            head_center: head_center(&kpts),
            hip_mid: hip_midpoint(&kpts),
            kpts,
        });
    }
    out
}

fn sample_body_center(sample: &FighterSample) -> Option<Point2D> {
    if let Some(hip) = sample.hip_mid {
        return Some(hip);
    }
    if sample.bbox.iter().all(|v| v.is_finite())
        && sample.bbox[2] > sample.bbox[0]
        && sample.bbox[3] > sample.bbox[1]
    {
        return Some(Point2D {
            x: (sample.bbox[0] + sample.bbox[2]) * 0.5,
            y: (sample.bbox[1] + sample.bbox[3]) * 0.5,
        });
    }
    None
}

fn has_body_jump(prev: &FighterSample, curr: &FighterSample, max_ratio: f32) -> bool {
    if let (Some(c0), Some(c1)) = (sample_body_center(prev), sample_body_center(curr)) {
        let avg_h = ((prev.body_height_px + curr.body_height_px) * 0.5).max(1e-3);
        return dist(c0, c1) / avg_h > max_ratio;
    }
    false
}

fn wrist_speed(
    prev: &FighterSample,
    curr: &FighterSample,
    wrist_idx: usize,
    calibrated: bool,
) -> Option<f32> {
    let dt_ms = curr.pts_ms.saturating_sub(prev.pts_ms);
    if dt_ms == 0 || dt_ms > MAX_FRAME_STEP_MS {
        return None;
    }
    let dt_s = dt_ms as f32 / 1000.0;
    let k0 = &prev.kpts[wrist_idx];
    let k1 = &curr.kpts[wrist_idx];
    if !is_valid_kpt(k0) || !is_valid_kpt(k1) {
        return None;
    }
    let disp_px = dist(kpt_pt(k0), kpt_pt(k1));
    let avg_h = ((prev.body_height_px + curr.body_height_px) * 0.5).max(1e-3);
    let body_heights_per_s = disp_px / avg_h / dt_s;
    if calibrated {
        Some(body_heights_per_s * STANDARD_BOXER_HEIGHT_M)
    } else {
        Some(body_heights_per_s)
    }
}

fn wrist_ego_speed(
    prev: &FighterSample,
    curr: &FighterSample,
    sh_idx: usize,
    wr_idx: usize,
    calibrated: bool,
) -> Option<f32> {
    let dt_ms = curr.pts_ms.saturating_sub(prev.pts_ms);
    if dt_ms == 0 || dt_ms > MAX_FRAME_STEP_MS {
        return None;
    }
    if has_body_jump(prev, curr, MAX_TORSO_JUMP_RATIO) {
        return None;
    }
    let dt_s = dt_ms as f32 / 1000.0;
    let (s0, w0) = (&prev.kpts[sh_idx], &prev.kpts[wr_idx]);
    let (s1, w1) = (&curr.kpts[sh_idx], &curr.kpts[wr_idx]);
    if !is_valid_kpt(s0) || !is_valid_kpt(w0) || !is_valid_kpt(s1) || !is_valid_kpt(w1) {
        return None;
    }
    let r0 = Point2D {
        x: w0.x - s0.x,
        y: w0.y - s0.y,
    };
    let r1 = Point2D {
        x: w1.x - s1.x,
        y: w1.y - s1.y,
    };
    let avg_h = ((prev.body_height_px + curr.body_height_px) * 0.5).max(1e-3);
    let body_heights_per_s = dist(r0, r1) / avg_h / dt_s;
    if calibrated {
        Some(body_heights_per_s * STANDARD_BOXER_HEIGHT_M)
    } else {
        Some(body_heights_per_s)
    }
}

fn arm_extension(sample: &FighterSample, side: ArmSide) -> Option<f32> {
    let (sh, _, wr) = side.joints();
    if !is_valid_kpt(&sample.kpts[sh]) || !is_valid_kpt(&sample.kpts[wr]) {
        return None;
    }
    Some(dist(kpt_pt(&sample.kpts[sh]), kpt_pt(&sample.kpts[wr])) / sample.body_height_px)
}

fn elbow_angle_deg(sample: &FighterSample, side: ArmSide) -> Option<f32> {
    let (sh, el, wr) = side.joints();
    if !is_valid_kpt(&sample.kpts[sh])
        || !is_valid_kpt(&sample.kpts[el])
        || !is_valid_kpt(&sample.kpts[wr])
    {
        return None;
    }
    let s = kpt_pt(&sample.kpts[sh]);
    let e = kpt_pt(&sample.kpts[el]);
    let w = kpt_pt(&sample.kpts[wr]);
    let v1 = (s.x - e.x, s.y - e.y);
    let v2 = (w.x - e.x, w.y - e.y);
    let n1 = (v1.0 * v1.0 + v1.1 * v1.1).sqrt();
    let n2 = (v2.0 * v2.0 + v2.1 * v2.1).sqrt();
    if n1 < 1e-4 || n2 < 1e-4 {
        return None;
    }
    let cos_a = ((v1.0 * v2.0 + v1.1 * v2.1) / (n1 * n2)).clamp(-1.0, 1.0);
    Some(cos_a.acos().to_degrees())
}

fn baseline_extension(exts: &[Option<f32>]) -> f32 {
    let mut vals: Vec<f32> = exts.iter().filter_map(|&e| e).collect();
    if vals.is_empty() {
        return 0.12;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((vals.len() - 1) as f32 * 0.25).round() as usize;
    vals[idx].clamp(0.05, 0.28)
}

fn detect_punches(
    samples: &[FighterSample],
    opp_samples: &[FighterSample],
    stance: Stance,
    calibrated: bool,
) -> Vec<PunchEvent> {
    if samples.len() < 3 {
        return Vec::new();
    }
    let min_speed = if calibrated {
        MIN_SPEED_CALIBRATED_MPS
    } else {
        MIN_SPEED_UNCALIBRATED
    };
    let min_ego_speed = if calibrated {
        MIN_EGO_SPEED_CALIBRATED_MPS
    } else {
        MIN_EGO_SPEED_UNCALIBRATED
    };
    let lead_side = match stance {
        Stance::Southpaw => ArmSide::Right,
        Stance::Orthodox | Stance::Unknown => ArmSide::Left,
    };

    let mut candidates = Vec::new();
    for side in [ArmSide::Left, ArmSide::Right] {
        let (sh_idx, _, wr_idx) = side.joints();
        let exts: Vec<Option<f32>> = samples.iter().map(|s| arm_extension(s, side)).collect();
        let base_ext = baseline_extension(&exts);
        let speeds: Vec<f32> = (0..samples.len())
            .map(|i| {
                if i == 0 || has_body_jump(&samples[i - 1], &samples[i], MAX_TORSO_JUMP_RATIO) {
                    0.0
                } else {
                    wrist_speed(&samples[i - 1], &samples[i], wr_idx, calibrated).unwrap_or(0.0)
                }
            })
            .collect();
        let ego_speeds: Vec<f32> = (0..samples.len())
            .map(|i| {
                if i == 0 {
                    0.0
                } else {
                    wrist_ego_speed(&samples[i - 1], &samples[i], sh_idx, wr_idx, calibrated)
                        .unwrap_or(0.0)
                }
            })
            .collect();

        let mut i = 1usize;
        while i + 1 < samples.len() {
            let (Some(prev_e), Some(curr_e)) = (exts[i - 1], exts[i]) else {
                i += 1;
                continue;
            };
            if curr_e <= prev_e {
                i += 1;
                continue;
            }

            // Handle flat plateaus by scanning until extension strictly drops.
            let mut j = i;
            while j + 1 < samples.len() && exts[j + 1] == Some(curr_e) {
                j += 1;
            }
            let is_peak = j + 1 < samples.len()
                && exts[j + 1].is_some_and(|next_e| curr_e > next_e);
            if !is_peak {
                i = j + 1;
                continue;
            }

            // Choose index inside plateau with highest ego-motion wrist speed.
            let peak_idx = (i..=j)
                .max_by(|&a, &b| {
                    ego_speeds[a]
                        .total_cmp(&ego_speeds[b])
                        .then_with(|| speeds[a].total_cmp(&speeds[b]))
                        .then_with(|| b.cmp(&a))
                })
                .unwrap_or(i);
            let peak_sample = &samples[peak_idx];
            let peak_ms = peak_sample.pts_ms;
            let peak_ext = curr_e;

            if peak_sample.kpts[wr_idx].conf < MIN_PUNCH_WRIST_CONF
                || peak_sample.kpts[sh_idx].conf < MIN_PUNCH_SHOULDER_CONF
                || peak_ext < MIN_PEAK_EXT
            {
                i = j + 1;
                continue;
            }

            // Find minimum extension and peak world/ego speeds inside pre-window.
            let mut min_pre = peak_ext;
            let mut peak_speed = 0.0f32;
            let mut peak_ego_speed = 0.0f32;
            let mut k = peak_idx;
            while k > 0 && peak_ms.saturating_sub(samples[k].pts_ms) <= PRE_WINDOW_MS {
                k -= 1;
                if let Some(e) = exts[k] {
                    min_pre = min_pre.min(e);
                }
                peak_speed = peak_speed.max(speeds[k + 1]);
                peak_ego_speed = peak_ego_speed.max(ego_speeds[k + 1]);
            }

            let prominence = peak_ext - min_pre;
            if prominence >= MIN_EXT_PROMINENCE
                && peak_speed >= min_speed
                && peak_ego_speed >= min_ego_speed
                && !is_downward_hanging_arm(peak_sample, side)
            {
                // Opponent engagement & punch direction gate.
                let opp_opt =
                    nearest_sample_at(opp_samples, peak_ms).filter(|o| o.pts_ms.abs_diff(peak_ms) <= 600);
                if let Some(opp) = opp_opt {
                    if let (Some(pc), Some(oc)) =
                        (sample_body_center(peak_sample), sample_body_center(opp))
                    {
                        let avg_h =
                            ((peak_sample.body_height_px + opp.body_height_px) * 0.5).max(1e-3);
                        let opp_dist_bh = dist(pc, oc) / avg_h;
                        if opp_dist_bh > MAX_PUNCH_OPP_DIST_BH {
                            i = j + 1;
                            continue;
                        }
                        if calibrated {
                            if let (Some(rp0), Some(rp1)) = (peak_sample.ring_pt, opp.ring_pt) {
                                if dist(rp0, rp1) > MAX_PUNCH_OPP_DIST_M {
                                    i = j + 1;
                                    continue;
                                }
                            }
                        }
                        if opp_dist_bh >= 0.45 {
                            let sh = kpt_pt(&peak_sample.kpts[sh_idx]);
                            let wr = kpt_pt(&peak_sample.kpts[wr_idx]);
                            let vw = (wr.x - sh.x, wr.y - sh.y);
                            let vo = (oc.x - sh.x, oc.y - sh.y);
                            let nw = vw.0.hypot(vw.1);
                            let no = vo.0.hypot(vo.1);
                            if nw > 1e-3 && no > 1e-3 {
                                let toward_cos = (vw.0 * vo.0 + vw.1 * vo.1) / (nw * no);
                                if toward_cos < MIN_TOWARD_OPP_COS {
                                    i = j + 1;
                                    continue;
                                }
                            }
                        }
                    }
                } else if !opp_samples.is_empty() {
                    let has_nearby_opp = nearest_sample_at(opp_samples, peak_ms)
                        .is_some_and(|o| o.pts_ms.abs_diff(peak_ms) <= 1000);
                    if !has_nearby_opp
                        && !(peak_ext >= 0.28
                            && prominence >= 0.14
                            && peak_ego_speed >= min_ego_speed * 1.4)
                    {
                        i = j + 1;
                        continue;
                    }
                }

                let excursion = (peak_ext - base_ext).max(prominence);
                let guard_return_ext = base_ext + (0.15 * excursion).max(0.03);

                let mut start_idx = peak_idx;
                while start_idx > 0
                    && peak_ms.saturating_sub(samples[start_idx - 1].pts_ms) <= PUNCH_BACK_SEARCH_MS
                {
                    let prev = exts[start_idx - 1].unwrap_or(base_ext);
                    if prev <= guard_return_ext {
                        start_idx -= 1;
                        break;
                    }
                    if exts[start_idx].is_some_and(|c| prev > c) {
                        break;
                    }
                    start_idx -= 1;
                }

                let mut end_idx = peak_idx;
                let mut returned_to_guard = false;
                let mut valid_post_frames = 0usize;
                while end_idx + 1 < samples.len()
                    && samples[end_idx + 1].pts_ms.saturating_sub(peak_ms) <= PUNCH_RECOIL_SEARCH_MS
                {
                    let gap_ms = samples[end_idx + 1]
                        .pts_ms
                        .saturating_sub(samples[end_idx].pts_ms);
                    if gap_ms > MAX_RECOIL_GAP_MS {
                        break;
                    }
                    end_idx += 1;
                    if exts[end_idx].is_some() {
                        valid_post_frames += 1;
                    }
                    if exts[end_idx].is_some_and(|e| e <= guard_return_ext) {
                        returned_to_guard = true;
                        break;
                    }
                }

                let start_ms = samples[start_idx].pts_ms;
                let end_ms = samples[end_idx].pts_ms;
                let recoil_ms = end_ms.saturating_sub(peak_ms) as f32;
                let recoil_observed = returned_to_guard
                    || (valid_post_frames >= 2 && end_ms.saturating_sub(peak_ms) > RECOIL_DELAY_MS);
                let peak_wrist = kpt_pt(&peak_sample.kpts[wr_idx]);
                let start_wrist = kpt_pt(&samples[start_idx].kpts[wr_idx]);

                let punch_type = classify_punch(
                    peak_sample,
                    side,
                    lead_side,
                    sh_idx,
                    start_wrist,
                    peak_wrist,
                );

                candidates.push(PunchEvent {
                    side,
                    punch_type,
                    start_ms,
                    peak_ms,
                    end_ms,
                    peak_ext,
                    peak_speed,
                    recoil_ms,
                    recoil_observed,
                    peak_wrist,
                });
            }

            i = j + 1;
        }
    }

    // Sort by peak time and suppress peaks closer than MIN_PUNCH_INTERVAL_MS (keep stronger peak).
    candidates.sort_by(|a, b| {
        a.peak_ms
            .cmp(&b.peak_ms)
            .then_with(|| b.peak_ext.total_cmp(&a.peak_ext))
    });

    let mut accepted: Vec<PunchEvent> = Vec::new();
    for cand in candidates {
        if let Some(last) = accepted.last_mut() {
            if cand.peak_ms.saturating_sub(last.peak_ms) < MIN_PUNCH_INTERVAL_MS {
                if cand.peak_ext > last.peak_ext
                    || (cand.peak_ext == last.peak_ext && cand.peak_speed > last.peak_speed)
                {
                    *last = cand;
                }
                continue;
            }
        }
        accepted.push(cand);
    }
    accepted
}

fn is_downward_hanging_arm(sample: &FighterSample, side: ArmSide) -> bool {
    let (sh_idx, _, wr_idx) = side.joints();
    let sh = &sample.kpts[sh_idx];
    let wr = &sample.kpts[wr_idx];
    let dx = (wr.x - sh.x).abs();
    let dy = wr.y - sh.y; // image coords: positive = downward
    if dy <= 0.0 {
        return false;
    }
    if let Some(hip) = sample.hip_mid {
        let torso_h = (hip.y - sh.y).max(1e-3);
        dy > 0.50 * torso_h && dx < 0.95 * dy
    } else {
        dy > 0.16 * sample.body_height_px && dx < 0.95 * dy
    }
}

fn classify_punch(
    peak: &FighterSample,
    side: ArmSide,
    lead_side: ArmSide,
    sh_idx: usize,
    start_wrist: Point2D,
    peak_wrist: Point2D,
) -> PunchType {
    let sh_y = peak.kpts[sh_idx].y;
    if let Some(hip) = peak.hip_mid {
        let torso_h = (hip.y - sh_y).max(1e-3);
        if peak_wrist.y > sh_y + 0.45 * torso_h {
            return PunchType::Body;
        }
    }

    let angle = elbow_angle_deg(peak, side).unwrap_or(170.0);
    let dx = (peak_wrist.x - start_wrist.x).abs();
    let dy_up = start_wrist.y - peak_wrist.y; // image coords: y downward
    let disp = (dx * dx + dy_up * dy_up).sqrt().max(1e-3);

    if angle < 120.0 && dy_up > 0.45 * disp && dy_up > dx {
        return PunchType::Uppercut;
    }
    if angle < 125.0 {
        return PunchType::Hook;
    }
    if side == lead_side {
        PunchType::Jab
    } else {
        PunchType::Cross
    }
}

fn expanded_head_torso_bbox(sample: &FighterSample) -> Option<[f32; 4]> {
    let idxs = [
        NOSE,
        LEFT_EYE,
        RIGHT_EYE,
        LEFT_EAR,
        RIGHT_EAR,
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
        LEFT_HIP,
        RIGHT_HIP,
    ];
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut count = 0usize;

    for &i in &idxs {
        if is_valid_kpt(&sample.kpts[i]) {
            min_x = min_x.min(sample.kpts[i].x);
            max_x = max_x.max(sample.kpts[i].x);
            min_y = min_y.min(sample.kpts[i].y);
            max_y = max_y.max(sample.kpts[i].y);
            count += 1;
        }
    }

    if count < 2 {
        if sample.bbox.iter().all(|v| v.is_finite())
            && sample.bbox[2] > sample.bbox[0]
            && sample.bbox[3] > sample.bbox[1]
        {
            min_x = sample.bbox[0];
            max_x = sample.bbox[2];
            min_y = sample.bbox[1];
            max_y = sample.bbox[1] + (sample.bbox[3] - sample.bbox[1]) * 0.65;
        } else {
            return None;
        }
    }

    let cx = (min_x + max_x) * 0.5;
    let cy = (min_y + max_y) * 0.5;
    let hw = ((max_x - min_x).max(1e-3) * 0.5 * NEAR_EXCHANGE_EXPAND)
        .max(sample.body_height_px * 0.16);
    let hh = (max_y - min_y).max(1e-3) * 0.5 * NEAR_EXCHANGE_EXPAND;
    Some([cx - hw, cy - hh, cx + hw, cy + hh])
}

fn point_in_bbox(pt: Point2D, bbox: [f32; 4]) -> bool {
    pt.x >= bbox[0] && pt.x <= bbox[2] && pt.y >= bbox[1] && pt.y <= bbox[3]
}

/// Liang-Barsky segment-vs-AABB intersection check for swept fast-punch contacts.
fn segment_intersects_bbox(a: Point2D, b: Point2D, bbox: [f32; 4]) -> bool {
    if point_in_bbox(a, bbox) || point_in_bbox(b, bbox) {
        return true;
    }
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    let checks = [
        (-dx, a.x - bbox[0]),
        (dx, bbox[2] - a.x),
        (-dy, a.y - bbox[1]),
        (dy, bbox[3] - a.y),
    ];
    for (p, q) in checks {
        if p.abs() <= 1e-6 {
            if q < 0.0 {
                return false;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return false;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return false;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    t0 <= t1
}

fn nearest_sample_at(samples: &[FighterSample], pts_ms: u64) -> Option<&FighterSample> {
    if samples.is_empty() {
        return None;
    }
    let idx = samples.partition_point(|s| s.pts_ms < pts_ms);
    match (idx.checked_sub(1).and_then(|i| samples.get(i)), samples.get(idx)) {
        (Some(a), Some(b)) => {
            if pts_ms.saturating_sub(a.pts_ms) <= b.pts_ms.saturating_sub(pts_ms) {
                Some(a)
            } else {
                Some(b)
            }
        }
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn detect_near_exchange_hits(
    punches: &[PunchEvent],
    attacker_samples: &[FighterSample],
    defender_samples: &[FighterSample],
) -> Vec<Option<u64>> {
    punches
        .iter()
        .map(|p| {
            let win_start = p.peak_ms.saturating_sub(NEAR_EXCHANGE_WINDOW_MS);
            let win_end = p.peak_ms.saturating_add(NEAR_EXCHANGE_WINDOW_MS);
            let (_, _, atk_wr) = p.side.joints();
            let mut hit_ms = None;
            let mut prev_atk: Option<(&FighterSample, Point2D)> = None;
            for s in attacker_samples
                .iter()
                .filter(|s| s.pts_ms >= win_start && s.pts_ms <= win_end)
            {
                if !is_valid_kpt(&s.kpts[atk_wr]) {
                    continue;
                }
                let wrist = kpt_pt(&s.kpts[atk_wr]);
                if let Some(opp) = nearest_sample_at(defender_samples, s.pts_ms) {
                    if opp.pts_ms.abs_diff(s.pts_ms) <= NEAR_EXCHANGE_WINDOW_MS {
                        if let Some(exp_box) = expanded_head_torso_bbox(opp) {
                            let hit = point_in_bbox(wrist, exp_box)
                                || prev_atk.is_some_and(|(ps, pw)| {
                                    s.pts_ms.saturating_sub(ps.pts_ms) <= 250
                                        && !has_body_jump(ps, s, MAX_TORSO_JUMP_RATIO)
                                        && segment_intersects_bbox(pw, wrist, exp_box)
                                });
                            if hit {
                                hit_ms = Some(s.pts_ms);
                                break;
                            }
                        }
                    }
                }
                prev_atk = Some((s, wrist));
            }
            if hit_ms.is_none() {
                if let Some(opp) = nearest_sample_at(defender_samples, p.peak_ms) {
                    if opp.pts_ms.abs_diff(p.peak_ms) <= NEAR_EXCHANGE_WINDOW_MS {
                        if let Some(exp_box) = expanded_head_torso_bbox(opp) {
                            if point_in_bbox(p.peak_wrist, exp_box) {
                                hit_ms = Some(p.peak_ms);
                            }
                        }
                    }
                }
            }
            hit_ms
        })
        .collect()
}

fn arm_guard_drop_px(sample: &FighterSample, side: ArmSide) -> Option<f32> {
    let (sh, el, wr) = side.joints();
    if !is_valid_kpt(&sample.kpts[sh]) || !is_valid_kpt(&sample.kpts[wr]) {
        return None;
    }
    let guard_limit_y = if let Some(hip) = sample.hip_mid {
        sample.kpts[sh].y + 0.35 * (hip.y - sample.kpts[sh].y).max(1e-3)
    } else {
        sample.kpts[sh].y + 0.105 * sample.body_height_px
    };
    let below_guard_zone = sample.kpts[wr].y > guard_limit_y;
    let below_elbow = !is_valid_kpt(&sample.kpts[el]) || sample.kpts[wr].y > sample.kpts[el].y;
    Some(if below_guard_zone && below_elbow {
        sample.kpts[wr].y - guard_limit_y
    } else {
        0.0
    })
}

fn non_attacking_guard_open(sample: &FighterSample, active_side: Option<ArmSide>) -> Option<bool> {
    let mut checked = false;
    let mut any_drop = false;
    for side in [ArmSide::Left, ArmSide::Right] {
        if active_side == Some(side) {
            continue;
        }
        if let Some(drop_px) = arm_guard_drop_px(sample, side) {
            checked = true;
            if drop_px > 0.0 {
                any_drop = true;
            }
        }
    }
    checked.then_some(any_drop)
}

#[allow(clippy::too_many_arguments)]
fn analyze_corner(
    round: &RoundSegment,
    total_round_frames: usize,
    corner: Corner,
    samples: &[FighterSample],
    opp_samples: &[FighterSample],
    punches: &[PunchEvent],
    near_exchange_hits: &[Option<u64>],
    opp_punches: &[PunchEvent],
    opp_near_exchange_hits: &[Option<u64>],
    mapper: &FloorMapper,
) -> CornerAnalysis {
    let mut events = Vec::new();
    let calibrated = mapper.is_calibrated();

    let mut punch_breakdown = BTreeMap::new();
    for p in punches {
        *punch_breakdown.entry(p.punch_type).or_insert(0) += 1;
    }
    let punch_total = punches.len() as u32;
    let duration_min = round.end_ms.saturating_sub(round.start_ms) as f32 / 60_000.0;
    let punches_per_min = if duration_min > 1e-6 {
        punch_total as f32 / duration_min
    } else {
        0.0
    };

    // Wrist speeds and floor distance moved (skip frames lacking valid floor points or body-jump teleports).
    let mut speed_sum = 0.0f32;
    let mut speed_count = 0u32;
    let mut speed_max = 0.0f32;
    let mut distance_moved_m = 0.0f32;
    for pair in samples.windows(2) {
        let prev = &pair[0];
        let curr = &pair[1];
        if !has_body_jump(prev, curr, 0.65) {
            let lw = wrist_speed(prev, curr, LEFT_WRIST, calibrated);
            let rw = wrist_speed(prev, curr, RIGHT_WRIST, calibrated);
            let step_speed = match (lw, rw) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            };
            if let Some(s) = step_speed {
                speed_sum += s;
                speed_count += 1;
                speed_max = speed_max.max(s);
            }
        }

        if calibrated {
            if let (Some(p0), Some(p1)) = (prev.ring_pt, curr.ring_pt) {
                distance_moved_m += dist(p0, p1);
            }
        } else if let (Some(p0), Some(p1)) = (prev.floor_raw, curr.floor_raw) {
            let avg_h = ((prev.body_height_px + curr.body_height_px) * 0.5).max(1e-3);
            distance_moved_m += dist(p0, p1) / avg_h * STANDARD_BOXER_HEIGHT_M;
        }
    }
    let wrist_speed_avg_mps = if speed_count > 0 {
        speed_sum / speed_count as f32
    } else {
        0.0
    };

    // Center control and corner-trapped analysis (skip frames without floor coordinates).
    // Suppress corner_trapped metrics and warnings when uncalibrated.
    let mut floor_eval_frames = 0u32;
    let mut center_frames = 0u32;
    let mut trapped_frames = 0u32;
    let mut trap_start: Option<u64> = None;
    let mut trap_last: u64 = 0;

    let mut flush_trap = |st: u64, en: u64| {
        let dur = en.saturating_sub(st);
        if dur >= CORNER_TRAPPED_MIN_MS {
            events.push(RawKeyEvent {
                round_id: round.id.clone(),
                corner,
                event_type: "corner_trapped",
                start_ms: st,
                end_ms: en,
                peak_ms: st.saturating_add(dur / 2),
                metric_value: dur as f32,
                severity: if dur >= 1500 { "high" } else { "medium" },
                summary_hint: format!("코너/로프 부근 {:.2}초 압박 노출", dur as f32 / 1000.0),
            });
        }
    };

    for s in samples {
        let Some(ring_pt) = s.ring_pt else {
            if let Some(st) = trap_start.take() {
                flush_trap(st, trap_last);
            }
            continue;
        };
        floor_eval_frames += 1;
        if mapper.is_center(ring_pt) {
            center_frames += 1;
        }
        if calibrated {
            if mapper.is_corner_trapped(ring_pt) {
                trapped_frames += 1;
                if trap_start.is_none() {
                    trap_start = Some(s.pts_ms);
                }
                trap_last = s.pts_ms;
            } else if let Some(st) = trap_start.take() {
                flush_trap(st, trap_last);
            }
        }
    }
    if calibrated {
        if let Some(st) = trap_start.take() {
            flush_trap(st, trap_last);
        }
    }

    let center_control_pct = if floor_eval_frames > 0 {
        center_frames as f32 / floor_eval_frames as f32 * 100.0
    } else {
        0.0
    };
    let corner_trapped_pct = if calibrated && floor_eval_frames > 0 {
        trapped_frames as f32 / floor_eval_frames as f32 * 100.0
    } else {
        0.0
    };

    // Range distribution [close, mid, long] (skip samples lacking floor coordinates).
    let mut range_counts = [0u32; 3];
    let opp_with_floor: Vec<FighterSample> = opp_samples
        .iter()
        .filter(|s| if calibrated { s.ring_pt.is_some() } else { s.floor_raw.is_some() })
        .cloned()
        .collect();
    if !opp_with_floor.is_empty() {
        for s in samples {
            let Some(opp) = nearest_sample_at(&opp_with_floor, s.pts_ms) else {
                continue;
            };
            if opp.pts_ms.abs_diff(s.pts_ms) > 100 {
                continue;
            }
            let d_m = if calibrated {
                let (Some(p0), Some(p1)) = (s.ring_pt, opp.ring_pt) else {
                    continue;
                };
                dist(p0, p1)
            } else {
                let (Some(p0), Some(p1)) = (s.floor_raw, opp.floor_raw) else {
                    continue;
                };
                let avg_h = ((s.body_height_px + opp.body_height_px) * 0.5).max(1e-3);
                dist(p0, p1) / avg_h * STANDARD_BOXER_HEIGHT_M
            };
            if d_m < RANGE_CLOSE_M {
                range_counts[0] += 1;
            } else if d_m <= RANGE_MID_M {
                range_counts[1] += 1;
            } else {
                range_counts[2] += 1;
            }
        }
    }
    let range_total = range_counts.iter().sum::<u32>() as f32;
    let range_dist_pct = if range_total > 0.0 {
        [
            range_counts[0] as f32 / range_total * 100.0,
            range_counts[1] as f32 / range_total * 100.0,
            range_counts[2] as f32 / range_total * 100.0,
        ]
    } else {
        [0.0, 0.0, 0.0]
    };

    // Guard keep percentage across all valid frames in the round.
    let mut guard_ok_frames = 0u32;
    let mut guard_eval_frames = 0u32;
    for s in samples {
        let active_side = punches
            .iter()
            .find(|p| s.pts_ms >= p.start_ms && s.pts_ms <= p.end_ms)
            .map(|p| p.side);
        if let Some(any_drop) = non_attacking_guard_open(s, active_side) {
            guard_eval_frames += 1;
            if !any_drop {
                guard_ok_frames += 1;
            }
        }
    }
    let guard_keep_pct = if guard_eval_frames > 0 {
        guard_ok_frames as f32 / guard_eval_frames as f32 * 100.0
    } else {
        0.0
    };

    // Exposure percentage: distinct danger signal measuring frames during opponent
    // near-exchange windows ([-100ms, +200ms]; falls back to opponent punch windows
    // if no near-exchanges occurred) where guard is open OR head stays static.
    // Remains 0.0 (with exposure_eval_frames = 0) when no opponent threats occurred.
    let threat_punches: Vec<&PunchEvent> = {
        let near: Vec<&PunchEvent> = opp_punches
            .iter()
            .zip(opp_near_exchange_hits.iter())
            .filter_map(|(p, hit)| hit.map(|_| p))
            .collect();
        if near.is_empty() {
            opp_punches.iter().collect()
        } else {
            near
        }
    };
    let threat_windows: Vec<(u64, u64, Option<Point2D>)> = threat_punches
        .iter()
        .map(|p| {
            let ws = p.peak_ms.saturating_sub(EXPOSURE_PRE_MS);
            let we = p.peak_ms.saturating_add(EXPOSURE_POST_MS);
            let rel0 = samples
                .iter()
                .filter(|s| s.pts_ms >= ws && s.pts_ms <= we)
                .find_map(|s| match (s.head_center, s.hip_mid) {
                    (Some(h), Some(hip)) => Some(Point2D {
                        x: h.x - hip.x,
                        y: h.y - hip.y,
                    }),
                    _ => None,
                });
            (ws, we, rel0)
        })
        .collect();

    let mut exposed_frames = 0u32;
    let mut exposure_eval_frames = 0u32;
    for s in samples {
        let active_windows: Vec<&(u64, u64, Option<Point2D>)> = threat_windows
            .iter()
            .filter(|(ws, we, _)| s.pts_ms >= *ws && s.pts_ms <= *we)
            .collect();
        if active_windows.is_empty() {
            continue;
        }
        let active_side = punches
            .iter()
            .find(|p| s.pts_ms >= p.start_ms && s.pts_ms <= p.end_ms)
            .map(|p| p.side);
        let guard_open = non_attacking_guard_open(s, active_side);

        let head_static = match (s.head_center, s.hip_mid) {
            (Some(h), Some(hip)) => {
                let rel = Point2D {
                    x: h.x - hip.x,
                    y: h.y - hip.y,
                };
                let mut max_shift: Option<f32> = None;
                for (_, _, rel0_opt) in &active_windows {
                    if let Some(rel0) = rel0_opt {
                        let shift = dist(rel, *rel0) / s.body_height_px.max(1e-3);
                        max_shift = Some(max_shift.map_or(shift, |m| m.max(shift)));
                    }
                }
                max_shift.map(|ms| ms < EVASION_HEAD_SHIFT_RATIO)
            }
            _ => None,
        };

        if guard_open.is_some() || head_static.is_some() {
            exposure_eval_frames += 1;
            if guard_open == Some(true) || head_static == Some(true) {
                exposed_frames += 1;
            }
        }
    }
    let exposure_pct = if exposure_eval_frames > 0 {
        exposed_frames as f32 / exposure_eval_frames as f32 * 100.0
    } else {
        0.0
    };

    // Per-punch events: punch, guard_drop, recoil_delay, near_exchange.
    let mut guard_drop_count = 0u32;
    let mut near_exchange_count = 0u32;
    let mut recoil_sum = 0.0f32;

    for (p_idx, p) in punches.iter().enumerate() {
        recoil_sum += p.recoil_ms;
        events.push(RawKeyEvent {
            round_id: round.id.clone(),
            corner,
            event_type: "punch",
            start_ms: p.start_ms,
            end_ms: p.end_ms,
            peak_ms: p.peak_ms,
            metric_value: p.peak_speed,
            severity: "info",
            summary_hint: format!("{:?} ({:.2} {})", p.punch_type, p.peak_speed, mapper.speed_unit()),
        });

        // Recoil delay check (> 350 ms, only when retraction/sustained extension was actually observed).
        if p.recoil_observed && p.recoil_ms > RECOIL_DELAY_MS as f32 {
            events.push(RawKeyEvent {
                round_id: round.id.clone(),
                corner,
                event_type: "recoil_delay",
                start_ms: p.peak_ms,
                end_ms: p.end_ms,
                peak_ms: p.peak_ms.saturating_add(p.end_ms.saturating_sub(p.peak_ms) / 2),
                metric_value: p.recoil_ms,
                severity: if p.recoil_ms > 550.0 { "high" } else { "medium" },
                summary_hint: format!("펀치 회수 지연 {:.0}ms", p.recoil_ms),
            });
        }

        // Opposite-hand guard drop during punch (below guard zone and elbow for > 120 ms).
        let opp_side = p.side.opposite();
        let (opp_sh, _, opp_wr) = opp_side.joints();
        let mut run_start: Option<u64> = None;
        let mut run_end: u64 = 0;
        let mut max_drop: f32 = -1.0;
        let mut max_drop_ms: u64 = p.peak_ms;

        let mut flush_drop = |rs: u64, re: u64, pk_ms: u64| {
            let dur = re.saturating_sub(rs);
            if dur > GUARD_DROP_MIN_MS {
                guard_drop_count += 1;
                events.push(RawKeyEvent {
                    round_id: round.id.clone(),
                    corner,
                    event_type: "guard_drop",
                    start_ms: rs,
                    end_ms: re,
                    peak_ms: pk_ms,
                    metric_value: dur as f32,
                    severity: if dur >= 250 { "high" } else { "medium" },
                    summary_hint: format!("공격 중 반대손 가드 하강 {:.0}ms", dur),
                });
            }
        };

        for s in samples
            .iter()
            .filter(|s| s.pts_ms >= p.start_ms && s.pts_ms <= p.end_ms)
        {
            if run_start.is_some() && s.pts_ms.saturating_sub(run_end) > 300 {
                if let Some(rs) = run_start.take() {
                    flush_drop(rs, run_end, max_drop_ms);
                    max_drop = -1.0;
                }
            }
            if s.kpts[opp_wr].conf >= 0.45 && s.kpts[opp_sh].conf >= 0.40 {
                if let Some(drop) = arm_guard_drop_px(s, opp_side) {
                    if drop > 0.0 {
                        if run_start.is_none() {
                            run_start = Some(s.pts_ms);
                            max_drop = drop;
                            max_drop_ms = s.pts_ms;
                        } else if drop > max_drop {
                            max_drop = drop;
                            max_drop_ms = s.pts_ms;
                        }
                        run_end = s.pts_ms;
                        continue;
                    }
                }
            }
            if let Some(rs) = run_start.take() {
                flush_drop(rs, run_end, max_drop_ms);
                max_drop = -1.0;
            }
        }
        if let Some(rs) = run_start.take() {
            flush_drop(rs, run_end, max_drop_ms);
        }

        // Reuse precomputed near-exchange intersection check.
        if let Some(ms) = near_exchange_hits.get(p_idx).copied().flatten() {
            near_exchange_count += 1;
            events.push(RawKeyEvent {
                round_id: round.id.clone(),
                corner,
                event_type: "near_exchange",
                start_ms: p.start_ms,
                end_ms: p.end_ms,
                peak_ms: ms,
                metric_value: p.peak_speed,
                severity: "info",
                summary_hint: format!("근접 교전({:?})", p.punch_type),
            });
        }
    }

    // Combo detection: 2+ consecutive punches with gap <= COMBO_MAX_GAP_MS.
    let mut ci = 0usize;
    while ci < punches.len() {
        let mut cj = ci;
        while cj + 1 < punches.len()
            && punches[cj + 1].peak_ms.saturating_sub(punches[cj].peak_ms) <= COMBO_MAX_GAP_MS
        {
            cj += 1;
        }
        let len = cj - ci + 1;
        if len >= 2 {
            let st = punches[ci].start_ms;
            let en = punches[cj].end_ms;
            events.push(RawKeyEvent {
                round_id: round.id.clone(),
                corner,
                event_type: "combo",
                start_ms: st,
                end_ms: en,
                peak_ms: punches[cj].peak_ms,
                metric_value: len as f32,
                severity: "info",
                summary_hint: format!("{len}연타 콤비네이션"),
            });
        }
        ci = cj + 1;
    }

    // Slip / weaving head movement detection within -0.1s..+0.3s of nearby opponent punches.
    let reliable_head_hip = |s: &FighterSample| -> Option<(Point2D, Point2D)> {
        let head_ok = s.kpts[NOSE].conf >= 0.40
            || [LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR]
                .iter()
                .any(|&i| s.kpts[i].conf >= 0.40);
        let hip_ok = s.kpts[LEFT_HIP].conf >= 0.40 && s.kpts[RIGHT_HIP].conf >= 0.40;
        if head_ok && hip_ok {
            if let (Some(h), Some(hip)) = (s.head_center, s.hip_mid) {
                return Some((h, hip));
            }
        }
        None
    };

    let mut slip_weave_count = 0u32;
    for op in opp_punches {
        let Some(opp_s) =
            nearest_sample_at(opp_samples, op.peak_ms).filter(|o| o.pts_ms.abs_diff(op.peak_ms) <= 600)
        else {
            continue;
        };
        let Some(def_s) =
            nearest_sample_at(samples, op.peak_ms).filter(|d| d.pts_ms.abs_diff(op.peak_ms) <= 600)
        else {
            continue;
        };
        if let (Some(dc), Some(oc)) = (sample_body_center(def_s), sample_body_center(opp_s)) {
            let avg_h = ((def_s.body_height_px + opp_s.body_height_px) * 0.5).max(1e-3);
            if dist(dc, oc) / avg_h > MAX_SLIP_OPP_DIST_BH {
                continue;
            }
            if calibrated {
                if let (Some(rp0), Some(rp1)) = (def_s.ring_pt, opp_s.ring_pt) {
                    if dist(rp0, rp1) > MAX_SLIP_OPP_DIST_M {
                        continue;
                    }
                }
            }
        }

        let ws = op.peak_ms.saturating_sub(EVASION_PRE_MS);
        let we = op.peak_ms.saturating_add(EVASION_POST_MS);
        let win: Vec<&FighterSample> = samples
            .iter()
            .filter(|s| s.pts_ms >= ws && s.pts_ms <= we)
            .collect();
        let Some(first) = win.first().copied() else {
            continue;
        };
        let Some((h0, hip0)) = reliable_head_hip(first) else {
            continue;
        };
        let rel0 = Point2D {
            x: h0.x - hip0.x,
            y: h0.y - hip0.y,
        };
        let mut max_shift = 0.0f32;
        let mut peak_ms = first.pts_ms;
        let mut prev_s = first;
        for &s in win.iter().skip(1) {
            if has_body_jump(prev_s, s, MAX_TORSO_JUMP_RATIO) {
                prev_s = s;
                continue;
            }
            if let Some((h, hip)) = reliable_head_hip(s) {
                let rel = Point2D {
                    x: h.x - hip.x,
                    y: h.y - hip.y,
                };
                let shift = dist(rel, rel0) / s.body_height_px.max(1e-3);
                if shift > max_shift {
                    max_shift = shift;
                    peak_ms = s.pts_ms;
                }
            }
            prev_s = s;
        }
        if max_shift >= EVASION_HEAD_SHIFT_RATIO {
            slip_weave_count += 1;
            events.push(RawKeyEvent {
                round_id: round.id.clone(),
                corner,
                event_type: "slip_weave",
                start_ms: ws,
                end_ms: we,
                peak_ms,
                metric_value: max_shift,
                severity: "info",
                summary_hint: format!("상대 공격 회피(체고 대비 {:.1}% 헤드 무브먼트)", max_shift * 100.0),
            });
        }
    }

    let recoil_avg_ms = if punch_total > 0 {
        recoil_sum / punch_total as f32
    } else {
        0.0
    };
    let near_exchange_rate = if punch_total > 0 {
        near_exchange_count as f32 / punch_total as f32 * 100.0
    } else {
        0.0
    };

    let presence_ratio = if total_round_frames > 0 {
        samples.len() as f32 / total_round_frames as f32
    } else {
        0.0
    };
    let avg_conf = if !samples.is_empty() {
        samples.iter().map(|s| s.avg_kpt_conf).sum::<f32>() / samples.len() as f32
    } else {
        0.0
    };
    let confidence =
        if samples.is_empty() || guard_eval_frames == 0 || presence_ratio < 0.40 || avg_conf < 0.35
        {
            ConfidenceLevel::Low
        } else if !calibrated || presence_ratio < 0.70 || avg_conf < 0.55 {
            ConfidenceLevel::Medium
        } else {
            ConfidenceLevel::High
        };

    let scores = compute_scores(&ScoreInputs {
        has_data: !samples.is_empty(),
        guard_eval_frames,
        exposure_eval_frames,
        near_exchange_rate,
        punch_total,
        punch_breakdown: &punch_breakdown,
        punches_per_min,
        wrist_speed_avg: wrist_speed_avg_mps,
        speed_is_calibrated: calibrated,
        recoil_avg_ms,
        center_control_pct,
        guard_keep_pct,
        slip_weave_count,
        opp_punch_total: opp_punches.len() as u32,
        exposure_pct,
        corner_trapped_pct,
    });

    CornerAnalysis {
        metrics: RoundMetrics {
            round_id: round.id.clone(),
            corner,
            punch_total,
            punches_per_min,
            punch_breakdown,
            wrist_speed_avg_mps,
            wrist_speed_max_mps: speed_max,
            speed_unit: mapper.speed_unit().to_string(),
            distance_moved_m,
            center_control_pct,
            range_dist_pct,
            guard_keep_pct,
            guard_drop_count,
            recoil_avg_ms,
            slip_weave_count,
            near_exchange_rate,
            fatigue_delta_pct: None,
            offense_score: scores.offense_score,
            defense_score: scores.defense_score,
            total_score: scores.total_score,
            score_breakdown: scores.score_breakdown,
            confidence,
        },
        events,
    }
}
