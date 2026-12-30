use boxing_domain::{Corner, DetectedPerson, Keypoint};

use crate::reid::{appearance_distance, blend_embed, is_usable_embed, AppearanceEmbed};
use crate::yolo_ort::{bbox_iou, is_valid_bbox};

pub const CLINCH_IOU_THRESHOLD: f32 = 0.45;
const HIGH_CONF_THRESH: f32 = 0.50;
const LOW_CONF_THRESH: f32 = 0.20;
const STAGE1_IOU_MIN: f32 = 0.20;
const STAGE2_IOU_MIN: f32 = 0.35;
const PROXIMITY_FREEZE_IOU: f32 = 0.20;
const PROXIMITY_FREEZE_DIST_H: f32 = 0.65;
const STAGE1_MAX_APPEARANCE_DIST: f32 = 0.55;
const REID_DIST_MAX: f32 = 0.45;
const APPEARANCE_EMA_ALPHA: f32 = 0.15;
const ANCHOR_EMA_ALPHA: f32 = 0.25;
const ANCHOR_MAX_CLEAN_HITS: u32 = 5;
const DEFAULT_MAX_AGE_FRAMES: u32 = 30;
const MAX_LOW_CONF_STREAK: u32 = 15;
const VELOCITY_EMA_ALPHA: f32 = 0.50;
const MAX_VEL_PRED_FRAMES: f32 = 3.0;
const UNMATCHED_COST: f32 = 1.0;

struct Track {
    track_id: u32,
    last_bbox: [f32; 4],
    velocity: [f32; 2],
    last_frame_idx: u32,
    last_pts_ms: u64,
    last_kpts: [Keypoint; 17],
    last_smooth_kpts: [Keypoint; 17],
    last_conf: f32,
    corner: Option<Corner>,
    embed: Option<AppearanceEmbed>,
    anchor_embed: Option<AppearanceEmbed>,
    clean_embed_hits: u32,
    low_conf_streak: u32,
    misses: u32,
    hits: u32,
}

fn valid_kpt_count(p: &DetectedPerson) -> usize {
    p.kpts
        .iter()
        .filter(|k| k.x.is_finite() && k.y.is_finite() && k.conf.is_finite() && k.conf >= 0.25)
        .count()
}

fn boxes_are_near(a: [f32; 4], b: [f32; 4]) -> bool {
    if bbox_iou(a, b) > PROXIMITY_FREEZE_IOU {
        return true;
    }
    let (ax, ay) = bbox_center(a);
    let (bx, by) = bbox_center(b);
    let avg_h = (bbox_height(a) + bbox_height(b)) * 0.5;
    (ax - bx).hypot(ay - by) < PROXIMITY_FREEZE_DIST_H * avg_h
}

fn track_appearance_distance(track: &Track, det_emb: &AppearanceEmbed) -> Option<f32> {
    match (&track.embed, &track.anchor_embed) {
        (Some(ema), Some(anchor)) => {
            Some(0.5 * (appearance_distance(ema, det_emb) + appearance_distance(anchor, det_emb)))
        }
        (Some(ema), None) => Some(appearance_distance(ema, det_emb)),
        (None, Some(anchor)) => Some(appearance_distance(anchor, det_emb)),
        (None, None) => None,
    }
}

fn bbox_center(b: [f32; 4]) -> (f32, f32) {
    ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)
}

fn bbox_height(b: [f32; 4]) -> f32 {
    (b[3] - b[1]).max(1.0)
}

fn shift_bbox(b: [f32; 4], dx: f32, dy: f32) -> [f32; 4] {
    [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy]
}

fn predicted_bbox(track: &Track, frame_idx: u32) -> [f32; 4] {
    let dt = (frame_idx.saturating_sub(track.last_frame_idx) as f32).min(MAX_VEL_PRED_FRAMES);
    shift_bbox(track.last_bbox, track.velocity[0] * dt, track.velocity[1] * dt)
}

/// Exact min-cost rectangular assignment with an unmatched option per row
/// (Kuhn-Munkres / Hungarian on `n_rows x (n_cols + n_rows)`).
/// Every valid edge in `costs` should have cost strictly less than `UNMATCHED_COST`.
fn solve_min_cost_matching(costs: &[Vec<Option<f32>>]) -> Vec<(usize, usize)> {
    let n = costs.len();
    if n == 0 {
        return Vec::new();
    }
    let m = costs[0].len();
    if m == 0 {
        return Vec::new();
    }

    let width = m + n;
    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; width + 1];
    let mut p = vec![0_usize; width + 1];
    let mut way = vec![0_usize; width + 1];
    let disallow = (UNMATCHED_COST as f64) * 100.0 + 10.0;

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0_usize;
        let mut minv = vec![f64::INFINITY; width + 1];
        let mut used = vec![false; width + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0_usize;
            for j in 1..=width {
                if !used[j] {
                    let cur_cost = if j <= m {
                        costs[i0 - 1][j - 1].map_or(disallow, |c| c as f64)
                    } else if j - m == i0 {
                        UNMATCHED_COST as f64
                    } else {
                        disallow
                    };
                    let cur = cur_cost - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=width {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut matches = Vec::new();
    for (j, &i) in p.iter().enumerate().take(m + 1).skip(1) {
        if i > 0 && costs[i - 1][j - 1].is_some() {
            matches.push((i - 1, j - 1));
        }
    }
    matches
}

/// ByteTrack 2-stage IoU + part-weighted appearance Re-ID tracker.
/// Freezes appearance embedding updates while fighters overlap with `IoU > 0.45` (clinch)
/// or come within close proximity, locks an anchor appearance over clean early hits,
/// and keeps occluded tracks alive across short rope gaps via motion prediction + Re-ID.
pub struct FighterTracker {
    next_track_id: u32,
    max_age: u32,
    tracks: Vec<Track>,
}

impl FighterTracker {
    pub fn new() -> Self {
        Self {
            next_track_id: 1,
            max_age: DEFAULT_MAX_AGE_FRAMES,
            tracks: Vec::new(),
        }
    }

    pub fn with_max_age(mut self, max_age: u32) -> Self {
        self.max_age = max_age.max(1);
        self
    }

    pub fn step(
        &mut self,
        frame_idx: u32,
        pts_ms: u64,
        dets: Vec<DetectedPerson>,
        embeds: &[AppearanceEmbed],
    ) -> Vec<DetectedPerson> {
        self.step_with_embeds(frame_idx, pts_ms, dets, embeds).0
    }

    /// Runs one tracking step and returns emitted persons alongside their 1-to-1
    /// aligned usable appearance embeddings (if available).
    pub fn step_with_embeds(
        &mut self,
        frame_idx: u32,
        pts_ms: u64,
        dets: Vec<DetectedPerson>,
        embeds: &[AppearanceEmbed],
    ) -> (Vec<DetectedPerson>, Vec<Option<AppearanceEmbed>>) {
        struct ValidDet {
            orig_idx: usize,
            person: DetectedPerson,
            embed: Option<AppearanceEmbed>,
            in_clinch: bool,
            near_other: bool,
        }

        let mut valid: Vec<ValidDet> = dets
            .into_iter()
            .enumerate()
            .filter(|(_, p)| is_valid_bbox(p.bbox) && p.conf.is_finite() && p.conf >= LOW_CONF_THRESH)
            .map(|(idx, person)| {
                let embed = embeds.get(idx).filter(|e| is_usable_embed(e)).cloned();
                ValidDet {
                    orig_idx: idx,
                    person,
                    embed,
                    in_clinch: false,
                    near_other: false,
                }
            })
            .collect();

        // Mark detections overlapping (clinch) or in close proximity to another detection.
        for i in 0..valid.len() {
            for j in (i + 1)..valid.len() {
                if bbox_iou(valid[i].person.bbox, valid[j].person.bbox) > CLINCH_IOU_THRESHOLD {
                    valid[i].in_clinch = true;
                    valid[j].in_clinch = true;
                }
                if boxes_are_near(valid[i].person.bbox, valid[j].person.bbox) {
                    valid[i].near_other = true;
                    valid[j].near_other = true;
                }
            }
        }

        // Predicted track boxes and track-to-track clinch / proximity detection.
        let pred_boxes: Vec<[f32; 4]> = self
            .tracks
            .iter()
            .map(|t| predicted_bbox(t, frame_idx))
            .collect();
        let mut track_clinch = vec![false; self.tracks.len()];
        let mut track_near_other = vec![false; self.tracks.len()];
        for i in 0..self.tracks.len() {
            for j in (i + 1)..self.tracks.len() {
                if bbox_iou(pred_boxes[i], pred_boxes[j]) > CLINCH_IOU_THRESHOLD
                    || bbox_iou(self.tracks[i].last_bbox, self.tracks[j].last_bbox)
                        > CLINCH_IOU_THRESHOLD
                {
                    track_clinch[i] = true;
                    track_clinch[j] = true;
                }
                if self.tracks[i].misses <= 6
                    && self.tracks[j].misses <= 6
                    && (boxes_are_near(pred_boxes[i], pred_boxes[j])
                        || boxes_are_near(self.tracks[i].last_bbox, self.tracks[j].last_bbox))
                {
                    track_near_other[i] = true;
                    track_near_other[j] = true;
                }
            }
        }

        let high_det_idxs: Vec<usize> = (0..valid.len())
            .filter(|&i| valid[i].person.conf >= HIGH_CONF_THRESH)
            .collect();
        let low_det_idxs: Vec<usize> = (0..valid.len())
            .filter(|&i| valid[i].person.conf < HIGH_CONF_THRESH)
            .collect();

        let mut track_matched = vec![false; self.tracks.len()];
        let mut det_matched = vec![false; valid.len()];
        // (track_idx, det_idx, allow_embed_update, is_stage2_low_conf)
        let mut assignments: Vec<(usize, usize, bool, bool)> = Vec::new();

        // Stage 1: High-confidence detections matched with IoU (+ Re-ID gate when not in clinch).
        if !self.tracks.is_empty() && !high_det_idxs.is_empty() {
            let mut cost_mat = vec![vec![None; high_det_idxs.len()]; self.tracks.len()];
            for (ti, track) in self.tracks.iter().enumerate() {
                for (col, &di) in high_det_idxs.iter().enumerate() {
                    let iou = bbox_iou(pred_boxes[ti], valid[di].person.bbox);
                    if iou < STAGE1_IOU_MIN {
                        continue;
                    }
                    let iou_cost = 1.0 - iou;
                    let cost = if valid[di].in_clinch {
                        // Rely on motion/IoU while the detection overlaps another fighter.
                        iou_cost
                    } else if let Some(de) = &valid[di].embed {
                        if let Some(app_dist) = track_appearance_distance(track, de) {
                            if app_dist > STAGE1_MAX_APPEARANCE_DIST {
                                continue;
                            }
                            0.55 * iou_cost + 0.45 * app_dist
                        } else {
                            iou_cost
                        }
                    } else {
                        iou_cost
                    };
                    if cost < UNMATCHED_COST {
                        cost_mat[ti][col] = Some(cost);
                    }
                }
            }

            for (ti, col) in solve_min_cost_matching(&cost_mat) {
                let di = high_det_idxs[col];
                track_matched[ti] = true;
                det_matched[di] = true;
                let allow_update = !track_clinch[ti]
                    && !valid[di].in_clinch
                    && !track_near_other[ti]
                    && !valid[di].near_other;
                assignments.push((ti, di, allow_update, false));
            }
        }

        // Stage 2: ByteTrack recovery using low-confidence detections with >= 4 valid keypoints.
        let rem_tracks_s2: Vec<usize> = (0..self.tracks.len())
            .filter(|&i| !track_matched[i])
            .collect();
        let valid_low_det_idxs: Vec<usize> = low_det_idxs
            .iter()
            .copied()
            .filter(|&di| valid_kpt_count(&valid[di].person) >= 4)
            .collect();
        if !rem_tracks_s2.is_empty() && !valid_low_det_idxs.is_empty() {
            let mut cost_mat = vec![vec![None; valid_low_det_idxs.len()]; rem_tracks_s2.len()];
            for (row, &ti) in rem_tracks_s2.iter().enumerate() {
                for (col, &di) in valid_low_det_idxs.iter().enumerate() {
                    let iou = bbox_iou(pred_boxes[ti], valid[di].person.bbox);
                    if iou >= STAGE2_IOU_MIN {
                        cost_mat[row][col] = Some((1.0 - iou).min(UNMATCHED_COST - 1e-4));
                    }
                }
            }
            for (row, col) in solve_min_cost_matching(&cost_mat) {
                let ti = rem_tracks_s2[row];
                let di = valid_low_det_idxs[col];
                track_matched[ti] = true;
                det_matched[di] = true;
                assignments.push((ti, di, false, true));
            }
        }

        // Stage 3: Appearance Re-ID recovery after short rope/clinch occlusions with tight radius cap.
        let rem_tracks_s3: Vec<usize> = (0..self.tracks.len())
            .filter(|&i| !track_matched[i])
            .collect();
        let rem_high_dets: Vec<usize> = high_det_idxs
            .iter()
            .copied()
            .filter(|&i| !det_matched[i])
            .collect();
        if !rem_tracks_s3.is_empty() && !rem_high_dets.is_empty() {
            let mut cost_mat = vec![vec![None; rem_high_dets.len()]; rem_tracks_s3.len()];
            for (row, &ti) in rem_tracks_s3.iter().enumerate() {
                let track = &self.tracks[ti];
                if track.embed.is_none() && track.anchor_embed.is_none() {
                    continue;
                }
                let pred_c = bbox_center(pred_boxes[ti]);
                let dt = (frame_idx.saturating_sub(track.last_frame_idx).max(1) as f32).min(6.0);
                let h = bbox_height(track.last_bbox);
                let max_radius = (h * (0.65 + 0.25 * dt)).min(h * 2.1);

                for (col, &di) in rem_high_dets.iter().enumerate() {
                    let Some(ref de) = valid[di].embed else {
                        continue;
                    };
                    let det_c = bbox_center(valid[di].person.bbox);
                    let dist_px = (pred_c.0 - det_c.0).hypot(pred_c.1 - det_c.1);
                    if dist_px > max_radius {
                        continue;
                    }
                    let Some(app_dist) = track_appearance_distance(track, de) else {
                        continue;
                    };
                    if app_dist <= REID_DIST_MAX {
                        let spatial_tiebreak = (dist_px / max_radius.max(1.0)) * 0.05;
                        cost_mat[row][col] =
                            Some((app_dist + spatial_tiebreak).min(UNMATCHED_COST - 1e-4));
                    }
                }
            }
            for (row, col) in solve_min_cost_matching(&cost_mat) {
                let ti = rem_tracks_s3[row];
                let di = rem_high_dets[col];
                track_matched[ti] = true;
                det_matched[di] = true;
                let allow_update = !track_clinch[ti]
                    && !valid[di].in_clinch
                    && !track_near_other[ti]
                    && !valid[di].near_other;
                assignments.push((ti, di, allow_update, false));
            }
        }

        // Apply matched track updates and collect outputs keyed by original det index.
        let mut emitted: Vec<(usize, DetectedPerson, Option<AppearanceEmbed>)> = Vec::new();
        for (ti, di, allow_embed_update, is_stage2_low) in assignments {
            let det_in_clinch = valid[di].in_clinch;
            let det_near = valid[di].near_other;
            let track_was_in_clinch = track_clinch[ti];
            let track_was_near = track_near_other[ti];
            let track = &mut self.tracks[ti];
            let det = &mut valid[di];

            let prev_c = bbox_center(track.last_bbox);
            let new_c = bbox_center(det.person.bbox);
            let dt_frames = frame_idx.saturating_sub(track.last_frame_idx).max(1) as f32;
            let inst_vx = (new_c.0 - prev_c.0) / dt_frames;
            let inst_vy = (new_c.1 - prev_c.1) / dt_frames;
            let max_speed = bbox_height(det.person.bbox) * 0.75;
            let clamped_vx = inst_vx.clamp(-max_speed, max_speed);
            let clamped_vy = inst_vy.clamp(-max_speed, max_speed);

            track.velocity = if track.hits <= 1 {
                [clamped_vx, clamped_vy]
            } else {
                [
                    (1.0 - VELOCITY_EMA_ALPHA) * track.velocity[0]
                        + VELOCITY_EMA_ALPHA * clamped_vx,
                    (1.0 - VELOCITY_EMA_ALPHA) * track.velocity[1]
                        + VELOCITY_EMA_ALPHA * clamped_vy,
                ]
            };

            track.last_bbox = det.person.bbox;
            track.last_frame_idx = frame_idx;
            track.last_pts_ms = pts_ms;
            track.last_kpts = det.person.kpts;
            track.last_smooth_kpts = det.person.smooth_kpts;
            track.last_conf = det.person.conf;
            track.misses = 0;
            track.hits = track.hits.saturating_add(1);
            if is_stage2_low {
                track.low_conf_streak = track.low_conf_streak.saturating_add(1);
            } else {
                track.low_conf_streak = 0;
            }

            if allow_embed_update
                && !track_was_in_clinch
                && !det_in_clinch
                && !track_was_near
                && !det_near
            {
                if let Some(ref new_emb) = det.embed {
                    track.embed = Some(match &track.embed {
                        Some(old_emb) => blend_embed(old_emb, new_emb, APPEARANCE_EMA_ALPHA),
                        None => new_emb.clone(),
                    });
                    if track.clean_embed_hits < ANCHOR_MAX_CLEAN_HITS {
                        track.anchor_embed = Some(match &track.anchor_embed {
                            Some(old_anc) => blend_embed(old_anc, new_emb, ANCHOR_EMA_ALPHA),
                            None => new_emb.clone(),
                        });
                        track.clean_embed_hits = track.clean_embed_hits.saturating_add(1);
                    }
                }
            }

            let mut out_p = det.person.clone();
            out_p.track_id = track.track_id;
            if out_p.corner.is_none() {
                out_p.corner = track.corner;
            } else {
                track.corner = out_p.corner;
            }
            emitted.push((det.orig_idx, out_p, det.embed.clone()));
        }

        // Age out unmatched tracks; retire tracks stuck on low-confidence detections.
        for (ti, matched) in track_matched.iter().enumerate() {
            if !matched {
                self.tracks[ti].misses = self.tracks[ti].misses.saturating_add(1);
            }
        }
        let max_age = self.max_age;
        self.tracks
            .retain(|t| t.misses <= max_age && t.low_conf_streak < MAX_LOW_CONF_STREAK);

        // Spawn new tracks for unmatched high-confidence detections.
        for di in high_det_idxs {
            if det_matched[di] {
                continue;
            }
            let det = &valid[di];
            let track_id = self.next_track_id;
            self.next_track_id = self.next_track_id.saturating_add(1);

            let mut out_p = det.person.clone();
            out_p.track_id = track_id;

            let initial_clean_hits = if det.embed.is_some() && !det.in_clinch && !det.near_other {
                1
            } else {
                0
            };
            self.tracks.push(Track {
                track_id,
                last_bbox: det.person.bbox,
                velocity: [0.0, 0.0],
                last_frame_idx: frame_idx,
                last_pts_ms: pts_ms,
                last_kpts: det.person.kpts,
                last_smooth_kpts: det.person.smooth_kpts,
                last_conf: det.person.conf,
                corner: out_p.corner,
                embed: det.embed.clone(),
                anchor_embed: det.embed.clone(),
                clean_embed_hits: initial_clean_hits,
                low_conf_streak: 0,
                misses: 0,
                hits: 1,
            });
            emitted.push((det.orig_idx, out_p, det.embed.clone()));
        }

        emitted.sort_by_key(|(orig_idx, _, _)| *orig_idx);
        let mut out_persons = Vec::with_capacity(emitted.len());
        let mut out_embeds = Vec::with_capacity(emitted.len());
        for (_, p, e) in emitted {
            out_persons.push(p);
            out_embeds.push(e);
        }
        (out_persons, out_embeds)
    }
}

impl Default for FighterTracker {
    fn default() -> Self {
        Self::new()
    }
}
