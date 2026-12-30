use std::collections::{HashMap, HashSet};

use boxing_domain::{Corner, DetectedPerson, Point2D, PoseFrame, RingCalibration, RoundSegment};

use crate::filter::ankle_midpoint;
use crate::reid::{appearance_distance, average_embeds, is_usable_embed, AppearanceEmbed};
use crate::yolo_ort::bbox_iou;

const START_WINDOW_MS: u64 = 2_000;
const TRAILING_REST_FALLBACK_MS: u64 = 30_000;

fn is_rest_segment(seg: &RoundSegment) -> bool {
    let upper = seg.label.trim().to_ascii_uppercase();
    upper == "REST" || upper.starts_with("REST") || seg.label.contains("휴식")
}

fn collect_assignment_windows(rounds: &[RoundSegment]) -> (Vec<(u64, u64)>, bool) {
    let mut explicit_rests: Vec<(u64, u64)> = Vec::new();
    let mut active_rounds: Vec<&RoundSegment> = Vec::new();

    for seg in rounds {
        if seg.end_ms <= seg.start_ms {
            continue;
        }
        if is_rest_segment(seg) {
            explicit_rests.push((seg.start_ms, seg.end_ms));
        } else {
            active_rounds.push(seg);
        }
    }

    active_rounds.sort_by_key(|r| (r.start_ms, r.end_ms));
    let first_is_partial = active_rounds.first().is_some_and(|r| r.is_partial);

    let mut windows = explicit_rests.clone();

    if let Some(first) = active_rounds.first() {
        if !first.is_partial {
            if first.start_ms > 0 {
                windows.push((0, first.start_ms));
            } else {
                windows.push((0, START_WINDOW_MS));
            }
        }
    }

    for pair in active_rounds.windows(2) {
        let gap_start = pair[0].end_ms;
        let gap_end = pair[1].start_ms;
        if gap_end > gap_start {
            windows.push((gap_start, gap_end));
        }
    }

    if let Some(last) = active_rounds.last() {
        let covered_by_explicit_rest = explicit_rests.iter().any(|&(_, e)| e > last.end_ms);
        if !covered_by_explicit_rest {
            windows.push((
                last.end_ms,
                last.end_ms.saturating_add(TRAILING_REST_FALLBACK_MS),
            ));
        }
    }

    windows.sort_by_key(|&(s, e)| (s, e));
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (s, e) in windows {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }

    (merged, first_is_partial)
}

fn median(vals: &mut [f32]) -> f32 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len().is_multiple_of(2) {
        0.5 * (vals[mid - 1] + vals[mid])
    } else {
        vals[mid]
    }
}

fn dist(a: (f32, f32), b: Point2D) -> f32 {
    (a.0 - b.x).hypot(a.1 - b.y)
}

fn bbox_center_height(bbox: [f32; 4]) -> Option<(f32, f32, f32)> {
    if !bbox.iter().all(|v| v.is_finite()) || bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
        return None;
    }
    Some(((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5, bbox[3] - bbox[1]))
}

fn assign_window_by_corner_post(
    frames: &[PoseFrame],
    frame_order: &[usize],
    w_start: u64,
    w_end: u64,
    calib: &RingCalibration,
    excluded_anchor_tids: &HashSet<u32>,
) -> Option<(u64, HashMap<u32, Corner>)> {
    if !calib.red_post.x.is_finite()
        || !calib.red_post.y.is_finite()
        || !calib.blue_post.x.is_finite()
        || !calib.blue_post.y.is_finite()
    {
        return None;
    }

    let post_sep = (calib.red_post.x - calib.blue_post.x).hypot(calib.red_post.y - calib.blue_post.y);
    if !post_sep.is_finite() || post_sep <= 1e-3 {
        return None;
    }

    let mut obs: HashMap<u32, (Vec<f32>, Vec<f32>)> = HashMap::new();
    let mut first_obs_ms: Option<u64> = None;

    for &idx in frame_order {
        let frame = &frames[idx];
        if frame.pts_ms < w_start || frame.pts_ms >= w_end {
            continue;
        }
        for person in &frame.persons {
            if let Some((ax, ay)) = ankle_midpoint(person) {
                let entry = obs.entry(person.track_id).or_default();
                entry.0.push(ax);
                entry.1.push(ay);
                if first_obs_ms.is_none() {
                    first_obs_ms = Some(frame.pts_ms);
                }
            }
        }
    }

    let obs_ms = first_obs_ms?;
    let mut tracks: Vec<(u32, usize, (f32, f32))> = obs
        .into_iter()
        .map(|(tid, (mut xs, mut ys))| {
            let count = xs.len();
            (tid, count, (median(&mut xs), median(&mut ys)))
        })
        .collect();

    if !excluded_anchor_tids.is_empty() {
        let filtered: Vec<(u32, usize, (f32, f32))> = tracks
            .iter()
            .filter(|(tid, _, _)| !excluded_anchor_tids.contains(tid))
            .cloned()
            .collect();
        if filtered.len() >= 2 {
            tracks = filtered;
        }
    }

    // Prefer the two most-observed tracks (tie-break deterministically by track_id).
    tracks.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut map = HashMap::new();
    match tracks.as_slice() {
        [] => return None,
        [(tid, _, pos)] => {
            let corner = if dist(*pos, calib.red_post) <= dist(*pos, calib.blue_post) {
                Corner::Red
            } else {
                Corner::Blue
            };
            map.insert(*tid, corner);
        }
        [(id_a, _, pos_a), (id_b, _, pos_b), ..] => {
            let cost_ab = dist(*pos_a, calib.red_post) + dist(*pos_b, calib.blue_post);
            let cost_ba = dist(*pos_a, calib.blue_post) + dist(*pos_b, calib.red_post);
            if cost_ab <= cost_ba {
                map.insert(*id_a, Corner::Red);
                map.insert(*id_b, Corner::Blue);
            } else {
                map.insert(*id_a, Corner::Blue);
                map.insert(*id_b, Corner::Red);
            }
        }
    }

    Some((obs_ms, map))
}

fn recover_missing_round_corners(
    frames: &mut [PoseFrame],
    order: &[usize],
    rounds: &[RoundSegment],
    excluded_tids: &HashSet<u32>,
) {
    let mut active_rounds: Vec<&RoundSegment> = rounds
        .iter()
        .filter(|r| !is_rest_segment(r) && r.end_ms > r.start_ms)
        .collect();
    active_rounds.sort_by_key(|r| (r.start_ms, r.end_ms));

    for (ri, round) in active_rounds.iter().enumerate() {
        let next_start = active_rounds.get(ri + 1).map(|r| r.start_ms);
        let round_indices: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&idx| {
                let pts = frames[idx].pts_ms;
                pts >= round.start_ms
                    && match next_start {
                        Some(ns) if ns == round.end_ms => pts < round.end_ms,
                        _ => pts <= round.end_ms,
                    }
            })
            .collect();

        for (target, other) in [(Corner::Blue, Corner::Red), (Corner::Red, Corner::Blue)] {
            let mut present_count = 0usize;
            let mut missing_indices: Vec<usize> = Vec::new();
            let mut other_tids: HashSet<u32> = HashSet::new();

            for &idx in &round_indices {
                let frame = &frames[idx];
                let mut has_target = false;
                let mut has_other = false;
                for p in &frame.persons {
                    if p.corner == Some(target) {
                        has_target = true;
                    } else if p.corner == Some(other) {
                        has_other = true;
                        other_tids.insert(p.track_id);
                    }
                }
                if has_target {
                    present_count += 1;
                } else if has_other {
                    missing_indices.push(idx);
                }
            }

            let total_ref = present_count + missing_indices.len();
            if missing_indices.len() < 3 || total_ref == 0 || present_count * 100 >= total_ref * 65 {
                continue;
            }

            let mut cand_counts: HashMap<u32, usize> = HashMap::new();
            for &idx in &missing_indices {
                let frame = &frames[idx];
                let Some(other_person) = frame.persons.iter().find(|p| p.corner == Some(other)) else {
                    continue;
                };
                let Some((ocx, ocy, oh)) = bbox_center_height(other_person.bbox) else {
                    continue;
                };
                for p in &frame.persons {
                    if p.corner.is_some()
                        || other_tids.contains(&p.track_id)
                        || excluded_tids.contains(&p.track_id)
                    {
                        continue;
                    }
                    let Some((pcx, pcy, ph)) = bbox_center_height(p.bbox) else {
                        continue;
                    };
                    let ratio = ph / oh;
                    let avg_h = (oh + ph) * 0.5;
                    let dist_c = (pcx - ocx).hypot(pcy - ocy);
                    if (0.55..=1.75).contains(&ratio) && dist_c <= 2.5 * avg_h {
                        *cand_counts.entry(p.track_id).or_insert(0) += 1;
                    }
                }
            }

            let min_hits = 3.max(missing_indices.len() / 5);
            let Some((best_tid, best_count)) = cand_counts
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            else {
                continue;
            };
            if best_count < min_hits {
                continue;
            }

            for idx in missing_indices {
                let frame = &mut frames[idx];
                if frame.persons.iter().any(|p| p.corner == Some(target)) {
                    continue;
                }
                if let Some(p) = frame
                    .persons
                    .iter_mut()
                    .find(|p| p.track_id == best_tid && p.corner.is_none())
                {
                    p.corner = Some(target);
                }
            }
        }
    }
}

fn assign_corners_inner(
    frames: &mut [PoseFrame],
    rounds: &[RoundSegment],
    calib: &RingCalibration,
    excluded_anchor_tids: &HashSet<u32>,
) -> Vec<u64> {
    if frames.is_empty() {
        return Vec::new();
    }

    let mut order: Vec<usize> = (0..frames.len()).collect();
    order.sort_by_key(|&i| frames[i].pts_ms);

    let (windows, first_is_partial) = collect_assignment_windows(rounds);
    let mut window_results: Vec<(u64, u64, HashMap<u32, Corner>)> = Vec::new();

    for (w_start, w_end) in windows {
        if let Some((obs_ms, map)) = assign_window_by_corner_post(
            frames,
            &order,
            w_start,
            w_end,
            calib,
            excluded_anchor_tids,
        ) {
            window_results.push((w_start, obs_ms, map));
        }
    }

    if window_results.is_empty() && !rounds.is_empty() {
        let span_start = rounds.iter().map(|r| r.start_ms).min().unwrap_or(0);
        let max_end = rounds.iter().map(|r| r.end_ms).max().unwrap_or(0);
        let span_end = if max_end == 0 {
            u64::MAX
        } else {
            max_end.saturating_add(1)
        };
        if let Some((obs_ms, map)) = assign_window_by_corner_post(
            frames,
            &order,
            span_start,
            span_end,
            calib,
            excluded_anchor_tids,
        ) {
            window_results.push((0, obs_ms, map));
        }
    }

    if window_results.is_empty() {
        return Vec::new();
    }

    // Detect suspected ID swaps across consecutive rest windows.
    let mut suspected_swaps: Vec<u64> = Vec::new();
    let mut active_map = window_results[0].2.clone();
    for (_, obs_ms, next_map) in window_results.iter().skip(1) {
        let disagrees = next_map.iter().any(|(tid, corner)| {
            active_map
                .get(tid)
                .is_some_and(|prev| prev != corner)
        });
        if disagrees {
            suspected_swaps.push(*obs_ms);
        }
        active_map = next_map.clone();
    }

    // Apply corner assignments chronologically.
    let mut active_idx = 0_usize;
    let first_start = window_results[0].0;
    for &idx in &order {
        let pts = frames[idx].pts_ms;
        if pts < first_start && !first_is_partial {
            continue;
        }
        while active_idx + 1 < window_results.len() && pts >= window_results[active_idx + 1].0 {
            active_idx += 1;
        }
        let map = &window_results[active_idx].2;
        for person in &mut frames[idx].persons {
            person.corner = map.get(&person.track_id).copied();
        }
    }

    recover_missing_round_corners(frames, &order, rounds, excluded_anchor_tids);

    suspected_swaps
}

/// Assigns `Corner::Red` / `Corner::Blue` strictly by corner-post proximity during
/// rest/start windows (never headgear or glove color).
/// For partial Round 1 (`is_partial == true`), propagates the first rest break's
/// `track_id -> Corner` mapping backward to `t = 0`.
/// Returns timestamps (in ms) where a subsequent rest break disagrees with the active
/// mapping (suspected ID swap).
pub fn assign_corners_and_backpropagate(
    frames: &mut [PoseFrame],
    rounds: &[RoundSegment],
    calib: &RingCalibration,
) -> Vec<u64> {
    assign_corners_inner(frames, rounds, calib, &HashSet::new())
}

/// Assigns corners on uncalibrated videos while excluding tracks pinned near the
/// extreme left/right image margins (`< 8%` or `> 92%` median X) from becoming
/// corner-post anchors or mid-round recovery candidates.
pub fn assign_corners_uncalibrated(
    frames: &mut [PoseFrame],
    rounds: &[RoundSegment],
    width: u32,
    height: u32,
) -> Vec<u64> {
    let w = if width > 0 { width as f32 } else { 1280.0 };
    let h = if height > 0 { height as f32 } else { 720.0 };
    let fallback_calib = RingCalibration {
        corners: [
            Point2D { x: 0.0, y: 0.0 },
            Point2D { x: w, y: 0.0 },
            Point2D { x: w, y: h },
            Point2D { x: 0.0, y: h },
        ],
        width_m: 5.5,
        height_m: 5.5,
        red_post: Point2D {
            x: w * 0.15,
            y: h * 0.5,
        },
        blue_post: Point2D {
            x: w * 0.85,
            y: h * 0.5,
        },
    };

    let mut xs_by_tid: HashMap<u32, Vec<f32>> = HashMap::new();
    for frame in frames.iter() {
        for person in &frame.persons {
            let anchor_x = ankle_midpoint(person)
                .map(|(ax, _)| ax)
                .or_else(|| bbox_center_height(person.bbox).map(|(cx, _, _)| cx));
            if let Some(ax) = anchor_x {
                if ax.is_finite() {
                    xs_by_tid.entry(person.track_id).or_default().push(ax);
                }
            }
        }
    }

    let left_margin = w * 0.08;
    let right_margin = w * 0.92;
    let mut excluded_anchor_tids = HashSet::new();
    for (tid, mut xs) in xs_by_tid {
        if !xs.is_empty() {
            let med_x = median(&mut xs);
            if med_x < left_margin || med_x > right_margin {
                excluded_anchor_tids.insert(tid);
            }
        }
    }

    assign_corners_inner(frames, rounds, &fallback_calib, &excluded_anchor_tids)
}

/// Swaps `Corner::Red <-> Corner::Blue` for all frames with `pts_ms >= from_ms`
/// without re-running pose inference. Leaves `None` unchanged.
pub fn swap_corners_in_frames(frames: &mut [PoseFrame], from_ms: u64) {
    for frame in frames.iter_mut() {
        if frame.pts_ms >= from_ms {
            for person in &mut frame.persons {
                person.corner = match person.corner {
                    Some(Corner::Red) => Some(Corner::Blue),
                    Some(Corner::Blue) => Some(Corner::Red),
                    None => None,
                };
            }
        }
    }
}

const DP_MAX_CANDS: usize = 4;
const DP_MAX_STATES: usize = 21; // (None/0..3) x (None/0..3) with r != b
const MISSING_ROLE_PENALTY: f32 = 1.65;
const PROTO_MAX_SAMPLES: usize = 30;
const PROTO_MAX_WINDOW_MS: u64 = 25_000;
const PROTO_MAX_GAP_MS: u64 = 1_000;
const GHOST_GRID_X: usize = 16;
const GHOST_GRID_Y: usize = 8;

#[derive(Debug, Clone, Copy)]
struct FighterPos {
    pts_ms: u64,
    track_id: u32,
    cx: f32,
    cy: f32,
    h: f32,
}

#[derive(Debug, Clone)]
struct FrameCand<'a> {
    person_idx: usize,
    track_id: u32,
    cx: f32,
    cy: f32,
    h: f32,
    conf: f32,
    bbox: [f32; 4],
    embed: Option<&'a AppearanceEmbed>,
    max_iou_other: f32,
    rank_score: f32,
}

type DpState = (Option<usize>, Option<usize>);

#[derive(Debug, Clone, Copy)]
struct DpCell {
    cost: f32,
    last_red: Option<FighterPos>,
    last_blue: Option<FighterPos>,
    prev_state: usize,
}

fn valid_kpts_count(p: &DetectedPerson) -> usize {
    p.kpts
        .iter()
        .filter(|k| k.x.is_finite() && k.y.is_finite() && k.conf.is_finite() && k.conf >= 0.25)
        .count()
}

fn ghost_cell_key(cx: f32, cy: f32, w: f32, h: f32) -> (usize, usize) {
    let gx = ((cx / w.max(1.0)) * GHOST_GRID_X as f32)
        .floor()
        .clamp(0.0, (GHOST_GRID_X - 1) as f32) as usize;
    let gy = ((cy / h.max(1.0)) * GHOST_GRID_Y as f32)
        .floor()
        .clamp(0.0, (GHOST_GRID_Y - 1) as f32) as usize;
    (gx, gy)
}

fn build_ghost_filters(
    frames: &[PoseFrame],
    w: f32,
    h: f32,
    calibrated: bool,
) -> (HashSet<u32>, HashSet<(usize, usize)>) {
    if calibrated {
        return (HashSet::new(), HashSet::new());
    }
    struct TrackAccum {
        xs: Vec<f32>,
        conf_sum: f32,
        count: usize,
    }
    let mut tracks: HashMap<u32, TrackAccum> = HashMap::new();
    let mut edge_cell_low_conf: HashMap<(usize, usize), usize> = HashMap::new();

    for frame in frames {
        for p in &frame.persons {
            let Some((cx, cy, _)) = bbox_center_height(p.bbox) else {
                continue;
            };
            let conf = if p.conf.is_finite() { p.conf } else { 0.0 };
            let entry = tracks.entry(p.track_id).or_insert_with(|| TrackAccum {
                xs: Vec::new(),
                conf_sum: 0.0,
                count: 0,
            });
            entry.xs.push(cx);
            entry.conf_sum += conf;
            entry.count += 1;

            if (cx < 0.15 * w || cx > 0.85 * w) && conf < 0.60 {
                let cell = ghost_cell_key(cx, cy, w, h);
                *edge_cell_low_conf.entry(cell).or_insert(0) += 1;
            }
        }
    }

    let mut static_ghost_tids = HashSet::new();
    for (tid, mut acc) in tracks {
        if acc.xs.is_empty() {
            continue;
        }
        let med_x = median(&mut acc.xs);
        let mean_conf = acc.conf_sum / acc.count as f32;
        let mean_x = acc.xs.iter().sum::<f32>() / acc.count as f32;
        let var_x = acc
            .xs
            .iter()
            .map(|&x| {
                let d = x - mean_x;
                d * d
            })
            .sum::<f32>()
            / acc.count as f32;
        let std_x = var_x.sqrt();

        if med_x < 0.10 * w
            || med_x > 0.90 * w
            || (acc.count >= 10
                && mean_conf < 0.56
                && (med_x < 0.15 * w || med_x > 0.85 * w)
                && std_x < 0.04 * w)
        {
            static_ghost_tids.insert(tid);
        }
    }

    let ghost_cells = edge_cell_low_conf
        .into_iter()
        .filter_map(|(cell, cnt)| (cnt >= 10).then_some(cell))
        .collect();

    (static_ghost_tids, ghost_cells)
}

fn is_candidate_det(
    p: &DetectedPerson,
    w: f32,
    h: f32,
    calibrated: bool,
    static_ghost_tids: &HashSet<u32>,
    ghost_cells: &HashSet<(usize, usize)>,
) -> bool {
    let Some((cx, cy, _)) = bbox_center_height(p.bbox) else {
        return false;
    };
    if !p.conf.is_finite() || p.conf < 0.30 || valid_kpts_count(p) < 5 {
        return false;
    }
    if static_ghost_tids.contains(&p.track_id) {
        return false;
    }
    if !calibrated {
        if cx < 0.08 * w || cx > 0.92 * w {
            return false;
        }
        if (cx < 0.12 * w || cx > 0.88 * w) && p.conf < 0.65 {
            return false;
        }
        let cell = ghost_cell_key(cx, cy, w, h);
        if ghost_cells.contains(&cell) && p.conf < 0.62 {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn build_frame_candidates<'a>(
    frame: &PoseFrame,
    embeds: Option<&'a [Option<AppearanceEmbed>]>,
    w: f32,
    h: f32,
    calibrated: bool,
    static_ghost_tids: &HashSet<u32>,
    ghost_cells: &HashSet<(usize, usize)>,
    forced_tids: Option<(u32, u32)>,
) -> Vec<FrameCand<'a>> {
    let mut cands: Vec<FrameCand<'a>> = Vec::new();
    for (p_idx, p) in frame.persons.iter().enumerate() {
        let is_forced =
            forced_tids.is_some_and(|(rt, bt)| p.track_id == rt || p.track_id == bt);
        if !is_forced
            && !is_candidate_det(p, w, h, calibrated, static_ghost_tids, ghost_cells)
        {
            continue;
        }
        let Some((cx, cy, bh)) = bbox_center_height(p.bbox) else {
            continue;
        };
        let conf = if p.conf.is_finite() { p.conf } else { 0.0 };
        let vk = valid_kpts_count(p);
        let central_bonus = if cx >= 0.18 * w && cx <= 0.82 * w {
            0.25
        } else {
            0.0
        };
        let rank_score = conf * 2.0 + (vk as f32 / 17.0) + central_bonus;
        let embed = embeds
            .and_then(|es| es.get(p_idx))
            .and_then(|opt| opt.as_ref())
            .filter(|e| is_usable_embed(e));
        cands.push(FrameCand {
            person_idx: p_idx,
            track_id: p.track_id,
            cx,
            cy,
            h: bh,
            conf,
            bbox: p.bbox,
            embed,
            max_iou_other: 0.0,
            rank_score,
        });
    }

    for i in 0..cands.len() {
        let mut max_iou = 0.0f32;
        for j in 0..cands.len() {
            if i != j {
                max_iou = max_iou.max(bbox_iou(cands[i].bbox, cands[j].bbox));
            }
        }
        cands[i].max_iou_other = max_iou;
    }

    cands.sort_by(|a, b| {
        let a_forced = forced_tids
            .is_some_and(|(rt, bt)| a.track_id == rt || a.track_id == bt);
        let b_forced = forced_tids
            .is_some_and(|(rt, bt)| b.track_id == rt || b.track_id == bt);
        b_forced
            .cmp(&a_forced)
            .then_with(|| b.rank_score.total_cmp(&a.rank_score))
            .then_with(|| a.track_id.cmp(&b.track_id))
    });
    cands.truncate(DP_MAX_CANDS);
    cands
}

#[allow(clippy::too_many_arguments)]
fn find_anchor_calibrated(
    frames: &[PoseFrame],
    order: &[usize],
    rounds: &[RoundSegment],
    calib: &RingCalibration,
    w: f32,
    h: f32,
    static_ghost_tids: &HashSet<u32>,
    ghost_cells: &HashSet<(usize, usize)>,
) -> Option<(usize, u32, u32)> {
    let (windows, _) = collect_assignment_windows(rounds);
    let mut chosen: Option<(u64, u64, u32, u32)> = None;

    for (ws, we) in windows {
        if let Some((_, map)) =
            assign_window_by_corner_post(frames, order, ws, we, calib, static_ghost_tids)
        {
            let red_tid = map.iter().find(|&(_, &c)| c == Corner::Red).map(|(&t, _)| t);
            let blue_tid = map
                .iter()
                .find(|&(_, &c)| c == Corner::Blue)
                .map(|(&t, _)| t);
            if let (Some(rt), Some(bt)) = (red_tid, blue_tid) {
                chosen = Some((ws, we, rt, bt));
                break;
            }
        }
    }

    if let Some((ws, we, rt, bt)) = chosen {
        // Prefer earliest clean separated frame in the anchor window with both anchor tracks.
        let mut fallback_both: Option<usize> = None;
        let mut fallback_any: Option<usize> = None;
        for (ord_i, &fi) in order.iter().enumerate() {
            let fr = &frames[fi];
            if fr.pts_ms < ws || fr.pts_ms >= we {
                continue;
            }
            let pr = fr.persons.iter().find(|p| p.track_id == rt);
            let pb = fr.persons.iter().find(|p| p.track_id == bt);
            match (pr, pb) {
                (Some(r), Some(b)) => {
                    if fallback_both.is_none() {
                        fallback_both = Some(ord_i);
                    }
                    if bbox_iou(r.bbox, b.bbox) < 0.25 {
                        return Some((ord_i, rt, bt));
                    }
                }
                (Some(_), None) | (None, Some(_)) if fallback_any.is_none() => {
                    fallback_any = Some(ord_i);
                }
                _ => {}
            }
        }
        if let Some(oi) = fallback_both.or(fallback_any) {
            return Some((oi, rt, bt));
        }
        // Fallback to first frame anywhere where both appear.
        if let Some(oi) = order.iter().position(|&fi| {
            let fr = &frames[fi];
            fr.persons.iter().any(|p| p.track_id == rt)
                && fr.persons.iter().any(|p| p.track_id == bt)
        }) {
            return Some((oi, rt, bt));
        }
    }

    // Fallback: earliest clean 2-candidate frame in first active round (or entire session).
    let (r_start, r_end) = rounds
        .iter()
        .filter(|r| !is_rest_segment(r) && r.end_ms > r.start_ms)
        .min_by_key(|r| r.start_ms)
        .map_or((0, u64::MAX), |r| (r.start_ms, r.end_ms));

    for (ord_i, &fi) in order.iter().enumerate() {
        let fr = &frames[fi];
        if fr.pts_ms < r_start || fr.pts_ms > r_end {
            continue;
        }
        let clean: Vec<&DetectedPerson> = fr
            .persons
            .iter()
            .filter(|p| {
                is_candidate_det(p, w, h, true, static_ghost_tids, ghost_cells)
                    && p.conf >= 0.55
                    && valid_kpts_count(p) >= 7
            })
            .collect();
        if clean.len() < 2 {
            continue;
        }
        for i in 0..clean.len() {
            for j in (i + 1)..clean.len() {
                if bbox_iou(clean[i].bbox, clean[j].bbox) < 0.25 {
                    let pa = ankle_midpoint(clean[i])
                        .or_else(|| bbox_center_height(clean[i].bbox).map(|(x, y, _)| (x, y)))
                        .unwrap_or((0.0, 0.0));
                    let pb = ankle_midpoint(clean[j])
                        .or_else(|| bbox_center_height(clean[j].bbox).map(|(x, y, _)| (x, y)))
                        .unwrap_or((0.0, 0.0));
                    let cost_ab = dist(pa, calib.red_post) + dist(pb, calib.blue_post);
                    let cost_ba = dist(pa, calib.blue_post) + dist(pb, calib.red_post);
                    let (rt, bt) = if cost_ab <= cost_ba {
                        (clean[i].track_id, clean[j].track_id)
                    } else {
                        (clean[j].track_id, clean[i].track_id)
                    };
                    return Some((ord_i, rt, bt));
                }
            }
        }
    }
    None
}

fn find_anchor_uncalibrated(
    frames: &[PoseFrame],
    order: &[usize],
    rounds: &[RoundSegment],
    w: f32,
    h: f32,
    static_ghost_tids: &HashSet<u32>,
    ghost_cells: &HashSet<(usize, usize)>,
) -> Option<(usize, u32, u32)> {
    let (r_start, r_end) = rounds
        .iter()
        .filter(|r| !is_rest_segment(r) && r.end_ms > r.start_ms)
        .min_by_key(|r| r.start_ms)
        .map_or((0, u64::MAX), |r| (r.start_ms, r.end_ms));

    let clean_on_frame = |fr: &PoseFrame| -> Vec<usize> {
        fr.persons
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                let (cx, _, _) = bbox_center_height(p.bbox)?;
                (is_candidate_det(p, w, h, false, static_ghost_tids, ghost_cells)
                    && p.conf >= 0.60
                    && valid_kpts_count(p) >= 8
                    && cx >= 0.10 * w
                    && cx <= 0.90 * w)
                    .then_some(i)
            })
            .collect()
    };

    let mut first_ord: Option<usize> = None;
    let mut first_pair: Option<(u32, u32)> = None;
    for search_all in [false, true] {
        for (ord_i, &fi) in order.iter().enumerate() {
            let fr = &frames[fi];
            if !search_all && (fr.pts_ms < r_start || fr.pts_ms > r_end) {
                continue;
            }
            let clean = clean_on_frame(fr);
            if clean.len() < 2 {
                continue;
            }
            for i in 0..clean.len() {
                for j in (i + 1)..clean.len() {
                    let pa = &fr.persons[clean[i]];
                    let pb = &fr.persons[clean[j]];
                    if bbox_iou(pa.bbox, pb.bbox) < 0.20 {
                        first_ord = Some(ord_i);
                        first_pair = Some((pa.track_id, pb.track_id));
                        break;
                    }
                }
                if first_ord.is_some() {
                    break;
                }
            }
            if first_ord.is_some() {
                break;
            }
        }
        if first_ord.is_some() {
            break;
        }
    }

    let start_ord = first_ord?;
    let start_pts = frames[order[start_ord]].pts_ms;
    let cluster_end = start_pts.saturating_add(15_000);

    let mut xs_by_tid: HashMap<u32, Vec<f32>> = HashMap::new();
    for &fi in &order[start_ord..] {
        let fr = &frames[fi];
        if fr.pts_ms > cluster_end {
            break;
        }
        for pi in clean_on_frame(fr) {
            let p = &fr.persons[pi];
            if let Some((cx, _, _)) = bbox_center_height(p.bbox) {
                xs_by_tid.entry(p.track_id).or_default().push(cx);
            }
        }
    }

    let mut ranked: Vec<(u32, usize, f32)> = xs_by_tid
        .into_iter()
        .map(|(tid, mut xs)| {
            let cnt = xs.len();
            (tid, cnt, median(&mut xs))
        })
        .collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let (tid_a, med_a, tid_b, med_b) = if ranked.len() >= 2 {
        (ranked[0].0, ranked[0].2, ranked[1].0, ranked[1].2)
    } else if let Some((pa, pb)) = first_pair {
        let fr = &frames[order[start_ord]];
        let ma = fr
            .persons
            .iter()
            .find(|p| p.track_id == pa)
            .and_then(|p| bbox_center_height(p.bbox))
            .map_or(0.0, |(cx, _, _)| cx);
        let mb = fr
            .persons
            .iter()
            .find(|p| p.track_id == pb)
            .and_then(|p| bbox_center_height(p.bbox))
            .map_or(1.0, |(cx, _, _)| cx);
        (pa, ma, pb, mb)
    } else {
        return None;
    };

    let anchor_ord = order[start_ord..]
        .iter()
        .enumerate()
        .find_map(|(offset, &fi)| {
            let fr = &frames[fi];
            if fr.pts_ms > cluster_end {
                return None;
            }
            let pa = fr.persons.iter().find(|p| p.track_id == tid_a)?;
            let pb = fr.persons.iter().find(|p| p.track_id == tid_b)?;
            (bbox_iou(pa.bbox, pb.bbox) < 0.20).then_some(start_ord + offset)
        })
        .unwrap_or(start_ord);

    let anchor_frame = &frames[order[anchor_ord]];
    let cx_a = anchor_frame
        .persons
        .iter()
        .find(|p| p.track_id == tid_a)
        .and_then(|p| bbox_center_height(p.bbox))
        .map_or(med_a, |(cx, _, _)| cx);
    let cx_b = anchor_frame
        .persons
        .iter()
        .find(|p| p.track_id == tid_b)
        .and_then(|p| bbox_center_height(p.bbox))
        .map_or(med_b, |(cx, _, _)| cx);

    let (red_tid, blue_tid) = if cx_a < cx_b || ((cx_a - cx_b).abs() <= f32::EPSILON && med_a <= med_b) {
        (tid_a, tid_b)
    } else {
        (tid_b, tid_a)
    };

    Some((anchor_ord, red_tid, blue_tid))
}

fn collect_pure_prototype<'a>(
    frames: &[PoseFrame],
    frame_embeds: &'a [Vec<Option<AppearanceEmbed>>],
    order: &[usize],
    anchor_ord: usize,
    target_tid: u32,
) -> Option<AppearanceEmbed> {
    let anchor_pts = frames[order[anchor_ord]].pts_ms;
    let mut samples: Vec<&'a AppearanceEmbed> = Vec::new();

    let push_if_clean = |fi: usize, samples: &mut Vec<&'a AppearanceEmbed>, seed: bool| -> bool {
        let fr = &frames[fi];
        let Some((p_idx, p)) = fr
            .persons
            .iter()
            .enumerate()
            .find(|(_, p)| p.track_id == target_tid)
        else {
            return true; // track temporarily absent (caller checks gap)
        };
        let Some((tcx, tcy, th)) = bbox_center_height(p.bbox) else {
            return false;
        };
        let mut max_iou = 0.0f32;
        let mut min_sep_ratio = f32::INFINITY;
        for (oi, op) in fr.persons.iter().enumerate() {
            if oi == p_idx {
                continue;
            }
            max_iou = max_iou.max(bbox_iou(p.bbox, op.bbox));
            if let Some((ocx, ocy, oh)) = bbox_center_height(op.bbox) {
                let avg_h = ((th + oh) * 0.5).max(1.0);
                min_sep_ratio = min_sep_ratio.min((tcx - ocx).hypot(tcy - ocy) / avg_h);
            }
        }
        if !seed && max_iou > 0.15 {
            // Stop collecting once track hits a clinch to prevent contamination.
            return false;
        }
        let emb_opt = frame_embeds
            .get(fi)
            .and_then(|es| es.get(p_idx))
            .and_then(|opt| opt.as_ref())
            .filter(|e| is_usable_embed(e));
        if let Some(emb) = emb_opt {
            let quality_ok = seed
                || (p.conf >= 0.65
                    && valid_kpts_count(p) >= 10
                    && max_iou < 0.15
                    && min_sep_ratio >= 0.55);
            if quality_ok {
                samples.push(emb);
            }
        }
        true
    };

    // Seed with anchor frame if clean/usable.
    let _ = push_if_clean(order[anchor_ord], &mut samples, true);

    // Walk forward outward from anchor.
    let mut last_seen_pts = anchor_pts;
    for &fi in &order[(anchor_ord + 1)..] {
        if samples.len() >= PROTO_MAX_SAMPLES {
            break;
        }
        let pts = frames[fi].pts_ms;
        if pts.saturating_sub(anchor_pts) > PROTO_MAX_WINDOW_MS
            || pts.saturating_sub(last_seen_pts) > PROTO_MAX_GAP_MS
        {
            break;
        }
        let has_tid = frames[fi].persons.iter().any(|p| p.track_id == target_tid);
        if has_tid {
            last_seen_pts = pts;
            if !push_if_clean(fi, &mut samples, false) {
                break;
            }
        }
    }

    // Walk backward outward from anchor.
    let mut last_seen_pts = anchor_pts;
    for &fi in order[..anchor_ord].iter().rev() {
        if samples.len() >= PROTO_MAX_SAMPLES {
            break;
        }
        let pts = frames[fi].pts_ms;
        if anchor_pts.saturating_sub(pts) > PROTO_MAX_WINDOW_MS
            || last_seen_pts.saturating_sub(pts) > PROTO_MAX_GAP_MS
        {
            break;
        }
        let has_tid = frames[fi].persons.iter().any(|p| p.track_id == target_tid);
        if has_tid {
            last_seen_pts = pts;
            if !push_if_clean(fi, &mut samples, false) {
                break;
            }
        }
    }

    average_embeds(&samples)
}

fn enumerate_states(k: usize) -> Vec<(Option<usize>, Option<usize>)> {
    let mut states = Vec::with_capacity(DP_MAX_STATES);
    let opts = k + 1;
    for r in 0..opts {
        let r_opt = (r > 0).then(|| r - 1);
        for b in 0..opts {
            let b_opt = (b > 0).then(|| b - 1);
            if r_opt.is_some() && r_opt == b_opt {
                continue;
            }
            states.push((r_opt, b_opt));
        }
    }
    states
}

#[allow(clippy::too_many_arguments)]
fn role_step_cost(
    cand: Option<&FrameCand<'_>>,
    pts_t: u64,
    prev_pos: Option<FighterPos>,
    proto_self: Option<&AppearanceEmbed>,
    proto_other: Option<&AppearanceEmbed>,
    proto_sep: f32,
    w: f32,
    calibrated: bool,
) -> (f32, Option<FighterPos>) {
    let Some(c) = cand else {
        return (MISSING_ROLE_PENALTY, prev_pos);
    };
    let mut cost = (1.0 - c.conf).max(0.0) * 0.6;
    if !calibrated && (c.cx < 0.12 * w || c.cx > 0.88 * w) {
        cost += 0.45;
    }

    if proto_sep >= 0.12 && c.max_iou_other <= 0.30 {
        if let (Some(emb), Some(ps), Some(po)) = (c.embed, proto_self, proto_other) {
            let app_w = ((proto_sep - 0.10) / 0.25).clamp(0.4, 1.0) * 3.2;
            let d_self = appearance_distance(ps, emb);
            let d_other = appearance_distance(po, emb);
            cost += app_w * (d_self - 0.75 * d_other);
        }
    }

    if let Some(prev) = prev_pos {
        let dt_s = pts_t.abs_diff(prev.pts_ms) as f32 / 1000.0;
        let avg_h = ((prev.h + c.h) * 0.5).max(1.0);
        let disp_h = (c.cx - prev.cx).hypot(c.cy - prev.cy) / avg_h;
        let allowed_h = (0.45 + 1.6 * dt_s).min(3.5);
        if disp_h > allowed_h * 1.4 && dt_s <= 0.6 {
            cost += 4.0 + disp_h;
        } else {
            cost += 1.15 * (disp_h / allowed_h.max(0.45)).min(2.5);
        }
        if c.track_id == prev.track_id && disp_h < 0.8 {
            cost -= 0.18;
        }
    }

    let next_pos = FighterPos {
        pts_ms: pts_t,
        track_id: c.track_id,
        cx: c.cx,
        cy: c.cy,
        h: c.h,
    };
    (cost, Some(next_pos))
}

#[allow(clippy::too_many_arguments)]
fn run_viterbi_chain(
    ord_indices: &[usize],
    order: &[usize],
    frames: &[PoseFrame],
    all_cands: &[Vec<FrameCand<'_>>],
    all_states: &[Vec<DpState>],
    anchor_state_idx: usize,
    anchor_red_pos: Option<FighterPos>,
    anchor_blue_pos: Option<FighterPos>,
    proto_red: Option<&AppearanceEmbed>,
    proto_blue: Option<&AppearanceEmbed>,
    proto_sep: f32,
    w: f32,
    calibrated: bool,
) -> Vec<(usize, DpState)> {
    if ord_indices.is_empty() {
        return Vec::new();
    }
    let steps = ord_indices.len();
    let mut table: Vec<Vec<DpCell>> = Vec::with_capacity(steps);

    let s0 = ord_indices[0];
    let row0 = (0..all_states[s0].len())
        .map(|si| {
            if si == anchor_state_idx {
                DpCell {
                    cost: 0.0,
                    last_red: anchor_red_pos,
                    last_blue: anchor_blue_pos,
                    prev_state: 0,
                }
            } else {
                DpCell {
                    cost: f32::INFINITY,
                    last_red: None,
                    last_blue: None,
                    prev_state: 0,
                }
            }
        })
        .collect();
    table.push(row0);

    for step in 1..steps {
        let ord_i = ord_indices[step];
        let pts_t = frames[order[ord_i]].pts_ms;
        let cands = &all_cands[ord_i];
        let cur_states = &all_states[ord_i];
        let prev_row = &table[step - 1];
        let mut cur_row = Vec::with_capacity(cur_states.len());

        for &(r_opt, b_opt) in cur_states {
            let r_cand = r_opt.map(|ci| &cands[ci]);
            let b_cand = b_opt.map(|ci| &cands[ci]);
            let mut best = DpCell {
                cost: f32::INFINITY,
                last_red: None,
                last_blue: None,
                prev_state: 0,
            };
            for (psi, prev_cell) in prev_row.iter().enumerate() {
                if !prev_cell.cost.is_finite() {
                    continue;
                }
                let (rc, next_r) = role_step_cost(
                    r_cand,
                    pts_t,
                    prev_cell.last_red,
                    proto_red,
                    proto_blue,
                    proto_sep,
                    w,
                    calibrated,
                );
                let (bc, next_b) = role_step_cost(
                    b_cand,
                    pts_t,
                    prev_cell.last_blue,
                    proto_blue,
                    proto_red,
                    proto_sep,
                    w,
                    calibrated,
                );
                let total = prev_cell.cost + rc + bc;
                if total < best.cost {
                    best = DpCell {
                        cost: total,
                        last_red: next_r,
                        last_blue: next_b,
                        prev_state: psi,
                    };
                }
            }
            cur_row.push(best);
        }
        table.push(cur_row);
    }

    let last_row = table.last().expect("non-empty DP table");
    let mut best_si = last_row
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.cost.total_cmp(&b.1.cost))
        .map_or(0, |(idx, _)| idx);

    let mut out = Vec::with_capacity(steps);
    for step in (0..steps).rev() {
        let ord_i = ord_indices[step];
        out.push((ord_i, all_states[ord_i][best_si]));
        best_si = table[step][best_si].prev_state;
    }
    out
}

fn suppress_single_frame_spikes(frames: &mut [PoseFrame], order: &[usize]) {
    for corner in [Corner::Red, Corner::Blue] {
        let mut obs: Vec<(usize, usize, u64, f32, f32, f32)> = Vec::new();
        for &fi in order {
            let fr = &frames[fi];
            if let Some((pi, p)) = fr
                .persons
                .iter()
                .enumerate()
                .find(|(_, p)| p.corner == Some(corner))
            {
                if let Some((cx, cy, bh)) = bbox_center_height(p.bbox) {
                    obs.push((fi, pi, fr.pts_ms, cx, cy, bh));
                }
            }
        }
        if obs.len() < 3 {
            continue;
        }
        let mut to_clear: Vec<(usize, usize)> = Vec::new();
        for i in 1..(obs.len() - 1) {
            let (_, _, t0, x0, y0, h0) = obs[i - 1];
            let (fi, pi, t1, x1, y1, h1) = obs[i];
            let (_, _, t2, x2, y2, h2) = obs[i + 1];
            if t1.saturating_sub(t0) <= 400 && t2.saturating_sub(t1) <= 400 {
                let avg_h = ((h0 + h1 + h2) / 3.0).max(1.0);
                let d_prev = (x1 - x0).hypot(y1 - y0) / avg_h;
                let d_next = (x2 - x1).hypot(y2 - y1) / avg_h;
                let d_span = (x2 - x0).hypot(y2 - y0) / avg_h;
                if d_span < 0.5 && d_prev > 1.1 && d_next > 1.1 {
                    to_clear.push((fi, pi));
                }
            }
        }
        for (fi, pi) in to_clear {
            frames[fi].persons[pi].corner = None;
        }
    }
}

/// Assigns canonical `Corner::Red` and `Corner::Blue` globally across the whole video:
/// 1) Pre-filters edge spectators and static low-confidence ghost detections.
/// 2) Locks the initial Red/Blue anchor ONCE (corner posts when calibrated; leftmost/rightmost
///    clean initial pair when uncalibrated) and never re-flips corners mid-video.
/// 3) Builds pure multi-frame pre-clinch appearance prototypes per canonical fighter.
/// 4) Runs bidirectional 2-fighter Viterbi DP from the anchor and suppresses 1-frame spikes.
pub fn assign_corners_with_appearance(
    frames: &mut [PoseFrame],
    frame_embeds: &[Vec<Option<AppearanceEmbed>>],
    rounds: &[RoundSegment],
    calib: Option<&RingCalibration>,
    width: u32,
    height: u32,
) -> Vec<u64> {
    if frames.is_empty() {
        return Vec::new();
    }
    let w = if width > 0 { width as f32 } else { 1280.0 };
    let h = if height > 0 { height as f32 } else { 720.0 };
    let calibrated = calib.is_some();

    let mut order: Vec<usize> = (0..frames.len()).collect();
    order.sort_by_key(|&i| (frames[i].pts_ms, frames[i].frame_idx, i));

    let (static_ghost_tids, ghost_cells) = build_ghost_filters(frames, w, h, calibrated);

    let anchor = match calib {
        Some(c) => find_anchor_calibrated(
            frames,
            &order,
            rounds,
            c,
            w,
            h,
            &static_ghost_tids,
            &ghost_cells,
        ),
        None => find_anchor_uncalibrated(
            frames,
            &order,
            rounds,
            w,
            h,
            &static_ghost_tids,
            &ghost_cells,
        ),
    };

    let Some((anchor_ord, anchor_red_tid, anchor_blue_tid)) = anchor else {
        return match calib {
            Some(c) => assign_corners_and_backpropagate(frames, rounds, c),
            None => assign_corners_uncalibrated(frames, rounds, width, height),
        };
    };

    let proto_red = collect_pure_prototype(frames, frame_embeds, &order, anchor_ord, anchor_red_tid);
    let proto_blue =
        collect_pure_prototype(frames, frame_embeds, &order, anchor_ord, anchor_blue_tid);
    let proto_sep = match (&proto_red, &proto_blue) {
        (Some(r), Some(b)) => appearance_distance(r, b),
        _ => 0.0,
    };

    let mut all_cands: Vec<Vec<FrameCand<'_>>> = Vec::with_capacity(order.len());
    let mut all_states: Vec<Vec<(Option<usize>, Option<usize>)>> = Vec::with_capacity(order.len());
    for (ord_i, &fi) in order.iter().enumerate() {
        let forced = (ord_i == anchor_ord).then_some((anchor_red_tid, anchor_blue_tid));
        let cands = build_frame_candidates(
            &frames[fi],
            frame_embeds.get(fi).map(|v| v.as_slice()),
            w,
            h,
            calibrated,
            &static_ghost_tids,
            &ghost_cells,
            forced,
        );
        all_states.push(enumerate_states(cands.len()));
        all_cands.push(cands);
    }

    let anchor_cands = &all_cands[anchor_ord];
    let anchor_r_ci = anchor_cands
        .iter()
        .position(|c| c.track_id == anchor_red_tid);
    let anchor_b_ci = anchor_cands
        .iter()
        .position(|c| c.track_id == anchor_blue_tid);
    let anchor_state_idx = all_states[anchor_ord]
        .iter()
        .position(|&s| s == (anchor_r_ci, anchor_b_ci))
        .unwrap_or(0);
    let anchor_pts = frames[order[anchor_ord]].pts_ms;
    let anchor_red_pos = anchor_r_ci.map(|ci| {
        let c = &anchor_cands[ci];
        FighterPos {
            pts_ms: anchor_pts,
            track_id: c.track_id,
            cx: c.cx,
            cy: c.cy,
            h: c.h,
        }
    });
    let anchor_blue_pos = anchor_b_ci.map(|ci| {
        let c = &anchor_cands[ci];
        FighterPos {
            pts_ms: anchor_pts,
            track_id: c.track_id,
            cx: c.cx,
            cy: c.cy,
            h: c.h,
        }
    });

    let fwd_ords: Vec<usize> = (anchor_ord..order.len()).collect();
    let bwd_ords: Vec<usize> = (0..=anchor_ord).rev().collect();

    let fwd_res = run_viterbi_chain(
        &fwd_ords,
        &order,
        frames,
        &all_cands,
        &all_states,
        anchor_state_idx,
        anchor_red_pos,
        anchor_blue_pos,
        proto_red.as_ref(),
        proto_blue.as_ref(),
        proto_sep,
        w,
        calibrated,
    );
    let bwd_res = run_viterbi_chain(
        &bwd_ords,
        &order,
        frames,
        &all_cands,
        &all_states,
        anchor_state_idx,
        anchor_red_pos,
        anchor_blue_pos,
        proto_red.as_ref(),
        proto_blue.as_ref(),
        proto_sep,
        w,
        calibrated,
    );

    let mut chosen_states: Vec<(Option<usize>, Option<usize>)> = vec![(None, None); order.len()];
    for (ord_i, st) in bwd_res {
        chosen_states[ord_i] = st;
    }
    for (ord_i, st) in fwd_res {
        chosen_states[ord_i] = st;
    }

    // Clear all previous corner labels and apply canonical Viterbi assignments.
    for frame in frames.iter_mut() {
        for p in &mut frame.persons {
            p.corner = None;
        }
    }
    for (ord_i, &fi) in order.iter().enumerate() {
        let (r_opt, b_opt) = chosen_states[ord_i];
        if let Some(ci) = r_opt {
            let p_idx = all_cands[ord_i][ci].person_idx;
            frames[fi].persons[p_idx].corner = Some(Corner::Red);
        }
        if let Some(ci) = b_opt {
            let p_idx = all_cands[ord_i][ci].person_idx;
            frames[fi].persons[p_idx].corner = Some(Corner::Blue);
        }
    }

    suppress_single_frame_spikes(frames, &order);
    Vec::new()
}
