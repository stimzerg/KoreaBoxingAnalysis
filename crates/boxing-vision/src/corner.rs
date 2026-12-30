use std::collections::{HashMap, HashSet};

use boxing_domain::{Corner, Point2D, PoseFrame, RingCalibration, RoundSegment};

use crate::filter::ankle_midpoint;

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
