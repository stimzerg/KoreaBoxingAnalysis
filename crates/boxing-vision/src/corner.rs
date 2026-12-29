use std::collections::HashMap;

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

fn assign_window_by_corner_post(
    frames: &[PoseFrame],
    frame_order: &[usize],
    w_start: u64,
    w_end: u64,
    calib: &RingCalibration,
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
    if frames.is_empty() {
        return Vec::new();
    }

    let mut order: Vec<usize> = (0..frames.len()).collect();
    order.sort_by_key(|&i| frames[i].pts_ms);

    let (windows, first_is_partial) = collect_assignment_windows(rounds);
    let mut window_results: Vec<(u64, u64, HashMap<u32, Corner>)> = Vec::new();

    for (w_start, w_end) in windows {
        if let Some((obs_ms, map)) =
            assign_window_by_corner_post(frames, &order, w_start, w_end, calib)
        {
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
        if let Some((obs_ms, map)) =
            assign_window_by_corner_post(frames, &order, span_start, span_end, calib)
        {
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

    suspected_swaps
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
