use std::collections::BTreeMap;

use boxing_domain::{Corner, RoundMetrics};

pub const FATIGUE_DROP_WARN_PCT: f32 = -15.0;

/// Percentage change of a later round's average wrist speed relative to Round 1.
/// A 20% speed drop yields `-20.0`.
pub fn fatigue_delta_pct(baseline_speed: f32, round_speed: f32) -> Option<f32> {
    if !baseline_speed.is_finite() || !round_speed.is_finite() || baseline_speed <= 1e-6 {
        return None;
    }
    Some((round_speed - baseline_speed) / baseline_speed * 100.0)
}

/// Populates `fatigue_delta_pct` across rounds for each corner, using each
/// corner's earliest round (lowest round number) as the Round 1 baseline.
pub fn compute_fatigue_deltas(
    round_metrics: &mut [RoundMetrics],
    round_order: &BTreeMap<String, u32>,
) {
    for corner in [Corner::Red, Corner::Blue] {
        let mut indices: Vec<usize> = round_metrics
            .iter()
            .enumerate()
            .filter_map(|(idx, rm)| (rm.corner == corner).then_some(idx))
            .collect();
        indices.sort_by_key(|&idx| {
            (
                round_order
                    .get(&round_metrics[idx].round_id)
                    .copied()
                    .unwrap_or(u32::MAX),
                round_metrics[idx].round_id.clone(),
            )
        });

        let Some(&baseline_idx) = indices.first() else {
            continue;
        };
        round_metrics[baseline_idx].fatigue_delta_pct = None;
        let baseline_speed = round_metrics[baseline_idx].wrist_speed_avg_mps;

        for &idx in indices.iter().skip(1) {
            let speed = round_metrics[idx].wrist_speed_avg_mps;
            round_metrics[idx].fatigue_delta_pct = fatigue_delta_pct(baseline_speed, speed);
        }
    }
}
