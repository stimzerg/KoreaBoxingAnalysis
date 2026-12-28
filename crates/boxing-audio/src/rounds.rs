use crate::detector::{same_harmonic_family, BuzzerCandidate};
use boxing_domain::RoundSegment;

const PRE_WINDOW_SECS: usize = 5;
const POST_DELAY_SECS: usize = 2;
const POST_END_SECS: usize = 10;
const MIN_TRAILING_PARTIAL_MS: u64 = 5_000;

const DOMINANT_MIN_CANDIDATES: usize = 3;
const DOMINANT_MIN_MAX_SNR: f32 = 30.0;
const OUTLIER_SNR_RATIO: f32 = 0.45;
const WEAK_SPIKE_SNR_RATIO: f32 = 0.55;
const WEAK_SPIKE_MAX_DUR_MS: u64 = 350;
const WEAK_SPIKE_ACTION_PENALTY: f32 = -6.0;
const SINGLE_FAMILY_STD_ROUND_BONUS: f32 = 2.0;
const FAMILY_IGNORE_HIGH_SNR_PENALTY: f32 = -5.0;
const FAMILY_HIGH_SNR_RATIO: f32 = 0.50;

const PARTIAL_R1_MIN_MS: u64 = 15_000;
const PARTIAL_R1_MAX_MS: u64 = 210_000;
const MIN_ROUND_MS: u64 = 5_000;
const MAX_ROUND_MS: u64 = 300_000;
const MIN_REST_MS: u64 = 15_000;

const MOTION_CONFIRM_BONUS: f32 = 4.5;
const MOTION_CONTRADICT_PENALTY: f32 = -3.0;
const TRAILING_OPEN_PENALTY: f32 = -1.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MotionHint {
    None,
    HighToLow,
    LowToHigh,
    HighToHigh,
    LowToLow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Before any non-ignored buzzer; allows first buzzer to be either `Start` or `PARTIAL_R1` `End`.
    BeforeFirst,
    InRound(usize),
    InRest(usize),
}

#[derive(Debug, Clone, Copy)]
struct DpEntry {
    score: f32,
    prev_state: Option<State>,
    action: Action,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Init,
    Ignore,
    StartRound,
    EndRound,
    EndPartialR1,
}

struct DpSolution {
    rounds: Vec<RoundSegment>,
    selection_score: f32,
}

fn median(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

fn mean_slice(values: &[f32]) -> Option<f32> {
    let mut sum = 0.0_f32;
    let mut count = 0_usize;
    for &v in values {
        if v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    (count > 0).then_some(sum / count as f32)
}

fn adaptive_motion_stats(motion_energy_1hz: &[f32]) -> Option<(f32, f32)> {
    let mut sorted: Vec<f32> = motion_energy_1hz
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if sorted.len() < 2 {
        return None;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));

    // Low percentile skips isolated fade-in frames while still capturing short rest periods.
    let low_idx = sorted.len() / 100;
    let high_idx = (sorted.len() * 95 / 100).min(sorted.len() - 1);
    let low_ref = sorted[low_idx];
    let high_ref = sorted[high_idx];

    if high_ref <= 1e-4 || high_ref <= low_ref * 1.5 {
        return None;
    }

    let threshold = low_ref + 0.45 * (high_ref - low_ref);
    let weight = ((high_ref / low_ref.max(1e-4) - 1.5) / 2.0).clamp(0.0, 1.0);
    Some((threshold, weight))
}

fn median_finite_snr(candidates: &[&BuzzerCandidate]) -> f32 {
    let mut snrs: Vec<f32> = candidates
        .iter()
        .map(|c| c.snr)
        .filter(|v| v.is_finite())
        .collect();
    if snrs.is_empty() {
        return 0.0;
    }
    median(&mut snrs)
}

/// Partitions candidates into harmonic families greedily by largest member count
/// (tie-broken by total finite SNR) so `{f, 1.5f, 2f}` stay grouped together.
fn partition_harmonic_families<'a>(ordered: &[&'a BuzzerCandidate]) -> Vec<Vec<&'a BuzzerCandidate>> {
    let mut assigned = vec![false; ordered.len()];
    let mut families = Vec::new();

    loop {
        let mut best_mask: Option<Vec<bool>> = None;
        let mut best_count = 0_usize;
        let mut best_total_snr = f32::NEG_INFINITY;

        for (i, anchor) in ordered.iter().enumerate() {
            if assigned[i] {
                continue;
            }
            let mut mask = vec![false; ordered.len()];
            let mut count = 0_usize;
            let mut total_snr = 0.0_f32;
            for (j, cand) in ordered.iter().enumerate() {
                if !assigned[j] && same_harmonic_family(anchor.peak_freq_hz, cand.peak_freq_hz) {
                    mask[j] = true;
                    count += 1;
                    if cand.snr.is_finite() {
                        total_snr += cand.snr;
                    }
                }
            }
            if count > best_count || (count == best_count && total_snr > best_total_snr) {
                best_count = count;
                best_total_snr = total_snr;
                best_mask = Some(mask);
            }
        }

        let Some(mask) = best_mask else {
            break;
        };
        let mut family = Vec::with_capacity(best_count);
        for (idx, &in_fam) in mask.iter().enumerate() {
            if in_fam {
                assigned[idx] = true;
                family.push(ordered[idx]);
            }
        }
        if !family.is_empty() {
            families.push(family);
        }
    }

    families
}

/// Drops weak out-of-family spikes while preserving harmonic timer overtones
/// (for example `3359.4 Hz / 2250.0 Hz = 1.493`, within 3% of `3/2`).
fn filter_nonharmonic_outliers<'a>(ordered: &[&'a BuzzerCandidate]) -> Vec<&'a BuzzerCandidate> {
    let max_snr = ordered
        .iter()
        .map(|c| c.snr)
        .filter(|v| v.is_finite())
        .fold(0.0_f32, f32::max);
    if ordered.len() < DOMINANT_MIN_CANDIDATES || max_snr < DOMINANT_MIN_MAX_SNR {
        return ordered.to_vec();
    }

    let mut best_family: Vec<bool> = vec![false; ordered.len()];
    let mut best_count = 0_usize;
    let mut best_total_snr = f32::NEG_INFINITY;

    for anchor in ordered {
        let mut mask = vec![false; ordered.len()];
        let mut count = 0_usize;
        let mut total_snr = 0.0_f32;
        for (idx, cand) in ordered.iter().enumerate() {
            if same_harmonic_family(anchor.peak_freq_hz, cand.peak_freq_hz) {
                mask[idx] = true;
                count += 1;
                if cand.snr.is_finite() {
                    total_snr += cand.snr;
                }
            }
        }
        if count > best_count || (count == best_count && total_snr > best_total_snr) {
            best_count = count;
            best_total_snr = total_snr;
            best_family = mask;
        }
    }

    let mut dom_snrs: Vec<f32> = ordered
        .iter()
        .enumerate()
        .filter_map(|(idx, c)| (best_family[idx] && c.snr.is_finite()).then_some(c.snr))
        .collect();
    if dom_snrs.is_empty() {
        return ordered.to_vec();
    }
    let dom_med_snr = median(&mut dom_snrs);
    let min_allowed_snr = OUTLIER_SNR_RATIO * dom_med_snr;

    ordered
        .iter()
        .enumerate()
        .filter_map(|(idx, &cand)| {
            if best_family[idx] || (cand.snr.is_finite() && cand.snr >= min_allowed_snr) {
                Some(cand)
            } else {
                None
            }
        })
        .collect()
}

fn snr_to_confidence(snr: f32) -> f32 {
    if !snr.is_finite() {
        return 0.5;
    }
    ((snr - 5.0) / 25.0).clamp(0.5, 0.99)
}

fn make_round(
    round_number: u32,
    start_ms: u64,
    end_ms: u64,
    is_partial: bool,
    confidence: f32,
) -> RoundSegment {
    RoundSegment {
        id: format!("round-{round_number}"),
        round_number,
        label: format!("{round_number}라운드"),
        start_ms,
        end_ms,
        is_partial,
        detect_source: "audio".to_string(),
        confidence,
        corner_swapped: false,
    }
}

fn motion_hint_for_candidate(cand: &BuzzerCandidate, motion: &[f32], threshold: f32) -> MotionHint {
    let t_sec = (cand.start_ms / 1000) as usize;
    let pre_start = t_sec.saturating_sub(PRE_WINDOW_SECS);
    let pre_end = t_sec.min(motion.len());
    let pre = mean_slice(&motion[pre_start..pre_end]);

    let post_start = (t_sec + POST_DELAY_SECS).min(motion.len());
    let post_end = (t_sec + POST_END_SECS).min(motion.len());
    let post = mean_slice(&motion[post_start..post_end]).or_else(|| {
        let fallback_start = (t_sec + 1).min(motion.len());
        mean_slice(&motion[fallback_start..motion.len()])
    });

    match (pre, post) {
        (Some(pre_val), Some(post_val)) => {
            if pre_val >= threshold && post_val < threshold {
                MotionHint::HighToLow
            } else if pre_val < threshold && post_val >= threshold {
                MotionHint::LowToHigh
            } else if pre_val >= threshold && post_val >= threshold {
                MotionHint::HighToHigh
            } else {
                MotionHint::LowToLow
            }
        }
        (Some(pre_val), None) => {
            if pre_val >= threshold {
                MotionHint::HighToLow
            } else {
                MotionHint::LowToLow
            }
        }
        (None, Some(post_val)) => {
            if post_val >= threshold {
                MotionHint::LowToHigh
            } else {
                MotionHint::LowToLow
            }
        }
        (None, None) => MotionHint::None,
    }
}

fn motion_score(hint: MotionHint, weight: f32, action: Action) -> f32 {
    if weight <= 0.0 {
        return 0.0;
    }
    match (hint, action) {
        (MotionHint::HighToLow, Action::EndRound | Action::EndPartialR1) => {
            MOTION_CONFIRM_BONUS * weight
        }
        (MotionHint::HighToLow, Action::StartRound) => MOTION_CONTRADICT_PENALTY * weight,
        (MotionHint::LowToHigh, Action::StartRound) => MOTION_CONFIRM_BONUS * weight,
        (MotionHint::LowToHigh, Action::EndRound | Action::EndPartialR1) => {
            MOTION_CONTRADICT_PENALTY * weight
        }
        (MotionHint::HighToHigh, Action::Ignore) => MOTION_CONFIRM_BONUS * weight,
        (MotionHint::HighToHigh, Action::StartRound | Action::EndRound | Action::EndPartialR1) => {
            MOTION_CONTRADICT_PENALTY * weight
        }
        _ => 0.0,
    }
}

fn should_penalize_short_rounds(candidates: &[&BuzzerCandidate]) -> bool {
    if candidates.len() < 3 {
        return false;
    }
    if candidates.len() >= 4 {
        let mut gaps: Vec<f32> = candidates
            .windows(2)
            .map(|w| w[1].start_ms.saturating_sub(w[0].start_ms) as f32)
            .collect();
        if median(&mut gaps) < 45_000.0 {
            return true;
        }
    }
    for i in 0..candidates.len() {
        for j in (i + 1)..candidates.len() {
            let dt = candidates[j].start_ms.saturating_sub(candidates[i].start_ms);
            if (105_000..=195_000).contains(&dt) {
                return true;
            }
        }
    }
    false
}

fn round_duration_score(dt_ms: u64, penalize_short_rounds: bool) -> Option<f32> {
    if !(MIN_ROUND_MS..=MAX_ROUND_MS).contains(&dt_ms) {
        return None;
    }
    let score = if (105_000..=195_000).contains(&dt_ms) {
        let near_120 = dt_ms.abs_diff(120_000) <= 10_000;
        let near_180 = dt_ms.abs_diff(180_000) <= 10_000;
        if near_120 || near_180 {
            10.0
        } else {
            8.0
        }
    } else if (45_000..105_000).contains(&dt_ms) || (195_001..=260_000).contains(&dt_ms) {
        3.0
    } else if (5_000..45_000).contains(&dt_ms) {
        if penalize_short_rounds {
            // Penalize circuit-timer intervals (e.g. 30s) when competing against
            // multi-buzzer circuit timers or standard sparring rounds.
            -8.0
        } else {
            0.5
        }
    } else {
        // 260..=300s remains admissible only with strong evidence, without bonus.
        0.0
    };
    Some(score)
}

fn rest_duration_score(dt_ms: u64) -> Option<f32> {
    if dt_ms < MIN_REST_MS {
        return None;
    }
    let score = if (20_000..=70_000).contains(&dt_ms) {
        let near_30 = dt_ms.abs_diff(30_000) <= 6_000;
        let near_60 = dt_ms.abs_diff(60_000) <= 6_000;
        if near_30 || near_60 {
            7.0
        } else {
            5.0
        }
    } else if (15_000..20_000).contains(&dt_ms) || (70_001..=95_000).contains(&dt_ms) {
        1.5
    } else {
        -4.0
    };
    Some(score)
}

fn ignore_penalty(snr: f32, max_snr: f32) -> f32 {
    let norm = if max_snr > 0.0 && snr.is_finite() {
        (snr / max_snr).clamp(0.0, 1.0)
    } else {
        0.0
    };
    -1.0 - norm * 1.5
}

fn weak_spike_penalty(cand: &BuzzerCandidate, count: usize, med_snr: f32) -> f32 {
    if count < DOMINANT_MIN_CANDIDATES || med_snr <= 0.0 || !cand.snr.is_finite() {
        return 0.0;
    }
    let dur_ms = cand.end_ms.saturating_sub(cand.start_ms);
    if cand.snr < WEAK_SPIKE_SNR_RATIO * med_snr && dur_ms < WEAK_SPIKE_MAX_DUR_MS {
        WEAK_SPIKE_ACTION_PENALTY
    } else {
        0.0
    }
}

fn state_index(state: State, n: usize) -> usize {
    match state {
        State::BeforeFirst => 0,
        State::InRound(idx) => 1 + idx,
        State::InRest(idx) => 1 + n + idx,
    }
}

fn index_to_state(idx: usize, n: usize) -> State {
    if idx == 0 {
        State::BeforeFirst
    } else if idx <= n {
        State::InRound(idx - 1)
    } else {
        State::InRest(idx - 1 - n)
    }
}

fn update_best(layer: &mut [Option<DpEntry>], n: usize, next: State, candidate: DpEntry) {
    let slot = &mut layer[state_index(next, n)];
    if slot.is_none_or(|cur| candidate.score > cur.score) {
        *slot = Some(candidate);
    }
}

fn solve_rounds_dp(
    subset: &[&BuzzerCandidate],
    motion_energy_1hz: &[f32],
    motion_stats: Option<(f32, f32)>,
    duration_ms: u64,
    is_single_family: bool,
    penalize_short_rounds: bool,
) -> Option<DpSolution> {
    let n = subset.len();
    if n == 0 {
        return None;
    }

    let max_snr = subset
        .iter()
        .map(|c| c.snr)
        .filter(|v| v.is_finite())
        .fold(0.0_f32, f32::max);
    let med_snr = median_finite_snr(subset);

    let (motion_hints, motion_weight): (Vec<MotionHint>, f32) =
        if let Some((threshold, weight)) = motion_stats {
            let hints = subset
                .iter()
                .map(|c| motion_hint_for_candidate(c, motion_energy_1hz, threshold))
                .collect();
            (hints, weight)
        } else {
            (vec![MotionHint::None; n], 0.0)
        };

    let num_states = 1 + 2 * n;
    let mut layers: Vec<Vec<Option<DpEntry>>> = Vec::with_capacity(n + 1);
    let mut init_layer = vec![None; num_states];
    init_layer[state_index(State::BeforeFirst, n)] = Some(DpEntry {
        score: 0.0,
        prev_state: None,
        action: Action::Init,
    });
    layers.push(init_layer);

    for (i, cand) in subset.iter().enumerate() {
        let hint = motion_hints[i];
        let ign_score = ignore_penalty(cand.snr, max_snr)
            + motion_score(hint, motion_weight, Action::Ignore);
        let spike_pen = weak_spike_penalty(cand, n, med_snr);
        let mut next_layer = vec![None; num_states];

        for (s_idx, entry_opt) in layers[i].iter().enumerate() {
            let Some(entry) = *entry_opt else {
                continue;
            };
            let state = index_to_state(s_idx, n);

            // Option 1: Ignore candidate `i`.
            update_best(
                &mut next_layer,
                n,
                state,
                DpEntry {
                    score: entry.score + ign_score,
                    prev_state: Some(state),
                    action: Action::Ignore,
                },
            );

            match state {
                State::BeforeFirst => {
                    // Option 2a: First non-ignored buzzer opens round 1 normally.
                    update_best(
                        &mut next_layer,
                        n,
                        State::InRound(i),
                        DpEntry {
                            score: entry.score
                                + spike_pen
                                + motion_score(hint, motion_weight, Action::StartRound),
                            prev_state: Some(state),
                            action: Action::StartRound,
                        },
                    );
                    // Option 2b: First non-ignored buzzer ends a partial round 1 starting at 0.
                    if (PARTIAL_R1_MIN_MS..=PARTIAL_R1_MAX_MS).contains(&cand.start_ms) {
                        update_best(
                            &mut next_layer,
                            n,
                            State::InRest(i),
                            DpEntry {
                                score: entry.score
                                    + spike_pen
                                    + motion_score(hint, motion_weight, Action::EndPartialR1),
                                prev_state: Some(state),
                                action: Action::EndPartialR1,
                            },
                        );
                    }
                }
                State::InRound(start_idx) => {
                    let dt = cand.start_ms.saturating_sub(subset[start_idx].start_ms);
                    if let Some(cadence) = round_duration_score(dt, penalize_short_rounds) {
                        update_best(
                            &mut next_layer,
                            n,
                            State::InRest(i),
                            DpEntry {
                                score: entry.score
                                    + cadence
                                    + spike_pen
                                    + motion_score(hint, motion_weight, Action::EndRound),
                                prev_state: Some(state),
                                action: Action::EndRound,
                            },
                        );
                    }
                }
                State::InRest(end_idx) => {
                    let dt = cand.start_ms.saturating_sub(subset[end_idx].start_ms);
                    if let Some(cadence) = rest_duration_score(dt) {
                        update_best(
                            &mut next_layer,
                            n,
                            State::InRound(i),
                            DpEntry {
                                score: entry.score
                                    + cadence
                                    + spike_pen
                                    + motion_score(hint, motion_weight, Action::StartRound),
                                prev_state: Some(state),
                                action: Action::StartRound,
                            },
                        );
                    }
                }
            }
        }

        layers.push(next_layer);
    }

    let final_layer = &layers[n];
    let mut best_final: Option<(State, f32)> = None;
    for (s_idx, entry_opt) in final_layer.iter().enumerate() {
        let Some(entry) = *entry_opt else {
            continue;
        };
        let state = index_to_state(s_idx, n);
        let terminal_penalty = match state {
            State::InRound(start_idx) => {
                if duration_ms > subset[start_idx].start_ms.saturating_add(MIN_TRAILING_PARTIAL_MS) {
                    TRAILING_OPEN_PENALTY
                } else {
                    // Never let an un-emittable trailing open round beat a valid terminal state.
                    continue;
                }
            }
            _ => 0.0,
        };
        let total = entry.score + terminal_penalty;
        if best_final.is_none_or(|(_, cur)| total > cur) {
            best_final = Some((state, total));
        }
    }

    let (mut cur_state, dp_score) = best_final?;

    let mut actions = vec![Action::Ignore; n];
    for i in (1..=n).rev() {
        let entry = layers[i][state_index(cur_state, n)].expect("dp predecessor exists");
        actions[i - 1] = entry.action;
        if let Some(prev) = entry.prev_state {
            cur_state = prev;
        }
    }

    let mut rounds: Vec<RoundSegment> = Vec::new();
    let mut open_start: Option<&BuzzerCandidate> = None;
    let mut ignored_high_snr = 0_usize;

    for (cand, &action) in subset.iter().zip(actions.iter()) {
        match action {
            Action::Init => {}
            Action::Ignore => {
                if med_snr > 0.0
                    && cand.snr.is_finite()
                    && cand.snr >= FAMILY_HIGH_SNR_RATIO * med_snr
                {
                    ignored_high_snr += 1;
                }
            }
            Action::StartRound => {
                open_start = Some(cand);
            }
            Action::EndPartialR1 => {
                if cand.start_ms > 0 {
                    rounds.push(make_round(
                        1,
                        0,
                        cand.start_ms,
                        true,
                        snr_to_confidence(cand.snr),
                    ));
                }
                open_start = None;
            }
            Action::EndRound => {
                if let Some(start) = open_start.take() {
                    if cand.start_ms > start.start_ms {
                        let num = rounds.len() as u32 + 1;
                        let conf = snr_to_confidence(0.5 * (start.snr + cand.snr));
                        rounds.push(make_round(num, start.start_ms, cand.start_ms, false, conf));
                    }
                }
            }
        }
    }

    if let Some(start) = open_start {
        if duration_ms > start.start_ms.saturating_add(MIN_TRAILING_PARTIAL_MS) {
            let num = rounds.len() as u32 + 1;
            rounds.push(make_round(
                num,
                start.start_ms,
                duration_ms,
                true,
                snr_to_confidence(start.snr),
            ));
        }
    }

    let standard_rounds = rounds
        .iter()
        .filter(|r| !r.is_partial && (105_000..=195_000).contains(&r.end_ms.saturating_sub(r.start_ms)))
        .count();
    let consistency_bonus = if is_single_family {
        SINGLE_FAMILY_STD_ROUND_BONUS * standard_rounds as f32
    } else {
        0.0
    };
    let ignore_excess_pen = FAMILY_IGNORE_HIGH_SNR_PENALTY * ignored_high_snr as f32;

    Some(DpSolution {
        rounds,
        selection_score: dp_score + consistency_bonus + ignore_excess_pen,
    })
}

/// Segments sparring rounds by running the cadence + contrast-weighted motion DP
/// independently per harmonic buzzer family (plus the combined outlier-filtered set
/// as a fallback for heterogeneous-bell gyms).
///
/// Works cleanly both when 1Hz motion energy is available (including noisy low-contrast
/// gym footage) and when motion energy is empty/flat.
pub fn segment_rounds(
    candidates: &[BuzzerCandidate],
    motion_energy_1hz: &[f32],
    duration_ms: u64,
) -> Vec<RoundSegment> {
    if candidates.is_empty() {
        return Vec::new();
    }

    let mut ordered: Vec<&BuzzerCandidate> = candidates
        .iter()
        .filter(|c| c.start_ms <= duration_ms)
        .collect();
    ordered.sort_by_key(|c| c.start_ms);
    if ordered.is_empty() {
        return Vec::new();
    }

    let motion_stats = adaptive_motion_stats(motion_energy_1hz);
    let families = partition_harmonic_families(&ordered);
    let penalize_short_rounds = should_penalize_short_rounds(&ordered);
    let mut best: Option<DpSolution> = None;

    for family in &families {
        if let Some(sol) = solve_rounds_dp(
            family,
            motion_energy_1hz,
            motion_stats,
            duration_ms,
            true,
            penalize_short_rounds,
        ) {
            if best
                .as_ref()
                .is_none_or(|cur| sol.selection_score > cur.selection_score)
            {
                best = Some(sol);
            }
        }
    }

    if families.len() > 1 {
        let filtered = filter_nonharmonic_outliers(&ordered);
        if let Some(sol) = solve_rounds_dp(
            &filtered,
            motion_energy_1hz,
            motion_stats,
            duration_ms,
            false,
            penalize_short_rounds,
        ) {
            if best
                .as_ref()
                .is_none_or(|cur| sol.selection_score > cur.selection_score)
            {
                best = Some(sol);
            }
        }
    }

    best.map(|sol| sol.rounds).unwrap_or_default()
}
