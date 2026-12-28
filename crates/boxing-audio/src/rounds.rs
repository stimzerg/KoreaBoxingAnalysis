use crate::detector::BuzzerCandidate;
use boxing_domain::RoundSegment;

const PRE_WINDOW_SECS: usize = 5;
const POST_DELAY_SECS: usize = 2;
const POST_END_SECS: usize = 10;
const MIN_TRAILING_PARTIAL_MS: u64 = 5_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Transition {
    Start,
    End,
    Ignore,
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
    (count > 0).then(|| sum / count as f32)
}

fn adaptive_motion_threshold(motion_energy_1hz: &[f32]) -> Option<f32> {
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

    Some(low_ref + 0.45 * (high_ref - low_ref))
}

fn snr_to_confidence(snr: f32) -> f32 {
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

fn classify_candidate(
    cand: &BuzzerCandidate,
    motion: &[f32],
    threshold: f32,
    has_open_round: bool,
) -> Transition {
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
                Transition::End
            } else if pre_val < threshold && post_val >= threshold {
                Transition::Start
            } else {
                // High -> high (warning beep) or low -> low (idle noise).
                Transition::Ignore
            }
        }
        (Some(pre_val), None) if has_open_round && pre_val >= threshold => Transition::End,
        (None, Some(post_val)) if post_val >= threshold => Transition::Start,
        _ => Transition::Ignore,
    }
}

/// Validates buzzer candidates against 1Hz motion energy (rejecting warning beeps
/// where high sparring energy continues past the beep) and pairs round transitions.
/// Emits a partial `1라운드` (`start_ms = 0, is_partial = true`) when the first valid
/// transition is a round-END preceded by active motion.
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

    let Some(threshold) = adaptive_motion_threshold(motion_energy_1hz) else {
        // Motion is empty or flat: fall back to alternating start/end pairs.
        let mut rounds = Vec::new();
        for &[start, end] in ordered.as_chunks::<2>().0 {
            if end.start_ms > start.start_ms {
                let num = rounds.len() as u32 + 1;
                let conf = snr_to_confidence(0.5 * (start.snr + end.snr));
                rounds.push(make_round(num, start.start_ms, end.start_ms, false, conf));
            }
        }
        return rounds;
    };

    let mut rounds: Vec<RoundSegment> = Vec::new();
    let mut open_start: Option<&BuzzerCandidate> = None;

    for cand in ordered {
        match classify_candidate(cand, motion_energy_1hz, threshold, open_start.is_some()) {
            Transition::Ignore => {}
            Transition::Start => {
                if open_start.is_none() {
                    open_start = Some(cand);
                }
            }
            Transition::End => {
                if let Some(start) = open_start.take() {
                    if cand.start_ms > start.start_ms {
                        let num = rounds.len() as u32 + 1;
                        let conf = snr_to_confidence(0.5 * (start.snr + cand.snr));
                        rounds.push(make_round(num, start.start_ms, cand.start_ms, false, conf));
                    }
                } else if rounds.is_empty() && cand.start_ms > 0 {
                    rounds.push(make_round(
                        1,
                        0,
                        cand.start_ms,
                        true,
                        snr_to_confidence(cand.snr),
                    ));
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

    rounds
}
