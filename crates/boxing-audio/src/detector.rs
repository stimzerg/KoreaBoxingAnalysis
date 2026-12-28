use crate::stft::{
    bin_to_freq, compute_stft, cosine_similarity, freq_to_bin, mel_band_energies, FFT_SIZE,
    HOP_SIZE,
};
use serde::{Deserialize, Serialize};

const MIN_BUZZER_HZ: f32 = 1800.0;
const MAX_BUZZER_HZ: f32 = 4500.0;
const SNR_THRESHOLD: f32 = 10.0;
const FINGERPRINT_COSINE_THRESHOLD: f32 = 0.85;
const MIN_DURATION_MS: u64 = 150;
const MAX_DURATION_MS: u64 = 2500;
const REFRACTORY_MS: u64 = 15_000;
const MAX_GAP_MS: u64 = 50;
const SIDEBAND_GUARD_BINS: usize = 2;
const SIDEBAND_WIDTH_BINS: usize = 10;
const MIN_NOISE_FLOOR: f32 = 1e-3;
const MIN_PEAK_MAG: f32 = 0.05;
const MIN_REL_PEAK_RATIO: f32 = 0.05;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuzzerCandidate {
    pub start_ms: u64,
    pub end_ms: u64,
    pub peak_freq_hz: f32,
    pub snr: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimerFingerprint {
    pub mel_template: Vec<f32>,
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

fn compute_sideband_snr(magnitudes: &[f32], bin_lo: usize, bin_hi: usize) -> (usize, f32, bool) {
    if magnitudes.is_empty() || bin_lo > bin_hi || bin_hi >= magnitudes.len() {
        return (0, 0.0, false);
    }

    let mut peak_bin = bin_lo;
    let mut peak_mag = magnitudes[bin_lo];
    for (bin, &mag) in magnitudes.iter().enumerate().take(bin_hi + 1).skip(bin_lo) {
        if mag > peak_mag {
            peak_mag = mag;
            peak_bin = bin;
        }
    }

    let prev_ok = peak_bin == 0 || peak_mag >= magnitudes[peak_bin - 1];
    let next_ok = peak_bin + 1 >= magnitudes.len() || peak_mag >= magnitudes[peak_bin + 1];
    let is_local_peak = prev_ok && next_ok;

    // Inspect both left and right sidebands (excluding +/-2 bins around peak)
    // without clamping to bin_lo so decaying leakage tails from <1.8 kHz music are rejected.
    let mut left_vals = Vec::with_capacity(SIDEBAND_WIDTH_BINS);
    if peak_bin > SIDEBAND_GUARD_BINS {
        let l_end = peak_bin - SIDEBAND_GUARD_BINS - 1;
        let l_start = l_end.saturating_sub(SIDEBAND_WIDTH_BINS - 1);
        left_vals.extend_from_slice(&magnitudes[l_start..=l_end]);
    }

    let mut right_vals = Vec::with_capacity(SIDEBAND_WIDTH_BINS);
    let r_start = peak_bin + SIDEBAND_GUARD_BINS + 1;
    if r_start < magnitudes.len() {
        let r_end = (r_start + SIDEBAND_WIDTH_BINS - 1).min(magnitudes.len() - 1);
        right_vals.extend_from_slice(&magnitudes[r_start..=r_end]);
    }

    let left_med = median(&mut left_vals);
    let right_med = median(&mut right_vals);
    let sideband_ref = left_med.max(right_med).max(MIN_NOISE_FLOOR);
    let snr = if peak_mag.is_finite() {
        peak_mag / sideband_ref
    } else {
        0.0
    };

    (peak_bin, snr, is_local_peak)
}

#[derive(Debug, Clone)]
struct ActiveRun {
    start_ms: u64,
    last_ms: u64,
    best_freq_hz: f32,
    best_snr: f32,
}

/// Detects round timer buzzers using STFT (N=1024, hop=256, Hann) narrowband
/// sideband SNR in `1800..=4500 Hz` or optional mel-band fingerprint matching.
pub fn detect_buzzers(
    pcm_16k: &[f32],
    sr: u32,
    fingerprint: Option<&TimerFingerprint>,
) -> Vec<BuzzerCandidate> {
    if sr == 0 || pcm_16k.len() < FFT_SIZE {
        return Vec::new();
    }

    let frames = compute_stft(pcm_16k, sr, FFT_SIZE, HOP_SIZE);
    if frames.is_empty() {
        return Vec::new();
    }

    let bin_lo = freq_to_bin(MIN_BUZZER_HZ, sr, FFT_SIZE);
    let bin_hi = freq_to_bin(MAX_BUZZER_HZ, sr, FFT_SIZE);
    let hop_ms = (HOP_SIZE as u64 * 1000 / sr as u64).max(1);
    let fp_template = fingerprint
        .map(|fp| fp.mel_template.as_slice())
        .filter(|t| !t.is_empty() && t.iter().any(|&v| v.abs() > f32::EPSILON));

    let mut runs: Vec<ActiveRun> = Vec::new();
    let mut current: Option<ActiveRun> = None;

    for frame in &frames {
        let (peak_bin, snr, is_local_peak) = compute_sideband_snr(&frame.magnitudes, bin_lo, bin_hi);
        let peak_freq_hz = bin_to_freq(peak_bin, sr, FFT_SIZE);
        let peak_mag = frame.magnitudes.get(peak_bin).copied().unwrap_or(0.0);
        let frame_max = frame
            .magnitudes
            .iter()
            .skip(1)
            .copied()
            .fold(0.0_f32, f32::max);
        let snr_hit = is_local_peak
            && snr >= SNR_THRESHOLD
            && peak_mag >= MIN_PEAK_MAG
            && peak_mag >= frame_max * MIN_REL_PEAK_RATIO;

        let fp_hit = if let Some(template) = fp_template {
            let energy: f32 = frame.magnitudes.iter().map(|m| m * m).sum::<f32>().sqrt();
            if energy > MIN_NOISE_FLOOR {
                let mel = mel_band_energies(&frame.magnitudes, sr, FFT_SIZE, template.len());
                cosine_similarity(&mel, template) >= FINGERPRINT_COSINE_THRESHOLD
            } else {
                false
            }
        } else {
            false
        };

        if snr_hit || fp_hit {
            if let Some(ref mut run) = current {
                if frame.time_ms.saturating_sub(run.last_ms) <= MAX_GAP_MS {
                    run.last_ms = frame.time_ms;
                    if snr > run.best_snr {
                        run.best_snr = snr;
                        run.best_freq_hz = peak_freq_hz;
                    }
                    continue;
                }
                runs.push(run.clone());
            }
            current = Some(ActiveRun {
                start_ms: frame.time_ms,
                last_ms: frame.time_ms,
                best_freq_hz: peak_freq_hz,
                best_snr: snr,
            });
        } else if let Some(run) = current.take() {
            if frame.time_ms.saturating_sub(run.last_ms) <= MAX_GAP_MS {
                current = Some(run);
            } else {
                runs.push(run);
            }
        }
    }
    if let Some(run) = current {
        runs.push(run);
    }

    let raw_candidates: Vec<BuzzerCandidate> = runs
        .into_iter()
        .filter_map(|run| {
            let end_ms = run.last_ms.saturating_add(hop_ms);
            let dur_ms = end_ms.saturating_sub(run.start_ms);
            if (MIN_DURATION_MS..=MAX_DURATION_MS).contains(&dur_ms) {
                Some(BuzzerCandidate {
                    start_ms: run.start_ms,
                    end_ms,
                    peak_freq_hz: run.best_freq_hz,
                    snr: run.best_snr,
                })
            } else {
                None
            }
        })
        .collect();

    // Refractory window deduplication (15_000 ms), preserving highest SNR peak.
    let mut merged: Vec<BuzzerCandidate> = Vec::new();
    for cand in raw_candidates {
        if let Some(last) = merged.last_mut() {
            if cand.start_ms.saturating_sub(last.start_ms) < REFRACTORY_MS {
                if cand.snr > last.snr {
                    *last = cand;
                }
                continue;
            }
        }
        merged.push(cand);
    }

    merged
}
