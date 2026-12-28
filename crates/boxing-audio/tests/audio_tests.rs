use boxing_audio::{detect_buzzers, segment_rounds, BuzzerCandidate, TimerFingerprint};
use std::f64::consts::PI;

fn synthesize_signal(sr: u32, duration_s: usize, buzzer_starts_s: &[usize]) -> Vec<f32> {
    let total_samples = sr as usize * duration_s;
    let mut pcm = vec![0.0_f32; total_samples];
    let buzzer_len = (sr as f64 * 0.8) as usize;

    for (i, sample) in pcm.iter_mut().enumerate() {
        let t = i as f64 / sr as f64;
        // Background music below 1.8 kHz: 120 Hz + 800 Hz + 1400 Hz
        *sample = (0.25 * (2.0 * PI * 120.0 * t).sin()
            + 0.20 * (2.0 * PI * 800.0 * t).sin()
            + 0.15 * (2.0 * PI * 1400.0 * t).sin()) as f32;
    }

    for &start_s in buzzer_starts_s {
        let start_idx = start_s * sr as usize;
        for offset in 0..buzzer_len {
            let idx = start_idx + offset;
            if idx >= total_samples {
                break;
            }
            let t = idx as f64 / sr as f64;
            pcm[idx] += (0.45 * (2.0 * PI * 2250.0 * t).sin()) as f32;
        }
    }

    pcm
}

#[test]
fn buzzer_detector_catches_2250hz_ignores_1khz_music() {
    let sr = 16_000_u32;
    let expected_s = [160_usize, 190, 370];
    let pcm = synthesize_signal(sr, 385, &expected_s);

    let candidates = detect_buzzers(&pcm, sr, None);
    assert_eq!(
        candidates.len(),
        3,
        "expected exactly 3 buzzers, got: {candidates:?}"
    );

    for (cand, &exp_s) in candidates.iter().zip(expected_s.iter()) {
        let exp_ms = (exp_s * 1000) as i64;
        let diff_ms = (cand.start_ms as i64 - exp_ms).abs();
        assert!(
            diff_ms <= 200,
            "expected buzzer near {exp_ms}ms, got {}ms (diff={diff_ms}ms)",
            cand.start_ms
        );
        assert!(
            (cand.peak_freq_hz - 2250.0).abs() <= 50.0,
            "expected peak near 2250Hz, got {}Hz",
            cand.peak_freq_hz
        );
        assert!(cand.snr >= 10.0, "expected SNR >= 10.0, got {}", cand.snr);
    }
}

#[test]
fn buzzer_detector_applies_refractory_window_and_fingerprint() {
    let sr = 16_000_u32;
    // Two buzzers only 6 seconds apart -> should merge into 1 within 15s refractory window.
    let pcm_close = synthesize_signal(sr, 20, &[2, 8]);
    let deduped = detect_buzzers(&pcm_close, sr, None);
    assert_eq!(deduped.len(), 1, "expected refractory merge: {deduped:?}");

    // Verify fingerprint matching handles TimerFingerprint without false positives on music.
    let music_only = synthesize_signal(sr, 10, &[]);
    let fp = TimerFingerprint {
        mel_template: vec![0.0; 32],
    };
    let music_hits = detect_buzzers(&music_only, sr, Some(&fp));
    assert!(music_hits.is_empty(), "expected no music hits: {music_hits:?}");

    // Broadband tone burst (flat-ish across 1800..2600 Hz so narrowband SNR < 10)
    // should still be detected when matched by its mel-band TimerFingerprint.
    let mut broadband = vec![0.0_f32; sr as usize * 5];
    let burst_start = sr as usize * 2;
    let burst_len = (sr as f32 * 0.5) as usize;
    for offset in 0..burst_len {
        let i = burst_start + offset;
        let t = i as f64 / sr as f64;
        let mut s = 0.0_f64;
        for f in (1800..=2600).step_by(40) {
            s += (2.0 * std::f64::consts::PI * f as f64 * t).sin();
        }
        broadband[i] = (s / 21.0 * 0.4) as f32;
    }
    assert!(
        detect_buzzers(&broadband, sr, None).is_empty(),
        "broadband burst should not pass narrowband SNR threshold alone"
    );
    let mid_frames = boxing_audio::stft::compute_stft(
        &broadband[burst_start..burst_start + burst_len],
        sr,
        boxing_audio::stft::FFT_SIZE,
        boxing_audio::stft::HOP_SIZE,
    );
    let template = boxing_audio::stft::mel_band_energies(
        &mid_frames[mid_frames.len() / 2].magnitudes,
        sr,
        boxing_audio::stft::FFT_SIZE,
        32,
    );
    let fp_hits = detect_buzzers(
        &broadband,
        sr,
        Some(&TimerFingerprint {
            mel_template: template,
        }),
    );
    assert_eq!(fp_hits.len(), 1, "expected fingerprint match: {fp_hits:?}");
    assert!((fp_hits[0].start_ms as i64 - 2000).abs() <= 200);
}

#[test]
fn buzzer_detector_catches_quiet_2250_and_3359hz_under_loud_bass() {
    let sr = 16_000_u32;
    let duration_s = 40_usize;
    let mut pcm = vec![0.0_f32; sr as usize * duration_s];
    for (i, sample) in pcm.iter_mut().enumerate() {
        let t = i as f64 / sr as f64;
        *sample = (0.8 * (2.0 * PI * 100.0 * t).sin()) as f32;
    }

    let buzzer_len = (sr as f64 * 0.8) as usize;
    let events = [(5_usize, 2250.0_f64), (30_usize, 3359.0_f64)];
    for &(start_s, freq_hz) in &events {
        let start_idx = start_s * sr as usize;
        for offset in 0..buzzer_len {
            let idx = start_idx + offset;
            let t = idx as f64 / sr as f64;
            // Amplitude 0.02 is 2.5% of the 0.8 bass amplitude (-32 dB relative to bass).
            pcm[idx] += (0.02 * (2.0 * PI * freq_hz * t).sin()) as f32;
        }
    }

    let hits = detect_buzzers(&pcm, sr, None);
    assert_eq!(hits.len(), 2, "expected 2 quiet buzzers, got: {hits:?}");

    for (hit, &(exp_s, exp_hz)) in hits.iter().zip(events.iter()) {
        assert!(
            (hit.start_ms as i64 - (exp_s * 1000) as i64).abs() <= 200,
            "expected hit near {exp_s}s, got {}ms",
            hit.start_ms
        );
        assert!(
            (hit.peak_freq_hz - exp_hz as f32).abs() <= 50.0,
            "expected peak near {exp_hz}Hz, got {}Hz",
            hit.peak_freq_hz
        );
    }
}

#[test]
fn segment_rounds_supports_partial_r1_and_rejects_warning_beep() {
    let candidates = vec![
        BuzzerCandidate {
            start_ms: 130_000,
            end_ms: 130_800,
            peak_freq_hz: 2250.0,
            snr: 25.0,
        },
        BuzzerCandidate {
            start_ms: 160_000,
            end_ms: 160_800,
            peak_freq_hz: 2250.0,
            snr: 30.0,
        },
        BuzzerCandidate {
            start_ms: 190_000,
            end_ms: 190_800,
            peak_freq_hz: 2250.0,
            snr: 28.0,
        },
        BuzzerCandidate {
            start_ms: 370_000,
            end_ms: 370_800,
            peak_freq_hz: 2250.0,
            snr: 29.0,
        },
    ];

    let duration_s = 385_usize;
    let mut motion = vec![0.10_f32; duration_s];
    // R1 partial sparring: 0..160s
    for m in &mut motion[0..160] {
        *m = 0.85;
    }
    // Rest: 160..190s (0.10)
    // R2 sparring: 190..370s
    for m in &mut motion[190..370] {
        *m = 0.80;
    }
    // Rest/tail: 370..385s (0.10)

    let rounds = segment_rounds(&candidates, &motion, (duration_s as u64) * 1000);
    assert_eq!(rounds.len(), 2, "expected 2 rounds, got: {rounds:?}");

    assert_eq!(rounds[0].round_number, 1);
    assert_eq!(rounds[0].label, "1라운드");
    assert_eq!(rounds[0].start_ms, 0);
    assert_eq!(rounds[0].end_ms, 160_000);
    assert!(rounds[0].is_partial);

    assert_eq!(rounds[1].round_number, 2);
    assert_eq!(rounds[1].label, "2라운드");
    assert_eq!(rounds[1].start_ms, 190_000);
    assert_eq!(rounds[1].end_ms, 370_000);
    assert!(!rounds[1].is_partial);
}

#[test]
fn segment_rounds_handles_partial_r1_with_midround_nonharmonic_spike() {
    let candidates = vec![
        BuzzerCandidate {
            start_ms: 160_080,
            end_ms: 161_790,
            peak_freq_hz: 2250.0,
            snr: 52.0,
        },
        BuzzerCandidate {
            start_ms: 190_480,
            end_ms: 191_360,
            peak_freq_hz: 2250.0,
            snr: 57.0,
        },
        BuzzerCandidate {
            start_ms: 280_580,
            end_ms: 281_020,
            peak_freq_hz: 3125.0,
            snr: 19.0,
        },
        BuzzerCandidate {
            start_ms: 370_540,
            end_ms: 372_000,
            peak_freq_hz: 2250.0,
            snr: 77.0,
        },
    ];
    let duration_ms = 383_900_u64;

    // Noisy low-contrast motion mimicking inverted post-round walking at 370s.
    let mut noisy_motion = vec![0.025_f32; 384];
    for (s, m) in noisy_motion.iter_mut().enumerate() {
        *m += if s % 2 == 0 { 0.002 } else { -0.002 };
    }
    for m in &mut noisy_motion[155..160] {
        *m = 0.045;
    }
    for m in &mut noisy_motion[162..170] {
        *m = 0.029;
    }
    for m in &mut noisy_motion[192..200] {
        *m = 0.036;
    }
    for m in &mut noisy_motion[365..370] {
        *m = 0.024;
    }
    for m in &mut noisy_motion[372..380] {
        *m = 0.040;
    }

    for (label, motion) in [("empty", &[][..]), ("noisy", &noisy_motion[..])] {
        let rounds = segment_rounds(&candidates, motion, duration_ms);
        assert_eq!(rounds.len(), 2, "{label}: expected 2 rounds, got {rounds:?}");

        assert_eq!(rounds[0].round_number, 1, "{label}");
        assert_eq!(rounds[0].label, "1라운드", "{label}");
        assert_eq!(rounds[0].start_ms, 0, "{label}");
        assert_eq!(rounds[0].end_ms, 160_080, "{label}");
        assert!(rounds[0].is_partial, "{label}");

        assert_eq!(rounds[1].round_number, 2, "{label}");
        assert_eq!(rounds[1].label, "2라운드", "{label}");
        assert_eq!(rounds[1].start_ms, 190_480, "{label}");
        assert_eq!(rounds[1].end_ms, 370_540, "{label}");
        assert!(!rounds[1].is_partial, "{label}");
    }
}

#[test]
fn segment_rounds_preserves_3_2_harmonic_end_buzzer_and_two_full_rounds() {
    let candidates = vec![
        BuzzerCandidate {
            start_ms: 28_240,
            end_ms: 29_100,
            peak_freq_hz: 2250.0,
            snr: 56.0,
        },
        BuzzerCandidate {
            start_ms: 208_180,
            end_ms: 209_200,
            peak_freq_hz: 2250.0,
            snr: 69.0,
        },
        BuzzerCandidate {
            start_ms: 238_690,
            end_ms: 239_600,
            peak_freq_hz: 2250.0,
            snr: 42.0,
        },
        BuzzerCandidate {
            start_ms: 418_740,
            end_ms: 419_900,
            peak_freq_hz: 3359.4,
            snr: 70.0,
        },
    ];
    let duration_ms = 427_820_u64;

    let mut noisy_motion = vec![0.028_f32; 428];
    for (s, m) in noisy_motion.iter_mut().enumerate() {
        *m += if s % 3 == 0 { 0.004 } else { -0.002 };
    }
    for m in &mut noisy_motion[413..418] {
        *m = 0.024;
    }
    for m in &mut noisy_motion[420..428] {
        *m = 0.044;
    }

    for (label, motion) in [("empty", &[][..]), ("noisy", &noisy_motion[..])] {
        let rounds = segment_rounds(&candidates, motion, duration_ms);
        assert_eq!(rounds.len(), 2, "{label}: expected 2 rounds, got {rounds:?}");

        assert_eq!(rounds[0].round_number, 1, "{label}");
        assert_eq!(rounds[0].label, "1라운드", "{label}");
        assert_eq!(rounds[0].start_ms, 28_240, "{label}");
        assert_eq!(rounds[0].end_ms, 208_180, "{label}");
        assert!(!rounds[0].is_partial, "{label}");

        assert_eq!(rounds[1].round_number, 2, "{label}");
        assert_eq!(rounds[1].label, "2라운드", "{label}");
        assert_eq!(rounds[1].start_ms, 238_690, "{label}");
        assert_eq!(rounds[1].end_ms, 418_740, "{label}");
        assert!(!rounds[1].is_partial, "{label}");
    }
}

#[test]
fn single_end_buzzer_near_eof_preserves_partial_r1() {
    let candidates = vec![BuzzerCandidate {
        start_ms: 160_000,
        end_ms: 161_200,
        peak_freq_hz: 2250.0,
        snr: 50.0,
    }];

    let rounds = segment_rounds(&candidates, &[], 162_000);
    assert_eq!(rounds.len(), 1, "expected PARTIAL_R1, got: {rounds:?}");
    assert_eq!(rounds[0].round_number, 1);
    assert_eq!(rounds[0].label, "1라운드");
    assert_eq!(rounds[0].start_ms, 0);
    assert_eq!(rounds[0].end_ms, 160_000);
    assert!(rounds[0].is_partial);
}

#[test]
fn nan_snr_yields_finite_default_confidence() {
    let candidates = vec![BuzzerCandidate {
        start_ms: 160_000,
        end_ms: 161_200,
        peak_freq_hz: 2250.0,
        snr: f32::NAN,
    }];

    let rounds = segment_rounds(&candidates, &[], 162_000);
    assert_eq!(rounds.len(), 1, "expected PARTIAL_R1, got: {rounds:?}");
    assert!(rounds[0].confidence.is_finite());
    assert_eq!(rounds[0].confidence, 0.5);
}
