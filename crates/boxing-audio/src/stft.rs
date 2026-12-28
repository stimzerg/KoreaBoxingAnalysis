use rustfft::num_complex::Complex;
use rustfft::FftPlanner;
use std::f32::consts::PI;

pub const FFT_SIZE: usize = 1024;
pub const HOP_SIZE: usize = 256;

#[derive(Debug, Clone)]
pub struct StftFrame {
    pub time_ms: u64,
    pub magnitudes: Vec<f32>,
}

pub fn hann_window(n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    let denom = n as f32;
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / denom).cos()))
        .collect()
}

pub fn freq_to_bin(freq_hz: f32, sr: u32, fft_size: usize) -> usize {
    if sr == 0 || fft_size == 0 {
        return 0;
    }
    let max_bin = fft_size / 2;
    ((freq_hz * fft_size as f32 / sr as f32).round() as usize).min(max_bin)
}

pub fn bin_to_freq(bin: usize, sr: u32, fft_size: usize) -> f32 {
    if fft_size == 0 {
        return 0.0;
    }
    bin as f32 * sr as f32 / fft_size as f32
}

/// Streams STFT frames over `pcm`, reusing a single FFT scratch buffer and
/// magnitude slice to keep peak memory O(`fft_size`) regardless of audio length.
pub fn for_each_stft_frame<F>(
    pcm: &[f32],
    sr: u32,
    fft_size: usize,
    hop_size: usize,
    mut on_frame: F,
) where
    F: FnMut(u64, &[f32]),
{
    if sr == 0 || fft_size < 2 || hop_size == 0 || pcm.len() < fft_size {
        return;
    }

    let window = hann_window(fft_size);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let mut buffer = vec![Complex::new(0.0_f32, 0.0_f32); fft_size];
    let half_bins = fft_size / 2 + 1;
    let mut magnitudes = vec![0.0_f32; half_bins];

    let mut pos = 0_usize;
    while pos + fft_size <= pcm.len() {
        for i in 0..fft_size {
            let sample = pcm[pos + i];
            let clean = if sample.is_finite() { sample } else { 0.0 };
            buffer[i] = Complex::new(clean * window[i], 0.0);
        }
        fft.process(&mut buffer);

        for (mag, c) in magnitudes.iter_mut().zip(buffer[..half_bins].iter()) {
            *mag = c.norm();
        }
        let center_sample = (pos + fft_size / 2) as u64;
        let time_ms = center_sample * 1000 / sr as u64;
        on_frame(time_ms, &magnitudes);

        pos += hop_size;
    }
}

pub fn compute_stft(pcm: &[f32], sr: u32, fft_size: usize, hop_size: usize) -> Vec<StftFrame> {
    if sr == 0 || fft_size < 2 || hop_size == 0 || pcm.len() < fft_size {
        return Vec::new();
    }

    let frame_count = (pcm.len() - fft_size) / hop_size + 1;
    let mut frames = Vec::with_capacity(frame_count);
    for_each_stft_frame(pcm, sr, fft_size, hop_size, |time_ms, magnitudes| {
        frames.push(StftFrame {
            time_ms,
            magnitudes: magnitudes.to_vec(),
        });
    });
    frames
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}

/// Computes triangular mel-band energies for a single STFT magnitude frame.
pub fn mel_band_energies(
    magnitudes: &[f32],
    sr: u32,
    fft_size: usize,
    num_bands: usize,
) -> Vec<f32> {
    if magnitudes.is_empty() || sr == 0 || fft_size == 0 || num_bands == 0 {
        return Vec::new();
    }

    let nyquist = sr as f32 * 0.5;
    let mel_min = hz_to_mel(0.0);
    let mel_max = hz_to_mel(nyquist);
    let step = (mel_max - mel_min) / (num_bands + 1) as f32;

    let points: Vec<usize> = (0..=(num_bands + 1))
        .map(|i| {
            let hz = mel_to_hz(mel_min + i as f32 * step);
            freq_to_bin(hz, sr, fft_size).min(magnitudes.len() - 1)
        })
        .collect();

    let mut energies = vec![0.0_f32; num_bands];
    for band in 0..num_bands {
        let left = points[band];
        let center = points[band + 1];
        let right = points[band + 2];

        let mut sum = 0.0_f32;
        if center > left {
            let denom = (center - left) as f32;
            for (k, &mag) in magnitudes.iter().enumerate().take(center).skip(left) {
                let w = (k - left) as f32 / denom;
                sum += mag * w;
            }
        }
        if right > center {
            let denom = (right - center) as f32;
            for (k, &mag) in magnitudes.iter().enumerate().take(right + 1).skip(center) {
                let w = (right - k) as f32 / denom;
                sum += mag * w;
            }
        } else if center == left && center == right {
            sum += magnitudes[center];
        }
        energies[band] = sum;
    }

    energies
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= f32::EPSILON || !denom.is_finite() {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}
