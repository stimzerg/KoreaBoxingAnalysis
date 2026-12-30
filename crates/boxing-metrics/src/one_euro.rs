use std::collections::BTreeMap;

use boxing_domain::{Corner, Keypoint, PoseFrame};

/// Adaptive low-pass filter (Casiez et al., 2012) that suppresses jitter during
/// slow motion while tracking rapid accelerations such as punches with low lag.
#[derive(Debug, Clone)]
pub struct OneEuroFilter {
    pub min_cutoff: f32,
    pub beta: f32,
    pub d_cutoff: f32,
    prev_x: Option<f32>,
    prev_dx: f32,
    prev_t_s: Option<f64>,
}

impl Default for OneEuroFilter {
    fn default() -> Self {
        Self::new(1.2, 0.05, 1.0)
    }
}

impl OneEuroFilter {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            prev_x: None,
            prev_dx: 0.0,
            prev_t_s: None,
        }
    }

    pub fn reset(&mut self) {
        self.prev_x = None;
        self.prev_dx = 0.0;
        self.prev_t_s = None;
    }

    pub fn filter(&mut self, value: f32, timestamp_s: f64) -> f32 {
        if !value.is_finite() {
            return self.prev_x.unwrap_or(value);
        }
        let (Some(prev_x), Some(prev_t)) = (self.prev_x, self.prev_t_s) else {
            self.prev_x = Some(value);
            self.prev_dx = 0.0;
            self.prev_t_s = Some(timestamp_s);
            return value;
        };

        let dt = (timestamp_s - prev_t) as f32;
        if !dt.is_finite() || dt <= 0.0 {
            return prev_x;
        }
        if dt > 0.6 {
            self.prev_x = Some(value);
            self.prev_dx = 0.0;
            self.prev_t_s = Some(timestamp_s);
            return value;
        }

        let a_d = smoothing_factor(dt, self.d_cutoff);
        let dx = (value - prev_x) / dt;
        let dx_hat = a_d * dx + (1.0 - a_d) * self.prev_dx;

        let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
        let a = smoothing_factor(dt, cutoff);
        let x_hat = a * value + (1.0 - a) * prev_x;

        self.prev_x = Some(x_hat);
        self.prev_dx = dx_hat;
        self.prev_t_s = Some(timestamp_s);
        x_hat
    }
}

fn smoothing_factor(dt: f32, cutoff: f32) -> f32 {
    let r = 2.0 * std::f32::consts::PI * cutoff.max(1e-4) * dt;
    r / (r + 1.0)
}

fn filter_key(corner: Option<Corner>, track_id: u32) -> (u8, u32) {
    match corner {
        Some(Corner::Red) => (0, 0),
        Some(Corner::Blue) => (0, 1),
        None => (1, track_id),
    }
}

/// Applies the One-Euro filter across `frames` in chronological order, writing
/// smoothed coordinates into `person.smooth_kpts` while leaving `person.kpts` intact.
pub fn smooth_pose_frames(frames: &mut [PoseFrame]) {
    let mut order: Vec<usize> = (0..frames.len()).collect();
    order.sort_by_key(|&idx| (frames[idx].pts_ms, frames[idx].frame_idx, idx));

    let mut bank: BTreeMap<(u8, u32), [(OneEuroFilter, OneEuroFilter); 17]> = BTreeMap::new();

    for idx in order {
        let frame = &mut frames[idx];
        let t_s = frame.pts_ms as f64 / 1000.0;

        for person in &mut frame.persons {
            let key = filter_key(person.corner, person.track_id);
            let pair_filters = bank
                .entry(key)
                .or_insert_with(|| std::array::from_fn(|_| (OneEuroFilter::default(), OneEuroFilter::default())));

            for (k, raw) in person.kpts.iter().enumerate() {
                if raw.conf.is_finite() && raw.conf >= 0.20 && raw.x.is_finite() && raw.y.is_finite() {
                    let sx = pair_filters[k].0.filter(raw.x, t_s);
                    let sy = pair_filters[k].1.filter(raw.y, t_s);
                    person.smooth_kpts[k] = Keypoint {
                        x: sx,
                        y: sy,
                        conf: raw.conf,
                    };
                } else {
                    person.smooth_kpts[k] = *raw;
                }
            }
        }
    }
}
