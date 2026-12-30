use std::collections::BTreeMap;

use boxing_domain::PunchType;
use serde_json::json;

const W_OFF_NEAR_EXCHANGE: f32 = 0.30;
const W_OFF_DIVERSITY: f32 = 0.20;
const W_OFF_ACTIVITY: f32 = 0.20;
const W_OFF_SPEED_RECOIL: f32 = 0.15;
const W_OFF_RING_CONTROL: f32 = 0.15;

const W_DEF_GUARD_KEEP: f32 = 0.30;
const W_DEF_EVASION: f32 = 0.25;
const W_DEF_NON_EXPOSURE: f32 = 0.25;
const W_DEF_NON_CORNER: f32 = 0.20;

const W_TOTAL_OFFENSE: f32 = 0.5;
const W_TOTAL_DEFENSE: f32 = 0.5;

const PUNCH_TYPE_COUNT: f32 = 5.0;
const ACTIVITY_REF_PPM: f32 = 30.0;
const SPEED_REF_MPS: f32 = 8.0;
const SPEED_REF_BODY_HEIGHT_PS: f32 = 4.5;
const RECOIL_FAST_MS: f32 = 150.0;
const RECOIL_SLOW_MS: f32 = 550.0;

#[derive(Debug, Clone, Copy)]
pub struct ScoreInputs<'a> {
    pub has_data: bool,
    pub guard_eval_frames: u32,
    pub exposure_eval_frames: u32,
    pub near_exchange_rate: f32,
    pub punch_total: u32,
    pub punch_breakdown: &'a BTreeMap<PunchType, u32>,
    pub punches_per_min: f32,
    pub wrist_speed_avg: f32,
    pub speed_is_calibrated: bool,
    pub recoil_avg_ms: f32,
    pub center_control_pct: f32,
    pub guard_keep_pct: f32,
    pub slip_weave_count: u32,
    pub opp_punch_total: u32,
    pub exposure_pct: f32,
    pub corner_trapped_pct: f32,
}

#[derive(Debug, Clone)]
pub struct ScoreResult {
    pub offense_score: f32,
    pub defense_score: f32,
    pub total_score: f32,
    pub score_breakdown: serde_json::Value,
}

fn clamp_pct(v: f32) -> f32 {
    if v.is_finite() {
        let clamped = v.clamp(0.0, 100.0);
        if clamped == 0.0 {
            0.0
        } else {
            clamped
        }
    } else {
        0.0
    }
}

fn diversity_entropy_pct(punch_total: u32, breakdown: &BTreeMap<PunchType, u32>) -> f32 {
    if punch_total == 0 {
        return 0.0;
    }
    let total = punch_total as f32;
    let entropy = breakdown
        .values()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f32 / total;
            -p * p.ln()
        })
        .sum::<f32>();
    clamp_pct(entropy / PUNCH_TYPE_COUNT.ln() * 100.0)
}

/// Computes offense, defense, and total scores in `[0, 100]` using fixed weights,
/// returning a transparent `score_breakdown` JSON payload with all sub-scores and weights.
/// Returns `defense_score = 0.0` when `has_data` is false or `guard_eval_frames == 0`.
pub fn compute_scores(input: &ScoreInputs<'_>) -> ScoreResult {
    let near_exchange_norm = clamp_pct(input.near_exchange_rate);
    let diversity_entropy = diversity_entropy_pct(input.punch_total, input.punch_breakdown);
    let activity_rate_norm = clamp_pct(input.punches_per_min / ACTIVITY_REF_PPM * 100.0);

    let speed_ref = if input.speed_is_calibrated {
        SPEED_REF_MPS
    } else {
        SPEED_REF_BODY_HEIGHT_PS
    };
    let speed_norm = clamp_pct(input.wrist_speed_avg / speed_ref * 100.0);
    let recoil_norm = if input.punch_total == 0 {
        0.0
    } else {
        clamp_pct((RECOIL_SLOW_MS - input.recoil_avg_ms) / (RECOIL_SLOW_MS - RECOIL_FAST_MS) * 100.0)
    };
    let speed_recoil_norm = clamp_pct(0.5 * speed_norm + 0.5 * recoil_norm);
    let ring_control_norm = clamp_pct(input.center_control_pct);

    let offense_score = if input.has_data {
        clamp_pct(
            W_OFF_NEAR_EXCHANGE * near_exchange_norm
                + W_OFF_DIVERSITY * diversity_entropy
                + W_OFF_ACTIVITY * activity_rate_norm
                + W_OFF_SPEED_RECOIL * speed_recoil_norm
                + W_OFF_RING_CONTROL * ring_control_norm,
        )
    } else {
        0.0
    };

    let guard_keep_pct = clamp_pct(input.guard_keep_pct);
    let evasion_norm = if input.opp_punch_total == 0 {
        if input.slip_weave_count > 0 {
            100.0
        } else {
            0.0
        }
    } else {
        clamp_pct(input.slip_weave_count as f32 / input.opp_punch_total as f32 * 100.0)
    };
    // When no opponent threats occurred (exposure_eval_frames == 0), exposure_pct stays 0.0.
    let exposure_pct = if input.exposure_eval_frames > 0 {
        clamp_pct(input.exposure_pct)
    } else {
        0.0
    };
    let corner_trapped_pct = clamp_pct(input.corner_trapped_pct);

    let defense_available = input.has_data && input.guard_eval_frames > 0;
    let defense_score = if defense_available {
        clamp_pct(
            W_DEF_GUARD_KEEP * guard_keep_pct
                + W_DEF_EVASION * evasion_norm
                + W_DEF_NON_EXPOSURE * (100.0 - exposure_pct)
                + W_DEF_NON_CORNER * (100.0 - corner_trapped_pct),
        )
    } else {
        0.0
    };

    let total_score = clamp_pct(W_TOTAL_OFFENSE * offense_score + W_TOTAL_DEFENSE * defense_score);

    let score_breakdown = json!({
        "has_data": input.has_data,
        "offense": {
            "near_exchange_norm": near_exchange_norm,
            "diversity_entropy": diversity_entropy,
            "activity_rate_norm": activity_rate_norm,
            "speed_recoil_norm": speed_recoil_norm,
            "ring_control_norm": ring_control_norm,
            "speed_norm": speed_norm,
            "recoil_norm": recoil_norm,
            "weights": {
                "near_exchange_norm": W_OFF_NEAR_EXCHANGE,
                "diversity_entropy": W_OFF_DIVERSITY,
                "activity_rate_norm": W_OFF_ACTIVITY,
                "speed_recoil_norm": W_OFF_SPEED_RECOIL,
                "ring_control_norm": W_OFF_RING_CONTROL,
            },
            "score": offense_score,
        },
        "defense": {
            "guard_keep_pct": guard_keep_pct,
            "evasion_norm": evasion_norm,
            "exposure_pct": exposure_pct,
            "corner_trapped_pct": corner_trapped_pct,
            "guard_eval_frames": input.guard_eval_frames,
            "exposure_eval_frames": input.exposure_eval_frames,
            "weights": {
                "guard_keep_pct": W_DEF_GUARD_KEEP,
                "evasion_norm": W_DEF_EVASION,
                "non_exposure": W_DEF_NON_EXPOSURE,
                "non_corner_trapped": W_DEF_NON_CORNER,
            },
            "score": defense_score,
        },
        "total_weights": {
            "offense": W_TOTAL_OFFENSE,
            "defense": W_TOTAL_DEFENSE,
        },
        "total_score": total_score,
    });

    ScoreResult {
        offense_score,
        defense_score,
        total_score,
        score_breakdown,
    }
}
