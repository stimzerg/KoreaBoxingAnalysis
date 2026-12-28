use boxing_domain::{Corner, DetectedPerson, Keypoint, PoseFrame};
use serde::{Deserialize, Serialize};

const MIN_CONF: f32 = 0.25;
const NOSE: usize = 0;
const LEFT_SHOULDER: usize = 5;
const RIGHT_SHOULDER: usize = 6;
const LEFT_ANKLE: usize = 15;
const RIGHT_ANKLE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Stance {
    Orthodox,
    Southpaw,
    Unknown,
}

pub(crate) fn is_valid_kpt(k: &Keypoint) -> bool {
    k.x.is_finite() && k.y.is_finite() && k.conf.is_finite() && k.conf >= MIN_CONF
}

/// Uses `smooth_kpts` when populated, otherwise falls back to raw `kpts`.
pub(crate) fn effective_kpts(person: &DetectedPerson) -> &[Keypoint; 17] {
    if person
        .smooth_kpts
        .iter()
        .any(|k| k.conf.is_finite() && k.conf > 0.0 && k.x.is_finite() && k.y.is_finite())
    {
        &person.smooth_kpts
    } else {
        &person.kpts
    }
}

fn person_center_x(person: &DetectedPerson) -> Option<f32> {
    let kpts = effective_kpts(person);
    if is_valid_kpt(&kpts[LEFT_SHOULDER]) && is_valid_kpt(&kpts[RIGHT_SHOULDER]) {
        return Some((kpts[LEFT_SHOULDER].x + kpts[RIGHT_SHOULDER].x) * 0.5);
    }
    if person.bbox[0].is_finite() && person.bbox[2].is_finite() && person.bbox[2] > person.bbox[0] {
        return Some((person.bbox[0] + person.bbox[2]) * 0.5);
    }
    None
}

/// Estimates orthodox (left lead) vs southpaw (right lead) stance from lead ankle
/// and shoulder positions relative to the facing direction toward the opponent.
pub fn estimate_stance(frames: &[PoseFrame], corner: Corner) -> Stance {
    let opp = match corner {
        Corner::Red => Corner::Blue,
        Corner::Blue => Corner::Red,
    };

    let mut ortho_votes = 0.0f32;
    let mut south_votes = 0.0f32;

    for frame in frames {
        let Some(me) = frame.persons.iter().find(|p| p.corner == Some(corner)) else {
            continue;
        };
        let kpts = effective_kpts(me);
        let opp_cx = frame
            .persons
            .iter()
            .find(|p| p.corner == Some(opp))
            .and_then(person_center_x);

        let dir_x = match (person_center_x(me), opp_cx) {
            (Some(mx), Some(ox)) if (ox - mx).abs() > 1e-3 => (ox - mx).signum(),
            _ => {
                if is_valid_kpt(&kpts[NOSE])
                    && is_valid_kpt(&kpts[LEFT_SHOULDER])
                    && is_valid_kpt(&kpts[RIGHT_SHOULDER])
                {
                    let smx = (kpts[LEFT_SHOULDER].x + kpts[RIGHT_SHOULDER].x) * 0.5;
                    let dx = kpts[NOSE].x - smx;
                    if dx.abs() > 1e-3 {
                        dx.signum()
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
            }
        };

        if is_valid_kpt(&kpts[LEFT_ANKLE]) && is_valid_kpt(&kpts[RIGHT_ANKLE]) {
            let lead = (kpts[LEFT_ANKLE].x - kpts[RIGHT_ANKLE].x) * dir_x;
            if lead.abs() > 1e-3 {
                if lead > 0.0 {
                    ortho_votes += 1.0;
                } else {
                    south_votes += 1.0;
                }
            }
        }

        if is_valid_kpt(&kpts[LEFT_SHOULDER]) && is_valid_kpt(&kpts[RIGHT_SHOULDER]) {
            let lead = (kpts[LEFT_SHOULDER].x - kpts[RIGHT_SHOULDER].x) * dir_x;
            if lead.abs() > 1e-3 {
                if lead > 0.0 {
                    ortho_votes += 0.5;
                } else {
                    south_votes += 0.5;
                }
            }
        }
    }

    let total = ortho_votes + south_votes;
    if total <= 0.0 {
        return Stance::Unknown;
    }
    if ortho_votes / total >= 0.55 {
        Stance::Orthodox
    } else if south_votes / total >= 0.55 {
        Stance::Southpaw
    } else {
        Stance::Unknown
    }
}
