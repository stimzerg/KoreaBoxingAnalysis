use boxing_domain::{DetectedPerson, Keypoint, Point2D};

const ANKLE_CONF_THRESH: f32 = 0.30;
const LEFT_ANKLE_IDX: usize = 15;
const RIGHT_ANKLE_IDX: usize = 16;

fn is_valid_kpt(k: &Keypoint, min_conf: f32) -> bool {
    k.x.is_finite() && k.y.is_finite() && k.conf.is_finite() && k.conf >= min_conf
}

fn is_valid_bbox(bbox: [f32; 4]) -> bool {
    bbox.iter().all(|v| v.is_finite()) && bbox[2] > bbox[0] && bbox[3] > bbox[1]
}

/// Returns the floor-contact anchor point for a detected person.
/// Prefers the midpoint of COCO ankle keypoints (15, 16) and falls back to the
/// bottom-center of a valid bounding box when ankles are occluded.
pub fn ankle_midpoint(p: &DetectedPerson) -> Option<(f32, f32)> {
    if p.bbox.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let left = &p.kpts[LEFT_ANKLE_IDX];
    let right = &p.kpts[RIGHT_ANKLE_IDX];
    let left_ok = is_valid_kpt(left, ANKLE_CONF_THRESH);
    let right_ok = is_valid_kpt(right, ANKLE_CONF_THRESH);

    if left_ok && right_ok {
        return Some(((left.x + right.x) * 0.5, (left.y + right.y) * 0.5));
    }

    if is_valid_bbox(p.bbox) {
        return Some(((p.bbox[0] + p.bbox[2]) * 0.5, p.bbox[3]));
    }

    None
}

/// Ray-casting point-in-polygon check for a 4-vertex ring canvas quad.
/// Returns `false` for non-finite coordinates or polygons.
pub fn point_in_polygon(pt: (f32, f32), poly: &[Point2D; 4]) -> bool {
    let (px, py) = pt;
    if !px.is_finite() || !py.is_finite() {
        return false;
    }
    if poly.iter().any(|v| !v.x.is_finite() || !v.y.is_finite()) {
        return false;
    }

    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let xi = poly[i].x;
        let yi = poly[i].y;
        let xj = poly[j].x;
        let yj = poly[j].y;

        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Keeps only persons whose ankle midpoint (or bbox bottom fallback) lies inside
/// the calibrated inner-ring canvas polygon.
pub fn filter_inside_ring(
    persons: Vec<DetectedPerson>,
    poly: &[Point2D; 4],
) -> Vec<DetectedPerson> {
    persons
        .into_iter()
        .filter(|p| ankle_midpoint(p).is_some_and(|pt| point_in_polygon(pt, poly)))
        .collect()
}
