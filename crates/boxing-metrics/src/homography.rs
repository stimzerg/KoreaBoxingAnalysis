use boxing_domain::{Point2D, RingCalibration};

use crate::{MetricsError, Result};

pub const DEFAULT_RING_WIDTH_M: f32 = 5.5;
pub const DEFAULT_RING_HEIGHT_M: f32 = 5.5;

const EPS: f64 = 1e-12;

/// 3x3 projective homography mapping image coordinates to ring-floor meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Homography([[f64; 3]; 3]);

impl Homography {
    /// Builds a homography mapping 4 ordered ring corners (CW or CCW) onto
    /// `(0, 0), (width_m, 0), (width_m, height_m), (0, height_m)`.
    ///
    /// Uses Hartley coordinate normalization and Gaussian elimination with
    /// partial pivoting, rejecting degenerate, collinear, or self-intersecting quads.
    pub fn from_ring_corners(
        corners: &[Point2D; 4],
        width_m: f32,
        height_m: f32,
    ) -> Result<Self> {
        if !width_m.is_finite() || !height_m.is_finite() || width_m <= 0.0 || height_m <= 0.0 {
            return Err(MetricsError::InvalidHomography(
                "ring dimensions must be finite and positive".to_string(),
            ));
        }
        if corners.iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
            return Err(MetricsError::InvalidHomography(
                "ring corners must be finite".to_string(),
            ));
        }

        let src: [(f64, f64); 4] = [
            (f64::from(corners[0].x), f64::from(corners[0].y)),
            (f64::from(corners[1].x), f64::from(corners[1].y)),
            (f64::from(corners[2].x), f64::from(corners[2].y)),
            (f64::from(corners[3].x), f64::from(corners[3].y)),
        ];
        validate_convex_quad(&src)?;

        let w = f64::from(width_m);
        let h = f64::from(height_m);
        let dst: [(f64, f64); 4] = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)];

        let src_norm = normalize_points(&src)?;
        let dst_norm = normalize_points(&dst)?;

        let mut a = [[0.0f64; 8]; 8];
        let mut b = [0.0f64; 8];
        for i in 0..4 {
            let (x, y) = src_norm.pts[i];
            let (u, v) = dst_norm.pts[i];

            let r0 = i * 2;
            a[r0] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y];
            b[r0] = u;

            let r1 = r0 + 1;
            a[r1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y];
            b[r1] = v;
        }

        let sol = solve_8x8(a, b)?;
        let h_norm = [
            [sol[0], sol[1], sol[2]],
            [sol[3], sol[4], sol[5]],
            [sol[6], sol[7], 1.0],
        ];

        let mut mat = mat3_mul(&mat3_mul(&dst_norm.transform_inv, &h_norm), &src_norm.transform);
        if mat[2][2].abs() > EPS {
            let inv = 1.0 / mat[2][2];
            for row in &mut mat {
                for cell in row.iter_mut() {
                    *cell *= inv;
                }
            }
        }
        if mat.iter().flatten().any(|v| !v.is_finite()) {
            return Err(MetricsError::InvalidHomography(
                "resulting homography contains non-finite entries".to_string(),
            ));
        }

        Ok(Self(mat))
    }

    pub fn from_calibration(calib: &RingCalibration) -> Result<Self> {
        Self::from_ring_corners(&calib.corners, calib.width_m, calib.height_m)
    }

    pub fn matrix(&self) -> &[[f64; 3]; 3] {
        &self.0
    }

    pub fn project(&self, pt: Point2D) -> Option<Point2D> {
        if !pt.x.is_finite() || !pt.y.is_finite() {
            return None;
        }
        let x = f64::from(pt.x);
        let y = f64::from(pt.y);
        let m = &self.0;
        let w = m[2][0] * x + m[2][1] * y + m[2][2];
        if !w.is_finite() || w.abs() < EPS {
            return None;
        }
        let u = (m[0][0] * x + m[0][1] * y + m[0][2]) / w;
        let v = (m[1][0] * x + m[1][1] * y + m[1][2]) / w;
        if !u.is_finite() || !v.is_finite() {
            return None;
        }
        Some(Point2D {
            x: u as f32,
            y: v as f32,
        })
    }
}

struct NormalizedPoints {
    pts: [(f64, f64); 4],
    transform: [[f64; 3]; 3],
    transform_inv: [[f64; 3]; 3],
}

fn validate_convex_quad(pts: &[(f64, f64); 4]) -> Result<()> {
    let min_x = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let max_x = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    let min_y = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let max_y = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    let span = (max_x - min_x).max(max_y - min_y);
    if span < 1e-6 {
        return Err(MetricsError::InvalidHomography(
            "corners span near-zero area".to_string(),
        ));
    }

    let area_eps = span * span * 1e-6;
    let mut sign = 0.0f64;
    for i in 0..4 {
        let a = pts[i];
        let b = pts[(i + 1) % 4];
        let c = pts[(i + 2) % 4];
        let cross = (b.0 - a.0) * (c.1 - b.1) - (b.1 - a.1) * (c.0 - b.0);
        if cross.abs() <= area_eps {
            return Err(MetricsError::InvalidHomography(
                "corners are collinear or duplicated".to_string(),
            ));
        }
        if sign == 0.0 {
            sign = cross.signum();
        } else if cross.signum() != sign {
            return Err(MetricsError::InvalidHomography(
                "corners must form a non-self-intersecting convex quad".to_string(),
            ));
        }
    }
    Ok(())
}

fn normalize_points(pts: &[(f64, f64); 4]) -> Result<NormalizedPoints> {
    let cx = pts.iter().map(|p| p.0).sum::<f64>() * 0.25;
    let cy = pts.iter().map(|p| p.1).sum::<f64>() * 0.25;
    let mean_dist = pts
        .iter()
        .map(|p| ((p.0 - cx).powi(2) + (p.1 - cy).powi(2)).sqrt())
        .sum::<f64>()
        * 0.25;
    if mean_dist < EPS || !mean_dist.is_finite() {
        return Err(MetricsError::InvalidHomography(
            "degenerate point spread".to_string(),
        ));
    }
    let scale = std::f64::consts::SQRT_2 / mean_dist;
    let inv_scale = 1.0 / scale;
    let norm = [
        ((pts[0].0 - cx) * scale, (pts[0].1 - cy) * scale),
        ((pts[1].0 - cx) * scale, (pts[1].1 - cy) * scale),
        ((pts[2].0 - cx) * scale, (pts[2].1 - cy) * scale),
        ((pts[3].0 - cx) * scale, (pts[3].1 - cy) * scale),
    ];
    let transform = [
        [scale, 0.0, -scale * cx],
        [0.0, scale, -scale * cy],
        [0.0, 0.0, 1.0],
    ];
    let transform_inv = [[inv_scale, 0.0, cx], [0.0, inv_scale, cy], [0.0, 0.0, 1.0]];
    Ok(NormalizedPoints {
        pts: norm,
        transform,
        transform_inv,
    })
}

fn solve_8x8(mut a: [[f64; 8]; 8], mut b: [f64; 8]) -> Result<[f64; 8]> {
    for col in 0..8 {
        let mut pivot_row = col;
        let mut max_abs = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let val = a_row[col].abs();
            if val > max_abs {
                max_abs = val;
                pivot_row = row;
            }
        }
        if max_abs < EPS || !max_abs.is_finite() {
            return Err(MetricsError::InvalidHomography(
                "singular homography linear system".to_string(),
            ));
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }

        let pivot = a[col][col];
        for row in (col + 1)..8 {
            let factor = a[row][col] / pivot;
            if factor == 0.0 {
                continue;
            }
            a[row][col] = 0.0;
            for k in (col + 1)..8 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0f64; 8];
    for row in (0..8).rev() {
        let mut sum = b[row];
        for col in (row + 1)..8 {
            sum -= a[row][col] * x[col];
        }
        x[row] = sum / a[row][row];
    }
    Ok(x)
}

fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}
