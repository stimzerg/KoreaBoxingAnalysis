pub mod events;
pub mod fatigue;
pub mod homography;
pub mod one_euro;
pub mod scoring;
pub mod stance;

pub use events::{compute_session_metrics, MetricsOutput};
pub use fatigue::{compute_fatigue_deltas, fatigue_delta_pct};
pub use homography::{Homography, DEFAULT_RING_HEIGHT_M, DEFAULT_RING_WIDTH_M};
pub use one_euro::{smooth_pose_frames, OneEuroFilter};
pub use scoring::compute_scores;
pub use stance::{estimate_stance, Stance};

#[derive(Debug, thiserror::Error)]
pub enum MetricsError {
    #[error("invalid homography input: {0}")]
    InvalidHomography(String),
}

pub type Result<T> = std::result::Result<T, MetricsError>;
