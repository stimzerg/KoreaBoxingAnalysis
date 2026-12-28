pub mod bpose;
pub mod db;
pub mod secrets;

pub use bpose::{
    lookup_frame_by_pts, read_bpose, write_bpose, BposeFile, BposeHeader, BPOSE_MAGIC,
    BPOSE_VERSION,
};
pub use db::{
    AiProviderConfigRow, BoxerProfileRow, CalendarDaySummary, CalendarSessionSummary,
    CoachingReportRow, MissionEvalUpdate, MissionRow, NewAiProviderConfig, NewBoxerProfile,
    NewCoachingReport, NewMission, NewRingPreset, NewSession, RingPresetRow, SessionPoseUpdate,
    SessionRow, StorageRepo, DEFAULT_BLUE_NAME, DEFAULT_BLUE_PROFILE_ID, DEFAULT_RED_NAME,
    DEFAULT_RED_PROFILE_ID, DEFAULT_TENANT_ID, DEFAULT_USER_ID,
};
pub use secrets::{KeyringSecretStore, MemorySecretStore, SecretStore};

#[derive(Debug, thiserror::Error)]
pub enum StorageError {
    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),
    #[error("migration error: {0}")]
    Migrate(#[from] sqlx::migrate::MigrateError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Serialize(String),
    #[error("invalid bpose file: {0}")]
    InvalidBpose(String),
    #[error("invalid data: {0}")]
    InvalidData(String),
    #[error("secret store error: {0}")]
    SecretStore(String),
    #[error("not found: {0}")]
    NotFound(String),
}

pub type Result<T> = std::result::Result<T, StorageError>;
