pub mod clip;
pub mod date;
pub mod keyframe;
pub mod probe;
pub mod proxy;

pub use clip::export_highlight_clip_mp4;
pub use date::resolve_recorded_date;
pub use keyframe::{render_skeleton_keyframe_jpeg, render_skeleton_keyframe_jpeg_bytes};
pub use probe::{parse_ffprobe_json, probe_video, VideoProbeInfo};
pub use proxy::{extract_audio_pcm_16k, transcode_proxy_mp4};

#[derive(Debug, thiserror::Error)]
pub enum MediaError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
    #[error("subprocess `{bin}` failed (code {code:?}): {stderr}")]
    ProcessFailed {
        bin: String,
        code: Option<i32>,
        stderr: String,
    },
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("invalid probe data: {0}")]
    InvalidProbeData(String),
}

pub type Result<T> = std::result::Result<T, MediaError>;

pub(crate) fn hidden_command(program: impl AsRef<std::ffi::OsStr>) -> tokio::process::Command {
    #[cfg(windows)]
    {
        let mut cmd = tokio::process::Command::new(program);
        cmd.creation_flags(0x0800_0000);
        cmd
    }
    #[cfg(not(windows))]
    {
        tokio::process::Command::new(program)
    }
}
