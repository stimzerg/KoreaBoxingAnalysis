use crate::{MediaError, Result};
use std::path::Path;
use tokio::process::Command;

pub async fn export_highlight_clip_mp4(
    ffmpeg_bin: &Path,
    input: &Path,
    start_ms: u64,
    end_ms: u64,
    out_path: &Path,
) -> Result<()> {
    if end_ms <= start_ms {
        return Err(MediaError::InvalidInput(format!(
            "end_ms ({end_ms}) must be greater than start_ms ({start_ms})"
        )));
    }

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }

    let start_s = format!("{:.3}", start_ms as f64 / 1000.0);
    let duration_s = format!("{:.3}", (end_ms - start_ms) as f64 / 1000.0);

    let output = Command::new(ffmpeg_bin)
        .args(["-y", "-ss", &start_s, "-i"])
        .arg(input)
        .args([
            "-t",
            &duration_s,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
        ])
        .arg(out_path)
        .output()
        .await?;

    if !output.status.success() {
        return Err(MediaError::ProcessFailed {
            bin: ffmpeg_bin.display().to_string(),
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }

    Ok(())
}
