use crate::{MediaError, Result};
use std::path::Path;
use tokio::process::Command;

pub async fn transcode_proxy_mp4(ffmpeg_bin: &Path, input: &Path, output: &Path) -> Result<()> {
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }

    let status = Command::new(ffmpeg_bin)
        .arg("-y")
        .arg("-i")
        .arg(input)
        .args([
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-vsync",
            "cfr",
            "-movflags",
            "+faststart",
            "-c:a",
            "aac",
        ])
        .arg(output)
        .output()
        .await?;

    if !status.status.success() {
        return Err(MediaError::ProcessFailed {
            bin: ffmpeg_bin.display().to_string(),
            code: status.status.code(),
            stderr: String::from_utf8_lossy(&status.stderr).trim().to_string(),
        });
    }

    Ok(())
}

pub async fn extract_audio_pcm_16k(ffmpeg_bin: &Path, video_path: &Path) -> Result<Vec<f32>> {
    let output = Command::new(ffmpeg_bin)
        .args(["-v", "error", "-i"])
        .arg(video_path)
        .args(["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
        .output()
        .await?;

    if !output.status.success() {
        return Err(MediaError::ProcessFailed {
            bin: ffmpeg_bin.display().to_string(),
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }

    if output.stdout.len() % 4 != 0 {
        return Err(MediaError::InvalidInput(format!(
            "PCM f32le output byte length ({}) is not a multiple of 4",
            output.stdout.len()
        )));
    }

    let samples = output
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect();

    Ok(samples)
}
