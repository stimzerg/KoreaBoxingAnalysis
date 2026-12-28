use crate::{MediaError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use tokio::process::Command;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoProbeInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub is_vfr: bool,
    pub duration_ms: u64,
    pub video_codec: String,
    pub audio_codec: Option<String>,
    pub creation_time_iso: Option<String>,
    pub needs_proxy: bool,
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    #[serde(default)]
    format: Option<FfprobeFormat>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    codec_name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    r_frame_rate: Option<String>,
    avg_frame_rate: Option<String>,
    duration: Option<String>,
    #[serde(default)]
    tags: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct FfprobeFormat {
    format_name: Option<String>,
    duration: Option<String>,
    #[serde(default)]
    tags: BTreeMap<String, String>,
}

fn parse_frame_rate(raw: Option<&str>) -> Option<f64> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    let val = if let Some((num_str, den_str)) = s.split_once('/') {
        let num: f64 = num_str.trim().parse().ok()?;
        let den: f64 = den_str.trim().parse().ok()?;
        if den <= 0.0 || num <= 0.0 {
            return None;
        }
        num / den
    } else {
        s.parse::<f64>().ok()?
    };
    if val.is_finite() && val > 0.0 {
        Some(val)
    } else {
        None
    }
}

fn parse_duration_ms(raw: Option<&str>) -> Option<u64> {
    let secs: f64 = raw?.trim().parse().ok()?;
    if secs.is_finite() && secs >= 0.0 {
        Some((secs * 1000.0).round() as u64)
    } else {
        None
    }
}

fn find_creation_time(tags: &BTreeMap<String, String>) -> Option<String> {
    tags.iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("creation_time"))
        .map(|(_, v)| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn container_needs_proxy(format_name: Option<&str>) -> bool {
    let Some(raw) = format_name else {
        return false;
    };
    const NON_NATIVE: &[&str] = &["matroska", "mkv", "avi", "flv", "asf", "mpegts", "mpeg"];
    raw.split(',').any(|token| {
        let trimmed = token.trim();
        NON_NATIVE.iter().any(|&bad| trimmed.eq_ignore_ascii_case(bad))
    })
}

pub fn parse_ffprobe_json(raw: &str) -> Result<VideoProbeInfo> {
    let parsed: FfprobeOutput = serde_json::from_str(raw)?;

    let video = parsed
        .streams
        .iter()
        .find(|s| s.codec_type.as_deref() == Some("video"))
        .ok_or_else(|| MediaError::InvalidProbeData("missing video stream".to_string()))?;

    let audio = parsed
        .streams
        .iter()
        .find(|s| s.codec_type.as_deref() == Some("audio"));

    let width = video.width.unwrap_or(0);
    let height = video.height.unwrap_or(0);
    let video_codec = video
        .codec_name
        .as_deref()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let audio_codec = audio
        .and_then(|s| s.codec_name.as_deref())
        .map(|c| c.trim().to_ascii_lowercase())
        .filter(|c| !c.is_empty());

    let r_fps = parse_frame_rate(video.r_frame_rate.as_deref());
    let avg_fps = parse_frame_rate(video.avg_frame_rate.as_deref());
    let is_vfr = match (r_fps, avg_fps) {
        (Some(r), Some(a)) => {
            let diff = (r - a).abs();
            let rel = diff / r.max(a);
            rel > 0.005 || diff > 0.05
        }
        _ => false,
    };
    let fps = avg_fps.or(r_fps).unwrap_or(0.0) as f32;

    let duration_ms = parsed
        .format
        .as_ref()
        .and_then(|f| parse_duration_ms(f.duration.as_deref()))
        .or_else(|| parse_duration_ms(video.duration.as_deref()))
        .unwrap_or(0);

    let creation_time_iso = parsed
        .format
        .as_ref()
        .and_then(|f| find_creation_time(&f.tags))
        .or_else(|| find_creation_time(&video.tags));

    let format_name = parsed
        .format
        .as_ref()
        .and_then(|f| f.format_name.as_deref());
    let needs_proxy = video_codec != "h264"
        || !matches!(audio_codec.as_deref(), None | Some("aac"))
        || is_vfr
        || container_needs_proxy(format_name);

    Ok(VideoProbeInfo {
        width,
        height,
        fps,
        is_vfr,
        duration_ms,
        video_codec,
        audio_codec,
        creation_time_iso,
        needs_proxy,
    })
}

pub async fn probe_video(ffprobe_bin: &Path, video_path: &Path) -> Result<VideoProbeInfo> {
    let output = Command::new(ffprobe_bin)
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(video_path)
        .output()
        .await?;

    if !output.status.success() {
        return Err(MediaError::ProcessFailed {
            bin: ffprobe_bin.display().to_string(),
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_ffprobe_json(&stdout)
}
