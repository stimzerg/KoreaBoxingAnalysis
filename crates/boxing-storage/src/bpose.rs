use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use boxing_domain::PoseFrame;
use serde::{Deserialize, Serialize};

use crate::{Result, StorageError};

pub const BPOSE_MAGIC: &[u8; 4] = b"BPOS";
pub const BPOSE_VERSION: u16 = 1;
const HEADER_PREFIX_LEN: usize = 4 + 2 + 4;
const ZSTD_LEVEL: i32 = 3;
// Guard against corrupt/maliciously crafted zstd streams exhausting memory.
const MAX_DECOMPRESSED_BYTES: u64 = 512 * 1024 * 1024;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BposeHeader {
    pub version: u16,
    pub fps: f32,
    pub width: u16,
    pub height: u16,
    pub model_id: String,
    pub frame_count: u32,
    pub ring_json: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BposeFile {
    pub header: BposeHeader,
    pub frames: Vec<PoseFrame>,
}

/// Writes a `.bpose` file atomically:
/// `b"BPOS"` (4B) + `version` (`u16` LE) + `header_len` (`u32` LE) +
/// MessagePack header + Zstd-compressed MessagePack frames.
pub fn write_bpose(path: &Path, file: &BposeFile) -> Result<()> {
    if file.header.version != BPOSE_VERSION {
        return Err(StorageError::InvalidBpose(format!(
            "unsupported bpose version {}; expected {BPOSE_VERSION}",
            file.header.version
        )));
    }
    let expected_count = u32::try_from(file.frames.len())
        .map_err(|_| StorageError::InvalidBpose("frame count exceeds u32::MAX".to_string()))?;
    if file.header.frame_count != expected_count {
        return Err(StorageError::InvalidBpose(format!(
            "header frame_count ({}) does not match frames length ({expected_count})",
            file.header.frame_count
        )));
    }

    let header_bytes = rmp_serde::to_vec_named(&file.header)
        .map_err(|e| StorageError::Serialize(format!("encode bpose header: {e}")))?;
    let header_len = u32::try_from(header_bytes.len())
        .map_err(|_| StorageError::InvalidBpose("header exceeds u32::MAX bytes".to_string()))?;

    let frames_bytes = rmp_serde::to_vec_named(&file.frames)
        .map_err(|e| StorageError::Serialize(format!("encode bpose frames: {e}")))?;
    let compressed_frames = zstd::encode_all(frames_bytes.as_slice(), ZSTD_LEVEL)
        .map_err(|e| StorageError::InvalidBpose(format!("zstd compress frames: {e}")))?;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let nonce = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("pose.bpose");
    let tmp_path = path.with_file_name(format!(".{file_name}.{}.{nonce}.tmp", std::process::id()));

    let write_res = (|| -> Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(BPOSE_MAGIC)?;
        f.write_all(&file.header.version.to_le_bytes())?;
        f.write_all(&header_len.to_le_bytes())?;
        f.write_all(&header_bytes)?;
        f.write_all(&compressed_frames)?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }

    Ok(())
}

/// Reads and validates a `.bpose` file from disk.
pub fn read_bpose(path: &Path) -> Result<BposeFile> {
    let raw = fs::read(path)?;
    if raw.len() < HEADER_PREFIX_LEN {
        return Err(StorageError::InvalidBpose(
            "file shorter than 10-byte prefix".to_string(),
        ));
    }

    if &raw[0..4] != BPOSE_MAGIC {
        return Err(StorageError::InvalidBpose("invalid magic bytes".to_string()));
    }

    let version = u16::from_le_bytes([raw[4], raw[5]]);
    if version != BPOSE_VERSION {
        return Err(StorageError::InvalidBpose(format!(
            "unsupported bpose version {version}; expected {BPOSE_VERSION}"
        )));
    }

    let header_len = u32::from_le_bytes([raw[6], raw[7], raw[8], raw[9]]) as usize;
    let payload_start = HEADER_PREFIX_LEN
        .checked_add(header_len)
        .ok_or_else(|| StorageError::InvalidBpose("header length overflow".to_string()))?;
    if payload_start > raw.len() {
        return Err(StorageError::InvalidBpose(format!(
            "truncated header: expected {header_len} bytes, file has {}",
            raw.len() - HEADER_PREFIX_LEN
        )));
    }

    let header: BposeHeader = rmp_serde::from_slice(&raw[HEADER_PREFIX_LEN..payload_start])
        .map_err(|e| StorageError::InvalidBpose(format!("decode bpose header: {e}")))?;
    if header.version != version {
        return Err(StorageError::InvalidBpose(format!(
            "header version ({}) mismatches prefix version ({version})",
            header.version
        )));
    }

    let decoder = zstd::stream::Decoder::new(&raw[payload_start..])
        .map_err(|e| StorageError::InvalidBpose(format!("init zstd decoder: {e}")))?;
    let mut frames_bytes = Vec::new();
    let read_bytes = decoder
        .take(MAX_DECOMPRESSED_BYTES + 1)
        .read_to_end(&mut frames_bytes)
        .map_err(|e| StorageError::InvalidBpose(format!("zstd decompress frames: {e}")))?;
    if read_bytes as u64 > MAX_DECOMPRESSED_BYTES {
        return Err(StorageError::InvalidBpose(
            "decompressed frame payload exceeds safety limit".to_string(),
        ));
    }

    let frames: Vec<PoseFrame> = rmp_serde::from_slice(&frames_bytes)
        .map_err(|e| StorageError::InvalidBpose(format!("decode bpose frames: {e}")))?;
    if frames.len() != header.frame_count as usize {
        return Err(StorageError::InvalidBpose(format!(
            "header frame_count ({}) does not match decoded frames ({})",
            header.frame_count,
            frames.len()
        )));
    }

    Ok(BposeFile { header, frames })
}

/// Binary-searches `frames` sorted by ascending `pts_ms` and returns the nearest frame.
pub fn lookup_frame_by_pts(frames: &[PoseFrame], pts_ms: u64) -> Option<&PoseFrame> {
    if frames.is_empty() {
        return None;
    }

    let idx = frames.partition_point(|frame| frame.pts_ms < pts_ms);
    if idx == 0 {
        return Some(&frames[0]);
    }
    if idx == frames.len() {
        return Some(&frames[frames.len() - 1]);
    }

    let prev = &frames[idx - 1];
    let next = &frames[idx];
    let dist_prev = pts_ms - prev.pts_ms;
    let dist_next = next.pts_ms - pts_ms;
    if dist_prev <= dist_next {
        Some(prev)
    } else {
        Some(next)
    }
}
