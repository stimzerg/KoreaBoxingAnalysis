use boxing_domain::{Corner, DateSource, DetectedPerson, Keypoint, PoseFrame};
use boxing_media::{
    parse_ffprobe_json, render_skeleton_keyframe_jpeg, resolve_recorded_date,
};
use std::path::Path;

#[test]
fn obs_filename_date_beats_mtime_when_creation_time_missing() {
    let path = Path::new("/videos/2026-10-22 18-50-31.mp4");
    // 2026-12-28T00:00:00Z = 1798416000
    let (date, source) = resolve_recorded_date(None, path, Some(1_798_416_000));
    assert_eq!(date, "2026-10-22");
    assert_eq!(source, DateSource::Filename);
}

#[test]
fn creation_time_beats_filename() {
    let path = Path::new("/videos/2026-10-01 12-00-00.mp4");
    // 2026-10-21T16:00:00Z == 2026-10-22T01:00:00+09:00 (KST)
    let (date, source) =
        resolve_recorded_date(Some("2026-10-21T16:00:00Z"), path, Some(1_798_416_000));
    assert_eq!(date, "2026-10-22");
    assert_eq!(source, DateSource::Metadata);
}

#[test]
fn filename_patterns_and_mtime_kst_fallback() {
    assert_eq!(
        resolve_recorded_date(None, Path::new("sparring_2026-09-05_19-10-00.mp4"), None),
        ("2026-09-05".to_string(), DateSource::Filename)
    );
    assert_eq!(
        resolve_recorded_date(None, Path::new("gym-2026-08-14.mp4"), None),
        ("2026-08-14".to_string(), DateSource::Filename)
    );
    assert_eq!(
        resolve_recorded_date(None, Path::new("match.2026.07.03.mkv"), None),
        ("2026-07-03".to_string(), DateSource::Filename)
    );
    assert_eq!(
        resolve_recorded_date(None, Path::new("cam_20260619_final.mp4"), None),
        ("2026-06-19".to_string(), DateSource::Filename)
    );
    // Invalid calendar date in filename should fall through to valid date or mtime.
    assert_eq!(
        resolve_recorded_date(None, Path::new("id_20261345_20260512.mp4"), None),
        ("2026-05-12".to_string(), DateSource::Filename)
    );
    // 2026-10-21T15:30:00Z == 2026-10-22T00:30:00+09:00 (KST)
    let mtime_utc = 1_792_596_600_i64;
    assert_eq!(
        resolve_recorded_date(None, Path::new("raw_clip.mp4"), Some(mtime_utc)),
        ("2026-10-22".to_string(), DateSource::Mtime)
    );
}

#[test]
fn probe_flags_hevc_mkv_and_vfr_for_proxy() {
    let h264_aac_cfr = r#"{
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "60/1",
                "avg_frame_rate": "60/1",
                "duration": "120.5"
            },
            {
                "codec_type": "audio",
                "codec_name": "aac"
            }
        ],
        "format": {
            "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
            "duration": "120.500"
        }
    }"#;
    let info = parse_ffprobe_json(h264_aac_cfr).expect("valid h264/aac cfr probe");
    assert_eq!(info.width, 1920);
    assert_eq!(info.height, 1080);
    assert!((info.fps - 60.0).abs() < 0.01);
    assert!(!info.is_vfr);
    assert_eq!(info.duration_ms, 120_500);
    assert_eq!(info.video_codec, "h264");
    assert_eq!(info.audio_codec.as_deref(), Some("aac"));
    assert!(!info.needs_proxy);

    let h264_aac_mkv = r#"{
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "60/1",
                "avg_frame_rate": "60/1"
            },
            { "codec_type": "audio", "codec_name": "aac" }
        ],
        "format": {
            "format_name": "matroska,webm",
            "duration": "120.0"
        }
    }"#;
    let info_mkv = parse_ffprobe_json(h264_aac_mkv).expect("valid h264/aac mkv probe");
    assert!(!info_mkv.is_vfr);
    assert!(info_mkv.needs_proxy);

    let h264_aac_avi = r#"{
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1280,
                "height": 720,
                "r_frame_rate": "30/1",
                "avg_frame_rate": "30/1"
            },
            { "codec_type": "audio", "codec_name": "aac" }
        ],
        "format": {
            "format_name": "avi",
            "duration": "30.0"
        }
    }"#;
    let info_avi = parse_ffprobe_json(h264_aac_avi).expect("valid avi probe");
    assert!(info_avi.needs_proxy);

    let hevc_aac = r#"{
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "hevc",
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "60/1",
                "avg_frame_rate": "60/1"
            },
            { "codec_type": "audio", "codec_name": "aac" }
        ],
        "format": {
            "duration": "60.0",
            "tags": { "creation_time": "2026-10-21T16:00:00Z" }
        }
    }"#;
    let info_hevc = parse_ffprobe_json(hevc_aac).expect("valid hevc probe");
    assert!(info_hevc.needs_proxy);
    assert_eq!(
        info_hevc.creation_time_iso.as_deref(),
        Some("2026-10-21T16:00:00Z")
    );

    let h264_ac3 = r#"{
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1280,
                "height": 720,
                "r_frame_rate": "30/1",
                "avg_frame_rate": "30/1"
            },
            { "codec_type": "audio", "codec_name": "ac3" }
        ],
        "format": { "duration": "45.0" }
    }"#;
    let info_ac3 = parse_ffprobe_json(h264_ac3).expect("valid ac3 probe");
    assert!(!info_ac3.is_vfr);
    assert!(info_ac3.needs_proxy);

    let h264_vfr = r#"{
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "60/1",
                "avg_frame_rate": "60000/1001"
            },
            { "codec_type": "audio", "codec_name": "aac" }
        ],
        "format": { "duration": "10.0" }
    }"#;
    let info_vfr = parse_ffprobe_json(h264_vfr).expect("valid vfr probe");
    assert!(info_vfr.is_vfr);
    assert!(info_vfr.needs_proxy);
}

#[test]
fn keyframe_renderer_resizes_to_640px_jpeg() {
    let width = 1280_u32;
    let height = 720_u32;
    let mut rgb = vec![24_u8; (width * height * 3) as usize];
    // Slight gradient so image is non-uniform.
    for y in 0..height {
        for x in 0..width {
            let idx = ((y * width + x) * 3) as usize;
            rgb[idx] = (x % 255) as u8;
            rgb[idx + 1] = (y % 255) as u8;
            rgb[idx + 2] = 40;
        }
    }

    let make_person = |corner: Corner, track_id: u32, offset_x: f32| {
        let mut kpts = [Keypoint {
            x: 0.0,
            y: 0.0,
            conf: 0.0,
        }; 17];
        kpts[0] = Keypoint {
            x: offset_x + 100.0,
            y: 160.0,
            conf: 0.95,
        };
        kpts[5] = Keypoint {
            x: offset_x + 60.0,
            y: 260.0,
            conf: 0.95,
        };
        kpts[6] = Keypoint {
            x: offset_x + 140.0,
            y: 260.0,
            conf: 0.95,
        };
        kpts[7] = Keypoint {
            x: offset_x + 40.0,
            y: 350.0,
            conf: 0.90,
        };
        kpts[8] = Keypoint {
            x: offset_x + 160.0,
            y: 340.0,
            conf: 0.90,
        };
        kpts[9] = Keypoint {
            x: offset_x + 70.0,
            y: 240.0,
            conf: 0.88,
        };
        kpts[10] = Keypoint {
            x: offset_x + 125.0,
            y: 235.0,
            conf: 0.88,
        };
        kpts[11] = Keypoint {
            x: offset_x + 75.0,
            y: 430.0,
            conf: 0.92,
        };
        kpts[12] = Keypoint {
            x: offset_x + 125.0,
            y: 430.0,
            conf: 0.92,
        };
        kpts[13] = Keypoint {
            x: offset_x + 65.0,
            y: 550.0,
            conf: 0.90,
        };
        kpts[14] = Keypoint {
            x: offset_x + 135.0,
            y: 550.0,
            conf: 0.90,
        };
        kpts[15] = Keypoint {
            x: offset_x + 55.0,
            y: 660.0,
            conf: 0.85,
        };
        kpts[16] = Keypoint {
            x: offset_x + 145.0,
            y: 660.0,
            conf: 0.85,
        };
        DetectedPerson {
            corner: Some(corner),
            track_id,
            bbox: [offset_x + 20.0, 120.0, offset_x + 180.0, 680.0],
            conf: 0.96,
            kpts,
            smooth_kpts: kpts,
        }
    };

    let pose = PoseFrame {
        frame_idx: 42,
        pts_ms: 700,
        persons: vec![
            make_person(Corner::Red, 1, 220.0),
            make_person(Corner::Blue, 2, 760.0),
        ],
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let out_path = tmp.path().join("nested").join("keyframe.jpg");
    render_skeleton_keyframe_jpeg(&rgb, width, height, &pose, 640, &out_path)
        .expect("render jpeg");

    let bytes = std::fs::read(&out_path).expect("read output jpeg");
    assert!(bytes.len() > 100);
    assert_eq!(bytes[0], 0xFF);
    assert_eq!(bytes[1], 0xD8);

    let decoded = image::open(&out_path).expect("decode jpeg");
    assert!(decoded.width() <= 640);
    assert_eq!(decoded.width(), 640);
    assert_eq!(decoded.height(), 360);
}

#[test]
fn keyframe_renderer_clamps_extreme_finite_coords() {
    let width = 320_u32;
    let height = 240_u32;
    let rgb = vec![32_u8; (width * height * 3) as usize];
    let mut kpts = [Keypoint {
        x: 0.0,
        y: 0.0,
        conf: 0.0,
    }; 17];
    kpts[0] = Keypoint {
        x: 1e12,
        y: -1e12,
        conf: 0.99,
    };
    kpts[5] = Keypoint {
        x: -1e12,
        y: 1e12,
        conf: 0.99,
    };
    kpts[6] = Keypoint {
        x: f32::MAX,
        y: -f32::MAX,
        conf: 0.99,
    };
    kpts[7] = Keypoint {
        x: 160.0,
        y: 120.0,
        conf: 0.99,
    };

    let pose = PoseFrame {
        frame_idx: 1,
        pts_ms: 16,
        persons: vec![DetectedPerson {
            corner: Some(Corner::Red),
            track_id: 99,
            bbox: [-1e12, -1e12, 1e12, 1e12],
            conf: 0.95,
            kpts,
            smooth_kpts: kpts,
        }],
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let out_path = tmp.path().join("extreme.jpg");
    render_skeleton_keyframe_jpeg(&rgb, width, height, &pose, 640, &out_path)
        .expect("extreme coordinates must clamp cleanly");

    let bytes = std::fs::read(&out_path).expect("read extreme jpeg");
    assert_eq!(bytes[0], 0xFF);
    assert_eq!(bytes[1], 0xD8);
    let decoded = image::open(&out_path).expect("decode extreme jpeg");
    assert_eq!(decoded.width(), 320);
    assert_eq!(decoded.height(), 240);
}

#[tokio::test]
async fn transcode_proxy_uses_fps_mode_compatible_with_modern_ffmpeg() {
    let ffmpeg_ok = std::process::Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !ffmpeg_ok {
        eprintln!("skipping test: ffmpeg not found on PATH");
        return;
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let src = tmp.path().join("src.mp4");
    let dst = tmp.path().join("proxy.mp4");

    let gen = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=320x240:rate=15",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&src)
        .output()
        .expect("spawn ffmpeg lavfi");
    assert!(
        gen.status.success(),
        "lavfi generate failed: {}",
        String::from_utf8_lossy(&gen.stderr)
    );

    boxing_media::transcode_proxy_mp4(Path::new("ffmpeg"), &src, &dst)
        .await
        .expect("transcode_proxy_mp4 must succeed with -fps_mode cfr");
    let meta = std::fs::metadata(&dst).expect("proxy metadata");
    assert!(meta.len() > 100, "expected non-empty proxy MP4");
}
