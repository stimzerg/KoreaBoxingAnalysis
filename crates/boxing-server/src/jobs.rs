use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use boxing_audio::{detect_buzzers, segment_rounds};
use boxing_coach::{
    validate_cli_model_name, CliCoachProvider, CliTool, CloudApiProvider, CoachOrchestrator,
    CoachProvider, CornerCoachRequest, DeterministicRuleCoach, LlamaServerSpawnConfig,
    LmStudioProvider, ManagedLlamaServerProvider, OllamaProvider, RoleModelCatalog,
    DEFAULT_LLAMA_CTX_SIZE, DEFAULT_LM_STUDIO_BASE_URL, DEFAULT_OLLAMA_BASE_URL,
    SECRET_REF_ANTHROPIC, SECRET_REF_GEMINI, SECRET_REF_OPENAI,
};
use boxing_domain::{
    AiProviderType, Corner, DetectedPerson, JobStage, KeyEvent, MissionOperator, PoseFrame,
    RingCalibration, RoundMetrics, RoundSegment,
};
use boxing_media::{
    extract_audio_pcm_16k, probe_video, render_skeleton_keyframe_jpeg_bytes, transcode_proxy_mp4,
    VideoProbeInfo,
};
use boxing_metrics::{compute_session_metrics, smooth_pose_frames};
use boxing_storage::{
    lookup_frame_by_pts, read_bpose, write_bpose, AiProviderConfigRow, BposeFile, BposeHeader,
    MissionEvalUpdate, NewCoachingReport, NewMission, SecretStore, SessionPoseUpdate, SessionRow,
    StorageError, StorageRepo, BPOSE_VERSION, DEFAULT_TENANT_ID,
};
use boxing_vision::{
    assign_corners_with_appearance, extract_appearance_embed, filter_inside_ring,
    AppearanceEmbed, FighterTracker, PoseDetector,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::AsyncReadExt;
fn hidden_command(program: impl AsRef<std::ffi::OsStr>) -> tokio::process::Command {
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
use tokio::sync::{broadcast, mpsc, Mutex as AsyncMutex, OwnedMutexGuard, Semaphore};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::routes::sessions::restore_file_atomic;
use crate::{validate_no_parent_traversal, validate_regular_file_not_symlink};

const BROADCAST_CAPACITY: usize = 256;
const DEFAULT_SAMPLE_FPS: f32 = 8.0;
const MAX_KEYFRAMES_TOTAL: usize = 6;
const KEYFRAME_MAX_DIM: u32 = 1024;
const MAX_DECODE_DIM: u32 = 1280;
const FRAME_BUFFER_POOL_MAX: usize = 16;
const REID_EXTRACT_CONF_MIN: f32 = 0.50;
const AUDIO_SAMPLE_RATE_HZ: u32 = 16_000;
const RULE_COACH_PROVIDER_ID: &str = "rule_coach";
const RULE_COACH_MODEL_NAME: &str = "deterministic-rule-v1";

pub(crate) type FrameBufferPool = Arc<Mutex<Vec<Vec<u8>>>>;

fn acquire_frame_buf(pool: Option<&FrameBufferPool>, frame_bytes: usize) -> Vec<u8> {
    if let Some(pool) = pool {
        let mut guard = pool.lock().unwrap_or_else(|p| p.into_inner());
        while let Some(buf) = guard.pop() {
            if buf.len() == frame_bytes {
                return buf;
            }
        }
    }
    vec![0u8; frame_bytes]
}

fn recycle_frame_buf(pool: Option<&FrameBufferPool>, buf: Vec<u8>) {
    if let Some(pool) = pool {
        let mut guard = pool.lock().unwrap_or_else(|p| p.into_inner());
        if guard.len() < FRAME_BUFFER_POOL_MAX {
            guard.push(buf);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobEvent {
    pub job_id: String,
    pub session_id: String,
    pub stage: JobStage,
    pub progress_pct: f32,
    pub eta_sec: Option<u32>,
    pub message: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AnalyzeOptions {
    pub provider_id: Option<String>,
    pub model_name: Option<String>,
    pub inference_params: Option<Value>,
    pub cloud_consent_granted: Option<bool>,
    pub use_english_glossary: Option<bool>,
    pub generate_proxy: Option<bool>,
    pub sample_fps: Option<f32>,
    pub pose_model_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobStatus {
    pub job_id: String,
    pub session_id: String,
    pub kind: String,
    pub stage: JobStage,
    pub progress_pct: f32,
    pub eta_sec: Option<u32>,
    pub message: String,
    pub cancelled: bool,
}

#[derive(Debug, Clone)]
pub struct DecodedVideoFrame {
    pub pts_ms: u64,
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

pub trait PoseDetectorFactory: Send + Sync {
    fn create(
        &self,
        session: &SessionRow,
        opts: &AnalyzeOptions,
    ) -> std::result::Result<Box<dyn PoseDetector>, String>;

    fn create_worker_pool(
        &self,
        session: &SessionRow,
        opts: &AnalyzeOptions,
    ) -> std::result::Result<Vec<Box<dyn PoseDetector>>, String> {
        Ok(vec![self.create(session, opts)?])
    }

    fn preferred_decode_max_dim(&self, _session: &SessionRow, _opts: &AnalyzeOptions) -> u32 {
        MAX_DECODE_DIM
    }
}

#[async_trait]
pub trait CoachProviderFactory: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    async fn create(
        &self,
        provider_id: Option<&str>,
        model_name: Option<&str>,
        inference_params: Option<&Value>,
        cloud_consent_granted: bool,
        configs: &[AiProviderConfigRow],
        secrets: &Arc<dyn SecretStore>,
        custom_dory_llama_bin: Option<&Path>,
    ) -> std::result::Result<Option<Box<dyn CoachProvider>>, String>;
}

#[async_trait]
pub trait MediaPipeline: Send + Sync {
    async fn probe(
        &self,
        ffprobe_bin: &Path,
        video_path: &Path,
    ) -> std::result::Result<VideoProbeInfo, String>;

    async fn transcode_proxy(
        &self,
        ffmpeg_bin: &Path,
        input: &Path,
        output: &Path,
    ) -> std::result::Result<(), String>;

    async fn extract_audio_pcm(
        &self,
        ffmpeg_bin: &Path,
        video_path: &Path,
    ) -> std::result::Result<Vec<f32>, String>;

    #[allow(clippy::too_many_arguments)]
    async fn stream_frames(
        &self,
        ffmpeg_bin: &Path,
        ffprobe_bin: &Path,
        video_path: &Path,
        sample_fps: f32,
        cancel_token: CancellationToken,
        tx: mpsc::Sender<DecodedVideoFrame>,
    ) -> std::result::Result<(), String>;

    #[allow(clippy::too_many_arguments)]
    async fn stream_frames_optimized(
        &self,
        ffmpeg_bin: &Path,
        ffprobe_bin: &Path,
        video_path: &Path,
        sample_fps: f32,
        max_decode_dim: u32,
        recycle_pool: Option<Arc<Mutex<Vec<Vec<u8>>>>>,
        cancel_token: CancellationToken,
        tx: mpsc::Sender<DecodedVideoFrame>,
    ) -> std::result::Result<(), String> {
        let _ = (max_decode_dim, recycle_pool);
        self.stream_frames(ffmpeg_bin, ffprobe_bin, video_path, sample_fps, cancel_token, tx)
            .await
    }

    async fn decode_single_frame(
        &self,
        ffmpeg_bin: &Path,
        ffprobe_bin: &Path,
        video_path: &Path,
        pts_ms: u64,
    ) -> std::result::Result<Option<DecodedVideoFrame>, String>;
}

#[cfg(any(feature = "onnx-dynamic", test))]
const DEFAULT_POSE_MODEL_ID: &str = "yolo26n-pose";
#[cfg(feature = "onnx-dynamic")]
const DEFAULT_POSE_INPUT_SIZE: u32 = 640;
#[cfg(feature = "onnx-dynamic")]
const DEFAULT_POSE_CONF_THRESH: f32 = 0.25;

struct DefaultPoseDetectorFactory {
    data_dir: PathBuf,
}

fn is_safe_regular_file_within(base_dir: &Path, candidate: &Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(candidate) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return false;
    }
    let (Ok(canon_base), Ok(canon_cand)) = (
        std::fs::canonicalize(base_dir),
        std::fs::canonicalize(candidate),
    ) else {
        return false;
    };
    canon_cand.starts_with(&canon_base)
}

#[cfg(any(feature = "onnx-dynamic", test))]
fn find_pose_model_file(models_root: &Path, model_id: &str) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if !model_id.ends_with(".onnx") {
        candidates.push(models_root.join(format!("{model_id}.onnx")));
    }
    candidates.push(models_root.join(model_id));
    if !model_id.ends_with(".onnx") {
        candidates.push(models_root.join("pose").join(format!("{model_id}.onnx")));
    }
    candidates.push(models_root.join("pose").join(model_id));

    candidates
        .into_iter()
        .find(|candidate| is_safe_regular_file_within(models_root, candidate))
}

#[cfg(any(feature = "onnx-dynamic", test))]
fn resolve_pose_model_path(
    data_dir: &Path,
    raw_model_id: Option<&str>,
) -> std::result::Result<(String, PathBuf), String> {
    let models_root = data_dir.join("models");
    let explicit = raw_model_id.map(str::trim).filter(|s| !s.is_empty());

    if let Some(model_id) = explicit {
        crate::runtime_mgr::validate_artifact_id(model_id)
            .map_err(|e| format!("Invalid pose_model_id '{model_id}': {e}"))?;
        if let Some(found) = find_pose_model_file(&models_root, model_id) {
            return Ok((model_id.to_string(), found));
        }
        return Err(format!(
            "ONNX 포즈 모델 '{model_id}'을 찾을 수 없습니다 ({}). '필수 구성 자동 설치' 버튼을 누르거나 'AI·런타임 설정'에서 다운로드해 주세요.",
            models_root.display()
        ));
    }

    let auto_priority = [
        DEFAULT_POSE_MODEL_ID,
        "yolo11n-pose",
        "rtmpose-m",
        "yolo26s-pose",
        "yolo26m-pose",
    ];
    for model_id in auto_priority {
        if model_id == "rtmpose-m" && resolve_rtmpose_companion_detector_path(data_dir).is_err() {
            continue;
        }
        if let Some(found) = find_pose_model_file(&models_root, model_id) {
            return Ok((model_id.to_string(), found));
        }
    }

    Err(format!(
        "ONNX 포즈 모델을 찾을 수 없습니다 (확인 대상: yolo26n-pose / yolo11n-pose / rtmpose-m, 경로: {}). '필수 구성 자동 설치' 버튼을 누르거나 'AI·런타임 설정'에서 원클릭 설치해 주세요.",
        models_root.display()
    ))
}

#[cfg(any(feature = "onnx-dynamic", test))]
pub(crate) fn is_rtmpose_model_id(model_id: &str) -> bool {
    model_id.trim().to_ascii_lowercase().starts_with("rtmpose")
}

#[cfg(any(feature = "onnx-dynamic", test))]
const RTMPOSE_COMPANION_DETECTORS: &[(&str, u32, boxing_vision::PersonDetectorPreprocess)] = &[
    (
        "rtmdet-m-person.onnx",
        640,
        boxing_vision::PersonDetectorPreprocess::RtmDetImageNet,
    ),
    (
        "rtmdet-nano-person.onnx",
        320,
        boxing_vision::PersonDetectorPreprocess::RtmDetImageNet,
    ),
    (
        "yolox-s-person.onnx",
        640,
        boxing_vision::PersonDetectorPreprocess::YoloxRaw255,
    ),
    (
        "yolox-m-person.onnx",
        640,
        boxing_vision::PersonDetectorPreprocess::YoloxRaw255,
    ),
    (
        "yolox-tiny-person.onnx",
        416,
        boxing_vision::PersonDetectorPreprocess::YoloxRaw255,
    ),
];

#[cfg(any(feature = "onnx-dynamic", test))]
fn resolve_rtmpose_companion_detector_path(
    data_dir: &Path,
) -> std::result::Result<(PathBuf, u32, boxing_vision::PersonDetectorPreprocess), String> {
    let models_root = data_dir.join("models");
    for (filename, input_size, preprocess) in RTMPOSE_COMPANION_DETECTORS {
        for candidate in [models_root.join("pose").join(filename), models_root.join(filename)] {
            if is_safe_regular_file_within(&models_root, &candidate) {
                return Ok((candidate, *input_size, *preprocess));
            }
        }
    }
    Err(format!(
        "RTMPose-M requires a companion Apache-2.0 person detector ONNX file under {}; place models/pose/rtmdet-m-person.onnx (or yolox-s-person.onnx). See: python3 tools/export_onnx.py --model rtmpose-m",
        models_root.display()
    ))
}

#[cfg(feature = "onnx-dynamic")]
fn find_bundled_onnx_runtime(data_dir: &Path) -> Option<PathBuf> {
    let rt_dir = data_dir.join("runtime").join("onnxruntime");
    #[cfg(target_os = "windows")]
    let names: &[&str] = &[
        "onnxruntime-cuda.dll",
        "onnxruntime-directml.dll",
        "onnxruntime.dll",
    ];
    #[cfg(target_os = "macos")]
    let names: &[&str] = &["libonnxruntime.dylib"];
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let names: &[&str] = &["libonnxruntime.so"];
    for name in names {
        let candidate = rt_dir.join(name);
        if is_safe_regular_file_within(&rt_dir, &candidate) {
            return Some(candidate);
        }
    }
    None
}

#[cfg(feature = "onnx-dynamic")]
fn is_gpu_onnx_runtime(rt_path: Option<&Path>) -> bool {
    let Some(name) = rt_path.and_then(|p| p.file_name()).and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.contains("cuda") || lower.contains("directml")
}

#[cfg(any(feature = "onnx-dynamic", test))]
pub(crate) fn cpu_pose_worker_plan(cores: usize) -> (usize, usize, Option<bool>) {
    if cores <= 1 {
        (1, 1, Some(false))
    } else if cores <= 6 {
        (cores, 1, Some(false))
    } else {
        (6, (cores / 6).max(1), Some(false))
    }
}

impl PoseDetectorFactory for DefaultPoseDetectorFactory {
    fn preferred_decode_max_dim(&self, session: &SessionRow, opts: &AnalyzeOptions) -> u32 {
        #[cfg(feature = "onnx-dynamic")]
        {
            let requested = opts
                .pose_model_id
                .as_deref()
                .or(session.pose_model_id.as_deref());
            match resolve_pose_model_path(&self.data_dir, requested) {
                Ok((model_id, _)) if !is_rtmpose_model_id(&model_id) => DEFAULT_POSE_INPUT_SIZE,
                _ => MAX_DECODE_DIM,
            }
        }
        #[cfg(not(feature = "onnx-dynamic"))]
        {
            let _ = (&self.data_dir, session, opts);
            MAX_DECODE_DIM
        }
    }

    fn create_worker_pool(
        &self,
        session: &SessionRow,
        opts: &AnalyzeOptions,
    ) -> std::result::Result<Vec<Box<dyn PoseDetector>>, String> {
        #[cfg(feature = "onnx-dynamic")]
        {
            let requested = opts
                .pose_model_id
                .as_deref()
                .or(session.pose_model_id.as_deref());
            let (model_id, model_path) = resolve_pose_model_path(&self.data_dir, requested)?;
            let rt_opt = find_bundled_onnx_runtime(&self.data_dir);
            if is_rtmpose_model_id(&model_id) || is_gpu_onnx_runtime(rt_opt.as_deref()) {
                return Ok(vec![self.create(session, opts)?]);
            }

            let cores = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            let (workers, intra_threads, allow_spin) = cpu_pose_worker_plan(cores);
            let tuning = boxing_vision::OnnxSessionTuning {
                intra_threads: Some(intra_threads),
                inter_threads: Some(1),
                allow_intra_spinning: allow_spin,
            };
            let missing_rt_hint = rt_opt.is_none();
            let mut pool: Vec<Box<dyn PoseDetector>> = Vec::with_capacity(workers);
            for _ in 0..workers {
                let detector = if let Some(ref rt_path) = rt_opt {
                    boxing_vision::YoloPoseOnnxDetector::load_with_runtime_and_tuning(
                        rt_path,
                        &model_path,
                        &model_id,
                        DEFAULT_POSE_INPUT_SIZE,
                        DEFAULT_POSE_CONF_THRESH,
                        tuning,
                    )
                } else {
                    boxing_vision::YoloPoseOnnxDetector::load_with_tuning(
                        &model_path,
                        &model_id,
                        DEFAULT_POSE_INPUT_SIZE,
                        DEFAULT_POSE_CONF_THRESH,
                        tuning,
                    )
                }
                .map_err(|e| {
                    let hint = if missing_rt_hint {
                        " ('필수 구성 자동 설치'에서 onnxruntime-cpu 또는 onnxruntime-directml을 설치해 주세요.)"
                    } else {
                        ""
                    };
                    format!("Failed to load ONNX pose model {}: {e}{hint}", model_path.display())
                })?;
                pool.push(Box::new(detector));
            }
            Ok(pool)
        }
        #[cfg(not(feature = "onnx-dynamic"))]
        {
            Ok(vec![self.create(session, opts)?])
        }
    }

    fn create(
        &self,
        session: &SessionRow,
        opts: &AnalyzeOptions,
    ) -> std::result::Result<Box<dyn PoseDetector>, String> {
        #[cfg(feature = "onnx-dynamic")]
        {
            let requested = opts
                .pose_model_id
                .as_deref()
                .or(session.pose_model_id.as_deref());
            let (model_id, model_path) = resolve_pose_model_path(&self.data_dir, requested)?;
            let rt_opt = find_bundled_onnx_runtime(&self.data_dir);
            let missing_rt_hint = rt_opt.is_none();
            if is_rtmpose_model_id(&model_id) {
                let (det_path, det_size, det_preprocess) =
                    resolve_rtmpose_companion_detector_path(&self.data_dir)?;
                let detector = if let Some(rt_path) = rt_opt {
                    boxing_vision::RtmPoseOnnxDetector::load_with_runtime(
                        rt_path,
                        &det_path,
                        &model_path,
                        model_id,
                        det_size,
                        det_preprocess,
                        DEFAULT_POSE_CONF_THRESH,
                    )
                } else {
                    boxing_vision::RtmPoseOnnxDetector::load(
                        &det_path,
                        &model_path,
                        model_id,
                        det_size,
                        det_preprocess,
                        DEFAULT_POSE_CONF_THRESH,
                    )
                }
                .map_err(|e| {
                    let hint = if missing_rt_hint {
                        " ('필수 구성 자동 설치'에서 onnxruntime-cpu 또는 onnxruntime-directml을 설치해 주세요.)"
                    } else {
                        ""
                    };
                    format!(
                        "Failed to load RTMPose ONNX model {} (detector {}): {e}{hint}",
                        model_path.display(),
                        det_path.display()
                    )
                })?;
                return Ok(Box::new(detector));
            }
            let detector = if let Some(rt_path) = rt_opt {
                boxing_vision::YoloPoseOnnxDetector::load_with_runtime(
                    rt_path,
                    &model_path,
                    model_id,
                    DEFAULT_POSE_INPUT_SIZE,
                    DEFAULT_POSE_CONF_THRESH,
                )
            } else {
                boxing_vision::YoloPoseOnnxDetector::load(
                    &model_path,
                    model_id,
                    DEFAULT_POSE_INPUT_SIZE,
                    DEFAULT_POSE_CONF_THRESH,
                )
            }
            .map_err(|e| {
                let hint = if missing_rt_hint {
                    " ('필수 구성 자동 설치'에서 onnxruntime-cpu 또는 onnxruntime-directml을 설치해 주세요.)"
                } else {
                    ""
                };
                format!("Failed to load ONNX pose model {}: {e}{hint}", model_path.display())
            })?;
            Ok(Box::new(detector))
        }
        #[cfg(not(feature = "onnx-dynamic"))]
        {
            let _ = (&self.data_dir, session, opts);
            Err("ONNX PoseDetector runtime is not enabled in this build; enable feature 'onnx-dynamic' or inject a PoseDetectorFactory".to_string())
        }
    }
}

struct DefaultCoachProviderFactory {
    data_dir: PathBuf,
}

#[async_trait]
impl CoachProviderFactory for DefaultCoachProviderFactory {
    async fn create(
        &self,
        provider_id: Option<&str>,
        model_name: Option<&str>,
        inference_params: Option<&Value>,
        cloud_consent_granted: bool,
        configs: &[AiProviderConfigRow],
        secrets: &Arc<dyn SecretStore>,
        custom_dory_llama_bin: Option<&Path>,
    ) -> std::result::Result<Option<Box<dyn CoachProvider>>, String> {
        if let Some(obj) = inference_params.and_then(Value::as_object) {
            for forbidden in ["custom_llama_bin", "custom_dory_llama_bin"] {
                if obj.contains_key(forbidden) {
                    return Err(format!(
                        "Per-request override '{forbidden}' in inference_params is forbidden"
                    ));
                }
            }
        }

        let normalized_id = provider_id.map(str::trim).filter(|s| !s.is_empty());
        if matches!(normalized_id, Some("rule") | Some(RULE_COACH_PROVIDER_ID)) {
            return Ok(None);
        }

        let selected_cfg = match normalized_id {
            Some(pid) => configs.iter().find(|c| c.id == pid),
            None => configs.iter().find(|c| c.enabled),
        };

        let (id, provider_type, base_url, default_model, supports_vision, secret_ref, params_json) =
            if let Some(cfg) = selected_cfg {
                (
                    cfg.id.clone(),
                    cfg.provider_type,
                    cfg.base_url.clone(),
                    cfg.default_model.clone(),
                    cfg.supports_vision,
                    cfg.secret_ref.clone(),
                    Some(cfg.default_params_json.clone()),
                )
            } else if let Some(pid) = normalized_id {
                let ptype = match pid.to_ascii_lowercase().as_str() {
                    "ollama" => AiProviderType::Ollama,
                    "lmstudio" | "lm_studio" => AiProviderType::LmStudio,
                    "managed_llama" => AiProviderType::ManagedLlama,
                    "local_gguf" | "dory" => AiProviderType::LocalGguf,
                    "anthropic" => AiProviderType::Anthropic,
                    "openai" => AiProviderType::OpenAi,
                    "gemini" => AiProviderType::Gemini,
                    "cli" | "claude" | "codex" | "gemini-cli" | "gemini_cli" => AiProviderType::Cli,
                    "rule" | RULE_COACH_PROVIDER_ID => return Ok(None),
                    other => {
                        return Err(format!("Unknown coaching provider '{other}'"));
                    }
                };
                let sref = match ptype {
                    AiProviderType::Anthropic => Some(SECRET_REF_ANTHROPIC.to_string()),
                    AiProviderType::OpenAi => Some(SECRET_REF_OPENAI.to_string()),
                    AiProviderType::Gemini => Some(SECRET_REF_GEMINI.to_string()),
                    _ => None,
                };
                (pid.to_string(), ptype, None, None, true, sref, None)
            } else {
                // No provider requested and no enabled provider configured -> deterministic rule coach.
                return Ok(None);
            };

        let resolved_model = model_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or(default_model);

        let parsed_cfg_params = params_json
            .as_deref()
            .and_then(|raw| serde_json::from_str::<Value>(raw).ok());
        let saved_default_consent = normalized_id.is_none()
            && selected_cfg.is_some()
            && parsed_cfg_params
                .as_ref()
                .and_then(|v| v.get("cloud_consent_granted"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
        let effective_consent = cloud_consent_granted || saved_default_consent;
        let num_ctx = extract_u32_param(inference_params, "num_ctx")
            .or_else(|| extract_u32_param(parsed_cfg_params.as_ref(), "num_ctx"));

        match provider_type {
            AiProviderType::Rule => Ok(None),
            AiProviderType::Ollama => {
                let url = base_url
                    .filter(|u| !u.trim().is_empty())
                    .unwrap_or_else(|| DEFAULT_OLLAMA_BASE_URL.to_string());
                if !boxing_coach::is_loopback_http_url(&url) && !effective_consent {
                    return Err(format!(
                        "Consent required for non-loopback endpoint '{url}' on provider '{id}'"
                    ));
                }
                let model = resolved_model.unwrap_or_else(|| "gemma4:e4b".to_string());
                let mut provider = OllamaProvider::new(id, url, model, supports_vision)
                    .map_err(|e| e.to_string())?;
                if let Some(ctx) = num_ctx {
                    provider = provider.with_num_ctx(ctx);
                }
                Ok(Some(Box::new(provider)))
            }
            AiProviderType::LmStudio => {
                let url = base_url
                    .filter(|u| !u.trim().is_empty())
                    .unwrap_or_else(|| DEFAULT_LM_STUDIO_BASE_URL.to_string());
                if !boxing_coach::is_loopback_http_url(&url) && !effective_consent {
                    return Err(format!(
                        "Consent required for non-loopback endpoint '{url}' on provider '{id}'"
                    ));
                }
                let model = resolved_model.unwrap_or_else(|| "default".to_string());
                let provider = LmStudioProvider::new(id, url, model, supports_vision)
                    .map_err(|e| e.to_string())?;
                Ok(Some(Box::new(provider)))
            }
            AiProviderType::Anthropic
            | AiProviderType::OpenAi
            | AiProviderType::Gemini
            | AiProviderType::OpenAiCompat => {
                let default_m = match provider_type {
                    AiProviderType::Anthropic => "claude-sonnet-4-20250514",
                    AiProviderType::OpenAi => "gpt-4o",
                    AiProviderType::Gemini => "gemini-2.5-flash",
                    _ => "default",
                };
                let model = resolved_model.unwrap_or_else(|| default_m.to_string());
                let sref = secret_ref.unwrap_or_else(|| format!("provider:{id}"));
                let provider = CloudApiProvider::new(
                    id,
                    provider_type,
                    base_url,
                    model,
                    sref,
                    secrets.clone(),
                    effective_consent,
                )
                .map_err(|e| e.to_string())?
                .with_vision(supports_vision);
                Ok(Some(Box::new(provider)))
            }
            AiProviderType::Cli => {
                if let Some(model) = resolved_model.as_deref() {
                    validate_cli_model_name(model).map_err(|e| e.to_string())?;
                }
                let tool = resolve_cli_tool(&id);
                Ok(Some(Box::new(CliCoachProvider::new(
                    id,
                    tool,
                    None,
                    resolved_model,
                    effective_consent,
                ))))
            }
            AiProviderType::ManagedLlama | AiProviderType::LocalGguf => {
                let loop_count = extract_loop_count(inference_params, parsed_cfg_params.as_ref())?;
                let effective_loop_count = if provider_type == AiProviderType::LocalGguf {
                    loop_count.or(Some(1))
                } else {
                    loop_count
                };
                let effective_vision = supports_vision && effective_loop_count.is_none();

                let cfg_bin = extract_str_param(parsed_cfg_params.as_ref(), "custom_llama_bin")
                    .or_else(|| {
                        extract_str_param(parsed_cfg_params.as_ref(), "custom_dory_llama_bin")
                    })
                    .map(PathBuf::from);

                let default_model = if provider_type == AiProviderType::LocalGguf {
                    "dory2.0-4b"
                } else {
                    "gemma4-e4b"
                };
                let model = resolved_model.unwrap_or_else(|| default_model.to_string());

                if let Some(url) = base_url.filter(|u| !u.trim().is_empty()) {
                    let provider = ManagedLlamaServerProvider::from_base_url(
                        id,
                        url,
                        model,
                        effective_vision,
                        effective_loop_count,
                    )
                    .map_err(|e| e.to_string())?;
                    return Ok(Some(Box::new(provider)));
                }

                let bin = match (cfg_bin.as_deref(), custom_dory_llama_bin) {
                    (Some(path), _) => validate_config_llama_bin(&self.data_dir, path)?,
                    (None, Some(path)) => validate_operator_llama_bin(path)?,
                    (None, None) => {
                        if provider_type == AiProviderType::ManagedLlama {
                            find_bundled_llama_bin(&self.data_dir).ok_or_else(|| {
                                "로컬 AI 코치(llama-server)를 찾을 수 없습니다. 'AI·런타임 설정'에서 '로컬 무료 비전 AI 원클릭 설치'를 눌러 설치해 주세요."
                                    .to_string()
                            })?
                        } else {
                            return Err(
                                "Dory2.0/local GGUF provider requires either a running base_url or a valid custom_llama_bin path"
                                    .to_string(),
                            );
                        }
                    }
                };

                let explicit_model_path = extract_str_param(inference_params, "model_path")
                    .or_else(|| extract_str_param(parsed_cfg_params.as_ref(), "model_path"));
                let allow_gemma_fallback = provider_type == AiProviderType::ManagedLlama;
                let model_path = resolve_gguf_model_path(
                    &self.data_dir,
                    &model,
                    explicit_model_path.as_deref(),
                    &bin,
                    effective_loop_count,
                    allow_gemma_fallback,
                )?;

                let mmproj_path = if provider_type == AiProviderType::ManagedLlama
                    && effective_loop_count.is_none()
                {
                    let explicit_mmproj = extract_str_param(inference_params, "mmproj_path")
                        .or_else(|| extract_str_param(parsed_cfg_params.as_ref(), "mmproj_path"));
                    match explicit_mmproj.as_deref() {
                        Some(raw) => {
                            Some(validate_safe_gguf_file(raw, "mmproj_path", &self.data_dir)?)
                        }
                        None => resolve_bundled_mmproj_path(&self.data_dir, &model, &model_path),
                    }
                } else {
                    None
                };

                let listener = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| {
                    format!("Failed to bind localhost port for llama-server: {e}")
                })?;
                let port = listener
                    .local_addr()
                    .map_err(|e| format!("Failed to read bound llama-server port: {e}"))?
                    .port();
                drop(listener);

                let ctx_size = extract_u32_param(inference_params, "ctx_size")
                    .or(num_ctx)
                    .or_else(|| extract_u32_param(parsed_cfg_params.as_ref(), "ctx_size"))
                    .unwrap_or(DEFAULT_LLAMA_CTX_SIZE);

                let provider = ManagedLlamaServerProvider::spawn(
                    id,
                    model,
                    LlamaServerSpawnConfig {
                        llama_bin: bin,
                        model_path,
                        mmproj_path,
                        host: "127.0.0.1".to_string(),
                        port,
                        ctx_size,
                        dory_loop_count: effective_loop_count,
                    },
                )
                .await
                .map_err(|e| e.to_string())?;
                Ok(Some(Box::new(provider)))
            }
        }
    }
}

const ALLOWED_LLAMA_SERVER_FILENAMES: &[&str] = &[
    "llama-server",
    "llama-server.exe",
    "llama-server-vulkan.exe",
    "llama-server-cuda.exe",
];

fn ensure_no_symlinks_in_ancestors(path: &Path, label: &str) -> std::result::Result<(), String> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("Failed to resolve current directory for {label}: {e}"))?
            .join(path)
    };
    let mut cur = PathBuf::new();
    for comp in abs.components() {
        cur.push(comp);
        if matches!(
            comp,
            std::path::Component::Prefix(_) | std::path::Component::RootDir
        ) {
            continue;
        }
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(format!(
                    "Symlink component forbidden in {label}: {}",
                    cur.display()
                ));
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(format!(
                    "Configured {label} does not exist: {}",
                    path.display()
                ));
            }
            Err(err) => {
                return Err(format!(
                    "Failed to inspect {label} component '{}': {err}",
                    cur.display()
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_operator_llama_bin(path: &Path) -> std::result::Result<PathBuf, String> {
    let raw = path.to_string_lossy();
    validate_no_parent_traversal(&raw, "INVALID_LLAMA_BIN")
        .map_err(|e| format!("Invalid llama-server binary '{raw}': {}", e.message))?;
    ensure_no_symlinks_in_ancestors(path, "llama-server binary")?;
    let meta = std::fs::symlink_metadata(path).map_err(|_| {
        format!(
            "Configured llama-server binary does not exist: {}",
            path.display()
        )
    })?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "Symlink llama-server binary is forbidden: {}",
            path.display()
        ));
    }
    if !meta.is_file() {
        return Err(format!(
            "Configured llama-server binary is not a regular file: {}",
            path.display()
        ));
    }
    Ok(path.to_path_buf())
}

pub(crate) fn validate_config_llama_bin(
    data_dir: &Path,
    path: &Path,
) -> std::result::Result<PathBuf, String> {
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if !ALLOWED_LLAMA_SERVER_FILENAMES
        .iter()
        .any(|allowed| file_name.eq_ignore_ascii_case(allowed))
    {
        return Err(format!(
            "Disallowed llama-server binary filename '{file_name}' in default_params_json; expected one of {ALLOWED_LLAMA_SERVER_FILENAMES:?}"
        ));
    }
    let verified = validate_operator_llama_bin(path)?;
    let llama_dir = data_dir.join("runtime").join("llama");
    if !is_safe_regular_file_within(&llama_dir, &verified) {
        return Err(format!(
            "Configured llama-server binary in default_params_json must reside within '{}': {}",
            llama_dir.display(),
            verified.display()
        ));
    }
    Ok(verified)
}

pub(crate) fn find_bundled_llama_bin(data_dir: &Path) -> Option<PathBuf> {
    let llama_dir = data_dir.join("runtime").join("llama");
    let names: &[&str] = if cfg!(windows) {
        &[
            "llama-server.exe",
            "llama-server-cuda.exe",
            "llama-server-vulkan.exe",
            "llama-server",
        ]
    } else {
        &[
            "llama-server",
            "llama-server.exe",
            "llama-server-cuda.exe",
            "llama-server-vulkan.exe",
        ]
    };
    for name in names {
        let candidate = llama_dir.join(name);
        if validate_config_llama_bin(data_dir, &candidate).is_ok() {
            return Some(candidate);
        }
    }
    None
}

fn resolve_cli_tool(id: &str) -> CliTool {
    match id.to_ascii_lowercase().as_str() {
        "codex" => CliTool::Codex,
        "gemini" | "gemini-cli" | "gemini_cli" => CliTool::Gemini,
        _ => CliTool::Claude,
    }
}

fn extract_loop_count(
    inference_params: Option<&Value>,
    cfg_params: Option<&Value>,
) -> std::result::Result<Option<u8>, String> {
    let raw = inference_params
        .and_then(|v| v.get("loop_count"))
        .filter(|v| !v.is_null())
        .or_else(|| {
            cfg_params
                .and_then(|v| v.get("loop_count"))
                .filter(|v| !v.is_null())
        });
    let Some(val) = raw else {
        return Ok(None);
    };
    let Some(n) = val.as_u64() else {
        return Err(format!(
            "Invalid loop_count {val}; expected integer 1, 2, or 4"
        ));
    };
    let lc = u8::try_from(n)
        .map_err(|_| format!("Invalid loop_count {n}; expected integer 1, 2, or 4"))?;
    boxing_coach::validate_dory_loop_count(lc).map_err(|e| e.to_string())?;
    Ok(Some(lc))
}

fn validate_safe_gguf_file(
    raw_path: &str,
    label: &str,
    data_dir: &Path,
) -> std::result::Result<PathBuf, String> {
    validate_no_parent_traversal(raw_path, "INVALID_MODEL_PATH")
        .map_err(|e| format!("Invalid {label} '{raw_path}': {}", e.message))?;
    let raw = Path::new(raw_path);
    let llm_dir = data_dir.join("models").join("llm");
    let path = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        llm_dir.join(raw)
    };
    ensure_no_symlinks_in_ancestors(&path, label)?;
    let meta = std::fs::symlink_metadata(&path)
        .map_err(|_| format!("Configured {label} does not exist: {}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!("Symlink {label} is forbidden: {}", path.display()));
    }
    if !meta.is_file() {
        return Err(format!(
            "Configured {label} is not a regular file: {}",
            path.display()
        ));
    }
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return Err(format!(
            "Configured {label} must have a .gguf extension: {}",
            path.display()
        ));
    }
    if !raw.is_absolute() && !is_safe_regular_file_within(&llm_dir, &path) {
        return Err(format!(
            "Relative {label} must reside within '{}': {}",
            llm_dir.display(),
            path.display()
        ));
    }
    Ok(path)
}

fn resolve_gguf_model_path(
    data_dir: &Path,
    model_name: &str,
    explicit_model_path: Option<&str>,
    llama_bin: &Path,
    effective_loop_count: Option<u8>,
    allow_gemma_fallback: bool,
) -> std::result::Result<PathBuf, String> {
    if let Some(raw_path) = explicit_model_path {
        return validate_safe_gguf_file(raw_path, "model_path", data_dir);
    }

    let llm_dir = data_dir.join("models").join("llm");
    let normalized = model_name.replace(':', "-");
    let mut candidates = Vec::new();
    if crate::runtime_mgr::validate_artifact_id(&normalized).is_ok() {
        if !normalized.to_ascii_lowercase().ends_with(".gguf") {
            candidates.push(llm_dir.join(format!("{normalized}.gguf")));
            candidates.push(llm_dir.join(format!("{normalized}-q4_k_m.gguf")));
        }
        candidates.push(llm_dir.join(&normalized));
    }
    if allow_gemma_fallback {
        candidates.push(llm_dir.join("gemma4-e4b-q4_k_m.gguf"));
        candidates.push(llm_dir.join("gemma4-12b-q4_k_m.gguf"));
    }
    for candidate in candidates {
        if candidate
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            && is_safe_regular_file_within(&llm_dir, &candidate)
        {
            return Ok(candidate);
        }
    }

    let mode_hint = match effective_loop_count {
        Some(lc) => format!("loop_count={lc}"),
        None => "managed_vision".to_string(),
    };
    Err(format!(
        "llama-server binary '{}' found ({mode_hint}), but no running base_url or valid .gguf model_path was found (checked {})",
        llama_bin.display(),
        llm_dir.display()
    ))
}

fn resolve_bundled_mmproj_path(
    data_dir: &Path,
    model_name: &str,
    model_path: &Path,
) -> Option<PathBuf> {
    let llm_dir = data_dir.join("models").join("llm");
    let mut candidates = Vec::new();
    let normalized = model_name.replace(':', "-");
    if crate::runtime_mgr::validate_artifact_id(&normalized).is_ok() {
        candidates.push(llm_dir.join(format!("{normalized}-mmproj.gguf")));
    }
    if let Some(fname) = model_path.file_name().and_then(|n| n.to_str()) {
        let lower = fname.to_ascii_lowercase();
        if lower.starts_with("gemma4-12b") {
            candidates.push(llm_dir.join("gemma4-12b-mmproj.gguf"));
        } else if lower.starts_with("gemma4-e4b") {
            candidates.push(llm_dir.join("gemma4-e4b-mmproj.gguf"));
        }
    }
    candidates
        .into_iter()
        .find(|cand| is_safe_regular_file_within(&llm_dir, cand))
}

fn extract_u32_param(params: Option<&Value>, key: &str) -> Option<u32> {
    params
        .and_then(|v| v.get(key))
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
}

fn extract_str_param(params: Option<&Value>, key: &str) -> Option<String> {
    params
        .and_then(|v| v.get(key))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn resolve_max_keyframes(
    inference_params: Option<&Value>,
    configs: &[AiProviderConfigRow],
    provider_id: Option<&str>,
) -> usize {
    let from_req = extract_u32_param(inference_params, "max_keyframes");
    let from_cfg = if from_req.is_some() {
        None
    } else {
        let normalized_id = provider_id.map(str::trim).filter(|s| !s.is_empty());
        let selected_cfg = match normalized_id {
            Some(pid) => configs.iter().find(|c| c.id == pid),
            None => configs.iter().find(|c| c.enabled),
        };
        selected_cfg
            .and_then(|c| serde_json::from_str::<Value>(&c.default_params_json).ok())
            .and_then(|v| extract_u32_param(Some(&v), "max_keyframes"))
    };
    from_req
        .or(from_cfg)
        .map(|n| (n as usize).clamp(1, 24))
        .unwrap_or(MAX_KEYFRAMES_TOTAL)
}

const MAX_CACHED_PROBES: usize = 32;

type ProbeCacheKey = (PathBuf, u64, Option<std::time::SystemTime>);

#[derive(Default)]
struct DefaultMediaPipeline {
    probe_cache: Mutex<HashMap<ProbeCacheKey, VideoProbeInfo>>,
}

impl DefaultMediaPipeline {
    async fn cached_probe(
        &self,
        ffprobe_bin: &Path,
        video_path: &Path,
    ) -> std::result::Result<VideoProbeInfo, String> {
        let key = tokio::fs::metadata(video_path).await.ok().map(|meta| {
            (
                video_path.to_path_buf(),
                meta.len(),
                meta.modified().ok(),
            )
        });
        if let Some(ref k) = key {
            let guard = self
                .probe_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(cached) = guard.get(k) {
                return Ok(cached.clone());
            }
        }
        let info = probe_video(ffprobe_bin, video_path)
            .await
            .map_err(|e| e.to_string())?;
        if let Some(k) = key {
            let mut guard = self
                .probe_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.len() >= MAX_CACHED_PROBES {
                guard.clear();
            }
            guard.insert(k, info.clone());
        }
        Ok(info)
    }
}

fn scaled_even_dims(width: u32, height: u32, max_dim: u32) -> (u32, u32) {
    let w = width.max(2);
    let h = height.max(2);
    let longest = w.max(h);
    let (tw, th) = if longest > max_dim {
        let ratio = max_dim as f64 / longest as f64;
        (
            ((w as f64 * ratio).round() as u32).max(2),
            ((h as f64 * ratio).round() as u32).max(2),
        )
    } else {
        (w, h)
    };
    ((tw & !1).max(2), (th & !1).max(2))
}

#[async_trait]
impl MediaPipeline for DefaultMediaPipeline {
    async fn probe(
        &self,
        ffprobe_bin: &Path,
        video_path: &Path,
    ) -> std::result::Result<VideoProbeInfo, String> {
        self.cached_probe(ffprobe_bin, video_path).await
    }

    async fn transcode_proxy(
        &self,
        ffmpeg_bin: &Path,
        input: &Path,
        output: &Path,
    ) -> std::result::Result<(), String> {
        transcode_proxy_mp4(ffmpeg_bin, input, output)
            .await
            .map_err(|e| e.to_string())
    }

    async fn extract_audio_pcm(
        &self,
        ffmpeg_bin: &Path,
        video_path: &Path,
    ) -> std::result::Result<Vec<f32>, String> {
        extract_audio_pcm_16k(ffmpeg_bin, video_path)
            .await
            .map_err(|e| e.to_string())
    }

    async fn stream_frames(
        &self,
        ffmpeg_bin: &Path,
        ffprobe_bin: &Path,
        video_path: &Path,
        sample_fps: f32,
        cancel_token: CancellationToken,
        tx: mpsc::Sender<DecodedVideoFrame>,
    ) -> std::result::Result<(), String> {
        self.stream_frames_optimized(
            ffmpeg_bin,
            ffprobe_bin,
            video_path,
            sample_fps,
            MAX_DECODE_DIM,
            None,
            cancel_token,
            tx,
        )
        .await
    }

    async fn stream_frames_optimized(
        &self,
        ffmpeg_bin: &Path,
        ffprobe_bin: &Path,
        video_path: &Path,
        sample_fps: f32,
        max_decode_dim: u32,
        recycle_pool: Option<FrameBufferPool>,
        cancel_token: CancellationToken,
        tx: mpsc::Sender<DecodedVideoFrame>,
    ) -> std::result::Result<(), String> {
        let fps = if sample_fps.is_finite() && sample_fps > 0.0 {
            sample_fps.clamp(0.5, 30.0)
        } else {
            DEFAULT_SAMPLE_FPS
        };
        let probe = self
            .cached_probe(ffprobe_bin, video_path)
            .await
            .map_err(|e| format!("probe before frame decode failed: {e}"))?;
        let (out_w, out_h) = scaled_even_dims(probe.width, probe.height, max_decode_dim.max(64));
        let frame_bytes = (out_w as usize)
            .checked_mul(out_h as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| "decoded frame dimensions overflow".to_string())?;
        if frame_bytes == 0 {
            return Ok(());
        }

        let mut cmd = hidden_command(ffmpeg_bin);
        cmd.args(["-v", "error"]);
        let fast_skippable = matches!(
            probe.video_codec.as_str(),
            "h264" | "hevc" | "h265" | "vp9" | "av1"
        );
        if fast_skippable {
            cmd.args(["-flags2", "fast", "-skip_loop_filter", "all"]);
            if probe.fps.is_finite() && probe.fps >= fps * 3.0 {
                cmd.args(["-skip_frame", "noref"]);
            }
        }
        let mut child = cmd
            .arg("-i")
            .arg(video_path)
            .args([
                "-an",
                "-sn",
                "-dn",
                "-vf",
                &format!("fps={fps:.3},scale={out_w}:{out_h}:flags=fast_bilinear"),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| format!("ffmpeg frame decode spawn failed: {e}"))?;

        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| "ffmpeg stdout pipe unavailable".to_string())?;
        let stderr_handle = child.stderr.take().map(|mut stderr| {
            tokio::spawn(async move {
                let mut err_buf = Vec::new();
                let _ = stderr.read_to_end(&mut err_buf).await;
                String::from_utf8_lossy(&err_buf).trim().to_string()
            })
        });

        let step_ms = (1000.0 / f64::from(fps)).round() as u64;
        let mut frame_idx = 0u64;
        let mut stopped_early = false;
        let mut read_err: Option<String> = None;

        loop {
            let mut rgb = acquire_frame_buf(recycle_pool.as_ref(), frame_bytes);
            let read_res = tokio::select! {
                _ = cancel_token.cancelled() => {
                    stopped_early = true;
                    break;
                }
                res = stdout.read_exact(&mut rgb) => res,
            };

            match read_res {
                Ok(_) => {
                    let frame = DecodedVideoFrame {
                        pts_ms: frame_idx.saturating_mul(step_ms),
                        width: out_w,
                        height: out_h,
                        rgb,
                    };
                    frame_idx += 1;
                    let send_ok = tokio::select! {
                        _ = cancel_token.cancelled() => false,
                        res = tx.send(frame) => res.is_ok(),
                    };
                    if !send_ok {
                        stopped_early = true;
                        break;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    recycle_frame_buf(recycle_pool.as_ref(), rgb);
                    break;
                }
                Err(e) => {
                    recycle_frame_buf(recycle_pool.as_ref(), rgb);
                    read_err = Some(format!("ffmpeg stdout read failed: {e}"));
                    stopped_early = true;
                    break;
                }
            }
        }

        if stopped_early {
            let _ = child.kill().await;
        }
        let status = child
            .wait()
            .await
            .map_err(|e| format!("ffmpeg wait failed: {e}"))?;
        let stderr_text = match stderr_handle {
            Some(handle) => handle.await.unwrap_or_default(),
            None => String::new(),
        };

        if let Some(err) = read_err {
            return Err(err);
        }
        if !stopped_early && !status.success() {
            return Err(format!(
                "ffmpeg frame decode exited {:?}: {}",
                status.code(),
                stderr_text
            ));
        }
        Ok(())
    }

    async fn decode_single_frame(
        &self,
        ffmpeg_bin: &Path,
        ffprobe_bin: &Path,
        video_path: &Path,
        pts_ms: u64,
    ) -> std::result::Result<Option<DecodedVideoFrame>, String> {
        let probe = self
            .cached_probe(ffprobe_bin, video_path)
            .await
            .map_err(|e| format!("probe before keyframe decode failed: {e}"))?;
        let (out_w, out_h) = scaled_even_dims(probe.width, probe.height, KEYFRAME_MAX_DIM);
        let ts_sec = pts_ms as f64 / 1000.0;
        let output = hidden_command(ffmpeg_bin)
            .args(["-v", "error", "-ss", &format!("{ts_sec:.3}"), "-i"])
            .arg(video_path)
            .args([
                "-frames:v",
                "1",
                "-vf",
                &format!("scale={out_w}:{out_h}"),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ])
            .output()
            .await
            .map_err(|e| format!("ffmpeg keyframe decode failed: {e}"))?;

        if !output.status.success() {
            return Err(format!(
                "ffmpeg keyframe decode exited {:?}: {}",
                output.status.code(),
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }

        let frame_bytes = (out_w as usize)
            .checked_mul(out_h as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| "keyframe dimensions overflow".to_string())?;
        if output.stdout.len() < frame_bytes {
            return Ok(None);
        }

        Ok(Some(DecodedVideoFrame {
            pts_ms,
            width: out_w,
            height: out_h,
            rgb: output.stdout[..frame_bytes].to_vec(),
        }))
    }
}

fn is_terminal_stage(stage: JobStage) -> bool {
    matches!(
        stage,
        JobStage::Completed | JobStage::Failed | JobStage::Cancelled
    )
}

struct JobEntry {
    status: JobStatus,
    token: CancellationToken,
    terminal_emitted: bool,
    created_seq: u64,
}

#[derive(Clone)]
struct SchedulerInner {
    repo: StorageRepo,
    secrets: Arc<dyn SecretStore>,
    data_dir: PathBuf,
    catalog: Arc<RoleModelCatalog>,
    ffmpeg_bin: PathBuf,
    ffprobe_bin: PathBuf,
    custom_dory_llama_bin: Option<PathBuf>,
    gpu_semaphore: Arc<Semaphore>,
    tx: broadcast::Sender<JobEvent>,
    jobs: Arc<Mutex<HashMap<String, JobEntry>>>,
    next_job_seq: Arc<std::sync::atomic::AtomicU64>,
    session_locks: Arc<Mutex<HashMap<String, Arc<AsyncMutex<()>>>>>,
    bpose_cache: crate::state::BposeCache,
    detector_factory: Arc<dyn PoseDetectorFactory>,
    coach_factory: Arc<dyn CoachProviderFactory>,
    media_pipeline: Arc<dyn MediaPipeline>,
}

#[derive(Clone)]
pub struct JobRuntimeOverrides {
    pub ffmpeg_bin: PathBuf,
    pub ffprobe_bin: PathBuf,
    pub custom_dory_llama_bin: Option<PathBuf>,
}

#[derive(Clone)]
pub struct JobScheduler {
    inner: SchedulerInner,
}

impl JobScheduler {
    pub fn new(
        repo: StorageRepo,
        secrets: Arc<dyn SecretStore>,
        data_dir: PathBuf,
        catalog: Arc<RoleModelCatalog>,
    ) -> Self {
        Self::new_with_session_locks(
            repo,
            secrets,
            data_dir,
            catalog,
            Arc::new(Mutex::new(HashMap::new())),
        )
    }

    pub(crate) fn new_with_session_locks(
        repo: StorageRepo,
        secrets: Arc<dyn SecretStore>,
        data_dir: PathBuf,
        catalog: Arc<RoleModelCatalog>,
        session_locks: Arc<Mutex<HashMap<String, Arc<AsyncMutex<()>>>>>,
    ) -> Self {
        let (tx, _) = broadcast::channel(BROADCAST_CAPACITY);
        Self {
            inner: SchedulerInner {
                repo,
                secrets,
                data_dir: data_dir.clone(),
                catalog,
                ffmpeg_bin: PathBuf::from("ffmpeg"),
                ffprobe_bin: PathBuf::from("ffprobe"),
                custom_dory_llama_bin: None,
                gpu_semaphore: Arc::new(Semaphore::new(1)),
                tx,
                jobs: Arc::new(Mutex::new(HashMap::new())),
                next_job_seq: Arc::new(std::sync::atomic::AtomicU64::new(1)),
                session_locks,
                bpose_cache: Arc::new(Mutex::new(Vec::new())),
                detector_factory: Arc::new(DefaultPoseDetectorFactory {
                    data_dir: data_dir.clone(),
                }),
                coach_factory: Arc::new(DefaultCoachProviderFactory { data_dir }),
                media_pipeline: Arc::new(DefaultMediaPipeline::default()),
            },
        }
    }

    pub(crate) fn share_session_locks(
        &mut self,
        session_locks: Arc<Mutex<HashMap<String, Arc<AsyncMutex<()>>>>>,
    ) {
        self.inner.session_locks = session_locks;
    }

    pub(crate) fn share_bpose_cache(&mut self, cache: crate::state::BposeCache) {
        self.inner.bpose_cache = cache;
    }

    pub fn with_media_bins(
        mut self,
        ffmpeg_bin: PathBuf,
        ffprobe_bin: PathBuf,
        custom_dory_llama_bin: Option<PathBuf>,
    ) -> Self {
        self.inner.ffmpeg_bin = ffmpeg_bin;
        self.inner.ffprobe_bin = ffprobe_bin;
        self.inner.custom_dory_llama_bin = custom_dory_llama_bin;
        self
    }

    pub fn with_detector_factory(mut self, factory: Arc<dyn PoseDetectorFactory>) -> Self {
        self.inner.detector_factory = factory;
        self
    }

    pub fn with_coach_factory(mut self, factory: Arc<dyn CoachProviderFactory>) -> Self {
        self.inner.coach_factory = factory;
        self
    }

    pub fn with_media_pipeline(mut self, pipeline: Arc<dyn MediaPipeline>) -> Self {
        self.inner.media_pipeline = pipeline;
        self
    }

    pub fn subscribe(&self) -> broadcast::Receiver<JobEvent> {
        self.inner.tx.subscribe()
    }

    pub fn emit_external_event(&self, event: JobEvent) {
        let _ = self.inner.tx.send(event);
    }

    pub fn get_job(&self, job_id: &str) -> Option<JobStatus> {
        self.inner
            .jobs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(job_id)
            .map(|e| e.status.clone())
    }

    pub fn list_jobs(&self, session_id: Option<&str>, active_only: bool) -> Vec<JobStatus> {
        let jobs = self.inner.jobs.lock().unwrap_or_else(|p| p.into_inner());
        let mut entries: Vec<&JobEntry> = jobs
            .values()
            .filter(|e| {
                if let Some(sid) = session_id {
                    if e.status.session_id != sid {
                        return false;
                    }
                }
                !(active_only && is_terminal_stage(e.status.stage))
            })
            .collect();
        entries.sort_by(|a, b| {
            let a_terminal = is_terminal_stage(a.status.stage);
            let b_terminal = is_terminal_stage(b.status.stage);
            a_terminal
                .cmp(&b_terminal)
                .then_with(|| b.created_seq.cmp(&a.created_seq))
        });
        entries.into_iter().map(|e| e.status.clone()).collect()
    }

    pub fn snapshot_events(
        &self,
        session_id: Option<&str>,
        job_id: Option<&str>,
    ) -> Vec<JobEvent> {
        let jobs = self.inner.jobs.lock().unwrap_or_else(|p| p.into_inner());
        let mut entries: Vec<&JobEntry> = jobs
            .values()
            .filter(|e| {
                if let Some(sid) = session_id {
                    if e.status.session_id != sid {
                        return false;
                    }
                }
                if let Some(jid) = job_id {
                    if e.status.job_id != jid {
                        return false;
                    }
                }
                true
            })
            .collect();
        entries.sort_by_key(|e| e.created_seq);
        entries
            .into_iter()
            .map(|e| JobEvent {
                job_id: e.status.job_id.clone(),
                session_id: e.status.session_id.clone(),
                stage: e.status.stage,
                progress_pct: e.status.progress_pct,
                eta_sec: e.status.eta_sec,
                message: e.status.message.clone(),
            })
            .collect()
    }

    pub fn cancel(&self, job_id: &str) -> bool {
        let token = {
            let mut jobs = self.inner.jobs.lock().unwrap_or_else(|p| p.into_inner());
            let Some(entry) = jobs.get_mut(job_id) else {
                return false;
            };
            if entry.terminal_emitted || entry.status.cancelled {
                return false;
            }
            entry.status.cancelled = true;
            entry.token.clone()
        };
        token.cancel();
        true
    }

    pub fn enqueue_analyze(&self, session_id: impl Into<String>, opts: AnalyzeOptions) -> String {
        self.enqueue_analyze_with_runtime(session_id, opts, None)
    }

    pub(crate) fn enqueue_analyze_with_runtime(
        &self,
        session_id: impl Into<String>,
        opts: AnalyzeOptions,
        runtime: Option<JobRuntimeOverrides>,
    ) -> String {
        let session_id = session_id.into();
        let (job_id, token) = self.register_job(&session_id, "analyze");
        let ctx = self.inner.clone();
        let job_id_task = job_id.clone();
        tokio::spawn(async move {
            run_analyze_job(ctx, job_id_task, session_id, opts, runtime, token).await;
        });
        job_id
    }

    pub fn enqueue_recoach(
        &self,
        session_id: impl Into<String>,
        provider_id: Option<String>,
        model_name: Option<String>,
        inference_params: Option<Value>,
    ) -> String {
        self.enqueue_recoach_with_runtime(
            session_id,
            provider_id,
            model_name,
            inference_params,
            false,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_recoach_with_runtime(
        &self,
        session_id: impl Into<String>,
        provider_id: Option<String>,
        model_name: Option<String>,
        inference_params: Option<Value>,
        cloud_consent_granted: bool,
        use_english_glossary: bool,
        runtime: Option<JobRuntimeOverrides>,
    ) -> String {
        let session_id = session_id.into();
        let (job_id, token) = self.register_job(&session_id, "recoach");
        let ctx = self.inner.clone();
        let job_id_task = job_id.clone();
        tokio::spawn(async move {
            run_recoach_job(
                ctx,
                job_id_task,
                session_id,
                provider_id,
                model_name,
                inference_params,
                cloud_consent_granted,
                use_english_glossary,
                runtime,
                token,
            )
            .await;
        });
        job_id
    }

    fn register_job(&self, session_id: &str, kind: &str) -> (String, CancellationToken) {
        let job_id = Uuid::new_v4().to_string();
        let token = CancellationToken::new();
        let status = JobStatus {
            job_id: job_id.clone(),
            session_id: session_id.to_string(),
            kind: kind.to_string(),
            stage: JobStage::Queued,
            progress_pct: 0.0,
            eta_sec: None,
            message: "작업 대기열에 등록되었습니다.".to_string(),
            cancelled: false,
        };
        {
            let created_seq = self
                .inner
                .next_job_seq
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut jobs = self.inner.jobs.lock().unwrap_or_else(|p| p.into_inner());
            jobs.insert(
                job_id.clone(),
                JobEntry {
                    status,
                    token: token.clone(),
                    terminal_emitted: false,
                    created_seq,
                },
            );
        }
        let _ = self.inner.tx.send(JobEvent {
            job_id: job_id.clone(),
            session_id: session_id.to_string(),
            stage: JobStage::Queued,
            progress_pct: 0.0,
            eta_sec: None,
            message: "작업 대기열에 등록되었습니다.".to_string(),
        });
        (job_id, token)
    }
}

async fn lock_session(ctx: &SchedulerInner, session_id: &str) -> OwnedMutexGuard<()> {
    let mutex = {
        let mut map = ctx.session_locks.lock().unwrap_or_else(|p| p.into_inner());
        map.entry(session_id.to_string())
            .or_insert_with(|| Arc::new(AsyncMutex::new(())))
            .clone()
    };
    mutex.lock_owned().await
}

fn emit_stage(
    ctx: &SchedulerInner,
    job_id: &str,
    session_id: &str,
    stage: JobStage,
    progress_pct: f32,
    eta_sec: Option<u32>,
    message: impl Into<String>,
) {
    let message = message.into();
    let should_emit = {
        let mut jobs = ctx.jobs.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = jobs.get_mut(job_id) {
            if entry.terminal_emitted || entry.status.cancelled {
                false
            } else {
                entry.status.stage = stage;
                entry.status.progress_pct = progress_pct;
                entry.status.eta_sec = eta_sec;
                entry.status.message = message.clone();
                true
            }
        } else {
            false
        }
    };
    if should_emit {
        let _ = ctx.tx.send(JobEvent {
            job_id: job_id.to_string(),
            session_id: session_id.to_string(),
            stage,
            progress_pct,
            eta_sec,
            message,
        });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DbStatusPolicy {
    QueuedAnalyze,
    ActiveAnalyze,
    Recoach,
}

async fn finish_job(
    ctx: &SchedulerInner,
    job_id: &str,
    session_id: &str,
    stage: JobStage,
    progress_pct: f32,
    message: impl Into<String>,
    policy: DbStatusPolicy,
) {
    let message = message.into();
    let outcome = {
        let mut jobs = ctx.jobs.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = jobs.get_mut(job_id) {
            if entry.terminal_emitted {
                None
            } else {
                // Close race where cancel() ran concurrently while a stage was finalizing.
                let (eff_stage, eff_msg) = if entry.status.cancelled && stage != JobStage::Cancelled
                {
                    (JobStage::Cancelled, "작업이 취소되었습니다.".to_string())
                } else {
                    (stage, message)
                };
                entry.terminal_emitted = true;
                entry.status.stage = eff_stage;
                entry.status.progress_pct = progress_pct;
                entry.status.eta_sec = Some(0);
                entry.status.message = eff_msg.clone();
                if eff_stage == JobStage::Cancelled {
                    entry.status.cancelled = true;
                }
                Some((eff_stage, eff_msg))
            }
        } else {
            None
        }
    };
    if let Some((eff_stage, eff_msg)) = outcome {
        let target_status = match eff_stage {
            JobStage::Completed => "completed",
            JobStage::Cancelled => "cancelled",
            JobStage::Failed => "failed",
            _ => "failed",
        };
        let _ = apply_terminal_session_status(&ctx.repo, session_id, target_status, policy).await;
        let _ = ctx.tx.send(JobEvent {
            job_id: job_id.to_string(),
            session_id: session_id.to_string(),
            stage: eff_stage,
            progress_pct,
            eta_sec: Some(0),
            message: eff_msg,
        });
    }
}

async fn mark_session_queued_if_idle(
    repo: &StorageRepo,
    session_id: &str,
) -> boxing_storage::Result<()> {
    sqlx::query(
        "UPDATE sparring_sessions SET status = 'queued' WHERE id = ? AND tenant_id = ? AND status NOT IN ('analyzing', 'completed')",
    )
    .bind(session_id)
    .bind(DEFAULT_TENANT_ID)
    .execute(repo.pool())
    .await?;
    Ok(())
}

async fn update_session_status(
    repo: &StorageRepo,
    session_id: &str,
    status: &str,
) -> boxing_storage::Result<()> {
    sqlx::query("UPDATE sparring_sessions SET status = ? WHERE id = ? AND tenant_id = ?")
        .bind(status)
        .bind(session_id)
        .bind(DEFAULT_TENANT_ID)
        .execute(repo.pool())
        .await?;
    Ok(())
}

async fn apply_terminal_session_status(
    repo: &StorageRepo,
    session_id: &str,
    status: &str,
    policy: DbStatusPolicy,
) -> boxing_storage::Result<()> {
    let sql = match (policy, status) {
        (DbStatusPolicy::QueuedAnalyze, _) => {
            "UPDATE sparring_sessions SET status = ? WHERE id = ? AND tenant_id = ? AND status IN ('registered', 'queued')"
        }
        (DbStatusPolicy::ActiveAnalyze, _) => {
            "UPDATE sparring_sessions SET status = ? WHERE id = ? AND tenant_id = ? AND status = 'analyzing'"
        }
        (DbStatusPolicy::Recoach, "completed") => {
            "UPDATE sparring_sessions SET status = ? WHERE id = ? AND tenant_id = ? AND status != 'analyzing'"
        }
        (DbStatusPolicy::Recoach, _) => {
            "UPDATE sparring_sessions SET status = ? WHERE id = ? AND tenant_id = ? AND status NOT IN ('analyzing', 'completed')"
        }
    };
    sqlx::query(sql)
        .bind(status)
        .bind(session_id)
        .bind(DEFAULT_TENANT_ID)
        .execute(repo.pool())
        .await?;
    Ok(())
}

fn scope_rounds_to_session(session_id: &str, rounds: Vec<RoundSegment>) -> Vec<RoundSegment> {
    let prefix = safe_path_segment(session_id);
    let mut seen_ids = HashSet::with_capacity(rounds.len());
    rounds
        .into_iter()
        .enumerate()
        .map(|(idx, mut r)| {
            let mut candidate = format!("{prefix}-round-{}", r.round_number);
            if !seen_ids.insert(candidate.clone()) {
                candidate = format!("{prefix}-round-{}-{}", r.round_number, idx + 1);
                seen_ids.insert(candidate.clone());
            }
            r.id = candidate;
            r
        })
        .collect()
}

fn safe_path_segment(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        Uuid::new_v4().to_string()
    } else {
        cleaned
    }
}

fn parse_calibration(session: &SessionRow) -> std::result::Result<Option<RingCalibration>, String> {
    match session.calibration_json.as_deref().map(str::trim) {
        Some(raw) if !raw.is_empty() => serde_json::from_str::<RingCalibration>(raw)
            .map(Some)
            .map_err(|e| format!("invalid calibration_json: {e}")),
        _ => Ok(None),
    }
}

fn event_priority(ev: &KeyEvent) -> u8 {
    match (ev.event_type.as_str(), ev.severity.as_str()) {
        ("guard_drop", "high") => 7,
        ("near_exchange", _) => 6,
        ("combo", _) => 5,
        ("slip_weave", _) => 4,
        ("recoil_delay", "high") => 3,
        ("corner_trapped", _) => 2,
        ("guard_drop", _) | ("recoil_delay", _) => 1,
        ("punch", _) => 1,
        _ => match ev.severity.as_str() {
            "high" => 3,
            "medium" | "warn" => 2,
            "strength" => 1,
            _ => 0,
        },
    }
}

fn select_keyframe_events(events: &[KeyEvent], limit: usize) -> Vec<usize> {
    if limit == 0 || events.is_empty() {
        return Vec::new();
    }
    const MIN_SPACING_MS: u64 = 4_000;

    let cmp_idx = |&a: &usize, &b: &usize| {
        let ea = &events[a];
        let eb = &events[b];
        event_priority(eb)
            .cmp(&event_priority(ea))
            .then_with(|| eb.metric_value.total_cmp(&ea.metric_value))
            .then_with(|| ea.peak_ms.cmp(&eb.peak_ms))
    };

    let mut red_idxs: Vec<usize> = events
        .iter()
        .enumerate()
        .filter_map(|(i, e)| (e.corner == Corner::Red).then_some(i))
        .collect();
    let mut blue_idxs: Vec<usize> = events
        .iter()
        .enumerate()
        .filter_map(|(i, e)| (e.corner == Corner::Blue).then_some(i))
        .collect();
    red_idxs.sort_by(cmp_idx);
    blue_idxs.sort_by(cmp_idx);

    let mut chosen: Vec<usize> = Vec::with_capacity(limit);
    let mut used = vec![false; events.len()];
    let mut seen_rounds: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut red_times: Vec<u64> = Vec::new();
    let mut blue_times: Vec<u64> = Vec::new();

    let pick_next = |pool: &[usize],
                     used: &[bool],
                     times: &[u64],
                     seen_rounds: &std::collections::HashSet<&str>,
                     prefer_new_round: bool,
                     enforce_spacing: bool|
     -> Option<usize> {
        pool.iter().copied().find(|&idx| {
            if used[idx] {
                return false;
            }
            let ev = &events[idx];
            if prefer_new_round && seen_rounds.contains(ev.round_id.as_str()) {
                return false;
            }
            if enforce_spacing && times.iter().any(|&t| t.abs_diff(ev.peak_ms) < MIN_SPACING_MS) {
                return false;
            }
            true
        })
    };

    // Pass 1: Interleave Red/Blue across distinct rounds with >= 4s per-corner spacing.
    // Pass 2: Interleave Red/Blue with >= 4s per-corner spacing regardless of round.
    // Pass 3: Relax spacing to fill remaining slots.
    for (prefer_new_round, enforce_spacing) in [(true, true), (false, true), (false, false)] {
        let mut made_progress = true;
        while chosen.len() < limit && made_progress {
            made_progress = false;
            for is_red in [true, false] {
                if chosen.len() >= limit {
                    break;
                }
                let (pool, times) = if is_red {
                    (&red_idxs, &mut red_times)
                } else {
                    (&blue_idxs, &mut blue_times)
                };
                if let Some(idx) = pick_next(
                    pool,
                    &used,
                    times,
                    &seen_rounds,
                    prefer_new_round,
                    enforce_spacing,
                ) {
                    used[idx] = true;
                    times.push(events[idx].peak_ms);
                    seen_rounds.insert(events[idx].round_id.as_str());
                    chosen.push(idx);
                    made_progress = true;
                }
            }
        }
    }

    chosen
}

fn scale_pose_frame(pose: &PoseFrame, from_dims: (u32, u32), to_dims: (u32, u32)) -> PoseFrame {
    if from_dims == to_dims
        || from_dims.0 == 0
        || from_dims.1 == 0
        || to_dims.0 == 0
        || to_dims.1 == 0
    {
        return pose.clone();
    }
    let sx = to_dims.0 as f32 / from_dims.0 as f32;
    let sy = to_dims.1 as f32 / from_dims.1 as f32;
    let mut scaled = pose.clone();
    for person in &mut scaled.persons {
        person.bbox = [
            person.bbox[0] * sx,
            person.bbox[1] * sy,
            person.bbox[2] * sx,
            person.bbox[3] * sy,
        ];
        for kp in &mut person.kpts {
            kp.x *= sx;
            kp.y *= sy;
        }
        for kp in &mut person.smooth_kpts {
            kp.x *= sx;
            kp.y *= sy;
        }
    }
    scaled
}

fn compute_tracking_progress(
    processed_frames: u64,
    expected_frames: u64,
    elapsed_secs: f64,
) -> (f32, Option<u32>, String) {
    if expected_frames > 0 {
        let frac = (processed_frames as f64 / expected_frames as f64).clamp(0.0, 0.99);
        let pct = 45.0 + (frac as f32) * 19.0;
        let eta = if processed_frames >= 5 && elapsed_secs >= 0.5 {
            let rate = processed_frames as f64 / elapsed_secs;
            if rate > 0.0 {
                let remaining = expected_frames.saturating_sub(processed_frames) as f64;
                Some((remaining / rate).ceil() as u32)
            } else {
                None
            }
        } else {
            None
        };
        (
            pct,
            eta,
            format!("선수 포즈 추적 중 ({processed_frames}/{expected_frames} 프레임)"),
        )
    } else {
        (
            45.0,
            None,
            format!("선수 포즈 추적 중 ({processed_frames} 프레임)"),
        )
    }
}

async fn run_analyze_job(
    ctx: SchedulerInner,
    job_id: String,
    session_id: String,
    opts: AnalyzeOptions,
    runtime: Option<JobRuntimeOverrides>,
    token: CancellationToken,
) {
    let _ = mark_session_queued_if_idle(&ctx.repo, &session_id).await;

    let _gpu_permit = tokio::select! {
        _ = token.cancelled() => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Cancelled,
                0.0,
                "대기 중 작업이 취소되었습니다.",
                DbStatusPolicy::QueuedAnalyze,
            )
            .await;
            return;
        }
        permit = ctx.gpu_semaphore.clone().acquire_owned() => {
            match permit {
                Ok(p) => p,
                Err(_) => {
                    finish_job(
                        &ctx,
                        &job_id,
                        &session_id,
                        JobStage::Failed,
                        0.0,
                        "GPU 스케줄러가 종료되었습니다.",
                        DbStatusPolicy::QueuedAnalyze,
                    )
                    .await;
                    return;
                }
            }
        }
    };

    if token.is_cancelled() {
        finish_job(
            &ctx,
            &job_id,
            &session_id,
            JobStage::Cancelled,
            0.0,
            "작업이 취소되었습니다.",
            DbStatusPolicy::QueuedAnalyze,
        )
        .await;
        return;
    }

    let _ = update_session_status(&ctx.repo, &session_id, "analyzing").await;

    let ffmpeg_bin = runtime
        .as_ref()
        .map(|r| r.ffmpeg_bin.clone())
        .unwrap_or_else(|| {
            crate::state::resolve_effective_media_bin(&ctx.data_dir, &ctx.ffmpeg_bin, "ffmpeg")
        });
    let ffprobe_bin = runtime
        .as_ref()
        .map(|r| r.ffprobe_bin.clone())
        .unwrap_or_else(|| {
            crate::state::resolve_effective_media_bin(&ctx.data_dir, &ctx.ffprobe_bin, "ffprobe")
        });
    let custom_dory = runtime
        .as_ref()
        .and_then(|r| r.custom_dory_llama_bin.clone())
        .or_else(|| ctx.custom_dory_llama_bin.clone());

    let session = match ctx.repo.get_session(&session_id).await {
        Ok(Some(s)) => s,
        Ok(None) => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Failed,
                0.0,
                format!("세션을 찾을 수 없습니다: {session_id}"),
                DbStatusPolicy::ActiveAnalyze,
            )
            .await;
            return;
        }
        Err(e) => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Failed,
                0.0,
                format!("세션 조회 실패: {e}"),
                DbStatusPolicy::ActiveAnalyze,
            )
            .await;
            return;
        }
    };

    if let Err(err) = validate_no_parent_traversal(&session.video_path, "INVALID_VIDEO_PATH") {
        finish_job(
            &ctx,
            &job_id,
            &session_id,
            JobStage::Failed,
            0.0,
            err.message,
            DbStatusPolicy::ActiveAnalyze,
        )
        .await;
        return;
    }
    let video_path = PathBuf::from(&session.video_path);
    let videos_dir = ctx.data_dir.join("videos");
    if let Err(err) = validate_regular_file_not_symlink(
        &video_path,
        Some(&videos_dir),
        "INVALID_VIDEO_PATH",
        "VIDEO_MISSING",
        "Video file",
    )
    .await
    {
        finish_job(
            &ctx,
            &job_id,
            &session_id,
            JobStage::Failed,
            0.0,
            err.message,
            DbStatusPolicy::ActiveAnalyze,
        )
        .await;
        return;
    }

    let calib = match parse_calibration(&session) {
        Ok(c) => c,
        Err(msg) => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Failed,
                0.0,
                msg,
                DbStatusPolicy::ActiveAnalyze,
            )
            .await;
            return;
        }
    };

    // Stage 1: Probe / optional Proxy + Audio extraction.
    emit_stage(
        &ctx,
        &job_id,
        &session_id,
        JobStage::ExtractingAudio,
        10.0,
        None,
        "영상 정보 확인 및 오디오 추출 중",
    );

    let probe_info = tokio::select! {
        _ = token.cancelled() => {
            finish_job(&ctx, &job_id, &session_id, JobStage::Cancelled, 10.0, "작업이 취소되었습니다.", DbStatusPolicy::ActiveAnalyze).await;
            return;
        }
        res = ctx.media_pipeline.probe(&ffprobe_bin, &video_path) => res.ok(),
    };

    let duration_ms = probe_info
        .as_ref()
        .map(|p| p.duration_ms)
        .filter(|&d| d > 0)
        .unwrap_or(session.duration_ms);
    let fps = probe_info
        .as_ref()
        .map(|p| p.fps)
        .filter(|&f| f.is_finite() && f > 0.0)
        .unwrap_or(if session.fps > 0.0 {
            session.fps
        } else {
            DEFAULT_SAMPLE_FPS
        });
    let width = probe_info
        .as_ref()
        .map(|p| p.width)
        .filter(|&w| w > 0)
        .unwrap_or(session.width);
    let height = probe_info
        .as_ref()
        .map(|p| p.height)
        .filter(|&h| h > 0)
        .unwrap_or(session.height);

    if probe_info.is_some() && (duration_ms > 0 || width > 0) {
        let _ = ctx
            .repo
            .update_session_media_meta(&session_id, duration_ms, fps, width, height)
            .await;
    }

    let should_proxy = opts.generate_proxy.unwrap_or(false)
        || probe_info.as_ref().is_some_and(|p| p.needs_proxy);
    if should_proxy && session.proxy_path.is_none() {
        let proxy_path = videos_dir.join(format!("{}_proxy.mp4", safe_path_segment(&session_id)));
        let transcode_res = tokio::select! {
            _ = token.cancelled() => {
                finish_job(&ctx, &job_id, &session_id, JobStage::Cancelled, 10.0, "작업이 취소되었습니다.", DbStatusPolicy::ActiveAnalyze).await;
                return;
            }
            res = ctx.media_pipeline.transcode_proxy(&ffmpeg_bin, &video_path, &proxy_path) => res,
        };
        if transcode_res.is_ok() {
            let proxy_str = proxy_path.to_string_lossy().to_string();
            let _ = ctx
                .repo
                .update_session_video_path(&session_id, &session.video_path, Some(&proxy_str))
                .await;
        }
    }

    let has_audio = probe_info
        .as_ref()
        .is_none_or(|p| p.audio_codec.is_some());
    let pcm = if has_audio {
        match tokio::select! {
            _ = token.cancelled() => {
                finish_job(&ctx, &job_id, &session_id, JobStage::Cancelled, 10.0, "작업이 취소되었습니다.", DbStatusPolicy::ActiveAnalyze).await;
                return;
            }
            res = ctx.media_pipeline.extract_audio_pcm(&ffmpeg_bin, &video_path) => res,
        } {
            Ok(samples) => samples,
            Err(msg) => {
                let lower = msg.to_ascii_lowercase();
                if lower.contains("does not contain any stream")
                    || lower.contains("matches no streams")
                {
                    Vec::new()
                } else {
                    let friendly = if lower.contains("program not found")
                        || lower.contains("cannot find the file")
                        || lower.contains("os error 2")
                        || lower.contains("no such file")
                    {
                        "FFmpeg가 설치되어 있지 않습니다. '필수 구성 자동 설치' 버튼을 누르거나 'AI·런타임 설정'에서 ffmpeg-win-x64를 원클릭 설치해 주세요.".to_string()
                    } else {
                        format!("오디오 추출 실패: {msg}")
                    };
                    finish_job(
                        &ctx,
                        &job_id,
                        &session_id,
                        JobStage::Failed,
                        10.0,
                        friendly,
                        DbStatusPolicy::ActiveAnalyze,
                    )
                    .await;
                    return;
                }
            }
        }
    } else {
        Vec::new()
    };

    if token.is_cancelled() {
        finish_job(
            &ctx,
            &job_id,
            &session_id,
            JobStage::Cancelled,
            10.0,
            "작업이 취소되었습니다.",
            DbStatusPolicy::ActiveAnalyze,
        )
        .await;
        return;
    }

    // Stage 2: Round bell detection.
    emit_stage(
        &ctx,
        &job_id,
        &session_id,
        JobStage::DetectingRounds,
        25.0,
        None,
        "라운드 부저 신호 분석 중",
    );

    let detected_rounds = match tokio::task::spawn_blocking(move || {
        let buzzers = detect_buzzers(&pcm, AUDIO_SAMPLE_RATE_HZ, None);
        segment_rounds(&buzzers, &[], duration_ms)
    })
    .await
    {
        Ok(r) => r,
        Err(e) => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Failed,
                25.0,
                format!("라운드 탐지 작업 오류: {e}"),
                DbStatusPolicy::ActiveAnalyze,
            )
            .await;
            return;
        }
    };

    let rounds = if !detected_rounds.is_empty() {
        scope_rounds_to_session(&session_id, detected_rounds)
    } else {
        let existing = ctx.repo.list_rounds(&session_id).await.unwrap_or_default();
        if !existing.is_empty() {
            existing
        } else if duration_ms > 0 {
            scope_rounds_to_session(
                &session_id,
                vec![RoundSegment {
                    id: "round-1".to_string(),
                    round_number: 1,
                    label: "1라운드".to_string(),
                    start_ms: 0,
                    end_ms: duration_ms,
                    is_partial: false,
                    detect_source: "fallback".to_string(),
                    confidence: 0.3,
                    corner_swapped: false,
                }],
            )
        } else {
            Vec::new()
        }
    };

    if token.is_cancelled() {
        finish_job(
            &ctx,
            &job_id,
            &session_id,
            JobStage::Cancelled,
            25.0,
            "작업이 취소되었습니다.",
            DbStatusPolicy::ActiveAnalyze,
        )
        .await;
        return;
    }

    // Stage 3: Streaming frame decode -> spawn_blocking PoseDetector with explicit drop(detector) BEFORE LLM pass.
    emit_stage(
        &ctx,
        &job_id,
        &session_id,
        JobStage::TrackingPose,
        45.0,
        None,
        "선수 포즈 추적 및 트래킹 중",
    );

    let sample_fps = opts.sample_fps.unwrap_or(DEFAULT_SAMPLE_FPS);
    let expected_frames = if duration_ms > 0 && sample_fps.is_finite() && sample_fps > 0.0 {
        ((duration_ms as f64 / 1000.0) * f64::from(sample_fps))
            .round()
            .max(1.0) as u64
    } else {
        0
    };
    let decode_max_dim = ctx
        .detector_factory
        .preferred_decode_max_dim(&session, &opts);
    let recycle_pool: FrameBufferPool =
        Arc::new(Mutex::new(Vec::with_capacity(FRAME_BUFFER_POOL_MAX)));
    let (frame_tx, frame_rx) = mpsc::channel::<DecodedVideoFrame>(12);
    let media_pipeline = ctx.media_pipeline.clone();
    let ffmpeg_for_stream = ffmpeg_bin.clone();
    let ffprobe_for_stream = ffprobe_bin.clone();
    let video_for_stream = video_path.clone();
    let cancel_for_stream = token.clone();
    let pool_for_stream = recycle_pool.clone();
    let stream_task = tokio::spawn(async move {
        media_pipeline
            .stream_frames_optimized(
                &ffmpeg_for_stream,
                &ffprobe_for_stream,
                &video_for_stream,
                sample_fps,
                decode_max_dim,
                Some(pool_for_stream),
                cancel_for_stream,
                frame_tx,
            )
            .await
    });

    let detector_factory = ctx.detector_factory.clone();
    let session_for_pose = session.clone();
    let opts_for_pose = opts.clone();
    let calib_for_pose = calib.clone();
    let token_for_pose = token.clone();
    let ctx_for_pose = ctx.clone();
    let job_id_for_pose = job_id.clone();
    let session_id_for_pose = session_id.clone();

    let blocking_pose = tokio::task::spawn_blocking(move || {
        fn empty_embed() -> AppearanceEmbed {
            AppearanceEmbed {
                head_lab: Vec::new(),
                legs_lab: Vec::new(),
                gloves_lab: Vec::new(),
                torso_lab: Vec::new(),
                height_ratio: 0.0,
            }
        }

        fn extract_high_conf_embeds(
            rgb: &[u8],
            width: u32,
            height: u32,
            dets: &[DetectedPerson],
        ) -> Vec<AppearanceEmbed> {
            dets.iter()
                .map(|p| {
                    if p.conf >= REID_EXTRACT_CONF_MIN {
                        extract_appearance_embed(rgb, width, height, p)
                    } else {
                        empty_embed()
                    }
                })
                .collect()
        }

        let mut detectors = detector_factory.create_worker_pool(&session_for_pose, &opts_for_pose)?;
        if detectors.is_empty() {
            return Err("pose detector worker pool returned zero detectors".to_string());
        }
        let model_id = opts_for_pose
            .pose_model_id
            .clone()
            .unwrap_or_else(|| detectors[0].model_id().to_string());
        let mut tracker = FighterTracker::new();
        let mut pose_frames = Vec::new();
        let mut frame_embeds: Vec<Vec<Option<AppearanceEmbed>>> = Vec::new();
        let mut pose_dims: Option<(u32, u32)> = None;
        let mut cancelled = false;
        let mut detect_err = None;
        let pose_started = std::time::Instant::now();
        let mut last_progress_emit = pose_started;

        if detectors.len() == 1 {
            let mut detector = detectors.pop().expect("len checked == 1");
            let mut frame_rx = frame_rx;
            let mut frame_idx = 0u32;
            while let Some(frame) = frame_rx.blocking_recv() {
                if token_for_pose.is_cancelled() {
                    recycle_frame_buf(Some(&recycle_pool), frame.rgb);
                    cancelled = true;
                    break;
                }
                if pose_dims.is_none() && frame.width > 0 && frame.height > 0 {
                    pose_dims = Some((frame.width, frame.height));
                }
                let mut dets = match detector.detect(&frame.rgb, frame.width, frame.height) {
                    Ok(d) => d,
                    Err(e) => {
                        recycle_frame_buf(Some(&recycle_pool), frame.rgb);
                        detect_err = Some(format!("pose detection failed: {e}"));
                        break;
                    }
                };
                if let Some(c) = calib_for_pose.as_ref() {
                    let frame_calib = c.to_pixel_space(frame.width, frame.height);
                    dets = filter_inside_ring(dets, &frame_calib.corners);
                }
                let embeds = extract_high_conf_embeds(&frame.rgb, frame.width, frame.height, &dets);
                recycle_frame_buf(Some(&recycle_pool), frame.rgb);
                let (tracked, tracked_embeds) =
                    tracker.step_with_embeds(frame_idx, frame.pts_ms, dets, &embeds);
                pose_frames.push(PoseFrame {
                    pts_ms: frame.pts_ms,
                    frame_idx,
                    persons: tracked,
                });
                frame_embeds.push(tracked_embeds);
                frame_idx = frame_idx.saturating_add(1);
                if last_progress_emit.elapsed() >= std::time::Duration::from_millis(750) {
                    let (pct, eta, msg) = compute_tracking_progress(
                        u64::from(frame_idx),
                        expected_frames,
                        pose_started.elapsed().as_secs_f64(),
                    );
                    emit_stage(
                        &ctx_for_pose,
                        &job_id_for_pose,
                        &session_id_for_pose,
                        JobStage::TrackingPose,
                        pct,
                        eta,
                        msg,
                    );
                    last_progress_emit = std::time::Instant::now();
                }
            }
            // VRAM invariant: explicitly release PoseDetector on the blocking worker before returning.
            drop(detector);
            drop(frame_rx);
        } else {
            type WorkerFrame = (u64, u32, u32, Vec<DetectedPerson>, Vec<AppearanceEmbed>);
            type WorkerMsg = std::result::Result<(u32, WorkerFrame), String>;

            let stop_flag = AtomicBool::new(false);
            let shared_rx = Mutex::new((0u32, frame_rx));
            let (res_tx, res_rx) = std::sync::mpsc::channel::<WorkerMsg>();

            std::thread::scope(|scope| {
                for mut detector in detectors {
                    let tx = res_tx.clone();
                    let rx_ref = &shared_rx;
                    let stop_ref = &stop_flag;
                    let calib_ref = calib_for_pose.as_ref();
                    let token_ref = &token_for_pose;
                    let pool_ref = &recycle_pool;
                    scope.spawn(move || {
                        loop {
                            if stop_ref.load(Ordering::Relaxed) || token_ref.is_cancelled() {
                                break;
                            }
                            let maybe_item = {
                                let mut guard =
                                    rx_ref.lock().unwrap_or_else(|p| p.into_inner());
                                if stop_ref.load(Ordering::Relaxed) || token_ref.is_cancelled() {
                                    None
                                } else {
                                    guard.1.blocking_recv().map(|frame| {
                                        let seq = guard.0;
                                        guard.0 = seq.saturating_add(1);
                                        (seq, frame)
                                    })
                                }
                            };
                            let Some((seq, frame)) = maybe_item else {
                                break;
                            };
                            if stop_ref.load(Ordering::Relaxed) || token_ref.is_cancelled() {
                                recycle_frame_buf(Some(pool_ref), frame.rgb);
                                break;
                            }
                            let mut dets =
                                match detector.detect(&frame.rgb, frame.width, frame.height) {
                                    Ok(d) => d,
                                    Err(e) => {
                                        recycle_frame_buf(Some(pool_ref), frame.rgb);
                                        stop_ref.store(true, Ordering::Relaxed);
                                        let _ = tx.send(Err(format!("pose detection failed: {e}")));
                                        break;
                                    }
                                };
                            if let Some(c) = calib_ref {
                                let frame_calib = c.to_pixel_space(frame.width, frame.height);
                                dets = filter_inside_ring(dets, &frame_calib.corners);
                            }
                            let embeds = extract_high_conf_embeds(
                                &frame.rgb,
                                frame.width,
                                frame.height,
                                &dets,
                            );
                            let w = frame.width;
                            let h = frame.height;
                            let pts_ms = frame.pts_ms;
                            recycle_frame_buf(Some(pool_ref), frame.rgb);
                            if tx.send(Ok((seq, (pts_ms, w, h, dets, embeds)))).is_err() {
                                break;
                            }
                        }
                        // VRAM invariant: release worker detector before thread exit.
                        drop(detector);
                    });
                }
                drop(res_tx);

                let mut next_seq = 0u32;
                let mut pending: BTreeMap<u32, WorkerFrame> = BTreeMap::new();
                while let Ok(msg) = res_rx.recv() {
                    if token_for_pose.is_cancelled() {
                        cancelled = true;
                        stop_flag.store(true, Ordering::Relaxed);
                        break;
                    }
                    match msg {
                        Ok((seq, wf)) => {
                            pending.insert(seq, wf);
                            while let Some((pts_ms, w, h, dets, embeds)) = pending.remove(&next_seq)
                            {
                                if pose_dims.is_none() && w > 0 && h > 0 {
                                    pose_dims = Some((w, h));
                                }
                                let (tracked, tracked_embeds) =
                                    tracker.step_with_embeds(next_seq, pts_ms, dets, &embeds);
                                pose_frames.push(PoseFrame {
                                    pts_ms,
                                    frame_idx: next_seq,
                                    persons: tracked,
                                });
                                frame_embeds.push(tracked_embeds);
                                next_seq = next_seq.saturating_add(1);
                                if last_progress_emit.elapsed()
                                    >= std::time::Duration::from_millis(750)
                                {
                                    let (pct, eta, msg) = compute_tracking_progress(
                                        u64::from(next_seq),
                                        expected_frames,
                                        pose_started.elapsed().as_secs_f64(),
                                    );
                                    emit_stage(
                                        &ctx_for_pose,
                                        &job_id_for_pose,
                                        &session_id_for_pose,
                                        JobStage::TrackingPose,
                                        pct,
                                        eta,
                                        msg,
                                    );
                                    last_progress_emit = std::time::Instant::now();
                                }
                            }
                        }
                        Err(err) => {
                            detect_err = Some(err);
                            stop_flag.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                }

                if detect_err.is_some() || cancelled || token_for_pose.is_cancelled() {
                    stop_flag.store(true, Ordering::Relaxed);
                    let mut guard = shared_rx.lock().unwrap_or_else(|p| p.into_inner());
                    guard.1.close();
                }
                drop(res_rx);
            });
            drop(shared_rx);
        }

        if let Some(err) = detect_err {
            Err(err)
        } else if cancelled || token_for_pose.is_cancelled() {
            Ok(None)
        } else {
            Ok(Some((pose_frames, frame_embeds, model_id, pose_dims)))
        }
    })
    .await;

    let stream_res = stream_task
        .await
        .map_err(|e| format!("frame stream task failed: {e}"))
        .and_then(|r| r);

    let (mut pose_frames, frame_embeds, model_id, pose_dims) = match blocking_pose {
        Ok(Ok(Some(res))) => {
            if let Err(msg) = stream_res {
                finish_job(
                    &ctx,
                    &job_id,
                    &session_id,
                    JobStage::Failed,
                    45.0,
                    format!("영상 프레임 디코딩 실패: {msg}"),
                    DbStatusPolicy::ActiveAnalyze,
                )
                .await;
                return;
            }
            res
        }
        Ok(Ok(None)) => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Cancelled,
                45.0,
                "작업이 취소되었습니다.",
                DbStatusPolicy::ActiveAnalyze,
            )
            .await;
            return;
        }
        Ok(Err(msg)) => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Failed,
                45.0,
                msg,
                DbStatusPolicy::ActiveAnalyze,
            )
            .await;
            return;
        }
        Err(e) => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Failed,
                45.0,
                format!("포즈 추적 태스크 오류: {e}"),
                DbStatusPolicy::ActiveAnalyze,
            )
            .await;
            return;
        }
    };

    let (pose_width, pose_height) = pose_dims.unwrap_or((width, height));
    let scaled_calib = calib
        .as_ref()
        .map(|c| c.to_pixel_space(pose_width, pose_height));
    let _suspected_swaps = assign_corners_with_appearance(
        &mut pose_frames,
        &frame_embeds,
        &rounds,
        scaled_calib.as_ref(),
        pose_width,
        pose_height,
    );
    drop(frame_embeds);

    let poses_dir = ctx.data_dir.join("poses");
    let bpose_path = poses_dir.join(format!("{}.bpose", safe_path_segment(&session_id)));
    let ring_json = session
        .calibration_json
        .clone()
        .unwrap_or_else(|| "{}".to_string());

    // Stage 4: Metrics computation + .bpose/DB persistence under per-session lock with rollback.
    emit_stage(
        &ctx,
        &job_id,
        &session_id,
        JobStage::ComputingMetrics,
        65.0,
        None,
        "기술·방어·점수 지표 산출 중",
    );

    let rounds_for_compute = rounds.clone();
    let calib_for_compute = scaled_calib.clone();
    let bpose_path_write = bpose_path.clone();
    let model_id_header = model_id.clone();
    let (pose_frames, metrics) = {
        let _session_guard = lock_session(&ctx, &session_id).await;
        let compute_res = tokio::task::spawn_blocking(move || {
            let prior_bpose = if bpose_path_write.exists() {
                Some(std::fs::read(&bpose_path_write)?)
            } else {
                None
            };
            smooth_pose_frames(&mut pose_frames);
            let bpose = BposeFile {
                header: BposeHeader {
                    version: BPOSE_VERSION,
                    fps,
                    width: pose_width.min(u16::MAX as u32) as u16,
                    height: pose_height.min(u16::MAX as u32) as u16,
                    model_id: model_id_header,
                    frame_count: pose_frames.len() as u32,
                    ring_json,
                },
                frames: pose_frames,
            };
            write_bpose(&bpose_path_write, &bpose)?;
            let metrics = compute_session_metrics(
                &bpose.frames,
                &rounds_for_compute,
                calib_for_compute.as_ref(),
            );
            Ok::<_, StorageError>((prior_bpose, bpose.frames, metrics))
        })
        .await;
        crate::state::invalidate_bpose_cache_entry(&ctx.bpose_cache, &bpose_path);

        let (prior_bpose, frames, metrics) = match compute_res {
            Ok(Ok(triple)) => triple,
            Ok(Err(e)) => {
                finish_job(
                    &ctx,
                    &job_id,
                    &session_id,
                    JobStage::Failed,
                    65.0,
                    format!("포즈 캐시 저장/지표 계산 실패: {e}"),
                    DbStatusPolicy::ActiveAnalyze,
                )
                .await;
                return;
            }
            Err(e) => {
                finish_job(
                    &ctx,
                    &job_id,
                    &session_id,
                    JobStage::Failed,
                    65.0,
                    format!("지표 계산 태스크 오류: {e}"),
                    DbStatusPolicy::ActiveAnalyze,
                )
                .await;
                return;
            }
        };

        let pose_update = SessionPoseUpdate {
            session_id: session_id.clone(),
            pose_cache_path: bpose_path.to_string_lossy().to_string(),
            pose_model_id: model_id.clone(),
            duration_ms,
            fps,
            width,
            height,
        };
        if let Err(e) = ctx
            .repo
            .update_session_pose_and_replace_analysis(
                &pose_update,
                &rounds,
                &metrics.round_metrics,
                &metrics.key_events,
            )
            .await
        {
            let bpose_path_rb = bpose_path.clone();
            let rollback_res = tokio::task::spawn_blocking(move || match prior_bpose {
                Some(bytes) => restore_file_atomic(&bpose_path_rb, &bytes),
                None => match std::fs::remove_file(&bpose_path_rb) {
                    Ok(()) => Ok(()),
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
                    Err(err) => Err(err),
                },
            })
            .await;
            crate::state::invalidate_bpose_cache_entry(&ctx.bpose_cache, &bpose_path);
            let msg = match rollback_res {
                Ok(Ok(())) => format!("지표/포즈 DB 저장 실패 (이전 .bpose 복원 완료): {e}"),
                Ok(Err(io_err)) => {
                    format!("지표/포즈 DB 저장 실패 ({e}); .bpose 롤백 실패 ({io_err})")
                }
                Err(join_err) => {
                    format!("지표/포즈 DB 저장 실패 ({e}); .bpose 롤백 태스크 오류 ({join_err})")
                }
            };
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Failed,
                65.0,
                msg,
                DbStatusPolicy::ActiveAnalyze,
            )
            .await;
            return;
        }
        (frames, metrics)
    };

    if token.is_cancelled() {
        finish_job(
            &ctx,
            &job_id,
            &session_id,
            JobStage::Cancelled,
            65.0,
            "작업이 취소되었습니다.",
            DbStatusPolicy::ActiveAnalyze,
        )
        .await;
        return;
    }

    // Stage 5: Extract skeleton keyframes for representative events.
    emit_stage(
        &ctx,
        &job_id,
        &session_id,
        JobStage::ExtractingKeyframes,
        75.0,
        None,
        "핵심 장면 스켈레톤 키프레임 생성 중",
    );

    let mut key_events = metrics.key_events;
    let mut red_jpegs = Vec::new();
    let mut blue_jpegs = Vec::new();
    let keyframes_dir = ctx
        .data_dir
        .join("keyframes")
        .join(safe_path_segment(&session_id));

    let analyze_configs = ctx.repo.list_ai_provider_configs().await.unwrap_or_default();
    let max_keyframes = resolve_max_keyframes(
        opts.inference_params.as_ref(),
        &analyze_configs,
        opts.provider_id.as_deref(),
    );
    let kf_indices = select_keyframe_events(&key_events, max_keyframes);
    let kf_total = kf_indices.len();
    let kf_started = std::time::Instant::now();
    let mut last_kf_emit = kf_started;
    if kf_total > 0 {
        let _ = tokio::fs::create_dir_all(&keyframes_dir).await;
    }

    type KeyframeRenderOutput = (usize, usize, String, Vec<u8>);
    let sem = Arc::new(Semaphore::new(4));
    let mut join_set: tokio::task::JoinSet<Option<KeyframeRenderOutput>> =
        tokio::task::JoinSet::new();

    for (kf_pos, ev_idx) in kf_indices.into_iter().enumerate() {
        let peak_ms = key_events[ev_idx].peak_ms;
        let Some(nearest_pose) = lookup_frame_by_pts(&pose_frames, peak_ms).cloned() else {
            continue;
        };
        let out_path =
            keyframes_dir.join(format!("{}.jpg", safe_path_segment(&key_events[ev_idx].id)));
        let media_pipeline = ctx.media_pipeline.clone();
        let ffmpeg_bin = ffmpeg_bin.clone();
        let ffprobe_bin = ffprobe_bin.clone();
        let video_path = video_path.clone();
        let sem = sem.clone();
        let token_task = token.clone();
        join_set.spawn(async move {
            let _permit = tokio::select! {
                _ = token_task.cancelled() => return None,
                p = sem.acquire_owned() => p.ok()?,
            };
            if token_task.is_cancelled() {
                return None;
            }
            let decoded = tokio::select! {
                _ = token_task.cancelled() => return None,
                res = media_pipeline.decode_single_frame(&ffmpeg_bin, &ffprobe_bin, &video_path, peak_ms) => res,
            };
            let Ok(Some(frame)) = decoded else {
                return None;
            };
            let scaled_pose = scale_pose_frame(
                &nearest_pose,
                (pose_width, pose_height),
                (frame.width, frame.height),
            );
            let rendered = tokio::task::spawn_blocking(move || {
                render_skeleton_keyframe_jpeg_bytes(
                    frame.rgb,
                    frame.width,
                    frame.height,
                    &scaled_pose,
                    KEYFRAME_MAX_DIM,
                )
            })
            .await;
            let Ok(Ok(jpeg_bytes)) = rendered else {
                return None;
            };
            if tokio::fs::write(&out_path, &jpeg_bytes).await.is_err() {
                return None;
            }
            Some((
                kf_pos,
                ev_idx,
                out_path.to_string_lossy().to_string(),
                jpeg_bytes,
            ))
        });
    }

    let mut kf_results: Vec<(usize, usize, String, Vec<u8>)> = Vec::with_capacity(kf_total);
    let mut kf_done = 0usize;
    loop {
        let next = tokio::select! {
            _ = token.cancelled() => {
                join_set.abort_all();
                finish_job(
                    &ctx,
                    &job_id,
                    &session_id,
                    JobStage::Cancelled,
                    75.0,
                    "작업이 취소되었습니다.",
                    DbStatusPolicy::ActiveAnalyze,
                )
                .await;
                return;
            }
            res = join_set.join_next() => res,
        };
        let Some(joined) = next else {
            break;
        };
        kf_done += 1;
        if let Ok(Some(item)) = joined {
            kf_results.push(item);
        }
        if kf_total > 0 && last_kf_emit.elapsed() >= std::time::Duration::from_millis(750) {
            let pct = (75.0 + (kf_done as f32 / kf_total as f32) * 10.0).min(85.0);
            emit_stage(
                &ctx,
                &job_id,
                &session_id,
                JobStage::ExtractingKeyframes,
                pct,
                None,
                format!("핵심 장면 스켈레톤 키프레임 생성 중 ({kf_done}/{kf_total})"),
            );
            last_kf_emit = std::time::Instant::now();
        }
    }

    kf_results.sort_by_key(|(kf_pos, _, _, _)| *kf_pos);
    if !kf_results.is_empty() {
        if let Ok(mut tx) = ctx.repo.pool().begin().await {
            for (_, ev_idx, kf_str, _) in &kf_results {
                let _ = sqlx::query(
                    "UPDATE key_events SET keyframe_path = ? WHERE id = ? AND tenant_id = ?",
                )
                .bind(kf_str)
                .bind(&key_events[*ev_idx].id)
                .bind(DEFAULT_TENANT_ID)
                .execute(&mut *tx)
                .await;
            }
            let _ = tx.commit().await;
        }
        for (_, ev_idx, kf_str, jpeg_bytes) in kf_results {
            match key_events[ev_idx].corner {
                Corner::Red => red_jpegs.push(jpeg_bytes),
                Corner::Blue => blue_jpegs.push(jpeg_bytes),
            }
            key_events[ev_idx].keyframe_path = Some(kf_str);
        }
    }

    if token.is_cancelled() {
        finish_job(
            &ctx,
            &job_id,
            &session_id,
            JobStage::Cancelled,
            75.0,
            "작업이 취소되었습니다.",
            DbStatusPolicy::ActiveAnalyze,
        )
        .await;
        return;
    }

    // Stage 6: Dual-corner coaching generation + mission grading.
    emit_stage(
        &ctx,
        &job_id,
        &session_id,
        JobStage::GeneratingCoach,
        88.0,
        None,
        "홍·청 코너 AI 코칭 리포트 생성 중",
    );

    let coach_res = generate_and_persist_coaching(
        &ctx,
        &session,
        &metrics.round_metrics,
        &key_events,
        red_jpegs,
        blue_jpegs,
        opts.provider_id.as_deref(),
        opts.model_name.as_deref(),
        opts.inference_params.as_ref(),
        opts.cloud_consent_granted.unwrap_or(false),
        opts.use_english_glossary.unwrap_or(false),
        custom_dory.as_deref(),
        &token,
        true,
    )
    .await;

    match coach_res {
        CoachStageOutcome::Completed => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Completed,
                100.0,
                "분석이 완료되었습니다.",
                DbStatusPolicy::ActiveAnalyze,
            )
            .await;
        }
        CoachStageOutcome::Cancelled => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Cancelled,
                88.0,
                "작업이 취소되었습니다.",
                DbStatusPolicy::ActiveAnalyze,
            )
            .await;
        }
        CoachStageOutcome::Failed(msg) => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Failed,
                88.0,
                msg,
                DbStatusPolicy::ActiveAnalyze,
            )
            .await;
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_recoach_job(
    ctx: SchedulerInner,
    job_id: String,
    session_id: String,
    provider_id: Option<String>,
    model_name: Option<String>,
    inference_params: Option<Value>,
    cloud_consent_granted: bool,
    use_english_glossary: bool,
    runtime: Option<JobRuntimeOverrides>,
    token: CancellationToken,
) {
    let _gpu_permit = tokio::select! {
        _ = token.cancelled() => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Cancelled,
                0.0,
                "대기 중 재코칭이 취소되었습니다.",
                DbStatusPolicy::Recoach,
            )
            .await;
            return;
        }
        permit = ctx.gpu_semaphore.clone().acquire_owned() => {
            match permit {
                Ok(p) => p,
                Err(_) => {
                    finish_job(
                        &ctx,
                        &job_id,
                        &session_id,
                        JobStage::Failed,
                        0.0,
                        "GPU 스케줄러가 종료되었습니다.",
                        DbStatusPolicy::Recoach,
                    )
                    .await;
                    return;
                }
            }
        }
    };

    if token.is_cancelled() {
        finish_job(
            &ctx,
            &job_id,
            &session_id,
            JobStage::Cancelled,
            0.0,
            "재코칭이 취소되었습니다.",
            DbStatusPolicy::Recoach,
        )
        .await;
        return;
    }

    let _session_guard = lock_session(&ctx, &session_id).await;

    let custom_dory = runtime
        .as_ref()
        .and_then(|r| r.custom_dory_llama_bin.clone())
        .or_else(|| ctx.custom_dory_llama_bin.clone());

    let session = match ctx.repo.get_session(&session_id).await {
        Ok(Some(s)) => s,
        Ok(None) => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Failed,
                0.0,
                format!("세션을 찾을 수 없습니다: {session_id}"),
                DbStatusPolicy::Recoach,
            )
            .await;
            return;
        }
        Err(e) => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Failed,
                0.0,
                format!("세션 조회 실패: {e}"),
                DbStatusPolicy::Recoach,
            )
            .await;
            return;
        }
    };

    let Some(pose_raw) = session.pose_cache_path.as_deref() else {
        finish_job(
            &ctx,
            &job_id,
            &session_id,
            JobStage::Failed,
            0.0,
            "포즈 캐시(.bpose)가 없어 재코칭할 수 없습니다.",
            DbStatusPolicy::Recoach,
        )
        .await;
        return;
    };
    if let Err(err) = validate_no_parent_traversal(pose_raw, "INVALID_POSE_PATH") {
        finish_job(
            &ctx,
            &job_id,
            &session_id,
            JobStage::Failed,
            0.0,
            err.message,
            DbStatusPolicy::Recoach,
        )
        .await;
        return;
    }
    let pose_path = PathBuf::from(pose_raw);
    let poses_dir = ctx.data_dir.join("poses");
    if let Err(err) = validate_regular_file_not_symlink(
        &pose_path,
        Some(&poses_dir),
        "INVALID_POSE_PATH",
        "POSE_CACHE_MISSING",
        "Pose cache file",
    )
    .await
    {
        finish_job(
            &ctx,
            &job_id,
            &session_id,
            JobStage::Failed,
            0.0,
            err.message,
            DbStatusPolicy::Recoach,
        )
        .await;
        return;
    }

    let bpose = match tokio::task::spawn_blocking(move || read_bpose(&pose_path)).await {
        Ok(Ok(f)) => f,
        Ok(Err(e)) => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Failed,
                10.0,
                format!("포즈 캐시 읽기 실패: {e}"),
                DbStatusPolicy::Recoach,
            )
            .await;
            return;
        }
        Err(e) => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Failed,
                10.0,
                format!("포즈 캐시 읽기 오류: {e}"),
                DbStatusPolicy::Recoach,
            )
            .await;
            return;
        }
    };

    let mut round_metrics = ctx.repo.list_round_metrics(&session_id).await.unwrap_or_default();
    let mut key_events = ctx.repo.list_key_events(&session_id).await.unwrap_or_default();
    if round_metrics.is_empty() {
        let rounds = ctx.repo.list_rounds(&session_id).await.unwrap_or_default();
        if !rounds.is_empty() {
            let calib = parse_calibration(&session).ok().flatten().map(|c| {
                c.to_pixel_space(u32::from(bpose.header.width), u32::from(bpose.header.height))
            });
            let frames = bpose.frames;
            let rounds_for_compute = rounds.clone();
            if let Ok(computed) = tokio::task::spawn_blocking(move || {
                compute_session_metrics(&frames, &rounds_for_compute, calib.as_ref())
            })
            .await
            {
                if let Err(e) = ctx
                    .repo
                    .replace_rounds_and_metrics_and_events(
                        &session_id,
                        &rounds,
                        &computed.round_metrics,
                        &computed.key_events,
                    )
                    .await
                {
                    finish_job(
                        &ctx,
                        &job_id,
                        &session_id,
                        JobStage::Failed,
                        25.0,
                        format!("재계산된 지표/이벤트 저장 실패: {e}"),
                        DbStatusPolicy::Recoach,
                    )
                    .await;
                    return;
                }
                round_metrics = computed.round_metrics;
                key_events = computed.key_events;
            }
        }
    }

    let mut red_jpegs = Vec::new();
    let mut blue_jpegs = Vec::new();
    let keyframes_dir = ctx.data_dir.join("keyframes");
    let recoach_configs = ctx.repo.list_ai_provider_configs().await.unwrap_or_default();
    let max_keyframes = resolve_max_keyframes(
        inference_params.as_ref(),
        &recoach_configs,
        provider_id.as_deref(),
    );
    for ev_idx in select_keyframe_events(&key_events, max_keyframes) {
        if let Some(path_str) = key_events[ev_idx].keyframe_path.as_deref() {
            if validate_no_parent_traversal(path_str, "INVALID_KEYFRAME_PATH").is_err() {
                continue;
            }
            let kf_path = Path::new(path_str);
            if validate_regular_file_not_symlink(
                kf_path,
                Some(&keyframes_dir),
                "INVALID_KEYFRAME_PATH",
                "KEYFRAME_MISSING",
                "Keyframe image",
            )
            .await
            .is_err()
            {
                continue;
            }
            if let Ok(bytes) = tokio::fs::read(kf_path).await {
                match key_events[ev_idx].corner {
                    Corner::Red => red_jpegs.push(bytes),
                    Corner::Blue => blue_jpegs.push(bytes),
                }
            }
        }
    }

    emit_stage(
        &ctx,
        &job_id,
        &session_id,
        JobStage::GeneratingCoach,
        50.0,
        None,
        "저장된 포즈 캐시로 AI 코칭 리포트를 재생성 중",
    );

    let coach_res = generate_and_persist_coaching(
        &ctx,
        &session,
        &round_metrics,
        &key_events,
        red_jpegs,
        blue_jpegs,
        provider_id.as_deref(),
        model_name.as_deref(),
        inference_params.as_ref(),
        cloud_consent_granted,
        use_english_glossary,
        custom_dory.as_deref(),
        &token,
        false,
    )
    .await;

    match coach_res {
        CoachStageOutcome::Completed => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Completed,
                100.0,
                "재코칭이 완료되었습니다.",
                DbStatusPolicy::Recoach,
            )
            .await;
        }
        CoachStageOutcome::Cancelled => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Cancelled,
                50.0,
                "재코칭이 취소되었습니다.",
                DbStatusPolicy::Recoach,
            )
            .await;
        }
        CoachStageOutcome::Failed(msg) => {
            finish_job(
                &ctx,
                &job_id,
                &session_id,
                JobStage::Failed,
                50.0,
                msg,
                DbStatusPolicy::Recoach,
            )
            .await;
        }
    }
}

enum CoachStageOutcome {
    Completed,
    Cancelled,
    Failed(String),
}

#[allow(clippy::too_many_arguments)]
async fn generate_and_persist_coaching(
    ctx: &SchedulerInner,
    session: &SessionRow,
    round_metrics: &[RoundMetrics],
    key_events: &[KeyEvent],
    red_jpegs: Vec<Vec<u8>>,
    blue_jpegs: Vec<Vec<u8>>,
    provider_id: Option<&str>,
    model_name: Option<&str>,
    inference_params: Option<&Value>,
    cloud_consent_granted: bool,
    use_english_glossary: bool,
    custom_dory_llama_bin: Option<&Path>,
    token: &CancellationToken,
    handle_missions: bool,
) -> CoachStageOutcome {
    let red_metrics: Vec<RoundMetrics> = round_metrics
        .iter()
        .filter(|m| m.corner == Corner::Red)
        .cloned()
        .collect();
    let blue_metrics: Vec<RoundMetrics> = round_metrics
        .iter()
        .filter(|m| m.corner == Corner::Blue)
        .cloned()
        .collect();
    let red_events: Vec<KeyEvent> = key_events
        .iter()
        .filter(|e| e.corner == Corner::Red)
        .cloned()
        .collect();
    let blue_events: Vec<KeyEvent> = key_events
        .iter()
        .filter(|e| e.corner == Corner::Blue)
        .cloned()
        .collect();
    let catalog_candidates = ctx.catalog.entries().to_vec();

    let red_req = CornerCoachRequest {
        corner: Corner::Red,
        display_name: session.red_display_name.clone(),
        opponent_name: session.blue_display_name.clone(),
        metrics: red_metrics.clone(),
        opponent_metrics: blue_metrics.clone(),
        events: red_events,
        catalog_candidates: catalog_candidates.clone(),
        keyframe_jpegs: red_jpegs,
        use_english_glossary,
    };
    let blue_req = CornerCoachRequest {
        corner: Corner::Blue,
        display_name: session.blue_display_name.clone(),
        opponent_name: session.red_display_name.clone(),
        metrics: blue_metrics,
        opponent_metrics: red_metrics,
        events: blue_events,
        catalog_candidates,
        keyframe_jpegs: blue_jpegs,
        use_english_glossary,
    };

    let configs = match ctx.repo.list_ai_provider_configs().await {
        Ok(c) => c,
        Err(e) => return CoachStageOutcome::Failed(format!("AI 제공자 설정 로드 실패: {e}")),
    };

    let provider_opt = tokio::select! {
        biased;
        _ = token.cancelled() => return CoachStageOutcome::Cancelled,
        res = ctx.coach_factory.create(
            provider_id,
            model_name,
            inference_params,
            cloud_consent_granted,
            &configs,
            &ctx.secrets,
            custom_dory_llama_bin,
        ) => match res {
            Ok(p) => p,
            Err(msg) => {
                if provider_id.is_some() {
                    return CoachStageOutcome::Failed(format!("AI 제공자 초기화 실패: {msg}"));
                }
                None
            }
        },
    };

    let rule_coach = DeterministicRuleCoach;
    let orchestrated = match provider_opt {
        Some(provider) => {
            let orchestrator = CoachOrchestrator::new();
            tokio::select! {
                _ = token.cancelled() => return CoachStageOutcome::Cancelled,
                res = orchestrator.generate_dual_corner(provider.as_ref(), &red_req, &blue_req, &rule_coach) => res,
            }
        }
        None => {
            let report = rule_coach.generate_report(&red_req, &blue_req);
            boxing_coach::OrchestratedReport {
                report,
                used_provider_id: RULE_COACH_PROVIDER_ID.to_string(),
                used_model: RULE_COACH_MODEL_NAME.to_string(),
                think_excerpt: None,
                fell_back_to_rule: false,
                language_check_passed: true,
            }
        }
    };

    if token.is_cancelled() {
        return CoachStageOutcome::Cancelled;
    }

    let params_json = inference_params
        .map(|v| v.to_string())
        .unwrap_or_else(|| "{}".to_string());

    let (eval_updates, new_missions) = if handle_missions {
        let eval_updates = match collect_mission_eval_updates(&ctx.repo, session, round_metrics).await
        {
            Ok(updates) => updates,
            Err(e) => return CoachStageOutcome::Failed(format!("이전 미션 자동 채점 준비 실패: {e}")),
        };
        let mut new_missions = match collect_named_corner_missions(
            &ctx.repo,
            session,
            Corner::Red,
            session.red_profile_id.as_deref(),
            &orchestrated.report.red.missions,
        )
        .await
        {
            Ok(rows) => rows,
            Err(e) => return CoachStageOutcome::Failed(format!("홍코너 미션 준비 실패: {e}")),
        };
        match collect_named_corner_missions(
            &ctx.repo,
            session,
            Corner::Blue,
            session.blue_profile_id.as_deref(),
            &orchestrated.report.blue.missions,
        )
        .await
        {
            Ok(rows) => new_missions.extend(rows),
            Err(e) => return CoachStageOutcome::Failed(format!("청코너 미션 준비 실패: {e}")),
        }
        (eval_updates, new_missions)
    } else {
        (Vec::new(), Vec::new())
    };

    if let Err(e) = ctx
        .repo
        .commit_coaching_report_and_missions(
            &NewCoachingReport {
                id: Uuid::new_v4().to_string(),
                session_id: session.id.clone(),
                provider_id: orchestrated.used_provider_id,
                model_name: orchestrated.used_model,
                inference_params_json: params_json,
                raw_think_excerpt: orchestrated.think_excerpt,
                report: orchestrated.report,
                language_check_passed: orchestrated.language_check_passed,
                is_active: true,
            },
            &eval_updates,
            handle_missions,
            &new_missions,
        )
        .await
    {
        return CoachStageOutcome::Failed(format!("코칭 리포트 및 미션 저장 실패: {e}"));
    }

    CoachStageOutcome::Completed
}

async fn collect_named_corner_missions(
    repo: &StorageRepo,
    session: &SessionRow,
    corner: Corner,
    profile_id: Option<&str>,
    specs: &[boxing_domain::MissionSpec],
) -> boxing_storage::Result<Vec<NewMission>> {
    let Some(pid) = profile_id else {
        return Ok(Vec::new());
    };
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    let is_named: Option<i64> = sqlx::query_scalar(
        "SELECT is_anonymous FROM boxer_profiles WHERE id = ? AND tenant_id = ?",
    )
    .bind(pid)
    .bind(DEFAULT_TENANT_ID)
    .fetch_optional(repo.pool())
    .await?;
    if is_named != Some(0) {
        return Ok(Vec::new());
    }
    Ok(specs
        .iter()
        .filter(|m| m.target_value.is_finite() && m.baseline_value.is_finite())
        .map(|m| NewMission {
            id: Uuid::new_v4().to_string(),
            session_id: session.id.clone(),
            profile_id: pid.to_string(),
            corner,
            title: m.title_ko.clone(),
            metric_key: m.metric_key.clone(),
            operator: m.operator,
            target_value: m.target_value,
            baseline_value: m.baseline_value,
        })
        .collect())
}

/// Evaluates a single mission outcome against baseline and target values.
/// Returns `"achieved"`, `"partial"`, or `"missed"`.
pub fn evaluate_mission(
    operator: MissionOperator,
    target: f32,
    baseline: f32,
    actual: f32,
) -> &'static str {
    if !target.is_finite() || !baseline.is_finite() || !actual.is_finite() {
        return "missed";
    }
    match operator {
        MissionOperator::Lte => {
            if actual <= target {
                "achieved"
            } else if actual < baseline {
                "partial"
            } else {
                "missed"
            }
        }
        MissionOperator::Gte => {
            if actual >= target {
                "achieved"
            } else if actual > baseline {
                "partial"
            } else {
                "missed"
            }
        }
    }
}

fn compute_corner_metric(metric_key: &str, metrics: &[&RoundMetrics]) -> Option<f32> {
    if metrics.is_empty() {
        return None;
    }
    let n = metrics.len() as f32;
    let value = match metric_key {
        "guard_drop_rate" => {
            let total_punches: u32 = metrics.iter().map(|m| m.punch_total).sum();
            let total_drops: u32 = metrics.iter().map(|m| m.guard_drop_count).sum();
            if total_punches > 0 {
                (total_drops as f32 / total_punches as f32 * 100.0).min(100.0)
            } else if total_drops > 0 {
                100.0
            } else {
                0.0
            }
        }
        "recoil_avg_ms" => metrics.iter().map(|m| m.recoil_avg_ms).sum::<f32>() / n,
        "center_control_pct" => metrics.iter().map(|m| m.center_control_pct).sum::<f32>() / n,
        "punches_per_min" => metrics.iter().map(|m| m.punches_per_min).sum::<f32>() / n,
        "guard_keep_pct" => metrics.iter().map(|m| m.guard_keep_pct).sum::<f32>() / n,
        "slip_weave_count" => metrics.iter().map(|m| m.slip_weave_count as f32).sum::<f32>() / n,
        "near_exchange_rate" => metrics.iter().map(|m| m.near_exchange_rate).sum::<f32>() / n,
        "guard_drop_count" => metrics.iter().map(|m| m.guard_drop_count as f32).sum::<f32>() / n,
        _ => return None,
    };
    value.is_finite().then_some(value)
}

async fn collect_mission_eval_updates(
    repo: &StorageRepo,
    session: &SessionRow,
    all_metrics: &[RoundMetrics],
) -> boxing_storage::Result<Vec<MissionEvalUpdate>> {
    if all_metrics.is_empty() {
        return Ok(Vec::new());
    }

    let mut updates = Vec::new();
    let mut graded_ids = HashSet::new();

    for (profile_id, corner) in [
        (session.red_profile_id.as_deref(), Corner::Red),
        (session.blue_profile_id.as_deref(), Corner::Blue),
    ] {
        let Some(pid) = profile_id else {
            continue;
        };
        let corner_metrics: Vec<&RoundMetrics> = all_metrics
            .iter()
            .filter(|m| m.corner == corner)
            .collect();
        if corner_metrics.is_empty() {
            continue;
        }

        // find_pending_missions_for_profile strictly enforces p.is_anonymous = 0 and matches
        // by profile_id rather than corner so corner swaps (Red <-> Blue) are graded transparently.
        let pending = repo
            .find_pending_missions_for_profile(pid, &session.recorded_date, &session.id)
            .await?;

        for mission in pending {
            if !graded_ids.insert(mission.id.clone()) {
                continue;
            }
            let Some(actual) = compute_corner_metric(&mission.metric_key, &corner_metrics) else {
                continue;
            };
            let status = evaluate_mission(
                mission.operator,
                mission.target_value,
                mission.baseline_value,
                actual,
            );
            updates.push(MissionEvalUpdate {
                mission_id: mission.id,
                eval_session_id: session.id.clone(),
                eval_value: actual,
                status: status.to_string(),
            });
        }
    }

    Ok(updates)
}

/// Grades pending missions from earlier (or same-day prior) sessions for named (`is_anonymous = 0`)
/// boxer profiles appearing in either corner of `session_id`, regardless of corner swaps.
pub async fn grade_previous_missions_for_session(
    repo: &StorageRepo,
    session_id: &str,
) -> boxing_storage::Result<u32> {
    let session = repo
        .get_session(session_id)
        .await?
        .ok_or_else(|| StorageError::NotFound(format!("session {session_id}")))?;
    let all_metrics = repo.list_round_metrics(session_id).await?;
    let updates = collect_mission_eval_updates(repo, &session, &all_metrics).await?;
    for upd in &updates {
        repo.update_mission_eval(
            &upd.mission_id,
            &upd.eval_session_id,
            upd.eval_value,
            &upd.status,
        )
        .await?;
    }
    Ok(updates.len() as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use boxing_storage::MemorySecretStore;

    #[cfg(unix)]
    fn write_exec_script(path: &Path, content: &[u8]) {
        use std::io::Write;
        use std::process::Command;

        let mut child = Command::new("/bin/sh")
            .args(["-c", "umask 022 && cat > \"$1\" && chmod 0755 \"$1\"", "sh"])
            .arg(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn /bin/sh to write executable test script");
        {
            let mut stdin = child.stdin.take().expect("piped stdin");
            stdin.write_all(content).expect("write script bytes");
        }
        let status = child.wait().expect("wait for script writer");
        assert!(
            status.success(),
            "failed to write executable script '{}': {status}",
            path.display()
        );
    }

    fn sample_cfg(
        id: &str,
        provider_type: AiProviderType,
        base_url: Option<&str>,
        default_params_json: &str,
        supports_vision: bool,
    ) -> AiProviderConfigRow {
        AiProviderConfigRow {
            id: id.to_string(),
            tenant_id: "local".to_string(),
            provider_type,
            display_name: id.to_string(),
            base_url: base_url.map(str::to_string),
            default_model: None,
            supports_vision,
            default_params_json: default_params_json.to_string(),
            secret_ref: None,
            enabled: false,
            priority: 50,
            updated_at: "2026-12-28T00:00:00Z".to_string(),
        }
    }

    #[tokio::test]
    async fn resolve_cli_tool_maps_gemini_cli_without_affecting_cloud_gemini() {
        assert_eq!(resolve_cli_tool("gemini-cli"), CliTool::Gemini);
        assert_eq!(resolve_cli_tool("gemini_cli"), CliTool::Gemini);
        assert_eq!(resolve_cli_tool("gemini"), CliTool::Gemini);
        assert_eq!(resolve_cli_tool("codex"), CliTool::Codex);
        assert_eq!(resolve_cli_tool("claude"), CliTool::Claude);

        let dir = tempfile::tempdir().expect("tempdir");
        let factory = DefaultCoachProviderFactory {
            data_dir: dir.path().to_path_buf(),
        };
        let secrets: Arc<dyn SecretStore> = Arc::new(MemorySecretStore::new());
        let cli_provider = factory
            .create(Some("gemini-cli"), None, None, true, &[], &secrets, None)
            .await
            .expect("gemini-cli should succeed")
            .expect("gemini-cli should return a provider");
        assert_eq!(cli_provider.provider_type(), AiProviderType::Cli);
        assert_eq!(cli_provider.id(), "gemini-cli");

        let cloud_provider = factory
            .create(Some("gemini"), None, None, true, &[], &secrets, None)
            .await
            .expect("gemini cloud should succeed")
            .expect("gemini cloud should return a provider");
        assert_eq!(cloud_provider.provider_type(), AiProviderType::Gemini);

        let lm_provider = factory
            .create(Some("lmstudio"), None, None, false, &[], &secrets, None)
            .await
            .expect("lmstudio should succeed")
            .expect("lmstudio should return a provider");
        assert_eq!(lm_provider.provider_type(), AiProviderType::LmStudio);
        assert_eq!(lm_provider.model_name(), "default");
    }

    #[tokio::test]
    async fn dory_provider_validates_loop_count_and_custom_llama_bin() {
        let dir = tempfile::tempdir().expect("tempdir");
        let factory = DefaultCoachProviderFactory {
            data_dir: dir.path().to_path_buf(),
        };
        let secrets: Arc<dyn SecretStore> = Arc::new(MemorySecretStore::new());

        // Invalid integer and non-integer loop_count values rejected (never silently defaulted to 1)
        for bad_json in [
            r#"{"loop_count":3}"#,
            r#"{"loop_count":"4"}"#,
            r#"{"loop_count":2.5}"#,
            r#"{"loop_count":-1}"#,
            r#"{"loop_count":true}"#,
        ] {
            let bad_loop = sample_cfg(
                "dory",
                AiProviderType::LocalGguf,
                Some("http://127.0.0.1:8080"),
                bad_json,
                true,
            );
            let err = factory
                .create(Some("dory"), None, None, false, &[bad_loop], &secrets, None)
                .await
                .err()
                .unwrap_or_else(|| panic!("{bad_json} must fail"));
            assert!(
                err.contains("loop_count"),
                "expected loop_count error for {bad_json}, got: {err}"
            );
        }

        // Valid base_url + loop_count forces text-only LocalGguf provider
        let valid_url = sample_cfg(
            "dory",
            AiProviderType::LocalGguf,
            Some("http://127.0.0.1:8080"),
            r#"{"loop_count":2}"#,
            true,
        );
        let prov = factory
            .create(Some("dory"), None, None, false, &[valid_url], &secrets, None)
            .await
            .expect("dory with base_url and loop_count=2 should succeed")
            .expect("dory provider expected");
        assert_eq!(prov.provider_type(), AiProviderType::LocalGguf);
        assert!(!prov.supports_vision());

        // Per-request override in inference_params is strictly forbidden
        let valid_url_for_override = sample_cfg(
            "dory",
            AiProviderType::LocalGguf,
            Some("http://127.0.0.1:8080"),
            r#"{"loop_count":2}"#,
            true,
        );
        for key in ["custom_llama_bin", "custom_dory_llama_bin"] {
            let bad_override = serde_json::json!({ key: "/bin/sh" });
            let err = factory
                .create(
                    Some("dory"),
                    None,
                    Some(&bad_override),
                    false,
                    std::slice::from_ref(&valid_url_for_override),
                    &secrets,
                    None,
                )
                .await
                .err()
                .expect("per-request binary override must fail");
            assert!(err.contains("forbidden"), "got: {err}");
        }

        // Non-loopback Ollama / LmStudio endpoints require cloud consent
        for (id, ptype, url) in [
            ("lm-remote", AiProviderType::LmStudio, "http://192.168.1.50:1234"),
            ("ollama-remote", AiProviderType::Ollama, "http://example.com:11434"),
        ] {
            let cfg = sample_cfg(id, ptype, Some(url), "{}", false);
            let err = factory
                .create(Some(id), None, None, false, std::slice::from_ref(&cfg), &secrets, None)
                .await
                .err()
                .expect("non-loopback endpoint without consent must fail");
            assert!(
                err.contains("Consent required"),
                "expected consent error for {url}, got: {err}"
            );
            assert!(factory
                .create(Some(id), None, None, true, &[cfg], &secrets, None)
                .await
                .is_ok());
        }

        // Missing operator binary path without base_url gives distinct error
        let no_bin_cfg = sample_cfg("dory", AiProviderType::LocalGguf, None, r#"{"loop_count":4}"#, false);
        let err2 = factory
            .create(
                Some("dory"),
                None,
                None,
                false,
                std::slice::from_ref(&no_bin_cfg),
                &secrets,
                Some(Path::new("/nonexistent/llama-server")),
            )
            .await
            .err()
            .expect("nonexistent binary must fail");
        assert!(err2.contains("does not exist"), "got: {err2}");

        // Non-allowlisted binary path and out-of-runtime-dir path in default_params_json rejected
        let non_allowlisted_cfg = sample_cfg(
            "dory",
            AiProviderType::LocalGguf,
            None,
            r#"{"custom_llama_bin":"/bin/sh","loop_count":4}"#,
            false,
        );
        let err_sh = factory
            .create(Some("dory"), None, None, false, &[non_allowlisted_cfg], &secrets, None)
            .await
            .err()
            .expect("/bin/sh in default_params_json must fail");
        assert!(err_sh.contains("Disallowed"), "got: {err_sh}");

        let outside_bin = dir.path().join("llama-server");
        std::fs::write(&outside_bin, b"bin").expect("write outside bin");
        let outside_cfg = sample_cfg(
            "dory",
            AiProviderType::LocalGguf,
            None,
            &serde_json::json!({
                "custom_llama_bin": outside_bin.to_string_lossy(),
                "loop_count": 4,
            })
            .to_string(),
            false,
        );
        let err_outside = factory
            .create(Some("dory"), None, None, false, &[outside_cfg], &secrets, None)
            .await
            .err()
            .expect("binary outside runtime/llama must fail");
        let expected_rt_dir = dir.path().join("runtime").join("llama");
        assert!(
            err_outside.contains(&expected_rt_dir.display().to_string()),
            "expected error containing '{}', got: {err_outside}",
            expected_rt_dir.display()
        );

        // Valid data_dir/runtime/llama/llama-server without base_url or model_path reports hint
        let llama_rt_dir = dir.path().join("runtime").join("llama");
        std::fs::create_dir_all(&llama_rt_dir).expect("create runtime/llama");
        let valid_cfg_bin = llama_rt_dir.join("llama-server");
        std::fs::write(&valid_cfg_bin, b"bin").expect("write llama-server");
        let existing_cfg = sample_cfg(
            "dory",
            AiProviderType::LocalGguf,
            None,
            &serde_json::json!({
                "custom_llama_bin": valid_cfg_bin.to_string_lossy(),
                "loop_count": 4,
            })
            .to_string(),
            false,
        );
        let err3 = factory
            .create(
                Some("dory"),
                None,
                None,
                false,
                &[existing_cfg],
                &secrets,
                None,
            )
            .await
            .err()
            .expect("binary without running endpoint or model must explain requirements");
        assert!(err3.contains("loop_count=4"), "got: {err3}");
        assert!(err3.contains("base_url"), "got: {err3}");
        assert!(err3.contains("model_path"), "got: {err3}");

        // Traversal and symlink model_path rejected
        let traversal_cfg = sample_cfg(
            "dory",
            AiProviderType::LocalGguf,
            None,
            &serde_json::json!({
                "custom_llama_bin": valid_cfg_bin.to_string_lossy(),
                "model_path": "../escape.gguf",
                "loop_count": 1,
            })
            .to_string(),
            false,
        );
        assert!(factory
            .create(Some("dory"), None, None, false, &[traversal_cfg], &secrets, None)
            .await
            .is_err());

        #[cfg(unix)]
        {
            let target = dir.path().join("real.gguf");
            std::fs::write(&target, b"gguf").expect("write real gguf");
            let sym = dir.path().join("link.gguf");
            std::os::unix::fs::symlink(&target, &sym).expect("symlink gguf");
            let sym_cfg = sample_cfg(
                "dory",
                AiProviderType::LocalGguf,
                None,
                &serde_json::json!({
                    "custom_llama_bin": valid_cfg_bin.to_string_lossy(),
                    "model_path": sym.to_string_lossy(),
                    "loop_count": 1,
                })
                .to_string(),
                false,
            );
            let sym_err = factory
                .create(Some("dory"), None, None, false, &[sym_cfg], &secrets, None)
                .await
                .err()
                .expect("symlink model_path must fail");
            assert!(sym_err.contains("Symlink"), "got: {sym_err}");

            // Symlinked parent directory containing a regular .gguf file must be rejected
            let real_dir = dir.path().join("real_models_dir");
            std::fs::create_dir_all(&real_dir).expect("create real_models_dir");
            std::fs::write(real_dir.join("inside.gguf"), b"gguf").expect("write inside.gguf");
            let sym_parent = dir.path().join("sym_models_dir");
            std::os::unix::fs::symlink(&real_dir, &sym_parent).expect("symlink parent dir");
            let sym_parent_cfg = sample_cfg(
                "dory",
                AiProviderType::LocalGguf,
                None,
                &serde_json::json!({
                    "custom_llama_bin": valid_cfg_bin.to_string_lossy(),
                    "model_path": sym_parent.join("inside.gguf").to_string_lossy(),
                    "loop_count": 1,
                })
                .to_string(),
                false,
            );
            let sym_parent_err = factory
                .create(Some("dory"), None, None, false, &[sym_parent_cfg], &secrets, None)
                .await
                .err()
                .expect("symlinked parent dir for model_path must fail");
            assert!(sym_parent_err.contains("Symlink"), "got: {sym_parent_err}");

            // Symlinked parent directory containing llama-server in default_params_json must fail
            let sym_rt = llama_rt_dir.join("sym_sub");
            std::fs::create_dir_all(dir.path().join("outside_rt")).expect("create outside_rt");
            std::fs::write(dir.path().join("outside_rt").join("llama-server"), b"bin")
                .expect("write outside llama-server");
            std::os::unix::fs::symlink(dir.path().join("outside_rt"), &sym_rt)
                .expect("symlink runtime subdir");
            let sym_bin_cfg = sample_cfg(
                "dory",
                AiProviderType::LocalGguf,
                None,
                &serde_json::json!({
                    "custom_llama_bin": sym_rt.join("llama-server").to_string_lossy(),
                    "loop_count": 1,
                })
                .to_string(),
                false,
            );
            let sym_bin_err = factory
                .create(Some("dory"), None, None, false, &[sym_bin_cfg], &secrets, None)
                .await
                .err()
                .expect("symlinked parent dir for llama-server must fail");
            assert!(sym_bin_err.contains("Symlink"), "got: {sym_bin_err}");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn default_factory_auto_spawns_managed_llama_and_dory_and_cleans_up() {
        let dir = tempfile::tempdir().expect("tempdir");
        let llm_dir = dir.path().join("models").join("llm");
        std::fs::create_dir_all(&llm_dir).expect("create llm dir");
        let dory_gguf = llm_dir.join("dory2.0-4b.gguf");
        let gemma_gguf = dir.path().join("gemma4-e4b.gguf");
        let mmproj_gguf = dir.path().join("mmproj.gguf");
        std::fs::write(&dory_gguf, b"gguf").expect("write dory");
        std::fs::write(&gemma_gguf, b"gguf").expect("write gemma");
        std::fs::write(&mmproj_gguf, b"gguf").expect("write mmproj");

        let server_py = dir.path().join("spawn-mock.py");
        let code = r#"#!/usr/bin/env python3
import http.server, json, os, sys
args = sys.argv[1:]
def opt(flag, default=None):
    return args[args.index(flag)+1] if flag in args else default
host = opt("--host", "127.0.0.1")
port = int(opt("--port", "18080"))
with open(os.environ["PID_OUT"], "w") as f:
    f.write(str(os.getpid()))
with open(os.environ["ARGS_OUT"], "w") as f:
    json.dump(args, f)
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
http.server.HTTPServer((host, port), H).serve_forever()
"#;
        write_exec_script(&server_py, code.as_bytes());

        let factory = DefaultCoachProviderFactory {
            data_dir: dir.path().to_path_buf(),
        };
        let secrets: Arc<dyn SecretStore> = Arc::new(MemorySecretStore::new());

        for (case, ptype, params_json, expect_mmproj, expect_loop) in [
            (
                "dory",
                AiProviderType::LocalGguf,
                r#"{"loop_count":4}"#.to_string(),
                false,
                Some("4"),
            ),
            (
                "gemma",
                AiProviderType::ManagedLlama,
                serde_json::json!({
                    "model_path": gemma_gguf.to_string_lossy(),
                    "mmproj_path": mmproj_gguf.to_string_lossy(),
                })
                .to_string(),
                true,
                None,
            ),
        ] {
            let pid_out = dir.path().join(format!("{case}.pid"));
            let args_out = dir.path().join(format!("{case}.args.json"));
            let wrapper_dir = dir.path().join(case);
            std::fs::create_dir_all(&wrapper_dir).unwrap();
            let wrapper = wrapper_dir.join("llama-server");
            let wrapper_script = format!(
                "#!/bin/sh\nPID_OUT='{}' ARGS_OUT='{}' exec python3 '{}' \"$@\"\n",
                pid_out.display(),
                args_out.display(),
                server_py.display()
            );
            write_exec_script(&wrapper, wrapper_script.as_bytes());

            let cfg = sample_cfg(case, ptype, None, &params_json, true);
            let prov = factory
                .create(Some(case), None, None, false, &[cfg], &secrets, Some(&wrapper))
                .await
                .unwrap_or_else(|e| panic!("{case} auto-spawn failed: {e}"))
                .expect("spawned provider expected");

            assert_eq!(prov.supports_vision(), expect_mmproj);
            let recorded_args: Vec<String> =
                serde_json::from_str(&std::fs::read_to_string(&args_out).unwrap()).unwrap();
            assert_eq!(
                recorded_args.contains(&"--mmproj".to_string()),
                expect_mmproj,
                "{case} args: {recorded_args:?}"
            );
            if let Some(lc) = expect_loop {
                assert!(
                    recorded_args.windows(2).any(|w| w == ["--loop-count", lc]),
                    "{case} args: {recorded_args:?}"
                );
            }

            let pid: i32 = std::fs::read_to_string(&pid_out)
                .unwrap()
                .trim()
                .parse()
                .unwrap();
            drop(prov);

            let mut exited = false;
            for _ in 0..40 {
                let alive = std::process::Command::new("kill")
                    .args(["-0", &pid.to_string()])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .is_ok_and(|s| s.success());
                if !alive {
                    exited = true;
                    break;
                }
                if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
                    if let Some(rest) = stat.rsplit_once(") ").map(|(_, r)| r) {
                        if rest.starts_with('Z') {
                            exited = true;
                            break;
                        }
                    }
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
            assert!(exited, "spawned llama-server pid {pid} ({case}) leaked on drop");
        }
    }

    #[test]
    fn resolve_max_keyframes_reads_request_or_config_and_clamps() {
        let cfgs = vec![sample_cfg(
            "ollama",
            AiProviderType::Ollama,
            Some("http://127.0.0.1:11434"),
            r#"{"max_keyframes":10}"#,
            true,
        )];
        assert_eq!(resolve_max_keyframes(None, &cfgs, Some("ollama")), 10);
        assert_eq!(
            resolve_max_keyframes(Some(&serde_json::json!({"max_keyframes": 99})), &cfgs, Some("ollama")),
            24
        );
        assert_eq!(
            resolve_max_keyframes(Some(&serde_json::json!({"max_keyframes": 0})), &cfgs, Some("ollama")),
            1
        );
        assert_eq!(
            resolve_max_keyframes(None, &[], Some("ollama")),
            MAX_KEYFRAMES_TOTAL
        );
    }

    #[test]
    fn resolve_pose_model_path_rejects_traversal_and_finds_safe_models() {
        let dir = tempfile::tempdir().expect("tempdir");
        let models_dir = dir.path().join("models");
        let pose_dir = models_dir.join("pose");
        std::fs::create_dir_all(&pose_dir).expect("create pose dir");

        for bad in ["../evil", "pose/../evil", "a/b", r"a\b", ".hidden"] {
            assert!(
                resolve_pose_model_path(dir.path(), Some(bad)).is_err(),
                "expected rejection for '{bad}'"
            );
        }

        let missing_err = resolve_pose_model_path(dir.path(), None)
            .expect_err("missing default model must error");
        assert!(missing_err.contains("yolo26n-pose"), "got: {missing_err}");

        let pose_model = pose_dir.join("yolo26n-pose.onnx");
        std::fs::write(&pose_model, b"fake").expect("write pose model");
        let (id, found) = resolve_pose_model_path(dir.path(), None).expect("find models/pose/");
        assert_eq!(id, "yolo26n-pose");
        assert_eq!(found, pose_model);

        let direct_model = models_dir.join("yolo26n-pose.onnx");
        std::fs::write(&direct_model, b"fake").expect("write direct model");
        let (_, found_direct) =
            resolve_pose_model_path(dir.path(), Some("yolo26n-pose")).expect("find models/");
        assert_eq!(found_direct, direct_model);

        #[cfg(unix)]
        {
            let target = dir.path().join("outside.onnx");
            std::fs::write(&target, b"outside").expect("write outside");
            let sym = models_dir.join("sym-model.onnx");
            std::os::unix::fs::symlink(&target, &sym).expect("create symlink");
            assert!(
                resolve_pose_model_path(dir.path(), Some("sym-model")).is_err(),
                "symlink model must be rejected"
            );
        }
    }

    #[test]
    fn resolve_pose_model_path_auto_selects_installed_fallback() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pose_dir = dir.path().join("models").join("pose");
        std::fs::create_dir_all(&pose_dir).expect("create pose dir");

        // rtmpose-m alone without companion detector must be skipped
        let rtmpose = pose_dir.join("rtmpose-m.onnx");
        std::fs::write(&rtmpose, b"rtm").expect("write rtmpose");
        assert!(resolve_pose_model_path(dir.path(), None).is_err());

        // Adding yolox-s-person makes rtmpose-m auto-selectable
        std::fs::write(pose_dir.join("yolox-s-person.onnx"), b"det").expect("write yolox");
        let (id_rtm, path_rtm) =
            resolve_pose_model_path(dir.path(), None).expect("auto-select rtmpose-m pair");
        assert_eq!(id_rtm, "rtmpose-m");
        assert_eq!(path_rtm, rtmpose);

        // yolo11n-pose takes priority over rtmpose-m in default auto order
        let y11 = pose_dir.join("yolo11n-pose.onnx");
        std::fs::write(&y11, b"y11").expect("write yolo11n");
        let (id_y11, path_y11) =
            resolve_pose_model_path(dir.path(), None).expect("auto-select yolo11n-pose");
        assert_eq!(id_y11, "yolo11n-pose");
        assert_eq!(path_y11, y11);
    }

    #[cfg(feature = "onnx-dynamic")]
    #[test]
    fn default_pose_detector_factory_rejects_traversal_and_missing_model() {
        let dir = tempfile::tempdir().expect("tempdir");
        let factory = DefaultPoseDetectorFactory {
            data_dir: dir.path().to_path_buf(),
        };
        let session = SessionRow {
            id: "s1".to_string(),
            tenant_id: "local".to_string(),
            owner_user_id: None,
            video_path: "v.mp4".to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-28".to_string(),
            date_source: boxing_domain::DateSource::Filename,
            duration_ms: 1000,
            fps: 60.0,
            width: 1920,
            height: 1080,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: "홍프로".to_string(),
            blue_display_name: "청프로".to_string(),
            primary_corner: None,
            ring_preset_id: None,
            calibration_json: None,
            pose_cache_path: None,
            pose_model_id: None,
            status: "created".to_string(),
            created_at: "2026-12-28T00:00:00Z".to_string(),
        };

        let traversal_err = factory
            .create(
                &session,
                &AnalyzeOptions {
                    pose_model_id: Some("../evil".to_string()),
                    ..Default::default()
                },
            )
            .err()
            .expect("traversal must fail");
        assert!(
            traversal_err.contains("Invalid pose_model_id"),
            "got: {traversal_err}"
        );

        let missing_err = factory
            .create(&session, &AnalyzeOptions::default())
            .err()
            .expect("missing model must fail");
        assert!(
            missing_err.contains("찾을 수 없습니다") && missing_err.contains("yolo11n-pose"),
            "got: {missing_err}"
        );
    }

    #[test]
    fn rtmpose_model_detection_and_companion_detector_resolution() {
        assert!(is_rtmpose_model_id("rtmpose-m"));
        assert!(is_rtmpose_model_id("  RTMpose-s "));
        assert!(!is_rtmpose_model_id("yolo26n-pose"));
        assert!(!is_rtmpose_model_id(""));

        let dir = tempfile::tempdir().expect("tempdir");
        let pose_dir = dir.path().join("models").join("pose");
        std::fs::create_dir_all(&pose_dir).expect("create pose dir");

        // Missing companion detector yields actionable error
        let missing_err = resolve_rtmpose_companion_detector_path(dir.path())
            .expect_err("missing companion must fail");
        assert!(missing_err.contains("rtmdet-m-person.onnx"), "got: {missing_err}");
        assert!(missing_err.contains("yolox-s-person.onnx"), "got: {missing_err}");

        // Reject symlink companion detector on Unix
        #[cfg(unix)]
        {
            let outside = dir.path().join("outside-det.onnx");
            std::fs::write(&outside, b"det").expect("write outside");
            let sym = pose_dir.join("rtmdet-m-person.onnx");
            std::os::unix::fs::symlink(&outside, &sym).expect("symlink");
            assert!(
                resolve_rtmpose_companion_detector_path(dir.path()).is_err(),
                "symlink companion detector must be ignored/rejected"
            );
            std::fs::remove_file(&sym).expect("remove symlink");
        }

        // Falls back to yolox-s-person.onnx when RTMDet is absent
        let yolox = pose_dir.join("yolox-s-person.onnx");
        std::fs::write(&yolox, b"yolox").expect("write yolox");
        let (path, size, prep) =
            resolve_rtmpose_companion_detector_path(dir.path()).expect("resolve yolox");
        assert_eq!(path, yolox);
        assert_eq!(size, 640);
        assert_eq!(prep, boxing_vision::PersonDetectorPreprocess::YoloxRaw255);

        // Prefers rtmdet-m-person.onnx when present
        let rtmdet = pose_dir.join("rtmdet-m-person.onnx");
        std::fs::write(&rtmdet, b"rtmdet").expect("write rtmdet");
        let (path, size, prep) =
            resolve_rtmpose_companion_detector_path(dir.path()).expect("resolve rtmdet");
        assert_eq!(path, rtmdet);
        assert_eq!(size, 640);
        assert_eq!(prep, boxing_vision::PersonDetectorPreprocess::RtmDetImageNet);
    }

    #[cfg(feature = "onnx-dynamic")]
    #[test]
    fn default_pose_detector_factory_reports_missing_rtmpose_companion() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pose_dir = dir.path().join("models").join("pose");
        std::fs::create_dir_all(&pose_dir).expect("create pose dir");
        std::fs::write(pose_dir.join("rtmpose-m.onnx"), b"fake").expect("write rtmpose");

        let factory = DefaultPoseDetectorFactory {
            data_dir: dir.path().to_path_buf(),
        };
        let session = SessionRow {
            id: "s-rtm".to_string(),
            tenant_id: "local".to_string(),
            owner_user_id: None,
            video_path: "v.mp4".to_string(),
            proxy_path: None,
            video_hash: None,
            recorded_date: "2026-12-28".to_string(),
            date_source: boxing_domain::DateSource::Filename,
            duration_ms: 1000,
            fps: 60.0,
            width: 1920,
            height: 1080,
            red_profile_id: None,
            blue_profile_id: None,
            red_display_name: "홍프로".to_string(),
            blue_display_name: "청프로".to_string(),
            primary_corner: None,
            ring_preset_id: None,
            calibration_json: None,
            pose_cache_path: None,
            pose_model_id: None,
            status: "created".to_string(),
            created_at: "2026-12-28T00:00:00Z".to_string(),
        };

        let err = factory
            .create(
                &session,
                &AnalyzeOptions {
                    pose_model_id: Some("rtmpose-m".to_string()),
                    ..Default::default()
                },
            )
            .err()
            .expect("missing companion must error");
        assert!(err.contains("companion Apache-2.0 person detector"), "got: {err}");
        assert!(err.contains("rtmdet-m-person.onnx"), "got: {err}");
    }

    #[test]
    fn bundled_managed_llama_auto_discovers_bin_gemma_gguf_and_mmproj() {
        let dir = tempfile::tempdir().expect("tempdir");
        let llama_dir = dir.path().join("runtime").join("llama");
        let llm_dir = dir.path().join("models").join("llm");
        std::fs::create_dir_all(&llama_dir).expect("create runtime/llama");
        std::fs::create_dir_all(&llm_dir).expect("create models/llm");

        assert!(find_bundled_llama_bin(dir.path()).is_none());

        let expected_bin = if cfg!(windows) {
            llama_dir.join("llama-server.exe")
        } else {
            llama_dir.join("llama-server")
        };

        #[cfg(unix)]
        {
            let outside = dir.path().join("outside-llama");
            std::fs::write(&outside, b"bin").expect("write outside");
            std::os::unix::fs::symlink(&outside, &expected_bin).expect("create symlink");
            assert!(
                find_bundled_llama_bin(dir.path()).is_none(),
                "symlink llama-server must be rejected"
            );
            std::fs::remove_file(&expected_bin).expect("remove symlink");
        }

        std::fs::write(&expected_bin, b"bin").expect("write llama-server");
        assert_eq!(find_bundled_llama_bin(dir.path()), Some(expected_bin.clone()));

        let e4b_gguf = llm_dir.join("gemma4-e4b-q4_k_m.gguf");
        let e4b_mmproj = llm_dir.join("gemma4-e4b-mmproj.gguf");
        let g12b_gguf = llm_dir.join("gemma4-12b-q4_k_m.gguf");
        let g12b_mmproj = llm_dir.join("gemma4-12b-mmproj.gguf");
        std::fs::write(&e4b_gguf, b"gguf").expect("write e4b gguf");
        std::fs::write(&e4b_mmproj, b"mmproj").expect("write e4b mmproj");
        std::fs::write(&g12b_gguf, b"gguf").expect("write 12b gguf");
        std::fs::write(&g12b_mmproj, b"mmproj").expect("write 12b mmproj");

        let resolved_dash =
            resolve_gguf_model_path(dir.path(), "gemma4-e4b", None, &expected_bin, None, true)
                .expect("resolve gemma4-e4b");
        assert_eq!(resolved_dash, e4b_gguf);

        let resolved_colon =
            resolve_gguf_model_path(dir.path(), "gemma4:e4b", None, &expected_bin, None, true)
                .expect("resolve gemma4:e4b");
        assert_eq!(resolved_colon, e4b_gguf);

        let resolved_fallback =
            resolve_gguf_model_path(dir.path(), "unknown-model", None, &expected_bin, None, true)
                .expect("fallback to gemma4-e4b");
        assert_eq!(resolved_fallback, e4b_gguf);

        assert!(
            resolve_gguf_model_path(dir.path(), "unknown-model", None, &expected_bin, None, false)
                .is_err(),
            "LocalGguf mode must not fall back to Gemma GGUF"
        );

        assert_eq!(
            resolve_bundled_mmproj_path(dir.path(), "gemma4-e4b", &e4b_gguf),
            Some(e4b_mmproj.clone())
        );
        assert_eq!(
            resolve_bundled_mmproj_path(dir.path(), "gemma4:12b", &g12b_gguf),
            Some(g12b_mmproj.clone())
        );
        assert_eq!(
            resolve_bundled_mmproj_path(dir.path(), "custom", &g12b_gguf),
            Some(g12b_mmproj)
        );
        assert_eq!(
            resolve_bundled_mmproj_path(dir.path(), "custom", &e4b_gguf),
            Some(e4b_mmproj)
        );
    }

    #[test]
    fn scale_pose_frame_scales_coordinates_to_target_dims() {
        let mut kpts = [boxing_domain::Keypoint {
            x: 0.0,
            y: 0.0,
            conf: 0.9,
        }; 17];
        kpts[0] = boxing_domain::Keypoint {
            x: 640.0,
            y: 360.0,
            conf: 0.95,
        };
        let pose = PoseFrame {
            pts_ms: 3000,
            frame_idx: 15,
            persons: vec![boxing_domain::DetectedPerson {
                corner: Some(Corner::Red),
                track_id: 7,
                bbox: [100.0, 200.0, 500.0, 600.0],
                conf: 0.88,
                kpts,
                smooth_kpts: kpts,
            }],
        };

        let scaled = scale_pose_frame(&pose, (1280, 720), (1024, 576));
        assert_eq!(scaled.pts_ms, 3000);
        assert_eq!(scaled.frame_idx, 15);
        let p = &scaled.persons[0];
        assert_eq!(p.corner, Some(Corner::Red));
        assert_eq!(p.track_id, 7);
        assert!((p.bbox[0] - 80.0).abs() < 1e-3);
        assert!((p.bbox[1] - 160.0).abs() < 1e-3);
        assert!((p.bbox[2] - 400.0).abs() < 1e-3);
        assert!((p.bbox[3] - 480.0).abs() < 1e-3);
        assert!((p.kpts[0].x - 512.0).abs() < 1e-3);
        assert!((p.kpts[0].y - 288.0).abs() < 1e-3);
        assert!((p.smooth_kpts[0].x - 512.0).abs() < 1e-3);
        assert!((p.smooth_kpts[0].y - 288.0).abs() < 1e-3);
        assert!((p.kpts[0].conf - 0.95).abs() < 1e-6);

        let same = scale_pose_frame(&pose, (1280, 720), (1280, 720));
        assert_eq!(same.persons[0].bbox, pose.persons[0].bbox);
        let zero = scale_pose_frame(&pose, (0, 720), (1024, 576));
        assert_eq!(zero.persons[0].bbox, pose.persons[0].bbox);
    }

    #[test]
    fn compute_tracking_progress_reports_bounded_pct_and_eta() {
        let (p0, eta0, m0) = compute_tracking_progress(0, 100, 0.0);
        assert!((p0 - 45.0).abs() < 1e-3);
        assert_eq!(eta0, None);
        assert_eq!(m0, "선수 포즈 추적 중 (0/100 프레임)");

        let (p50, eta50, m50) = compute_tracking_progress(50, 100, 10.0);
        assert!((p50 - 54.5).abs() < 1e-3);
        assert_eq!(eta50, Some(10));
        assert_eq!(m50, "선수 포즈 추적 중 (50/100 프레임)");

        let (p100, eta100, _) = compute_tracking_progress(120, 100, 24.0);
        assert!((63.8..65.0).contains(&p100), "got {p100}");
        assert_eq!(eta100, Some(0));

        let (pu, etau, mu) = compute_tracking_progress(25, 0, 5.0);
        assert!((pu - 45.0).abs() < 1e-3);
        assert_eq!(etau, None);
        assert_eq!(mu, "선수 포즈 추적 중 (25 프레임)");
    }

    #[test]
    fn cpu_pose_worker_plan_scales_workers_and_disables_spinning() {
        assert_eq!(cpu_pose_worker_plan(0), (1, 1, Some(false)));
        assert_eq!(cpu_pose_worker_plan(1), (1, 1, Some(false)));
        assert_eq!(cpu_pose_worker_plan(4), (4, 1, Some(false)));
        assert_eq!(cpu_pose_worker_plan(6), (6, 1, Some(false)));
        assert_eq!(cpu_pose_worker_plan(12), (6, 2, Some(false)));
    }
}


