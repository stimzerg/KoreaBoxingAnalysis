use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use boxing_domain::JobStage;
use reqwest::header::{CONTENT_LENGTH, CONTENT_RANGE, RANGE};
use reqwest::{Client, StatusCode, Url};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::fs::OpenOptions;
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex as AsyncMutex;
use uuid::Uuid;

use crate::jobs::{JobEvent, JobScheduler};

const EMBEDDED_MANIFEST_JSON: &str = include_str!("../../../manifest/manifest.json");
const SUPPORTED_SCHEMA_VERSION: u16 = 1;
const HASH_BUF_SIZE: usize = 64 * 1024;
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const HTTP_READ_TIMEOUT: Duration = Duration::from_secs(60);
const MAX_HTTP_REDIRECTS: usize = 10;
const PROGRESS_EMIT_MIN_INTERVAL: Duration = Duration::from_millis(150);
const PROGRESS_EMIT_MIN_BYTES: u64 = 512 * 1024;

const MAX_EXTRACTED_FILE_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchiveExtractEntry {
    pub archive_path: String,
    pub dest_rel_path: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeArtifact {
    pub id: String,
    pub kind: String,
    pub version: String,
    pub url: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub dest_rel_path: String,
    pub license_note: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub archive_extract: Vec<ArchiveExtractEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extract_root_dlls_to: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeManifest {
    pub schema_version: u16,
    pub artifacts: Vec<RuntimeArtifact>,
}

fn validate_archive_entry_path(raw: &str) -> Result<()> {
    if raw.trim().is_empty()
        || raw.contains('\0')
        || raw.starts_with('/')
        || raw.starts_with('\\')
        || raw.contains("..")
    {
        return Err(RuntimeError::InvalidDestPath(format!(
            "unsafe archive entry path '{raw}'"
        )));
    }
    Ok(())
}

fn validate_archive_spec(art: &RuntimeArtifact) -> Result<()> {
    for entry in &art.archive_extract {
        validate_archive_entry_path(&entry.archive_path)?;
        validate_managed_dest_rel_path(&entry.dest_rel_path)?;
    }
    if let Some(dll_dir) = art.extract_root_dlls_to.as_deref() {
        let trimmed = dll_dir.trim_end_matches('/');
        validate_managed_dest_rel_path(&format!("{trimmed}/dummy.dll"))?;
    }
    Ok(())
}

impl RuntimeArtifact {
    pub fn manifest_status(&self) -> &str {
        match self.status.as_deref().map(str::trim) {
            Some(s) if !s.is_empty() => s,
            _ => {
                if self.url.trim().is_empty() || self.sha256.trim().is_empty() {
                    "placeholder"
                } else {
                    "pinned"
                }
            }
        }
    }

    pub fn uses_archive_extract(&self) -> bool {
        !self.archive_extract.is_empty() || self.extract_root_dlls_to.is_some()
    }

    pub fn is_downloadable(&self) -> bool {
        let st = self.manifest_status();
        st != "placeholder"
            && st != "manual_only"
            && validate_download_url(&self.url).is_ok()
            && normalize_and_validate_sha256(&self.sha256).is_ok()
            && validate_managed_dest_rel_path(&self.dest_rel_path).is_ok()
            && validate_archive_spec(self).is_ok()
            && validate_artifact_id(&self.id).is_ok()
    }
}

#[derive(Debug)]
pub enum RuntimeError {
    InvalidArtifactId(String),
    InvalidDestPath(String),
    InvalidUrl(String),
    InvalidSha256(String),
    UnsafePath(String),
    ArtifactNotFound(String),
    ArtifactManualOnly(String),
    ArtifactNotPinned(String),
    AlreadyDownloading(String),
    HttpStatus {
        status: StatusCode,
        url: String,
    },
    InvalidContentRange(String),
    IncompleteDownload {
        artifact_id: String,
        downloaded: u64,
        expected: u64,
    },
    SizeMismatch {
        artifact_id: String,
        actual: u64,
        expected: u64,
        quarantine_path: PathBuf,
    },
    Sha256Mismatch {
        artifact_id: String,
        expected: String,
        actual: String,
        quarantine_path: PathBuf,
    },
    Http(String),
    Io(String),
    Manifest(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArtifactId(msg) => write!(f, "Invalid artifact id: {msg}"),
            Self::InvalidDestPath(msg) => write!(f, "Invalid destination path: {msg}"),
            Self::InvalidUrl(msg) => write!(f, "Invalid download URL: {msg}"),
            Self::InvalidSha256(msg) => write!(f, "Invalid SHA-256 digest: {msg}"),
            Self::UnsafePath(msg) => write!(f, "Unsafe filesystem path: {msg}"),
            Self::ArtifactNotFound(id) => write!(f, "Runtime artifact '{id}' not found in manifest"),
            Self::ArtifactManualOnly(id) => {
                write!(f, "Runtime artifact '{id}' requires manual setup and cannot be downloaded automatically")
            }
            Self::ArtifactNotPinned(id) => {
                write!(f, "Runtime artifact '{id}' is a placeholder entry without a pinned upstream URL and SHA-256")
            }
            Self::AlreadyDownloading(id) => {
                write!(f, "Download already in progress for artifact '{id}'")
            }
            Self::HttpStatus { status, url } => {
                write!(f, "Download HTTP error {status} for {url}")
            }
            Self::InvalidContentRange(msg) => write!(f, "Invalid Content-Range header: {msg}"),
            Self::IncompleteDownload {
                artifact_id,
                downloaded,
                expected,
            } => write!(
                f,
                "Incomplete download for '{artifact_id}': received {downloaded} of {expected} bytes (partial file kept for resume)"
            ),
            Self::SizeMismatch {
                artifact_id,
                actual,
                expected,
                quarantine_path,
            } => write!(
                f,
                "Size mismatch for '{artifact_id}': received {actual} bytes, expected {expected} bytes (quarantined to {})",
                quarantine_path.display()
            ),
            Self::Sha256Mismatch {
                artifact_id,
                expected,
                actual,
                quarantine_path,
            } => write!(
                f,
                "SHA-256 mismatch for '{artifact_id}': expected {expected}, got {actual} (quarantined to {})",
                quarantine_path.display()
            ),
            Self::Http(msg) => write!(f, "HTTP error: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
            Self::Manifest(msg) => write!(f, "Manifest error: {msg}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

pub type Result<T> = std::result::Result<T, RuntimeError>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeArtifactStatus {
    pub id: String,
    pub kind: String,
    pub version: String,
    pub url: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub dest_rel_path: String,
    pub dest_path: String,
    pub license_note: String,
    pub manifest_status: String,
    pub notes: Option<String>,
    pub downloadable: bool,
    pub installed: bool,
    pub installed_bytes: Option<u64>,
    pub partial_bytes: u64,
    pub quarantined: bool,
    pub state: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub progress_pct: f32,
    pub last_error: Option<String>,
    pub active_job_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeStatusResponse {
    pub schema_version: u16,
    pub data_dir: String,
    pub manifest_path: Option<String>,
    pub ffmpeg_found: bool,
    pub ffprobe_found: bool,
    pub artifacts: Vec<RuntimeArtifactStatus>,
}

#[derive(Debug, Clone)]
pub struct StartDownloadResult {
    pub job_id: String,
    pub artifact_id: String,
    pub dest_path: String,
}

#[derive(Debug, Clone)]
struct ArtifactDownloadState {
    in_progress: bool,
    active_job_id: Option<String>,
    downloaded_bytes: u64,
    total_bytes: u64,
    last_error: Option<String>,
}

struct RuntimeManagerInner {
    data_dir: PathBuf,
    manifest: RuntimeManifest,
    manifest_path: Option<PathBuf>,
    client: Client,
    scheduler: Mutex<JobScheduler>,
    states: Mutex<HashMap<String, ArtifactDownloadState>>,
    locks: Mutex<HashMap<String, Arc<AsyncMutex<()>>>>,
}

#[derive(Clone)]
pub struct RuntimeManager {
    inner: Arc<RuntimeManagerInner>,
}

pub fn default_manifest() -> RuntimeManifest {
    serde_json::from_str(EMBEDDED_MANIFEST_JSON)
        .expect("embedded manifest/manifest.json must be valid JSON")
}

pub fn validate_manifest(manifest: &RuntimeManifest) -> Result<()> {
    if manifest.schema_version != SUPPORTED_SCHEMA_VERSION {
        return Err(RuntimeError::Manifest(format!(
            "unsupported manifest schema_version {}; expected {SUPPORTED_SCHEMA_VERSION}",
            manifest.schema_version
        )));
    }
    let mut seen_ids = HashSet::with_capacity(manifest.artifacts.len());
    for art in &manifest.artifacts {
        validate_artifact_id(&art.id)?;
        if !seen_ids.insert(art.id.as_str()) {
            return Err(RuntimeError::Manifest(format!(
                "duplicate artifact id '{}' in manifest",
                art.id
            )));
        }
        validate_managed_dest_rel_path(&art.dest_rel_path)?;
        validate_archive_spec(art)?;
    }
    Ok(())
}

pub fn load_manifest_from_path(path: &Path) -> Result<RuntimeManifest> {
    let raw = std::fs::read_to_string(path).map_err(|e| {
        RuntimeError::Manifest(format!("failed to read {}: {e}", path.display()))
    })?;
    let manifest: RuntimeManifest = serde_json::from_str(&raw).map_err(|e| {
        RuntimeError::Manifest(format!("failed to parse {}: {e}", path.display()))
    })?;
    validate_manifest(&manifest)?;
    Ok(manifest)
}

pub fn validate_redirect_url(previous: &[Url], target: &Url) -> std::result::Result<(), &'static str> {
    if previous.len() >= MAX_HTTP_REDIRECTS {
        return Err("too many redirects");
    }
    match target.scheme() {
        "http" | "https" => {}
        _ => return Err("redirect target scheme must be http or https"),
    }
    if target.host_str().is_none_or(str::is_empty) {
        return Err("redirect target is missing a host");
    }
    if !target.username().is_empty() || target.password().is_some() {
        return Err("redirect target must not contain embedded credentials");
    }
    if previous.iter().any(|p| p.scheme() == "https") && target.scheme() != "https" {
        return Err("HTTPS to HTTP redirect downgrade is forbidden");
    }
    Ok(())
}

fn build_redirect_policy() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        match validate_redirect_url(attempt.previous(), attempt.url()) {
            Ok(()) => attempt.follow(),
            Err(reason) => attempt.error(reason),
        }
    })
}

pub fn default_http_client() -> Result<Client> {
    Client::builder()
        .connect_timeout(HTTP_CONNECT_TIMEOUT)
        .read_timeout(HTTP_READ_TIMEOUT)
        .redirect(build_redirect_policy())
        .user_agent("KoreaBoxingAnalysis/0.1")
        .build()
        .map_err(|e| RuntimeError::Http(format!("failed to build HTTP client: {e}")))
}

impl RuntimeManager {
    pub fn new(data_dir: PathBuf, manifest: RuntimeManifest, scheduler: JobScheduler) -> Self {
        let client = default_http_client().expect("default runtime HTTP client must build");
        Self {
            inner: Arc::new(RuntimeManagerInner {
                data_dir,
                manifest,
                manifest_path: None,
                client,
                scheduler: Mutex::new(scheduler),
                states: Mutex::new(HashMap::new()),
                locks: Mutex::new(HashMap::new()),
            }),
        }
    }

    pub fn with_manifest_path(self, manifest_path: Option<PathBuf>) -> Self {
        let current = &self.inner;
        Self {
            inner: Arc::new(RuntimeManagerInner {
                data_dir: current.data_dir.clone(),
                manifest: current.manifest.clone(),
                manifest_path,
                client: current.client.clone(),
                scheduler: Mutex::new(
                    current
                        .scheduler
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .clone(),
                ),
                states: Mutex::new(HashMap::new()),
                locks: Mutex::new(HashMap::new()),
            }),
        }
    }

    pub fn with_client(self, client: Client) -> Self {
        let current = &self.inner;
        Self {
            inner: Arc::new(RuntimeManagerInner {
                data_dir: current.data_dir.clone(),
                manifest: current.manifest.clone(),
                manifest_path: current.manifest_path.clone(),
                client,
                scheduler: Mutex::new(
                    current
                        .scheduler
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .clone(),
                ),
                states: Mutex::new(HashMap::new()),
                locks: Mutex::new(HashMap::new()),
            }),
        }
    }

    pub(crate) fn set_scheduler(&self, scheduler: JobScheduler) {
        let mut guard = self
            .inner
            .scheduler
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        *guard = scheduler;
    }

    pub fn manifest(&self) -> &RuntimeManifest {
        &self.inner.manifest
    }

    pub fn find_artifact(&self, id: &str) -> Option<&RuntimeArtifact> {
        self.inner.manifest.artifacts.iter().find(|a| a.id == id)
    }

    pub async fn status(&self, ffmpeg_bin: &Path, ffprobe_bin: &Path) -> RuntimeStatusResponse {
        let ffmpeg_check = ffmpeg_bin.to_path_buf();
        let ffprobe_check = ffprobe_bin.to_path_buf();
        let (ffmpeg_found, ffprobe_found) = tokio::task::spawn_blocking(move || {
            (
                binary_available(&ffmpeg_check),
                binary_available(&ffprobe_check),
            )
        })
        .await
        .unwrap_or((false, false));

        let snapshot: HashMap<String, ArtifactDownloadState> = self
            .inner
            .states
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();

        let mut artifacts = Vec::with_capacity(self.inner.manifest.artifacts.len());
        for art in &self.inner.manifest.artifacts {
            let manifest_status = art.manifest_status().to_string();
            let downloadable = art.is_downloadable();
            let valid_rel = validate_managed_dest_rel_path(&art.dest_rel_path).is_ok();

            let (dest_path_buf, installed, installed_bytes, partial_bytes, quarantined) =
                if valid_rel {
                    let final_path = self.inner.data_dir.join(&art.dest_rel_path);
                    let part_path = sibling_with_suffix(&final_path, ".part");
                    let quar_path = sibling_with_suffix(&final_path, ".quarantine");
                    let installed_meta = regular_file_len(&final_path).await;
                    let mut all_extracted_present = installed_meta.is_some();
                    if all_extracted_present && !art.archive_extract.is_empty() {
                        for entry in &art.archive_extract {
                            let target = self.inner.data_dir.join(&entry.dest_rel_path);
                            if regular_file_len(&target).await.is_none() {
                                all_extracted_present = false;
                                break;
                            }
                        }
                    }
                    #[cfg(not(windows))]
                    let (all_extracted_present, installed_meta) =
                        if !all_extracted_present && art.id == "onnxruntime-cpu" {
                            #[cfg(target_os = "macos")]
                            let native_name = "libonnxruntime.dylib";
                            #[cfg(not(target_os = "macos"))]
                            let native_name = "libonnxruntime.so";
                            let native_path = self
                                .inner
                                .data_dir
                                .join("runtime")
                                .join("onnxruntime")
                                .join(native_name);
                            if let Some(native_len) = regular_file_len(&native_path).await {
                                (true, Some(native_len))
                            } else {
                                (all_extracted_present, installed_meta)
                            }
                        } else {
                            (all_extracted_present, installed_meta)
                        };
                    let part_len = regular_file_len(&part_path).await.unwrap_or(0);
                    let has_quar = regular_file_len(&quar_path).await.is_some();
                    (
                        final_path,
                        all_extracted_present,
                        installed_meta,
                        part_len,
                        has_quar,
                    )
                } else {
                    (
                        self.inner.data_dir.join("<invalid>"),
                        false,
                        None,
                        0,
                        false,
                    )
                };

            let live = snapshot.get(&art.id);
            let in_progress = live.is_some_and(|s| s.in_progress);
            let active_job_id = live.and_then(|s| s.active_job_id.clone());
            let last_error = live.and_then(|s| s.last_error.clone());

            let (downloaded_bytes, total_bytes) = if in_progress {
                let s = live.unwrap();
                let total = if s.total_bytes > 0 {
                    s.total_bytes
                } else {
                    art.size_bytes
                };
                (s.downloaded_bytes, total)
            } else if let Some(len) = installed_bytes {
                (len, len.max(art.size_bytes))
            } else {
                (partial_bytes, art.size_bytes)
            };

            let progress_pct = if installed {
                100.0
            } else if total_bytes > 0 {
                ((downloaded_bytes as f64 / total_bytes as f64) * 100.0).clamp(0.0, 100.0) as f32
            } else {
                0.0
            };

            let state = if in_progress {
                "downloading"
            } else if installed {
                "installed"
            } else if last_error.is_some() {
                if quarantined && partial_bytes == 0 {
                    "quarantined"
                } else {
                    "error"
                }
            } else if quarantined && partial_bytes == 0 {
                "quarantined"
            } else if partial_bytes > 0 {
                "partial"
            } else if manifest_status == "manual_only" {
                "manual_only"
            } else if manifest_status == "placeholder" || !downloadable {
                "placeholder"
            } else {
                "not_installed"
            };

            artifacts.push(RuntimeArtifactStatus {
                id: art.id.clone(),
                kind: art.kind.clone(),
                version: art.version.clone(),
                url: art.url.clone(),
                sha256: art.sha256.clone(),
                size_bytes: art.size_bytes,
                dest_rel_path: art.dest_rel_path.clone(),
                dest_path: dest_path_buf.to_string_lossy().into_owned(),
                license_note: art.license_note.clone(),
                manifest_status,
                notes: art.notes.clone(),
                downloadable,
                installed,
                installed_bytes,
                partial_bytes,
                quarantined,
                state: state.to_string(),
                downloaded_bytes,
                total_bytes,
                progress_pct,
                last_error,
                active_job_id,
            });
        }

        RuntimeStatusResponse {
            schema_version: self.inner.manifest.schema_version,
            data_dir: self.inner.data_dir.to_string_lossy().into_owned(),
            manifest_path: self
                .inner
                .manifest_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            ffmpeg_found,
            ffprobe_found,
            artifacts,
        }
    }

    pub fn start_download(&self, artifact_id: &str) -> Result<StartDownloadResult> {
        validate_artifact_id(artifact_id)?;
        let artifact = self
            .find_artifact(artifact_id)
            .cloned()
            .ok_or_else(|| RuntimeError::ArtifactNotFound(artifact_id.to_string()))?;

        match artifact.manifest_status() {
            "manual_only" => return Err(RuntimeError::ArtifactManualOnly(artifact.id)),
            "placeholder" => return Err(RuntimeError::ArtifactNotPinned(artifact.id)),
            _ => {}
        }
        if artifact.url.trim().is_empty() || artifact.sha256.trim().is_empty() {
            return Err(RuntimeError::ArtifactNotPinned(artifact.id));
        }

        validate_managed_dest_rel_path(&artifact.dest_rel_path)?;
        validate_download_url(&artifact.url)?;
        normalize_and_validate_sha256(&artifact.sha256)?;

        let job_id = Uuid::new_v4().to_string();
        let dest_path = self
            .inner
            .data_dir
            .join(&artifact.dest_rel_path)
            .to_string_lossy()
            .into_owned();

        {
            let mut states = self.inner.states.lock().unwrap_or_else(|p| p.into_inner());
            if states.get(&artifact.id).is_some_and(|s| s.in_progress) {
                return Err(RuntimeError::AlreadyDownloading(artifact.id));
            }
            states.insert(
                artifact.id.clone(),
                ArtifactDownloadState {
                    in_progress: true,
                    active_job_id: Some(job_id.clone()),
                    downloaded_bytes: 0,
                    total_bytes: artifact.size_bytes,
                    last_error: None,
                },
            );
        }

        let lock = {
            let mut locks = self.inner.locks.lock().unwrap_or_else(|p| p.into_inner());
            locks
                .entry(artifact.id.clone())
                .or_insert_with(|| Arc::new(AsyncMutex::new(())))
                .clone()
        };

        let inner = self.inner.clone();
        let artifact_task = artifact.clone();
        let job_id_task = job_id.clone();

        tokio::spawn(async move {
            let mut in_progress_guard = InProgressGuard {
                inner: inner.clone(),
                artifact_id: artifact_task.id.clone(),
                job_id: job_id_task.clone(),
                active: true,
            };
            let _guard = lock.lock().await;
            let session_key = format!("runtime:{}", artifact_task.id);
            let scheduler = inner
                .scheduler
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();

            scheduler.emit_external_event(JobEvent {
                job_id: job_id_task.clone(),
                session_id: session_key.clone(),
                stage: JobStage::Queued,
                progress_pct: 0.0,
                eta_sec: None,
                message: format!("다운로드 시작: {}", artifact_task.id),
            });

            let throttle = Mutex::new((Instant::now(), 0u64));
            let res = download_with_resume_and_verify(
                &inner.client,
                &artifact_task,
                &inner.data_dir,
                |downloaded, total| {
                    let eff_total = if total > 0 {
                        total
                    } else {
                        artifact_task.size_bytes
                    };
                    let pct = if eff_total > 0 {
                        ((downloaded as f64 / eff_total as f64) * 100.0).clamp(0.0, 99.9) as f32
                    } else {
                        0.0
                    };
                    {
                        let mut states = inner.states.lock().unwrap_or_else(|p| p.into_inner());
                        if let Some(st) = states.get_mut(&artifact_task.id) {
                            st.downloaded_bytes = downloaded;
                            st.total_bytes = eff_total;
                        }
                    }

                    let should_emit = {
                        let mut last = throttle.lock().unwrap_or_else(|p| p.into_inner());
                        let now = Instant::now();
                        let elapsed_ok = now.duration_since(last.0) >= PROGRESS_EMIT_MIN_INTERVAL;
                        let delta_ok =
                            downloaded.saturating_sub(last.1) >= PROGRESS_EMIT_MIN_BYTES;
                        let done = eff_total > 0 && downloaded >= eff_total;
                        if elapsed_ok || delta_ok || done {
                            *last = (now, downloaded);
                            true
                        } else {
                            false
                        }
                    };
                    if should_emit {
                        scheduler.emit_external_event(JobEvent {
                            job_id: job_id_task.clone(),
                            session_id: session_key.clone(),
                            stage: JobStage::Queued,
                            progress_pct: pct,
                            eta_sec: None,
                            message: format!(
                                "다운로드 중: {} ({downloaded}/{eff_total} bytes)",
                                artifact_task.id
                            ),
                        });
                    }
                },
            )
            .await;

            match res {
                Ok(final_path) => {
                    let final_len = regular_file_len(&final_path)
                        .await
                        .unwrap_or(artifact_task.size_bytes);
                    {
                        let mut states = inner.states.lock().unwrap_or_else(|p| p.into_inner());
                        states.insert(
                            artifact_task.id.clone(),
                            ArtifactDownloadState {
                                in_progress: false,
                                active_job_id: None,
                                downloaded_bytes: final_len,
                                total_bytes: final_len,
                                last_error: None,
                            },
                        );
                    }
                    in_progress_guard.disarm();
                    scheduler.emit_external_event(JobEvent {
                        job_id: job_id_task,
                        session_id: session_key,
                        stage: JobStage::Completed,
                        progress_pct: 100.0,
                        eta_sec: Some(0),
                        message: format!(
                            "다운로드 및 SHA-256 검증 완료: {}",
                            artifact_task.id
                        ),
                    });
                }
                Err(err) => {
                    let msg = err.to_string();
                    {
                        let mut states = inner.states.lock().unwrap_or_else(|p| p.into_inner());
                        if let Some(st) = states.get_mut(&artifact_task.id) {
                            st.in_progress = false;
                            st.active_job_id = None;
                            st.last_error = Some(msg.clone());
                        } else {
                            states.insert(
                                artifact_task.id.clone(),
                                ArtifactDownloadState {
                                    in_progress: false,
                                    active_job_id: None,
                                    downloaded_bytes: 0,
                                    total_bytes: artifact_task.size_bytes,
                                    last_error: Some(msg.clone()),
                                },
                            );
                        }
                    }
                    in_progress_guard.disarm();
                    scheduler.emit_external_event(JobEvent {
                        job_id: job_id_task,
                        session_id: session_key,
                        stage: JobStage::Failed,
                        progress_pct: 0.0,
                        eta_sec: Some(0),
                        message: msg,
                    });
                }
            }
        });

        Ok(StartDownloadResult {
            job_id,
            artifact_id: artifact.id,
            dest_path,
        })
    }
}

struct InProgressGuard {
    inner: Arc<RuntimeManagerInner>,
    artifact_id: String,
    job_id: String,
    active: bool,
}

impl InProgressGuard {
    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for InProgressGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut states = self
            .inner
            .states
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(st) = states.get_mut(&self.artifact_id) {
            if st.active_job_id.as_deref() == Some(self.job_id.as_str()) {
                st.in_progress = false;
                st.active_job_id = None;
                if st.last_error.is_none() {
                    st.last_error = Some("Download task terminated unexpectedly".to_string());
                }
            }
        }
    }
}

pub fn validate_artifact_id(id: &str) -> Result<()> {
    if id.is_empty() || id.len() > 64 {
        return Err(RuntimeError::InvalidArtifactId(
            "artifact id must be 1..=64 ASCII characters".to_string(),
        ));
    }
    if id.contains("..") {
        return Err(RuntimeError::InvalidArtifactId(
            "artifact id must not contain '..'".to_string(),
        ));
    }
    let mut chars = id.chars();
    let Some(first) = chars.next() else {
        return Err(RuntimeError::InvalidArtifactId(
            "artifact id must not be empty".to_string(),
        ));
    };
    if !first.is_ascii_alphanumeric() {
        return Err(RuntimeError::InvalidArtifactId(
            "artifact id must start with an ASCII alphanumeric character".to_string(),
        ));
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')) {
        return Err(RuntimeError::InvalidArtifactId(
            "artifact id contains disallowed characters".to_string(),
        ));
    }
    Ok(())
}

pub fn validate_dest_rel_path(raw: &str) -> Result<()> {
    if raw.is_empty() || raw.trim() != raw {
        return Err(RuntimeError::InvalidDestPath(
            "path must be non-empty without leading/trailing whitespace".to_string(),
        ));
    }
    if raw.contains('\0') || raw.contains('\\') || raw.starts_with('/') {
        return Err(RuntimeError::InvalidDestPath(
            "path must be a POSIX relative path without NUL or backslashes".to_string(),
        ));
    }
    if raw.chars().any(char::is_control) {
        return Err(RuntimeError::InvalidDestPath(
            "path must not contain control characters".to_string(),
        ));
    }

    let segments: Vec<&str> = raw.split('/').collect();
    for seg in &segments {
        if seg.is_empty() || *seg == "." || *seg == ".." {
            return Err(RuntimeError::InvalidDestPath(format!(
                "path contains disallowed segment '{seg}'"
            )));
        }
        if seg.contains(':') {
            return Err(RuntimeError::InvalidDestPath(
                "path must not contain drive/stream colons".to_string(),
            ));
        }
    }

    if Path::new(raw)
        .components()
        .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(RuntimeError::InvalidDestPath(
            "path contains non-normal components".to_string(),
        ));
    }

    if let Some(last) = segments.last() {
        if last.ends_with(".part") || last.ends_with(".quarantine") {
            return Err(RuntimeError::InvalidDestPath(
                "destination filename must not end with .part or .quarantine".to_string(),
            ));
        }
    }
    Ok(())
}

/// Validates a manifest-managed destination path that must stay under `runtime/` or `models/`.
pub fn validate_managed_dest_rel_path(raw: &str) -> Result<()> {
    validate_dest_rel_path(raw)?;
    if !(raw.starts_with("runtime/") || raw.starts_with("models/")) {
        return Err(RuntimeError::InvalidDestPath(format!(
            "managed artifact path '{raw}' must start with 'runtime/' or 'models/'"
        )));
    }
    Ok(())
}

pub fn validate_download_url(raw: &str) -> Result<Url> {
    if raw.is_empty() || raw.trim() != raw || raw.chars().any(char::is_control) {
        return Err(RuntimeError::InvalidUrl(
            "URL must be non-empty without surrounding whitespace or control characters"
                .to_string(),
        ));
    }
    let parsed = Url::parse(raw).map_err(|e| RuntimeError::InvalidUrl(e.to_string()))?;
    match parsed.scheme() {
        "http" | "https" => {}
        other => {
            return Err(RuntimeError::InvalidUrl(format!(
                "unsupported URL scheme '{other}'; only http and https are allowed"
            )));
        }
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return Err(RuntimeError::InvalidUrl("URL is missing a host".to_string()));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(RuntimeError::InvalidUrl(
            "URL must not contain embedded credentials".to_string(),
        ));
    }
    Ok(parsed)
}

pub fn normalize_and_validate_sha256(raw: &str) -> Result<String> {
    let normalized = raw.trim().to_ascii_lowercase();
    if normalized.len() != 64 || !normalized.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(RuntimeError::InvalidSha256(
            "expected a 64-character hexadecimal SHA-256 digest".to_string(),
        ));
    }
    Ok(normalized)
}

#[derive(Debug, PartialEq, Eq)]
enum ParsedContentRange {
    Range {
        start: u64,
        end: u64,
        total: Option<u64>,
    },
    Unsatisfied {
        total: Option<u64>,
    },
}

fn parse_content_range(raw: &str) -> Option<ParsedContentRange> {
    let trimmed = raw.trim();
    if trimmed.len() < 6 || !trimmed[..6].eq_ignore_ascii_case("bytes ") {
        return None;
    }
    let spec = trimmed[6..].trim();
    let (range_part, total_part) = spec.split_once('/')?;
    let total = if total_part.trim() == "*" {
        None
    } else {
        Some(total_part.trim().parse::<u64>().ok()?)
    };
    if range_part.trim() == "*" {
        return Some(ParsedContentRange::Unsatisfied { total });
    }
    let (start_str, end_str) = range_part.split_once('-')?;
    let start = start_str.trim().parse::<u64>().ok()?;
    let end = end_str.trim().parse::<u64>().ok()?;
    if end < start {
        return None;
    }
    Some(ParsedContentRange::Range { start, end, total })
}

fn sibling_with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(suffix);
    path.with_file_name(name)
}

async fn regular_file_len(path: &Path) -> Option<u64> {
    let meta = tokio::fs::symlink_metadata(path).await.ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    Some(meta.len())
}

async fn ensure_not_symlink_if_exists(path: &Path) -> Result<()> {
    match tokio::fs::symlink_metadata(path).await {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(RuntimeError::UnsafePath(format!(
                    "symlink path is forbidden: {}",
                    path.display()
                )));
            }
            if !meta.is_file() {
                return Err(RuntimeError::UnsafePath(format!(
                    "expected regular file, found non-file: {}",
                    path.display()
                )));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(RuntimeError::Io(format!(
            "failed to inspect {}: {e}",
            path.display()
        ))),
    }
}

async fn prepare_safe_target_paths(
    dest_dir: &Path,
    dest_rel_path: &str,
) -> Result<(PathBuf, PathBuf, PathBuf)> {
    tokio::fs::create_dir_all(dest_dir)
        .await
        .map_err(|e| RuntimeError::Io(format!("failed to create {}: {e}", dest_dir.display())))?;
    let canon_root = tokio::fs::canonicalize(dest_dir)
        .await
        .map_err(|e| RuntimeError::Io(format!("failed to canonicalize {}: {e}", dest_dir.display())))?;

    let segments: Vec<&str> = dest_rel_path.split('/').collect();
    let mut current = dest_dir.to_path_buf();
    for seg in &segments[..segments.len().saturating_sub(1)] {
        current.push(seg);
        match tokio::fs::symlink_metadata(&current).await {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(RuntimeError::UnsafePath(format!(
                        "symlink parent directory is forbidden: {}",
                        current.display()
                    )));
                }
                if !meta.is_dir() {
                    return Err(RuntimeError::UnsafePath(format!(
                        "parent path is not a directory: {}",
                        current.display()
                    )));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                tokio::fs::create_dir(&current).await.map_err(|err| {
                    RuntimeError::Io(format!(
                        "failed to create directory {}: {err}",
                        current.display()
                    ))
                })?;
            }
            Err(e) => {
                return Err(RuntimeError::Io(format!(
                    "failed to inspect directory {}: {e}",
                    current.display()
                )));
            }
        }
        let canon_cur = tokio::fs::canonicalize(&current).await.map_err(|e| {
            RuntimeError::Io(format!(
                "failed to canonicalize {}: {e}",
                current.display()
            ))
        })?;
        if !canon_cur.starts_with(&canon_root) {
            return Err(RuntimeError::UnsafePath(format!(
                "resolved directory escaped root: {}",
                current.display()
            )));
        }
    }

    let final_path = current.join(segments[segments.len() - 1]);
    let part_path = sibling_with_suffix(&final_path, ".part");
    let quarantine_path = sibling_with_suffix(&final_path, ".quarantine");

    ensure_not_symlink_if_exists(&final_path).await?;
    ensure_not_symlink_if_exists(&part_path).await?;
    ensure_not_symlink_if_exists(&quarantine_path).await?;

    Ok((final_path, part_path, quarantine_path))
}

async fn quarantine_part_file(part_path: &Path, quarantine_path: &Path) -> Result<()> {
    ensure_not_symlink_if_exists(quarantine_path).await?;
    match tokio::fs::symlink_metadata(quarantine_path).await {
        Ok(_) => {
            tokio::fs::remove_file(quarantine_path).await.map_err(|e| {
                RuntimeError::Io(format!(
                    "failed to clear previous quarantine file {}: {e}",
                    quarantine_path.display()
                ))
            })?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(RuntimeError::Io(format!(
                "failed to inspect quarantine path {}: {e}",
                quarantine_path.display()
            )));
        }
    }
    tokio::fs::rename(part_path, quarantine_path)
        .await
        .map_err(|e| {
            RuntimeError::Io(format!(
                "failed to quarantine {} -> {}: {e}",
                part_path.display(),
                quarantine_path.display()
            ))
        })
}

async fn stream_sha256_file(path: &Path) -> Result<(String, u64)> {
    let target = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let mut file = std::fs::File::open(&target)
            .map_err(|e| RuntimeError::Io(format!("failed to open {}: {e}", target.display())))?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; HASH_BUF_SIZE];
        let mut total = 0u64;
        loop {
            let n = file.read(&mut buf).map_err(|e| {
                RuntimeError::Io(format!("failed to read {}: {e}", target.display()))
            })?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            total += n as u64;
        }
        let digest = hasher.finalize();
        Ok((bytes_to_hex(&digest), total))
    })
    .await
    .map_err(|e| RuntimeError::Io(format!("SHA-256 verification task failed: {e}")))?
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn constant_time_eq_hex(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.bytes().zip(b.bytes()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn prepare_safe_file_path_sync(dest_dir: &Path, dest_rel_path: &str) -> Result<PathBuf> {
    validate_managed_dest_rel_path(dest_rel_path)?;
    std::fs::create_dir_all(dest_dir)
        .map_err(|e| RuntimeError::Io(format!("failed to create {}: {e}", dest_dir.display())))?;
    let canon_root = std::fs::canonicalize(dest_dir)
        .map_err(|e| RuntimeError::Io(format!("failed to canonicalize {}: {e}", dest_dir.display())))?;

    let segments: Vec<&str> = dest_rel_path.split('/').collect();
    let mut current = dest_dir.to_path_buf();
    for seg in &segments[..segments.len().saturating_sub(1)] {
        current.push(seg);
        match std::fs::symlink_metadata(&current) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(RuntimeError::UnsafePath(format!(
                        "symlink parent directory is forbidden: {}",
                        current.display()
                    )));
                }
                if !meta.is_dir() {
                    return Err(RuntimeError::UnsafePath(format!(
                        "parent path is not a directory: {}",
                        current.display()
                    )));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                std::fs::create_dir(&current).map_err(|err| {
                    RuntimeError::Io(format!(
                        "failed to create directory {}: {err}",
                        current.display()
                    ))
                })?;
            }
            Err(e) => {
                return Err(RuntimeError::Io(format!(
                    "failed to inspect directory {}: {e}",
                    current.display()
                )));
            }
        }
        let canon_cur = std::fs::canonicalize(&current).map_err(|e| {
            RuntimeError::Io(format!(
                "failed to canonicalize {}: {e}",
                current.display()
            ))
        })?;
        if !canon_cur.starts_with(&canon_root) {
            return Err(RuntimeError::UnsafePath(format!(
                "resolved directory escaped root: {}",
                current.display()
            )));
        }
    }

    let target = current.join(segments[segments.len() - 1]);
    if let Ok(meta) = std::fs::symlink_metadata(&target) {
        if meta.file_type().is_symlink() {
            return Err(RuntimeError::UnsafePath(format!(
                "symlink path is forbidden: {}",
                target.display()
            )));
        }
        if !meta.is_file() {
            return Err(RuntimeError::UnsafePath(format!(
                "expected regular file, found non-file: {}",
                target.display()
            )));
        }
    }
    Ok(target)
}

fn extract_reader_to_target_sync<R: Read>(
    reader: R,
    target: &Path,
    dest_rel_path: &str,
) -> Result<()> {
    let tmp_path = sibling_with_suffix(target, ".extract.tmp");
    if let Ok(meta) = std::fs::symlink_metadata(&tmp_path) {
        if meta.file_type().is_symlink() {
            return Err(RuntimeError::UnsafePath(format!(
                "symlink temp path is forbidden: {}",
                tmp_path.display()
            )));
        }
    }
    let mut out = std::fs::File::create(&tmp_path)
        .map_err(|e| RuntimeError::Io(format!("failed to create {}: {e}", tmp_path.display())))?;
    let copy_res = std::io::copy(&mut reader.take(MAX_EXTRACTED_FILE_BYTES + 1), &mut out);
    let copied = match copy_res {
        Ok(n) => n,
        Err(e) => {
            drop(out);
            let _ = std::fs::remove_file(&tmp_path);
            return Err(RuntimeError::Io(format!(
                "failed to extract {dest_rel_path}: {e}"
            )));
        }
    };
    if copied > MAX_EXTRACTED_FILE_BYTES {
        drop(out);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(RuntimeError::Io(format!(
            "extracted archive member '{dest_rel_path}' exceeds {MAX_EXTRACTED_FILE_BYTES} byte limit"
        )));
    }
    if let Err(e) = out.sync_all() {
        drop(out);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(RuntimeError::Io(format!(
            "failed to sync {}: {e}",
            tmp_path.display()
        )));
    }
    drop(out);

    #[cfg(unix)]
    {
        let is_runtime_bin = (dest_rel_path.starts_with("runtime/ffmpeg/")
            || dest_rel_path.starts_with("runtime/llama/"))
            && !dest_rel_path.to_ascii_lowercase().ends_with(".dll");
        if is_runtime_bin {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&tmp_path)
                .map_err(|e| RuntimeError::Io(format!("stat {}: {e}", tmp_path.display())))?
                .permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&tmp_path, perms)
                .map_err(|e| RuntimeError::Io(format!("chmod {}: {e}", tmp_path.display())))?;
        }
    }
    #[cfg(not(unix))]
    let _ = dest_rel_path;

    std::fs::rename(&tmp_path, target).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        RuntimeError::Io(format!(
            "failed to promote extracted {} -> {}: {e}",
            tmp_path.display(),
            target.display()
        ))
    })?;
    Ok(())
}

fn extract_verified_zip_archive_sync(
    artifact: &RuntimeArtifact,
    part_path: &Path,
    dest_dir: &Path,
    final_path: &Path,
) -> Result<PathBuf> {
    let zip_file = std::fs::File::open(part_path)
        .map_err(|e| RuntimeError::Io(format!("failed to open verified archive {}: {e}", part_path.display())))?;
    let mut archive = zip::ZipArchive::new(zip_file)
        .map_err(|e| RuntimeError::Io(format!("failed to read zip archive '{}': {e}", artifact.id)))?;

    let mut name_to_index = HashMap::with_capacity(archive.len());
    for i in 0..archive.len() {
        let entry = archive
            .by_index(i)
            .map_err(|e| RuntimeError::Io(format!("failed to inspect zip entry {i}: {e}")))?;
        if entry.is_file() {
            let entry_name = entry
                .name()
                .map_err(|e| RuntimeError::Io(format!("invalid zip entry name at {i}: {e}")))?;
            name_to_index.insert(entry_name.replace('\\', "/"), i);
        }
    }

    for spec in &artifact.archive_extract {
        validate_archive_entry_path(&spec.archive_path)?;
        let normalized_src = spec.archive_path.replace('\\', "/");
        let Some(&idx) = name_to_index.get(&normalized_src) else {
            return Err(RuntimeError::Io(format!(
                "archive '{}' is missing expected entry '{}'",
                artifact.id, spec.archive_path
            )));
        };
        let target = prepare_safe_file_path_sync(dest_dir, &spec.dest_rel_path)?;
        let entry = archive
            .by_index(idx)
            .map_err(|e| RuntimeError::Io(format!("failed to open zip entry '{}': {e}", spec.archive_path)))?;
        extract_reader_to_target_sync(entry, &target, &spec.dest_rel_path)?;
    }

    if let Some(dll_dir_rel) = artifact.extract_root_dlls_to.as_deref() {
        let trimmed_dir = dll_dir_rel.trim_end_matches('/');
        let mut root_dlls: Vec<(String, usize)> = Vec::new();
        for (name, &idx) in &name_to_index {
            if !name.contains('/')
                && !name.contains('\\')
                && !name.contains("..")
                && name.to_ascii_lowercase().ends_with(".dll")
            {
                root_dlls.push((name.clone(), idx));
            }
        }
        root_dlls.sort_by(|a, b| a.0.cmp(&b.0));
        for (dll_name, idx) in root_dlls {
            let rel = format!("{trimmed_dir}/{dll_name}");
            let target = prepare_safe_file_path_sync(dest_dir, &rel)?;
            let entry = archive
                .by_index(idx)
                .map_err(|e| RuntimeError::Io(format!("failed to open dll entry '{dll_name}': {e}")))?;
            extract_reader_to_target_sync(entry, &target, &rel)?;
        }
    }

    let _ = std::fs::remove_file(part_path);
    if !std::fs::symlink_metadata(final_path).is_ok_and(|m| !m.file_type().is_symlink() && m.is_file()) {
        return Err(RuntimeError::Io(format!(
            "verified archive '{}' did not produce expected target {}",
            artifact.id,
            final_path.display()
        )));
    }
    Ok(final_path.to_path_buf())
}

async fn verify_and_promote(
    artifact: &RuntimeArtifact,
    expected_sha: &str,
    dest_dir: &Path,
    part_path: &Path,
    final_path: &Path,
    quarantine_path: &Path,
) -> Result<PathBuf> {
    let (actual_sha, actual_len) = stream_sha256_file(part_path).await?;
    if !constant_time_eq_hex(&actual_sha, expected_sha) {
        quarantine_part_file(part_path, quarantine_path).await?;
        return Err(RuntimeError::Sha256Mismatch {
            artifact_id: artifact.id.clone(),
            expected: expected_sha.to_string(),
            actual: actual_sha,
            quarantine_path: quarantine_path.to_path_buf(),
        });
    }
    if artifact.size_bytes > 0 && actual_len != artifact.size_bytes {
        quarantine_part_file(part_path, quarantine_path).await?;
        return Err(RuntimeError::SizeMismatch {
            artifact_id: artifact.id.clone(),
            actual: actual_len,
            expected: artifact.size_bytes,
            quarantine_path: quarantine_path.to_path_buf(),
        });
    }

    if artifact.uses_archive_extract() {
        let art = artifact.clone();
        let part = part_path.to_path_buf();
        let root = dest_dir.to_path_buf();
        let final_target = final_path.to_path_buf();
        return tokio::task::spawn_blocking(move || {
            extract_verified_zip_archive_sync(&art, &part, &root, &final_target)
        })
        .await
        .map_err(|e| RuntimeError::Io(format!("archive extraction task failed: {e}")))?;
    }

    ensure_not_symlink_if_exists(part_path).await?;
    let sync_file = OpenOptions::new()
        .write(true)
        .open(part_path)
        .await
        .map_err(|e| {
            RuntimeError::Io(format!(
                "failed to open {} for sync_all: {e}",
                part_path.display()
            ))
        })?;
    sync_file.sync_all().await.map_err(|e| {
        RuntimeError::Io(format!(
            "failed to sync {} before promote: {e}",
            part_path.display()
        ))
    })?;
    drop(sync_file);

    ensure_not_symlink_if_exists(final_path).await?;
    tokio::fs::rename(part_path, final_path)
        .await
        .map_err(|e| {
            RuntimeError::Io(format!(
                "failed to promote {} -> {}: {e}",
                part_path.display(),
                final_path.display()
            ))
        })?;
    Ok(final_path.to_path_buf())
}

fn parse_header_u64(resp: &reqwest::Response, name: reqwest::header::HeaderName) -> Option<u64> {
    resp.headers()
        .get(name)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
}

fn binary_available(bin: &Path) -> bool {
    if bin.as_os_str().is_empty() {
        return false;
    }
    if bin.components().count() > 1 || bin.is_absolute() {
        return is_runnable_file(bin);
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(bin);
            if is_runnable_file(&candidate) {
                return true;
            }
            #[cfg(windows)]
            {
                if candidate.extension().is_none() && is_runnable_file(&candidate.with_extension("exe")) {
                    return true;
                }
            }
        }
    }
    false
}

fn is_runnable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

/// Downloads `artifact` into `dest_dir.join(&artifact.dest_rel_path)` using HTTP `Range`
/// resume via a `.part` sibling file, streams SHA-256 verification without buffering the
/// full artifact in RAM, quarantines corrupted payloads to `.quarantine`, and atomically
/// promotes verified downloads into place.
pub async fn download_with_resume_and_verify(
    client: &Client,
    artifact: &RuntimeArtifact,
    dest_dir: &Path,
    on_progress: impl Fn(u64, u64),
) -> Result<PathBuf> {
    validate_artifact_id(&artifact.id)?;
    validate_dest_rel_path(&artifact.dest_rel_path)?;
    let url = validate_download_url(&artifact.url)?;
    let expected_sha = normalize_and_validate_sha256(&artifact.sha256)?;

    let (final_path, part_path, quarantine_path) =
        prepare_safe_target_paths(dest_dir, &artifact.dest_rel_path).await?;

    let mut existing_len = regular_file_len(&part_path).await.unwrap_or(0);
    if artifact.size_bytes > 0 {
        if existing_len > artifact.size_bytes {
            // Stale oversized .part file: restart cleanly from offset 0.
            existing_len = 0;
        } else if existing_len == artifact.size_bytes {
            on_progress(existing_len, existing_len);
            return verify_and_promote(
                artifact,
                &expected_sha,
                dest_dir,
                &part_path,
                &final_path,
                &quarantine_path,
            )
            .await;
        }
    }

    let mut allow_416_restart = true;
    let mut downloaded: u64;
    let total_bytes: u64;
    let expected_final_len: Option<u64>;

    loop {
        let mut req = client.get(url.clone());
        if existing_len > 0 {
            req = req.header(RANGE, format!("bytes={existing_len}-"));
        }
        let mut resp = req
            .send()
            .await
            .map_err(|e| RuntimeError::Http(format!("request to {url} failed: {e}")))?;
        let status = resp.status();

        if status == StatusCode::RANGE_NOT_SATISFIABLE && existing_len > 0 {
            let parsed_range = resp
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(parse_content_range);
            if let Some(ParsedContentRange::Unsatisfied { total: Some(total) }) = parsed_range {
                if total == existing_len {
                    on_progress(existing_len, total);
                    return verify_and_promote(
                        artifact,
                        &expected_sha,
                        dest_dir,
                        &part_path,
                        &final_path,
                        &quarantine_path,
                    )
                    .await;
                }
                if allow_416_restart {
                    allow_416_restart = false;
                    existing_len = 0;
                    continue;
                }
            }
            return Err(RuntimeError::HttpStatus {
                status,
                url: url.to_string(),
            });
        }

        let mut part_file = match status {
            StatusCode::PARTIAL_CONTENT => {
                // Even if existing_len == 0, validate Content-Range start matches requested offset.
                let raw_cr = resp
                    .headers()
                    .get(CONTENT_RANGE)
                    .and_then(|v| v.to_str().ok())
                    .ok_or_else(|| {
                        RuntimeError::InvalidContentRange(
                            "206 Partial Content response is missing Content-Range header"
                                .to_string(),
                        )
                    })?;
                let parsed = parse_content_range(raw_cr).ok_or_else(|| {
                    RuntimeError::InvalidContentRange(format!("malformed Content-Range: '{raw_cr}'"))
                })?;
                let (range_start, range_end, range_total) = match parsed {
                    ParsedContentRange::Range { start, end, total } => (start, end, total),
                    ParsedContentRange::Unsatisfied { .. } => {
                        return Err(RuntimeError::InvalidContentRange(format!(
                            "unexpected unsatisfied Content-Range on 206: '{raw_cr}'"
                        )));
                    }
                };
                if range_start != existing_len {
                    return Err(RuntimeError::InvalidContentRange(format!(
                        "Content-Range start {range_start} does not match requested offset {existing_len}"
                    )));
                }
                let content_len = parse_header_u64(&resp, CONTENT_LENGTH);
                expected_final_len = range_total
                    .or_else(|| content_len.map(|cl| existing_len.saturating_add(cl)))
                    .or(Some(range_end.saturating_add(1)));
                total_bytes = expected_final_len.unwrap_or(artifact.size_bytes);
                downloaded = existing_len;

                if existing_len > 0 {
                    OpenOptions::new()
                        .write(true)
                        .append(true)
                        .open(&part_path)
                        .await
                } else {
                    OpenOptions::new()
                        .create(true)
                        .write(true)
                        .truncate(true)
                        .open(&part_path)
                        .await
                }
                .map_err(|e| {
                    RuntimeError::Io(format!("failed to open {}: {e}", part_path.display()))
                })?
            }
            StatusCode::OK => {
                // Server ignored Range or this is a fresh download: restart cleanly from offset 0.
                let content_len = parse_header_u64(&resp, CONTENT_LENGTH);
                expected_final_len = content_len;
                total_bytes = content_len.unwrap_or(artifact.size_bytes);
                downloaded = 0;

                OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&part_path)
                    .await
                    .map_err(|e| {
                        RuntimeError::Io(format!("failed to create {}: {e}", part_path.display()))
                    })?
            }
            other => {
                return Err(RuntimeError::HttpStatus {
                    status: other,
                    url: url.to_string(),
                });
            }
        };

        on_progress(downloaded, total_bytes);

        let mut overrun = false;
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| RuntimeError::Http(format!("stream read failed for {url}: {e}")))?
        {
            part_file.write_all(&chunk).await.map_err(|e| {
                RuntimeError::Io(format!("failed to write {}: {e}", part_path.display()))
            })?;
            downloaded = downloaded.saturating_add(chunk.len() as u64);
            on_progress(downloaded, total_bytes);

            if artifact.size_bytes > 0 && downloaded > artifact.size_bytes {
                overrun = true;
                break;
            }
        }

        part_file.flush().await.map_err(|e| {
            RuntimeError::Io(format!("failed to flush {}: {e}", part_path.display()))
        })?;
        part_file.sync_all().await.map_err(|e| {
            RuntimeError::Io(format!("failed to sync {}: {e}", part_path.display()))
        })?;
        drop(part_file);

        if overrun {
            quarantine_part_file(&part_path, &quarantine_path).await?;
            return Err(RuntimeError::SizeMismatch {
                artifact_id: artifact.id.clone(),
                actual: downloaded,
                expected: artifact.size_bytes,
                quarantine_path,
            });
        }

        if let Some(expected_len) = expected_final_len {
            if downloaded < expected_len {
                return Err(RuntimeError::IncompleteDownload {
                    artifact_id: artifact.id.clone(),
                    downloaded,
                    expected: expected_len,
                });
            }
        }

        if total_bytes == 0 {
            on_progress(downloaded, downloaded);
        }

        break;
    }

    verify_and_promote(
        artifact,
        &expected_sha,
        dest_dir,
        &part_path,
        &final_path,
        &quarantine_path,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use boxing_coach::RoleModelCatalog;
    use boxing_storage::{MemorySecretStore, StorageRepo};

    #[tokio::test]
    async fn in_progress_guard_clears_state_on_drop_and_respects_job_id() {
        let repo = StorageRepo::open_sqlite(Path::new(":memory:"))
            .await
            .expect("sqlite");
        let secrets = Arc::new(MemorySecretStore::new());
        let catalog = Arc::new(RoleModelCatalog::from_entries(vec![]));
        let scheduler = JobScheduler::new(repo, secrets, PathBuf::from("/tmp"), catalog);
        let mgr = RuntimeManager::new(
            PathBuf::from("/tmp"),
            RuntimeManifest {
                schema_version: 1,
                artifacts: vec![],
            },
            scheduler,
        );

        {
            let mut states = mgr.inner.states.lock().unwrap();
            states.insert(
                "model-a".to_string(),
                ArtifactDownloadState {
                    in_progress: true,
                    active_job_id: Some("job-1".to_string()),
                    downloaded_bytes: 10,
                    total_bytes: 100,
                    last_error: None,
                },
            );
        }

        // Guard for stale job ID must not clear active job-1.
        {
            let _stale = InProgressGuard {
                inner: mgr.inner.clone(),
                artifact_id: "model-a".to_string(),
                job_id: "job-0".to_string(),
                active: true,
            };
        }
        assert!(mgr.inner.states.lock().unwrap()["model-a"].in_progress);

        // Guard for matching job ID clears in_progress on unexpected drop/panic.
        {
            let _active = InProgressGuard {
                inner: mgr.inner.clone(),
                artifact_id: "model-a".to_string(),
                job_id: "job-1".to_string(),
                active: true,
            };
        }
        let st = mgr.inner.states.lock().unwrap()["model-a"].clone();
        assert!(!st.in_progress);
        assert!(st.active_job_id.is_none());
        assert!(st.last_error.is_some());
    }
}
