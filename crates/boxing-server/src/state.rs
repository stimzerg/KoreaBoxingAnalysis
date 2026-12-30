use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::jobs::{JobRuntimeOverrides, JobScheduler};
use crate::runtime_mgr::{default_manifest, RuntimeManager, RuntimeManifest};
use boxing_coach::RoleModelCatalog;
use boxing_domain::PoseFrame;
use boxing_storage::{read_bpose, BposeFile, BposeHeader, SecretStore, StorageError, StorageRepo};
use bytes::Bytes;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::Serialize;
use std::io::Write;
use tokio::sync::{Mutex as AsyncMutex, OnceCell, OwnedMutexGuard};

const MAX_CACHED_BPOSE_ENTRIES: usize = 3;

pub(crate) struct CachedPosesPayload {
    pub json: Bytes,
    pub gzip: Bytes,
}

#[derive(Clone)]
pub(crate) struct CachedBposeHandle {
    pub data: Arc<BposeFile>,
    pub etag: String,
    payload_cell: Arc<OnceCell<Arc<CachedPosesPayload>>>,
}

impl CachedBposeHandle {
    pub async fn get_or_build_payload(&self) -> Result<Arc<CachedPosesPayload>, String> {
        let data = self.data.clone();
        self.payload_cell
            .get_or_try_init(|| async move {
                tokio::task::spawn_blocking(move || {
                    #[derive(Serialize)]
                    struct PosesRef<'a> {
                        header: &'a BposeHeader,
                        frames: &'a [PoseFrame],
                    }

                    let json_vec = serde_json::to_vec(&PosesRef {
                        header: &data.header,
                        frames: &data.frames,
                    })
                    .map_err(|e| format!("serialize poses json: {e}"))?;

                    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
                    encoder
                        .write_all(&json_vec)
                        .map_err(|e| format!("gzip poses json: {e}"))?;
                    let gzip_vec = encoder
                        .finish()
                        .map_err(|e| format!("finish gzip poses json: {e}"))?;

                    Ok::<_, String>(Arc::new(CachedPosesPayload {
                        json: Bytes::from(json_vec),
                        gzip: Bytes::from(gzip_vec),
                    }))
                })
                .await
                .map_err(|e| format!("build poses payload task failed: {e}"))?
            })
            .await
            .map(Arc::clone)
    }
}

#[derive(Clone)]
pub(crate) struct CachedBposeEntry {
    path: PathBuf,
    file_len: u64,
    modified: Option<SystemTime>,
    handle: CachedBposeHandle,
}

pub(crate) type BposeCache = Arc<Mutex<Vec<CachedBposeEntry>>>;

pub(crate) fn invalidate_bpose_cache_entry(cache: &BposeCache, path: &Path) {
    let mut guard = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.retain(|entry| entry.path != path);
}

pub(crate) fn resolve_effective_media_bin(
    data_dir: &Path,
    fallback: &Path,
    stem: &str,
) -> PathBuf {
    let rt_dir = data_dir.join("runtime").join("ffmpeg");
    let exe_name = if cfg!(windows) {
        format!("{stem}.exe")
    } else {
        stem.to_string()
    };
    let mut candidates = vec![rt_dir.join(&exe_name)];
    if !cfg!(windows) {
        candidates.push(rt_dir.join(format!("{stem}.exe")));
    }
    for candidate in candidates {
        if let Ok(meta) = std::fs::symlink_metadata(&candidate) {
            if !meta.file_type().is_symlink() && meta.is_file() {
                return candidate;
            }
        }
    }
    fallback.to_path_buf()
}

#[derive(Clone)]
pub struct AppState {
    pub repo: StorageRepo,
    pub secrets: Arc<dyn SecretStore>,
    pub data_dir: PathBuf,
    pub catalog: Arc<RoleModelCatalog>,
    pub ffmpeg_bin: PathBuf,
    pub ffprobe_bin: PathBuf,
    pub custom_dory_llama_bin: Option<PathBuf>,
    pub scheduler: JobScheduler,
    pub runtime: RuntimeManager,
    session_locks: Arc<Mutex<HashMap<String, Arc<AsyncMutex<()>>>>>,
    bpose_cache: BposeCache,
}

impl AppState {
    pub fn new(
        repo: StorageRepo,
        secrets: Arc<dyn SecretStore>,
        data_dir: PathBuf,
        catalog: Arc<RoleModelCatalog>,
    ) -> Self {
        let session_locks = Arc::new(Mutex::new(HashMap::new()));
        let bpose_cache: BposeCache = Arc::new(Mutex::new(Vec::new()));
        let mut scheduler = JobScheduler::new_with_session_locks(
            repo.clone(),
            secrets.clone(),
            data_dir.clone(),
            catalog.clone(),
            session_locks.clone(),
        );
        scheduler.share_bpose_cache(bpose_cache.clone());
        let runtime = RuntimeManager::new(data_dir.clone(), default_manifest(), scheduler.clone());
        Self {
            repo,
            secrets,
            data_dir,
            catalog,
            ffmpeg_bin: PathBuf::from("ffmpeg"),
            ffprobe_bin: PathBuf::from("ffprobe"),
            custom_dory_llama_bin: None,
            scheduler,
            runtime,
            session_locks,
            bpose_cache,
        }
    }

    pub fn with_scheduler(mut self, mut scheduler: JobScheduler) -> Self {
        scheduler.share_session_locks(self.session_locks.clone());
        scheduler.share_bpose_cache(self.bpose_cache.clone());
        self.runtime.set_scheduler(scheduler.clone());
        self.scheduler = scheduler;
        self
    }

    pub fn with_runtime_manifest(mut self, manifest: RuntimeManifest) -> Self {
        self.runtime =
            RuntimeManager::new(self.data_dir.clone(), manifest, self.scheduler.clone());
        self
    }

    pub fn with_runtime_client(mut self, client: reqwest::Client) -> Self {
        self.runtime = self.runtime.with_client(client);
        self
    }

    pub fn effective_ffmpeg_bin(&self) -> PathBuf {
        resolve_effective_media_bin(&self.data_dir, &self.ffmpeg_bin, "ffmpeg")
    }

    pub fn effective_ffprobe_bin(&self) -> PathBuf {
        resolve_effective_media_bin(&self.data_dir, &self.ffprobe_bin, "ffprobe")
    }

    pub(crate) fn job_runtime_overrides(&self) -> JobRuntimeOverrides {
        JobRuntimeOverrides {
            ffmpeg_bin: self.effective_ffmpeg_bin(),
            ffprobe_bin: self.effective_ffprobe_bin(),
            custom_dory_llama_bin: self.custom_dory_llama_bin.clone(),
        }
    }

    pub async fn lock_session(&self, session_id: &str) -> OwnedMutexGuard<()> {
        let mutex = {
            let mut map = self
                .session_locks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            map.entry(session_id.to_string())
                .or_insert_with(|| Arc::new(AsyncMutex::new(())))
                .clone()
        };
        mutex.lock_owned().await
    }

    pub(crate) async fn read_bpose_handle_cached(
        &self,
        path: &Path,
    ) -> std::result::Result<CachedBposeHandle, StorageError> {
        let meta = tokio::fs::metadata(path).await?;
        let file_len = meta.len();
        let modified = meta.modified().ok();
        let key_path = path.to_path_buf();

        {
            let mut guard = self
                .bpose_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(pos) = guard.iter().position(|e| {
                e.path == key_path && e.file_len == file_len && e.modified == modified
            }) {
                let entry = guard.remove(pos);
                let handle = entry.handle.clone();
                guard.push(entry);
                return Ok(handle);
            }
        }

        let read_path = key_path.clone();
        let loaded = tokio::task::spawn_blocking(move || read_bpose(&read_path))
            .await
            .map_err(|e| StorageError::InvalidBpose(format!("pose read task failed: {e}")))??;
        let mod_nanos = modified
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let etag = format!("\"bpose-{file_len}-{mod_nanos}-{}\"", loaded.header.frame_count);
        let handle = CachedBposeHandle {
            data: Arc::new(loaded),
            etag,
            payload_cell: Arc::new(OnceCell::new()),
        };

        {
            let mut guard = self
                .bpose_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.retain(|e| e.path != key_path);
            if guard.len() >= MAX_CACHED_BPOSE_ENTRIES {
                guard.remove(0);
            }
            guard.push(CachedBposeEntry {
                path: key_path,
                file_len,
                modified,
                handle: handle.clone(),
            });
        }

        Ok(handle)
    }

    pub async fn read_bpose_cached(
        &self,
        path: &Path,
    ) -> std::result::Result<Arc<BposeFile>, StorageError> {
        self.read_bpose_handle_cached(path).await.map(|h| h.data)
    }

    pub fn invalidate_bpose_cache(&self, path: &Path) {
        invalidate_bpose_cache_entry(&self.bpose_cache, path);
    }
}
