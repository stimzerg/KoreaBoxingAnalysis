use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::jobs::{JobRuntimeOverrides, JobScheduler};
use crate::runtime_mgr::{default_manifest, RuntimeManager, RuntimeManifest};
use boxing_coach::RoleModelCatalog;
use boxing_storage::{SecretStore, StorageRepo};
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};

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
}

impl AppState {
    pub fn new(
        repo: StorageRepo,
        secrets: Arc<dyn SecretStore>,
        data_dir: PathBuf,
        catalog: Arc<RoleModelCatalog>,
    ) -> Self {
        let session_locks = Arc::new(Mutex::new(HashMap::new()));
        let scheduler = JobScheduler::new_with_session_locks(
            repo.clone(),
            secrets.clone(),
            data_dir.clone(),
            catalog.clone(),
            session_locks.clone(),
        );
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
        }
    }

    pub fn with_scheduler(mut self, mut scheduler: JobScheduler) -> Self {
        scheduler.share_session_locks(self.session_locks.clone());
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
}
