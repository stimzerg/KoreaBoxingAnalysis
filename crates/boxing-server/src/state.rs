use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::jobs::{JobRuntimeOverrides, JobScheduler};
use boxing_coach::RoleModelCatalog;
use boxing_storage::{SecretStore, StorageRepo};
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};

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
        Self {
            repo,
            secrets,
            data_dir,
            catalog,
            ffmpeg_bin: PathBuf::from("ffmpeg"),
            ffprobe_bin: PathBuf::from("ffprobe"),
            custom_dory_llama_bin: None,
            scheduler,
            session_locks,
        }
    }

    pub fn with_scheduler(mut self, mut scheduler: JobScheduler) -> Self {
        scheduler.share_session_locks(self.session_locks.clone());
        self.scheduler = scheduler;
        self
    }

    pub(crate) fn job_runtime_overrides(&self) -> JobRuntimeOverrides {
        JobRuntimeOverrides {
            ffmpeg_bin: self.ffmpeg_bin.clone(),
            ffprobe_bin: self.ffprobe_bin.clone(),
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
