use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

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
    session_locks: Arc<Mutex<HashMap<String, Arc<AsyncMutex<()>>>>>,
}

impl AppState {
    pub fn new(
        repo: StorageRepo,
        secrets: Arc<dyn SecretStore>,
        data_dir: PathBuf,
        catalog: Arc<RoleModelCatalog>,
    ) -> Self {
        Self {
            repo,
            secrets,
            data_dir,
            catalog,
            ffmpeg_bin: PathBuf::from("ffmpeg"),
            ffprobe_bin: PathBuf::from("ffprobe"),
            custom_dory_llama_bin: None,
            session_locks: Arc::new(Mutex::new(HashMap::new())),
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
