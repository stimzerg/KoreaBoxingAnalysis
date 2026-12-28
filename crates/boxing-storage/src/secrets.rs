use std::collections::HashMap;
use std::sync::Mutex;

use crate::{Result, StorageError};

#[cfg(windows)]
const KEYRING_SERVICE: &str = "KoreaBoxingAnalysis";

pub trait SecretStore: Send + Sync {
    fn set_secret(&self, secret_ref: &str, value: &str) -> Result<()>;
    fn get_secret(&self, secret_ref: &str) -> Result<Option<String>>;
    fn delete_secret(&self, secret_ref: &str) -> Result<()>;
}

fn validate_secret_ref(secret_ref: &str) -> Result<()> {
    if secret_ref.trim().is_empty() {
        return Err(StorageError::SecretStore(
            "secret_ref must not be empty".to_string(),
        ));
    }
    Ok(())
}

/// OS Keyring-backed secret store.
/// Uses Windows Credential Manager on Windows; returns an explicit error on
/// headless non-Windows targets where no native keyring backend is enabled.
#[derive(Debug, Default, Clone, Copy)]
pub struct KeyringSecretStore;

impl SecretStore for KeyringSecretStore {
    fn set_secret(&self, secret_ref: &str, value: &str) -> Result<()> {
        validate_secret_ref(secret_ref)?;
        #[cfg(windows)]
        {
            let entry = keyring::Entry::new(KEYRING_SERVICE, secret_ref)
                .map_err(|e| StorageError::SecretStore(e.to_string()))?;
            entry
                .set_password(value)
                .map_err(|e| StorageError::SecretStore(e.to_string()))
        }
        #[cfg(not(windows))]
        {
            let _ = value;
            Err(StorageError::SecretStore(
                "OS keyring backend is only enabled on Windows; use MemorySecretStore in headless environments or tests".to_string(),
            ))
        }
    }

    fn get_secret(&self, secret_ref: &str) -> Result<Option<String>> {
        validate_secret_ref(secret_ref)?;
        #[cfg(windows)]
        {
            let entry = keyring::Entry::new(KEYRING_SERVICE, secret_ref)
                .map_err(|e| StorageError::SecretStore(e.to_string()))?;
            match entry.get_password() {
                Ok(secret) => Ok(Some(secret)),
                Err(keyring::Error::NoEntry) => Ok(None),
                Err(e) => Err(StorageError::SecretStore(e.to_string())),
            }
        }
        #[cfg(not(windows))]
        {
            Err(StorageError::SecretStore(
                "OS keyring backend is only enabled on Windows; use MemorySecretStore in headless environments or tests".to_string(),
            ))
        }
    }

    fn delete_secret(&self, secret_ref: &str) -> Result<()> {
        validate_secret_ref(secret_ref)?;
        #[cfg(windows)]
        {
            let entry = keyring::Entry::new(KEYRING_SERVICE, secret_ref)
                .map_err(|e| StorageError::SecretStore(e.to_string()))?;
            match entry.delete_credential() {
                Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
                Err(e) => Err(StorageError::SecretStore(e.to_string())),
            }
        }
        #[cfg(not(windows))]
        {
            Err(StorageError::SecretStore(
                "OS keyring backend is only enabled on Windows; use MemorySecretStore in headless environments or tests".to_string(),
            ))
        }
    }
}

/// In-memory `SecretStore` implementation for tests and headless environments.
#[derive(Debug, Default)]
pub struct MemorySecretStore {
    entries: Mutex<HashMap<String, String>>,
}

impl MemorySecretStore {
    pub fn new() -> Self {
        Self::default()
    }
}

impl SecretStore for MemorySecretStore {
    fn set_secret(&self, secret_ref: &str, value: &str) -> Result<()> {
        validate_secret_ref(secret_ref)?;
        let mut guard = self
            .entries
            .lock()
            .map_err(|_| StorageError::SecretStore("memory secret store lock poisoned".into()))?;
        guard.insert(secret_ref.to_string(), value.to_string());
        Ok(())
    }

    fn get_secret(&self, secret_ref: &str) -> Result<Option<String>> {
        validate_secret_ref(secret_ref)?;
        let guard = self
            .entries
            .lock()
            .map_err(|_| StorageError::SecretStore("memory secret store lock poisoned".into()))?;
        Ok(guard.get(secret_ref).cloned())
    }

    fn delete_secret(&self, secret_ref: &str) -> Result<()> {
        validate_secret_ref(secret_ref)?;
        let mut guard = self
            .entries
            .lock()
            .map_err(|_| StorageError::SecretStore("memory secret store lock poisoned".into()))?;
        guard.remove(secret_ref);
        Ok(())
    }
}
