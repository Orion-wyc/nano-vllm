//! Thin wrapper around the official `mooncake_store` crate.
//!
//! The crate's `dlopen` backend loads `libmooncake_store.so` at run time.
//! Callers pass the shared library path shipped inside the Mooncake Python
//! wheel to [`MooncakeKeyStore::load_library`] before calling
//! [`MooncakeKeyStore::connect`].
//!
//! Unit tests never touch the native library; the round-trip test is ignored
//! and only runs when the test environment points at a real config and
//! library.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use mooncake_store::{MooncakeStore, StoreError};
use thiserror::Error;

use crate::config::MooncakeConfig;

#[derive(Debug, Error)]
pub enum MooncakeStoreError {
    #[error("Mooncake store library path is required: pass an explicit path")]
    MissingLibrary,
    #[error("Mooncake store library `{path}` does not exist")]
    LibraryNotFound { path: PathBuf },
    #[error("failed to load Mooncake store library `{path}`: {reason}")]
    LibraryLoad { path: PathBuf, reason: String },
    #[error("failed to initialise Mooncake store: {0}")]
    Setup(#[source] StoreError),
    #[error("Mooncake store health check failed: {0}")]
    HealthCheck(#[source] StoreError),
    #[error("Mooncake store operation failed: {0}")]
    Store(#[from] StoreError),
}

/// Existence-query client for prefix KV objects.
pub struct MooncakeKeyStore {
    store: Arc<MooncakeStore>,
}

impl std::fmt::Debug for MooncakeKeyStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MooncakeKeyStore").finish_non_exhaustive()
    }
}

impl MooncakeKeyStore {
    /// Load the Mooncake shared library from `path`.
    ///
    /// Returns the resolved path so the caller can log it. Call this at most
    /// once per process: `mooncake_store` rejects a second `load_library` call.
    ///
    /// # Errors
    ///
    /// Returns [`MooncakeStoreError::MissingLibrary`] for an empty path,
    /// [`MooncakeStoreError::LibraryNotFound`] when the file is absent, and
    /// [`MooncakeStoreError::LibraryLoad`] when the dynamic loader fails.
    pub fn load_library(path: Option<&Path>) -> Result<PathBuf, MooncakeStoreError> {
        let path = match path {
            Some(path) if !path.as_os_str().is_empty() => path.to_path_buf(),
            _ => return Err(MooncakeStoreError::MissingLibrary),
        };
        if !path.is_file() {
            return Err(MooncakeStoreError::LibraryNotFound { path });
        }
        mooncake_store::load_library(&path).map_err(|error| MooncakeStoreError::LibraryLoad {
            path: path.clone(),
            reason: error.to_string(),
        })?;
        Ok(path)
    }

    /// Create the store, apply `setup()` and verify master reachability.
    ///
    /// The `mooncake_store` library must already be loaded; see
    /// [`MooncakeKeyStore::load_library`]. Startup is expected to fail when the
    /// master is unreachable, matching the design's fail-fast rule.
    pub fn connect(config: &MooncakeConfig) -> Result<Self, MooncakeStoreError> {
        let store = MooncakeStore::new().map_err(MooncakeStoreError::Setup)?;
        store
            .setup(
                &config.local_hostname,
                &config.metadata_server,
                config.global_segment_size,
                config.local_buffer_size,
                &config.protocol,
                &config.device_name,
                &config.master_server_address,
            )
            .map_err(MooncakeStoreError::Setup)?;
        store
            .health_check()
            .map_err(MooncakeStoreError::HealthCheck)?;
        Ok(MooncakeKeyStore {
            store: Arc::new(store),
        })
    }

    pub fn health_check(&self) -> Result<(), MooncakeStoreError> {
        self.store
            .health_check()
            .map_err(MooncakeStoreError::HealthCheck)
    }

    /// Batch existence query. The result is aligned with `keys`; an error
    /// means the whole batch is unusable and callers must treat it as a miss
    /// while keeping any prefix confirmed by earlier batches.
    pub fn batch_is_exist(&self, keys: &[String]) -> Result<Vec<bool>, MooncakeStoreError> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        self.store
            .batch_is_exist(&refs)
            .map_err(MooncakeStoreError::from)
    }

    /// Shared handle for `spawn_blocking` callers.
    pub fn store(&self) -> Arc<MooncakeStore> {
        Arc::clone(&self.store)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_library_path_is_reported_without_touching_dlopen() {
        let error =
            MooncakeKeyStore::load_library(Some(Path::new("/nonexistent/libmooncake_store.so")))
                .expect_err("missing library must fail");
        match error {
            MooncakeStoreError::LibraryNotFound { path } => {
                assert_eq!(path, Path::new("/nonexistent/libmooncake_store.so"));
            }
            other => panic!("expected LibraryNotFound, got {other:?}"),
        }
    }

    #[test]
    fn empty_library_path_is_treated_as_unset() {
        match MooncakeKeyStore::load_library(Some(Path::new(""))) {
            Err(MooncakeStoreError::MissingLibrary) => {}
            other => panic!("expected MissingLibrary, got {other:?}"),
        }
    }

    /// Native round trip. Run explicitly with:
    ///
    /// ```bash
    /// export NANOROUTER_TEST_MOONCAKE_CONFIG=/path/to/mooncake.json
    /// export NANOROUTER_TEST_MOONCAKE_LIBRARY=.venv/lib/python3.12/site-packages/mooncake/libmooncake_store.so
    /// cargo test -- --ignored
    /// ```
    #[test]
    #[ignore = "requires libmooncake_store.so and a running Mooncake master"]
    fn native_batch_is_exist_round_trip() {
        let Ok(config_path) = std::env::var("NANOROUTER_TEST_MOONCAKE_CONFIG") else {
            eprintln!("skipping: NANOROUTER_TEST_MOONCAKE_CONFIG is not set");
            return;
        };
        let Ok(library_path) = std::env::var("NANOROUTER_TEST_MOONCAKE_LIBRARY") else {
            eprintln!("skipping: NANOROUTER_TEST_MOONCAKE_LIBRARY is not set");
            return;
        };
        let config = MooncakeConfig::from_file(Path::new(&config_path))
            .expect("valid NANOROUTER_TEST_MOONCAKE_CONFIG");
        MooncakeKeyStore::load_library(Some(Path::new(&library_path)))
            .expect("load libmooncake_store.so");
        let store = MooncakeKeyStore::connect(&config).expect("connect to Mooncake master");
        let hits = store
            .batch_is_exist(&["nano:test:v1:missing".to_string()])
            .expect("batch_is_exist");
        assert_eq!(hits, vec![false]);
    }
}
