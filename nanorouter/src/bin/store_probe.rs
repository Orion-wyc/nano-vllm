//! Query Mooncake for a list of prefix keys and print the result as JSON.
//!
//! This is the reproducible probe used by
//! `scripts/verify_nanorouter_native_query.py`. It intentionally stays small:
//! load the shared library, connect with `MOONCAKE_CONFIG_PATH`, then call
//! `batch_is_exist`.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{bail, Context, Result};
use nanorouter::config::MooncakeConfig;
use nanorouter::prefix::{MooncakeKeyStore, STORE_LIBRARY_ENV};
use serde_json::json;

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("store_probe: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<ExitCode> {
    let mut config_path = env::var_os("MOONCAKE_CONFIG_PATH").map(PathBuf::from);
    let mut library_path = env::var_os(STORE_LIBRARY_ENV).map(PathBuf::from);
    let mut keys = Vec::new();

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" => config_path = args.next().map(PathBuf::from),
            "--library" => library_path = args.next().map(PathBuf::from),
            "--key" => keys.push(args.next().context("--key requires a value")?),
            other => keys.push(other.to_owned()),
        }
    }

    let config_path = config_path.context("MOONCAKE_CONFIG_PATH or --config is required")?;
    let config = MooncakeConfig::from_file(&config_path)
        .with_context(|| format!("parse {}", config_path.display()))?;
    if keys.is_empty() {
        bail!("at least one key is required");
    }

    let library = MooncakeKeyStore::load_library(library_path.as_deref())
        .with_context(|| format!("load Mooncake store library ({STORE_LIBRARY_ENV})"))?;
    let store = MooncakeKeyStore::connect(&config).context("connect to Mooncake")?;
    let hits = store
        .batch_is_exist(&keys)
        .context("batch_is_exist failed")?;

    println!(
        "{}",
        json!({
            "library": library,
            "master": config.master_server_address,
            "keys": keys,
            "hits": hits,
        })
    );
    Ok(ExitCode::SUCCESS)
}
