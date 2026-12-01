//! Query Mooncake for a list of prefix keys and print the result as JSON.
//!
//! This is the reproducible probe used by
//! `scripts/verify_nanorouter_native_query.py`. It intentionally stays small:
//! load the shared library named by `--library`, connect with `--config`, then
//! call `batch_is_exist`.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{bail, Context, Result};
use nanorouter::config::MooncakeConfig;
use nanorouter::prefix::MooncakeKeyStore;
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
    let mut config_path: Option<PathBuf> = None;
    let mut library_path: Option<PathBuf> = None;
    let mut keys = Vec::new();

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" => {
                config_path = Some(PathBuf::from(
                    args.next().context("--config requires a value")?,
                ))
            }
            "--library" => {
                library_path = Some(PathBuf::from(
                    args.next().context("--library requires a value")?,
                ))
            }
            "--key" => keys.push(args.next().context("--key requires a value")?),
            other => keys.push(other.to_owned()),
        }
    }

    let config_path = config_path.context("--config is required")?;
    let config = MooncakeConfig::from_file(&config_path)
        .with_context(|| format!("parse {}", config_path.display()))?;
    if keys.is_empty() {
        bail!("at least one key is required");
    }

    let library_path = library_path.context("--library is required")?;
    let library = MooncakeKeyStore::load_library(Some(&library_path))
        .with_context(|| format!("load Mooncake store library {}", library_path.display()))?;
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
