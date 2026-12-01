//! Run [`PrefixMatcher`] against Mooncake and print the plan as JSON.
//!
//! This is the reproducible probe used by
//! `scripts/verify_nanorouter_prefix_match.py`. It derives keys exactly like
//! the worker, queries `batch_is_exist` through `MooncakeKeyStore`, and writes
//! one [`PrefixPlan`] JSON object to stdout.
//!
//! Matching itself treats query errors as misses (design 3.5.3). To keep the
//! exit code meaningful, the probe first performs one synthetic existence
//! query: if the store path is broken it exits non-zero instead of reporting
//! a silent miss.
//!
//! ```text
//! prefix_probe --tokens 1,2,3,4 --scope demo --block-size 4 [--lookahead 0]
//!              [--has-state] [--batch-size 256]
//!              [--config mooncake.json] [--library libmooncake_store.so]
//! ```
//!
//! `MOONCAKE_CONFIG_PATH` and `MOONCAKE_STORE_LIBRARY` are used when the
//! matching flags are absent.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{bail, Context, Result};
use nanorouter::config::MooncakeConfig;
use nanorouter::prefix::{MooncakeKeyStore, PrefixKeyBuilder, PrefixMatcher, STORE_LIBRARY_ENV};

const DEFAULT_BATCH_SIZE: usize = 256;

struct Args {
    tokens: Vec<u32>,
    scope: String,
    block_size: usize,
    lookahead: usize,
    has_state: bool,
    batch_size: usize,
    config_path: Option<PathBuf>,
    library_path: Option<PathBuf>,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("prefix_probe: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let Some(args) = parse_args()? else {
        return Ok(());
    };

    let config_path = args
        .config_path
        .or_else(|| env::var_os("MOONCAKE_CONFIG_PATH").map(PathBuf::from))
        .context("MOONCAKE_CONFIG_PATH or --config is required")?;
    let config = MooncakeConfig::from_file(&config_path)
        .with_context(|| format!("parse {}", config_path.display()))?;

    let _library = MooncakeKeyStore::load_library(args.library_path.as_deref())
        .with_context(|| format!("load Mooncake store library ({STORE_LIBRARY_ENV})"))?;
    let store = MooncakeKeyStore::connect(&config).context("connect to Mooncake")?;

    // Fail loudly if the query path is unusable; the matcher would otherwise
    // absorb the error and report a miss.
    let preflight_key = format!("nano:probe:v1:{}:prefix-probe", args.scope);
    let preflight = store
        .batch_is_exist(&[preflight_key])
        .context("preflight batch_is_exist failed")?;
    if preflight.len() != 1 {
        bail!(
            "preflight batch_is_exist returned {} results for one key",
            preflight.len()
        );
    }

    let builder =
        PrefixKeyBuilder::new(args.scope, args.block_size).context("build prefix key builder")?;
    let matcher = PrefixMatcher::new(builder, args.has_state, args.lookahead, args.batch_size)
        .context("build prefix matcher")?;
    let plan = matcher.match_tokens(&args.tokens, &store);

    println!("{}", serde_json::to_string(&plan)?);
    Ok(())
}

/// Returns `Ok(None)` when help was requested.
fn parse_args() -> Result<Option<Args>> {
    let mut tokens: Option<Vec<u32>> = None;
    let mut scope: Option<String> = None;
    let mut block_size: Option<usize> = None;
    let mut lookahead = 0usize;
    let mut has_state = false;
    let mut batch_size = DEFAULT_BATCH_SIZE;
    let mut config_path = None;
    let mut library_path = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--tokens" => {
                let raw = args.next().context("--tokens requires a value")?;
                tokens = Some(parse_tokens(&raw)?);
            }
            "--scope" => scope = Some(args.next().context("--scope requires a value")?),
            "--block-size" => {
                block_size = Some(parse_usize(
                    &args.next().context("--block-size requires a value")?,
                    "--block-size",
                )?);
            }
            "--lookahead" => {
                lookahead = parse_usize(
                    &args.next().context("--lookahead requires a value")?,
                    "--lookahead",
                )?;
            }
            "--batch-size" => {
                batch_size = parse_usize(
                    &args.next().context("--batch-size requires a value")?,
                    "--batch-size",
                )?;
            }
            "--has-state" => has_state = true,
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
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            other => bail!("unknown argument `{other}` (try --help)"),
        }
    }

    let tokens = tokens.context("--tokens is required")?;
    if tokens.is_empty() {
        bail!("--tokens is empty");
    }
    let scope = scope.context("--scope is required")?;
    if scope.is_empty() {
        bail!("--scope must be non-empty");
    }
    let block_size = block_size.context("--block-size is required")?;
    if block_size == 0 {
        bail!("--block-size must be positive");
    }
    if batch_size == 0 {
        bail!("--batch-size must be positive");
    }

    Ok(Some(Args {
        tokens,
        scope,
        block_size,
        lookahead,
        has_state,
        batch_size,
        config_path,
        library_path,
    }))
}

fn parse_tokens(raw: &str) -> Result<Vec<u32>> {
    let mut tokens = Vec::new();
    for entry in raw.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        tokens.push(
            entry
                .parse::<u32>()
                .with_context(|| format!("token `{entry}` is not a uint32"))?,
        );
    }
    Ok(tokens)
}

fn parse_usize(raw: &str, flag: &str) -> Result<usize> {
    raw.trim()
        .parse::<usize>()
        .with_context(|| format!("{flag} expects a non-negative integer, found `{raw}`"))
}

fn print_usage() {
    println!("Usage: prefix_probe --tokens <csv> --scope <scope> --block-size <n> [options]");
    println!();
    println!("Options:");
    println!("  --lookahead <n>    trailing tokens reserved by the worker (default 0)");
    println!("  --has-state        require a state key at every block boundary");
    println!("  --batch-size <n>   keys per batch_is_exist call (default {DEFAULT_BATCH_SIZE})");
    println!("  --config <path>    Mooncake JSON config (default: $MOONCAKE_CONFIG_PATH)");
    println!("  --library <path>   libmooncake_store.so (default: $MOONCAKE_STORE_LIBRARY)");
    println!("  -h, --help         print this help");
}
