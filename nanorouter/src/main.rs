//! nanorouter startup checks.
//!
//! The HTTP front end is not implemented yet. This binary performs the startup
//! sequence from the design up to the point where workers are probed: it loads
//! the configuration, the tokenizer (with its chat template) and the Mooncake
//! store client, then prints what it would serve with. Every failure exits
//! non-zero.

use std::process::ExitCode;

use anyhow::{Context, Result};
use nanorouter::config::RouterConfig;
use nanorouter::prefix::{MooncakeKeyStore, STORE_LIBRARY_ENV};
use nanorouter::tokenizer::RouterTokenizer;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("nanorouter: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let config = RouterConfig::from_env().context("load router configuration")?;
    let tokenizer = RouterTokenizer::load(&config.tokenizer, config.chat_template.as_deref())
        .with_context(|| format!("load tokenizer from {}", config.tokenizer.display()))?;
    let library = MooncakeKeyStore::load_library(None)
        .with_context(|| format!("load Mooncake store library ({STORE_LIBRARY_ENV})"))?;
    // Keep the client alive until exit; the HTTP server will take ownership
    // of this handle once routes exist.
    let _store = MooncakeKeyStore::connect(&config.mooncake).context("connect to Mooncake")?;

    print_summary(&config, &tokenizer, &library);
    println!();
    println!("Worker probing, the health loop and HTTP routes are not implemented yet;");
    println!("startup checks passed.");
    Ok(())
}

fn print_summary(config: &RouterConfig, tokenizer: &RouterTokenizer, library: &std::path::Path) {
    println!("nanorouter {} startup summary", nanorouter::VERSION);
    println!("  mode             : {}", config.mode);
    println!("  listen           : {}", config.listen);
    println!("  model            : {}", config.model);
    println!("  policy           : {}", config.policy);
    println!("  workers          : {}", config.workers.len());
    for worker in &config.workers {
        println!("    - {worker}");
    }
    println!(
        "  tokenizer        : {} (vocab {})",
        tokenizer.path().display(),
        tokenizer.vocab_size()
    );
    match tokenizer.chat_template_source() {
        Some(source) => println!("  chat template    : {source}"),
        None => println!("  chat template    : none"),
    }
    println!(
        "  request timeout  : {} ms",
        config.request_timeout.as_millis()
    );
    println!(
        "  health           : every {} ms, timeout {} ms, {} attempt(s) per stage",
        config.health_interval.as_millis(),
        config.health_timeout.as_millis(),
        config.max_attempts
    );
    println!(
        "  circuit breaker  : {} failures, {} ms cooldown, {} half-open probe(s)",
        config.cb_failures,
        config.cb_cooldown.as_millis(),
        config.cb_halfopen_max
    );
    println!(
        "  prefix queries   : batch {}, concurrency {}",
        config.prefix_query_batch, config.prefix_query_concurrency
    );
    println!(
        "  mooncake metadata: {} via {}, master {}",
        config.mooncake.metadata_server,
        config.mooncake.protocol,
        config.mooncake.master_server_address
    );
    println!(
        "  mooncake sizes   : segment {}, local buffer {}",
        human_bytes(config.mooncake.global_segment_size),
        human_bytes(config.mooncake.local_buffer_size)
    );
    println!("  mooncake tenant  : {}", config.mooncake.tenant_id);
    println!("  mooncake library : {}", library.display());
    println!("  mooncake store   : connected, health_check ok");
}

fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}
