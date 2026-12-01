//! nanorouter startup.
//!
//! Startup is layered so that an operator can see exactly which contract
//! failed:
//!
//! 1. router environment and Mooncake JSON;
//! 2. tokenizer and chat template;
//! 3. the Mooncake store library, `setup()` and `health_check()`;
//! 4. worker probes (`/internal/info`) and layout validation;
//! 5. the periodic health loop and the HTTP listener.
//!
//! Steps 1-3 are fatal. A worker that is down at startup is only marked
//! unhealthy: `/health` still answers and the health loop keeps retrying, so a
//! router can be deployed before its workers.

use std::process::ExitCode;
use std::sync::Arc;

use anyhow::{Context, Result};
use nanorouter::config::{Mode, RouterConfig, WorkerRole};
use nanorouter::health::{self, ProbeReport};
use nanorouter::prefix::{MooncakeKeyStore, STORE_LIBRARY_ENV};
use nanorouter::registry::WorkerRegistry;
use nanorouter::server::{build_router, AppState, PrefixService};
use nanorouter::tokenizer::RouterTokenizer;

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("nanorouter: {error:#}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<()> {
    let config = Arc::new(RouterConfig::from_env().context("load router configuration")?);
    let tokenizer = Arc::new(
        RouterTokenizer::load(&config.tokenizer, config.chat_template.as_deref())
            .with_context(|| format!("load tokenizer from {}", config.tokenizer.display()))?,
    );
    let library = MooncakeKeyStore::load_library(None)
        .with_context(|| format!("load Mooncake store library ({STORE_LIBRARY_ENV})"))?;
    let store =
        Arc::new(MooncakeKeyStore::connect(&config.mooncake).context("connect to Mooncake")?);

    let registry = Arc::new(WorkerRegistry::from_config(&config));
    let http = reqwest::Client::builder()
        .build()
        .context("build HTTP client")?;

    print_summary(&config, &tokenizer, &library);

    let reports =
        health::probe_registry(&registry, &http, config.health_timeout, &config.model).await;
    print_probes(&reports);
    warn_about_roles(&config);
    if registry.healthy_count(None) == 0 {
        eprintln!(
            "nanorouter: warning: no worker is healthy at startup; serving /health only until a probe succeeds"
        );
    }

    let prefix = Arc::new(PrefixService::new(
        store,
        config.prefix_query_batch,
        config.prefix_query_concurrency,
    ));
    let state = Arc::new(AppState::new(
        Arc::clone(&config),
        tokenizer,
        Arc::clone(&registry),
        http.clone(),
        Some(prefix),
    ));

    // Keep the handle alive for the lifetime of the process; dropping it would
    // detach the loop but the loop itself is the only writer of worker health.
    let _health_loop = health::spawn_health_loop(
        registry,
        http,
        config.health_interval,
        config.health_timeout,
        config.model.clone(),
    );

    let listener = tokio::net::TcpListener::bind(config.listen)
        .await
        .with_context(|| format!("bind {}", config.listen))?;
    println!("nanorouter: listening on http://{}", config.listen);
    axum::serve(listener, build_router(state))
        .await
        .context("serve HTTP")?;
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

fn warn_about_roles(config: &RouterConfig) {
    let has = |role: WorkerRole| config.workers.iter().any(|worker| worker.role == role);
    match config.mode {
        Mode::Regular if !has(WorkerRole::Regular) => eprintln!(
            "nanorouter: warning: regular mode needs at least one `regular=` worker; \
             none is configured"
        ),
        Mode::Pd if !has(WorkerRole::Prefill) || !has(WorkerRole::Decode) => eprintln!(
            "nanorouter: warning: pd mode needs at least one `prefill=` and one `decode=` \
             worker; check NANO_ROUTER_WORKERS"
        ),
        _ => {}
    }
}

fn print_probes(reports: &[ProbeReport]) {
    println!("  worker probes    : {} checked", reports.len());
    for report in reports {
        match &report.result {
            Ok(info) => println!(
                "    - {} ok (role {}, model {}, scope {}, block {}, fingerprint {})",
                report.url,
                info.role,
                info.model,
                info.kv_scope,
                info.kv_block_size,
                info.kv_fingerprint
            ),
            Err(error) => println!("    - {} unhealthy: {error}", report.url),
        }
    }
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
