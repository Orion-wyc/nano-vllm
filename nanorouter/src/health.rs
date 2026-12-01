//! Periodic worker health checks and layout validation.
//!
//! A probe is a `GET /internal/info`. The response must parse as
//! [`InternalInfo`] and pass these checks:
//!
//! - `status == "ok"` and `ready == true`;
//! - `role` matches the flag it was registered under (`--workers`,
//!   `--prefill` or `--decode`);
//! - `model` matches `--model`;
//! - `max_model_len` is absent or greater than zero;
//! - `kv_scope` and `kv_fingerprint` are non-empty and `kv_block_size > 0`;
//! - the `(scope, block_size, has_state, fingerprint)` tuple matches the first
//!   worker of the same role (the baseline). A mismatch quarantines the worker
//!   until it is restarted, as the design requires.
//!
//! Probe failures are recorded as breaker failures, so a worker that stops
//! answering also opens its circuit even when no client traffic is flowing.

use std::sync::Arc;
use std::time::Duration;

use reqwest::Client;
use thiserror::Error;
use tokio::task::{JoinHandle, JoinSet};

use crate::config::{WorkerRole, WorkerSpec};
use crate::internal::{parse_worker_role, InternalInfo, INFO_PATH};
use crate::registry::{WorkerLayout, WorkerRegistry};

#[derive(Debug, Error)]
pub enum HealthError {
    #[error("worker `{url}` did not answer {INFO_PATH}: {source}")]
    Transport {
        url: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("worker `{url}` answered {INFO_PATH} with HTTP {status}")]
    Status { url: String, status: u16 },
    #[error("worker `{url}` returned an invalid {INFO_PATH} body: {source}")]
    Decode {
        url: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("worker `{url}` reported an invalid layout: {detail}")]
    Invalid { url: String, detail: String },
}

pub fn info_url(base: &str) -> String {
    format!("{}{}", base.trim_end_matches('/'), INFO_PATH)
}

/// Validate the fields the router relies on. Shared by the startup probe and
/// the periodic loop.
pub fn validate_info(
    info: &InternalInfo,
    role: WorkerRole,
    model: &str,
    url: &str,
) -> Result<(), HealthError> {
    let invalid = |detail: String| HealthError::Invalid {
        url: url.to_string(),
        detail,
    };

    if !info.status.eq_ignore_ascii_case("ok") {
        return Err(invalid(format!(
            "status is `{}` (expected `ok`)",
            info.status
        )));
    }
    if !info.ready {
        return Err(invalid("ready is false".to_string()));
    }
    let reported = parse_worker_role(&info.role);
    if reported != Some(role) {
        return Err(invalid(format!(
            "role is `{}` (expected `{role}`)",
            info.role
        )));
    }
    if info.model != model {
        return Err(invalid(format!(
            "model is `{}` (expected `{model}`)",
            info.model
        )));
    }
    if info.max_model_len == Some(0) {
        return Err(invalid("max_model_len is zero".to_string()));
    }
    if info.kv_scope.trim().is_empty() {
        return Err(invalid("kv_scope is empty".to_string()));
    }
    if info.kv_block_size == 0 {
        return Err(invalid("kv_block_size is zero".to_string()));
    }
    if info.kv_fingerprint.trim().is_empty() {
        return Err(invalid("kv_fingerprint is empty".to_string()));
    }
    Ok(())
}

/// Probe one worker and validate its layout.
pub async fn probe_worker(
    client: &Client,
    spec: &WorkerSpec,
    timeout: Duration,
    model: &str,
) -> Result<InternalInfo, HealthError> {
    let url = info_url(&spec.url);
    let response = client
        .get(&url)
        .timeout(timeout)
        .send()
        .await
        .map_err(|source| HealthError::Transport {
            url: spec.url.clone(),
            source,
        })?;

    let status = response.status();
    if !status.is_success() {
        return Err(HealthError::Status {
            url: spec.url.clone(),
            status: status.as_u16(),
        });
    }

    let body = response
        .text()
        .await
        .map_err(|source| HealthError::Transport {
            url: spec.url.clone(),
            source,
        })?;
    let info: InternalInfo = serde_json::from_str(&body).map_err(|source| HealthError::Decode {
        url: spec.url.clone(),
        source,
    })?;

    validate_info(&info, spec.role, model, &spec.url)?;
    Ok(info)
}

/// One worker's probe outcome.
#[derive(Debug, Clone)]
pub struct ProbeReport {
    pub index: usize,
    pub url: String,
    pub result: Result<InternalInfo, String>,
}

impl ProbeReport {
    pub fn is_healthy(&self) -> bool {
        self.result.is_ok()
    }
}

/// Probe every registered worker concurrently and apply the results.
///
/// Layout baselines live in the registry, so the first successful probe of a
/// role establishes the expected tuple and later drift is rejected even if the
/// worker that provided the baseline has since disappeared.
pub async fn probe_registry(
    registry: &WorkerRegistry,
    client: &Client,
    timeout: Duration,
    model: &str,
) -> Vec<ProbeReport> {
    let mut set: JoinSet<(usize, WorkerSpec, Result<InternalInfo, HealthError>)> = JoinSet::new();
    for (index, spec) in registry.specs() {
        let client = client.clone();
        let model = model.to_string();
        set.spawn(async move {
            let result = probe_worker(&client, &spec, timeout, &model).await;
            (index, spec, result)
        });
    }

    let mut reports = Vec::new();
    while let Some(joined) = set.join_next().await {
        let Ok((index, spec, result)) = joined else {
            continue;
        };
        let result = result.map_err(|error| error.to_string()).and_then(|info| {
            match registry.observe_layout(spec.role, &WorkerLayout::from_info(&info)) {
                Ok(()) => Ok(info),
                Err(expected) => Err(format!(
                    "layout drift: expected scope `{}` block {} has_state {} fingerprint `{}`, \
                         found scope `{}` block {} has_state {} fingerprint `{}`",
                    expected.scope,
                    expected.block_size,
                    expected.has_state,
                    expected.fingerprint,
                    info.kv_scope,
                    info.kv_block_size,
                    info.kv_has_state,
                    info.kv_fingerprint
                )),
            }
        });
        let report = ProbeReport {
            index,
            url: spec.url,
            result,
        };
        registry.mark_probe(index, report.result.clone());
        reports.push(report);
    }
    reports.sort_by_key(|report| report.index);
    reports
}

/// Start the periodic loop. The first tick is consumed so startup's own probe
/// is not immediately repeated.
pub fn spawn_health_loop(
    registry: Arc<WorkerRegistry>,
    client: Client,
    interval: Duration,
    timeout: Duration,
    model: String,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let interval = interval.max(Duration::from_millis(1));
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ticker.tick().await;
        loop {
            ticker.tick().await;
            let reports = probe_registry(&registry, &client, timeout, &model).await;
            for report in &reports {
                match &report.result {
                    Ok(_) => {}
                    Err(error) => {
                        eprintln!("nanorouter: worker {} unhealthy: {error}", report.url);
                    }
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(role: &str, model: &str) -> InternalInfo {
        InternalInfo {
            status: "ok".into(),
            ready: true,
            role: role.into(),
            model: model.into(),
            max_model_len: Some(4096),
            kv_scope: "scope".into(),
            kv_block_size: 256,
            kv_has_state: false,
            kv_fingerprint: "fp".into(),
            kv_planes: 16,
            kv_plane_bytes: 1024,
            kv_lookahead_tokens: 0,
            kv_capabilities: crate::internal::KvCapabilities {
                pool: true,
                transfer_engine: true,
            },
        }
    }

    #[test]
    fn url_join_handles_trailing_slashes() {
        assert_eq!(info_url("http://w:1"), "http://w:1/internal/info");
        assert_eq!(info_url("http://w:1/"), "http://w:1/internal/info");
        assert_eq!(info_url("http://w:1///"), "http://w:1/internal/info");
    }

    #[test]
    fn valid_info_passes_every_check() {
        validate_info(&info("P", "m"), WorkerRole::Prefill, "m", "http://w").expect("valid info");
        validate_info(&info("D", "m"), WorkerRole::Decode, "m", "http://w").expect("valid info");
        validate_info(&info("R", "m"), WorkerRole::Regular, "m", "http://w").expect("valid info");
    }

    #[test]
    fn every_field_is_checked() {
        let cases: Vec<(InternalInfo, WorkerRole, &str)> = vec![
            (
                InternalInfo {
                    status: "degraded".into(),
                    ..info("R", "m")
                },
                WorkerRole::Regular,
                "status",
            ),
            (
                InternalInfo {
                    ready: false,
                    ..info("R", "m")
                },
                WorkerRole::Regular,
                "ready",
            ),
            (info("D", "m"), WorkerRole::Regular, "role"),
            (info("R", "other"), WorkerRole::Regular, "model"),
            (
                InternalInfo {
                    max_model_len: Some(0),
                    ..info("R", "m")
                },
                WorkerRole::Regular,
                "max_model_len",
            ),
            (
                InternalInfo {
                    kv_scope: " ".into(),
                    ..info("R", "m")
                },
                WorkerRole::Regular,
                "kv_scope",
            ),
            (
                InternalInfo {
                    kv_block_size: 0,
                    ..info("R", "m")
                },
                WorkerRole::Regular,
                "kv_block_size",
            ),
            (
                InternalInfo {
                    kv_fingerprint: String::new(),
                    ..info("R", "m")
                },
                WorkerRole::Regular,
                "kv_fingerprint",
            ),
        ];
        for (info, role, field) in cases {
            match validate_info(&info, role, "m", "http://w") {
                Err(HealthError::Invalid { detail, .. }) => {
                    assert!(detail.contains(field), "`{field}` not in `{detail}`");
                }
                other => panic!("expected invalid {field}, got {other:?}"),
            }
        }
    }
}
