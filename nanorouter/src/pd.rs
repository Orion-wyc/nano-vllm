//! Two-stage P/D orchestration.
//!
//! ```text
//! select P -> /internal/generate (max_tokens = 1, prefix_match)
//!          <- first token + kv_transfer_params
//! select D -> /internal/generate (original sampling, kv_transfer_params)
//!          <- token stream
//! ```
//!
//! The router does not interpret the handoff payload. It checks that
//! `kv_transfer_params` is a JSON object and forwards it verbatim. A missing
//! handoff or a retryable transport error moves the worker to `excluded` and
//! tries the next candidate within `NANO_ROUTER_MAX_ATTEMPTS`.
//!
//! If prefill succeeds but no decode worker is available, the request fails
//! with [`PdError::NoDecodeWorker`] (`no_decode_worker`). The pinned prefill
//! blocks are released by the prefill worker's own timeout; the router has no
//! abort path in this stage.

use std::collections::HashSet;
use std::sync::Arc;

use serde_json::Value;
use thiserror::Error;

use crate::config::{Policy, WorkerRole};
use crate::internal::{InternalEvent, InternalGenerateRequest, PrefixMatch, SamplingParams, Usage};
use crate::proxy::{EventStream, ProxyClient, ProxyError};
use crate::registry::{InflightGuard, WorkerRegistry};

/// Prefill asks for exactly one token; decode regenerates from the handoff.
pub const PREFILL_MAX_TOKENS: usize = 1;

#[derive(Debug, Error)]
pub enum PdError {
    #[error("no prefill worker is available{detail}")]
    NoPrefillWorker { detail: String },
    #[error("no decode worker is available{detail}")]
    NoDecodeWorker { detail: String },
    #[error("prefill worker `{url}` returned no usable kv_transfer_params")]
    MissingHandoff { url: String },
    #[error(transparent)]
    Proxy(#[from] ProxyError),
}

impl PdError {
    pub fn code(&self) -> &'static str {
        match self {
            PdError::NoPrefillWorker { .. } => "no_prefill_worker",
            PdError::NoDecodeWorker { .. } => "no_decode_worker",
            PdError::MissingHandoff { .. } => "missing_handoff",
            PdError::Proxy(_) => "upstream_error",
        }
    }
}

/// Result of a successful prefill.
#[derive(Debug)]
pub struct PrefillOutcome {
    pub event: InternalEvent,
    pub worker_index: usize,
    pub url: String,
    pub kv_transfer_params: Value,
}

/// Result of a non-streaming decode.
#[derive(Debug)]
pub struct DecodeOutcome {
    pub event: InternalEvent,
    pub worker_index: usize,
    pub url: String,
}

/// A started decode stream plus its inflight ticket.
pub struct DecodeStream {
    pub stream: EventStream,
    pub worker_index: usize,
    pub url: String,
    guard: Option<InflightGuard>,
}

impl DecodeStream {
    /// The decode worker finished normally.
    pub fn success(&mut self) {
        if let Some(guard) = self.guard.take() {
            guard.success();
        }
    }

    /// A counted stream failure (transport error, truncated body).
    pub fn failure(&mut self) {
        if let Some(guard) = self.guard.take() {
            guard.failure();
        }
    }

    /// Split the stream from its guard so the HTTP layer can own both.
    pub fn into_parts(mut self) -> (EventStream, InflightGuard) {
        let guard = self
            .guard
            .take()
            .expect("decode stream guard is present exactly once");
        (self.stream, guard)
    }
}

/// Final non-streaming P/D result.
#[derive(Debug)]
pub struct PdResult {
    pub event: InternalEvent,
    pub prefill_worker: usize,
    pub decode_worker: usize,
}

/// Stateless orchestrator bound to a registry and policy.
pub struct PdOrchestrator {
    registry: Arc<WorkerRegistry>,
    proxy: ProxyClient,
    policy: Policy,
    max_attempts: usize,
}

impl PdOrchestrator {
    pub fn new(
        registry: Arc<WorkerRegistry>,
        proxy: ProxyClient,
        policy: Policy,
        max_attempts: usize,
    ) -> Self {
        PdOrchestrator {
            registry,
            proxy,
            policy,
            max_attempts: max_attempts.max(1),
        }
    }

    pub fn registry(&self) -> &Arc<WorkerRegistry> {
        &self.registry
    }

    /// Run prefill stage and return the handoff payload.
    pub async fn prefill(
        &self,
        request_id: &str,
        token_ids: &[u32],
        sampling: &SamplingParams,
        prefix_match: Option<PrefixMatch>,
        hit_tokens: usize,
    ) -> Result<PrefillOutcome, PdError> {
        let mut excluded = HashSet::new();
        let mut last_error: Option<ProxyError> = None;
        let prefill_sampling = SamplingParams {
            max_tokens: PREFILL_MAX_TOKENS,
            ..sampling.clone()
        };

        for _ in 0..self.max_attempts {
            let index = match self.registry.select_worker(
                self.policy,
                WorkerRole::Prefill,
                token_ids.len(),
                hit_tokens,
                &excluded,
            ) {
                Ok(index) => index,
                Err(_) => break,
            };
            let Some(guard) = self.registry.try_acquire(index) else {
                excluded.insert(index);
                continue;
            };
            let url = guard.url().to_string();
            let request = InternalGenerateRequest {
                request_id: request_id.to_string(),
                token_ids: token_ids.to_vec(),
                sampling: prefill_sampling.clone(),
                prefix_match: prefix_match.clone(),
                kv_transfer_params: None,
                stream: false,
            };

            match self.proxy.forward_non_stream(&url, &request).await {
                Ok(event) => match event.kv_transfer_params.clone() {
                    Some(params) => match validate_handoff(params) {
                        Ok(kv_transfer_params) => {
                            guard.success();
                            return Ok(PrefillOutcome {
                                event,
                                worker_index: index,
                                url,
                                kv_transfer_params,
                            });
                        }
                        Err(reason) => {
                            guard.failure();
                            eprintln!("nanorouter: prefill worker {url} bad handoff: {reason}");
                            excluded.insert(index);
                            last_error = Some(ProxyError::Decode {
                                url: url.clone(),
                                reason,
                            });
                        }
                    },
                    None => {
                        guard.failure();
                        eprintln!(
                            "nanorouter: prefill worker {url} returned no kv_transfer_params"
                        );
                        excluded.insert(index);
                        last_error = Some(ProxyError::Decode {
                            url: url.clone(),
                            reason: "missing kv_transfer_params".to_string(),
                        });
                    }
                },
                Err(error) => {
                    let retryable = error.retryable();
                    if error.counts_as_failure() {
                        guard.failure();
                    }
                    if retryable {
                        excluded.insert(index);
                        last_error = Some(error);
                    } else {
                        return Err(PdError::Proxy(error));
                    }
                }
            }
        }

        match last_error {
            Some(error) => Err(PdError::Proxy(error)),
            None => Err(PdError::NoPrefillWorker {
                detail: String::new(),
            }),
        }
    }

    /// Run the decode stage for an established handoff.
    pub async fn decode(
        &self,
        request_id: &str,
        token_ids: &[u32],
        sampling: &SamplingParams,
        kv_transfer_params: &Value,
        hit_tokens: usize,
    ) -> Result<DecodeOutcome, PdError> {
        let mut excluded = HashSet::new();
        let mut last_error: Option<ProxyError> = None;

        for _ in 0..self.max_attempts {
            let index = match self.registry.select_worker(
                self.policy,
                WorkerRole::Decode,
                token_ids.len(),
                hit_tokens,
                &excluded,
            ) {
                Ok(index) => index,
                Err(_) => break,
            };
            let Some(guard) = self.registry.try_acquire(index) else {
                excluded.insert(index);
                continue;
            };
            let url = guard.url().to_string();
            let request = InternalGenerateRequest {
                request_id: request_id.to_string(),
                token_ids: token_ids.to_vec(),
                sampling: sampling.clone(),
                prefix_match: None,
                kv_transfer_params: Some(kv_transfer_params.clone()),
                stream: false,
            };
            match self.proxy.forward_non_stream(&url, &request).await {
                Ok(event) => {
                    guard.success();
                    return Ok(DecodeOutcome {
                        event,
                        worker_index: index,
                        url,
                    });
                }
                Err(error) => {
                    if error.counts_as_failure() {
                        guard.failure();
                    }
                    if error.retryable() {
                        excluded.insert(index);
                        last_error = Some(error);
                    } else {
                        return Err(PdError::Proxy(error));
                    }
                }
            }
        }

        Err(decode_error(last_error))
    }

    /// Start a streaming decode. Retries happen before the response body is
    /// consumed; once [`DecodeStream`] is returned the caller owns the guard.
    #[allow(clippy::too_many_arguments)]
    pub async fn decode_stream(
        &self,
        request_id: &str,
        token_ids: &[u32],
        sampling: &SamplingParams,
        kv_transfer_params: &Value,
        hit_tokens: usize,
    ) -> Result<DecodeStream, PdError> {
        let mut excluded = HashSet::new();
        let mut last_error: Option<ProxyError> = None;

        for _ in 0..self.max_attempts {
            let index = match self.registry.select_worker(
                self.policy,
                WorkerRole::Decode,
                token_ids.len(),
                hit_tokens,
                &excluded,
            ) {
                Ok(index) => index,
                Err(_) => break,
            };
            let Some(guard) = self.registry.try_acquire(index) else {
                excluded.insert(index);
                continue;
            };
            let url = guard.url().to_string();
            let request = InternalGenerateRequest {
                request_id: request_id.to_string(),
                token_ids: token_ids.to_vec(),
                sampling: sampling.clone(),
                prefix_match: None,
                kv_transfer_params: Some(kv_transfer_params.clone()),
                stream: true,
            };
            match self.proxy.forward_stream(&url, &request).await {
                Ok(stream) => {
                    return Ok(DecodeStream {
                        stream,
                        worker_index: index,
                        url,
                        guard: Some(guard),
                    });
                }
                Err(error) => {
                    if error.counts_as_failure() {
                        guard.failure();
                    }
                    if error.retryable() {
                        excluded.insert(index);
                        last_error = Some(error);
                    } else {
                        return Err(PdError::Proxy(error));
                    }
                }
            }
        }

        Err(decode_error(last_error))
    }

    /// Non-streaming full P/D request.
    #[allow(clippy::too_many_arguments)]
    pub async fn run(
        &self,
        request_id: &str,
        token_ids: &[u32],
        sampling: &SamplingParams,
        prefix_match: Option<PrefixMatch>,
        hit_tokens: usize,
    ) -> Result<PdResult, PdError> {
        let prefill = self
            .prefill(request_id, token_ids, sampling, prefix_match, hit_tokens)
            .await?;
        let decode = self
            .decode(
                request_id,
                token_ids,
                sampling,
                &prefill.kv_transfer_params,
                hit_tokens,
            )
            .await?;

        let mut event = decode.event;
        event.request_id = request_id.to_string();
        event.usage = Usage::merge(prefill.event.usage, event.usage);
        event.worker_role = Some(WorkerRole::Decode.as_str().to_string());
        event.worker_id = Some(decode.url);
        Ok(PdResult {
            event,
            prefill_worker: prefill.worker_index,
            decode_worker: decode.worker_index,
        })
    }
}

fn decode_error(last_error: Option<ProxyError>) -> PdError {
    match last_error {
        // Decode workers existed but every attempt failed; surface the last
        // upstream error (502) rather than claiming the role is empty.
        Some(error) => PdError::Proxy(error),
        None => PdError::NoDecodeWorker {
            detail: String::new(),
        },
    }
}

/// A handoff must be a non-empty JSON object. Field-level validation is left
/// to the decode worker, which owns the layout fingerprint.
fn validate_handoff(params: Value) -> Result<Value, String> {
    match &params {
        Value::Object(object) if !object.is_empty() => Ok(params),
        Value::Object(_) => Err("kv_transfer_params is empty".to_string()),
        other => Err(format!(
            "kv_transfer_params must be an object, found {}",
            json_kind(other)
        )),
    }
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handoff_must_be_a_non_empty_object() {
        assert!(validate_handoff(serde_json::json!({"do_remote_prefill": true})).is_ok());
        assert!(validate_handoff(serde_json::json!({})).is_err());
        assert!(validate_handoff(serde_json::json!(null)).is_err());
        assert!(validate_handoff(serde_json::json!([1, 2])).is_err());
        assert!(validate_handoff(serde_json::json!("x")).is_err());
    }

    #[test]
    fn error_codes_match_the_http_contract() {
        let error = PdError::NoDecodeWorker {
            detail: String::new(),
        };
        assert_eq!(error.code(), "no_decode_worker");
        assert_eq!(error.to_string(), "no decode worker is available");
        assert_eq!(
            PdError::NoPrefillWorker {
                detail: ": x".into()
            }
            .to_string(),
            "no prefill worker is available: x"
        );
    }
}
