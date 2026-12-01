//! Wire types for the worker internal API.
//!
//! These mirror the contract in the design document (§4.2) exactly: field
//! names are `snake_case`, unknown fields are tolerated so a newer worker can
//! add information, and every optional field has a default so older workers
//! keep working.
//!
//! The router never interprets `kv_transfer_params`; it validates that the
//! value is a JSON object and forwards it verbatim from prefill to decode.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::WorkerRole;
use crate::prefix::PrefixPlan;

/// Absolute path of the layout and capability endpoint.
pub const INFO_PATH: &str = "/internal/info";
/// Absolute path of the lightweight health endpoint.
pub const HEALTH_PATH: &str = "/internal/health";
/// Absolute path of the generation endpoint.
pub const GENERATE_PATH: &str = "/internal/generate";
/// Absolute path of the abort endpoint.
pub const ABORT_PATH: &str = "/internal/abort";

/// Optional pooling and transfer capabilities reported by a worker.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCapabilities {
    #[serde(default)]
    pub pool: bool,
    #[serde(default)]
    pub transfer_engine: bool,
}

/// `GET /internal/info` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InternalInfo {
    pub status: String,
    pub ready: bool,
    /// `P`/`D`/`R` (or the long names); see [`parse_worker_role`].
    pub role: String,
    pub model: String,
    /// Optional in the worker contract: `null` means the worker does not know
    /// its context limit. Zero is still rejected by the health check.
    #[serde(default)]
    pub max_model_len: Option<usize>,
    pub kv_scope: String,
    pub kv_block_size: usize,
    pub kv_has_state: bool,
    pub kv_fingerprint: String,
    #[serde(default)]
    pub kv_planes: usize,
    #[serde(default)]
    pub kv_plane_bytes: u64,
    #[serde(default)]
    pub kv_lookahead_tokens: usize,
    #[serde(default)]
    pub kv_capabilities: KvCapabilities,
}

/// Parse the `role` field of [`InternalInfo`].
///
/// Workers report short names (`P`, `D`, `R`) or the long names; both cases
/// are accepted so the contract can evolve without a router restart.
pub fn parse_worker_role(raw: &str) -> Option<WorkerRole> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "r" | "regular" => Some(WorkerRole::Regular),
        "p" | "prefill" => Some(WorkerRole::Prefill),
        "d" | "decode" => Some(WorkerRole::Decode),
        _ => None,
    }
}

/// Sampling parameters forwarded to the worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub ignore_eos: bool,
    pub stop: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams {
            max_tokens: 128,
            temperature: 1.0,
            top_p: 1.0,
            top_k: -1,
            ignore_eos: false,
            stop: Vec::new(),
        }
    }
}

/// `prefix_match` as sent to a worker.
///
/// Built from a [`PrefixPlan`]; `num_tokens` is the hit length (`H`) and
/// `resume_position` is `max(0, H - block_size)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixMatch {
    pub resume_position: usize,
    pub num_blocks: usize,
    pub num_tokens: usize,
    pub block_hashes: Vec<String>,
    pub state_key: Option<String>,
    pub reason: String,
}

impl PrefixMatch {
    pub fn from_plan(plan: &PrefixPlan) -> Self {
        PrefixMatch {
            resume_position: plan.resume_position,
            num_blocks: plan.matched_blocks,
            num_tokens: plan.hit_tokens,
            block_hashes: plan.block_hashes.clone(),
            state_key: plan.state_key.clone(),
            reason: plan.reason.as_str().to_string(),
        }
    }

    /// A single matched block only feeds workload estimation; the design says
    /// it must not be forwarded as a reusable prefix.
    pub fn plan_is_reusable(plan: &PrefixPlan) -> bool {
        plan.matched_blocks > 1
    }
}

/// `POST /internal/generate` request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InternalGenerateRequest {
    pub request_id: String,
    pub token_ids: Vec<u32>,
    pub sampling: SamplingParams,
    pub prefix_match: Option<PrefixMatch>,
    pub kv_transfer_params: Option<Value>,
    pub stream: bool,
}

/// Token accounting reported by a worker.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
}

impl Usage {
    pub fn new(prompt_tokens: u64, completion_tokens: u64) -> Self {
        Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        }
    }

    /// Combine P and D usage. Decode wins on prompt tokens when it reports
    /// them (it saw the full prompt through the handoff); otherwise the
    /// prefill count is kept. Completion tokens come from decode.
    pub fn merge(prefill: Option<Usage>, decode: Option<Usage>) -> Option<Usage> {
        match (prefill, decode) {
            (None, None) => None,
            (Some(prefill), None) => Some(prefill),
            (None, Some(decode)) => Some(decode),
            (Some(prefill), Some(decode)) => {
                let prompt_tokens = if decode.prompt_tokens > 0 {
                    decode.prompt_tokens
                } else {
                    prefill.prompt_tokens
                };
                let completion_tokens = if decode.completion_tokens > 0 {
                    decode.completion_tokens
                } else {
                    prefill.completion_tokens
                };
                Some(Usage::new(prompt_tokens, completion_tokens))
            }
        }
    }
}

/// One generation event. Non-stream workers return a single event; stream
/// workers send one per SSE frame.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InternalEvent {
    #[serde(default)]
    pub request_id: String,
    #[serde(default)]
    pub seq_id: Option<u64>,
    #[serde(default)]
    pub token_ids: Vec<u32>,
    #[serde(default)]
    pub delta_text: String,
    /// Full text extension reported by the nano-vllm worker. The router uses
    /// it for non-stream responses and ignores it while streaming, where
    /// `delta_text` is authoritative.
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub finished: bool,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub usage: Option<Usage>,
    #[serde(default)]
    pub kv_transfer_params: Option<Value>,
    /// Filled in by the router, not by the worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_role: Option<String>,
    /// Filled in by the router, not by the worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_id: Option<String>,
}

impl InternalEvent {
    /// A finished event carrying a protocol error, used when an upstream
    /// stream breaks after the response has started.
    pub fn protocol_error(request_id: impl Into<String>, message: impl Into<String>) -> Self {
        InternalEvent {
            request_id: request_id.into(),
            seq_id: None,
            token_ids: Vec::new(),
            delta_text: String::new(),
            text: String::new(),
            finished: true,
            finish_reason: Some(message.into()),
            usage: None,
            kv_transfer_params: None,
            worker_role: None,
            worker_id: None,
        }
    }
}

/// Fold a batch of events into one, for workers that answer non-stream
/// requests with an array of frames.
pub fn merge_events(events: Vec<InternalEvent>) -> Option<InternalEvent> {
    let mut iter = events.into_iter();
    let mut merged = iter.next()?;
    for event in iter {
        merged.token_ids.extend(event.token_ids);
        merged.delta_text.push_str(&event.delta_text);
        if !event.text.is_empty() {
            merged.text = event.text;
        }
        merged.finished |= event.finished;
        if event.finish_reason.is_some() {
            merged.finish_reason = event.finish_reason;
        }
        if event.usage.is_some() {
            merged.usage = event.usage;
        }
        if event.kv_transfer_params.is_some() {
            merged.kv_transfer_params = event.kv_transfer_params;
        }
        if !event.request_id.is_empty() {
            merged.request_id = event.request_id;
        }
        if event.worker_role.is_some() {
            merged.worker_role = event.worker_role;
        }
        if event.worker_id.is_some() {
            merged.worker_id = event.worker_id;
        }
    }
    Some(merged)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_accepts_short_roles_and_optional_capabilities() {
        let json = serde_json::json!({
            "status": "ok",
            "ready": true,
            "role": "P",
            "model": "m",
            "max_model_len": 4096,
            "kv_scope": "s",
            "kv_block_size": 256,
            "kv_has_state": false,
            "kv_fingerprint": "f"
        });
        let info: InternalInfo = serde_json::from_value(json).expect("parse minimal info");
        assert_eq!(parse_worker_role(&info.role), Some(WorkerRole::Prefill));
        assert_eq!(info.kv_planes, 0);
        assert!(!info.kv_capabilities.pool);
    }

    #[test]
    fn generate_request_uses_the_documented_field_names() {
        let request = InternalGenerateRequest {
            request_id: "r1".into(),
            token_ids: vec![1, 2],
            sampling: SamplingParams::default(),
            prefix_match: None,
            kv_transfer_params: None,
            stream: true,
        };
        let value = serde_json::to_value(&request).unwrap();
        assert_eq!(value["request_id"], "r1");
        assert_eq!(value["token_ids"], serde_json::json!([1, 2]));
        assert_eq!(value["sampling"]["max_tokens"], 128);
        assert!(value.get("prefix_match").is_some());
        assert!(value.get("kv_transfer_params").is_some());
        assert_eq!(value["stream"], true);
    }

    #[test]
    fn usage_merge_prefers_decode_prompt_tokens() {
        let prefill = Usage::new(100, 1);
        let decode = Usage::new(101, 20);
        let merged = Usage::merge(Some(prefill), Some(decode)).unwrap();
        assert_eq!(merged, Usage::new(101, 20));

        let merged = Usage::merge(Some(prefill), Some(Usage::default())).unwrap();
        assert_eq!(merged, Usage::new(100, 1));

        assert_eq!(Usage::merge(None, None), None);
    }

    #[test]
    fn event_batches_are_folded() {
        let first = InternalEvent {
            request_id: "r".into(),
            token_ids: vec![1],
            delta_text: "a".into(),
            finished: false,
            ..serde_json::from_value(serde_json::json!({})).unwrap()
        };
        let second = InternalEvent {
            request_id: "r".into(),
            token_ids: vec![2],
            delta_text: "b".into(),
            finished: true,
            finish_reason: Some("stop".into()),
            usage: Some(Usage::new(1, 2)),
            ..serde_json::from_value(serde_json::json!({})).unwrap()
        };
        let merged = merge_events(vec![first, second]).unwrap();
        assert_eq!(merged.token_ids, vec![1, 2]);
        assert_eq!(merged.delta_text, "ab");
        assert!(merged.finished);
        assert_eq!(merged.finish_reason.as_deref(), Some("stop"));
        assert_eq!(merged.usage, Some(Usage::new(1, 2)));
    }

    #[test]
    fn prefix_match_comes_from_the_plan() {
        let plan = PrefixPlan {
            prompt_tokens: 100,
            hit_tokens: 64,
            resume_position: 0,
            candidate_tokens: 64,
            matched_blocks: 8,
            reason: crate::prefix::MatchReason::PartialHit,
            block_hashes: vec!["h".into()],
            state_key: Some("state".into()),
        };
        let wire = PrefixMatch::from_plan(&plan);
        assert_eq!(wire.num_blocks, 8);
        assert_eq!(wire.num_tokens, 64);
        assert_eq!(wire.reason, "partial_hit");
        assert_eq!(wire.state_key.as_deref(), Some("state"));
    }
}
