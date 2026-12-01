//! Router integration tests against a mock worker.
//!
//! The mock implements the internal API (`/internal/info` and
//! `/internal/generate`, including SSE) with axum. Every test starts real TCP
//! listeners on `127.0.0.1:0`, so the reqwest and axum code paths under test
//! are the same as in production.

use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use nanorouter::breaker::BreakerConfig;
use nanorouter::config::{Mode, MooncakeConfig, Policy, RouterConfig, WorkerRole, WorkerSpec};
use nanorouter::health;
use nanorouter::internal::{InternalGenerateRequest, PrefixMatch, SamplingParams};
use nanorouter::proxy::ProxyClient;
use nanorouter::registry::WorkerRegistry;
use nanorouter::selection::{self, Candidate};
use nanorouter::server::{build_router, AppState};
use nanorouter::tokenizer::RouterTokenizer;
use serde_json::{json, Value};

const MODEL: &str = "test-model";
const TOKENIZER_JSON: &str = r#"{
    "version": "1.0",
    "truncation": null,
    "padding": null,
    "added_tokens": [],
    "normalizer": null,
    "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": null,
    "decoder": null,
    "model": {
        "type": "WordLevel",
        "vocab": {"[UNK]": 0, "hello": 1, "world": 2, "decode": 3},
        "unk_token": "[UNK]"
    }
}"#;

// ---------------------------------------------------------------------------
// Mock worker
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct MockState {
    role: String,
    scope: String,
    block_size: usize,
    fingerprint: String,
    fail_next: AtomicUsize,
    generate_calls: AtomicUsize,
    captured: Mutex<Vec<Value>>,
}

struct MockWorker {
    url: String,
    state: Arc<MockState>,
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for MockWorker {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

impl MockWorker {
    async fn start(role: &str, scope: &str) -> Self {
        MockWorker::start_with(role, scope, 0).await
    }

    async fn start_failing(role: &str, scope: &str, failures: usize) -> Self {
        MockWorker::start_with(role, scope, failures).await
    }

    async fn start_with(role: &str, scope: &str, fail_next: usize) -> Self {
        let state = Arc::new(MockState {
            role: role.to_string(),
            scope: scope.to_string(),
            block_size: 16,
            fingerprint: "fp-1".to_string(),
            fail_next: AtomicUsize::new(fail_next),
            generate_calls: AtomicUsize::new(0),
            captured: Mutex::new(Vec::new()),
        });
        let app = Router::new()
            .route("/internal/info", get(mock_info))
            .route("/internal/generate", post(mock_generate))
            .route("/internal/health", get(|| async { "ok" }))
            .with_state(Arc::clone(&state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock worker");
        let address = listener.local_addr().expect("mock address");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        MockWorker {
            url: format!("http://{address}"),
            state,
            handle,
        }
    }

    fn spec(&self) -> WorkerSpec {
        WorkerSpec {
            role: match self.state.role.as_str() {
                "P" => WorkerRole::Prefill,
                "D" => WorkerRole::Decode,
                _ => WorkerRole::Regular,
            },
            url: self.url.clone(),
        }
    }
}

async fn mock_info(State(state): State<Arc<MockState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "ready": true,
        "role": state.role,
        "model": MODEL,
        "max_model_len": 4096,
        "kv_scope": state.scope,
        "kv_block_size": state.block_size,
        "kv_has_state": false,
        "kv_fingerprint": state.fingerprint,
        "kv_planes": 2,
        "kv_plane_bytes": 1024,
        "kv_lookahead_tokens": 0,
        "kv_capabilities": {"pool": false, "transfer_engine": true},
    }))
}

async fn mock_generate(State(state): State<Arc<MockState>>, Json(body): Json<Value>) -> Response {
    state.generate_calls.fetch_add(1, Ordering::SeqCst);
    if state.fail_next.load(Ordering::SeqCst) > 0 {
        state.fail_next.fetch_sub(1, Ordering::SeqCst);
        return (StatusCode::SERVICE_UNAVAILABLE, "worker down").into_response();
    }
    state
        .captured
        .lock()
        .expect("capture lock")
        .push(body.clone());

    let request_id = body
        .get("request_id")
        .and_then(Value::as_str)
        .unwrap_or("mock")
        .to_string();
    let streaming = body.get("stream").and_then(Value::as_bool).unwrap_or(false);

    if streaming {
        let frames = vec![
            json!({
                "request_id": request_id,
                "seq_id": 0,
                "token_ids": [10],
                "delta_text": "hello",
                "finished": false,
            })
            .to_string(),
            json!({
                "request_id": request_id,
                "seq_id": 1,
                "token_ids": [11],
                "delta_text": " world",
                "finished": false,
            })
            .to_string(),
            json!({
                "request_id": request_id,
                "seq_id": 2,
                "token_ids": [],
                "delta_text": "",
                "finished": true,
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
            })
            .to_string(),
        ];
        let body = stream::iter(
            frames
                .into_iter()
                .map(|data| Ok::<_, Infallible>(Event::default().data(data))),
        );
        Sse::new(body).into_response()
    } else {
        Json(json!({
            "request_id": request_id,
            "token_ids": [7, 8],
            "text": "hello world",
            "delta_text": "world",
            "finished": true,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
            "kv_transfer_params": {"do_remote_prefill": true, "transfer_id": "xfer-1"},
        }))
        .into_response()
    }
}

// ---------------------------------------------------------------------------
// Router helpers
// ---------------------------------------------------------------------------

static TEMP_COUNTER: AtomicU32 = AtomicU32::new(0);

fn tokenizer_path() -> PathBuf {
    let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "nanorouter-router-test-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create tokenizer dir");
    let path = dir.join("tokenizer.json");
    std::fs::write(&path, TOKENIZER_JSON).expect("write tokenizer");
    path
}

fn mooncake_config() -> MooncakeConfig {
    MooncakeConfig {
        local_hostname: "127.0.0.1".to_string(),
        metadata_server: "P2PHANDSHAKE".to_string(),
        global_segment_size: 64 << 20,
        local_buffer_size: 16 << 20,
        protocol: "tcp".to_string(),
        device_name: String::new(),
        master_server_address: "127.0.0.1:50051".to_string(),
        tenant_id: "default".to_string(),
    }
}

fn router_config(
    workers: Vec<WorkerSpec>,
    mode: Mode,
    attempts: usize,
    failures: usize,
) -> RouterConfig {
    RouterConfig {
        listen: "127.0.0.1:0".parse().expect("listen addr"),
        mode,
        model: MODEL.to_string(),
        workers,
        tokenizer: tokenizer_path(),
        chat_template: None,
        policy: Policy::PrefixAware,
        request_timeout: Duration::from_secs(5),
        max_attempts: attempts,
        health_interval: Duration::from_millis(100),
        health_timeout: Duration::from_millis(500),
        cb_failures: failures,
        cb_cooldown: Duration::from_secs(60),
        cb_halfopen_max: 1,
        prefix_query_batch: 16,
        prefix_query_concurrency: 2,
        mooncake: mooncake_config(),
        mooncake_library: PathBuf::from("/opt/mooncake/libmooncake_store.so"),
    }
}

fn registry_for(workers: &[WorkerSpec], failures: usize) -> Arc<WorkerRegistry> {
    Arc::new(WorkerRegistry::new(
        workers.to_vec(),
        BreakerConfig::new(failures, Duration::from_secs(60), 1),
    ))
}

async fn serve(state: Arc<AppState>) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind router");
    let address = listener.local_addr().expect("router address");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });
    (format!("http://{address}"), handle)
}

fn state_with(config: RouterConfig, registry: Arc<WorkerRegistry>) -> Arc<AppState> {
    let tokenizer = RouterTokenizer::load(&config.tokenizer, None).expect("load tokenizer");
    Arc::new(AppState::new(
        Arc::new(config),
        Arc::new(tokenizer),
        registry,
        reqwest::Client::new(),
        None,
    ))
}

fn worker_spec(role: WorkerRole, url: &str) -> WorkerSpec {
    WorkerSpec {
        role,
        url: url.to_string(),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn health_probe_parses_and_validates_info() {
    let worker = MockWorker::start("R", "scope-a").await;
    let client = reqwest::Client::new();
    let spec = worker.spec();

    let info = health::probe_worker(&client, &spec, Duration::from_secs(2), MODEL)
        .await
        .expect("probe succeeds");
    assert_eq!(info.role, "R");
    assert_eq!(info.model, MODEL);
    assert_eq!(info.kv_scope, "scope-a");
    assert_eq!(info.kv_block_size, 16);
    assert!(info.kv_capabilities.transfer_engine);

    let error = health::probe_worker(&client, &spec, Duration::from_secs(2), "other")
        .await
        .expect_err("model mismatch is rejected");
    assert!(error.to_string().contains("model"), "{error}");
}

#[tokio::test]
async fn health_probe_rejects_layout_drift() {
    let worker = MockWorker::start("R", "scope-a").await;
    let registry = registry_for(&[worker.spec()], 5);
    let client = reqwest::Client::new();

    let report = health::probe_registry(&registry, &client, Duration::from_secs(2), MODEL).await;
    assert!(report[0].is_healthy());
    assert_eq!(
        registry.layout_baseline(WorkerRole::Regular).unwrap().scope,
        "scope-a"
    );

    // A second worker with the same role but a different scope is rejected.
    let other = MockWorker::start("R", "scope-b").await;
    let registry = registry_for(&[other.spec()], 5);
    registry
        .observe_layout(
            WorkerRole::Regular,
            &nanorouter::registry::WorkerLayout {
                scope: "scope-a".into(),
                block_size: 16,
                has_state: false,
                fingerprint: "fp-1".into(),
            },
        )
        .unwrap();
    let report = health::probe_registry(&registry, &client, Duration::from_secs(2), MODEL).await;
    assert!(!report[0].is_healthy());
    let error = report[0].result.as_ref().expect_err("layout drift error");
    assert!(error.contains("layout drift"), "{error}");
    assert!(registry.healthy_indices(WorkerRole::Regular).is_empty());
}

#[tokio::test]
async fn non_stream_proxy_returns_the_worker_event() {
    let worker = MockWorker::start("R", "scope-a").await;
    let proxy = ProxyClient::new(reqwest::Client::new(), Duration::from_secs(2));
    let request = InternalGenerateRequest {
        request_id: "req-1".to_string(),
        token_ids: vec![1, 2, 3],
        sampling: SamplingParams::default(),
        prefix_match: None,
        kv_transfer_params: None,
        stream: false,
    };

    let event = proxy
        .forward_non_stream(&worker.url, &request)
        .await
        .expect("proxy call");
    assert_eq!(event.request_id, "req-1");
    assert_eq!(event.text, "hello world");
    assert_eq!(event.delta_text, "world");
    assert_eq!(event.token_ids, vec![7, 8]);
    assert!(event.finished);
    assert_eq!(event.usage.unwrap().total_tokens, 4);
    assert_eq!(worker.state.generate_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn sse_proxy_streams_and_parses_every_event() {
    let worker = MockWorker::start("R", "scope-a").await;
    let proxy = ProxyClient::new(reqwest::Client::new(), Duration::from_secs(2));
    let request = InternalGenerateRequest {
        request_id: "req-2".to_string(),
        token_ids: vec![1],
        sampling: SamplingParams::default(),
        prefix_match: None,
        kv_transfer_params: None,
        stream: true,
    };

    let mut stream = proxy
        .forward_stream(&worker.url, &request)
        .await
        .expect("stream opens");
    let mut texts = Vec::new();
    let mut terminal = None;
    while let Some(event) = stream.next_event().await {
        let event = event.expect("valid event");
        if event.finished {
            terminal = Some(event);
        } else {
            texts.push(event.delta_text);
        }
    }
    assert_eq!(texts, vec!["hello", " world"]);
    let terminal = terminal.expect("finished event");
    assert_eq!(terminal.usage.unwrap().total_tokens, 4);
    assert!(stream.terminal_seen());
}

#[tokio::test]
async fn router_returns_openai_json_for_completions() {
    let worker = MockWorker::start("R", "scope-a").await;
    let registry = registry_for(&[worker.spec()], 5);
    let client = reqwest::Client::new();
    health::probe_registry(&registry, &client, Duration::from_secs(2), MODEL).await;

    let (url, _handle) = serve(state_with(
        router_config(vec![worker.spec()], Mode::Regular, 2, 5),
        registry,
    ))
    .await;

    let response: Value = client
        .post(format!("{url}/v1/completions"))
        .json(&json!({"model": MODEL, "prompt": "hello world", "max_tokens": 8}))
        .send()
        .await
        .expect("router responds")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json body");

    assert_eq!(response["object"], "text_completion");
    assert_eq!(response["choices"][0]["text"], "hello world");
    assert_eq!(response["choices"][0]["finish_reason"], "stop");
    assert_eq!(response["usage"]["total_tokens"], 4);

    // The worker saw token IDs, never the prompt text.
    let captured = worker.state.captured.lock().unwrap();
    assert_eq!(captured[0]["token_ids"], json!([1, 2]));
}

#[tokio::test]
async fn router_streams_openai_chunks() {
    let worker = MockWorker::start("R", "scope-a").await;
    let registry = registry_for(&[worker.spec()], 5);
    let client = reqwest::Client::new();
    health::probe_registry(&registry, &client, Duration::from_secs(2), MODEL).await;

    let (url, _handle) = serve(state_with(
        router_config(vec![worker.spec()], Mode::Regular, 2, 5),
        registry,
    ))
    .await;

    let body = client
        .post(format!("{url}/v1/completions"))
        .json(&json!({"prompt": "hello", "stream": true}))
        .send()
        .await
        .expect("router responds")
        .error_for_status()
        .expect("200")
        .text()
        .await
        .expect("sse body");

    assert!(body.contains("\"object\":\"text_completion\""), "{body}");
    assert!(body.contains("\"text\":\"hello\""), "{body}");
    assert!(body.contains("\"text\":\" world\""), "{body}");
    assert!(body.contains("\"finish_reason\":\"stop\""), "{body}");
    assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
}

#[tokio::test]
async fn breaker_opens_after_worker_failures() {
    let worker = MockWorker::start_failing("R", "scope-a", 10).await;
    let registry = registry_for(&[worker.spec()], 1);
    let client = reqwest::Client::new();
    health::probe_registry(&registry, &client, Duration::from_secs(2), MODEL).await;

    let (url, _handle) = serve(state_with(
        router_config(vec![worker.spec()], Mode::Regular, 1, 1),
        Arc::clone(&registry),
    ))
    .await;

    let first = client
        .post(format!("{url}/v1/completions"))
        .json(&json!({"prompt": "hello"}))
        .send()
        .await
        .expect("router responds");
    assert_eq!(first.status(), StatusCode::BAD_GATEWAY);
    let snapshot = registry.snapshot();
    assert_eq!(snapshot[0].breaker, "open");
    assert!(registry.healthy_indices(WorkerRole::Regular).is_empty());

    let second = client
        .post(format!("{url}/v1/completions"))
        .json(&json!({"prompt": "hello"}))
        .send()
        .await
        .expect("router responds");
    assert_eq!(second.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body: Value = second.json().await.unwrap();
    assert_eq!(body["error"]["code"], "no_worker");

    // The breaker never dispatched the second request.
    assert_eq!(worker.state.generate_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn health_endpoint_answers_without_workers() {
    let registry = registry_for(&[worker_spec(WorkerRole::Regular, "http://127.0.0.1:9")], 5);
    let client = reqwest::Client::new();
    let reports =
        health::probe_registry(&registry, &client, Duration::from_millis(100), MODEL).await;
    assert!(!reports[0].is_healthy());

    let (url, _handle) = serve(state_with(
        router_config(
            vec![worker_spec(WorkerRole::Regular, "http://127.0.0.1:9")],
            Mode::Regular,
            1,
            5,
        ),
        registry,
    ))
    .await;

    let response = client
        .get(format!("{url}/health"))
        .send()
        .await
        .expect("health responds");
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["status"], "degraded");
    assert_eq!(body["workers_healthy"], 0);
    assert_eq!(body["workers_total"], 1);
}

#[tokio::test]
async fn prefix_aware_selection_prefers_lower_remaining_prefill() {
    let cursor = AtomicUsize::new(0);
    let candidates = vec![
        Candidate {
            index: 0,
            inflight: 0,
            healthy: true,
            available: true,
            hit_tokens: 0,
        },
        Candidate {
            index: 1,
            inflight: 3,
            healthy: true,
            available: true,
            hit_tokens: 64,
        },
    ];
    assert_eq!(
        selection::select(Policy::PrefixAware, &candidates, 100, &cursor).unwrap(),
        1
    );

    // Round-robin ignores the prefix saving and still uses registration order.
    let cursor = AtomicUsize::new(0);
    assert_eq!(
        selection::select(Policy::RoundRobin, &candidates, 100, &cursor).unwrap(),
        0
    );
}

#[tokio::test]
async fn pd_request_forwards_the_handoff_and_merges_usage() {
    let prefill = MockWorker::start("P", "scope-pd").await;
    let decode = MockWorker::start("D", "scope-pd").await;
    let registry = registry_for(&[prefill.spec(), decode.spec()], 5);
    let client = reqwest::Client::new();
    health::probe_registry(&registry, &client, Duration::from_secs(2), MODEL).await;

    let (url, _handle) = serve(state_with(
        router_config(vec![prefill.spec(), decode.spec()], Mode::Pd, 2, 5),
        registry,
    ))
    .await;

    let response: Value = client
        .post(format!("{url}/v1/completions"))
        .json(&json!({"prompt": "hello world", "max_tokens": 8}))
        .send()
        .await
        .expect("router responds")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .unwrap();
    assert_eq!(response["choices"][0]["text"], "hello world");

    let prefill_calls = prefill.state.captured.lock().unwrap();
    assert_eq!(prefill_calls[0]["sampling"]["max_tokens"], 1);
    let decode_calls = decode.state.captured.lock().unwrap();
    assert_eq!(
        decode_calls[0]["kv_transfer_params"]["transfer_id"],
        "xfer-1"
    );
    assert_eq!(decode_calls[0]["sampling"]["max_tokens"], 8);
}

#[tokio::test]
async fn pd_without_a_decode_worker_returns_no_decode_worker() {
    let prefill = MockWorker::start("P", "scope-pd").await;
    let registry = registry_for(&[prefill.spec()], 5);
    let client = reqwest::Client::new();
    health::probe_registry(&registry, &client, Duration::from_secs(2), MODEL).await;

    let (url, _handle) = serve(state_with(
        router_config(vec![prefill.spec()], Mode::Pd, 2, 5),
        registry,
    ))
    .await;

    let response = client
        .post(format!("{url}/v1/completions"))
        .json(&json!({"prompt": "hello"}))
        .send()
        .await
        .expect("router responds");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["error"]["code"], "no_decode_worker");
}

#[tokio::test]
async fn unhealthy_role_reports_no_worker() {
    let registry = registry_for(&[worker_spec(WorkerRole::Decode, "http://127.0.0.1:9")], 5);
    let (url, _handle) = serve(state_with(
        router_config(
            vec![worker_spec(WorkerRole::Decode, "http://127.0.0.1:9")],
            Mode::Regular,
            1,
            5,
        ),
        registry,
    ))
    .await;

    let response = reqwest::Client::new()
        .post(format!("{url}/v1/completions"))
        .json(&json!({"prompt": "hello"}))
        .send()
        .await
        .expect("router responds");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["error"]["code"], "no_worker");
}

#[test]
fn prefix_match_serialisation_matches_the_contract() {
    let plan = nanorouter::prefix::PrefixPlan {
        prompt_tokens: 100,
        hit_tokens: 64,
        resume_position: 48,
        candidate_tokens: 64,
        matched_blocks: 4,
        reason: nanorouter::prefix::MatchReason::PartialHit,
        block_hashes: vec!["a".into(), "b".into()],
        state_key: Some("nano:state:v1:s:h".into()),
    };
    assert!(PrefixMatch::plan_is_reusable(&plan));
    let wire = serde_json::to_value(PrefixMatch::from_plan(&plan)).unwrap();
    assert_eq!(wire["num_blocks"], 4);
    assert_eq!(wire["num_tokens"], 64);
    assert_eq!(wire["reason"], "partial_hit");
}

#[test]
fn worker_role_strings_round_trip() {
    for (role, text) in [
        (WorkerRole::Regular, "regular"),
        (WorkerRole::Prefill, "prefill"),
        (WorkerRole::Decode, "decode"),
    ] {
        assert_eq!(role.as_str(), text);
    }
}

#[tokio::test]
async fn stats_endpoint_reports_prefix_counters() {
    let worker = MockWorker::start("R", "scope-a").await;
    let config = router_config(vec![worker.spec()], Mode::Regular, 2, 2);
    let (base, handle) = serve(state_with(config, registry_for(&[], 2))).await;

    let response = reqwest::get(format!("{base}/stats"))
        .await
        .expect("stats request");
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = response.json().await.expect("stats json");
    assert_eq!(body["prefix_queries"], 0);
    assert_eq!(body["prefix_hit_requests"], 0);
    assert_eq!(body["prefix_hit_blocks"], 0);
    assert_eq!(body["prefix_hit_tokens"], 0);

    handle.abort();
}
