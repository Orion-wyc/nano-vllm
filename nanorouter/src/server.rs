//! Axum HTTP front end.
//!
//! The router owns tokenization and selection; workers only ever see
//! `token_ids`. Routes:
//!
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/completions`
//! - `POST /v1/chat/completions`
//!
//! Streaming responses are assembled from worker [`InternalEvent`]s into
//! OpenAI `chunk` objects, followed by `data: [DONE]`. `delta_text` is passed
//! through unchanged; the router never decodes token IDs.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::config::{Mode, RouterConfig, WorkerRole};
use crate::internal::{
    InternalEvent, InternalGenerateRequest, InternalInfo, PrefixMatch, SamplingParams, Usage,
};
use crate::pd::{PdError, PdOrchestrator};
use crate::prefix::{
    KeyExists, MatchReason, MooncakeKeyStore, PrefixKeyBuilder, PrefixMatcher, PrefixPlan,
};
use crate::proxy::{EventStream, ProxyClient, ProxyError};
use crate::registry::{InflightGuard, WorkerRegistry};
use crate::tokenizer::{ChatMessage, RouterTokenizer};

/// Prefix queries shared by all requests.
pub struct PrefixService {
    store: Arc<dyn KeyExists + Send + Sync>,
    batch_size: usize,
    permits: Arc<tokio::sync::Semaphore>,
}

impl PrefixService {
    pub fn new(store: Arc<MooncakeKeyStore>, batch_size: usize, concurrency: usize) -> Self {
        PrefixService::from_key_store(store, batch_size, concurrency)
    }

    pub fn from_key_store(
        store: Arc<dyn KeyExists + Send + Sync>,
        batch_size: usize,
        concurrency: usize,
    ) -> Self {
        PrefixService {
            store,
            batch_size: batch_size.max(1),
            permits: Arc::new(tokio::sync::Semaphore::new(concurrency.max(1))),
        }
    }

    /// Resolve the longest reusable prefix for `token_ids`.
    ///
    /// Workers that do not pool never see a query. Native store calls run on
    /// the blocking pool, capped by the configured concurrency.
    pub async fn plan(&self, info: &InternalInfo, token_ids: &[u32]) -> PrefixPlan {
        if !info.kv_capabilities.pool || token_ids.is_empty() {
            return PrefixPlan::empty(token_ids.len(), MatchReason::NoCandidate);
        }
        let builder = match PrefixKeyBuilder::new(info.kv_scope.clone(), info.kv_block_size) {
            Ok(builder) => builder,
            Err(_) => return PrefixPlan::empty(token_ids.len(), MatchReason::NoCandidate),
        };
        let matcher = match PrefixMatcher::new(
            builder,
            info.kv_has_state,
            info.kv_lookahead_tokens,
            self.batch_size,
        ) {
            Ok(matcher) => matcher,
            Err(_) => return PrefixPlan::empty(token_ids.len(), MatchReason::NoCandidate),
        };

        let Ok(permit) = self.permits.clone().acquire_owned().await else {
            return PrefixPlan::empty(token_ids.len(), MatchReason::MissingOrUnconfirmed);
        };
        let store = Arc::clone(&self.store);
        let tokens = token_ids.to_vec();
        let planned = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            matcher.match_tokens(&tokens, store.as_ref())
        })
        .await;
        match planned {
            Ok(plan) => plan,
            Err(_) => PrefixPlan::empty(token_ids.len(), MatchReason::MissingOrUnconfirmed),
        }
    }
}

/// Counters for prefix planning, exposed on `GET /stats`.
#[derive(Default)]
pub struct PrefixStats {
    queries: AtomicU64,
    hit_requests: AtomicU64,
    hit_blocks: AtomicU64,
    hit_tokens: AtomicU64,
}

impl PrefixStats {
    fn record(&self, plan: &PrefixPlan) {
        self.queries.fetch_add(1, Ordering::Relaxed);
        if plan.matched_blocks > 0 {
            self.hit_requests.fetch_add(1, Ordering::Relaxed);
            self.hit_blocks
                .fetch_add(plan.matched_blocks as u64, Ordering::Relaxed);
            self.hit_tokens
                .fetch_add(plan.hit_tokens as u64, Ordering::Relaxed);
        }
    }

    fn snapshot(&self) -> Value {
        json!({
            "prefix_queries": self.queries.load(Ordering::Relaxed),
            "prefix_hit_requests": self.hit_requests.load(Ordering::Relaxed),
            "prefix_hit_blocks": self.hit_blocks.load(Ordering::Relaxed),
            "prefix_hit_tokens": self.hit_tokens.load(Ordering::Relaxed),
        })
    }
}

/// Shared router state.
pub struct AppState {
    pub config: Arc<RouterConfig>,
    pub tokenizer: Arc<RouterTokenizer>,
    pub registry: Arc<WorkerRegistry>,
    pub proxy: ProxyClient,
    pub pd: PdOrchestrator,
    pub prefix: Option<Arc<PrefixService>>,
    pub prefix_timeout: Duration,
    pub stats: PrefixStats,
    created: u64,
    requests: AtomicU64,
}

impl AppState {
    pub fn new(
        config: Arc<RouterConfig>,
        tokenizer: Arc<RouterTokenizer>,
        registry: Arc<WorkerRegistry>,
        http: reqwest::Client,
        prefix: Option<Arc<PrefixService>>,
    ) -> Self {
        let proxy = ProxyClient::new(http, config.request_timeout);
        let pd = PdOrchestrator::new(
            Arc::clone(&registry),
            proxy.clone(),
            config.policy,
            config.max_attempts,
        );
        AppState {
            prefix_timeout: config.health_timeout,
            config,
            tokenizer,
            registry,
            proxy,
            pd,
            prefix,
            stats: PrefixStats::default(),
            created: unix_seconds(),
            requests: AtomicU64::new(0),
        }
    }

    fn next_request_id(&self) -> String {
        let sequence = self.requests.fetch_add(1, Ordering::Relaxed);
        format!("{}-{sequence}", self.created)
    }

    async fn prefix_plan(&self, role: WorkerRole, token_ids: &[u32]) -> PrefixPlan {
        let Some(service) = &self.prefix else {
            return PrefixPlan::empty(token_ids.len(), MatchReason::NoCandidate);
        };
        let Some(info) = self.registry.representative_info(role) else {
            return PrefixPlan::empty(token_ids.len(), MatchReason::NoCandidate);
        };
        match tokio::time::timeout(self.prefix_timeout, service.plan(&info, token_ids)).await {
            Ok(plan) => {
                if std::env::var_os("NANO_ROUTER_DEBUG_PREFIX").is_some() {
                    eprintln!(
                        "nanorouter: prefix plan role={} prompt={} matched={} hit={} reason={} state={} first_hash={}",
                        role.as_str(),
                        plan.prompt_tokens,
                        plan.matched_blocks,
                        plan.hit_tokens,
                        plan.reason.as_str(),
                        plan.state_key.is_some(),
                        plan.block_hashes.first().map(String::as_str).unwrap_or("-")
                    );
                }
                self.stats.record(&plan);
                plan
            }
            Err(_) => PrefixPlan::empty(token_ids.len(), MatchReason::MissingOrUnconfirmed),
        }
    }
}

/// Build the axum application.
pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/stats", get(stats))
        .route("/v1/models", get(models))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state)
}

async fn health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let workers = state.registry.snapshot();
    let healthy = workers
        .iter()
        .filter(|worker| worker.health == "healthy")
        .count();
    Json(json!({
        "status": if healthy > 0 { "ok" } else { "degraded" },
        "ready": healthy > 0,
        "mode": state.config.mode.as_str(),
        "model": state.config.model,
        "policy": state.config.policy.as_str(),
        "workers_healthy": healthy,
        "workers_total": workers.len(),
        "prefix_queries": state.prefix.is_some(),
        "workers": workers,
    }))
}

async fn stats(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.stats.snapshot())
}

async fn models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.config.model,
            "object": "model",
            "created": state.created,
            "owned_by": "nanorouter",
        }],
    }))
}

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: PromptInput,
    #[serde(default, alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    ignore_eos: Option<bool>,
    #[serde(default)]
    stop: Option<StopInput>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    n: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum PromptInput {
    Text(String),
    Tokens(Vec<u32>),
    Batch(Vec<String>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum StopInput {
    Single(String),
    Many(Vec<String>),
}

impl StopInput {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopInput::Single(text) => vec![text],
            StopInput::Many(texts) => texts,
        }
    }
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default, alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    ignore_eos: Option<bool>,
    #[serde(default)]
    stop: Option<StopInput>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    n: Option<usize>,
}

async fn completions(
    State(state): State<Arc<AppState>>,
    Json(request): Json<CompletionRequest>,
) -> Result<Response, ApiError> {
    ensure_model(&state, request.model.as_deref())?;
    if request.n.is_some_and(|n| n > 1) {
        return Err(ApiError::bad_request("`n` greater than 1 is not supported"));
    }
    let token_ids = match request.prompt {
        PromptInput::Text(text) => state.tokenizer.encode(&text).map_err(|error| {
            ApiError::bad_request(format!("failed to tokenize prompt: {error}"))
        })?,
        PromptInput::Tokens(tokens) => tokens,
        PromptInput::Batch(prompts) => {
            return Err(ApiError::bad_request(format!(
                "batch prompts are not supported (received {} prompts)",
                prompts.len()
            )))
        }
    };
    if token_ids.is_empty() {
        return Err(ApiError::bad_request("prompt must not be empty"));
    }
    let sampling = sampling_params(
        request.max_tokens,
        request.temperature,
        request.top_p,
        request.top_k,
        request.ignore_eos,
        request.stop,
    );
    generate(
        &state,
        token_ids,
        sampling,
        request.stream.unwrap_or(false),
        false,
    )
    .await
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    ensure_model(&state, request.model.as_deref())?;
    if request.n.is_some_and(|n| n > 1) {
        return Err(ApiError::bad_request("`n` greater than 1 is not supported"));
    }
    if request.messages.is_empty() {
        return Err(ApiError::bad_request("`messages` must not be empty"));
    }
    let token_ids = state
        .tokenizer
        .encode_chat(&request.messages)
        .map_err(|error| {
            ApiError::bad_request(format!("failed to render the chat template: {error}"))
        })?;
    if token_ids.is_empty() {
        return Err(ApiError::bad_request("rendered prompt must not be empty"));
    }
    let sampling = sampling_params(
        request.max_tokens,
        request.temperature,
        request.top_p,
        request.top_k,
        request.ignore_eos,
        request.stop,
    );
    generate(
        &state,
        token_ids,
        sampling,
        request.stream.unwrap_or(false),
        true,
    )
    .await
}

fn sampling_params(
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    ignore_eos: Option<bool>,
    stop: Option<StopInput>,
) -> SamplingParams {
    let defaults = SamplingParams::default();
    SamplingParams {
        max_tokens: max_tokens
            .filter(|value| *value > 0)
            .unwrap_or(defaults.max_tokens),
        temperature: temperature.unwrap_or(defaults.temperature),
        top_p: top_p.unwrap_or(defaults.top_p),
        top_k: top_k.unwrap_or(defaults.top_k),
        ignore_eos: ignore_eos.unwrap_or(defaults.ignore_eos),
        stop: stop.map(StopInput::into_vec).unwrap_or_default(),
    }
}

fn ensure_model(state: &AppState, requested: Option<&str>) -> Result<(), ApiError> {
    match requested {
        None | Some("") => Ok(()),
        Some(model) if model == state.config.model.as_str() => Ok(()),
        Some(model) => Err(ApiError::not_found(format!(
            "model `{model}` is not served (expected `{}`)",
            state.config.model
        ))),
    }
}

enum GenerationOutput {
    Event(InternalEvent),
    Stream {
        events: EventStream,
        guard: InflightGuard,
        prefill_usage: Option<Usage>,
    },
}

async fn generate(
    state: &Arc<AppState>,
    token_ids: Vec<u32>,
    sampling: SamplingParams,
    stream: bool,
    chat: bool,
) -> Result<Response, ApiError> {
    let prompt_tokens = token_ids.len();
    let prefix_role = match state.config.mode {
        Mode::Regular => WorkerRole::Regular,
        Mode::Pd => WorkerRole::Prefill,
    };
    let plan = state.prefix_plan(prefix_role, &token_ids).await;
    let hit_tokens = plan.hit_tokens;
    let prefix_match = if PrefixMatch::plan_is_reusable(&plan) {
        Some(PrefixMatch::from_plan(&plan))
    } else {
        None
    };
    let request_id = state.next_request_id();

    let executed = tokio::time::timeout(
        state.config.request_timeout,
        execute(
            state,
            &request_id,
            &token_ids,
            &sampling,
            stream,
            hit_tokens,
            prefix_match,
        ),
    )
    .await
    .map_err(|_| {
        ApiError::new(
            StatusCode::GATEWAY_TIMEOUT,
            "request_timeout",
            "request deadline exceeded",
        )
    })??;

    let created = unix_seconds();
    let model = state.config.model.clone();
    match executed {
        GenerationOutput::Event(event) => Ok(Json(openai_response(
            &request_id,
            created,
            &model,
            prompt_tokens,
            event,
            chat,
        ))
        .into_response()),
        GenerationOutput::Stream {
            events,
            guard,
            prefill_usage,
        } => Ok(stream_response(StreamSession {
            events,
            guard: Some(guard),
            request_id,
            created,
            model,
            chat,
            prompt_tokens,
            prefill_usage,
            completion_tokens: 0,
            first: true,
            pending: VecDeque::new(),
            done: false,
        })),
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute(
    state: &Arc<AppState>,
    request_id: &str,
    token_ids: &[u32],
    sampling: &SamplingParams,
    stream: bool,
    hit_tokens: usize,
    prefix_match: Option<PrefixMatch>,
) -> Result<GenerationOutput, ApiError> {
    match state.config.mode {
        Mode::Regular => {
            run_regular(
                state,
                request_id,
                token_ids,
                sampling,
                stream,
                hit_tokens,
                prefix_match,
            )
            .await
        }
        Mode::Pd => {
            if stream {
                let prefill = state
                    .pd
                    .prefill(request_id, token_ids, sampling, prefix_match, hit_tokens)
                    .await
                    .map_err(ApiError::pd)?;
                let decode = state
                    .pd
                    .decode_stream(
                        request_id,
                        token_ids,
                        sampling,
                        &prefill.kv_transfer_params,
                        hit_tokens,
                    )
                    .await
                    .map_err(ApiError::pd)?;
                let (events, guard) = decode.into_parts();
                Ok(GenerationOutput::Stream {
                    events,
                    guard,
                    prefill_usage: prefill.event.usage,
                })
            } else {
                let result = state
                    .pd
                    .run(request_id, token_ids, sampling, prefix_match, hit_tokens)
                    .await
                    .map_err(ApiError::pd)?;
                Ok(GenerationOutput::Event(result.event))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_regular(
    state: &Arc<AppState>,
    request_id: &str,
    token_ids: &[u32],
    sampling: &SamplingParams,
    stream: bool,
    hit_tokens: usize,
    prefix_match: Option<PrefixMatch>,
) -> Result<GenerationOutput, ApiError> {
    let mut excluded = std::collections::HashSet::new();
    let mut last_error: Option<ProxyError> = None;

    for _ in 0..state.config.max_attempts {
        let index = match state.registry.select_worker(
            state.config.policy,
            WorkerRole::Regular,
            token_ids.len(),
            hit_tokens,
            &excluded,
        ) {
            Ok(index) => index,
            Err(_) => break,
        };
        let Some(guard) = state.registry.try_acquire(index) else {
            excluded.insert(index);
            continue;
        };
        let url = guard.url().to_string();
        let request = InternalGenerateRequest {
            request_id: request_id.to_string(),
            token_ids: token_ids.to_vec(),
            sampling: sampling.clone(),
            prefix_match: prefix_match.clone(),
            kv_transfer_params: None,
            stream,
        };

        if stream {
            match state.proxy.forward_stream(&url, &request).await {
                Ok(events) => {
                    return Ok(GenerationOutput::Stream {
                        events,
                        guard,
                        prefill_usage: None,
                    })
                }
                Err(error) => {
                    if error.counts_as_failure() {
                        guard.failure();
                    }
                    if error.retryable() {
                        excluded.insert(index);
                        last_error = Some(error);
                    } else {
                        return Err(ApiError::upstream(error));
                    }
                }
            }
        } else {
            match state.proxy.forward_non_stream(&url, &request).await {
                Ok(mut event) => {
                    guard.success();
                    event.worker_role = Some(WorkerRole::Regular.as_str().to_string());
                    event.worker_id = Some(url);
                    return Ok(GenerationOutput::Event(event));
                }
                Err(error) => {
                    if error.counts_as_failure() {
                        guard.failure();
                    }
                    if error.retryable() {
                        excluded.insert(index);
                        last_error = Some(error);
                    } else {
                        return Err(ApiError::upstream(error));
                    }
                }
            }
        }
    }

    match last_error {
        Some(error) => Err(ApiError::upstream(error)),
        None => Err(ApiError::no_worker(WorkerRole::Regular)),
    }
}

fn openai_response(
    request_id: &str,
    created: u64,
    model: &str,
    prompt_tokens: usize,
    event: InternalEvent,
    chat: bool,
) -> Value {
    let usage = event
        .usage
        .unwrap_or_else(|| Usage::new(prompt_tokens as u64, event.token_ids.len() as u64));
    let finish_reason = finish_reason(&event);
    // The nano-vllm worker reports the complete text in `text`; `delta_text`
    // is only the last delta on a non-stream response. Prefer `text`, but fall
    // back to `delta_text` for workers that only implement the documented
    // field.
    let text = if event.text.is_empty() {
        event.delta_text
    } else {
        event.text
    };
    if chat {
        json!({
            "id": format!("chatcmpl-{request_id}"),
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "logprobs": Value::Null,
                "finish_reason": finish_reason,
            }],
            "usage": usage,
        })
    } else {
        json!({
            "id": format!("cmpl-{request_id}"),
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "text": text,
                "logprobs": Value::Null,
                "finish_reason": finish_reason,
            }],
            "usage": usage,
        })
    }
}

fn finish_reason(event: &InternalEvent) -> String {
    match event.finish_reason.as_deref() {
        Some("eos") | Some("eos_token") | None | Some("") => "stop".to_string(),
        Some(reason) => reason.to_string(),
    }
}

struct StreamSession {
    events: EventStream,
    guard: Option<InflightGuard>,
    request_id: String,
    created: u64,
    model: String,
    chat: bool,
    prompt_tokens: usize,
    prefill_usage: Option<Usage>,
    completion_tokens: u64,
    first: bool,
    pending: VecDeque<String>,
    done: bool,
}

impl StreamSession {
    fn chunk(&mut self, event: &InternalEvent) -> String {
        self.completion_tokens += event.token_ids.len() as u64;
        let finish = if event.finished {
            Value::String(finish_reason(event))
        } else {
            Value::Null
        };
        let text = event.delta_text.clone();
        let mut chunk = if self.chat {
            let mut delta = json!({"content": text});
            if self.first {
                delta["role"] = json!("assistant");
            }
            json!({
                "id": format!("chatcmpl-{}", self.request_id),
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "logprobs": Value::Null,
                    "finish_reason": finish,
                }],
            })
        } else {
            json!({
                "id": format!("cmpl-{}", self.request_id),
                "object": "text_completion",
                "created": self.created,
                "model": self.model,
                "choices": [{
                    "index": 0,
                    "text": text,
                    "logprobs": Value::Null,
                    "finish_reason": finish,
                }],
            })
        };
        self.first = false;
        if event.finished {
            let usage = Usage::merge(self.prefill_usage, event.usage)
                .unwrap_or_else(|| Usage::new(self.prompt_tokens as u64, self.completion_tokens));
            chunk["usage"] = serde_json::to_value(usage).unwrap_or(Value::Null);
        }
        chunk.to_string()
    }

    fn handle_event(&mut self, event: InternalEvent) -> String {
        let payload = self.chunk(&event);
        if event.finished {
            if let Some(guard) = self.guard.take() {
                guard.success();
            }
            self.pending.push_back("[DONE]".to_string());
            self.done = true;
        }
        payload
    }

    fn fail(&mut self, message: impl Into<String>) -> String {
        self.done = true;
        self.pending.clear();
        if let Some(guard) = self.guard.take() {
            guard.failure();
        }
        let error = json!({
            "error": {
                "message": message.into(),
                "type": "server_error",
                "code": "upstream_stream_error",
            }
        });
        error.to_string()
    }
}

fn stream_response(session: StreamSession) -> Response {
    let stream = stream::unfold(session, |mut session: StreamSession| async move {
        if let Some(payload) = session.pending.pop_front() {
            return Some((Ok::<_, Infallible>(Event::default().data(payload)), session));
        }
        if session.done {
            return None;
        }
        match session.events.next_event().await {
            Some(Ok(event)) => {
                let payload = session.handle_event(event);
                Some((Ok(Event::default().data(payload)), session))
            }
            Some(Err(error)) => {
                let payload = session.fail(error.to_string());
                Some((Ok(Event::default().data(payload)), session))
            }
            None => {
                let payload =
                    session.fail("worker closed the stream before sending a finished event");
                Some((Ok(Event::default().data(payload)), session))
            }
        }
    });

    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[derive(Debug)]
pub struct ApiError {
    pub status: StatusCode,
    pub code: String,
    pub message: String,
}

impl ApiError {
    pub fn new(status: StatusCode, code: impl Into<String>, message: impl Into<String>) -> Self {
        ApiError {
            status,
            code: code.into(),
            message: message.into(),
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        ApiError::new(StatusCode::BAD_REQUEST, "invalid_request", message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        ApiError::new(StatusCode::NOT_FOUND, "model_not_found", message)
    }

    pub fn no_worker(role: WorkerRole) -> Self {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "no_worker",
            format!("no healthy {role} worker is available"),
        )
    }

    pub fn upstream(error: ProxyError) -> Self {
        ApiError::new(error.client_status(), "upstream_error", error.to_string())
    }

    pub fn pd(error: PdError) -> Self {
        match error {
            PdError::Proxy(error) => ApiError::upstream(error),
            other => {
                let status = match other {
                    PdError::NoPrefillWorker { .. } | PdError::NoDecodeWorker { .. } => {
                        StatusCode::SERVICE_UNAVAILABLE
                    }
                    PdError::MissingHandoff { .. } => StatusCode::BAD_GATEWAY,
                    PdError::Proxy(_) => unreachable!(),
                };
                let code = other.code();
                ApiError::new(status, code, other.to_string())
            }
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let error_type = if self.status.is_client_error() {
            "invalid_request_error"
        } else {
            "server_error"
        };
        let body = json!({
            "error": {
                "message": self.message,
                "type": error_type,
                "code": self.code,
            }
        });
        (self.status, Json(body)).into_response()
    }
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_defaults_and_overrides() {
        let sampling = sampling_params(None, None, None, None, None, None);
        assert_eq!(sampling.max_tokens, 128);
        assert_eq!(sampling.temperature, 1.0);
        assert_eq!(sampling.top_k, -1);
        assert!(sampling.stop.is_empty());

        let sampling = sampling_params(
            Some(0),
            Some(0.2),
            Some(0.9),
            Some(40),
            Some(true),
            Some(StopInput::Single("</s>".into())),
        );
        assert_eq!(sampling.max_tokens, 128, "zero falls back to the default");
        assert_eq!(sampling.temperature, 0.2);
        assert_eq!(sampling.top_k, 40);
        assert_eq!(sampling.stop, vec!["</s>".to_string()]);
    }

    #[test]
    fn finish_reasons_are_normalised() {
        let event = InternalEvent {
            finish_reason: Some("eos".into()),
            ..Default::default()
        };
        assert_eq!(finish_reason(&event), "stop");
        let event = InternalEvent {
            finish_reason: Some("length".into()),
            ..Default::default()
        };
        assert_eq!(finish_reason(&event), "length");
        assert_eq!(finish_reason(&InternalEvent::default()), "stop");
    }

    #[test]
    fn openai_completion_shape() {
        let event = InternalEvent {
            delta_text: "lo".into(),
            text: "hello".into(),
            finished: true,
            finish_reason: Some("stop".into()),
            usage: Some(Usage::new(3, 1)),
            ..Default::default()
        };
        let value = openai_response("r1", 7, "m", 3, event.clone(), false);
        assert_eq!(value["id"], "cmpl-r1");
        assert_eq!(value["object"], "text_completion");
        assert_eq!(value["choices"][0]["text"], "hello");
        assert_eq!(value["usage"]["total_tokens"], 4);

        let value = openai_response("r1", 7, "m", 3, event, true);
        assert_eq!(value["id"], "chatcmpl-r1");
        assert_eq!(value["object"], "chat.completion");
        assert_eq!(value["choices"][0]["message"]["role"], "assistant");
        assert_eq!(value["choices"][0]["message"]["content"], "hello");
    }

    #[test]
    fn api_error_status_mapping() {
        let error = ApiError::pd(PdError::NoDecodeWorker {
            detail: String::new(),
        });
        assert_eq!(error.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error.code, "no_decode_worker");

        let error = ApiError::no_worker(WorkerRole::Regular);
        assert_eq!(error.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error.code, "no_worker");
    }
}
