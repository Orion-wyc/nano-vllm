//! `POST /internal/generate` client.
//!
//! Two upstream shapes are supported:
//!
//! - non-stream: one JSON [`InternalEvent`] (an array of frames is folded);
//! - stream: `data: {event}` SSE frames, which the router parses and re-emits
//!   as OpenAI chunks. `delta_text` is never decoded again.
//!
//! Error mapping follows the design: connection failures, 5xx and timeouts are
//! retryable and count as breaker failures; 4xx are surfaced to the client and
//! do not count.

use std::time::Duration;

use reqwest::header::ACCEPT;
use reqwest::{Client, Response, StatusCode};
use thiserror::Error;

use crate::internal::{merge_events, InternalEvent, InternalGenerateRequest, GENERATE_PATH};

#[derive(Debug, Error)]
pub enum ProxyError {
    #[error("worker `{url}` is unreachable: {source}")]
    Connect {
        url: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("worker `{url}` timed out: {source}")]
    Timeout {
        url: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("worker `{url}` returned HTTP {status}: {body}")]
    UpstreamStatus {
        url: String,
        status: u16,
        body: String,
    },
    #[error("worker `{url}` rejected the request with HTTP {status}: {body}")]
    ClientStatus {
        url: String,
        status: u16,
        body: String,
    },
    #[error("worker `{url}` returned an unreadable response: {reason}")]
    Decode { url: String, reason: String },
    #[error("worker `{url}` closed the stream early: {reason}")]
    Truncated { url: String, reason: String },
}

impl ProxyError {
    /// Whether another worker may be tried. Client errors are final; protocol
    /// errors are retried because another worker may be healthy.
    pub fn retryable(&self) -> bool {
        match self {
            ProxyError::ClientStatus { .. } => false,
            ProxyError::Connect { .. }
            | ProxyError::Timeout { .. }
            | ProxyError::UpstreamStatus { .. }
            | ProxyError::Decode { .. }
            | ProxyError::Truncated { .. } => true,
        }
    }

    /// Whether the failure counts towards the circuit breaker.
    pub fn counts_as_failure(&self) -> bool {
        match self {
            ProxyError::ClientStatus { .. } => false,
            ProxyError::Connect { .. }
            | ProxyError::Timeout { .. }
            | ProxyError::Decode { .. }
            | ProxyError::Truncated { .. } => true,
            ProxyError::UpstreamStatus { status, .. } => *status >= 500 || *status == 429,
        }
    }

    /// Client-facing status for this upstream error.
    pub fn client_status(&self) -> StatusCode {
        match self {
            ProxyError::ClientStatus { status, .. } => {
                StatusCode::from_u16(*status).unwrap_or(StatusCode::BAD_REQUEST)
            }
            ProxyError::Timeout { .. } => StatusCode::GATEWAY_TIMEOUT,
            ProxyError::Connect { .. }
            | ProxyError::UpstreamStatus { .. }
            | ProxyError::Decode { .. }
            | ProxyError::Truncated { .. } => StatusCode::BAD_GATEWAY,
        }
    }

    pub fn url(&self) -> &str {
        match self {
            ProxyError::Connect { url, .. }
            | ProxyError::Timeout { url, .. }
            | ProxyError::UpstreamStatus { url, .. }
            | ProxyError::ClientStatus { url, .. }
            | ProxyError::Decode { url, .. }
            | ProxyError::Truncated { url, .. } => url,
        }
    }
}

fn generate_url(base: &str) -> String {
    format!("{}{}", base.trim_end_matches('/'), GENERATE_PATH)
}

/// Reusable HTTP client for worker generation calls.
#[derive(Clone)]
pub struct ProxyClient {
    http: Client,
    timeout: Duration,
}

impl ProxyClient {
    pub fn new(http: Client, timeout: Duration) -> Self {
        ProxyClient { http, timeout }
    }

    pub fn http(&self) -> &Client {
        &self.http
    }

    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    pub async fn forward_non_stream(
        &self,
        base: &str,
        request: &InternalGenerateRequest,
    ) -> Result<InternalEvent, ProxyError> {
        let response = self.send(base, request, false).await?;
        let url = base.to_string();
        let body = response.text().await.map_err(|source| {
            if source.is_timeout() {
                ProxyError::Timeout {
                    url: url.clone(),
                    source,
                }
            } else {
                ProxyError::Connect {
                    url: url.clone(),
                    source,
                }
            }
        })?;
        parse_body(&body, &url)
    }

    pub async fn forward_stream(
        &self,
        base: &str,
        request: &InternalGenerateRequest,
    ) -> Result<EventStream, ProxyError> {
        let response = self.send(base, request, true).await?;
        Ok(EventStream::new(response, base.to_string()))
    }

    async fn send(
        &self,
        base: &str,
        request: &InternalGenerateRequest,
        stream: bool,
    ) -> Result<Response, ProxyError> {
        let url = generate_url(base);
        let mut builder = self.http.post(&url).timeout(self.timeout).json(request);
        if stream {
            builder = builder.header(ACCEPT, "text/event-stream");
        }
        let response = builder.send().await.map_err(|source| {
            if source.is_timeout() {
                ProxyError::Timeout {
                    url: base.to_string(),
                    source,
                }
            } else {
                ProxyError::Connect {
                    url: base.to_string(),
                    source,
                }
            }
        })?;

        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        let body = response.text().await.unwrap_or_default();
        let body = truncate(&body, 512);
        if status.is_client_error() {
            Err(ProxyError::ClientStatus {
                url: base.to_string(),
                status: status.as_u16(),
                body,
            })
        } else {
            Err(ProxyError::UpstreamStatus {
                url: base.to_string(),
                status: status.as_u16(),
                body,
            })
        }
    }
}

/// Parse a non-stream response body: a single event or an array of frames.
fn parse_body(body: &str, url: &str) -> Result<InternalEvent, ProxyError> {
    if body.trim().is_empty() {
        return Err(ProxyError::Decode {
            url: url.to_string(),
            reason: "empty response body".to_string(),
        });
    }
    let value: serde_json::Value =
        serde_json::from_str(body).map_err(|source| ProxyError::Decode {
            url: url.to_string(),
            reason: source.to_string(),
        })?;
    match value {
        serde_json::Value::Array(frames) => {
            let events = frames
                .into_iter()
                .map(|frame| {
                    serde_json::from_value::<InternalEvent>(frame).map_err(|source| {
                        ProxyError::Decode {
                            url: url.to_string(),
                            reason: source.to_string(),
                        }
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            merge_events(events).ok_or_else(|| ProxyError::Decode {
                url: url.to_string(),
                reason: "response array is empty".to_string(),
            })
        }
        value => {
            serde_json::from_value::<InternalEvent>(value).map_err(|source| ProxyError::Decode {
                url: url.to_string(),
                reason: source.to_string(),
            })
        }
    }
}

/// Incremental SSE reader over a reqwest response.
pub struct EventStream {
    response: Response,
    buffer: Vec<u8>,
    url: String,
    eof: bool,
    terminal_seen: bool,
}

impl EventStream {
    fn new(response: Response, url: String) -> Self {
        EventStream {
            response,
            buffer: Vec::new(),
            url,
            eof: false,
            terminal_seen: false,
        }
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    /// True once an event with `finished = true` has been returned.
    pub fn terminal_seen(&self) -> bool {
        self.terminal_seen
    }

    /// Read the next event. Returns `None` at end of stream.
    pub async fn next_event(&mut self) -> Option<Result<InternalEvent, ProxyError>> {
        loop {
            if let Some(frame) = take_frame(&mut self.buffer) {
                match parse_frame(&frame, &self.url) {
                    Ok(Some(event)) => {
                        self.terminal_seen |= event.finished;
                        return Some(Ok(event));
                    }
                    Ok(None) => continue,
                    Err(error) => return Some(Err(error)),
                }
            }

            if self.eof {
                if self.buffer.iter().any(|byte| !byte.is_ascii_whitespace()) {
                    let frame = std::mem::take(&mut self.buffer);
                    return match parse_frame(&frame, &self.url) {
                        Ok(Some(event)) => {
                            self.terminal_seen |= event.finished;
                            Some(Ok(event))
                        }
                        Ok(None) => None,
                        Err(error) => Some(Err(error)),
                    };
                }
                return None;
            }

            match self.response.chunk().await {
                Ok(Some(bytes)) => self.buffer.extend_from_slice(&bytes),
                Ok(None) => self.eof = true,
                Err(source) => {
                    self.eof = true;
                    return Some(Err(if source.is_timeout() {
                        ProxyError::Timeout {
                            url: self.url.clone(),
                            source,
                        }
                    } else {
                        ProxyError::Connect {
                            url: self.url.clone(),
                            source,
                        }
                    }));
                }
            }
        }
    }
}

/// Remove one complete SSE frame (`\n\n` or `\r\n\r\n`) from the front.
fn take_frame(buffer: &mut Vec<u8>) -> Option<Vec<u8>> {
    let mut index = 0;
    while index < buffer.len() {
        if buffer[index] == b'\n' && buffer.get(index + 1) == Some(&b'\n') {
            let frame = buffer[..index].to_vec();
            buffer.drain(..index + 2);
            return Some(frame);
        }
        if buffer[index] == b'\r'
            && buffer.get(index + 1) == Some(&b'\n')
            && buffer.get(index + 2) == Some(&b'\r')
            && buffer.get(index + 3) == Some(&b'\n')
        {
            let frame = buffer[..index].to_vec();
            buffer.drain(..index + 4);
            return Some(frame);
        }
        index += 1;
    }
    None
}

fn parse_frame(frame: &[u8], url: &str) -> Result<Option<InternalEvent>, ProxyError> {
    let text = std::str::from_utf8(frame).map_err(|source| ProxyError::Decode {
        url: url.to_string(),
        reason: format!("SSE frame is not UTF-8: {source}"),
    })?;

    let mut data = String::new();
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        if let Some(payload) = line.strip_prefix("data:") {
            let payload = payload.strip_prefix(' ').unwrap_or(payload);
            if payload.trim() == "[DONE]" {
                continue;
            }
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(payload);
        } else if line.starts_with('{') {
            data = line.to_string();
        }
        // `event:`, `id:` and `retry:` lines are irrelevant here.
    }

    if data.trim().is_empty() {
        return Ok(None);
    }
    serde_json::from_str(&data)
        .map(Some)
        .map_err(|source| ProxyError::Decode {
            url: url.to_string(),
            reason: format!("invalid event JSON: {source}"),
        })
}

fn truncate(text: &str, limit: usize) -> String {
    if text.len() <= limit {
        return text.to_string();
    }
    let mut end = limit;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &text[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generate_url_joins_bases() {
        assert_eq!(generate_url("http://w:1"), "http://w:1/internal/generate");
        assert_eq!(generate_url("http://w:1/"), "http://w:1/internal/generate");
    }

    #[test]
    fn frames_split_on_lf_and_crlf() {
        let mut buffer = b"data: {\"a\":1}\n\ndata: {\"b\":2}\r\n\r\n".to_vec();
        assert_eq!(take_frame(&mut buffer).unwrap(), b"data: {\"a\":1}");
        assert_eq!(take_frame(&mut buffer).unwrap(), b"data: {\"b\":2}");
        assert!(take_frame(&mut buffer).is_none());
    }

    #[test]
    fn frame_parser_ignores_comments_and_done() {
        let frame = b": keep-alive\nevent: message\ndata: {\"request_id\":\"r\",\"delta_text\":\"hi\",\"finished\":false}";
        let event = parse_frame(frame, "http://w").unwrap().expect("event");
        assert_eq!(event.delta_text, "hi");
        assert!(!event.finished);

        assert!(parse_frame(b"data: [DONE]", "http://w").unwrap().is_none());
        assert!(parse_frame(b": ping", "http://w").unwrap().is_none());
    }

    #[test]
    fn frame_parser_accepts_bare_json_lines() {
        let event = parse_frame(b"{\"request_id\":\"r\",\"finished\":true}", "http://w")
            .unwrap()
            .expect("event");
        assert!(event.finished);
    }

    #[test]
    fn array_bodies_are_folded() {
        let body = r#"[
            {"request_id":"r","token_ids":[1],"delta_text":"a","finished":false},
            {"request_id":"r","token_ids":[2],"delta_text":"b","finished":true,
             "finish_reason":"stop","usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}
        ]"#;
        let event = parse_body(body, "http://w").unwrap();
        assert_eq!(event.token_ids, vec![1, 2]);
        assert_eq!(event.delta_text, "ab");
        assert!(event.finished);
        assert_eq!(event.usage.unwrap().total_tokens, 5);
    }

    #[test]
    fn empty_and_invalid_bodies_are_errors() {
        assert!(matches!(
            parse_body("", "http://w"),
            Err(ProxyError::Decode { .. })
        ));
        assert!(matches!(
            parse_body("not json", "http://w"),
            Err(ProxyError::Decode { .. })
        ));
    }

    #[test]
    fn error_classification_matches_the_design() {
        let client = ProxyError::ClientStatus {
            url: "w".into(),
            status: 400,
            body: String::new(),
        };
        assert!(!client.retryable());
        assert!(!client.counts_as_failure());
        assert_eq!(client.client_status(), StatusCode::BAD_REQUEST);

        let server = ProxyError::UpstreamStatus {
            url: "w".into(),
            status: 503,
            body: String::new(),
        };
        assert!(server.retryable());
        assert!(server.counts_as_failure());
        assert_eq!(server.client_status(), StatusCode::BAD_GATEWAY);
    }

    #[test]
    fn long_bodies_are_truncated_on_a_char_boundary() {
        let text = "作业".repeat(500);
        let truncated = truncate(&text, 7);
        assert!(truncated.len() <= 7 + '…'.len_utf8());
        assert!(truncated.ends_with('…'));
    }
}
