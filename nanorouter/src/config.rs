//! Configuration for nanorouter and for the Mooncake store client.
//!
//! Two sources are involved:
//!
//! - `NANO_ROUTER_*` environment variables describe the router itself.
//! - `MOONCAKE_CONFIG_PATH` points at a JSON document shared with the workers.
//!
//! Both are validated eagerly: a missing variable, an unparseable value, or a
//! bad Mooncake field aborts startup with an error that names the culprit.

use std::fmt;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

use serde_json::Value;
use thiserror::Error;

pub const ENV_LISTEN: &str = "NANO_ROUTER_LISTEN";
pub const ENV_MODE: &str = "NANO_ROUTER_MODE";
pub const ENV_MODEL: &str = "NANO_ROUTER_MODEL";
pub const ENV_WORKERS: &str = "NANO_ROUTER_WORKERS";
pub const ENV_TOKENIZER: &str = "NANO_ROUTER_TOKENIZER";
pub const ENV_CHAT_TEMPLATE: &str = "NANO_ROUTER_CHAT_TEMPLATE";
pub const ENV_POLICY: &str = "NANO_ROUTER_POLICY";
pub const ENV_REQUEST_TIMEOUT_MS: &str = "NANO_ROUTER_REQUEST_TIMEOUT_MS";
pub const ENV_MAX_ATTEMPTS: &str = "NANO_ROUTER_MAX_ATTEMPTS";
pub const ENV_HEALTH_INTERVAL_MS: &str = "NANO_ROUTER_HEALTH_INTERVAL_MS";
pub const ENV_HEALTH_TIMEOUT_MS: &str = "NANO_ROUTER_HEALTH_TIMEOUT_MS";
pub const ENV_CB_FAILURES: &str = "NANO_ROUTER_CB_FAILURES";
pub const ENV_CB_COOLDOWN_MS: &str = "NANO_ROUTER_CB_COOLDOWN_MS";
pub const ENV_CB_HALFOPEN_MAX: &str = "NANO_ROUTER_CB_HALFOPEN_MAX";
pub const ENV_PREFIX_QUERY_BATCH: &str = "NANO_ROUTER_PREFIX_QUERY_BATCH";
pub const ENV_PREFIX_QUERY_CONCURRENCY: &str = "NANO_ROUTER_PREFIX_QUERY_CONCURRENCY";
pub const ENV_MOONCAKE_CONFIG: &str = "MOONCAKE_CONFIG_PATH";

pub const DEFAULT_LISTEN: &str = "0.0.0.0:8080";
pub const DEFAULT_TENANT: &str = "default";

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("missing required environment variable `{var}`")]
    MissingEnv { var: &'static str },
    #[error("invalid value for `{var}`: {reason}")]
    InvalidEnv { var: &'static str, reason: String },
    #[error("cannot read Mooncake config `{path}`: {source}")]
    MooncakeFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Mooncake config is not valid JSON: {source}")]
    MooncakeJson {
        #[source]
        source: serde_json::Error,
    },
    #[error("Mooncake config field `{field}` is invalid: {reason}")]
    MooncakeField { field: String, reason: String },
}

/// Serving mode. `pd` splits prefill and decode across worker roles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Regular,
    Pd,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Regular => "regular",
            Mode::Pd => "pd",
        }
    }
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Mode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "regular" => Ok(Mode::Regular),
            "pd" => Ok(Mode::Pd),
            other => Err(format!("expected `regular` or `pd`, found `{other}`")),
        }
    }
}

/// Worker selection policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    RoundRobin,
    LeastLoaded,
    PrefixAware,
}

impl Policy {
    pub fn as_str(self) -> &'static str {
        match self {
            Policy::RoundRobin => "round_robin",
            Policy::LeastLoaded => "least_loaded",
            Policy::PrefixAware => "prefix_aware",
        }
    }
}

impl fmt::Display for Policy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Policy {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "round_robin" => Ok(Policy::RoundRobin),
            "least_loaded" => Ok(Policy::LeastLoaded),
            "prefix_aware" => Ok(Policy::PrefixAware),
            other => Err(format!(
                "expected `round_robin`, `least_loaded` or `prefix_aware`, found `{other}`"
            )),
        }
    }
}

/// Role a worker plays. Regular mode uses [`WorkerRole::Regular`]; P/D mode
/// uses one prefill and one or more decode workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerRole {
    Regular,
    Prefill,
    Decode,
}

impl WorkerRole {
    pub fn as_str(self) -> &'static str {
        match self {
            WorkerRole::Regular => "regular",
            WorkerRole::Prefill => "prefill",
            WorkerRole::Decode => "decode",
        }
    }
}

impl fmt::Display for WorkerRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WorkerRole {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "regular" => Ok(WorkerRole::Regular),
            "prefill" => Ok(WorkerRole::Prefill),
            "decode" => Ok(WorkerRole::Decode),
            other => Err(format!(
                "unknown role `{other}` (expected `regular`, `prefill` or `decode`)"
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerSpec {
    pub role: WorkerRole,
    pub url: String,
}

impl fmt::Display for WorkerSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}={}", self.role, self.url)
    }
}

/// Mooncake connection settings, read from `MOONCAKE_CONFIG_PATH`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MooncakeConfig {
    pub local_hostname: String,
    pub metadata_server: String,
    pub global_segment_size: u64,
    pub local_buffer_size: u64,
    pub protocol: String,
    pub device_name: String,
    pub master_server_address: String,
    pub tenant_id: String,
}

impl MooncakeConfig {
    /// Read and validate the JSON file pointed to by `path`.
    pub fn from_file(path: &Path) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path).map_err(|source| ConfigError::MooncakeFile {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self, ConfigError> {
        let value: Value =
            serde_json::from_str(text).map_err(|source| ConfigError::MooncakeJson { source })?;
        Self::from_value(&value)
    }

    pub fn from_value(value: &Value) -> Result<Self, ConfigError> {
        let object = value
            .as_object()
            .ok_or_else(|| ConfigError::MooncakeField {
                field: "<root>".to_string(),
                reason: format!("expected a JSON object, found {}", json_kind(value)),
            })?;

        let local_hostname = required_string(object, "local_hostname", true)?;
        let metadata_server = required_string(object, "metadata_server", false)?;
        let global_segment_size = size_field(object, "global_segment_size")?;
        let local_buffer_size = size_field(object, "local_buffer_size")?;
        let protocol = required_string(object, "protocol", false)?;
        let device_name = required_string(object, "device_name", true)?;
        let master_server_address = required_string(object, "master_server_address", false)?;
        let tenant_id = optional_string(object, "tenant_id", DEFAULT_TENANT)?;

        if global_segment_size == 0 {
            return Err(field_error(
                "global_segment_size",
                "must be greater than zero",
            ));
        }
        if tenant_id.trim().is_empty() {
            return Err(field_error("tenant_id", "must be a non-empty string"));
        }

        Ok(MooncakeConfig {
            local_hostname,
            metadata_server,
            global_segment_size,
            local_buffer_size,
            protocol,
            device_name,
            master_server_address,
            tenant_id,
        })
    }
}

/// Full router configuration.
#[derive(Debug, Clone)]
pub struct RouterConfig {
    pub listen: SocketAddr,
    pub mode: Mode,
    pub model: String,
    pub workers: Vec<WorkerSpec>,
    pub tokenizer: PathBuf,
    pub chat_template: Option<PathBuf>,
    pub policy: Policy,
    pub request_timeout: Duration,
    pub max_attempts: usize,
    pub health_interval: Duration,
    pub health_timeout: Duration,
    pub cb_failures: usize,
    pub cb_cooldown: Duration,
    pub cb_halfopen_max: usize,
    pub prefix_query_batch: usize,
    pub prefix_query_concurrency: usize,
    pub mooncake: MooncakeConfig,
}

impl RouterConfig {
    /// Read the process environment.
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    fn from_lookup<F>(lookup: F) -> Result<Self, ConfigError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let listen = parse_listen(&lookup)?;
        let mode = env_enum(&lookup, ENV_MODE, Mode::Regular)?;
        let model = required(&lookup, ENV_MODEL)?;
        let workers_raw = required(&lookup, ENV_WORKERS)?;
        let workers = parse_workers(&workers_raw).map_err(|reason| ConfigError::InvalidEnv {
            var: ENV_WORKERS,
            reason,
        })?;
        let tokenizer = PathBuf::from(required(&lookup, ENV_TOKENIZER)?);
        let chat_template = optional(&lookup, ENV_CHAT_TEMPLATE).map(PathBuf::from);
        let policy = env_enum(&lookup, ENV_POLICY, Policy::PrefixAware)?;

        let request_timeout =
            Duration::from_millis(env_number(&lookup, ENV_REQUEST_TIMEOUT_MS, 600_000)?);
        let max_attempts = positive(env_number(&lookup, ENV_MAX_ATTEMPTS, 3)?, ENV_MAX_ATTEMPTS)?;
        let health_interval =
            Duration::from_millis(env_number(&lookup, ENV_HEALTH_INTERVAL_MS, 10_000)?);
        let health_timeout =
            Duration::from_millis(env_number(&lookup, ENV_HEALTH_TIMEOUT_MS, 2_000)?);
        let cb_failures = positive(env_number(&lookup, ENV_CB_FAILURES, 5)?, ENV_CB_FAILURES)?;
        let cb_cooldown = Duration::from_millis(env_number(&lookup, ENV_CB_COOLDOWN_MS, 30_000)?);
        let cb_halfopen_max = positive(
            env_number(&lookup, ENV_CB_HALFOPEN_MAX, 1)?,
            ENV_CB_HALFOPEN_MAX,
        )?;
        let prefix_query_batch = positive(
            env_number(&lookup, ENV_PREFIX_QUERY_BATCH, 256)?,
            ENV_PREFIX_QUERY_BATCH,
        )?;
        let prefix_query_concurrency = positive(
            env_number(&lookup, ENV_PREFIX_QUERY_CONCURRENCY, 8)?,
            ENV_PREFIX_QUERY_CONCURRENCY,
        )?;

        let mooncake_path = required(&lookup, ENV_MOONCAKE_CONFIG)?;
        let mooncake = MooncakeConfig::from_file(Path::new(&mooncake_path))?;

        Ok(RouterConfig {
            listen,
            mode,
            model,
            workers,
            tokenizer,
            chat_template,
            policy,
            request_timeout,
            max_attempts,
            health_interval,
            health_timeout,
            cb_failures,
            cb_cooldown,
            cb_halfopen_max,
            prefix_query_batch,
            prefix_query_concurrency,
            mooncake,
        })
    }
}

/// Parse `role=url[,role=url...]`.
///
/// Empty entries (including a trailing comma) are ignored. Everything else
/// must name a known role and a non-empty URL.
pub fn parse_workers(raw: &str) -> Result<Vec<WorkerSpec>, String> {
    let mut workers = Vec::new();
    for entry in raw.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let (role, url) = entry
            .split_once('=')
            .ok_or_else(|| format!("entry `{entry}` must be `role=url`"))?;
        let role = role
            .trim()
            .parse::<WorkerRole>()
            .map_err(|reason| format!("entry `{entry}`: {reason}"))?;
        let url = url.trim();
        if url.is_empty() {
            return Err(format!("entry `{entry}` has an empty URL"));
        }
        workers.push(WorkerSpec {
            role,
            url: url.to_string(),
        });
    }
    if workers.is_empty() {
        return Err("worker list is empty (expected `role=url` entries)".to_string());
    }
    Ok(workers)
}

/// Parse a byte count: either a JSON integer or a string such as `"64MB"`.
///
/// Unit suffixes are case-insensitive and use powers of 1024. Decimals are
/// truncated after multiplication, matching the Python prereq validator.
pub fn parse_size(value: &Value, field: &str) -> Result<u64, ConfigError> {
    match value {
        Value::Number(number) => number.as_u64().ok_or_else(|| {
            field_error(
                field,
                format!("expected a non-negative integer byte count, found `{number}`"),
            )
        }),
        Value::String(text) => parse_size_str(text).map_err(|reason| field_error(field, reason)),
        other => Err(field_error(
            field,
            format!(
                "expected integer bytes or a string like `64MB`, found {}",
                json_kind(other)
            ),
        )),
    }
}

fn parse_size_str(raw: &str) -> Result<u64, String> {
    let text = raw.trim();
    if text.is_empty() {
        return Err("size string is empty".to_string());
    }
    let split = text
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(text.len());
    let (number, unit) = text.split_at(split);
    let unit = unit.trim().to_ascii_uppercase();

    let valid_number = match number.split_once('.') {
        None => !number.is_empty(),
        Some((integer, fraction)) => {
            !integer.is_empty() && !fraction.is_empty() && !fraction.contains('.')
        }
    };
    if !valid_number {
        return Err(format!(
            "`{raw}` does not start with a decimal number followed by an optional unit"
        ));
    }

    let multiplier: u64 = match unit.as_str() {
        "" | "B" => 1,
        "K" | "KB" | "KIB" => 1 << 10,
        "M" | "MB" | "MIB" => 1 << 20,
        "G" | "GB" | "GIB" => 1 << 30,
        "T" | "TB" | "TIB" => 1 << 40,
        other => return Err(format!("unknown size unit `{other}` in `{raw}`")),
    };

    let numeric: f64 = number
        .parse()
        .map_err(|_| format!("`{raw}` does not contain a valid number"))?;
    let bytes = numeric * multiplier as f64;
    if !bytes.is_finite() || bytes < 0.0 || bytes > u64::MAX as f64 {
        return Err(format!("`{raw}` is out of range for a byte count"));
    }
    Ok(bytes as u64)
}

fn required<F>(lookup: &F, var: &'static str) -> Result<String, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    optional(lookup, var).ok_or(ConfigError::MissingEnv { var })
}

fn optional<F>(lookup: &F, var: &str) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    lookup(var)
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn env_number<F, T>(lookup: &F, var: &'static str, default: T) -> Result<T, ConfigError>
where
    F: Fn(&str) -> Option<String>,
    T: FromStr,
    T::Err: fmt::Display,
{
    match optional(lookup, var) {
        None => Ok(default),
        Some(raw) => raw.parse::<T>().map_err(|error| ConfigError::InvalidEnv {
            var,
            reason: format!("expected a number, found `{raw}` ({error})"),
        }),
    }
}

fn env_enum<F, T>(lookup: &F, var: &'static str, default: T) -> Result<T, ConfigError>
where
    F: Fn(&str) -> Option<String>,
    T: FromStr<Err = String>,
{
    match optional(lookup, var) {
        None => Ok(default),
        Some(raw) => raw
            .parse::<T>()
            .map_err(|reason| ConfigError::InvalidEnv { var, reason }),
    }
}

fn parse_listen<F>(lookup: &F) -> Result<SocketAddr, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let raw = optional(lookup, ENV_LISTEN).unwrap_or_else(|| DEFAULT_LISTEN.to_string());
    raw.parse::<SocketAddr>()
        .map_err(|error| ConfigError::InvalidEnv {
            var: ENV_LISTEN,
            reason: format!("expected `host:port`, found `{raw}` ({error})"),
        })
}

fn positive(value: usize, var: &'static str) -> Result<usize, ConfigError> {
    if value == 0 {
        return Err(ConfigError::InvalidEnv {
            var,
            reason: "must be at least 1".to_string(),
        });
    }
    Ok(value)
}

fn size_field(object: &serde_json::Map<String, Value>, field: &str) -> Result<u64, ConfigError> {
    let value = object
        .get(field)
        .ok_or_else(|| field_error(field, "missing required field"))?;
    parse_size(value, field)
}

fn required_string(
    object: &serde_json::Map<String, Value>,
    field: &str,
    allow_empty: bool,
) -> Result<String, ConfigError> {
    let value = object
        .get(field)
        .ok_or_else(|| field_error(field, "missing required field"))?;
    let text = value.as_str().ok_or_else(|| {
        field_error(
            field,
            format!("expected a string, found {}", json_kind(value)),
        )
    })?;
    let text = text.trim();
    if !allow_empty && text.is_empty() {
        return Err(field_error(field, "must be a non-empty string"));
    }
    Ok(text.to_string())
}

fn optional_string(
    object: &serde_json::Map<String, Value>,
    field: &str,
    default: &str,
) -> Result<String, ConfigError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(default.to_string()),
        Some(Value::String(text)) => Ok(text.trim().to_string()),
        Some(other) => Err(field_error(
            field,
            format!("expected a string, found {}", json_kind(other)),
        )),
    }
}

fn field_error(field: &str, reason: impl Into<String>) -> ConfigError {
    ConfigError::MooncakeField {
        field: field.to_string(),
        reason: reason.into(),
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
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU32, Ordering};

    use serde_json::json;

    use super::*;

    static TEMP_COUNTER: AtomicU32 = AtomicU32::new(0);

    fn write_mooncake_config(contents: &str) -> PathBuf {
        let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "nanorouter-config-test-{}-{unique}.json",
            std::process::id()
        ));
        std::fs::write(&path, contents).expect("write temp mooncake config");
        path
    }

    const VALID_MOONCAKE: &str = r#"{
        "local_hostname": "127.0.0.1",
        "metadata_server": "P2PHANDSHAKE",
        "global_segment_size": "64MB",
        "local_buffer_size": 16777216,
        "protocol": "tcp",
        "device_name": "",
        "master_server_address": "127.0.0.1:50051",
        "tenant_id": "default"
    }"#;

    fn base_env() -> HashMap<String, String> {
        let path = write_mooncake_config(VALID_MOONCAKE);
        HashMap::from([
            (ENV_MODEL.to_string(), "qwen3-0.6b".to_string()),
            (
                ENV_WORKERS.to_string(),
                "regular=http://127.0.0.1:8000".to_string(),
            ),
            (
                ENV_TOKENIZER.to_string(),
                "/models/qwen3/tokenizer.json".to_string(),
            ),
            (ENV_MOONCAKE_CONFIG.to_string(), path.display().to_string()),
        ])
    }

    fn with_env(overrides: &[(&str, &str)]) -> HashMap<String, String> {
        let mut env = base_env();
        for (key, value) in overrides {
            env.insert((*key).to_string(), (*value).to_string());
        }
        env
    }

    fn config_from(env: &HashMap<String, String>) -> Result<RouterConfig, ConfigError> {
        RouterConfig::from_lookup(|key| env.get(key).cloned())
    }

    fn missing_var(env: &HashMap<String, String>) -> String {
        match config_from(env) {
            Err(ConfigError::MissingEnv { var }) => var.to_string(),
            other => panic!("expected MissingEnv, got {other:?}"),
        }
    }

    #[test]
    fn missing_required_vars_are_reported_in_order() {
        let mut env = HashMap::new();
        assert_eq!(missing_var(&env), ENV_MODEL);

        env.insert(ENV_MODEL.to_string(), "m".to_string());
        assert_eq!(missing_var(&env), ENV_WORKERS);

        env.insert(ENV_WORKERS.to_string(), "regular=http://w:1".to_string());
        assert_eq!(missing_var(&env), ENV_TOKENIZER);

        env.insert(
            ENV_TOKENIZER.to_string(),
            "/models/tokenizer.json".to_string(),
        );
        assert_eq!(missing_var(&env), ENV_MOONCAKE_CONFIG);
    }

    #[test]
    fn whitespace_only_values_count_as_missing() {
        let mut env = base_env();
        env.insert(ENV_MODEL.to_string(), "   ".to_string());
        assert_eq!(missing_var(&env), ENV_MODEL);
    }

    #[test]
    fn defaults_and_parsed_values() {
        let env = with_env(&[
            (ENV_LISTEN, "127.0.0.1:9000"),
            (ENV_MODE, "pd"),
            (ENV_POLICY, "least_loaded"),
            (ENV_REQUEST_TIMEOUT_MS, "1000"),
            (ENV_MAX_ATTEMPTS, "4"),
            (ENV_HEALTH_INTERVAL_MS, "500"),
            (ENV_HEALTH_TIMEOUT_MS, "250"),
            (ENV_CB_FAILURES, "7"),
            (ENV_CB_COOLDOWN_MS, "100"),
            (ENV_CB_HALFOPEN_MAX, "2"),
            (ENV_PREFIX_QUERY_BATCH, "64"),
            (ENV_PREFIX_QUERY_CONCURRENCY, "3"),
            (ENV_CHAT_TEMPLATE, "/models/template.jinja"),
        ]);
        let config = config_from(&env).expect("config should parse");

        assert_eq!(config.listen, "127.0.0.1:9000".parse().unwrap());
        assert_eq!(config.mode, Mode::Pd);
        assert_eq!(config.policy, Policy::LeastLoaded);
        assert_eq!(config.model, "qwen3-0.6b");
        assert_eq!(config.workers.len(), 1);
        assert_eq!(config.workers[0].role, WorkerRole::Regular);
        assert_eq!(
            config.tokenizer,
            PathBuf::from("/models/qwen3/tokenizer.json")
        );
        assert_eq!(
            config.chat_template,
            Some(PathBuf::from("/models/template.jinja"))
        );
        assert_eq!(config.request_timeout, Duration::from_millis(1000));
        assert_eq!(config.max_attempts, 4);
        assert_eq!(config.health_interval, Duration::from_millis(500));
        assert_eq!(config.health_timeout, Duration::from_millis(250));
        assert_eq!(config.cb_failures, 7);
        assert_eq!(config.cb_cooldown, Duration::from_millis(100));
        assert_eq!(config.cb_halfopen_max, 2);
        assert_eq!(config.prefix_query_batch, 64);
        assert_eq!(config.prefix_query_concurrency, 3);
        assert_eq!(config.mooncake.global_segment_size, 64 << 20);
        assert_eq!(config.mooncake.local_buffer_size, 16 << 20);
    }

    #[test]
    fn built_in_defaults_match_the_design() {
        let config = config_from(&base_env()).expect("config should parse");

        assert_eq!(config.listen, "0.0.0.0:8080".parse().unwrap());
        assert_eq!(config.mode, Mode::Regular);
        assert_eq!(config.policy, Policy::PrefixAware);
        assert_eq!(config.chat_template, None);
        assert_eq!(config.request_timeout, Duration::from_secs(600));
        assert_eq!(config.max_attempts, 3);
        assert_eq!(config.health_interval, Duration::from_secs(10));
        assert_eq!(config.health_timeout, Duration::from_secs(2));
        assert_eq!(config.cb_failures, 5);
        assert_eq!(config.cb_cooldown, Duration::from_secs(30));
        assert_eq!(config.cb_halfopen_max, 1);
        assert_eq!(config.prefix_query_batch, 256);
        assert_eq!(config.prefix_query_concurrency, 8);
    }

    #[test]
    fn worker_list_parsing() {
        let workers =
            parse_workers(" regular=http://10.0.0.1:8000 , regular=http://10.0.0.2:8000,")
                .expect("regular workers");
        assert_eq!(workers.len(), 2);
        assert_eq!(workers[1].url, "http://10.0.0.2:8000");
        assert_eq!(workers[0].to_string(), "regular=http://10.0.0.1:8000");

        let workers =
            parse_workers("prefill=http://p:8101,decode=http://d:8102").expect("pd workers");
        assert_eq!(workers[0].role, WorkerRole::Prefill);
        assert_eq!(workers[1].role, WorkerRole::Decode);
    }

    #[test]
    fn worker_list_rejects_bad_entries() {
        assert!(parse_workers("").is_err());
        assert!(parse_workers("http://10.0.0.1:8000").is_err());
        assert!(parse_workers("regular=").is_err());
        assert!(parse_workers("bogus=http://10.0.0.1:8000").is_err());
        assert!(parse_workers("regular=http://a,regular=http://b,foo").is_err());
    }

    #[test]
    fn worker_list_errors_name_the_variable() {
        let env = with_env(&[(ENV_WORKERS, "regular")]);
        match config_from(&env) {
            Err(ConfigError::InvalidEnv { var, reason }) => {
                assert_eq!(var, ENV_WORKERS);
                assert!(reason.contains("role=url"), "reason: {reason}");
            }
            other => panic!("expected InvalidEnv, got {other:?}"),
        }
    }

    #[test]
    fn invalid_mode_and_policy_are_named() {
        for (var, value) in [(ENV_MODE, "batch"), (ENV_POLICY, "random")] {
            let env = with_env(&[(var, value)]);
            match config_from(&env) {
                Err(ConfigError::InvalidEnv { var: seen, .. }) => assert_eq!(seen, var),
                other => panic!("expected InvalidEnv for {var}, got {other:?}"),
            }
        }
    }

    #[test]
    fn zero_valued_counts_are_rejected() {
        for var in [
            ENV_MAX_ATTEMPTS,
            ENV_CB_FAILURES,
            ENV_CB_HALFOPEN_MAX,
            ENV_PREFIX_QUERY_BATCH,
            ENV_PREFIX_QUERY_CONCURRENCY,
        ] {
            let env = with_env(&[(var, "0")]);
            match config_from(&env) {
                Err(ConfigError::InvalidEnv { var: seen, .. }) => assert_eq!(seen, var),
                other => panic!("expected InvalidEnv for {var}, got {other:?}"),
            }
        }
    }

    #[test]
    fn size_parsing_accepts_integers_and_units() {
        let field = "global_segment_size";
        assert_eq!(parse_size(&json!(67108864), field).unwrap(), 64 << 20);
        assert_eq!(parse_size(&json!("67108864"), field).unwrap(), 64 << 20);
        assert_eq!(parse_size(&json!("64MB"), field).unwrap(), 64 << 20);
        assert_eq!(parse_size(&json!("64mb"), field).unwrap(), 64 << 20);
        assert_eq!(parse_size(&json!(" 64 MiB "), field).unwrap(), 64 << 20);
        assert_eq!(parse_size(&json!("1GB"), field).unwrap(), 1 << 30);
        assert_eq!(parse_size(&json!("1.5MB"), field).unwrap(), 1_572_864);
        assert_eq!(parse_size(&json!("2T"), field).unwrap(), 2 << 40);
        assert_eq!(parse_size(&json!("512"), field).unwrap(), 512);
        assert_eq!(parse_size(&json!(0), field).unwrap(), 0);
    }

    #[test]
    fn size_parsing_errors_name_the_field() {
        for value in [
            json!("64XB"),
            json!("MB"),
            json!("1.2.3MB"),
            json!(-1),
            json!(1.5),
            json!(true),
            json!([]),
            json!(null),
        ] {
            match parse_size(&value, "local_buffer_size") {
                Err(ConfigError::MooncakeField { field, reason }) => {
                    assert_eq!(field, "local_buffer_size");
                    assert!(!reason.is_empty());
                }
                other => panic!("expected MooncakeField for {value}, got {other:?}"),
            }
        }
    }

    #[test]
    fn mooncake_config_parses_integers_strings_and_defaults() {
        let config = MooncakeConfig::from_json_str(VALID_MOONCAKE).expect("valid config");
        assert_eq!(config.local_hostname, "127.0.0.1");
        assert_eq!(config.metadata_server, "P2PHANDSHAKE");
        assert_eq!(config.global_segment_size, 64 << 20);
        assert_eq!(config.local_buffer_size, 16 << 20);
        assert_eq!(config.protocol, "tcp");
        assert_eq!(config.device_name, "");
        assert_eq!(config.master_server_address, "127.0.0.1:50051");
        assert_eq!(config.tenant_id, "default");

        let minimal = r#"{
            "local_hostname": "127.0.0.1",
            "metadata_server": "P2PHANDSHAKE",
            "global_segment_size": 67108864,
            "local_buffer_size": "16MB",
            "protocol": "tcp",
            "device_name": "",
            "master_server_address": "127.0.0.1:50051"
        }"#;
        let config = MooncakeConfig::from_json_str(minimal).expect("tenant defaults");
        assert_eq!(config.tenant_id, DEFAULT_TENANT);
    }

    #[test]
    fn mooncake_config_errors_name_the_field() {
        let cases = [
            (
                r#"{"local_hostname":"h","metadata_server":"m","global_segment_size":"64MB","local_buffer_size":"16MB","protocol":"tcp","device_name":""}"#,
                "master_server_address",
            ),
            (
                r#"{"local_hostname":"h","metadata_server":"m","global_segment_size":[],"local_buffer_size":"16MB","protocol":"tcp","device_name":"","master_server_address":"a:1"}"#,
                "global_segment_size",
            ),
            (
                r#"{"local_hostname":1,"metadata_server":"m","global_segment_size":"64MB","local_buffer_size":"16MB","protocol":"tcp","device_name":"","master_server_address":"a:1"}"#,
                "local_hostname",
            ),
            (
                r#"{"local_hostname":"h","metadata_server":"m","global_segment_size":0,"local_buffer_size":"16MB","protocol":"tcp","device_name":"","master_server_address":"a:1"}"#,
                "global_segment_size",
            ),
        ];
        for (text, expected_field) in cases {
            match MooncakeConfig::from_json_str(text) {
                Err(ConfigError::MooncakeField { field, .. }) => {
                    assert_eq!(field, expected_field)
                }
                other => panic!("expected field error for {expected_field}, got {other:?}"),
            }
        }
    }

    #[test]
    fn mooncake_config_file_errors() {
        match MooncakeConfig::from_file(Path::new("/nonexistent/mooncake.json")) {
            Err(ConfigError::MooncakeFile { .. }) => {}
            other => panic!("expected MooncakeFile, got {other:?}"),
        }

        let path = write_mooncake_config("{ not json");
        match MooncakeConfig::from_file(&path) {
            Err(ConfigError::MooncakeJson { .. }) => {}
            other => panic!("expected MooncakeJson, got {other:?}"),
        }
        let _ = std::fs::remove_file(path);

        let path = write_mooncake_config("[]");
        match MooncakeConfig::from_file(&path) {
            Err(ConfigError::MooncakeField { field, .. }) => assert_eq!(field, "<root>"),
            other => panic!("expected root field error, got {other:?}"),
        }
        let _ = std::fs::remove_file(path);
    }
}
