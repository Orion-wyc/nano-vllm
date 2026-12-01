//! Configuration for nanorouter and for the Mooncake store client.
//!
//! Two sources are involved:
//!
//! - command-line flags describe the router itself and the Mooncake library;
//! - `--mooncake-config` points at a JSON document shared with the workers.
//!
//! Both are validated eagerly: a missing flag, an unparseable value, or a bad
//! Mooncake field aborts startup with an error that names the culprit.

use std::fmt;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

use serde_json::Value;
use thiserror::Error;

pub const ARG_LISTEN: &str = "--listen";
pub const ARG_MODE: &str = "--mode";
pub const ARG_MODEL: &str = "--model";
pub const ARG_WORKERS: &str = "--workers";
pub const ARG_PREFILL: &str = "--prefill";
pub const ARG_DECODE: &str = "--decode";
pub const ARG_TOKENIZER: &str = "--tokenizer";
pub const ARG_CHAT_TEMPLATE: &str = "--chat-template";
pub const ARG_POLICY: &str = "--policy";
pub const ARG_REQUEST_TIMEOUT_MS: &str = "--request-timeout-ms";
pub const ARG_MAX_ATTEMPTS: &str = "--max-attempts";
pub const ARG_HEALTH_INTERVAL_MS: &str = "--health-interval-ms";
pub const ARG_HEALTH_TIMEOUT_MS: &str = "--health-timeout-ms";
pub const ARG_CB_FAILURES: &str = "--cb-failures";
pub const ARG_CB_COOLDOWN_MS: &str = "--cb-cooldown-ms";
pub const ARG_CB_HALFOPEN_MAX: &str = "--cb-halfopen-max";
pub const ARG_PREFIX_QUERY_BATCH: &str = "--prefix-query-batch";
pub const ARG_PREFIX_QUERY_CONCURRENCY: &str = "--prefix-query-concurrency";
pub const ARG_MOONCAKE_CONFIG: &str = "--mooncake-config";
pub const ARG_MOONCAKE_LIBRARY: &str = "--mooncake-library";

pub const DEFAULT_LISTEN: &str = "0.0.0.0:8080";
pub const DEFAULT_TENANT: &str = "default";

/// Help text printed for `-h` and `--help`.
pub const USAGE: &str = "\
Usage: nanorouter [OPTIONS]

Options:
  --listen <ADDR>                 listen address (default 0.0.0.0:8080)
  --mode <regular|pd>             serving mode (default regular)
  --model <NAME>                  public model name (required)
  --workers <url,...>             regular worker URLs; only with --mode regular (required)
  --prefill <url,...>             prefill worker URLs; only with --mode pd (required in pd)
  --decode <url,...>              decode worker URLs; only with --mode pd (required in pd)
  --tokenizer <PATH>              tokenizer.json or model directory (required)
  --chat-template <PATH>          custom chat template
  --policy <POLICY>               round_robin|least_loaded|prefix_aware (default prefix_aware)
  --request-timeout-ms <MS>       whole-request deadline (default 600000)
  --max-attempts <N>              attempts per stage (default 3)
  --health-interval-ms <MS>       probe interval (default 10000)
  --health-timeout-ms <MS>        probe timeout (default 2000)
  --cb-failures <N>               consecutive failures before open (default 5)
  --cb-cooldown-ms <MS>           breaker cooldown (default 30000)
  --cb-halfopen-max <N>           half-open probes (default 1)
  --prefix-query-batch <N>        keys per batch_is_exist (default 256)
  --prefix-query-concurrency <N>  in-flight prefix queries (default 8)
  --mooncake-config <PATH>        Mooncake JSON config (required)
  --mooncake-library <PATH>       libmooncake_store.so (required)
  -h, --help                      print this help
";

/// Outcome of parsing the command line.
#[derive(Debug)]
pub enum ParseOutcome {
    /// Configuration to start the router with.
    Config(Box<RouterConfig>),
    /// `--help` was requested; print [`USAGE`] and exit successfully.
    Help,
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("missing required argument `{arg}`")]
    MissingArg { arg: &'static str },
    #[error("argument `{arg}` requires a value")]
    MissingValue { arg: &'static str },
    #[error("unknown argument `{arg}` (try --help)")]
    UnknownArg { arg: String },
    #[error("invalid value for `{arg}`: {reason}")]
    InvalidArg { arg: &'static str, reason: String },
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

/// Mooncake connection settings, read from the file passed to `--mooncake-config`.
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
    pub mooncake_library: PathBuf,
}

impl RouterConfig {
    /// Parse command-line arguments into a router configuration.
    ///
    /// Both `--flag value` and `--flag=value` are accepted. Repeated scalar
    /// flags follow last-one-wins; `-h` and `--help` return
    /// [`ParseOutcome::Help`] so the caller can print [`USAGE`].
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] when a required flag is absent, a flag has no
    /// value, a value cannot be parsed, or the Mooncake JSON cannot be read.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use nanorouter::config::{ParseOutcome, RouterConfig};
    ///
    /// match RouterConfig::from_args(["--model", "m", "--workers", "http://w:1"])? {
    ///     ParseOutcome::Config(_config) => {}
    ///     ParseOutcome::Help => {}
    /// }
    /// # Ok::<(), nanorouter::config::ConfigError>(())
    /// ```
    pub fn from_args<I, S>(args: I) -> Result<ParseOutcome, ConfigError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut args = RawArgs::new(args);
        let mut listen = None;
        let mut mode = None;
        let mut model = None;
        let mut workers = None;
        let mut prefill = None;
        let mut decode = None;
        let mut tokenizer = None;
        let mut chat_template = None;
        let mut policy = None;
        let mut request_timeout = None;
        let mut max_attempts = None;
        let mut health_interval = None;
        let mut health_timeout = None;
        let mut cb_failures = None;
        let mut cb_cooldown = None;
        let mut cb_halfopen_max = None;
        let mut prefix_query_batch = None;
        let mut prefix_query_concurrency = None;
        let mut mooncake_config = None;
        let mut mooncake_library = None;

        while let Some(argument) = args.next_arg() {
            if argument == "-h" || argument == "--help" {
                return Ok(ParseOutcome::Help);
            }
            let (flag, inline) = split_flag(&argument);
            let mut value = |arg: &'static str| args.value(arg, inline.clone());
            match flag {
                ARG_LISTEN => listen = Some(value(ARG_LISTEN)?),
                ARG_MODE => mode = Some(value(ARG_MODE)?),
                ARG_MODEL => model = Some(value(ARG_MODEL)?),
                ARG_WORKERS => workers = Some(value(ARG_WORKERS)?),
                ARG_PREFILL => prefill = Some(value(ARG_PREFILL)?),
                ARG_DECODE => decode = Some(value(ARG_DECODE)?),
                ARG_TOKENIZER => tokenizer = Some(value(ARG_TOKENIZER)?),
                ARG_CHAT_TEMPLATE => chat_template = Some(value(ARG_CHAT_TEMPLATE)?),
                ARG_POLICY => policy = Some(value(ARG_POLICY)?),
                ARG_REQUEST_TIMEOUT_MS => request_timeout = Some(value(ARG_REQUEST_TIMEOUT_MS)?),
                ARG_MAX_ATTEMPTS => max_attempts = Some(value(ARG_MAX_ATTEMPTS)?),
                ARG_HEALTH_INTERVAL_MS => health_interval = Some(value(ARG_HEALTH_INTERVAL_MS)?),
                ARG_HEALTH_TIMEOUT_MS => health_timeout = Some(value(ARG_HEALTH_TIMEOUT_MS)?),
                ARG_CB_FAILURES => cb_failures = Some(value(ARG_CB_FAILURES)?),
                ARG_CB_COOLDOWN_MS => cb_cooldown = Some(value(ARG_CB_COOLDOWN_MS)?),
                ARG_CB_HALFOPEN_MAX => cb_halfopen_max = Some(value(ARG_CB_HALFOPEN_MAX)?),
                ARG_PREFIX_QUERY_BATCH => prefix_query_batch = Some(value(ARG_PREFIX_QUERY_BATCH)?),
                ARG_PREFIX_QUERY_CONCURRENCY => {
                    prefix_query_concurrency = Some(value(ARG_PREFIX_QUERY_CONCURRENCY)?)
                }
                ARG_MOONCAKE_CONFIG => mooncake_config = Some(value(ARG_MOONCAKE_CONFIG)?),
                ARG_MOONCAKE_LIBRARY => mooncake_library = Some(value(ARG_MOONCAKE_LIBRARY)?),
                other => {
                    return Err(ConfigError::UnknownArg {
                        arg: other.to_string(),
                    })
                }
            }
        }

        let listen = parse_listen(listen)?;
        let mode = enum_value(mode, ARG_MODE, Mode::Regular)?;
        let model = required(model, ARG_MODEL)?;
        let workers = worker_specs(
            mode,
            url_list(workers, ARG_WORKERS)?,
            url_list(prefill, ARG_PREFILL)?,
            url_list(decode, ARG_DECODE)?,
        )?;
        let tokenizer = PathBuf::from(required(tokenizer, ARG_TOKENIZER)?);
        let chat_template = optional(chat_template).map(PathBuf::from);
        let policy = enum_value(policy, ARG_POLICY, Policy::PrefixAware)?;

        let request_timeout =
            Duration::from_millis(number(request_timeout, ARG_REQUEST_TIMEOUT_MS, 600_000)?);
        let max_attempts = positive(number(max_attempts, ARG_MAX_ATTEMPTS, 3)?, ARG_MAX_ATTEMPTS)?;
        let health_interval =
            Duration::from_millis(number(health_interval, ARG_HEALTH_INTERVAL_MS, 10_000)?);
        let health_timeout =
            Duration::from_millis(number(health_timeout, ARG_HEALTH_TIMEOUT_MS, 2_000)?);
        let cb_failures = positive(number(cb_failures, ARG_CB_FAILURES, 5)?, ARG_CB_FAILURES)?;
        let cb_cooldown = Duration::from_millis(number(cb_cooldown, ARG_CB_COOLDOWN_MS, 30_000)?);
        let cb_halfopen_max = positive(
            number(cb_halfopen_max, ARG_CB_HALFOPEN_MAX, 1)?,
            ARG_CB_HALFOPEN_MAX,
        )?;
        let prefix_query_batch = positive(
            number(prefix_query_batch, ARG_PREFIX_QUERY_BATCH, 256)?,
            ARG_PREFIX_QUERY_BATCH,
        )?;
        let prefix_query_concurrency = positive(
            number(prefix_query_concurrency, ARG_PREFIX_QUERY_CONCURRENCY, 8)?,
            ARG_PREFIX_QUERY_CONCURRENCY,
        )?;

        let mooncake_path = PathBuf::from(required(mooncake_config, ARG_MOONCAKE_CONFIG)?);
        let mooncake_library = PathBuf::from(required(mooncake_library, ARG_MOONCAKE_LIBRARY)?);
        let mooncake = MooncakeConfig::from_file(&mooncake_path)?;

        Ok(ParseOutcome::Config(Box::new(RouterConfig {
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
            mooncake_library,
        })))
    }
}

/// Iterator over the process arguments with inline `--flag=value` support.
struct RawArgs {
    items: std::vec::IntoIter<String>,
}

impl RawArgs {
    fn new<I, S>(args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let items = args
            .into_iter()
            .map(|argument| argument.as_ref().to_string())
            .collect::<Vec<_>>();
        Self {
            items: items.into_iter(),
        }
    }

    fn next_arg(&mut self) -> Option<String> {
        self.items.next()
    }

    fn value(&mut self, arg: &'static str, inline: Option<String>) -> Result<String, ConfigError> {
        match inline {
            Some(value) => Ok(value),
            None => self.items.next().ok_or(ConfigError::MissingValue { arg }),
        }
    }
}

/// Split `--flag=value` into the flag and its inline value.
fn split_flag(argument: &str) -> (&str, Option<String>) {
    if argument.starts_with("--") {
        if let Some((flag, value)) = argument.split_once('=') {
            return (flag, Some(value.to_string()));
        }
    }
    (argument, None)
}

/// Parse a comma-separated URL list.
///
/// Empty entries (including a trailing comma) are ignored. A list that ends
/// up empty is an error.
fn parse_urls(raw: &str) -> Result<Vec<String>, String> {
    let urls: Vec<String> = raw
        .split(',')
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .map(str::to_string)
        .collect();
    if urls.is_empty() {
        return Err("worker list is empty (expected comma-separated URLs)".to_string());
    }
    Ok(urls)
}

/// Turn the raw URL flags into worker specs for the selected mode.
///
/// Regular mode accepts only `--workers`; P/D mode accepts only `--prefill`
/// and `--decode`. Flags that do not belong to the mode are rejected so a
/// misplaced worker list cannot be silently ignored.
fn worker_specs(
    mode: Mode,
    workers: Option<Vec<String>>,
    prefill: Option<Vec<String>>,
    decode: Option<Vec<String>>,
) -> Result<Vec<WorkerSpec>, ConfigError> {
    match mode {
        Mode::Regular => {
            if prefill.is_some() {
                return Err(mode_mismatch(ARG_PREFILL, mode));
            }
            if decode.is_some() {
                return Err(mode_mismatch(ARG_DECODE, mode));
            }
            let urls = workers.ok_or(ConfigError::MissingArg { arg: ARG_WORKERS })?;
            Ok(urls
                .into_iter()
                .map(|url| WorkerSpec {
                    role: WorkerRole::Regular,
                    url,
                })
                .collect())
        }
        Mode::Pd => {
            if workers.is_some() {
                return Err(mode_mismatch(ARG_WORKERS, mode));
            }
            let prefill = prefill.ok_or(ConfigError::MissingArg { arg: ARG_PREFILL })?;
            let decode = decode.ok_or(ConfigError::MissingArg { arg: ARG_DECODE })?;
            Ok(prefill
                .into_iter()
                .map(|url| WorkerSpec {
                    role: WorkerRole::Prefill,
                    url,
                })
                .chain(decode.into_iter().map(|url| WorkerSpec {
                    role: WorkerRole::Decode,
                    url,
                }))
                .collect())
        }
    }
}

fn mode_mismatch(arg: &'static str, mode: Mode) -> ConfigError {
    let reason = match mode {
        Mode::Regular => "only valid with `--mode pd`".to_string(),
        Mode::Pd => "only valid with `--mode regular`".to_string(),
    };
    ConfigError::InvalidArg { arg, reason }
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

fn required(value: Option<String>, arg: &'static str) -> Result<String, ConfigError> {
    optional(value).ok_or(ConfigError::MissingArg { arg })
}

fn optional(value: Option<String>) -> Option<String> {
    value
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn url_list(value: Option<String>, arg: &'static str) -> Result<Option<Vec<String>>, ConfigError> {
    match optional(value) {
        None => Ok(None),
        Some(raw) => parse_urls(&raw)
            .map(Some)
            .map_err(|reason| ConfigError::InvalidArg { arg, reason }),
    }
}

fn number<T>(value: Option<String>, arg: &'static str, default: T) -> Result<T, ConfigError>
where
    T: FromStr,
    T::Err: fmt::Display,
{
    match optional(value) {
        None => Ok(default),
        Some(raw) => raw.parse::<T>().map_err(|error| ConfigError::InvalidArg {
            arg,
            reason: format!("expected a number, found `{raw}` ({error})"),
        }),
    }
}

fn enum_value<T>(value: Option<String>, arg: &'static str, default: T) -> Result<T, ConfigError>
where
    T: FromStr<Err = String>,
{
    match optional(value) {
        None => Ok(default),
        Some(raw) => raw
            .parse::<T>()
            .map_err(|reason| ConfigError::InvalidArg { arg, reason }),
    }
}

fn parse_listen(value: Option<String>) -> Result<SocketAddr, ConfigError> {
    let raw = optional(value).unwrap_or_else(|| DEFAULT_LISTEN.to_string());
    raw.parse::<SocketAddr>()
        .map_err(|error| ConfigError::InvalidArg {
            arg: ARG_LISTEN,
            reason: format!("expected `host:port`, found `{raw}` ({error})"),
        })
}

fn positive(value: usize, arg: &'static str) -> Result<usize, ConfigError> {
    if value == 0 {
        return Err(ConfigError::InvalidArg {
            arg,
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

    const BASE_LIBRARY: &str = "/opt/mooncake/libmooncake_store.so";

    fn base_args() -> Vec<String> {
        let path = write_mooncake_config(VALID_MOONCAKE);
        vec![
            ARG_MODEL.to_string(),
            "qwen3-0.6b".to_string(),
            ARG_WORKERS.to_string(),
            "http://127.0.0.1:8000".to_string(),
            ARG_TOKENIZER.to_string(),
            "/models/qwen3/tokenizer.json".to_string(),
            ARG_MOONCAKE_CONFIG.to_string(),
            path.display().to_string(),
            ARG_MOONCAKE_LIBRARY.to_string(),
            BASE_LIBRARY.to_string(),
        ]
    }

    fn pd_args() -> Vec<String> {
        let path = write_mooncake_config(VALID_MOONCAKE);
        vec![
            ARG_MODE.to_string(),
            "pd".to_string(),
            ARG_MODEL.to_string(),
            "qwen3-0.6b".to_string(),
            ARG_PREFILL.to_string(),
            "http://127.0.0.1:8101,http://127.0.0.1:8102".to_string(),
            ARG_DECODE.to_string(),
            "http://127.0.0.1:8201".to_string(),
            ARG_TOKENIZER.to_string(),
            "/models/qwen3/tokenizer.json".to_string(),
            ARG_MOONCAKE_CONFIG.to_string(),
            path.display().to_string(),
            ARG_MOONCAKE_LIBRARY.to_string(),
            BASE_LIBRARY.to_string(),
        ]
    }

    fn remove_flag(args: &mut Vec<String>, flag: &str) {
        if let Some(index) = args.iter().position(|arg| arg == flag) {
            args.drain(index..=index + 1);
        }
    }

    fn with_args(overrides: &[(&str, &str)]) -> Vec<String> {
        let mut args = base_args();
        for (flag, value) in overrides {
            args.push((*flag).to_string());
            args.push((*value).to_string());
        }
        args
    }

    fn config_from(args: &[String]) -> Result<RouterConfig, ConfigError> {
        match RouterConfig::from_args(args)? {
            ParseOutcome::Config(config) => Ok(*config),
            ParseOutcome::Help => panic!("expected a configuration, got --help"),
        }
    }

    fn missing_arg(args: &[String]) -> String {
        match config_from(args) {
            Err(ConfigError::MissingArg { arg }) => arg.to_string(),
            other => panic!("expected MissingArg, got {other:?}"),
        }
    }

    #[test]
    fn missing_required_args_are_reported_in_order() {
        let mut args: Vec<String> = Vec::new();
        assert_eq!(missing_arg(&args), ARG_MODEL);

        args.extend([ARG_MODEL.to_string(), "m".to_string()]);
        assert_eq!(missing_arg(&args), ARG_WORKERS);

        args.extend([ARG_WORKERS.to_string(), "http://w:1".to_string()]);
        assert_eq!(missing_arg(&args), ARG_TOKENIZER);

        args.extend([
            ARG_TOKENIZER.to_string(),
            "/models/tokenizer.json".to_string(),
        ]);
        assert_eq!(missing_arg(&args), ARG_MOONCAKE_CONFIG);

        args.extend([
            ARG_MOONCAKE_CONFIG.to_string(),
            "/nonexistent/mooncake.json".to_string(),
        ]);
        assert_eq!(missing_arg(&args), ARG_MOONCAKE_LIBRARY);
    }

    #[test]
    fn whitespace_only_values_count_as_missing() {
        let args = with_args(&[(ARG_MODEL, "   ")]);
        assert_eq!(missing_arg(&args), ARG_MODEL);
    }

    #[test]
    fn defaults_and_parsed_values() {
        let args = with_args(&[
            (ARG_LISTEN, "127.0.0.1:9000"),
            (ARG_POLICY, "least_loaded"),
            (ARG_REQUEST_TIMEOUT_MS, "1000"),
            (ARG_MAX_ATTEMPTS, "4"),
            (ARG_HEALTH_INTERVAL_MS, "500"),
            (ARG_HEALTH_TIMEOUT_MS, "250"),
            (ARG_CB_FAILURES, "7"),
            (ARG_CB_COOLDOWN_MS, "100"),
            (ARG_CB_HALFOPEN_MAX, "2"),
            (ARG_PREFIX_QUERY_BATCH, "64"),
            (ARG_PREFIX_QUERY_CONCURRENCY, "3"),
            (ARG_CHAT_TEMPLATE, "/models/template.jinja"),
        ]);
        let config = config_from(&args).expect("config should parse");

        assert_eq!(config.listen, "127.0.0.1:9000".parse().unwrap());
        assert_eq!(config.mode, Mode::Regular);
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
        assert_eq!(config.mooncake_library, PathBuf::from(BASE_LIBRARY));
    }

    #[test]
    fn built_in_defaults_match_the_design() {
        let config = config_from(&base_args()).expect("config should parse");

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
    fn inline_flag_values_are_accepted() {
        let path = write_mooncake_config(VALID_MOONCAKE);
        let args = vec![
            format!("{ARG_LISTEN}=127.0.0.1:7000"),
            format!("{ARG_MODEL}=inline"),
            format!("{ARG_WORKERS}=http://w:1"),
            format!("{ARG_TOKENIZER}=/models/tokenizer.json"),
            format!("{ARG_MOONCAKE_CONFIG}={}", path.display()),
            format!("{ARG_MOONCAKE_LIBRARY}={BASE_LIBRARY}"),
        ];
        let config = config_from(&args).expect("inline values should parse");
        assert_eq!(config.listen, "127.0.0.1:7000".parse().unwrap());
        assert_eq!(config.model, "inline");
        assert_eq!(config.workers[0].url, "http://w:1");
    }

    #[test]
    fn later_flags_override_earlier_ones() {
        let args = with_args(&[(ARG_LISTEN, "127.0.0.1:9001")]);
        let config = config_from(&args).expect("config should parse");
        assert_eq!(config.listen, "127.0.0.1:9001".parse().unwrap());
    }

    #[test]
    fn help_is_reported() {
        for flag in ["-h", "--help"] {
            match RouterConfig::from_args([flag]) {
                Ok(ParseOutcome::Help) => {}
                other => panic!("expected Help for {flag}, got {other:?}"),
            }
        }
    }

    #[test]
    fn unknown_arguments_are_rejected() {
        match RouterConfig::from_args(["--bogus"]) {
            Err(ConfigError::UnknownArg { arg }) => assert_eq!(arg, "--bogus"),
            other => panic!("expected UnknownArg, got {other:?}"),
        }
    }

    #[test]
    fn flags_without_values_are_reported() {
        match RouterConfig::from_args([ARG_MODEL]) {
            Err(ConfigError::MissingValue { arg }) => assert_eq!(arg, ARG_MODEL),
            other => panic!("expected MissingValue, got {other:?}"),
        }
    }

    #[test]
    fn worker_list_errors_name_the_flag() {
        let args = with_args(&[(ARG_WORKERS, " , ")]);
        match config_from(&args) {
            Err(ConfigError::InvalidArg { arg, reason }) => {
                assert_eq!(arg, ARG_WORKERS);
                assert!(reason.contains("empty"), "reason: {reason}");
            }
            other => panic!("expected InvalidArg, got {other:?}"),
        }
    }

    #[test]
    fn invalid_mode_and_policy_are_named() {
        for (flag, value) in [(ARG_MODE, "batch"), (ARG_POLICY, "random")] {
            let args = with_args(&[(flag, value)]);
            match config_from(&args) {
                Err(ConfigError::InvalidArg { arg: seen, .. }) => assert_eq!(seen, flag),
                other => panic!("expected InvalidArg for {flag}, got {other:?}"),
            }
        }
    }

    #[test]
    fn zero_valued_counts_are_rejected() {
        for flag in [
            ARG_MAX_ATTEMPTS,
            ARG_CB_FAILURES,
            ARG_CB_HALFOPEN_MAX,
            ARG_PREFIX_QUERY_BATCH,
            ARG_PREFIX_QUERY_CONCURRENCY,
        ] {
            let args = with_args(&[(flag, "0")]);
            match config_from(&args) {
                Err(ConfigError::InvalidArg { arg: seen, .. }) => assert_eq!(seen, flag),
                other => panic!("expected InvalidArg for {flag}, got {other:?}"),
            }
        }
    }

    #[test]
    fn pd_mode_builds_prefill_and_decode_workers() {
        let config = config_from(&pd_args()).expect("pd config should parse");

        assert_eq!(config.mode, Mode::Pd);
        assert_eq!(config.workers.len(), 3);
        assert_eq!(config.workers[0].role, WorkerRole::Prefill);
        assert_eq!(config.workers[0].url, "http://127.0.0.1:8101");
        assert_eq!(config.workers[1].role, WorkerRole::Prefill);
        assert_eq!(config.workers[1].url, "http://127.0.0.1:8102");
        assert_eq!(config.workers[2].role, WorkerRole::Decode);
        assert_eq!(config.workers[2].url, "http://127.0.0.1:8201");
    }

    #[test]
    fn pd_mode_requires_prefill_and_decode() {
        for missing in [ARG_PREFILL, ARG_DECODE] {
            let mut args = pd_args();
            remove_flag(&mut args, missing);
            match config_from(&args) {
                Err(ConfigError::MissingArg { arg }) => assert_eq!(arg, missing),
                other => panic!("expected MissingArg for {missing}, got {other:?}"),
            }
        }
    }

    #[test]
    fn mode_specific_worker_flags_are_rejected() {
        let mut args = base_args();
        args.extend([ARG_PREFILL.to_string(), "http://p:1".to_string()]);
        match config_from(&args) {
            Err(ConfigError::InvalidArg { arg, .. }) => assert_eq!(arg, ARG_PREFILL),
            other => panic!("expected InvalidArg for {ARG_PREFILL}, got {other:?}"),
        }

        let mut args = pd_args();
        args.extend([ARG_WORKERS.to_string(), "http://w:1".to_string()]);
        match config_from(&args) {
            Err(ConfigError::InvalidArg { arg, .. }) => assert_eq!(arg, ARG_WORKERS),
            other => panic!("expected InvalidArg for {ARG_WORKERS}, got {other:?}"),
        }
    }

    #[test]
    fn url_list_parsing() {
        let urls =
            parse_urls(" http://10.0.0.1:8000 , http://10.0.0.2:8000,").expect("regular workers");
        assert_eq!(urls.len(), 2);
        assert_eq!(urls[0], "http://10.0.0.1:8000");
        assert_eq!(urls[1], "http://10.0.0.2:8000");

        assert!(parse_urls("").is_err());
        assert!(parse_urls(" , ").is_err());
    }

    #[test]
    fn regular_workers_default_to_the_regular_role() {
        let config = config_from(&base_args()).expect("config should parse");
        assert_eq!(config.workers.len(), 1);
        assert_eq!(config.workers[0].role, WorkerRole::Regular);
        assert_eq!(config.workers[0].url, "http://127.0.0.1:8000");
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
