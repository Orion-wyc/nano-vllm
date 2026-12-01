//! Tokenizer loading and chat-template rendering.
//!
//! `NANO_ROUTER_TOKENIZER` may point at a `tokenizer.json` file or at the
//! model directory that contains it. For chat requests the template comes
//! from `NANO_ROUTER_CHAT_TEMPLATE` when set, otherwise from the
//! `chat_template` entry of `tokenizer_config.json` next to the tokenizer.
//!
//! Every failure is reported through [`TokenizerError`]; loading a bad path or
//! an invalid template never panics.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use minijinja::{context, Environment, UndefinedBehavior};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokenizers::Tokenizer;

/// One chat message. Tool calls and images are not modelled yet; the template
/// renders `messages` as a list of `{"role": ..., "content": ...}` maps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        ChatMessage {
            role: role.into(),
            content: content.into(),
        }
    }
}

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("tokenizer path `{path}` does not exist or does not contain tokenizer.json")]
    NotFound { path: PathBuf },
    #[error("failed to load tokenizer `{path}`: {reason}")]
    Load { path: PathBuf, reason: String },
    #[error("failed to read chat template `{path}`: {source}")]
    TemplateIo {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to read chat template from `{path}`: {reason}")]
    TemplateConfig { path: PathBuf, reason: String },
    #[error("chat template from `{origin}` is invalid: {reason}")]
    TemplateCompile { origin: String, reason: String },
    #[error("failed to render chat template: {0}")]
    TemplateRender(#[from] minijinja::Error),
    #[error("no chat template is configured (set NANO_ROUTER_CHAT_TEMPLATE or ship chat_template in tokenizer_config.json)")]
    NoChatTemplate,
    #[error("failed to encode text: {reason}")]
    Encode { reason: String },
}

/// Where the active chat template came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplateSource {
    File(PathBuf),
    TokenizerConfig(PathBuf),
}

impl fmt::Display for TemplateSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TemplateSource::File(path) => write!(f, "{}", path.display()),
            TemplateSource::TokenizerConfig(path) => {
                write!(f, "{} (chat_template)", path.display())
            }
        }
    }
}

struct ChatTemplate {
    env: Environment<'static>,
    source: TemplateSource,
}

impl fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatTemplate")
            .field("source", &self.source)
            .finish_non_exhaustive()
    }
}

impl ChatTemplate {
    fn compile(template: String, source: TemplateSource) -> Result<Self, TokenizerError> {
        let mut env = Environment::new();
        env.set_undefined_behavior(UndefinedBehavior::Lenient);
        env.add_function("startswith", |value: String, prefix: String| {
            value.starts_with(&prefix)
        });
        env.add_function("endswith", |value: String, suffix: String| {
            value.ends_with(&suffix)
        });
        let template = rewrite_string_methods(template);
        env.add_template_owned("chat", template).map_err(|error| {
            TokenizerError::TemplateCompile {
                origin: source.to_string(),
                reason: error.to_string(),
            }
        })?;
        Ok(ChatTemplate { env, source })
    }
}

/// Rewrite the string methods used by common Hugging Face chat templates into
/// minijinja global functions.
///
/// Qwen templates call `content.startswith(...)` and `content.endswith(...)`;
/// minijinja does not expose those methods on string values.
fn rewrite_string_methods(template: String) -> String {
    template
        .replace("content.startswith(", "startswith(content, ")
        .replace("content.endswith(", "endswith(content, ")
}

/// Tokenizer plus optional chat template.
pub struct RouterTokenizer {
    tokenizer: Tokenizer,
    path: PathBuf,
    chat_template: Option<ChatTemplate>,
    bos_token: String,
    eos_token: String,
}

impl fmt::Debug for RouterTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RouterTokenizer")
            .field("path", &self.path)
            .field("vocab_size", &self.vocab_size())
            .field(
                "chat_template",
                &self.chat_template.as_ref().map(|template| &template.source),
            )
            .finish()
    }
}

impl RouterTokenizer {
    /// Load `tokenizer.json` and, when available, its chat template.
    pub fn load(
        tokenizer_path: &Path,
        chat_template: Option<&Path>,
    ) -> Result<Self, TokenizerError> {
        let path = resolve_tokenizer_file(tokenizer_path)?;
        let tokenizer = Tokenizer::from_file(&path).map_err(|error| TokenizerError::Load {
            path: path.clone(),
            reason: error.to_string(),
        })?;

        let config = load_tokenizer_config(path.parent())?;
        let (bos_token, eos_token) = config
            .as_ref()
            .map(|config| (config.bos_token.clone(), config.eos_token.clone()))
            .unwrap_or_default();

        let (template, source) = match chat_template {
            Some(template_path) => {
                let text = fs::read_to_string(template_path).map_err(|source| {
                    TokenizerError::TemplateIo {
                        path: template_path.to_path_buf(),
                        source,
                    }
                })?;
                if text.trim().is_empty() {
                    return Err(TokenizerError::TemplateCompile {
                        origin: template_path.display().to_string(),
                        reason: "template is empty".to_string(),
                    });
                }
                (
                    Some(text),
                    Some(TemplateSource::File(template_path.to_path_buf())),
                )
            }
            None => match config.and_then(|config| config.chat_template) {
                Some(text) if !text.trim().is_empty() => {
                    let config_path = path
                        .parent()
                        .unwrap_or_else(|| Path::new(""))
                        .join("tokenizer_config.json");
                    (
                        Some(text),
                        Some(TemplateSource::TokenizerConfig(config_path)),
                    )
                }
                _ => (None, None),
            },
        };

        let chat_template = match (template, source) {
            (Some(template), Some(source)) => Some(ChatTemplate::compile(template, source)?),
            _ => None,
        };

        Ok(RouterTokenizer {
            tokenizer,
            path,
            chat_template,
            bos_token,
            eos_token,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(false)
    }

    pub fn chat_template_source(&self) -> Option<&TemplateSource> {
        self.chat_template.as_ref().map(|template| &template.source)
    }

    /// Encode plain text with the tokenizer's default special tokens, matching
    /// `AutoTokenizer.encode(text)`.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        self.encode_inner(text, true)
    }

    /// Render a chat template with `add_generation_prompt = true`.
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<String, TokenizerError> {
        let template = self
            .chat_template
            .as_ref()
            .ok_or(TokenizerError::NoChatTemplate)?;
        let rendered = template.env.get_template("chat")?.render(context! {
            messages => messages,
            add_generation_prompt => add_generation_prompt,
            bos_token => self.bos_token,
            eos_token => self.eos_token,
        })?;
        Ok(rendered)
    }

    /// Render the chat template and encode the result.
    ///
    /// Mirrors `apply_chat_template(tokenize=True)`: the template already
    /// carries any special tokens, so no extra special tokens are added.
    pub fn encode_chat(&self, messages: &[ChatMessage]) -> Result<Vec<u32>, TokenizerError> {
        let text = self.render_chat(messages, true)?;
        self.encode_inner(&text, false)
    }

    fn encode_inner(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        self.tokenizer
            .encode(text, add_special_tokens)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| TokenizerError::Encode {
                reason: error.to_string(),
            })
    }
}

fn resolve_tokenizer_file(path: &Path) -> Result<PathBuf, TokenizerError> {
    if path.is_dir() {
        let candidate = path.join("tokenizer.json");
        if candidate.is_file() {
            return Ok(candidate);
        }
        return Err(TokenizerError::NotFound { path: candidate });
    }
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    Err(TokenizerError::NotFound {
        path: path.to_path_buf(),
    })
}

#[derive(Default)]
struct TokenizerConfig {
    chat_template: Option<String>,
    bos_token: String,
    eos_token: String,
}

fn load_tokenizer_config(dir: Option<&Path>) -> Result<Option<TokenizerConfig>, TokenizerError> {
    let Some(dir) = dir else {
        return Ok(None);
    };
    let path = dir.join("tokenizer_config.json");
    if !path.is_file() {
        return Ok(None);
    }
    let text = fs::read_to_string(&path).map_err(|error| TokenizerError::TemplateConfig {
        path: path.clone(),
        reason: error.to_string(),
    })?;
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|error| TokenizerError::TemplateConfig {
            path: path.clone(),
            reason: error.to_string(),
        })?;

    let chat_template = match value.get("chat_template") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(template)) => Some(template.clone()),
        Some(serde_json::Value::Array(entries)) => pick_chat_template(entries),
        Some(other) => {
            return Err(TokenizerError::TemplateConfig {
                path,
                reason: format!(
                    "`chat_template` must be a string or an array, found {}",
                    json_kind(other)
                ),
            })
        }
    };

    Ok(Some(TokenizerConfig {
        chat_template,
        bos_token: config_token(&value, "bos_token"),
        eos_token: config_token(&value, "eos_token"),
    }))
}

/// `chat_template` is a list of named templates in newer tokenizer configs.
/// Prefer the one called `default`, otherwise the first usable entry.
fn pick_chat_template(entries: &[serde_json::Value]) -> Option<String> {
    let template_of = |entry: &serde_json::Value| {
        entry
            .as_object()
            .and_then(|object| object.get("template"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
    };
    let named_default = entries.iter().find(|entry| {
        entry
            .as_object()
            .and_then(|object| object.get("name"))
            .and_then(serde_json::Value::as_str)
            == Some("default")
    });
    named_default
        .and_then(template_of)
        .or_else(|| entries.iter().find_map(template_of))
}

/// `bos_token`/`eos_token` can be a bare string or an `AddedToken` object.
fn config_token(value: &serde_json::Value, field: &str) -> String {
    match value.get(field) {
        Some(serde_json::Value::String(token)) => token.clone(),
        Some(serde_json::Value::Object(object)) => object
            .get("content")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string(),
        _ => String::new(),
    }
}

fn json_kind(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;

    static TEMP_COUNTER: AtomicU32 = AtomicU32::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "nanorouter-tokenizer-test-{}-{unique}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }

        fn write(&self, name: &str, contents: &str) -> PathBuf {
            let path = self.0.join(name);
            fs::write(&path, contents).expect("write temp file");
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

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
            "vocab": {"[UNK]": 0, "hello": 1, "world": 2},
            "unk_token": "[UNK]"
        }
    }"#;

    const TEMPLATE: &str = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}";

    fn tokenizer_dir() -> TempDir {
        let dir = TempDir::new();
        dir.write("tokenizer.json", TOKENIZER_JSON);
        dir
    }

    fn messages() -> Vec<ChatMessage> {
        vec![
            ChatMessage::new("system", "be brief"),
            ChatMessage::new("user", "hello world"),
        ]
    }

    #[test]
    fn loads_tokenizer_from_file_and_encodes() {
        let dir = tokenizer_dir();
        let tokenizer = RouterTokenizer::load(&dir.path().join("tokenizer.json"), None)
            .expect("tokenizer loads");
        assert_eq!(tokenizer.vocab_size(), 3);
        assert_eq!(tokenizer.encode("hello world").unwrap(), vec![1, 2]);
        assert_eq!(tokenizer.encode("hello unknown").unwrap(), vec![1, 0]);
        assert_eq!(tokenizer.chat_template_source(), None);
    }

    #[test]
    fn resolves_a_model_directory() {
        let dir = tokenizer_dir();
        let tokenizer = RouterTokenizer::load(dir.path(), None).expect("directory resolves");
        assert_eq!(tokenizer.path(), dir.path().join("tokenizer.json"));
    }

    #[test]
    fn missing_paths_return_errors_instead_of_panicking() {
        let tokenizer = RouterTokenizer::load(Path::new("/nonexistent/tokenizer.json"), None);
        assert!(matches!(tokenizer, Err(TokenizerError::NotFound { .. })));

        let dir = tokenizer_dir();
        let tokenizer = RouterTokenizer::load(
            &dir.path().join("tokenizer.json"),
            Some(Path::new("/nonexistent/template.jinja")),
        );
        assert!(matches!(tokenizer, Err(TokenizerError::TemplateIo { .. })));
    }

    #[test]
    fn renders_an_explicit_template_file() {
        let dir = tokenizer_dir();
        let template = dir.write("chat.jinja", TEMPLATE);
        let tokenizer = RouterTokenizer::load(&dir.path().join("tokenizer.json"), Some(&template))
            .expect("tokenizer with template");

        assert!(matches!(
            tokenizer.chat_template_source(),
            Some(TemplateSource::File(_))
        ));
        let rendered = tokenizer.render_chat(&messages(), true).unwrap();
        assert_eq!(rendered, "system: be brief\nuser: hello world\nassistant: ");
        // Every word outside the toy vocabulary becomes [UNK]; `hello world`
        // still maps to 1, 2 in the middle of the rendered prompt.
        assert_eq!(
            tokenizer.encode_chat(&messages()).unwrap(),
            vec![0, 0, 0, 0, 0, 0, 1, 2, 0, 0]
        );
    }

    #[test]
    fn falls_back_to_tokenizer_config_template() {
        let dir = tokenizer_dir();
        let config = serde_json::json!({
            "bos_token": "<bos>",
            "eos_token": {"content": "<eos>"},
            "chat_template": [
                {"name": "tool_use", "template": "ignored"},
                {"name": "default", "template": TEMPLATE}
            ]
        });
        dir.write("tokenizer_config.json", &config.to_string());

        let tokenizer = RouterTokenizer::load(dir.path(), None).expect("tokenizer with config");
        assert!(matches!(
            tokenizer.chat_template_source(),
            Some(TemplateSource::TokenizerConfig(_))
        ));
        assert_eq!(
            tokenizer.render_chat(&messages(), false).unwrap(),
            "system: be brief\nuser: hello world\n"
        );
    }

    #[test]
    fn explicit_template_wins_over_tokenizer_config() {
        let dir = tokenizer_dir();
        let config = serde_json::json!({"chat_template": "config template"});
        dir.write("tokenizer_config.json", &config.to_string());
        let template = dir.write("chat.jinja", "{{ messages[0].content }}");

        let tokenizer =
            RouterTokenizer::load(dir.path(), Some(&template)).expect("explicit template");
        assert_eq!(
            tokenizer.render_chat(&messages(), true).unwrap(),
            "be brief"
        );
    }

    #[test]
    fn rendering_without_a_template_is_an_error() {
        let dir = tokenizer_dir();
        let tokenizer = RouterTokenizer::load(dir.path(), None).expect("tokenizer loads");
        assert!(matches!(
            tokenizer.render_chat(&messages(), true),
            Err(TokenizerError::NoChatTemplate)
        ));
        assert!(matches!(
            tokenizer.encode_chat(&messages()),
            Err(TokenizerError::NoChatTemplate)
        ));
    }

    #[test]
    fn invalid_template_is_reported_at_load_time() {
        let dir = tokenizer_dir();
        let template = dir.write("chat.jinja", "{% for m in messages %}");
        match RouterTokenizer::load(dir.path(), Some(&template)) {
            Err(TokenizerError::TemplateCompile { .. }) => {}
            other => panic!("expected TemplateCompile, got {other:?}"),
        }
    }

    #[test]
    fn empty_explicit_template_is_an_error() {
        let dir = tokenizer_dir();
        let template = dir.write("chat.jinja", "  \n");
        match RouterTokenizer::load(dir.path(), Some(&template)) {
            Err(TokenizerError::TemplateCompile { reason, .. }) => {
                assert!(reason.contains("empty"), "reason: {reason}");
            }
            other => panic!("expected TemplateCompile, got {other:?}"),
        }
    }

    #[test]
    fn renders_startswith_and_endswith_helpers() {
        let template =
            "{% if content.startswith('a') and content.endswith('b') %}yes{% else %}no{% endif %}";
        let compiled = ChatTemplate::compile(
            template.to_string(),
            TemplateSource::File(PathBuf::from("inline")),
        )
        .expect("compile template");
        let rendered = compiled
            .env
            .get_template("chat")
            .expect("template")
            .render(context! { content => "axb" })
            .expect("render");
        assert_eq!(rendered, "yes");

        let rendered = compiled
            .env
            .get_template("chat")
            .expect("template")
            .render(context! { content => "nope" })
            .expect("render");
        assert_eq!(rendered, "no");
    }

    #[test]
    fn malformed_tokenizer_config_is_an_error() {
        let dir = tokenizer_dir();
        dir.write("tokenizer_config.json", "not json");
        assert!(matches!(
            RouterTokenizer::load(dir.path(), None),
            Err(TokenizerError::TemplateConfig { .. })
        ));
    }
}
