//! Runtime contracts for nanorouter.
//!
//! This crate currently provides the pieces that the HTTP front end and the
//! prefix matcher will share:
//!
//! - [`config`]: environment and Mooncake JSON configuration.
//! - [`tokenizer`]: `tokenizer.json` loading plus chat-template rendering.
//! - [`prefix`]: Mooncake key derivation and the `mooncake_store` client
//!   wrapper.
//!
//! Library code never panics on bad input: every fallible operation returns a
//! `Result`. The binary decides whether to exit.

pub mod config;
pub mod prefix;
pub mod tokenizer;

pub use config::{MooncakeConfig, RouterConfig};
pub use tokenizer::RouterTokenizer;

/// Version reported in startup logs.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
