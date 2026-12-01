//! Runtime contracts and HTTP front end for nanorouter.
//!
//! - [`config`]: command-line and Mooncake JSON configuration.
//! - [`tokenizer`]: `tokenizer.json` loading plus chat-template rendering.
//! - [`prefix`]: Mooncake key derivation and the `mooncake_store` client
//!   wrapper.
//! - [`internal`]: worker internal API wire types.
//! - [`breaker`], [`registry`], [`health`], [`selection`]: worker lifecycle.
//! - [`proxy`], [`pd`], [`server`]: request forwarding and OpenAI front end.
//!
//! Library code never panics on bad input: every fallible operation returns a
//! `Result`. The binary decides whether to exit.

pub mod breaker;
pub mod config;
pub mod health;
pub mod internal;
pub mod pd;
pub mod prefix;
pub mod proxy;
pub mod registry;
pub mod selection;
pub mod server;
pub mod tokenizer;

pub use config::{MooncakeConfig, RouterConfig};
pub use tokenizer::RouterTokenizer;

/// Version reported in startup logs.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
