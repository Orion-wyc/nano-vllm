//! Deterministic Mooncake object keys for prefix KV caching.
//!
//! The derivation must stay byte-for-byte identical to
//! `nanovllm/serving/prefix_cache.py`, because workers write objects and the
//! router only ever derives keys to probe them:
//!
//! ```text
//! block_tokens = uint32_le(t0) || ... || uint32_le(tn)
//! h0 = sha256(scope_utf8 || 0x00 || block_tokens_0)
//! hi = sha256(h_{i-1}_raw || block_tokens_i)      (raw 32-byte digest)
//!
//! kv_key(h)    = "nano:kv:v1:{scope}:{hex(h)}"
//! state_key(h) = "nano:state:v1:{scope}:{hex(h)}"
//! ```
//!
//! Only complete blocks participate; a trailing partial block is ignored.

use sha2::{Digest, Sha256};
use thiserror::Error;

pub const KV_KEY_PREFIX: &str = "nano:kv:v1";
pub const STATE_KEY_PREFIX: &str = "nano:state:v1";
pub const SCOPE_SEPARATOR: u8 = 0x00;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum KeyError {
    #[error("scope must be a non-empty string")]
    EmptyScope,
    #[error("block_size must be positive")]
    ZeroBlockSize,
}

/// Builds chained prefix hashes and Mooncake keys for one scope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixKeyBuilder {
    scope: String,
    block_size: usize,
}

impl PrefixKeyBuilder {
    pub fn new(scope: impl Into<String>, block_size: usize) -> Result<Self, KeyError> {
        let scope = scope.into();
        if scope.is_empty() {
            return Err(KeyError::EmptyScope);
        }
        if block_size == 0 {
            return Err(KeyError::ZeroBlockSize);
        }
        Ok(PrefixKeyBuilder { scope, block_size })
    }

    pub fn scope(&self) -> &str {
        &self.scope
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Hashes of every complete block, in order.
    pub fn block_hashes(&self, token_ids: &[u32]) -> Vec<String> {
        let num_blocks = token_ids.len() / self.block_size;
        let mut hashes = Vec::with_capacity(num_blocks);
        let mut previous: Option<[u8; 32]> = None;

        for block_index in 0..num_blocks {
            let start = block_index * self.block_size;
            let block = &token_ids[start..start + self.block_size];

            let mut hasher = Sha256::new();
            match previous {
                None => {
                    hasher.update(self.scope.as_bytes());
                    hasher.update([SCOPE_SEPARATOR]);
                }
                Some(digest) => hasher.update(digest),
            }
            for token in block {
                hasher.update(token.to_le_bytes());
            }

            let digest: [u8; 32] = hasher.finalize().into();
            hashes.push(hex::encode(digest));
            previous = Some(digest);
        }

        hashes
    }

    pub fn kv_key(&self, prefix_hash: &str) -> String {
        format!("{KV_KEY_PREFIX}:{}:{prefix_hash}", self.scope)
    }

    pub fn state_key(&self, prefix_hash: &str) -> String {
        format!("{STATE_KEY_PREFIX}:{}:{prefix_hash}", self.scope)
    }
}

/// Hash every complete block for `scope`/`block_size`.
///
/// Returns an empty vector when `scope` is empty or `block_size` is zero,
/// mirroring "no complete blocks". Use [`PrefixKeyBuilder::new`] when the
/// configuration must be validated up front.
pub fn block_hashes(scope: &str, block_size: usize, token_ids: &[u32]) -> Vec<String> {
    match PrefixKeyBuilder::new(scope, block_size) {
        Ok(builder) => builder.block_hashes(token_ids),
        Err(_) => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;

    const FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/prefix_vectors.json"
    );

    #[derive(Debug, Deserialize)]
    struct Fixture {
        cases: Vec<FixtureCase>,
        keys: FixtureKeys,
    }

    #[derive(Debug, Deserialize)]
    struct FixtureCase {
        name: String,
        scope: String,
        block_size: usize,
        token_ids: Vec<u32>,
        hashes: Vec<String>,
    }

    #[derive(Debug, Deserialize)]
    struct FixtureKeys {
        scope: String,
        block_size: usize,
        hash: String,
        kv_key: String,
        state_key: String,
    }

    fn fixture() -> Fixture {
        let text = std::fs::read_to_string(FIXTURE).expect("read prefix fixture");
        serde_json::from_str(&text).expect("parse prefix fixture")
    }

    #[test]
    fn matches_python_generated_vectors() {
        let fixture = fixture();
        assert!(!fixture.cases.is_empty());
        for case in &fixture.cases {
            let builder = PrefixKeyBuilder::new(case.scope.clone(), case.block_size)
                .expect("fixture case is valid");
            assert_eq!(
                builder.block_hashes(&case.token_ids),
                case.hashes,
                "case `{}`",
                case.name
            );
        }
    }

    #[test]
    fn fixture_covers_three_blocks_and_a_partial_tail() {
        let fixture = fixture();
        let three = fixture
            .cases
            .iter()
            .find(|case| case.name == "three_full_blocks")
            .expect("three_full_blocks case");
        assert_eq!(three.hashes.len(), 3);
        assert_eq!(three.token_ids.len(), three.block_size * 3);

        assert!(
            fixture
                .cases
                .iter()
                .any(|case| case.token_ids.len() % case.block_size != 0),
            "fixture must include a non-multiple prompt length"
        );
    }

    #[test]
    fn embedded_three_block_vector() {
        let builder =
            PrefixKeyBuilder::new("v1-qwen3-0.6b-bfloat16-32-l28-h8-d128-3f9a1c02", 4).unwrap();
        let tokens = [
            1, 2, 255, 256, 257, 65535, 65536, 16909060, 0, 4294967295, 42, 7,
        ];
        assert_eq!(
            builder.block_hashes(&tokens),
            vec![
                "344020985f2de12b1fad407250c202c359f860e45196c8fd5a730bab073791ca".to_string(),
                "cf7fc4ce5e4b6a5c21a1e6b70b2259bb9927cede5e315e3cf79636f881043408".to_string(),
                "27e869add6583f661c64133e65ef4da7b4ee7ccc5b40a8789a7ec6bf93aac51b".to_string(),
            ]
        );
    }

    #[test]
    fn tokens_are_little_endian_uint32() {
        let scope = "scope";
        let builder = PrefixKeyBuilder::new(scope, 2).unwrap();
        let hashes = builder.block_hashes(&[0x0102_0304, 0xffff_ffff]);

        let mut expected = Sha256::new();
        expected.update(scope.as_bytes());
        expected.update([SCOPE_SEPARATOR]);
        expected.update([0x04, 0x03, 0x02, 0x01]);
        expected.update([0xff, 0xff, 0xff, 0xff]);
        assert_eq!(hashes, vec![hex::encode(expected.finalize())]);
    }

    #[test]
    fn chaining_uses_raw_digests_of_the_previous_block() {
        let builder = PrefixKeyBuilder::new("scope", 2).unwrap();
        let tokens = [1u32, 2, 3, 4];
        let hashes = builder.block_hashes(&tokens);

        let mut first = Sha256::new();
        first.update(b"scope");
        first.update([SCOPE_SEPARATOR]);
        first.update(1u32.to_le_bytes());
        first.update(2u32.to_le_bytes());
        let first_digest: [u8; 32] = first.finalize().into();

        let mut second = Sha256::new();
        second.update(first_digest);
        second.update(3u32.to_le_bytes());
        second.update(4u32.to_le_bytes());

        assert_eq!(
            hashes,
            vec![hex::encode(first_digest), hex::encode(second.finalize())]
        );
    }

    #[test]
    fn partial_blocks_are_ignored() {
        let builder = PrefixKeyBuilder::new("scope", 4).unwrap();
        assert_eq!(builder.block_hashes(&[1, 2, 3]).len(), 0);
        assert_eq!(builder.block_hashes(&[1, 2, 3, 4, 5, 6, 7, 8, 9]).len(), 2);
        assert_eq!(builder.block_hashes(&[]).len(), 0);
    }

    #[test]
    fn keys_use_the_documented_namespaces() {
        let fixture = fixture();
        let keys = &fixture.keys;
        let builder = PrefixKeyBuilder::new(keys.scope.clone(), keys.block_size).unwrap();
        assert_eq!(builder.kv_key(&keys.hash), keys.kv_key);
        assert_eq!(builder.state_key(&keys.hash), keys.state_key);
        assert!(keys.kv_key.starts_with("nano:kv:v1:"));
        assert!(keys.state_key.starts_with("nano:state:v1:"));

        let builder = PrefixKeyBuilder::new("tenant-a", 8).unwrap();
        assert_eq!(builder.kv_key("deadbeef"), "nano:kv:v1:tenant-a:deadbeef");
        assert_eq!(
            builder.state_key("deadbeef"),
            "nano:state:v1:tenant-a:deadbeef"
        );
    }

    #[test]
    fn invalid_configuration_is_rejected() {
        assert_eq!(
            PrefixKeyBuilder::new("", 4).unwrap_err(),
            KeyError::EmptyScope
        );
        assert_eq!(
            PrefixKeyBuilder::new("scope", 0).unwrap_err(),
            KeyError::ZeroBlockSize
        );
        // The free function degrades to "no blocks" instead of panicking.
        assert!(block_hashes("", 4, &[1, 2, 3, 4]).is_empty());
        assert!(block_hashes("scope", 0, &[1, 2, 3, 4]).is_empty());
    }

    #[test]
    fn free_function_matches_builder() {
        let tokens = [9u32, 8, 7, 6, 5];
        assert_eq!(
            block_hashes("scope", 2, &tokens),
            PrefixKeyBuilder::new("scope", 2)
                .unwrap()
                .block_hashes(&tokens)
        );
    }
}
