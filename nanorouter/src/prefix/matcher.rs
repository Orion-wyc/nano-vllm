//! Prefix match planning over batched Mooncake existence queries.
//!
//! The matcher mirrors `nanovllm.serving.prefix_cache.find_prefix` with the
//! extra rules the router needs:
//!
//! - only complete blocks up to `lookahead_tokens` are candidates;
//! - KV keys must exist contiguously from block 0;
//! - when the layout carries recurrent state, every block boundary must also
//!   have a state snapshot, otherwise the match stops at the previous
//!   boundary;
//! - a failed batch is treated as a miss, but hits confirmed by earlier
//!   batches are kept.
//!
//! `H` (hit tokens) is the final usable prefix length and `S` (resume
//! position) is `max(0, H - block_size)`: the last matched block is
//! recomputed by the worker, so it must not be reported as reusable.

use std::error::Error;

use serde::Serialize;
use thiserror::Error as ThisError;

use super::keys::PrefixKeyBuilder;
use super::mooncake::MooncakeKeyStore;

/// Error type exposed by [`KeyExists`].
pub type KeyExistsError = Box<dyn Error + Send + Sync>;

/// Source of existence facts for derived prefix keys.
///
/// [`MooncakeKeyStore`] implements this trait; tests use in-memory maps.
pub trait KeyExists {
    /// Report, in order, whether each key exists.
    ///
    /// A returned `Err` covers the whole batch: callers must treat the batch
    /// as unconfirmed while keeping any prefix confirmed by earlier batches.
    fn batch_is_exist(&self, keys: &[String]) -> Result<Vec<bool>, KeyExistsError>;
}

impl KeyExists for MooncakeKeyStore {
    fn batch_is_exist(&self, keys: &[String]) -> Result<Vec<bool>, KeyExistsError> {
        MooncakeKeyStore::batch_is_exist(self, keys)
            .map_err(|error| -> KeyExistsError { Box::new(error) })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ThisError)]
pub enum MatcherError {
    #[error("batch_size must be positive")]
    ZeroBatchSize,
}

/// Why a plan ended where it did. Serialised as `snake_case`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchReason {
    /// The prompt has no complete block after the lookahead reserve.
    NoCandidate,
    /// No block could be confirmed, because it was missing or the query failed.
    MissingOrUnconfirmed,
    /// Every candidate block was matched.
    Hit,
    /// A prefix was matched, but not all candidate blocks.
    PartialHit,
}

impl MatchReason {
    pub fn as_str(self) -> &'static str {
        match self {
            MatchReason::NoCandidate => "no_candidate",
            MatchReason::MissingOrUnconfirmed => "missing_or_unconfirmed",
            MatchReason::Hit => "hit",
            MatchReason::PartialHit => "partial_hit",
        }
    }
}

/// Result of matching one prompt against the pool.
///
/// `block_hashes` covers exactly the `matched_blocks` blocks that the worker
/// may reuse, so it can be forwarded as-is in `prefix_match`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PrefixPlan {
    pub prompt_tokens: usize,
    pub hit_tokens: usize,
    pub resume_position: usize,
    pub candidate_tokens: usize,
    pub matched_blocks: usize,
    pub reason: MatchReason,
    pub block_hashes: Vec<String>,
    pub state_key: Option<String>,
}

impl PrefixPlan {
    /// A plan that reuses nothing. Used for early returns and by callers that
    /// skip prefix matching entirely.
    pub fn empty(prompt_tokens: usize, reason: MatchReason) -> Self {
        PrefixPlan {
            prompt_tokens,
            hit_tokens: 0,
            resume_position: 0,
            candidate_tokens: 0,
            matched_blocks: 0,
            reason,
            block_hashes: Vec::new(),
            state_key: None,
        }
    }
}

/// Prefix matcher bound to one scope and block layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixMatcher {
    builder: PrefixKeyBuilder,
    has_state: bool,
    lookahead_tokens: usize,
    batch_size: usize,
}

impl PrefixMatcher {
    /// `lookahead_tokens` is the trailing reserve reported by the worker;
    /// `batch_size` caps how many keys go into one `batch_is_exist` call.
    pub fn new(
        builder: PrefixKeyBuilder,
        has_state: bool,
        lookahead_tokens: usize,
        batch_size: usize,
    ) -> Result<Self, MatcherError> {
        if batch_size == 0 {
            return Err(MatcherError::ZeroBatchSize);
        }
        Ok(PrefixMatcher {
            builder,
            has_state,
            lookahead_tokens,
            batch_size,
        })
    }

    pub fn builder(&self) -> &PrefixKeyBuilder {
        &self.builder
    }

    pub fn has_state(&self) -> bool {
        self.has_state
    }

    pub fn lookahead_tokens(&self) -> usize {
        self.lookahead_tokens
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Derive the longest reusable prefix for `token_ids`.
    ///
    /// Never fails: query errors degrade to unconfirmed blocks, matching the
    /// design rule that a broken query must not fail the request.
    pub fn match_tokens(&self, token_ids: &[u32], exists: &dyn KeyExists) -> PrefixPlan {
        let block_size = self.builder.block_size();
        let candidate_blocks = if token_ids.len() > self.lookahead_tokens {
            (token_ids.len() - self.lookahead_tokens) / block_size
        } else {
            0
        };

        if candidate_blocks == 0 {
            return PrefixPlan::empty(token_ids.len(), MatchReason::NoCandidate);
        }

        let candidate_tokens = candidate_blocks * block_size;
        let hashes = self.builder.block_hashes(&token_ids[..candidate_tokens]);
        debug_assert_eq!(hashes.len(), candidate_blocks);

        let kv_keys = build_keys(&self.builder, &hashes, KeyKind::Kv);
        let kv_blocks = contiguous_hits(&kv_keys, self.batch_size, exists);

        let matched_blocks = if self.has_state && kv_blocks > 0 {
            let state_keys = build_keys(&self.builder, &hashes[..kv_blocks], KeyKind::State);
            contiguous_hits(&state_keys, self.batch_size, exists)
        } else {
            kv_blocks
        };

        let hit_tokens = matched_blocks * block_size;
        let reason = if matched_blocks == 0 {
            MatchReason::MissingOrUnconfirmed
        } else if matched_blocks == candidate_blocks {
            MatchReason::Hit
        } else {
            MatchReason::PartialHit
        };

        PrefixPlan {
            prompt_tokens: token_ids.len(),
            hit_tokens,
            resume_position: hit_tokens.saturating_sub(block_size),
            candidate_tokens,
            matched_blocks,
            reason,
            block_hashes: hashes[..matched_blocks].to_vec(),
            state_key: if self.has_state && matched_blocks > 0 {
                Some(self.builder.state_key(&hashes[matched_blocks - 1]))
            } else {
                None
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum KeyKind {
    Kv,
    State,
}

/// Build `kv_key`/`state_key` strings for `hashes`.
fn build_keys(builder: &PrefixKeyBuilder, hashes: &[String], kind: KeyKind) -> Vec<String> {
    hashes
        .iter()
        .map(|hash| match kind {
            KeyKind::Kv => builder.kv_key(hash),
            KeyKind::State => builder.state_key(hash),
        })
        .collect()
}

/// Number of leading keys that exist, querying in `batch_size` chunks.
///
/// Stops at the first missing key or the first failed/short batch and keeps
/// the hits confirmed so far.
fn contiguous_hits(keys: &[String], batch_size: usize, exists: &dyn KeyExists) -> usize {
    let mut matched = 0;
    for batch in keys.chunks(batch_size) {
        match exists.batch_is_exist(batch) {
            Ok(flags) => {
                if flags.len() != batch.len() {
                    break;
                }
                match flags.iter().position(|hit| !hit) {
                    Some(offset) => return matched + offset,
                    None => matched += batch.len(),
                }
            }
            Err(_) => break,
        }
    }
    matched
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::HashSet;

    use super::*;

    struct FakeExists {
        present: HashSet<String>,
        calls: RefCell<Vec<Vec<String>>>,
        failing_calls: HashSet<usize>,
    }

    impl FakeExists {
        fn new(present: HashSet<String>) -> Self {
            FakeExists {
                present,
                calls: RefCell::new(Vec::new()),
                failing_calls: HashSet::new(),
            }
        }

        fn failing(present: HashSet<String>, failing_calls: &[usize]) -> Self {
            FakeExists {
                present,
                calls: RefCell::new(Vec::new()),
                failing_calls: failing_calls.iter().copied().collect(),
            }
        }

        fn call_sizes(&self) -> Vec<usize> {
            self.calls.borrow().iter().map(Vec::len).collect()
        }

        fn call_count(&self) -> usize {
            self.calls.borrow().len()
        }
    }

    impl KeyExists for FakeExists {
        fn batch_is_exist(&self, keys: &[String]) -> Result<Vec<bool>, KeyExistsError> {
            let call_index = self.calls.borrow().len();
            self.calls.borrow_mut().push(keys.to_vec());
            if self.failing_calls.contains(&call_index) {
                return Err(Box::new(std::io::Error::other("injected query failure")));
            }
            Ok(keys.iter().map(|key| self.present.contains(key)).collect())
        }
    }

    fn builder() -> PrefixKeyBuilder {
        PrefixKeyBuilder::new("scope-test", 4).unwrap()
    }

    fn tokens(count: usize) -> Vec<u32> {
        (0..count as u32).map(|value| value * 7 + 1).collect()
    }

    /// Presence set with `kv_blocks` KV keys and `state_blocks` state keys.
    fn present_keys(
        builder: &PrefixKeyBuilder,
        tokens: &[u32],
        kv_blocks: usize,
        state_blocks: usize,
    ) -> HashSet<String> {
        let hashes = builder.block_hashes(tokens);
        let mut keys = HashSet::new();
        for hash in hashes.iter().take(kv_blocks) {
            keys.insert(builder.kv_key(hash));
        }
        for hash in hashes.iter().take(state_blocks) {
            keys.insert(builder.state_key(hash));
        }
        keys
    }

    #[allow(clippy::too_many_arguments)]
    fn expected_plan(
        builder: &PrefixKeyBuilder,
        tokens: &[u32],
        candidate_blocks: usize,
        matched_blocks: usize,
        reason: MatchReason,
        has_state: bool,
    ) -> PrefixPlan {
        let block_size = builder.block_size();
        let hashes = builder.block_hashes(&tokens[..candidate_blocks * block_size]);
        let hit_tokens = matched_blocks * block_size;
        PrefixPlan {
            prompt_tokens: tokens.len(),
            hit_tokens,
            resume_position: hit_tokens.saturating_sub(block_size),
            candidate_tokens: candidate_blocks * block_size,
            matched_blocks,
            reason,
            block_hashes: hashes[..matched_blocks].to_vec(),
            state_key: if has_state && matched_blocks > 0 {
                Some(builder.state_key(&hashes[matched_blocks - 1]))
            } else {
                None
            },
        }
    }

    fn matcher(has_state: bool, lookahead: usize, batch_size: usize) -> PrefixMatcher {
        PrefixMatcher::new(builder(), has_state, lookahead, batch_size).unwrap()
    }

    #[test]
    fn full_hit_reports_every_candidate_block() {
        let builder = builder();
        let tokens = tokens(12);
        let exists = FakeExists::new(present_keys(&builder, &tokens, 3, 3));

        let plan = matcher(true, 0, 8).match_tokens(&tokens, &exists);

        assert_eq!(
            plan,
            expected_plan(&builder, &tokens, 3, 3, MatchReason::Hit, true)
        );
        assert_eq!(plan.hit_tokens, 12);
        assert_eq!(plan.resume_position, 8);
        assert!(plan
            .state_key
            .as_deref()
            .is_some_and(|key| key.starts_with("nano:state:v1:scope-test:")));
    }

    #[test]
    fn partial_hit_stops_at_the_first_missing_block() {
        let builder = builder();
        let tokens = tokens(12);
        let exists = FakeExists::new(present_keys(&builder, &tokens, 1, 1));

        let plan = matcher(true, 0, 8).match_tokens(&tokens, &exists);

        assert_eq!(
            plan,
            expected_plan(&builder, &tokens, 3, 1, MatchReason::PartialHit, true)
        );
        assert_eq!(plan.hit_tokens, 4);
        assert_eq!(plan.resume_position, 0);
    }

    #[test]
    fn state_missing_falls_back_to_the_last_confirmed_boundary() {
        let builder = builder();
        let tokens = tokens(12);
        // All three KV blocks exist, but only the first two boundaries have
        // state; the match must stop at block 2.
        let exists = FakeExists::new(present_keys(&builder, &tokens, 3, 2));

        let plan = matcher(true, 0, 8).match_tokens(&tokens, &exists);

        assert_eq!(
            plan,
            expected_plan(&builder, &tokens, 3, 2, MatchReason::PartialHit, true)
        );
        assert_eq!(plan.hit_tokens, 8);
        assert_eq!(plan.resume_position, 4);
    }

    #[test]
    fn missing_state_at_block_zero_yields_no_hit() {
        let builder = builder();
        let tokens = tokens(12);
        let hashes = builder.block_hashes(&tokens);
        let mut keys = present_keys(&builder, &tokens, 3, 0);
        // State exists from block 1 onwards, which is useless without block 0.
        for hash in hashes.iter().skip(1) {
            keys.insert(builder.state_key(hash));
        }
        let exists = FakeExists::new(keys);

        let plan = matcher(true, 0, 8).match_tokens(&tokens, &exists);

        assert_eq!(
            plan,
            expected_plan(
                &builder,
                &tokens,
                3,
                0,
                MatchReason::MissingOrUnconfirmed,
                true
            )
        );
        assert_eq!(plan.state_key, None);
        assert!(plan.block_hashes.is_empty());
    }

    #[test]
    fn short_prompts_and_lookahead_have_no_candidates() {
        let exists = FakeExists::new(HashSet::new());

        // Fewer tokens than one block.
        let short = tokens(3);
        let plan = matcher(true, 0, 8).match_tokens(&short, &exists);
        assert_eq!(
            plan,
            PrefixPlan::empty(3, MatchReason::NoCandidate),
            "short prompt must produce an empty no_candidate plan"
        );

        // One full block, but the lookahead reserve swallows it.
        let lookahead = tokens(4);
        let plan = matcher(true, 4, 8).match_tokens(&lookahead, &exists);
        assert_eq!(plan.reason, MatchReason::NoCandidate);
        assert_eq!(plan.candidate_tokens, 0);

        assert_eq!(exists.call_count(), 0, "no candidate means no query");
    }

    #[test]
    fn query_error_on_the_first_chunk_is_a_miss() {
        let builder = builder();
        let tokens = tokens(12);
        let present = present_keys(&builder, &tokens, 3, 3);
        let exists = FakeExists::failing(present, &[0]);

        let plan = matcher(true, 0, 2).match_tokens(&tokens, &exists);

        assert_eq!(
            plan,
            expected_plan(
                &builder,
                &tokens,
                3,
                0,
                MatchReason::MissingOrUnconfirmed,
                true
            )
        );
        assert_eq!(
            exists.call_count(),
            1,
            "state is not queried after a KV miss"
        );
        assert_eq!(exists.call_sizes(), vec![2]);
    }

    #[test]
    fn query_error_on_a_later_chunk_keeps_the_confirmed_prefix() {
        let builder = builder();
        let tokens = tokens(16);
        let present = present_keys(&builder, &tokens, 4, 4);
        let exists = FakeExists::failing(present, &[1]);

        let plan = matcher(false, 0, 2).match_tokens(&tokens, &exists);

        assert_eq!(
            plan,
            expected_plan(&builder, &tokens, 4, 2, MatchReason::PartialHit, false)
        );
        assert_eq!(exists.call_count(), 2, "later chunks are not queried");
    }

    #[test]
    fn state_query_error_keeps_nothing_without_a_confirmed_boundary() {
        let builder = builder();
        let tokens = tokens(12);
        let present = present_keys(&builder, &tokens, 3, 3);
        // First KV batch succeeds; the state batch fails.
        let exists = FakeExists::failing(present, &[1]);

        let plan = matcher(true, 0, 4).match_tokens(&tokens, &exists);

        assert_eq!(plan.matched_blocks, 0);
        assert_eq!(plan.reason, MatchReason::MissingOrUnconfirmed);
        assert_eq!(plan.state_key, None);
    }

    #[test]
    fn queries_are_split_by_batch_size() {
        let builder = builder();
        let tokens = tokens(20);
        let exists = FakeExists::new(present_keys(&builder, &tokens, 5, 5));

        let plan = matcher(true, 0, 2).match_tokens(&tokens, &exists);

        assert_eq!(
            plan,
            expected_plan(&builder, &tokens, 5, 5, MatchReason::Hit, true)
        );
        // Three KV chunks followed by three state chunks.
        assert_eq!(exists.call_sizes(), vec![2, 2, 1, 2, 2, 1]);
    }

    #[test]
    fn lookahead_trims_candidates_even_when_more_blocks_exist() {
        let builder = builder();
        let tokens = tokens(12);
        // Every block exists, but the trailing reserve leaves two candidates.
        let exists = FakeExists::new(present_keys(&builder, &tokens, 3, 3));

        let plan = matcher(true, 2, 8).match_tokens(&tokens, &exists);

        assert_eq!(
            plan,
            expected_plan(&builder, &tokens, 2, 2, MatchReason::Hit, true)
        );
        assert_eq!(plan.candidate_tokens, 8);
        assert_eq!(plan.hit_tokens, 8);
    }

    #[test]
    fn layouts_without_state_only_query_kv_keys() {
        let builder = builder();
        let tokens = tokens(12);
        let exists = FakeExists::new(present_keys(&builder, &tokens, 3, 0));

        let plan = matcher(false, 0, 8).match_tokens(&tokens, &exists);

        assert_eq!(
            plan,
            expected_plan(&builder, &tokens, 3, 3, MatchReason::Hit, false)
        );
        assert_eq!(plan.state_key, None);
        assert_eq!(exists.call_count(), 1);
    }

    #[test]
    fn zero_batch_size_is_rejected() {
        assert_eq!(
            PrefixMatcher::new(builder(), true, 0, 0).unwrap_err(),
            MatcherError::ZeroBatchSize
        );
    }

    #[test]
    fn reason_strings_match_the_json_contract() {
        assert_eq!(MatchReason::NoCandidate.as_str(), "no_candidate");
        assert_eq!(
            MatchReason::MissingOrUnconfirmed.as_str(),
            "missing_or_unconfirmed"
        );
        assert_eq!(MatchReason::Hit.as_str(), "hit");
        assert_eq!(MatchReason::PartialHit.as_str(), "partial_hit");

        let plan = PrefixPlan::empty(0, MatchReason::NoCandidate);
        let json = serde_json::to_value(&plan).unwrap();
        assert_eq!(json["reason"], "no_candidate");
        assert_eq!(json["state_key"], serde_json::Value::Null);
        assert_eq!(json["block_hashes"], serde_json::json!([]));
    }
}
