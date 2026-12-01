//! Worker selection policies.
//!
//! All three policies operate on the candidates handed in by
//! [`crate::registry::WorkerRegistry`]; unhealthy and breaker-open workers are
//! already filtered out, so selection only has to break ties.
//!
//! | policy | order |
//! | --- | --- |
//! | `round_robin` | registration order, rotating cursor |
//! | `least_loaded` | `inflight` ascending, rotating cursor on ties |
//! | `prefix_aware` | `prompt_tokens - hit_tokens` ascending, then `inflight`, then rotating cursor |
//!
//! The cursor is per role so prefill and decode decisions in P/D mode do not
//! interfere with each other.

use std::sync::atomic::{AtomicUsize, Ordering};

use thiserror::Error;

use crate::config::Policy;

/// One selectable worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Candidate {
    pub index: usize,
    pub inflight: usize,
    pub healthy: bool,
    pub available: bool,
    /// Prefix tokens this worker can reuse for the current prompt.
    pub hit_tokens: usize,
}

impl Candidate {
    pub fn is_eligible(&self) -> bool {
        self.healthy && self.available
    }

    /// Prefill work left after reusing the prefix.
    pub fn remaining_prefill(&self, prompt_tokens: usize) -> usize {
        prompt_tokens.saturating_sub(self.hit_tokens)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SelectionError {
    #[error("no healthy worker is available")]
    NoCandidate,
}

/// Select a worker index.
///
/// `cursor` is advanced by one on every successful selection. Candidates are
/// ordered by `index`, so the same candidate set and cursor always produce the
/// same choice.
pub fn select(
    policy: Policy,
    candidates: &[Candidate],
    prompt_tokens: usize,
    cursor: &AtomicUsize,
) -> Result<usize, SelectionError> {
    let mut eligible: Vec<&Candidate> = candidates
        .iter()
        .filter(|candidate| candidate.is_eligible())
        .collect();
    if eligible.is_empty() {
        return Err(SelectionError::NoCandidate);
    }
    eligible.sort_by_key(|candidate| candidate.index);

    let chosen = match policy {
        Policy::RoundRobin => {
            let offset = cursor.fetch_add(1, Ordering::Relaxed) % eligible.len();
            eligible[offset].index
        }
        Policy::LeastLoaded => {
            let min = eligible
                .iter()
                .map(|candidate| candidate.inflight)
                .min()
                .unwrap_or(0);
            rotate_among(
                &eligible
                    .into_iter()
                    .filter(|candidate| candidate.inflight == min)
                    .collect::<Vec<_>>(),
                cursor,
            )
        }
        Policy::PrefixAware => {
            // Compare (remaining prefill, inflight) lexicographically.
            let min = eligible
                .iter()
                .map(|candidate| {
                    (
                        candidate.remaining_prefill(prompt_tokens),
                        candidate.inflight,
                    )
                })
                .min()
                .expect("eligible is non-empty");
            rotate_among(
                &eligible
                    .into_iter()
                    .filter(|candidate| {
                        (
                            candidate.remaining_prefill(prompt_tokens),
                            candidate.inflight,
                        ) == min
                    })
                    .collect::<Vec<_>>(),
                cursor,
            )
        }
    };
    Ok(chosen)
}

fn rotate_among(candidates: &[&Candidate], cursor: &AtomicUsize) -> usize {
    debug_assert!(!candidates.is_empty());
    let offset = cursor.fetch_add(1, Ordering::Relaxed) % candidates.len();
    candidates[offset].index
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(index: usize, inflight: usize, hit_tokens: usize) -> Candidate {
        Candidate {
            index,
            inflight,
            healthy: true,
            available: true,
            hit_tokens,
        }
    }

    #[test]
    fn round_robin_cycles_through_every_worker() {
        let cursor = AtomicUsize::new(0);
        let candidates = vec![candidate(0, 0, 0), candidate(1, 0, 0), candidate(2, 0, 0)];
        let picks: Vec<usize> = (0..5)
            .map(|_| select(Policy::RoundRobin, &candidates, 10, &cursor).unwrap())
            .collect();
        assert_eq!(picks, vec![0, 1, 2, 0, 1]);
    }

    #[test]
    fn least_loaded_picks_the_lowest_inflight() {
        let cursor = AtomicUsize::new(0);
        let candidates = vec![candidate(0, 3, 0), candidate(1, 0, 0), candidate(2, 1, 0)];
        assert_eq!(
            select(Policy::LeastLoaded, &candidates, 10, &cursor).unwrap(),
            1
        );
    }

    #[test]
    fn least_loaded_rotates_on_ties() {
        let cursor = AtomicUsize::new(0);
        let candidates = vec![candidate(0, 0, 0), candidate(1, 0, 0), candidate(2, 0, 0)];
        let picks: Vec<usize> = (0..3)
            .map(|_| select(Policy::LeastLoaded, &candidates, 10, &cursor).unwrap())
            .collect();
        assert_eq!(picks, vec![0, 1, 2]);
    }

    #[test]
    fn prefix_aware_prefers_the_lower_remaining_prefill() {
        let cursor = AtomicUsize::new(0);
        // 100 prompt tokens; worker 0 reuses 0, worker 1 reuses 64.
        let candidates = vec![candidate(0, 0, 0), candidate(1, 5, 64)];
        assert_eq!(
            select(Policy::PrefixAware, &candidates, 100, &cursor).unwrap(),
            1
        );
    }

    #[test]
    fn prefix_aware_breaks_remaining_ties_by_inflight() {
        let cursor = AtomicUsize::new(0);
        let candidates = vec![
            candidate(0, 7, 32),
            candidate(1, 1, 32),
            candidate(2, 3, 32),
        ];
        assert_eq!(
            select(Policy::PrefixAware, &candidates, 100, &cursor).unwrap(),
            1
        );
    }

    #[test]
    fn prefix_aware_rotates_on_full_ties() {
        let cursor = AtomicUsize::new(0);
        let candidates = vec![candidate(0, 0, 64), candidate(1, 0, 64)];
        let picks: Vec<usize> = (0..4)
            .map(|_| select(Policy::PrefixAware, &candidates, 100, &cursor).unwrap())
            .collect();
        assert_eq!(picks, vec![0, 1, 0, 1]);
    }

    #[test]
    fn failed_and_unavailable_workers_are_excluded() {
        let cursor = AtomicUsize::new(0);
        let mut failing = candidate(0, 0, 100);
        failing.healthy = false;
        let mut open = candidate(1, 0, 100);
        open.available = false;
        let candidates = vec![failing, open, candidate(2, 9, 0)];
        for policy in [Policy::RoundRobin, Policy::LeastLoaded, Policy::PrefixAware] {
            assert_eq!(select(policy, &candidates, 100, &cursor).unwrap(), 2);
        }
    }

    #[test]
    fn no_eligible_worker_is_an_error() {
        let cursor = AtomicUsize::new(0);
        let mut unhealthy = candidate(0, 0, 0);
        unhealthy.healthy = false;
        assert_eq!(
            select(Policy::RoundRobin, &[unhealthy], 10, &cursor).unwrap_err(),
            SelectionError::NoCandidate
        );
        assert_eq!(
            select(Policy::RoundRobin, &[], 10, &cursor).unwrap_err(),
            SelectionError::NoCandidate
        );
    }

    #[test]
    fn cursor_is_not_advanced_when_selection_fails() {
        let cursor = AtomicUsize::new(0);
        assert!(select(Policy::RoundRobin, &[], 10, &cursor).is_err());
        assert_eq!(cursor.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn hit_tokens_longer_than_the_prompt_saturate() {
        let cursor = AtomicUsize::new(0);
        let candidates = vec![candidate(0, 0, 999)];
        assert_eq!(
            select(Policy::PrefixAware, &candidates, 10, &cursor).unwrap(),
            0
        );
        assert_eq!(candidates[0].remaining_prefill(10), 0);
    }
}
