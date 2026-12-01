//! Worker registry: specs, inflight counters, health and circuit breakers.
//!
//! The registry is immutable after construction: worker specs come from
//! `NANO_ROUTER_WORKERS` and never change at run time. Health, layout info,
//! inflight counts and breaker state are mutated atomically.

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use serde::Serialize;

use crate::breaker::{BreakerConfig, BreakerPermit, BreakerState, CircuitBreaker};
use crate::config::{Policy, RouterConfig, WorkerRole, WorkerSpec};
use crate::internal::InternalInfo;
use crate::selection::{self, Candidate, SelectionError};

/// Health of one worker as seen by the router.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HealthState {
    /// No probe has run yet.
    Unknown,
    Healthy,
    Unhealthy,
}

impl HealthState {
    pub fn as_str(self) -> &'static str {
        match self {
            HealthState::Unknown => "unknown",
            HealthState::Healthy => "healthy",
            HealthState::Unhealthy => "unhealthy",
        }
    }
}

impl std::fmt::Display for HealthState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone)]
struct WorkerHealth {
    state: HealthState,
    info: Option<InternalInfo>,
    last_error: Option<String>,
    checked_at: Option<std::time::Instant>,
}

impl Default for WorkerHealth {
    fn default() -> Self {
        WorkerHealth {
            state: HealthState::Unknown,
            info: None,
            last_error: None,
            checked_at: None,
        }
    }
}

/// Shared handle to one worker.
pub struct WorkerEntry {
    index: usize,
    spec: WorkerSpec,
    inflight: AtomicUsize,
    health: Mutex<WorkerHealth>,
    breaker: CircuitBreaker,
}

impl std::fmt::Debug for WorkerEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerEntry")
            .field("index", &self.index)
            .field("spec", &self.spec)
            .field("inflight", &self.inflight())
            .field("health", &self.health_state())
            .field("breaker", &self.breaker_state())
            .finish()
    }
}

impl WorkerEntry {
    fn lock(&self) -> MutexGuard<'_, WorkerHealth> {
        self.health
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn index(&self) -> usize {
        self.index
    }

    pub fn spec(&self) -> &WorkerSpec {
        &self.spec
    }

    pub fn url(&self) -> &str {
        &self.spec.url
    }

    pub fn role(&self) -> WorkerRole {
        self.spec.role
    }

    pub fn inflight(&self) -> usize {
        self.inflight.load(Ordering::Relaxed)
    }

    pub fn health_state(&self) -> HealthState {
        self.lock().state
    }

    pub fn info(&self) -> Option<InternalInfo> {
        self.lock().info.clone()
    }

    pub fn last_error(&self) -> Option<String> {
        self.lock().last_error.clone()
    }

    pub fn breaker(&self) -> &CircuitBreaker {
        &self.breaker
    }

    pub fn breaker_state(&self) -> BreakerState {
        self.breaker.state()
    }

    pub fn is_healthy(&self) -> bool {
        self.health_state() == HealthState::Healthy
    }

    /// Healthy and breaker not open.
    pub fn is_available(&self) -> bool {
        self.is_healthy() && self.breaker.available()
    }
}

/// RAII inflight counter plus breaker admission ticket.
///
/// Dropping the guard without calling [`InflightGuard::success`] or
/// [`InflightGuard::failure`] decrements `inflight` and releases a half-open
/// probe slot without recording an outcome (client cancellation).
pub struct InflightGuard {
    entry: Arc<WorkerEntry>,
    permit: Option<BreakerPermit>,
}

impl InflightGuard {
    pub fn index(&self) -> usize {
        self.entry.index
    }

    pub fn url(&self) -> &str {
        self.entry.url()
    }

    pub fn role(&self) -> WorkerRole {
        self.entry.role()
    }

    pub fn entry(&self) -> &Arc<WorkerEntry> {
        &self.entry
    }

    /// The worker answered successfully (including a 4xx that the router will
    /// surface to the client).
    pub fn success(mut self) {
        if let Some(permit) = self.permit.take() {
            permit.success();
        }
    }

    /// A counted failure: connect error, 5xx or timeout.
    pub fn failure(mut self) {
        if let Some(permit) = self.permit.take() {
            permit.failure();
        }
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.entry.inflight.fetch_sub(1, Ordering::Relaxed);
    }
}

/// KV layout that every worker of one role must agree on.
///
/// The first successful probe for a role establishes the baseline; any later
/// mismatch means the worker layout drifted and the worker is quarantined
/// until it is restarted with the expected layout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WorkerLayout {
    pub scope: String,
    pub block_size: usize,
    pub has_state: bool,
    pub fingerprint: String,
}

impl WorkerLayout {
    pub fn from_info(info: &InternalInfo) -> Self {
        WorkerLayout {
            scope: info.kv_scope.clone(),
            block_size: info.kv_block_size,
            has_state: info.kv_has_state,
            fingerprint: info.kv_fingerprint.clone(),
        }
    }
}

/// Serializable registry view for `/health`.
#[derive(Debug, Clone, Serialize)]
pub struct WorkerSnapshot {
    pub index: usize,
    pub role: String,
    pub url: String,
    pub inflight: usize,
    pub health: String,
    pub breaker: String,
    pub consecutive_failures: usize,
    pub model: Option<String>,
    pub last_error: Option<String>,
    pub checked_ms_ago: Option<u64>,
}

/// All workers plus per-role round-robin cursors.
pub struct WorkerRegistry {
    workers: Vec<Arc<WorkerEntry>>,
    cursors: [AtomicUsize; 3],
    layouts: [Mutex<Option<WorkerLayout>>; 3],
}

impl std::fmt::Debug for WorkerRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerRegistry")
            .field("workers", &self.workers)
            .finish()
    }
}

impl WorkerRegistry {
    pub fn new(workers: Vec<WorkerSpec>, breaker: BreakerConfig) -> Self {
        let workers = workers
            .into_iter()
            .enumerate()
            .map(|(index, spec)| {
                Arc::new(WorkerEntry {
                    index,
                    spec,
                    inflight: AtomicUsize::new(0),
                    health: Mutex::new(WorkerHealth::default()),
                    breaker: CircuitBreaker::new(breaker),
                })
            })
            .collect();
        WorkerRegistry {
            workers,
            cursors: std::array::from_fn(|_| AtomicUsize::new(0)),
            layouts: std::array::from_fn(|_| Mutex::new(None)),
        }
    }

    pub fn from_config(config: &RouterConfig) -> Self {
        WorkerRegistry::new(
            config.workers.clone(),
            BreakerConfig::new(
                config.cb_failures,
                config.cb_cooldown,
                config.cb_halfopen_max,
            ),
        )
    }

    pub fn len(&self) -> usize {
        self.workers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    pub fn worker(&self, index: usize) -> Option<&Arc<WorkerEntry>> {
        self.workers.get(index)
    }

    pub fn specs(&self) -> Vec<(usize, WorkerSpec)> {
        self.workers
            .iter()
            .map(|worker| (worker.index, worker.spec.clone()))
            .collect()
    }

    pub fn url(&self, index: usize) -> Option<&str> {
        self.workers.get(index).map(|worker| worker.url())
    }

    /// Register an additional worker at run time. Kept for tests and future
    /// dynamic registration; the startup path builds the full list at once.
    pub fn register(&mut self, spec: WorkerSpec, breaker: BreakerConfig) -> usize {
        let index = self.workers.len();
        self.workers.push(Arc::new(WorkerEntry {
            index,
            spec,
            inflight: AtomicUsize::new(0),
            health: Mutex::new(WorkerHealth::default()),
            breaker: CircuitBreaker::new(breaker),
        }));
        index
    }

    fn cursor(&self, role: WorkerRole) -> &AtomicUsize {
        &self.cursors[role_slot(role)]
    }

    pub fn healthy_indices(&self, role: WorkerRole) -> Vec<usize> {
        self.workers
            .iter()
            .filter(|worker| worker.role() == role && worker.is_available())
            .map(|worker| worker.index)
            .collect()
    }

    /// Candidates for selection. `hit_tokens` is the shared prefix saving
    /// confirmed by the pool query.
    pub fn candidates(&self, role: WorkerRole, hit_tokens: usize) -> Vec<Candidate> {
        self.workers
            .iter()
            .filter(|worker| worker.role() == role)
            .map(|worker| Candidate {
                index: worker.index,
                inflight: worker.inflight(),
                healthy: worker.is_healthy(),
                available: worker.breaker.available(),
                hit_tokens,
            })
            .collect()
    }

    /// Select one worker for `role`, skipping `excluded`.
    pub fn select_worker(
        &self,
        policy: Policy,
        role: WorkerRole,
        prompt_tokens: usize,
        hit_tokens: usize,
        excluded: &HashSet<usize>,
    ) -> Result<usize, SelectionError> {
        let candidates: Vec<Candidate> = self
            .candidates(role, hit_tokens)
            .into_iter()
            .filter(|candidate| !excluded.contains(&candidate.index))
            .collect();
        selection::select(policy, &candidates, prompt_tokens, self.cursor(role))
    }

    /// Admit a request to `index`. Returns `None` when the worker is
    /// unhealthy, the breaker is open, or the half-open probe budget is full.
    pub fn try_acquire(&self, index: usize) -> Option<InflightGuard> {
        let entry = self.workers.get(index)?.clone();
        if !entry.is_healthy() {
            return None;
        }
        let permit = entry.breaker.try_acquire()?;
        entry.inflight.fetch_add(1, Ordering::Relaxed);
        Some(InflightGuard {
            entry,
            permit: Some(permit),
        })
    }

    /// Record a counted failure outside a guard (for example, a health probe).
    pub fn record_failure(&self, index: usize) {
        if let Some(worker) = self.workers.get(index) {
            worker.breaker.report_failure();
        }
    }

    /// Record a success outside a guard.
    pub fn record_success(&self, index: usize) {
        if let Some(worker) = self.workers.get(index) {
            worker.breaker.report_success();
        }
    }

    /// Apply a health probe result: update state, layout info and breaker.
    pub fn mark_probe(&self, index: usize, result: Result<InternalInfo, String>) {
        let Some(worker) = self.workers.get(index) else {
            return;
        };
        match result {
            Ok(info) => {
                worker.breaker.report_success();
                let mut health = worker.lock();
                health.checked_at = Some(std::time::Instant::now());
                health.state = HealthState::Healthy;
                health.info = Some(info);
                health.last_error = None;
            }
            Err(message) => {
                worker.breaker.report_failure();
                let mut health = worker.lock();
                health.checked_at = Some(std::time::Instant::now());
                health.state = HealthState::Unhealthy;
                health.last_error = Some(message);
            }
        }
    }

    /// Mark a worker unhealthy without changing its cached layout. Used when
    /// startup detects a layout conflict ("剔掉该 worker").
    pub fn quarantine(&self, index: usize, reason: impl Into<String>) {
        let Some(worker) = self.workers.get(index) else {
            return;
        };
        let mut health = worker.lock();
        health.state = HealthState::Unhealthy;
        health.last_error = Some(reason.into());
    }

    /// Compare a worker layout with the role baseline, establishing the
    /// baseline on first use. Returns the expected layout on a mismatch.
    pub fn observe_layout(
        &self,
        role: WorkerRole,
        layout: &WorkerLayout,
    ) -> Result<(), WorkerLayout> {
        let mut baseline = self.layouts[role_slot(role)]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match baseline.as_ref() {
            None => {
                *baseline = Some(layout.clone());
                Ok(())
            }
            Some(expected) if expected == layout => Ok(()),
            Some(expected) => Err(expected.clone()),
        }
    }

    /// Baseline layout established for `role`.
    pub fn layout_baseline(&self, role: WorkerRole) -> Option<WorkerLayout> {
        self.layouts[role_slot(role)]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Layout of a healthy worker for `role`, used to build the prefix matcher.
    pub fn representative_info(&self, role: WorkerRole) -> Option<InternalInfo> {
        self.workers
            .iter()
            .filter(|worker| worker.role() == role && worker.is_healthy())
            .find_map(|worker| worker.info())
    }

    pub fn snapshot(&self) -> Vec<WorkerSnapshot> {
        self.workers
            .iter()
            .map(|worker| {
                let health = worker.lock();
                let info = health.info.clone();
                WorkerSnapshot {
                    index: worker.index,
                    role: worker.role().as_str().to_string(),
                    url: worker.url().to_string(),
                    inflight: worker.inflight(),
                    health: health.state.as_str().to_string(),
                    breaker: worker.breaker_state().as_str().to_string(),
                    consecutive_failures: worker.breaker.snapshot().consecutive_failures,
                    model: info.as_ref().map(|info| info.model.clone()),
                    last_error: health.last_error.clone(),
                    checked_ms_ago: health
                        .checked_at
                        .map(|at| at.elapsed().as_millis().min(u64::MAX as u128) as u64),
                }
            })
            .collect()
    }

    /// Count of healthy workers, optionally limited to one role.
    pub fn healthy_count(&self, role: Option<WorkerRole>) -> usize {
        self.workers
            .iter()
            .filter(|worker| role.is_none_or(|role| worker.role() == role))
            .filter(|worker| worker.is_healthy())
            .count()
    }
}

fn role_slot(role: WorkerRole) -> usize {
    match role {
        WorkerRole::Regular => 0,
        WorkerRole::Prefill => 1,
        WorkerRole::Decode => 2,
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn spec(role: WorkerRole, url: &str) -> WorkerSpec {
        WorkerSpec {
            role,
            url: url.to_string(),
        }
    }

    fn info(role: &str, scope: &str) -> InternalInfo {
        InternalInfo {
            status: "ok".into(),
            ready: true,
            role: role.into(),
            model: "m".into(),
            max_model_len: Some(4096),
            kv_scope: scope.into(),
            kv_block_size: 16,
            kv_has_state: false,
            kv_fingerprint: "fp".into(),
            kv_planes: 2,
            kv_plane_bytes: 32,
            kv_lookahead_tokens: 0,
            kv_capabilities: crate::internal::KvCapabilities {
                pool: true,
                transfer_engine: true,
            },
        }
    }

    fn registry() -> WorkerRegistry {
        WorkerRegistry::new(
            vec![
                spec(WorkerRole::Regular, "http://a:1"),
                spec(WorkerRole::Regular, "http://b:1"),
                spec(WorkerRole::Prefill, "http://p:1"),
                spec(WorkerRole::Decode, "http://d:1"),
            ],
            BreakerConfig::new(1, Duration::from_secs(60), 1),
        )
    }

    #[test]
    fn healthy_indices_only_return_probed_workers() {
        let registry = registry();
        assert!(registry.healthy_indices(WorkerRole::Regular).is_empty());
        registry.mark_probe(0, Ok(info("R", "s")));
        assert_eq!(registry.healthy_indices(WorkerRole::Regular), vec![0]);
        registry.mark_probe(0, Err("boom".into()));
        assert!(registry.healthy_indices(WorkerRole::Regular).is_empty());
    }

    #[test]
    fn inflight_is_acquired_and_released() {
        let registry = registry();
        registry.mark_probe(0, Ok(info("R", "s")));
        let guard = registry.try_acquire(0).expect("healthy worker admits");
        assert_eq!(registry.worker(0).unwrap().inflight(), 1);
        guard.success();
        assert_eq!(registry.worker(0).unwrap().inflight(), 0);
    }

    #[test]
    fn failed_worker_does_not_admit() {
        let registry = registry();
        registry.mark_probe(0, Err("down".into()));
        assert!(registry.try_acquire(0).is_none());
    }

    #[test]
    fn breaker_failure_after_threshold_blocks_selection() {
        let registry = registry();
        registry.mark_probe(0, Ok(info("R", "s")));
        let guard = registry.try_acquire(0).expect("first request");
        guard.failure();
        assert_eq!(
            registry.worker(0).unwrap().breaker_state(),
            BreakerState::Open
        );
        assert!(!registry.healthy_indices(WorkerRole::Regular).contains(&0));
    }

    #[test]
    fn selection_skips_excluded_and_roles_do_not_mix() {
        let registry = registry();
        registry.mark_probe(0, Ok(info("R", "s")));
        registry.mark_probe(1, Ok(info("R", "s")));
        registry.mark_probe(2, Ok(info("P", "s")));
        let excluded = HashSet::from([0]);
        assert_eq!(
            registry
                .select_worker(Policy::RoundRobin, WorkerRole::Regular, 10, 0, &excluded)
                .unwrap(),
            1
        );
        assert_eq!(
            registry
                .select_worker(
                    Policy::RoundRobin,
                    WorkerRole::Prefill,
                    10,
                    0,
                    &HashSet::new()
                )
                .unwrap(),
            2
        );
        assert!(registry
            .select_worker(
                Policy::RoundRobin,
                WorkerRole::Decode,
                10,
                0,
                &HashSet::new()
            )
            .is_err());
    }

    #[test]
    fn snapshot_reports_health_and_layout() {
        let registry = registry();
        registry.mark_probe(0, Ok(info("R", "scope-a")));
        let snapshot = registry.snapshot();
        assert_eq!(snapshot[0].health, "healthy");
        assert_eq!(snapshot[0].model.as_deref(), Some("m"));
        assert_eq!(snapshot[1].health, "unknown");
    }

    #[test]
    fn quarantined_worker_keeps_its_layout() {
        let registry = registry();
        registry.mark_probe(0, Ok(info("R", "scope-a")));
        registry.quarantine(0, "layout conflict");
        assert!(!registry.worker(0).unwrap().is_healthy());
        assert_eq!(
            registry.worker(0).unwrap().info().unwrap().kv_scope,
            "scope-a"
        );
        assert!(registry.healthy_indices(WorkerRole::Regular).is_empty());
    }

    #[test]
    fn register_appends_a_worker() {
        let mut registry = registry();
        let index = registry.register(
            spec(WorkerRole::Decode, "http://d2:1"),
            BreakerConfig::default(),
        );
        assert_eq!(index, 4);
        assert_eq!(registry.len(), 5);
        assert_eq!(registry.url(4), Some("http://d2:1"));
    }

    #[test]
    fn layout_baseline_is_per_role_and_sticky() {
        let registry = registry();
        let first = WorkerLayout::from_info(&info("R", "scope-a"));
        assert!(registry.observe_layout(WorkerRole::Regular, &first).is_ok());
        assert_eq!(
            registry.layout_baseline(WorkerRole::Regular),
            Some(first.clone())
        );
        assert!(registry.observe_layout(WorkerRole::Regular, &first).is_ok());

        let drift = WorkerLayout::from_info(&info("R", "scope-b"));
        assert_eq!(
            registry.observe_layout(WorkerRole::Regular, &drift),
            Err(first.clone())
        );
        assert!(registry.layout_baseline(WorkerRole::Prefill).is_none());
        assert!(registry.observe_layout(WorkerRole::Prefill, &drift).is_ok());
    }
}
