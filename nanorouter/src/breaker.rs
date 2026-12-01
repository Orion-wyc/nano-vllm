//! Per-worker circuit breaker.
//!
//! ```text
//! Closed --consecutive failures >= threshold--> Open
//! Open   --cooldown elapsed------------------> HalfOpen
//! HalfOpen --success-------------------------> Closed
//! HalfOpen --failure-------------------------> Open
//! ```
//!
//! Only connection failures, 5xx answers and worker timeouts are recorded as
//! failures by the callers; 4xx and client cancellation are not.
//!
//! A [`BreakerPermit`] is handed out for every admitted request. In
//! `HalfOpen` state at most `halfopen_max` permits exist at once, which is how
//! the design's "only let HALFOPEN_MAX real requests through" rule is
//! enforced. Dropping a permit without recording an outcome releases the slot
//! but leaves the breaker state untouched, so a cancelled probe does not
//! silently close the circuit.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Observable breaker state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakerState {
    Closed,
    Open,
    HalfOpen,
}

impl BreakerState {
    pub fn as_str(self) -> &'static str {
        match self {
            BreakerState::Closed => "closed",
            BreakerState::Open => "open",
            BreakerState::HalfOpen => "half_open",
        }
    }
}

impl std::fmt::Display for BreakerState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Breaker tuning, mapped from `NANO_ROUTER_CB_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BreakerConfig {
    pub failures: usize,
    pub cooldown: Duration,
    pub halfopen_max: usize,
}

impl BreakerConfig {
    /// Clamp values to at least one so a malformed config cannot open the
    /// breaker on the first error or admit zero probes.
    pub fn new(failures: usize, cooldown: Duration, halfopen_max: usize) -> Self {
        BreakerConfig {
            failures: failures.max(1),
            cooldown,
            halfopen_max: halfopen_max.max(1),
        }
    }
}

impl Default for BreakerConfig {
    fn default() -> Self {
        BreakerConfig::new(5, Duration::from_secs(30), 1)
    }
}

/// Point-in-time breaker view for `/health`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BreakerSnapshot {
    pub state: BreakerState,
    pub consecutive_failures: usize,
    pub halfopen_inflight: usize,
}

struct Inner {
    state: BreakerState,
    consecutive_failures: usize,
    halfopen_inflight: usize,
    opened_at: Option<Instant>,
}

/// Thread-safe circuit breaker, cheap to clone.
#[derive(Clone)]
pub struct CircuitBreaker {
    inner: Arc<Mutex<Inner>>,
    config: BreakerConfig,
    /// Monotonic generation used to invalidate permits from an earlier
    /// HalfOpen window when the breaker opens again.
    generation: Arc<AtomicU64>,
}

impl std::fmt::Debug for CircuitBreaker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CircuitBreaker")
            .field("config", &self.config)
            .field("snapshot", &self.snapshot())
            .finish()
    }
}

impl CircuitBreaker {
    pub fn new(config: BreakerConfig) -> Self {
        CircuitBreaker {
            inner: Arc::new(Mutex::new(Inner {
                state: BreakerState::Closed,
                consecutive_failures: 0,
                halfopen_inflight: 0,
                opened_at: None,
            })),
            config,
            generation: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn config(&self) -> BreakerConfig {
        self.config
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // A panic in a caller must not wedge every future request; the state
        // guarded here is plain data with no invariants that a panic could
        // corrupt.
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Move `Open -> HalfOpen` once the cooldown has elapsed.
    fn refresh(&self, inner: &mut Inner) {
        if inner.state != BreakerState::Open {
            return;
        }
        let elapsed = inner.opened_at.map(|at| at.elapsed());
        if elapsed.is_some_and(|elapsed| elapsed >= self.config.cooldown) {
            inner.state = BreakerState::HalfOpen;
            inner.halfopen_inflight = 0;
            inner.opened_at = None;
        }
    }

    pub fn state(&self) -> BreakerState {
        let mut inner = self.lock();
        self.refresh(&mut inner);
        inner.state
    }

    /// Whether a request may be attempted. `HalfOpen` returns `true` even when
    /// the probe slots are full; admission is decided by [`Self::try_acquire`].
    pub fn available(&self) -> bool {
        self.state() != BreakerState::Open
    }

    /// Admit one request. Returns `None` while `Open` or when the HalfOpen
    /// probe budget is exhausted.
    pub fn try_acquire(&self) -> Option<BreakerPermit> {
        let mut inner = self.lock();
        self.refresh(&mut inner);
        match inner.state {
            BreakerState::Closed => Some(self.permit(false)),
            BreakerState::HalfOpen => {
                if inner.halfopen_inflight >= self.config.halfopen_max {
                    return None;
                }
                inner.halfopen_inflight += 1;
                Some(self.permit(true))
            }
            BreakerState::Open => None,
        }
    }

    fn permit(&self, half_open: bool) -> BreakerPermit {
        BreakerPermit {
            breaker: self.clone(),
            half_open,
            generation: self.generation.load(Ordering::SeqCst),
            finished: false,
        }
    }

    fn record_success(&self, generation: u64, half_open: bool) {
        let mut inner = self.lock();
        self.refresh(&mut inner);
        if generation != self.generation.load(Ordering::SeqCst) {
            // The breaker was reopened after this permit was handed out; the
            // outcome belongs to a stale probe window.
            if half_open {
                inner.halfopen_inflight = inner.halfopen_inflight.saturating_sub(1);
            }
            return;
        }
        if inner.state == BreakerState::Open {
            // Still inside the cooldown. A successful health probe does not
            // short-circuit the configured wait.
            return;
        }
        if half_open || inner.state == BreakerState::HalfOpen {
            inner.halfopen_inflight = inner.halfopen_inflight.saturating_sub(1);
        }
        inner.state = BreakerState::Closed;
        inner.consecutive_failures = 0;
        inner.opened_at = None;
    }

    fn record_failure(&self, generation: u64, half_open: bool) {
        let mut inner = self.lock();
        self.refresh(&mut inner);
        let stale = generation != self.generation.load(Ordering::SeqCst);
        if half_open {
            inner.halfopen_inflight = inner.halfopen_inflight.saturating_sub(1);
        }
        inner.consecutive_failures = inner.consecutive_failures.saturating_add(1);
        if stale {
            // Do not let a stale probe override a newer decision.
            return;
        }
        let should_open = match inner.state {
            BreakerState::Closed => inner.consecutive_failures >= self.config.failures,
            BreakerState::HalfOpen => true,
            BreakerState::Open => false,
        };
        if should_open {
            self.open(&mut inner);
        }
    }

    /// Record a failure from a source that is not a permit holder, such as the
    /// periodic health probe.
    pub fn report_failure(&self) {
        let generation = self.generation.load(Ordering::SeqCst);
        self.record_failure(generation, false);
    }

    /// Record a success from a source that is not a permit holder, such as the
    /// periodic health probe.
    pub fn report_success(&self) {
        let generation = self.generation.load(Ordering::SeqCst);
        self.record_success(generation, false);
    }

    fn open(&self, inner: &mut Inner) {
        let was_half_open = inner.state == BreakerState::HalfOpen;
        inner.state = BreakerState::Open;
        inner.opened_at = Some(Instant::now());
        inner.halfopen_inflight = 0;
        if was_half_open {
            self.generation.fetch_add(1, Ordering::SeqCst);
        }
    }

    pub fn snapshot(&self) -> BreakerSnapshot {
        let mut inner = self.lock();
        self.refresh(&mut inner);
        BreakerSnapshot {
            state: inner.state,
            consecutive_failures: inner.consecutive_failures,
            halfopen_inflight: inner.halfopen_inflight,
        }
    }

    /// Force the breaker closed. Used by tests and by explicit operator reset.
    pub fn reset(&self) {
        let mut inner = self.lock();
        inner.state = BreakerState::Closed;
        inner.consecutive_failures = 0;
        inner.halfopen_inflight = 0;
        inner.opened_at = None;
        self.generation.fetch_add(1, Ordering::SeqCst);
    }
}

/// Admission ticket for one request.
pub struct BreakerPermit {
    breaker: CircuitBreaker,
    half_open: bool,
    generation: u64,
    finished: bool,
}

impl BreakerPermit {
    pub fn is_half_open_probe(&self) -> bool {
        self.half_open
    }

    pub fn success(mut self) {
        self.finished = true;
        self.breaker.record_success(self.generation, self.half_open);
    }

    pub fn failure(mut self) {
        self.finished = true;
        self.breaker.record_failure(self.generation, self.half_open);
    }
}

impl Drop for BreakerPermit {
    fn drop(&mut self) {
        if self.finished || !self.half_open {
            return;
        }
        let mut inner = self.breaker.lock();
        if self.generation == self.breaker.generation.load(Ordering::SeqCst) {
            inner.halfopen_inflight = inner.halfopen_inflight.saturating_sub(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn breaker(failures: usize, cooldown: Duration, probes: usize) -> CircuitBreaker {
        CircuitBreaker::new(BreakerConfig::new(failures, cooldown, probes))
    }

    #[test]
    fn closed_stays_closed_until_the_threshold() {
        let cb = breaker(3, Duration::from_secs(60), 1);
        cb.report_failure();
        cb.report_failure();
        assert_eq!(cb.state(), BreakerState::Closed);
        assert_eq!(cb.snapshot().consecutive_failures, 2);
        cb.report_failure();
        assert_eq!(cb.state(), BreakerState::Open);
        assert!(!cb.available());
        assert!(cb.try_acquire().is_none());
    }

    #[test]
    fn success_resets_the_failure_count() {
        let cb = breaker(3, Duration::from_secs(60), 1);
        cb.report_failure();
        cb.report_failure();
        cb.report_success();
        cb.report_failure();
        cb.report_failure();
        assert_eq!(cb.state(), BreakerState::Closed);
        assert_eq!(cb.snapshot().consecutive_failures, 2);
    }

    #[test]
    fn cooldown_moves_open_to_half_open() {
        let cb = breaker(1, Duration::from_millis(20), 1);
        cb.report_failure();
        assert_eq!(cb.state(), BreakerState::Open);
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(cb.state(), BreakerState::HalfOpen);
        assert!(cb.available());
        assert!(cb.try_acquire().is_some());
    }

    #[test]
    fn zero_cooldown_is_immediately_half_open() {
        let cb = breaker(1, Duration::ZERO, 1);
        cb.report_failure();
        assert_eq!(cb.state(), BreakerState::HalfOpen);
    }

    #[test]
    fn half_open_limits_probes() {
        let cb = breaker(1, Duration::ZERO, 2);
        cb.report_failure();
        assert_eq!(cb.state(), BreakerState::HalfOpen);
        let first = cb.try_acquire().expect("first probe");
        let second = cb.try_acquire().expect("second probe");
        assert!(cb.try_acquire().is_none(), "budget exhausted");
        assert_eq!(cb.snapshot().halfopen_inflight, 2);
        drop(first);
        drop(second);
        assert_eq!(cb.snapshot().halfopen_inflight, 0);
        assert_eq!(cb.state(), BreakerState::HalfOpen);
    }

    #[test]
    fn half_open_success_closes() {
        let cb = breaker(1, Duration::ZERO, 1);
        cb.report_failure();
        let permit = cb.try_acquire().expect("probe");
        assert!(permit.is_half_open_probe());
        permit.success();
        assert_eq!(cb.state(), BreakerState::Closed);
        assert_eq!(cb.snapshot().consecutive_failures, 0);
    }

    #[test]
    fn half_open_failure_reopens() {
        let cb = breaker(1, Duration::from_millis(20), 1);
        cb.report_failure();
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(cb.state(), BreakerState::HalfOpen);
        let permit = cb.try_acquire().expect("probe");
        permit.failure();
        assert_eq!(cb.state(), BreakerState::Open);
    }

    #[test]
    fn health_success_respects_the_cooldown() {
        let cb = breaker(1, Duration::from_millis(40), 1);
        cb.report_failure();
        cb.report_success();
        assert_eq!(cb.state(), BreakerState::Open);
        std::thread::sleep(Duration::from_millis(50));
        cb.report_success();
        assert_eq!(cb.state(), BreakerState::Closed);
    }

    #[test]
    fn dropping_a_probe_releases_the_slot_without_changing_state() {
        let cb = breaker(1, Duration::ZERO, 1);
        cb.report_failure();
        {
            let _permit = cb.try_acquire().expect("probe");
        }
        assert_eq!(cb.state(), BreakerState::HalfOpen);
        let permit = cb.try_acquire().expect("slot reused");
        permit.success();
        assert_eq!(cb.state(), BreakerState::Closed);
    }

    #[test]
    fn stale_probe_outcomes_do_not_override_a_newer_open() {
        let cb = breaker(1, Duration::from_millis(20), 2);
        cb.report_failure();
        std::thread::sleep(Duration::from_millis(30));
        let first = cb.try_acquire().expect("first probe");
        let second = cb.try_acquire().expect("second probe");
        second.failure();
        // The first probe still thinks it is in the old half-open window.
        first.failure();
        assert_eq!(cb.state(), BreakerState::Open);
    }

    #[test]
    fn config_is_clamped() {
        let config = BreakerConfig::new(0, Duration::ZERO, 0);
        assert_eq!(config.failures, 1);
        assert_eq!(config.halfopen_max, 1);
    }
}
