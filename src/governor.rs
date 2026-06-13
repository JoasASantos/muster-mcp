//! Token Governor — the budget hard constraint everything else respects.
//!
//! Budget is a *hard constraint, not a suggestion*. Two caps are enforced:
//! a global cap across the whole run, and a per-worker cap. When a reservation
//! would breach either cap, the spawn is either **backpressured** (async
//! [`reserve`](TokenGovernor::reserve) waits for budget to free up) or
//! **rejected** ([`try_reserve`](TokenGovernor::try_reserve) returns
//! [`OrchestratorError::BudgetExceeded`]). It never silently overflows.
//!
//! ## Reserve / commit reconciliation
//!
//! Token counts are *reconciled with the official source when available and
//! approximated locally between reconciliations*:
//!
//! 1. Before a call, the worker [`reserve`](TokenGovernor::reserve)s the local
//!    estimate (see [`LlmClient::estimate_tokens`](crate::llm::LlmClient::estimate_tokens)).
//!    The estimate counts against the cap immediately ("in-flight").
//! 2. After the call, [`Reservation::commit`] swaps the estimate for the
//!    authoritative [`TokenUsage`](crate::llm::TokenUsage) total.
//!
//! If a reservation is dropped without committing (e.g. the call failed or
//! panicked), the in-flight estimate is released automatically — budget never
//! leaks.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use serde::Serialize;
use tokio::sync::Notify;

use crate::error::{OrchestratorError, Result};
use crate::model::WorkerId;

/// Caps for a run.
#[derive(Debug, Clone, Copy)]
pub struct BudgetConfig {
    /// Hard ceiling on total tokens (reserved + committed) across all workers.
    pub global_cap: u64,
    /// Hard ceiling on total tokens for any single worker.
    pub per_worker_cap: u64,
    /// Fraction of the global cap (0.0–1.0) past which [`TokenGovernor::pressure`]
    /// reports the run as "under pressure", a hint for the scheduler to slow
    /// fan-out before the hard cap is actually hit.
    pub soft_threshold: f64,
}

impl Default for BudgetConfig {
    fn default() -> Self {
        BudgetConfig {
            global_cap: 1_000_000,
            per_worker_cap: 200_000,
            soft_threshold: 0.85,
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct Account {
    /// In-flight estimates not yet reconciled.
    reserved: u64,
    /// Reconciled, authoritative usage.
    committed: u64,
}

impl Account {
    fn used(&self) -> u64 {
        self.reserved + self.committed
    }
}

#[derive(Debug)]
struct GovState {
    global: Account,
    workers: HashMap<WorkerId, Account>,
}

/// The governor. Construct with [`TokenGovernor::new`]; share as `Arc`.
#[derive(Debug)]
pub struct TokenGovernor {
    cfg: BudgetConfig,
    state: Mutex<GovState>,
    /// Notified whenever budget is freed (a commit reconciles below estimate, or
    /// a reservation is released), so async waiters can retry.
    freed: Notify,
}

impl TokenGovernor {
    pub fn new(cfg: BudgetConfig) -> Arc<Self> {
        Arc::new(TokenGovernor {
            cfg,
            state: Mutex::new(GovState {
                global: Account::default(),
                workers: HashMap::new(),
            }),
            freed: Notify::new(),
        })
    }

    /// Register a worker so it appears in snapshots even before it spends.
    pub fn register_worker(&self, worker: WorkerId) {
        let mut st = self.state.lock().unwrap();
        st.workers.entry(worker).or_default();
    }

    /// Attempt to reserve `amount` tokens for `worker` without blocking.
    ///
    /// Returns [`OrchestratorError::BudgetExceeded`] if either the global or the
    /// per-worker cap would be breached.
    pub fn try_reserve(self: &Arc<Self>, worker: WorkerId, amount: u64) -> Result<Reservation> {
        let mut st = self.state.lock().unwrap();
        let w = st.workers.entry(worker).or_default();

        let worker_avail = self.cfg.per_worker_cap.saturating_sub(w.used());
        if amount > worker_avail {
            return Err(OrchestratorError::BudgetExceeded {
                scope: worker.to_string(),
                requested: amount,
                available: worker_avail,
            });
        }
        let global_avail = self.cfg.global_cap.saturating_sub(st.global.used());
        if amount > global_avail {
            return Err(OrchestratorError::BudgetExceeded {
                scope: "global".to_string(),
                requested: amount,
                available: global_avail,
            });
        }

        st.workers.get_mut(&worker).unwrap().reserved += amount;
        st.global.reserved += amount;
        Ok(Reservation {
            governor: Arc::clone(self),
            worker,
            amount,
            settled: false,
        })
    }

    /// Whether `amount` for `worker` can *never* be satisfied no matter how many
    /// outstanding reservations free up — i.e. the shortfall is in already-spent
    /// (committed) budget, not in transient in-flight reservations. Waiting on
    /// such a request would block forever, so the caller must reject instead.
    fn permanently_unsatisfiable(&self, worker: WorkerId, amount: u64) -> bool {
        let st = self.state.lock().unwrap();
        let committed_w = st.workers.get(&worker).map_or(0, |a| a.committed);
        committed_w + amount > self.cfg.per_worker_cap
            || st.global.committed + amount > self.cfg.global_cap
    }

    /// Reserve `amount` tokens, **waiting** (backpressure) until *transient*
    /// budget (outstanding reservations) frees up.
    ///
    /// Fails fast — rather than waiting — when the request can never succeed:
    /// either it is larger than a cap entirely, or the caps are already exhausted
    /// by *committed* (permanently spent) tokens that no commit will ever return.
    /// Only contention from in-flight reservations is backpressured.
    pub async fn reserve(self: &Arc<Self>, worker: WorkerId, amount: u64) -> Result<Reservation> {
        // Unsatisfiable regardless of how much frees up: fail immediately rather
        // than block forever.
        if amount > self.cfg.per_worker_cap {
            return Err(OrchestratorError::BudgetExceeded {
                scope: worker.to_string(),
                requested: amount,
                available: self.cfg.per_worker_cap,
            });
        }
        if amount > self.cfg.global_cap {
            return Err(OrchestratorError::BudgetExceeded {
                scope: "global".to_string(),
                requested: amount,
                available: self.cfg.global_cap,
            });
        }

        loop {
            // Register for notification *before* trying, so a commit racing
            // between our attempt and our wait can't be missed.
            let waiter = self.freed.notified();
            match self.try_reserve(worker, amount) {
                Ok(r) => return Ok(r),
                Err(e @ OrchestratorError::BudgetExceeded { .. }) => {
                    // Waiting only helps if the shortfall is transient (reserved,
                    // in-flight). If committed budget is exhausted, reject.
                    if self.permanently_unsatisfiable(worker, amount) {
                        return Err(e);
                    }
                    waiter.await
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Release an outstanding reservation (estimate did not turn into spend).
    fn release(&self, worker: WorkerId, amount: u64) {
        {
            let mut st = self.state.lock().unwrap();
            if let Some(w) = st.workers.get_mut(&worker) {
                w.reserved = w.reserved.saturating_sub(amount);
            }
            st.global.reserved = st.global.reserved.saturating_sub(amount);
        }
        self.freed.notify_waiters();
    }

    /// Reconcile a reservation against authoritative usage: drop the `estimate`
    /// from reserved and record `actual` as committed.
    fn commit(&self, worker: WorkerId, estimate: u64, actual: u64) {
        {
            let mut st = self.state.lock().unwrap();
            if let Some(w) = st.workers.get_mut(&worker) {
                w.reserved = w.reserved.saturating_sub(estimate);
                w.committed += actual;
            }
            st.global.reserved = st.global.reserved.saturating_sub(estimate);
            st.global.committed += actual;
        }
        // Committing usually frees budget (actual <= conservative estimate).
        self.freed.notify_waiters();
    }

    /// Current pressure as a fraction of the global cap in [0.0, 1.0].
    pub fn pressure(&self) -> f64 {
        let st = self.state.lock().unwrap();
        if self.cfg.global_cap == 0 {
            return 1.0;
        }
        st.global.used() as f64 / self.cfg.global_cap as f64
    }

    /// Whether pressure has crossed the configured soft threshold.
    pub fn under_pressure(&self) -> bool {
        self.pressure() >= self.cfg.soft_threshold
    }

    /// A point-in-time view of the budget — backs the `budget.query` MCP tool.
    pub fn snapshot(&self) -> BudgetSnapshot {
        let st = self.state.lock().unwrap();
        let mut workers: Vec<WorkerBudget> = st
            .workers
            .iter()
            .map(|(id, a)| WorkerBudget {
                worker_id: *id,
                reserved: a.reserved,
                committed: a.committed,
                used: a.used(),
                cap: self.cfg.per_worker_cap,
            })
            .collect();
        workers.sort_by_key(|w| w.worker_id);

        let used = st.global.used();
        BudgetSnapshot {
            global_cap: self.cfg.global_cap,
            global_reserved: st.global.reserved,
            global_committed: st.global.committed,
            global_used: used,
            global_available: self.cfg.global_cap.saturating_sub(used),
            per_worker_cap: self.cfg.per_worker_cap,
            pressure: if self.cfg.global_cap == 0 {
                1.0
            } else {
                used as f64 / self.cfg.global_cap as f64
            },
            under_pressure: self.cfg.global_cap != 0
                && used as f64 / self.cfg.global_cap as f64 >= self.cfg.soft_threshold,
            workers,
        }
    }
}

/// An outstanding reservation. While alive it holds `amount` tokens in-flight
/// against the caps. [`commit`](Reservation::commit) reconciles it with actual
/// usage; dropping it without committing releases the estimate.
#[must_use = "a reservation must be committed (or dropped to release budget)"]
#[derive(Debug)]
pub struct Reservation {
    governor: Arc<TokenGovernor>,
    worker: WorkerId,
    amount: u64,
    settled: bool,
}

impl Reservation {
    /// The reserved estimate.
    pub fn amount(&self) -> u64 {
        self.amount
    }

    /// The worker this reservation belongs to.
    pub fn worker(&self) -> WorkerId {
        self.worker
    }

    /// Reconcile with authoritative usage. After this the cap reflects `actual`
    /// committed tokens instead of the reserved estimate.
    pub fn commit(mut self, actual: u64) {
        self.governor.commit(self.worker, self.amount, actual);
        self.settled = true;
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if !self.settled {
            self.governor.release(self.worker, self.amount);
        }
    }
}

/// Snapshot of one worker's budget, part of [`BudgetSnapshot`].
#[derive(Debug, Clone, Serialize)]
pub struct WorkerBudget {
    pub worker_id: WorkerId,
    pub reserved: u64,
    pub committed: u64,
    pub used: u64,
    pub cap: u64,
}

/// Full budget snapshot returned by `budget.query`.
#[derive(Debug, Clone, Serialize)]
pub struct BudgetSnapshot {
    pub global_cap: u64,
    pub global_reserved: u64,
    pub global_committed: u64,
    pub global_used: u64,
    pub global_available: u64,
    pub per_worker_cap: u64,
    pub pressure: f64,
    pub under_pressure: bool,
    pub workers: Vec<WorkerBudget>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(global: u64, per: u64) -> BudgetConfig {
        BudgetConfig {
            global_cap: global,
            per_worker_cap: per,
            soft_threshold: 0.85,
        }
    }

    #[test]
    fn reserve_commit_reconciles_to_actual() {
        let g = TokenGovernor::new(cfg(1000, 1000));
        let w = WorkerId(1);
        let r = g.try_reserve(w, 500).unwrap();
        assert_eq!(g.snapshot().global_reserved, 500);
        r.commit(120); // actual far below estimate
        let s = g.snapshot();
        assert_eq!(s.global_reserved, 0);
        assert_eq!(s.global_committed, 120);
        assert_eq!(s.global_used, 120);
    }

    #[test]
    fn dropping_reservation_releases_budget() {
        let g = TokenGovernor::new(cfg(1000, 1000));
        let w = WorkerId(1);
        {
            let _r = g.try_reserve(w, 400).unwrap();
            assert_eq!(g.snapshot().global_reserved, 400);
        }
        assert_eq!(g.snapshot().global_reserved, 0);
    }

    #[test]
    fn per_worker_cap_is_enforced() {
        let g = TokenGovernor::new(cfg(10_000, 300));
        let w = WorkerId(1);
        let _r = g.try_reserve(w, 300).unwrap();
        let err = g.try_reserve(w, 1).unwrap_err();
        match err {
            OrchestratorError::BudgetExceeded { scope, .. } => assert_eq!(scope, "worker:1"),
            other => panic!("expected per-worker budget error, got {other:?}"),
        }
    }

    #[test]
    fn global_cap_is_enforced_across_workers() {
        let g = TokenGovernor::new(cfg(500, 500));
        let _a = g.try_reserve(WorkerId(1), 300).unwrap();
        let _b = g.try_reserve(WorkerId(2), 200).unwrap();
        let err = g.try_reserve(WorkerId(3), 1).unwrap_err();
        match err {
            OrchestratorError::BudgetExceeded { scope, .. } => assert_eq!(scope, "global"),
            other => panic!("expected global budget error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn reserve_blocks_then_succeeds_when_freed() {
        let g = TokenGovernor::new(cfg(500, 500));
        let hold = g.try_reserve(WorkerId(1), 500).unwrap();

        let g2 = Arc::clone(&g);
        let waiter =
            tokio::spawn(async move { g2.reserve(WorkerId(2), 300).await.map(|r| r.amount()) });

        // Give the waiter a moment to park on the notify.
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        assert!(!waiter.is_finished(), "should still be backpressured");

        hold.commit(0); // frees the full 500
        let amount = waiter.await.unwrap().unwrap();
        assert_eq!(amount, 300);
    }

    #[tokio::test]
    async fn reserve_rejects_when_lifetime_budget_is_exhausted() {
        // Cap 1000. Spend 800 (committed, permanent). A 300 reservation can never
        // fit again — reserve() must reject, not block forever on backpressure.
        let g = TokenGovernor::new(cfg(1000, 1000));
        let r = g.try_reserve(WorkerId(1), 800).unwrap();
        r.commit(800);
        // No in-flight reservations exist, so the shortfall is purely committed.
        let res = tokio::time::timeout(
            std::time::Duration::from_millis(200),
            g.reserve(WorkerId(2), 300),
        )
        .await
        .expect("reserve must not hang on permanent exhaustion");
        assert!(matches!(res, Err(OrchestratorError::BudgetExceeded { .. })));
    }

    #[tokio::test]
    async fn unsatisfiable_reserve_fails_fast() {
        let g = TokenGovernor::new(cfg(500, 100));
        let err = g.reserve(WorkerId(1), 200).await.unwrap_err();
        assert!(matches!(err, OrchestratorError::BudgetExceeded { .. }));
    }
}
