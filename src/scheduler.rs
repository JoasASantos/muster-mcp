//! Scheduler / Spawner — fan-out of subtasks to workers, fan-in of results.
//!
//! The [`Orchestrator`] owns every component and wires them into one loop:
//!
//! ```text
//!   submit ─▶ WorkQueue (dedup) ─▶ worker.next() ─┐
//!                                                  │ reserve budget (Governor)
//!                                                  │ acquire rate slot (RateLimiter)
//!                                                  │ LlmClient::complete
//!                                                  │ commit actual usage
//!                                                  │ record (ReplayLog)
//!                                                  ▼
//!                          queue.complete + Aggregator.submit + Blackboard.write
//! ```
//!
//! `orchestrate.spawn` ([`Orchestrator::spawn`]) creates a worker;
//! `orchestrate.status` ([`Orchestrator::status`]) reports each worker's state
//! (idle / working / blocked / done). Workers respect the budget and rate limit
//! at every step — those constraints are the things everything else bends to.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tokio::task::JoinHandle;

use crate::aggregator::{Aggregator, Resolution, ResolutionPolicy};
use crate::blackboard::Blackboard;
use crate::classify::{Classifier, ContentKind};
use crate::error::Result;
use crate::governor::{BudgetConfig, BudgetSnapshot, TokenGovernor};
use crate::llm::{LlmClient, LlmRequest};
use crate::model::{SubTask, SubTaskId, TaskResult, Worker, WorkerId, WorkerState};
use crate::queue::{Submission, WorkQueue};
use crate::rate_limiter::{RateLimitConfig, RateLimiter};
use crate::replay::ReplayLog;

/// Configuration for an [`Orchestrator`].
#[derive(Debug, Clone)]
pub struct OrchestratorConfig {
    pub budget: BudgetConfig,
    pub rate: RateLimitConfig,
    pub queue_capacity: usize,
    /// Model used when a subtask payload doesn't name one.
    pub default_model: String,
}

impl Default for OrchestratorConfig {
    fn default() -> Self {
        OrchestratorConfig {
            budget: BudgetConfig::default(),
            rate: RateLimitConfig::default(),
            queue_capacity: 256,
            default_model: "default-model".to_string(),
        }
    }
}

// WorkerState <-> u8 for lock-free state reporting.
const ST_IDLE: u8 = 0;
const ST_WORKING: u8 = 1;
const ST_BLOCKED: u8 = 2;
const ST_DONE: u8 = 3;

fn state_from_u8(v: u8) -> WorkerState {
    match v {
        ST_WORKING => WorkerState::Working,
        ST_BLOCKED => WorkerState::Blocked,
        ST_DONE => WorkerState::Done,
        _ => WorkerState::Idle,
    }
}

/// Live, lock-free counters for one worker, shared between the worker task and
/// `status` readers.
#[derive(Debug)]
struct WorkerShared {
    id: WorkerId,
    state: AtomicU8,
    budget_used: AtomicU64,
    completed: AtomicU64,
}

impl WorkerShared {
    fn new(id: WorkerId) -> Self {
        WorkerShared {
            id,
            state: AtomicU8::new(ST_IDLE),
            budget_used: AtomicU64::new(0),
            completed: AtomicU64::new(0),
        }
    }
    fn set_state(&self, s: u8) {
        self.state.store(s, Ordering::SeqCst);
    }
    fn snapshot(&self) -> Worker {
        Worker {
            id: self.id,
            state: state_from_u8(self.state.load(Ordering::SeqCst)),
            budget_used: self.budget_used.load(Ordering::SeqCst),
            completed: self.completed.load(Ordering::SeqCst),
        }
    }
}

struct WorkerHandle {
    shared: Arc<WorkerShared>,
    join: JoinHandle<()>,
}

/// Everything a worker task needs, bundled so it can be cloned cheaply.
struct WorkerCtx {
    queue: Arc<WorkQueue>,
    governor: Arc<TokenGovernor>,
    limiter: Arc<RateLimiter>,
    aggregator: Arc<Aggregator>,
    blackboard: Arc<Blackboard>,
    replay: Arc<ReplayLog>,
    client: Arc<dyn LlmClient>,
    classifier: Classifier,
    default_model: String,
}

/// The orchestration core. Construct with [`Orchestrator::new`]; spawn workers,
/// submit work, and read back consolidated results.
pub struct Orchestrator {
    cfg: OrchestratorConfig,
    governor: Arc<TokenGovernor>,
    limiter: Arc<RateLimiter>,
    queue: Arc<WorkQueue>,
    blackboard: Arc<Blackboard>,
    aggregator: Arc<Aggregator>,
    replay: Arc<ReplayLog>,
    client: Arc<dyn LlmClient>,
    workers: Mutex<Vec<WorkerHandle>>,
    next_worker_id: AtomicU64,
}

impl Orchestrator {
    /// Build an orchestrator with the given config and injected LLM client.
    pub fn new(cfg: OrchestratorConfig, client: Arc<dyn LlmClient>) -> Arc<Self> {
        let governor = TokenGovernor::new(cfg.budget);
        let limiter = RateLimiter::new(cfg.rate);
        let queue = WorkQueue::new(cfg.queue_capacity);
        Arc::new(Orchestrator {
            cfg,
            governor,
            limiter,
            queue,
            blackboard: Blackboard::new(),
            aggregator: Aggregator::new(),
            replay: ReplayLog::new(),
            client,
            workers: Mutex::new(Vec::new()),
            next_worker_id: AtomicU64::new(1),
        })
    }

    /// Build using a pre-existing [`ReplayLog`] — pass `replay.client()` here to
    /// re-execute a recorded run deterministically.
    pub fn with_replay(
        cfg: OrchestratorConfig,
        client: Arc<dyn LlmClient>,
        replay: Arc<ReplayLog>,
    ) -> Arc<Self> {
        let o = Self::new(cfg, client);
        // Replace the fresh log with the supplied one.
        // Safe: no workers spawned yet, so nothing else holds it.
        let governor = Arc::clone(&o.governor);
        let limiter = Arc::clone(&o.limiter);
        let queue = Arc::clone(&o.queue);
        Arc::new(Orchestrator {
            cfg: o.cfg.clone(),
            governor,
            limiter,
            queue,
            blackboard: Arc::clone(&o.blackboard),
            aggregator: Arc::clone(&o.aggregator),
            replay,
            client: Arc::clone(&o.client),
            workers: Mutex::new(Vec::new()),
            next_worker_id: AtomicU64::new(1),
        })
    }

    /// `orchestrate.spawn`: create a worker that pulls subtasks until the queue
    /// closes. Returns its id.
    pub fn spawn(self: &Arc<Self>) -> WorkerId {
        let id = WorkerId(self.next_worker_id.fetch_add(1, Ordering::Relaxed));
        self.governor.register_worker(id);
        let shared = Arc::new(WorkerShared::new(id));
        let ctx = WorkerCtx {
            queue: Arc::clone(&self.queue),
            governor: Arc::clone(&self.governor),
            limiter: Arc::clone(&self.limiter),
            aggregator: Arc::clone(&self.aggregator),
            blackboard: Arc::clone(&self.blackboard),
            replay: Arc::clone(&self.replay),
            client: Arc::clone(&self.client),
            classifier: Classifier,
            default_model: self.cfg.default_model.clone(),
        };
        let shared_for_task = Arc::clone(&shared);
        let join = tokio::spawn(async move { worker_loop(ctx, shared_for_task).await });
        self.workers
            .lock()
            .unwrap()
            .push(WorkerHandle { shared, join });
        id
    }

    /// `orchestrate.status`: per-worker state snapshot.
    pub fn status(&self) -> Vec<Worker> {
        let mut v: Vec<Worker> = self
            .workers
            .lock()
            .unwrap()
            .iter()
            .map(|h| h.shared.snapshot())
            .collect();
        v.sort_by_key(|w| w.id);
        v
    }

    /// Submit a subtask. Deduplicated by content hash (see [`WorkQueue`]).
    pub async fn submit(&self, payload: serde_json::Value) -> Result<Submission> {
        self.queue.submit(payload).await
    }

    /// Submit and await the (possibly cached/deduplicated) result.
    pub async fn execute(&self, payload: serde_json::Value) -> Result<TaskResult> {
        match self.queue.submit(payload).await? {
            Submission::Cached(r) => Ok(r),
            Submission::Enqueued { handle, .. } => handle.wait().await,
            Submission::Deduplicated { handle, .. } => handle.wait().await,
        }
    }

    /// `budget.query`: current budget snapshot.
    pub fn budget_query(&self) -> BudgetSnapshot {
        self.governor.snapshot()
    }

    /// Resolve all collected results under `policy`.
    pub fn resolve_all(&self, policy: &ResolutionPolicy) -> Vec<Resolution> {
        self.aggregator.resolve_all(policy)
    }

    /// Resolve one subtask under `policy`.
    pub fn resolve(&self, subtask_id: SubTaskId, policy: &ResolutionPolicy) -> Result<Resolution> {
        self.aggregator.resolve(subtask_id, policy)
    }

    /// Access to the shared blackboard.
    pub fn blackboard(&self) -> &Arc<Blackboard> {
        &self.blackboard
    }

    /// Access to the aggregator.
    pub fn aggregator(&self) -> &Arc<Aggregator> {
        &self.aggregator
    }

    /// Access to the replay log.
    pub fn replay(&self) -> &Arc<ReplayLog> {
        &self.replay
    }

    /// Access to the token governor.
    pub fn governor(&self) -> &Arc<TokenGovernor> {
        &self.governor
    }

    /// Access to the work queue.
    pub fn queue(&self) -> &Arc<WorkQueue> {
        &self.queue
    }

    /// Close the queue and wait for all workers to finish their current work and
    /// exit. After this no more work is accepted.
    pub async fn shutdown(self: &Arc<Self>) {
        self.queue.close();
        let handles: Vec<WorkerHandle> = std::mem::take(&mut *self.workers.lock().unwrap());
        for h in handles {
            let _ = h.join.await;
        }
    }
}

/// Turn a subtask payload into an [`LlmRequest`]. A payload that is an object
/// with a `"prompt"` field is mapped field-by-field; anything else is stringified
/// into the prompt.
fn request_from_payload(default_model: &str, payload: &serde_json::Value) -> LlmRequest {
    if let Some(obj) = payload.as_object()
        && let Some(prompt) = obj.get("prompt").and_then(|v| v.as_str())
    {
        let model = obj
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or(default_model);
        let mut req = LlmRequest::new(model, prompt);
        if let Some(system) = obj.get("system").and_then(|v| v.as_str()) {
            req = req.with_system(system);
        }
        if let Some(max) = obj.get("max_output_tokens").and_then(|v| v.as_u64()) {
            req = req.with_max_output_tokens(max as u32);
        }
        return req;
    }
    LlmRequest::new(default_model, payload.to_string())
}

/// Build a `TaskResult` carrying an error payload (used when a call or
/// reservation fails) so dedup awaiters and the aggregator never hang.
fn error_result(task: &SubTask, worker: WorkerId, msg: String) -> TaskResult {
    use crate::classify::ContentClass;
    TaskResult {
        subtask_id: task.id,
        worker_id: worker,
        payload: serde_json::json!({ "error": msg }),
        cost: 0,
        kind: ContentKind::Finding,
        class: ContentClass::Durable,
    }
}

async fn worker_loop(ctx: WorkerCtx, shared: Arc<WorkerShared>) {
    loop {
        shared.set_state(ST_IDLE);
        let task = match ctx.queue.next().await {
            Some(t) => t,
            None => break,
        };
        shared.set_state(ST_WORKING);

        let req = request_from_payload(&ctx.default_model, &task.payload);
        let estimate = ctx.client.estimate_tokens(&req);

        // Reserve budget — may backpressure. Mark blocked while waiting.
        shared.set_state(ST_BLOCKED);
        let reservation = match ctx.governor.reserve(shared.id, estimate).await {
            Ok(r) => r,
            Err(e) => {
                let result = error_result(&task, shared.id, format!("budget rejected: {e}"));
                ctx.queue.complete(&task.content_hash, result.clone());
                ctx.aggregator.submit(result);
                continue;
            }
        };

        // Rate limit — also a shared constraint; may wait.
        let _permit = ctx.limiter.acquire(estimate).await;
        shared.set_state(ST_WORKING);

        let req_for_log = req.clone();
        match ctx.client.complete(req).await {
            Ok(resp) => {
                let actual = resp.usage.total();
                reservation.commit(actual);
                ctx.replay
                    .record(shared.id, Some(task.id), req_for_log, resp.clone(), actual);
                shared.budget_used.fetch_add(actual, Ordering::SeqCst);

                let kind = ContentKind::Finding;
                let class = ctx.classifier.classify(kind, &resp.content);
                let payload = serde_json::json!({ "content": resp.content });
                let result = TaskResult {
                    subtask_id: task.id,
                    worker_id: shared.id,
                    payload: payload.clone(),
                    cost: actual,
                    kind,
                    class,
                };
                ctx.queue.complete(&task.content_hash, result.clone());
                ctx.aggregator.submit(result.clone());
                if class.should_persist() {
                    ctx.blackboard
                        .write(format!("result:{}", task.id.0), payload, shared.id, kind);
                }
                shared.completed.fetch_add(1, Ordering::SeqCst);
            }
            Err(e) => {
                // Reservation drops here, releasing the estimate.
                drop(reservation);
                let result = error_result(&task, shared.id, format!("llm error: {e}"));
                ctx.queue.complete(&task.content_hash, result.clone());
                ctx.aggregator.submit(result);
            }
        }
    }
    shared.set_state(ST_DONE);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dummy::EchoClient;
    use serde_json::json;

    fn small_cfg() -> OrchestratorConfig {
        OrchestratorConfig {
            budget: BudgetConfig {
                global_cap: 1_000_000,
                per_worker_cap: 500_000,
                soft_threshold: 0.9,
            },
            rate: RateLimitConfig {
                max_concurrency: 4,
                max_requests_per_window: 10_000,
                max_tokens_per_window: 10_000_000,
                window: std::time::Duration::from_secs(60),
            },
            queue_capacity: 64,
            default_model: "test".to_string(),
        }
    }

    #[tokio::test]
    async fn fan_out_fan_in_executes_work() {
        let orch = Orchestrator::new(small_cfg(), Arc::new(EchoClient::new()));
        for _ in 0..3 {
            orch.spawn();
        }
        let r = orch.execute(json!({"prompt": "hello"})).await.unwrap();
        assert_eq!(r.payload, json!({"content": "echo: hello"}));
        assert!(r.cost > 0);
        orch.shutdown().await;
    }

    #[tokio::test]
    async fn dedup_avoids_re_execution() {
        let orch = Orchestrator::new(small_cfg(), Arc::new(EchoClient::new()));
        orch.spawn();
        let a = orch.execute(json!({"prompt": "same"})).await.unwrap();
        let b = orch.execute(json!({"prompt": "same"})).await.unwrap();
        assert_eq!(a.payload, b.payload);
        // Only one real execution happened.
        assert_eq!(orch.replay().len(), 1);
        assert_eq!(orch.queue().stats().cache_hits, 1);
        orch.shutdown().await;
    }

    #[tokio::test]
    async fn status_reports_workers() {
        let orch = Orchestrator::new(small_cfg(), Arc::new(EchoClient::new()));
        orch.spawn();
        orch.spawn();
        let st = orch.status();
        assert_eq!(st.len(), 2);
        orch.shutdown().await;
        // After shutdown workers are drained from the handle list.
        assert!(orch.status().is_empty());
    }

    #[tokio::test]
    async fn budget_is_tracked_after_execution() {
        let orch = Orchestrator::new(small_cfg(), Arc::new(EchoClient::new()));
        orch.spawn();
        let _ = orch
            .execute(json!({"prompt": "count my tokens"}))
            .await
            .unwrap();
        let snap = orch.budget_query();
        assert!(snap.global_committed > 0);
        assert_eq!(snap.global_reserved, 0, "reservation should be reconciled");
        orch.shutdown().await;
    }
}
