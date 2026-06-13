//! Work Queue with mandatory content-hash dedup.
//!
//! *No subtask runs twice.* Dedup by content hash is mandatory, not optional.
//! Every submission is hashed ([`ContentHash`]); the queue tracks three states
//! per hash:
//!
//! - **fresh** — never seen; the subtask is enqueued for a worker to run, and a
//!   [`ResultHandle`] is returned to await its result;
//! - **in-flight** — an identical subtask is already running; the submitter is
//!   handed a [`ResultHandle`] onto the *same* pending result (single-flight),
//!   so the work is not duplicated;
//! - **done** — an identical subtask already completed; the cached
//!   [`TaskResult`] is returned immediately, no execution.
//!
//! The queue is **bounded**: submitting when full backpressures
//! ([`submit`](WorkQueue::submit) waits) or is rejected
//! ([`try_submit`](WorkQueue::try_submit) returns [`OrchestratorError::QueueFull`]).

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use tokio::sync::{Notify, Semaphore, watch};

use crate::error::{OrchestratorError, Result};
use crate::model::{ContentHash, SubTask, SubTaskId, TaskResult};

/// Per-hash dedup state.
enum DedupState {
    /// Running; awaiters subscribe to this watch channel.
    InFlight(watch::Sender<Option<TaskResult>>),
    /// Completed; the cached result.
    Done(TaskResult),
}

/// A handle onto a (possibly still-pending) result. Returned for fresh and
/// deduplicated submissions; [`wait`](ResultHandle::wait) resolves when the
/// owning worker completes the subtask.
#[derive(Debug, Clone)]
pub struct ResultHandle {
    rx: watch::Receiver<Option<TaskResult>>,
}

impl ResultHandle {
    /// Await the result. Resolves immediately if already complete.
    ///
    /// Returns [`OrchestratorError::QueueClosed`] if the producing worker went
    /// away without ever completing the subtask.
    pub async fn wait(mut self) -> Result<TaskResult> {
        if let Some(r) = self.rx.borrow().clone() {
            return Ok(r);
        }
        loop {
            if self.rx.changed().await.is_err() {
                // Sender dropped. Either the final value is present, or the
                // worker died without completing.
                return self
                    .rx
                    .borrow()
                    .clone()
                    .ok_or(OrchestratorError::QueueClosed);
            }
            if let Some(r) = self.rx.borrow().clone() {
                return Ok(r);
            }
        }
    }
}

/// Outcome of a [`WorkQueue::submit`].
#[derive(Debug)]
pub enum Submission {
    /// New work was enqueued. A worker will pull and run it; await `handle`.
    Enqueued {
        id: SubTaskId,
        content_hash: ContentHash,
        handle: ResultHandle,
    },
    /// Identical content already completed — cached result, no execution.
    Cached(TaskResult),
    /// Identical content is already running — await the shared result.
    Deduplicated {
        content_hash: ContentHash,
        handle: ResultHandle,
    },
}

#[derive(Debug, Default, Clone, Copy)]
struct Stats {
    submitted: u64,
    enqueued: u64,
    cache_hits: u64,
    dedup_hits: u64,
}

struct Inner {
    ready: VecDeque<SubTask>,
    closed: bool,
    stats: Stats,
}

/// Bounded, deduplicating work queue. Construct with [`WorkQueue::new`]; share
/// as `Arc`. Multiple workers may [`next`](WorkQueue::next) concurrently; each
/// queued subtask is delivered to exactly one of them.
pub struct WorkQueue {
    capacity: usize,
    inner: Mutex<Inner>,
    /// Backpressure: one permit per free queue slot.
    slots: Semaphore,
    /// Wakes idle workers when a subtask becomes available or the queue closes.
    available: Notify,
    next_id: AtomicU64,
    dedup: Mutex<HashMap<ContentHash, DedupState>>,
}

impl WorkQueue {
    pub fn new(capacity: usize) -> std::sync::Arc<Self> {
        assert!(capacity > 0, "queue capacity must be positive");
        std::sync::Arc::new(WorkQueue {
            capacity,
            inner: Mutex::new(Inner {
                ready: VecDeque::new(),
                closed: false,
                stats: Stats::default(),
            }),
            slots: Semaphore::new(capacity),
            available: Notify::new(),
            next_id: AtomicU64::new(1),
            dedup: Mutex::new(HashMap::new()),
        })
    }

    /// Look up dedup state and, if the hash is new, atomically register it as
    /// in-flight. Returns `Ok(handle_for_existing)` for cached/in-flight hits,
    /// or `Err(receiver)` carrying the fresh in-flight receiver to enqueue.
    fn check_or_register(
        &self,
        hash: &ContentHash,
    ) -> std::result::Result<Submission, watch::Receiver<Option<TaskResult>>> {
        let mut d = self.dedup.lock().unwrap();
        match d.get(hash) {
            Some(DedupState::Done(r)) => Ok(Submission::Cached(r.clone())),
            Some(DedupState::InFlight(tx)) => Ok(Submission::Deduplicated {
                content_hash: hash.clone(),
                handle: ResultHandle { rx: tx.subscribe() },
            }),
            None => {
                let (tx, rx) = watch::channel(None);
                d.insert(hash.clone(), DedupState::InFlight(tx));
                Err(rx)
            }
        }
    }

    /// Submit work, **backpressuring** if the queue is full.
    pub async fn submit(&self, payload: serde_json::Value) -> Result<Submission> {
        let hash = ContentHash::of(&payload);
        {
            let mut s = self.inner.lock().unwrap();
            s.stats.submitted += 1;
        }
        let rx = match self.check_or_register(&hash) {
            Ok(hit) => {
                self.bump_hit(&hit);
                return Ok(hit);
            }
            Err(rx) => rx,
        };

        // Reserve a queue slot (await if full = backpressure).
        let permit = self
            .slots
            .acquire()
            .await
            .map_err(|_| OrchestratorError::QueueClosed)?;
        permit.forget(); // slot is returned when the item is popped by a worker
        Ok(self.enqueue(hash, payload, rx))
    }

    /// Submit work without blocking; returns [`OrchestratorError::QueueFull`] if
    /// the queue is at capacity.
    pub fn try_submit(&self, payload: serde_json::Value) -> Result<Submission> {
        let hash = ContentHash::of(&payload);
        {
            let mut s = self.inner.lock().unwrap();
            s.stats.submitted += 1;
        }
        let rx = match self.check_or_register(&hash) {
            Ok(hit) => {
                self.bump_hit(&hit);
                return Ok(hit);
            }
            Err(rx) => rx,
        };

        match self.slots.try_acquire() {
            Ok(permit) => {
                permit.forget();
                Ok(self.enqueue(hash, payload, rx))
            }
            Err(_) => {
                // Roll back the in-flight registration we just made, otherwise
                // this hash would be stuck pending forever.
                self.dedup.lock().unwrap().remove(&hash);
                Err(OrchestratorError::QueueFull {
                    capacity: self.capacity,
                })
            }
        }
    }

    fn bump_hit(&self, hit: &Submission) {
        let mut s = self.inner.lock().unwrap();
        match hit {
            Submission::Cached(_) => s.stats.cache_hits += 1,
            Submission::Deduplicated { .. } => s.stats.dedup_hits += 1,
            Submission::Enqueued { .. } => {}
        }
    }

    fn enqueue(
        &self,
        hash: ContentHash,
        payload: serde_json::Value,
        rx: watch::Receiver<Option<TaskResult>>,
    ) -> Submission {
        let id = SubTaskId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let subtask = SubTask {
            id,
            content_hash: hash.clone(),
            payload,
        };
        {
            let mut s = self.inner.lock().unwrap();
            s.ready.push_back(subtask);
            s.stats.enqueued += 1;
        }
        self.available.notify_one();
        Submission::Enqueued {
            id,
            content_hash: hash,
            handle: ResultHandle { rx },
        }
    }

    /// Pull the next subtask, waiting until one is available. Returns `None` once
    /// the queue is closed and drained.
    pub async fn next(&self) -> Option<SubTask> {
        loop {
            let notified = self.available.notified();
            tokio::pin!(notified);
            {
                let mut s = self.inner.lock().unwrap();
                if let Some(task) = s.ready.pop_front() {
                    drop(s);
                    self.slots.add_permits(1); // free the queue slot
                    return Some(task);
                }
                if s.closed {
                    return None;
                }
            }
            notified.as_mut().await;
        }
    }

    /// Publish the result of a completed subtask: caches it for future dedup and
    /// wakes anyone awaiting via a [`ResultHandle`].
    pub fn complete(&self, hash: &ContentHash, result: TaskResult) {
        let mut d = self.dedup.lock().unwrap();
        if let Some(DedupState::InFlight(tx)) = d.get(hash) {
            // Notifies all subscribers; the value is retained for late awaiters
            // and for `wait`'s fast path.
            let _ = tx.send(Some(result.clone()));
        }
        d.insert(hash.clone(), DedupState::Done(result));
    }

    /// Close the queue. Workers draining via [`next`](WorkQueue::next) will see
    /// remaining items, then `None`.
    pub fn close(&self) {
        {
            let mut s = self.inner.lock().unwrap();
            s.closed = true;
        }
        // Wake every parked worker so they observe the close.
        self.available.notify_waiters();
    }

    /// Number of subtasks currently waiting to be pulled.
    pub fn depth(&self) -> usize {
        self.inner.lock().unwrap().ready.len()
    }

    /// `(submitted, enqueued, cache_hits, dedup_hits)` counters.
    pub fn stats(&self) -> QueueStats {
        let s = self.inner.lock().unwrap().stats;
        QueueStats {
            submitted: s.submitted,
            enqueued: s.enqueued,
            cache_hits: s.cache_hits,
            dedup_hits: s.dedup_hits,
        }
    }
}

/// Snapshot of queue counters, useful for verifying dedup effectiveness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct QueueStats {
    pub submitted: u64,
    pub enqueued: u64,
    pub cache_hits: u64,
    pub dedup_hits: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classify::{ContentClass, ContentKind};
    use crate::model::WorkerId;
    use serde_json::json;

    fn result_for(task: &SubTask) -> TaskResult {
        TaskResult {
            subtask_id: task.id,
            worker_id: WorkerId(1),
            payload: json!({"answer": 42}),
            cost: 10,
            kind: ContentKind::Finding,
            class: ContentClass::Durable,
        }
    }

    #[tokio::test]
    async fn fresh_then_cached() {
        let q = WorkQueue::new(8);
        let sub = q.submit(json!({"q": "x"})).await.unwrap();
        let (id, hash, handle) = match sub {
            Submission::Enqueued {
                id,
                content_hash,
                handle,
            } => (id, content_hash, handle),
            _ => panic!("first submit should be fresh"),
        };

        let task = q.next().await.unwrap();
        assert_eq!(task.id, id);
        q.complete(&hash, result_for(&task));

        let r = handle.wait().await.unwrap();
        assert_eq!(r.payload, json!({"answer": 42}));

        // Same content again -> cached, no new enqueue.
        match q.submit(json!({"q": "x"})).await.unwrap() {
            Submission::Cached(r) => assert_eq!(r.payload, json!({"answer": 42})),
            _ => panic!("second identical submit should be cached"),
        }
        let s = q.stats();
        assert_eq!(s.enqueued, 1);
        assert_eq!(s.cache_hits, 1);
    }

    #[tokio::test]
    async fn in_flight_dedup_shares_one_execution() {
        let q = WorkQueue::new(8);
        let first = q.submit(json!({"q": "y"})).await.unwrap();
        let (hash, h1) = match first {
            Submission::Enqueued {
                content_hash,
                handle,
                ..
            } => (content_hash, handle),
            _ => panic!(),
        };
        // Second submit while first is still in flight -> deduplicated.
        let h2 = match q.submit(json!({"q": "y"})).await.unwrap() {
            Submission::Deduplicated { handle, .. } => handle,
            _ => panic!("should dedup against in-flight work"),
        };

        let task = q.next().await.unwrap();
        assert_eq!(q.depth(), 0, "only one task should ever be enqueued");
        q.complete(&hash, result_for(&task));

        // Both handles resolve to the same single execution.
        assert_eq!(h1.wait().await.unwrap().payload, json!({"answer": 42}));
        assert_eq!(h2.wait().await.unwrap().payload, json!({"answer": 42}));
        assert_eq!(q.stats().dedup_hits, 1);
    }

    #[tokio::test]
    async fn try_submit_reports_full_and_recovers() {
        let q = WorkQueue::new(1);
        let _a = q.try_submit(json!({"q": 1})).unwrap();
        // Queue slot is taken; a *different* hash should report full.
        let err = q.try_submit(json!({"q": 2})).unwrap_err();
        assert!(matches!(err, OrchestratorError::QueueFull { .. }));
        // Draining frees the slot.
        let _ = q.next().await.unwrap();
        assert!(q.try_submit(json!({"q": 2})).is_ok());
    }
}
