//! Replay Log — every LLM call recorded for deterministic re-execution.
//!
//! Each LLM call is logged with the worker, the subtask, the exact request and
//! response, the reconciled cost, and a timestamp. Two things fall out:
//!
//! - **Audit** — [`ReplayLog::records`] / [`ReplayLog::to_json`] give a complete,
//!   ordered trail of what every worker asked and got, and what it cost.
//! - **Deterministic replay** — [`ReplayLog::client`] returns a
//!   [`ReplayClient`] that implements [`LlmClient`] by returning the *recorded*
//!   responses instead of calling a model, keyed by request content. Re-running
//!   an orchestration against it reproduces the original run exactly, with zero
//!   token spend.
//!
//! Time is taken from an injectable [`Clock`] so replays (and tests) are
//! deterministic; production uses [`SystemClock`].

use std::collections::HashMap;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::error::{OrchestratorError, Result};
use crate::llm::{LlmClient, LlmRequest, LlmResponse};
use crate::model::{ContentHash, SubTaskId, WorkerId};

/// Source of timestamps. Injectable so replays are reproducible.
pub trait Clock: Send + Sync {
    /// Milliseconds since the Unix epoch.
    fn now_ms(&self) -> u64;
}

/// Wall-clock time from the system.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }
}

/// A monotonic clock for tests: each call returns the previous value plus a
/// fixed step, so logs are deterministic without depending on wall time.
#[derive(Debug)]
pub struct ManualClock {
    next: AtomicU64,
    step: u64,
}

impl ManualClock {
    pub fn new(start_ms: u64, step_ms: u64) -> Self {
        ManualClock {
            next: AtomicU64::new(start_ms),
            step: step_ms,
        }
    }
}

impl Clock for ManualClock {
    fn now_ms(&self) -> u64 {
        self.next.fetch_add(self.step, Ordering::SeqCst)
    }
}

/// One recorded LLM call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayRecord {
    /// Global ordering of calls within the run.
    pub seq: u64,
    pub timestamp_ms: u64,
    pub worker_id: WorkerId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtask_id: Option<SubTaskId>,
    pub request: LlmRequest,
    pub response: LlmResponse,
    /// Reconciled token cost for this call.
    pub cost: u64,
}

/// Append-only log of LLM calls. Construct with [`ReplayLog::new`]; share as
/// `Arc`.
pub struct ReplayLog {
    records: Mutex<Vec<ReplayRecord>>,
    seq: AtomicU64,
    clock: Arc<dyn Clock>,
}

impl ReplayLog {
    /// New log using the system clock.
    pub fn new() -> Arc<Self> {
        Self::with_clock(Arc::new(SystemClock))
    }

    /// New log using a custom clock (tests / deterministic runs).
    pub fn with_clock(clock: Arc<dyn Clock>) -> Arc<Self> {
        Arc::new(ReplayLog {
            records: Mutex::new(Vec::new()),
            seq: AtomicU64::new(0),
            clock,
        })
    }

    /// Record a completed call. Returns the assigned sequence number.
    pub fn record(
        &self,
        worker_id: WorkerId,
        subtask_id: Option<SubTaskId>,
        request: LlmRequest,
        response: LlmResponse,
        cost: u64,
    ) -> u64 {
        let seq = self.seq.fetch_add(1, Ordering::SeqCst);
        let rec = ReplayRecord {
            seq,
            timestamp_ms: self.clock.now_ms(),
            worker_id,
            subtask_id,
            request,
            response,
            cost,
        };
        self.records.lock().unwrap().push(rec);
        seq
    }

    /// All records, in submission order.
    pub fn records(&self) -> Vec<ReplayRecord> {
        let mut v = self.records.lock().unwrap().clone();
        v.sort_by_key(|r| r.seq);
        v
    }

    /// Number of recorded calls.
    pub fn len(&self) -> usize {
        self.records.lock().unwrap().len()
    }

    /// Whether nothing has been recorded.
    pub fn is_empty(&self) -> bool {
        self.records.lock().unwrap().is_empty()
    }

    /// Total reconciled cost across the run.
    pub fn total_cost(&self) -> u64 {
        self.records.lock().unwrap().iter().map(|r| r.cost).sum()
    }

    /// Serialize the whole log to pretty JSON (for persistence / debugging).
    pub fn to_json(&self) -> Result<String> {
        let recs = self.records();
        Ok(serde_json::to_string_pretty(&recs)?)
    }

    /// Reconstruct a log from previously serialized JSON.
    pub fn from_json(json: &str) -> Result<Arc<Self>> {
        let recs: Vec<ReplayRecord> = serde_json::from_str(json)?;
        let max_seq = recs.iter().map(|r| r.seq).max().map_or(0, |m| m + 1);
        Ok(Arc::new(ReplayLog {
            records: Mutex::new(recs),
            seq: AtomicU64::new(max_seq),
            clock: Arc::new(SystemClock),
        }))
    }

    /// Build a [`ReplayClient`] that replays this log's responses deterministically.
    pub fn client(&self) -> ReplayClient {
        let mut by_hash: HashMap<ContentHash, VecDeque<LlmResponse>> = HashMap::new();
        for rec in self.records() {
            let h = request_hash(&rec.request);
            by_hash
                .entry(h)
                .or_default()
                .push_back(rec.response.clone());
        }
        ReplayClient {
            by_hash: Mutex::new(by_hash),
        }
    }
}

/// Hash a request by its content, so identical requests map to the same bucket
/// of recorded responses (consumed in recorded order).
fn request_hash(req: &LlmRequest) -> ContentHash {
    // serde_json::to_value of a Serialize type only fails on non-stringifiable
    // map keys, which `LlmRequest` does not have; fall back to a string form.
    let v = serde_json::to_value(req).unwrap_or_else(|_| {
        serde_json::Value::String(format!("{}|{}|{:?}", req.model, req.prompt, req.system))
    });
    ContentHash::of(&v)
}

/// An [`LlmClient`] backed by recorded responses. Calls do not hit any model;
/// they return the next recorded response for a matching request.
pub struct ReplayClient {
    by_hash: Mutex<HashMap<ContentHash, VecDeque<LlmResponse>>>,
}

#[async_trait]
impl LlmClient for ReplayClient {
    async fn complete(&self, req: LlmRequest) -> Result<LlmResponse> {
        let h = request_hash(&req);
        let mut map = self.by_hash.lock().unwrap();
        match map.get_mut(&h).and_then(|q| q.pop_front()) {
            Some(resp) => Ok(resp),
            None => Err(OrchestratorError::Llm(format!(
                "no recorded response for request (model={}, prompt_len={})",
                req.model,
                req.prompt.len()
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::TokenUsage;

    fn resp(content: &str, total: u64) -> LlmResponse {
        LlmResponse {
            content: content.to_string(),
            usage: TokenUsage {
                input_tokens: total / 2,
                output_tokens: total - total / 2,
            },
            model: "test-model".to_string(),
        }
    }

    #[test]
    fn records_are_ordered_and_costed() {
        let log = ReplayLog::with_clock(Arc::new(ManualClock::new(1000, 10)));
        log.record(
            WorkerId(1),
            Some(SubTaskId(1)),
            LlmRequest::new("m", "a"),
            resp("ra", 5),
            5,
        );
        log.record(
            WorkerId(2),
            Some(SubTaskId(2)),
            LlmRequest::new("m", "b"),
            resp("rb", 7),
            7,
        );
        let recs = log.records();
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].timestamp_ms, 1000);
        assert_eq!(recs[1].timestamp_ms, 1010);
        assert_eq!(log.total_cost(), 12);
    }

    #[tokio::test]
    async fn replay_client_returns_recorded_responses() {
        let log = ReplayLog::new();
        log.record(
            WorkerId(1),
            None,
            LlmRequest::new("m", "hello"),
            resp("world", 4),
            4,
        );
        let client = log.client();
        let out = client
            .complete(LlmRequest::new("m", "hello"))
            .await
            .unwrap();
        assert_eq!(out.content, "world");
        // Second identical call has no remaining recording.
        let err = client
            .complete(LlmRequest::new("m", "hello"))
            .await
            .unwrap_err();
        assert!(matches!(err, OrchestratorError::Llm(_)));
    }

    #[test]
    fn roundtrips_through_json() {
        let log = ReplayLog::with_clock(Arc::new(ManualClock::new(0, 1)));
        log.record(
            WorkerId(3),
            Some(SubTaskId(9)),
            LlmRequest::new("m", "q"),
            resp("a", 2),
            2,
        );
        let json = log.to_json().unwrap();
        let restored = ReplayLog::from_json(&json).unwrap();
        assert_eq!(restored.len(), 1);
        assert_eq!(restored.records()[0].worker_id, WorkerId(3));
    }
}
