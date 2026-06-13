//! Aggregator — collect partial results and resolve conflicts.
//!
//! When several workers answer the *same* subtask, they may disagree. The
//! aggregator collects candidates per subtask and resolves a single consolidated
//! answer under a configurable [`ResolutionPolicy`]:
//!
//! - [`MajorityVote`](ResolutionPolicy::MajorityVote) — the most common payload
//!   wins; ties break toward the lowest worker id (deterministic);
//! - [`SourcePriority`](ResolutionPolicy::SourcePriority) — a ranked list of
//!   workers decides; the highest-ranked contributor wins;
//! - [`Recency`](ResolutionPolicy::Recency) — the most recently submitted
//!   candidate wins.
//!
//! Every [`Resolution`] carries [`Provenance`]: who won, who contributed, the
//! policy used, and the agreement ratio.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

use crate::error::{OrchestratorError, Result};
use crate::model::{Conflict, ContentHash, SubTaskId, TaskResult, WorkerId};

/// How to pick a winner among competing candidates.
#[derive(Debug, Clone)]
pub enum ResolutionPolicy {
    /// Most frequent payload wins; ties broken by lowest worker id.
    MajorityVote,
    /// Ranked workers (highest priority first) decide the winner.
    SourcePriority(Vec<WorkerId>),
    /// Newest candidate wins.
    Recency,
}

impl ResolutionPolicy {
    fn name(&self) -> &'static str {
        match self {
            ResolutionPolicy::MajorityVote => "majority_vote",
            ResolutionPolicy::SourcePriority(_) => "source_priority",
            ResolutionPolicy::Recency => "recency",
        }
    }
}

/// Audit trail for a resolved subtask.
#[derive(Debug, Clone, Serialize)]
pub struct Provenance {
    /// The worker whose answer was chosen.
    pub winner: WorkerId,
    /// All workers that submitted a candidate (sorted).
    pub contributors: Vec<WorkerId>,
    /// Policy used to decide.
    pub policy: String,
    /// Number of candidates agreeing with the winner (by payload equality).
    pub agreeing: usize,
    /// Total candidates considered.
    pub total: usize,
    /// `agreeing / total` in [0.0, 1.0].
    pub agreement: f64,
}

/// A consolidated answer for one subtask.
#[derive(Debug, Clone, Serialize)]
pub struct Resolution {
    pub subtask_id: SubTaskId,
    pub payload: serde_json::Value,
    /// Sum of token cost across *all* candidates (what the answer cost to reach).
    pub cost_total: u64,
    pub provenance: Provenance,
}

/// One stored candidate plus the sequence number giving it a recency order.
#[derive(Debug, Clone)]
struct Candidate {
    seq: u64,
    result: TaskResult,
}

/// Collects results and resolves them. Construct with [`Aggregator::new`];
/// internally synchronized, so share as `Arc`.
pub struct Aggregator {
    by_subtask: Mutex<HashMap<SubTaskId, Vec<Candidate>>>,
    seq: AtomicU64,
}

impl Aggregator {
    pub fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Aggregator {
            by_subtask: Mutex::new(HashMap::new()),
            seq: AtomicU64::new(0),
        })
    }

    /// Record a candidate result for its subtask.
    pub fn submit(&self, result: TaskResult) {
        let seq = self.seq.fetch_add(1, Ordering::SeqCst);
        let mut map = self.by_subtask.lock().unwrap();
        map.entry(result.subtask_id)
            .or_default()
            .push(Candidate { seq, result });
    }

    /// Subtask ids that have more than one *distinct* candidate payload.
    pub fn conflicts(&self) -> Vec<Conflict> {
        let map = self.by_subtask.lock().unwrap();
        let mut out: Vec<Conflict> = map
            .iter()
            .filter_map(|(id, cands)| {
                let distinct: std::collections::HashSet<ContentHash> = cands
                    .iter()
                    .map(|c| ContentHash::of(&c.result.payload))
                    .collect();
                if distinct.len() > 1 {
                    Some(Conflict {
                        subtask_id: *id,
                        candidates: cands.iter().map(|c| c.result.clone()).collect(),
                    })
                } else {
                    None
                }
            })
            .collect();
        out.sort_by_key(|c| c.subtask_id);
        out
    }

    /// Resolve a single subtask under `policy`.
    pub fn resolve(&self, subtask_id: SubTaskId, policy: &ResolutionPolicy) -> Result<Resolution> {
        let map = self.by_subtask.lock().unwrap();
        let cands = map
            .get(&subtask_id)
            .filter(|c| !c.is_empty())
            .ok_or(OrchestratorError::NoCandidates(subtask_id.0))?;
        Ok(resolve_candidates(subtask_id, cands, policy))
    }

    /// Resolve every subtask that has candidates.
    pub fn resolve_all(&self, policy: &ResolutionPolicy) -> Vec<Resolution> {
        let map = self.by_subtask.lock().unwrap();
        let mut out: Vec<Resolution> = map
            .iter()
            .filter(|(_, c)| !c.is_empty())
            .map(|(id, cands)| resolve_candidates(*id, cands, policy))
            .collect();
        out.sort_by_key(|r| r.subtask_id);
        out
    }
}

fn resolve_candidates(
    subtask_id: SubTaskId,
    cands: &[Candidate],
    policy: &ResolutionPolicy,
) -> Resolution {
    let total = cands.len();
    let cost_total = cands.iter().map(|c| c.result.cost).sum();
    let mut contributors: Vec<WorkerId> = cands.iter().map(|c| c.result.worker_id).collect();
    contributors.sort();
    contributors.dedup();

    let winner_idx = match policy {
        ResolutionPolicy::MajorityVote => pick_majority(cands),
        ResolutionPolicy::SourcePriority(ranking) => pick_priority(cands, ranking),
        ResolutionPolicy::Recency => pick_recency(cands),
    };
    let winner = &cands[winner_idx].result;

    // Agreement = how many candidates share the winner's payload.
    let winner_hash = ContentHash::of(&winner.payload);
    let agreeing = cands
        .iter()
        .filter(|c| ContentHash::of(&c.result.payload) == winner_hash)
        .count();

    Resolution {
        subtask_id,
        payload: winner.payload.clone(),
        cost_total,
        provenance: Provenance {
            winner: winner.worker_id,
            contributors,
            policy: policy.name().to_string(),
            agreeing,
            total,
            agreement: if total == 0 {
                0.0
            } else {
                agreeing as f64 / total as f64
            },
        },
    }
}

/// Index of the candidate with the most agreeing payloads; ties → lowest worker id.
fn pick_majority(cands: &[Candidate]) -> usize {
    // Count votes per distinct payload.
    let mut counts: HashMap<ContentHash, usize> = HashMap::new();
    for c in cands {
        *counts
            .entry(ContentHash::of(&c.result.payload))
            .or_insert(0) += 1;
    }
    // Choose the candidate index whose payload has (max count, then lowest
    // worker id, then earliest seq) — fully deterministic.
    cands
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            let ca = counts[&ContentHash::of(&a.result.payload)];
            let cb = counts[&ContentHash::of(&b.result.payload)];
            ca.cmp(&cb)
                // higher count wins; for ties prefer lower worker id => reverse
                .then(b.result.worker_id.cmp(&a.result.worker_id))
                .then(b.seq.cmp(&a.seq))
        })
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Index of the candidate from the highest-priority worker. Workers absent from
/// the ranking are lowest priority; ties → earliest submission.
fn pick_priority(cands: &[Candidate], ranking: &[WorkerId]) -> usize {
    let rank = |w: WorkerId| ranking.iter().position(|r| *r == w).unwrap_or(usize::MAX);
    cands
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            rank(a.result.worker_id)
                .cmp(&rank(b.result.worker_id))
                .then(a.seq.cmp(&b.seq))
        })
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Index of the most recently submitted candidate.
fn pick_recency(cands: &[Candidate]) -> usize {
    cands
        .iter()
        .enumerate()
        .max_by_key(|(_, c)| c.seq)
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classify::{ContentClass, ContentKind};
    use serde_json::json;

    fn res(subtask: u64, worker: u64, payload: serde_json::Value, cost: u64) -> TaskResult {
        TaskResult {
            subtask_id: SubTaskId(subtask),
            worker_id: WorkerId(worker),
            payload,
            cost,
            kind: ContentKind::Finding,
            class: ContentClass::Durable,
        }
    }

    #[test]
    fn majority_vote_picks_most_common() {
        let agg = Aggregator::new();
        agg.submit(res(1, 1, json!("A"), 10));
        agg.submit(res(1, 2, json!("B"), 10));
        agg.submit(res(1, 3, json!("A"), 10));
        let r = agg
            .resolve(SubTaskId(1), &ResolutionPolicy::MajorityVote)
            .unwrap();
        assert_eq!(r.payload, json!("A"));
        assert_eq!(r.provenance.agreeing, 2);
        assert_eq!(r.provenance.total, 3);
        assert_eq!(r.cost_total, 30);
    }

    #[test]
    fn majority_tie_breaks_to_lowest_worker_id() {
        let agg = Aggregator::new();
        agg.submit(res(1, 5, json!("X"), 1));
        agg.submit(res(1, 2, json!("Y"), 1));
        // 1-1 tie; lowest worker id (2, payload Y) wins.
        let r = agg
            .resolve(SubTaskId(1), &ResolutionPolicy::MajorityVote)
            .unwrap();
        assert_eq!(r.payload, json!("Y"));
        assert_eq!(r.provenance.winner, WorkerId(2));
    }

    #[test]
    fn source_priority_respects_ranking() {
        let agg = Aggregator::new();
        agg.submit(res(1, 1, json!("low"), 1));
        agg.submit(res(1, 9, json!("high"), 1));
        let policy = ResolutionPolicy::SourcePriority(vec![WorkerId(9), WorkerId(1)]);
        let r = agg.resolve(SubTaskId(1), &policy).unwrap();
        assert_eq!(r.payload, json!("high"));
        assert_eq!(r.provenance.winner, WorkerId(9));
    }

    #[test]
    fn recency_picks_latest() {
        let agg = Aggregator::new();
        agg.submit(res(1, 1, json!("old"), 1));
        agg.submit(res(1, 2, json!("new"), 1));
        let r = agg
            .resolve(SubTaskId(1), &ResolutionPolicy::Recency)
            .unwrap();
        assert_eq!(r.payload, json!("new"));
        assert_eq!(r.provenance.winner, WorkerId(2));
    }

    #[test]
    fn conflicts_lists_only_disagreements() {
        let agg = Aggregator::new();
        agg.submit(res(1, 1, json!("same"), 1));
        agg.submit(res(1, 2, json!("same"), 1));
        agg.submit(res(2, 1, json!("a"), 1));
        agg.submit(res(2, 2, json!("b"), 1));
        let c = agg.conflicts();
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].subtask_id, SubTaskId(2));
    }

    #[test]
    fn resolve_missing_subtask_errors() {
        let agg = Aggregator::new();
        let err = agg
            .resolve(SubTaskId(99), &ResolutionPolicy::Recency)
            .unwrap_err();
        assert!(matches!(err, OrchestratorError::NoCandidates(99)));
    }
}
