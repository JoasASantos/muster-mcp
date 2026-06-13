//! Blackboard — shared state across workers.
//!
//! Workers read common context and publish findings without corrupting each
//! other's state. Backed by an `RwLock` over a keyed store (concurrent readers,
//! exclusive writers) plus a `broadcast` channel so workers can subscribe to
//! updates as they happen.
//!
//! Writes go through content classification (see [`crate::classify`]): the
//! blackboard is *durable* shared memory, so re-fetchable content (tool output)
//! is **not** persisted — [`write`](Blackboard::write) reports it as discarded.
//! Decisions, findings, and reasoning are stored.

use std::collections::HashMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::classify::{Classifier, ContentClass, ContentKind};
use crate::model::WorkerId;

/// A single stored entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlackboardEntry {
    pub key: String,
    pub value: serde_json::Value,
    /// Who last wrote this key.
    pub author: WorkerId,
    /// Monotonic version, bumped on every successful write to any key.
    pub version: u64,
    /// Retention class of the stored value.
    pub class: ContentClass,
}

/// Broadcast to subscribers when a key is written.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlackboardUpdate {
    pub key: String,
    pub author: WorkerId,
    pub version: u64,
    pub class: ContentClass,
}

/// Result of a [`Blackboard::write`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum WriteOutcome {
    /// Stored at the given version.
    Stored { version: u64, class: ContentClass },
    /// Not stored: content classified re-fetchable (regenerable, not worth
    /// durable shared state).
    Discarded { class: ContentClass },
}

/// Shared blackboard. Construct with [`Blackboard::new`]; share as `Arc`.
pub struct Blackboard {
    store: RwLock<HashMap<String, BlackboardEntry>>,
    version: AtomicU64,
    updates: broadcast::Sender<BlackboardUpdate>,
    classifier: Classifier,
}

impl Blackboard {
    pub fn new() -> std::sync::Arc<Self> {
        let (updates, _) = broadcast::channel(256);
        std::sync::Arc::new(Blackboard {
            store: RwLock::new(HashMap::new()),
            version: AtomicU64::new(0),
            updates,
            classifier: Classifier,
        })
    }

    /// Read one key.
    pub fn read(&self, key: &str) -> Option<BlackboardEntry> {
        self.store.read().unwrap().get(key).cloned()
    }

    /// Whether a key exists.
    pub fn contains(&self, key: &str) -> bool {
        self.store.read().unwrap().contains_key(key)
    }

    /// Snapshot of all entries (sorted by key for deterministic output).
    pub fn snapshot(&self) -> Vec<BlackboardEntry> {
        let mut v: Vec<BlackboardEntry> = self.store.read().unwrap().values().cloned().collect();
        v.sort_by(|a, b| a.key.cmp(&b.key));
        v
    }

    /// Number of stored keys.
    pub fn len(&self) -> usize {
        self.store.read().unwrap().len()
    }

    /// Whether the blackboard is empty.
    pub fn is_empty(&self) -> bool {
        self.store.read().unwrap().is_empty()
    }

    /// Write `value` under `key`, tagged with `kind` for classification.
    ///
    /// Re-fetchable content is dropped (returns [`WriteOutcome::Discarded`]);
    /// durable/reasoning content is stored, last-writer-wins per key, and an
    /// update is broadcast to subscribers.
    pub fn write(
        &self,
        key: impl Into<String>,
        value: serde_json::Value,
        author: WorkerId,
        kind: ContentKind,
    ) -> WriteOutcome {
        let key = key.into();
        // Classify against the textual form so the heuristic has something to
        // look at for untagged (`Other`) content.
        let text = match &value {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        let class = self.classifier.classify(kind, &text);

        if !class.should_persist() {
            return WriteOutcome::Discarded { class };
        }

        let version = self.version.fetch_add(1, Ordering::SeqCst) + 1;
        {
            let mut store = self.store.write().unwrap();
            store.insert(
                key.clone(),
                BlackboardEntry {
                    key: key.clone(),
                    value,
                    author,
                    version,
                    class,
                },
            );
        }
        // Best-effort: no subscribers is fine.
        let _ = self.updates.send(BlackboardUpdate {
            key,
            author,
            version,
            class,
        });
        WriteOutcome::Stored { version, class }
    }

    /// Subscribe to write updates. Late subscribers only see updates after they
    /// subscribe; use [`snapshot`](Blackboard::snapshot) for current state.
    pub fn subscribe(&self) -> broadcast::Receiver<BlackboardUpdate> {
        self.updates.subscribe()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn durable_writes_are_stored_and_versioned() {
        let bb = Blackboard::new();
        let o1 = bb.write("auth", json!("uses JWT"), WorkerId(1), ContentKind::Finding);
        assert!(matches!(o1, WriteOutcome::Stored { version: 1, .. }));
        let o2 = bb.write("db", json!("postgres"), WorkerId(2), ContentKind::Decision);
        assert!(matches!(o2, WriteOutcome::Stored { version: 2, .. }));
        assert_eq!(bb.read("auth").unwrap().value, json!("uses JWT"));
        assert_eq!(bb.len(), 2);
    }

    #[test]
    fn refetchable_writes_are_discarded() {
        let bb = Blackboard::new();
        let out = bb.write("dump", json!("raw"), WorkerId(1), ContentKind::ToolOutput);
        assert!(matches!(out, WriteOutcome::Discarded { .. }));
        assert!(bb.read("dump").is_none());
    }

    #[test]
    fn last_writer_wins_per_key() {
        let bb = Blackboard::new();
        bb.write("k", json!(1), WorkerId(1), ContentKind::Decision);
        bb.write("k", json!(2), WorkerId(2), ContentKind::Decision);
        let e = bb.read("k").unwrap();
        assert_eq!(e.value, json!(2));
        assert_eq!(e.author, WorkerId(2));
    }

    #[tokio::test]
    async fn subscribers_receive_updates() {
        let bb = Blackboard::new();
        let mut rx = bb.subscribe();
        bb.write("k", json!("v"), WorkerId(7), ContentKind::Finding);
        let upd = rx.recv().await.unwrap();
        assert_eq!(upd.key, "k");
        assert_eq!(upd.author, WorkerId(7));
    }
}
