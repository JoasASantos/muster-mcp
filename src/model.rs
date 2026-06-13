//! Core data model: ids, subtasks, workers, results, conflicts.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::classify::{ContentClass, ContentKind};

/// Stable identifier for a worker. Allocated monotonically by the scheduler so
/// that replay reproduces the same ids in the same order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct WorkerId(pub u64);

impl std::fmt::Display for WorkerId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "worker:{}", self.0)
    }
}

/// Stable identifier for a subtask, allocated monotonically at submit time.
///
/// Distinct from [`ContentHash`]: two subtasks with different ids may share a
/// content hash (that is exactly what dedup keys on).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SubTaskId(pub u64);

impl std::fmt::Display for SubTaskId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "subtask:{}", self.0)
    }
}

/// SHA-256 of a subtask's canonical payload, hex-encoded. The dedup key.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ContentHash(pub String);

impl ContentHash {
    /// Hash an arbitrary payload. Objects are canonicalized (keys sorted) before
    /// hashing so that semantically identical payloads with different key order
    /// dedup against each other.
    pub fn of(payload: &serde_json::Value) -> Self {
        let canonical = canonicalize(payload);
        let mut hasher = Sha256::new();
        hasher.update(canonical.as_bytes());
        let digest = hasher.finalize();
        ContentHash(hex_encode(&digest))
    }
}

impl std::fmt::Display for ContentHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Serialize JSON with object keys sorted recursively, so logically equal
/// payloads produce byte-identical output (and therefore identical hashes).
fn canonicalize(v: &serde_json::Value) -> String {
    fn write(v: &serde_json::Value, out: &mut String) {
        match v {
            serde_json::Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                out.push('{');
                for (i, k) in keys.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    // Serialize the key as a JSON string for unambiguous framing.
                    out.push_str(&serde_json::to_string(k).unwrap_or_default());
                    out.push(':');
                    write(&map[*k], out);
                }
                out.push('}');
            }
            serde_json::Value::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write(item, out);
                }
                out.push(']');
            }
            other => out.push_str(&other.to_string()),
        }
    }
    let mut s = String::new();
    write(v, &mut s);
    s
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// A unit of work to be executed by exactly one worker (modulo dedup).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubTask {
    pub id: SubTaskId,
    pub content_hash: ContentHash,
    /// Arbitrary structured payload handed to the worker / LLM client.
    pub payload: serde_json::Value,
}

impl SubTask {
    /// Build a subtask, computing its content hash from the payload.
    pub fn new(id: SubTaskId, payload: serde_json::Value) -> Self {
        let content_hash = ContentHash::of(&payload);
        SubTask {
            id,
            content_hash,
            payload,
        }
    }
}

/// Lifecycle state of a worker, reported by `orchestrate.status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerState {
    /// Spawned, no work assigned yet.
    Idle,
    /// Actively executing a subtask.
    Working,
    /// Stalled — waiting on budget, rate limit, or queue backpressure.
    Blocked,
    /// Finished; will take no more work.
    Done,
}

/// Snapshot of a worker, as surfaced by `orchestrate.status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Worker {
    pub id: WorkerId,
    pub state: WorkerState,
    /// Total tokens this worker has committed against the governor.
    pub budget_used: u64,
    /// Number of subtasks the worker has completed.
    pub completed: u64,
}

/// The result of executing one subtask on one worker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskResult {
    pub subtask_id: SubTaskId,
    pub worker_id: WorkerId,
    /// The produced content.
    pub payload: serde_json::Value,
    /// Tokens consumed producing this result (the budget unit).
    pub cost: u64,
    /// What kind of content this is, used for retention decisions.
    pub kind: ContentKind,
    /// Derived retention class.
    pub class: ContentClass,
}

/// A set of competing results for the same subtask, handed to the aggregator
/// when more than one worker produced an answer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conflict {
    pub subtask_id: SubTaskId,
    pub candidates: Vec<TaskResult>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn content_hash_is_order_independent() {
        let a = ContentHash::of(&json!({"x": 1, "y": 2}));
        let b = ContentHash::of(&json!({"y": 2, "x": 1}));
        assert_eq!(a, b, "key order must not affect the hash");
    }

    #[test]
    fn content_hash_differs_on_value_change() {
        let a = ContentHash::of(&json!({"x": 1}));
        let b = ContentHash::of(&json!({"x": 2}));
        assert_ne!(a, b);
    }

    #[test]
    fn nested_arrays_preserve_order() {
        // Arrays are order-significant; objects are not.
        let a = ContentHash::of(&json!([1, 2, 3]));
        let b = ContentHash::of(&json!([3, 2, 1]));
        assert_ne!(a, b);
    }

    #[test]
    fn subtask_computes_hash() {
        let st = SubTask::new(SubTaskId(1), json!({"q": "hello"}));
        assert_eq!(st.content_hash, ContentHash::of(&json!({"q": "hello"})));
    }
}
