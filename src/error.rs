//! Error types for the orchestration core.

/// Errors produced anywhere in the orchestration core.
///
/// Budget and queue conditions are first-class variants because callers are
/// expected to branch on them: a [`BudgetExceeded`](OrchestratorError::BudgetExceeded)
/// means the global or per-agent hard cap was hit and the spawn must be rejected,
/// while [`QueueFull`](OrchestratorError::QueueFull) is a transient backpressure
/// signal the caller may retry.
#[derive(Debug, thiserror::Error)]
pub enum OrchestratorError {
    /// A reservation would exceed a hard token cap. `scope` is either
    /// `"global"` or `"worker:<id>"`.
    #[error("budget exceeded ({scope}): requested {requested} tokens, only {available} available")]
    BudgetExceeded {
        scope: String,
        requested: u64,
        available: u64,
    },

    /// The bounded work queue is at capacity; the submit should be retried or
    /// backpressured.
    #[error("work queue full (capacity {capacity})")]
    QueueFull { capacity: usize },

    /// The work queue has been closed and will accept no more tasks.
    #[error("work queue closed")]
    QueueClosed,

    /// Referenced a worker id that the scheduler does not know about.
    #[error("worker {0} not found")]
    WorkerNotFound(u64),

    /// The injected [`LlmClient`](crate::llm::LlmClient) returned an error.
    #[error("llm client error: {0}")]
    Llm(String),

    /// The aggregator was asked to resolve a subtask that has no candidate
    /// results.
    #[error("no candidate results for subtask {0}")]
    NoCandidates(u64),

    /// A blackboard key was requested but not present.
    #[error("blackboard key not found: {0}")]
    BlackboardKeyNotFound(String),

    /// JSON (de)serialization failure, surfaced from the MCP layer and payload
    /// handling.
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    /// I/O failure (replay log persistence, MCP stdio transport).
    #[error("io error: {0}")]
    Io(String),
}

/// Convenience alias used throughout the crate.
pub type Result<T> = std::result::Result<T, OrchestratorError>;

impl From<std::io::Error> for OrchestratorError {
    fn from(e: std::io::Error) -> Self {
        OrchestratorError::Io(e.to_string())
    }
}
