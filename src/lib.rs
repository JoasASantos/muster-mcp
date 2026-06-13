//! # Muster
//!
//! A reusable Rust core for orchestrating many LLM agents in parallel.
//!
//! Running one agent is easy; coordinating N without cost, redundant work, race
//! conditions, and result-merge chaos getting out of hand is the hard part. With
//! 3–6 concurrent agents token use does not scale linearly — it explodes. This
//! core imposes budget, deduplicates work, and resolves result conflicts
//! deterministically and auditably.
//!
//! ## Components (built in dependency order)
//!
//! 1. [`governor`] — [`TokenGovernor`](governor::TokenGovernor): per-agent and
//!    global hard caps, real-time cost tracking, reserve/commit reconciliation,
//!    backpressure.
//! 2. [`rate_limiter`] — [`RateLimiter`](rate_limiter::RateLimiter): a shared
//!    semaphore + windowed limits guarding API request/token rates.
//! 3. [`queue`] — [`WorkQueue`](queue::WorkQueue): a bounded queue with
//!    content-hash dedup and a result cache.
//! 4. [`scheduler`] — [`Orchestrator`](scheduler::Orchestrator): fan-out /
//!    fan-in over workers driven by an injected [`LlmClient`](llm::LlmClient).
//! 5. [`blackboard`] — [`Blackboard`](blackboard::Blackboard): shared state with
//!    correct locking and broadcast updates.
//! 6. [`aggregator`] — [`Aggregator`](aggregator::Aggregator): conflict
//!    resolution with provenance.
//! 7. [`replay`] — [`ReplayLog`](replay::ReplayLog): every LLM call logged for
//!    deterministic re-execution.
//!
//! The LLM client is injected via the [`llm::LlmClient`] trait; the core never
//! embeds one.

pub mod aggregator;
#[cfg(feature = "anthropic")]
pub mod anthropic;
pub mod blackboard;
pub mod classify;
pub mod dummy;
pub mod error;
pub mod governor;
pub mod llm;
pub mod model;
pub mod queue;
pub mod rate_limiter;
pub mod replay;
pub mod scheduler;

pub use error::{OrchestratorError, Result};
pub use llm::{LlmClient, LlmRequest, LlmResponse, TokenUsage};
pub use model::{
    Conflict, ContentHash, SubTask, SubTaskId, TaskResult, Worker, WorkerId, WorkerState,
};
