//! The injected LLM client boundary.
//!
//! Per the non-goals: the core does **not** embed an LLM client. Workers talk to
//! whatever model backend the host provides through the [`LlmClient`] trait. The
//! core only cares about two things it gets back: the produced content and the
//! authoritative token usage used to reconcile the [`TokenGovernor`](crate::governor::TokenGovernor).

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::error::Result;

/// Authoritative token accounting for a single LLM call.
///
/// This is the *official source* the governor reconciles against. Between calls
/// the governor works off the local estimate from
/// [`LlmClient::estimate_tokens`]; once a response lands, [`TokenUsage::total`]
/// replaces the estimate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl TokenUsage {
    pub fn total(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }
}

/// A request handed to the injected client.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmRequest {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    pub prompt: String,
    /// Upper bound on output tokens; also drives the local reservation estimate.
    pub max_output_tokens: u32,
}

impl LlmRequest {
    pub fn new(model: impl Into<String>, prompt: impl Into<String>) -> Self {
        LlmRequest {
            model: model.into(),
            system: None,
            prompt: prompt.into(),
            max_output_tokens: 1024,
        }
    }

    pub fn with_max_output_tokens(mut self, n: u32) -> Self {
        self.max_output_tokens = n;
        self
    }

    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.system = Some(system.into());
        self
    }
}

/// A response from the injected client.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmResponse {
    pub content: String,
    pub usage: TokenUsage,
    pub model: String,
}

/// The boundary the host implements. Dyn-compatible (via `async_trait`) so the
/// scheduler can hold `Arc<dyn LlmClient>` and fan it out to every worker.
#[async_trait]
pub trait LlmClient: Send + Sync {
    /// Execute one completion. Implementations must return the real
    /// [`TokenUsage`] so the governor can reconcile.
    async fn complete(&self, req: LlmRequest) -> Result<LlmResponse>;

    /// Local, cheap pre-call estimate of total tokens, used to *reserve* budget
    /// before the call. Deliberately conservative (rounds up) so the governor
    /// never under-reserves and blows a hard cap mid-flight.
    ///
    /// Default: ~4 chars/token for the prompt+system plus the full requested
    /// output allowance.
    fn estimate_tokens(&self, req: &LlmRequest) -> u64 {
        let prompt_chars = req.prompt.len() + req.system.as_deref().map_or(0, str::len);
        let input_est = (prompt_chars as u64).div_ceil(4);
        input_est + req.max_output_tokens as u64
    }
}
