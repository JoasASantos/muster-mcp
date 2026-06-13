//! A deterministic in-process [`LlmClient`] for tests, examples, and running the
//! MCP server end-to-end without a real provider.
//!
//! The core deliberately does not embed a model client (see crate non-goals);
//! [`EchoClient`] exists only so the scheduler's fan-out/fan-in can be exercised
//! — the "dummy worker" called for in the build order — and so the MCP binary is
//! runnable out of the box. Swap in a real [`LlmClient`] in production.

use async_trait::async_trait;

use crate::error::Result;
use crate::llm::{LlmClient, LlmRequest, LlmResponse, TokenUsage};

/// Echoes the prompt back, reporting deterministic token usage (~4 chars/token).
#[derive(Debug, Clone)]
pub struct EchoClient {
    /// Prepended to the echoed prompt so output is distinguishable from input.
    pub output_prefix: String,
}

impl EchoClient {
    pub fn new() -> Self {
        EchoClient {
            output_prefix: "echo: ".to_string(),
        }
    }
}

impl Default for EchoClient {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl LlmClient for EchoClient {
    async fn complete(&self, req: LlmRequest) -> Result<LlmResponse> {
        let content = format!("{}{}", self.output_prefix, req.prompt);
        let input_chars = req.prompt.len() + req.system.as_deref().map_or(0, str::len);
        let usage = TokenUsage {
            input_tokens: (input_chars as u64) / 4 + 1,
            output_tokens: (content.len() as u64) / 4 + 1,
        };
        Ok(LlmResponse {
            content,
            usage,
            model: req.model,
        })
    }
}
