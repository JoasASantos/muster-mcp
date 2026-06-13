//! Optional real LLM provider: the Anthropic Messages API.
//!
//! Compiled only with `--features anthropic`. The core never embeds a client
//! (see crate non-goals); this is a ready-to-plug [`LlmClient`] so the worker
//! fleet can talk to a real model instead of the deterministic
//! [`EchoClient`](crate::dummy::EchoClient).
//!
//! Implemented over raw HTTP (`POST /v1/messages`) because there is no official
//! Anthropic SDK for Rust. Key wire details:
//! - header `anthropic-version: 2023-06-01`, auth via `x-api-key`;
//! - default model [`DEFAULT_MODEL`] (Claude Opus 4.8);
//! - a successful HTTP 200 may carry `stop_reason: "refusal"` — handled and
//!   surfaced as an [`OrchestratorError::Llm`] so the worker records it as an
//!   error result rather than silently treating an empty/partial body as success.
//!
//! Opus 4.8 rejects `temperature`/`top_p`/`top_k` and `thinking.budget_tokens`,
//! so the request body is intentionally minimal (model, max_tokens, system,
//! messages) — that shape is valid across the current Claude model family.

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use crate::error::{OrchestratorError, Result};
use crate::llm::{LlmClient, LlmRequest, LlmResponse, TokenUsage};

/// Default model when a subtask payload doesn't name one. Per Anthropic
/// guidance, default to the latest Opus unless the caller picks otherwise.
pub const DEFAULT_MODEL: &str = "claude-opus-4-8";

const API_URL: &str = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_VERSION: &str = "2023-06-01";

/// An [`LlmClient`] backed by the Anthropic Messages API.
#[derive(Clone)]
pub struct AnthropicClient {
    http: reqwest::Client,
    api_key: String,
    base_url: String,
}

impl AnthropicClient {
    /// Build a client with an explicit API key.
    pub fn new(api_key: impl Into<String>) -> Self {
        AnthropicClient {
            http: reqwest::Client::new(),
            api_key: api_key.into(),
            base_url: API_URL.to_string(),
        }
    }

    /// Build a client from the `ANTHROPIC_API_KEY` environment variable.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("ANTHROPIC_API_KEY").map_err(|_| {
            OrchestratorError::Llm("ANTHROPIC_API_KEY is not set".to_string())
        })?;
        if key.trim().is_empty() {
            return Err(OrchestratorError::Llm("ANTHROPIC_API_KEY is empty".to_string()));
        }
        Ok(Self::new(key))
    }

    /// Override the endpoint (testing / proxies).
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }
}

#[derive(Deserialize)]
struct ApiResponse {
    #[serde(default)]
    content: Vec<ContentBlock>,
    usage: Usage,
    model: String,
    #[serde(default)]
    stop_reason: Option<String>,
    #[serde(default)]
    stop_details: Option<StopDetails>,
}

#[derive(Deserialize)]
struct ContentBlock {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: String,
}

#[derive(Deserialize)]
struct Usage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
}

#[derive(Deserialize)]
struct StopDetails {
    #[serde(default)]
    category: Option<String>,
}

#[async_trait]
impl LlmClient for AnthropicClient {
    async fn complete(&self, req: LlmRequest) -> Result<LlmResponse> {
        let mut body = json!({
            "model": req.model,
            "max_tokens": req.max_output_tokens,
            "messages": [{ "role": "user", "content": req.prompt }],
        });
        if let Some(system) = &req.system {
            body["system"] = json!(system);
        }

        let resp = self
            .http
            .post(&self.base_url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .header("content-type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| OrchestratorError::Llm(format!("request failed: {e}")))?;

        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| OrchestratorError::Llm(format!("reading body: {e}")))?;

        if !status.is_success() {
            return Err(OrchestratorError::Llm(format!(
                "anthropic HTTP {}: {}",
                status.as_u16(),
                text
            )));
        }

        let parsed: ApiResponse = serde_json::from_str(&text).map_err(|e| {
            OrchestratorError::Llm(format!("decoding response: {e}; body: {text}"))
        })?;

        // A refusal is HTTP 200 but must not be read as a normal completion.
        if parsed.stop_reason.as_deref() == Some("refusal") {
            let category = parsed
                .stop_details
                .and_then(|d| d.category)
                .unwrap_or_else(|| "unspecified".to_string());
            return Err(OrchestratorError::Llm(format!("refusal ({category})")));
        }

        let content = parsed
            .content
            .iter()
            .filter(|b| b.kind == "text")
            .map(|b| b.text.as_str())
            .collect::<Vec<_>>()
            .join("");

        Ok(LlmResponse {
            content,
            usage: TokenUsage {
                input_tokens: parsed.usage.input_tokens,
                output_tokens: parsed.usage.output_tokens,
            },
            model: parsed.model,
        })
    }
}
