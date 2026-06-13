//! Muster MCP server.
//!
//! Exposes the orchestration core over the Model Context Protocol on stdio
//! (newline-delimited JSON-RPC 2.0). Implements the handshake (`initialize`,
//! `tools/list`, `tools/call`, `ping`) and the tools from the spec:
//!
//! - `orchestrate.spawn`  — create worker(s)
//! - `orchestrate.status` — per-worker state
//! - `blackboard.read`    — read a key (or the whole board)
//! - `blackboard.write`   — publish a finding/decision
//! - `budget.query`       — current token budget
//!
//! Plus two additive tools so the server can actually drive work end-to-end:
//! `orchestrate.submit` (enqueue + await a result) and `orchestrate.resolve`
//! (consolidate results under a policy).
//!
//! No real model is wired in (the core never embeds one); this binary uses the
//! built-in deterministic [`EchoClient`] so it runs standalone. Replace it to
//! talk to a real provider.
//!
//! Requests are handled concurrently; responses are serialized through a single
//! writer task so stdout never interleaves.

use std::sync::Arc;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use muster::aggregator::ResolutionPolicy;
use muster::classify::ContentKind;
use muster::dummy::EchoClient;
use muster::llm::LlmClient;
use muster::model::WorkerId;
use muster::scheduler::{Orchestrator, OrchestratorConfig};

const PROTOCOL_VERSION: &str = "2024-11-05";
const SERVER_NAME: &str = "muster";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Pick the LLM provider at runtime.
///
/// With the `anthropic` feature compiled in **and** `ANTHROPIC_API_KEY` set, use
/// the real Anthropic provider. Otherwise fall back to the deterministic
/// [`EchoClient`] so the server always runs. Returns the client plus the default
/// model to use when a subtask payload doesn't name one.
fn build_client() -> (Arc<dyn LlmClient>, String) {
    #[cfg(feature = "anthropic")]
    {
        match muster::anthropic::AnthropicClient::from_env() {
            Ok(client) => {
                let model = std::env::var("MUSTER_MODEL")
                    .unwrap_or_else(|_| muster::anthropic::DEFAULT_MODEL.to_string());
                eprintln!("[muster-mcp] provider: Anthropic (default model: {model})");
                return (Arc::new(client), model);
            }
            Err(e) => {
                eprintln!("[muster-mcp] Anthropic feature on but unusable ({e}); using EchoClient");
            }
        }
    }
    eprintln!(
        "[muster-mcp] provider: built-in EchoClient (deterministic). \
         For a real model, build with `--features anthropic` and set ANTHROPIC_API_KEY."
    );
    (Arc::new(EchoClient::new()), "echo".to_string())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (client, default_model) = build_client();
    let cfg = OrchestratorConfig {
        default_model,
        ..OrchestratorConfig::default()
    };
    let orch = Orchestrator::new(cfg, client);

    // Single writer task: every response is serialized through this channel so
    // concurrent handlers never interleave their stdout writes.
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let writer = tokio::spawn(async move {
        let mut out = tokio::io::stdout();
        while let Some(line) = rx.recv().await {
            if out.write_all(line.as_bytes()).await.is_err() {
                break;
            }
            if out.write_all(b"\n").await.is_err() {
                break;
            }
            let _ = out.flush().await;
        }
    });

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let orch = Arc::clone(&orch);
        let tx = tx.clone();
        tokio::spawn(async move {
            if let Some(resp) = handle_message(&orch, &line).await {
                let _ = tx.send(resp.to_string());
            }
        });
    }

    drop(tx);
    let _ = writer.await;
    Ok(())
}

/// Process one incoming JSON-RPC message. Returns `None` for notifications and
/// other messages that take no response.
async fn handle_message(orch: &Arc<Orchestrator>, line: &str) -> Option<Value> {
    let msg: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => {
            return Some(error_response(
                Value::Null,
                -32700,
                format!("parse error: {e}"),
            ));
        }
    };

    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");

    match method {
        "initialize" => respond(id, initialize_result()),
        "notifications/initialized" | "notifications/cancelled" => None,
        "ping" => respond(id, json!({})),
        "tools/list" => respond(id, json!({ "tools": tools_list() })),
        "tools/call" => {
            let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
            match handle_tool_call(orch, &params).await {
                Ok(v) => respond(id, tool_text(v, false)),
                Err(msg) => respond(id, tool_text(json!({ "error": msg }), true)),
            }
        }
        other => id.map(|id| error_response(id, -32601, format!("method not found: {other}"))),
    }
}

fn initialize_result() -> Value {
    json!({
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": { "tools": {} },
        "serverInfo": { "name": SERVER_NAME, "version": SERVER_VERSION }
    })
}

fn respond(id: Option<Value>, result: Value) -> Option<Value> {
    // A request without an id is a notification; do not reply.
    let id = id?;
    Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }))
}

fn error_response(id: Value, code: i64, message: String) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

/// Wrap a structured tool result into MCP `tools/call` output (text content plus
/// machine-readable `structuredContent`).
fn tool_text(value: Value, is_error: bool) -> Value {
    let text = serde_json::to_string_pretty(&value).unwrap_or_else(|_| value.to_string());
    json!({
        "content": [ { "type": "text", "text": text } ],
        "structuredContent": value,
        "isError": is_error
    })
}

fn tool(name: &str, description: &str, schema: Value) -> Value {
    json!({ "name": name, "description": description, "inputSchema": schema })
}

fn obj_schema(props: Value, required: Value) -> Value {
    json!({ "type": "object", "properties": props, "required": required })
}

fn tools_list() -> Vec<Value> {
    vec![
        tool(
            "orchestrate.spawn",
            "Spawn one or more workers that pull and execute subtasks.",
            obj_schema(
                json!({ "count": { "type": "integer", "minimum": 1, "default": 1 } }),
                json!([]),
            ),
        ),
        tool(
            "orchestrate.status",
            "Report the state (idle/working/blocked/done) and budget of every worker.",
            obj_schema(json!({}), json!([])),
        ),
        tool(
            "orchestrate.submit",
            "Submit a subtask payload (deduplicated by content hash) and await its result.",
            obj_schema(
                json!({
                    "payload": { "type": "object", "description": "Subtask payload, e.g. {\"prompt\": \"...\"}" }
                }),
                json!(["payload"]),
            ),
        ),
        tool(
            "orchestrate.resolve",
            "Consolidate collected results under a policy (majority_vote | recency | source_priority).",
            obj_schema(
                json!({
                    "policy": { "type": "string", "enum": ["majority_vote", "recency", "source_priority"], "default": "majority_vote" },
                    "ranking": { "type": "array", "items": { "type": "integer" }, "description": "Worker ids, highest priority first (source_priority only)" }
                }),
                json!([]),
            ),
        ),
        tool(
            "blackboard.read",
            "Read a blackboard key, or the whole board if no key is given.",
            obj_schema(json!({ "key": { "type": "string" } }), json!([])),
        ),
        tool(
            "blackboard.write",
            "Publish a value to the shared blackboard. Re-fetchable content (tool output) is discarded.",
            obj_schema(
                json!({
                    "key": { "type": "string" },
                    "value": { "description": "Any JSON value" },
                    "author": { "type": "integer", "description": "Worker id of the author", "default": 0 },
                    "kind": { "type": "string", "enum": ["tool_output", "decision", "finding", "reasoning", "other"], "default": "finding" }
                }),
                json!(["key", "value"]),
            ),
        ),
        tool(
            "budget.query",
            "Return the current global and per-worker token budget snapshot.",
            obj_schema(json!({}), json!([])),
        ),
    ]
}

/// Dispatch a `tools/call`. Returns the structured result, or a human-readable
/// error string (surfaced as an MCP tool error, not a protocol error).
async fn handle_tool_call(orch: &Arc<Orchestrator>, params: &Value) -> Result<Value, String> {
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or("missing tool name")?;
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    match name {
        "orchestrate.spawn" => {
            let count = args
                .get("count")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .max(1);
            let ids: Vec<u64> = (0..count).map(|_| orch.spawn().0).collect();
            Ok(json!({ "spawned": ids }))
        }
        "orchestrate.status" => Ok(json!({ "workers": orch.status() })),
        "orchestrate.submit" => {
            let payload = args
                .get("payload")
                .cloned()
                .filter(|v| !v.is_null())
                .unwrap_or(args.clone());
            let result = orch.execute(payload).await.map_err(|e| e.to_string())?;
            serde_json::to_value(result).map_err(|e| e.to_string())
        }
        "orchestrate.resolve" => {
            let policy = match args
                .get("policy")
                .and_then(Value::as_str)
                .unwrap_or("majority_vote")
            {
                "recency" => ResolutionPolicy::Recency,
                "source_priority" => {
                    let ranking = args
                        .get("ranking")
                        .and_then(Value::as_array)
                        .map(|a| a.iter().filter_map(Value::as_u64).map(WorkerId).collect())
                        .unwrap_or_default();
                    ResolutionPolicy::SourcePriority(ranking)
                }
                _ => ResolutionPolicy::MajorityVote,
            };
            Ok(json!({ "resolutions": orch.resolve_all(&policy) }))
        }
        "blackboard.read" => match args.get("key").and_then(Value::as_str) {
            Some(key) => Ok(json!({ "entry": orch.blackboard().read(key) })),
            None => Ok(json!({ "entries": orch.blackboard().snapshot() })),
        },
        "blackboard.write" => {
            let key = args
                .get("key")
                .and_then(Value::as_str)
                .ok_or("missing 'key'")?;
            let value = args.get("value").cloned().ok_or("missing 'value'")?;
            let author = WorkerId(args.get("author").and_then(Value::as_u64).unwrap_or(0));
            let kind = parse_kind(
                args.get("kind")
                    .and_then(Value::as_str)
                    .unwrap_or("finding"),
            );
            let outcome = orch.blackboard().write(key, value, author, kind);
            serde_json::to_value(outcome).map_err(|e| e.to_string())
        }
        "budget.query" => serde_json::to_value(orch.budget_query()).map_err(|e| e.to_string()),
        other => Err(format!("unknown tool: {other}")),
    }
}

fn parse_kind(s: &str) -> ContentKind {
    match s {
        "tool_output" => ContentKind::ToolOutput,
        "decision" => ContentKind::Decision,
        "finding" => ContentKind::Finding,
        "reasoning" => ContentKind::Reasoning,
        _ => ContentKind::Other,
    }
}
