//! Minimal end-to-end usage of the Muster core as a linkable crate.
//!
//! Run with: `cargo run --example basic`

use std::sync::Arc;

use serde_json::json;
use muster::aggregator::ResolutionPolicy;
use muster::dummy::EchoClient;
use muster::scheduler::{Orchestrator, OrchestratorConfig};

#[tokio::main]
async fn main() {
    // Build the core with an injected LLM client (here: the deterministic echo
    // client; swap in a real provider in production).
    let orch = Orchestrator::new(OrchestratorConfig::default(), Arc::new(EchoClient::new()));

    // Fan out: spawn a small fleet of workers.
    for _ in 0..4 {
        orch.spawn();
    }

    // Submit a batch of subtasks. Identical payloads are deduplicated — the
    // repeated "explain dedup" runs only once.
    let prompts = [
        "explain the token governor",
        "explain the rate limiter",
        "explain dedup",
        "explain dedup",
        "explain the aggregator",
    ];
    let mut handles = Vec::new();
    for p in prompts {
        let orch = Arc::clone(&orch);
        handles.push(tokio::spawn(async move {
            orch.execute(json!({ "prompt": p })).await
        }));
    }
    for h in handles {
        let r = h.await.unwrap().unwrap();
        println!("worker {} -> {}", r.worker_id, r.payload);
    }

    // Inspect what happened.
    let budget = orch.budget_query();
    println!(
        "\nbudget: {} / {} tokens committed across {} workers (reserved now: {})",
        budget.global_committed,
        budget.global_cap,
        budget.workers.len(),
        budget.global_reserved
    );
    println!(
        "queue stats: {:?}  |  real LLM calls recorded: {}",
        orch.queue().stats(),
        orch.replay().len()
    );

    // Consolidate any collected results (no conflicts here since each subtask ran
    // once, but this is where ensemble voting/priority/recency would resolve).
    let resolutions = orch.resolve_all(&ResolutionPolicy::MajorityVote);
    println!("resolved {} subtasks", resolutions.len());

    orch.shutdown().await;
}
