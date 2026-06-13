//! End-to-end integration tests exercising the whole orchestration core through
//! the [`Orchestrator`]: fan-out/fan-in, mandatory dedup, hard budget caps,
//! conflict resolution, blackboard sharing, and deterministic replay.

use std::sync::Arc;

use serde_json::json;

use muster::aggregator::ResolutionPolicy;
use muster::classify::{ContentClass, ContentKind};
use muster::dummy::EchoClient;
use muster::governor::BudgetConfig;
use muster::model::{SubTaskId, TaskResult, WorkerId};
use muster::rate_limiter::RateLimitConfig;
use muster::scheduler::{Orchestrator, OrchestratorConfig};

fn cfg() -> OrchestratorConfig {
    OrchestratorConfig {
        budget: BudgetConfig {
            global_cap: 10_000_000,
            per_worker_cap: 1_000_000,
            soft_threshold: 0.9,
        },
        rate: RateLimitConfig {
            max_concurrency: 8,
            max_requests_per_window: 1_000_000,
            max_tokens_per_window: 1_000_000_000,
            window: std::time::Duration::from_secs(60),
        },
        queue_capacity: 256,
        default_model: "test-model".to_string(),
    }
}

#[tokio::test]
async fn many_distinct_tasks_fan_out_across_workers() {
    let orch = Orchestrator::new(cfg(), Arc::new(EchoClient::new()));
    for _ in 0..4 {
        orch.spawn();
    }

    let mut handles = Vec::new();
    for i in 0..20 {
        let orch = Arc::clone(&orch);
        handles.push(tokio::spawn(async move {
            orch.execute(json!({ "prompt": format!("task-{i}") })).await
        }));
    }
    for h in handles {
        h.await.unwrap().unwrap();
    }

    // 20 distinct prompts => 20 real executions, spread over workers.
    assert_eq!(orch.replay().len(), 20);
    let total_completed: u64 = orch.status().iter().map(|w| w.completed).sum();
    assert_eq!(total_completed, 20);
    orch.shutdown().await;
}

#[tokio::test]
async fn concurrent_identical_submits_execute_once() {
    let orch = Orchestrator::new(cfg(), Arc::new(EchoClient::new()));
    orch.spawn();
    orch.spawn();

    // Fire many identical submissions concurrently; dedup must collapse them to
    // a single execution (in-flight single-flight + cache).
    let mut handles = Vec::new();
    for _ in 0..50 {
        let orch = Arc::clone(&orch);
        handles.push(tokio::spawn(async move {
            orch.execute(json!({ "prompt": "identical" })).await
        }));
    }
    let mut payloads = Vec::new();
    for h in handles {
        payloads.push(h.await.unwrap().unwrap().payload);
    }

    // All 50 callers got the same answer...
    assert!(payloads.iter().all(|p| *p == payloads[0]));
    // ...from exactly one real LLM call.
    assert_eq!(
        orch.replay().len(),
        1,
        "dedup must guarantee no subtask runs twice"
    );
    orch.shutdown().await;
}

#[tokio::test]
async fn budget_hard_cap_rejects_without_overflow() {
    // Global cap below a single task's reservation estimate -> every task is
    // rejected, never silently overflowing.
    let mut c = cfg();
    c.budget = BudgetConfig {
        global_cap: 500,
        per_worker_cap: 500,
        soft_threshold: 0.9,
    };
    let orch = Orchestrator::new(c, Arc::new(EchoClient::new()));
    orch.spawn();

    let r = orch
        .execute(json!({ "prompt": "expensive", "max_output_tokens": 1000 }))
        .await
        .unwrap();
    let err = r
        .payload
        .get("error")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    assert!(
        err.contains("budget"),
        "expected budget rejection, got {r:?}"
    );

    let snap = orch.budget_query();
    assert!(
        snap.global_used <= snap.global_cap,
        "budget must never exceed the hard cap"
    );
    orch.shutdown().await;
}

#[tokio::test]
async fn budget_is_reconciled_to_actual_usage() {
    let orch = Orchestrator::new(cfg(), Arc::new(EchoClient::new()));
    orch.spawn();
    for i in 0..5 {
        orch.execute(json!({ "prompt": format!("q{i}") }))
            .await
            .unwrap();
    }
    let snap = orch.budget_query();
    // After all calls settle, nothing is left reserved (all estimates were
    // reconciled to actual usage) and committed reflects real spend.
    assert_eq!(snap.global_reserved, 0);
    assert!(snap.global_committed > 0);
    assert_eq!(snap.global_committed, orch.replay().total_cost());
    orch.shutdown().await;
}

#[tokio::test]
async fn blackboard_collects_durable_findings() {
    let orch = Orchestrator::new(cfg(), Arc::new(EchoClient::new()));
    orch.spawn();
    orch.execute(json!({ "prompt": "finding one" }))
        .await
        .unwrap();
    orch.execute(json!({ "prompt": "finding two" }))
        .await
        .unwrap();

    // Workers persist durable results to the shared blackboard.
    assert_eq!(orch.blackboard().len(), 2);

    // A direct re-fetchable write is discarded, not stored.
    let out = orch.blackboard().write(
        "dump",
        json!("raw tool output"),
        WorkerId(1),
        ContentKind::ToolOutput,
    );
    assert!(matches!(
        out,
        muster::blackboard::WriteOutcome::Discarded { .. }
    ));
    orch.shutdown().await;
}

#[tokio::test]
async fn aggregator_resolves_ensemble_disagreement() {
    // Simulate an ensemble: several workers answered the SAME subtask
    // differently. Feed those candidates to the aggregator and consolidate.
    let orch = Orchestrator::new(cfg(), Arc::new(EchoClient::new()));
    let mk = |worker: u64, ans: &str| TaskResult {
        subtask_id: SubTaskId(1),
        worker_id: WorkerId(worker),
        payload: json!({ "answer": ans }),
        cost: 100,
        kind: ContentKind::Finding,
        class: ContentClass::Durable,
    };
    orch.aggregator().submit(mk(1, "blue"));
    orch.aggregator().submit(mk(2, "green"));
    orch.aggregator().submit(mk(3, "blue"));

    let conflicts = orch.aggregator().conflicts();
    assert_eq!(conflicts.len(), 1);

    let res = orch
        .resolve(SubTaskId(1), &ResolutionPolicy::MajorityVote)
        .unwrap();
    assert_eq!(res.payload, json!({ "answer": "blue" }));
    assert_eq!(res.provenance.winner, WorkerId(1));
    assert_eq!(res.provenance.agreeing, 2);
    assert_eq!(res.provenance.total, 3);
    assert_eq!(res.cost_total, 300);
}

#[tokio::test]
async fn replay_reproduces_a_run_deterministically() {
    // First run with the echo client, recording every call.
    let orch1 = Orchestrator::new(cfg(), Arc::new(EchoClient::new()));
    orch1.spawn();
    orch1.spawn();
    let prompts = ["alpha", "beta", "gamma", "alpha"]; // note the repeat -> dedup
    let mut first = Vec::new();
    for p in prompts {
        first.push(orch1.execute(json!({ "prompt": p })).await.unwrap().payload);
    }
    orch1.shutdown().await;

    // Rebuild a replay client purely from the recorded log (no echo client) and
    // re-run the identical workload.
    let recorded_json = orch1.replay().to_json().unwrap();
    let log = muster::replay::ReplayLog::from_json(&recorded_json).unwrap();
    let replay_client = Arc::new(log.client());

    let orch2 = Orchestrator::new(cfg(), replay_client);
    orch2.spawn();
    orch2.spawn();
    let mut second = Vec::new();
    for p in prompts {
        second.push(orch2.execute(json!({ "prompt": p })).await.unwrap().payload);
    }
    orch2.shutdown().await;

    assert_eq!(first, second, "replay must reproduce the original outputs");
    // 3 distinct prompts -> 3 recorded calls in the original run.
    assert_eq!(orch1.replay().len(), 3);
}
