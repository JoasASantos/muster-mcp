//! Load test: many workers, a burst of subtasks with heavy repeats, a tight
//! lifetime token budget, and a throttled shared rate limiter.
//!
//! It demonstrates the three hard premises under pressure and prints metrics:
//!   - dedup collapses repeated work to one execution each,
//!   - the shared rate limiter throttles concurrency (workers go Blocked),
//!   - the global token cap rejects once exhausted and is NEVER exceeded.
//!
//! Run with: `cargo run --example stress --release`

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::json;

use muster::governor::BudgetConfig;
use muster::llm::{LlmClient, LlmRequest, LlmResponse, TokenUsage};
use muster::model::WorkerState;
use muster::rate_limiter::RateLimitConfig;
use muster::scheduler::{Orchestrator, OrchestratorConfig};

// ---- workload knobs -------------------------------------------------------
const WORKERS: usize = 12;
const DISTINCT: usize = 50; // distinct subtasks
const REPEATS: usize = 10; // each submitted this many times
const SUBMISSIONS: usize = DISTINCT * REPEATS; // 500 total
const TOKENS_PER_TASK: u32 = 500; // each call's output budget
const GLOBAL_CAP: u64 = 12_000; // lifetime spend ceiling => ~23 affordable
const PER_WORKER_CAP: u64 = 4_000;
const MAX_CONCURRENCY: usize = 4; // shared rate limit < worker count => waiting
const CALL_DELAY: Duration = Duration::from_millis(5);

/// A client that takes real wall-clock time and reports usage ~equal to the
/// requested output budget, so the lifetime token cap actually bites.
struct SlowClient;

#[async_trait]
impl LlmClient for SlowClient {
    async fn complete(&self, req: LlmRequest) -> muster::Result<LlmResponse> {
        tokio::time::sleep(CALL_DELAY).await;
        let output = req.max_output_tokens as u64;
        Ok(LlmResponse {
            content: format!("answer({})", req.prompt),
            usage: TokenUsage {
                input_tokens: (req.prompt.len() as u64) / 4 + 1,
                output_tokens: output,
            },
            model: req.model,
        })
    }
}

#[tokio::main]
async fn main() {
    let cfg = OrchestratorConfig {
        budget: BudgetConfig {
            global_cap: GLOBAL_CAP,
            per_worker_cap: PER_WORKER_CAP,
            soft_threshold: 0.85,
        },
        rate: RateLimitConfig {
            max_concurrency: MAX_CONCURRENCY,
            max_requests_per_window: 1_000_000,
            max_tokens_per_window: 1_000_000_000,
            window: Duration::from_secs(60),
        },
        queue_capacity: 1024,
        default_model: "stress-model".to_string(),
    };

    let orch = Orchestrator::new(cfg, Arc::new(SlowClient));
    for _ in 0..WORKERS {
        orch.spawn();
    }

    // Monitor task: sample the live budget and worker states to prove the hard
    // cap holds and to observe backpressure (Blocked workers).
    let stop = Arc::new(AtomicBool::new(false));
    let peak_used = Arc::new(AtomicU64::new(0));
    let peak_blocked = Arc::new(AtomicU64::new(0));
    let monitor = {
        let orch = Arc::clone(&orch);
        let stop = Arc::clone(&stop);
        let peak_used = Arc::clone(&peak_used);
        let peak_blocked = Arc::clone(&peak_blocked);
        tokio::spawn(async move {
            while !stop.load(Ordering::Relaxed) {
                let used = orch.budget_query().global_used;
                peak_used.fetch_max(used, Ordering::Relaxed);
                let blocked = orch
                    .status()
                    .iter()
                    .filter(|w| w.state == WorkerState::Blocked)
                    .count() as u64;
                peak_blocked.fetch_max(blocked, Ordering::Relaxed);
                tokio::time::sleep(Duration::from_micros(500)).await;
            }
        })
    };

    // Fire the burst: SUBMISSIONS tasks, each one of DISTINCT contents (heavy
    // repetition => heavy dedup).
    let started = Instant::now();
    let mut handles = Vec::with_capacity(SUBMISSIONS);
    for i in 0..SUBMISSIONS {
        let orch = Arc::clone(&orch);
        let n = i % DISTINCT;
        handles.push(tokio::spawn(async move {
            orch.execute(json!({
                "prompt": format!("analyze segment {n}"),
                "max_output_tokens": TOKENS_PER_TASK,
            }))
            .await
        }));
    }

    let mut succeeded = 0u64;
    let mut rejected = 0u64;
    for h in handles {
        let r = h.await.unwrap().unwrap();
        if r.payload.get("error").is_some() {
            rejected += 1;
        } else {
            succeeded += 1;
        }
    }
    let elapsed = started.elapsed();

    stop.store(true, Ordering::Relaxed);
    let _ = monitor.await;

    // ---- report -----------------------------------------------------------
    let qstats = orch.queue().stats();
    let budget = orch.budget_query();
    let executed = orch.replay().len() as u64; // real LLM calls
    let committed = budget.global_committed;
    let peak_used = peak_used.load(Ordering::Relaxed);
    let peak_blocked = peak_blocked.load(Ordering::Relaxed);

    let dedup_collapsed = qstats.cache_hits + qstats.dedup_hits;
    let pct = |num: u64, den: u64| if den == 0 { 0.0 } else { 100.0 * num as f64 / den as f64 };
    // Naive cost if every duplicate of a SUCCESSFUL distinct task had re-run.
    let avg_cost = committed.checked_div(executed).unwrap_or(0);
    let naive = avg_cost * (succeeded.saturating_mul(REPEATS as u64).min(SUBMISSIONS as u64));

    println!("\n===================== MUSTER LOAD TEST =====================");
    println!(
        "workers={WORKERS}  distinct={DISTINCT}  submissions={SUBMISSIONS}  tokens/task={TOKENS_PER_TASK}"
    );
    println!(
        "caps: global={GLOBAL_CAP}  per_worker={PER_WORKER_CAP}  rate_concurrency={MAX_CONCURRENCY}"
    );
    println!("------------------------------------------------------------");

    println!("DEDUP");
    println!("  submitted ............ {}", qstats.submitted);
    println!("  reached queue ........ {} (distinct work)", qstats.enqueued);
    println!(
        "  collapsed by dedup ... {} ({:.1}%)  [in-flight {} + cached {}]",
        dedup_collapsed,
        pct(dedup_collapsed, qstats.submitted),
        qstats.dedup_hits,
        qstats.cache_hits
    );

    println!("EXECUTION");
    println!("  real LLM calls ....... {executed}");
    println!("  succeeded ............ {succeeded}");
    println!("  rejected (budget) .... {rejected}");

    println!("TOKEN ECONOMY");
    println!("  spent (committed) .... {committed} tokens");
    println!(
        "  naive w/o dedup ~..... {naive} tokens  => ~{:.0}% saved by dedup",
        pct(naive.saturating_sub(committed), naive.max(1))
    );

    println!("BUDGET GUARANTEE");
    println!("  global cap ........... {GLOBAL_CAP}");
    println!("  peak observed used ... {peak_used}");
    println!("  final committed ...... {committed}");
    let held = peak_used <= GLOBAL_CAP;
    println!(
        "  HARD CAP {} (peak {} {} cap {})",
        if held { "HELD ✓" } else { "BREACHED ✗" },
        peak_used,
        if held { "<=" } else { ">" },
        GLOBAL_CAP
    );

    println!("BACKPRESSURE");
    println!(
        "  peak workers Blocked . {peak_blocked} / {WORKERS}  (rate limit = {MAX_CONCURRENCY} concurrent)"
    );

    println!("FAN-OUT (completed per worker)");
    let mut line = String::from("  ");
    for w in orch.status() {
        line.push_str(&format!("w{}={} ", w.id.0, w.completed));
    }
    println!("{line}");

    println!("------------------------------------------------------------");
    println!("wall-clock: {:.2?}", elapsed);
    println!("============================================================\n");

    assert!(held, "INVARIANT VIOLATED: budget exceeded the hard cap");
    orch.shutdown().await;
}
