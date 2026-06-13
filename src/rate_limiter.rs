//! Rate Limiter — a single shared guard against API limits.
//!
//! The limiter is *shared across all workers, not per worker* (per the spec): a
//! fleet of agents must collectively stay under the provider's request- and
//! token-per-window ceilings. Two mechanisms compose:
//!
//! - a [`Semaphore`] bounding **concurrent in-flight requests**, and
//! - a fixed **window** bounding requests-per-window and tokens-per-window.
//!
//! [`acquire`](RateLimiter::acquire) returns a [`RatePermit`] once both allow
//! the call. The concurrency permit is released when the permit is dropped; the
//! window counters are consumed for the remainder of the window (rate is a flow,
//! not a pool you give back).

use std::sync::{Arc, Mutex};

use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::time::{Duration, Instant};

/// Configuration for the shared limiter.
#[derive(Debug, Clone, Copy)]
pub struct RateLimitConfig {
    /// Maximum requests in flight at once across all workers.
    pub max_concurrency: usize,
    /// Maximum requests admitted per window.
    pub max_requests_per_window: u64,
    /// Maximum tokens admitted per window.
    pub max_tokens_per_window: u64,
    /// Window length.
    pub window: Duration,
}

impl Default for RateLimitConfig {
    fn default() -> Self {
        RateLimitConfig {
            max_concurrency: 8,
            max_requests_per_window: 60,
            max_tokens_per_window: 100_000,
            window: Duration::from_secs(60),
        }
    }
}

#[derive(Debug)]
struct Window {
    start: Instant,
    requests_used: u64,
    tokens_used: u64,
}

/// Shared rate limiter. Construct with [`RateLimiter::new`]; share as `Arc`.
#[derive(Debug)]
pub struct RateLimiter {
    cfg: RateLimitConfig,
    concurrency: Arc<Semaphore>,
    window: Mutex<Window>,
}

impl RateLimiter {
    pub fn new(cfg: RateLimitConfig) -> Arc<Self> {
        let concurrency = Arc::new(Semaphore::new(cfg.max_concurrency));
        Arc::new(RateLimiter {
            cfg,
            concurrency,
            window: Mutex::new(Window {
                start: Instant::now(),
                requests_used: 0,
                tokens_used: 0,
            }),
        })
    }

    /// Acquire permission to make one request that is expected to cost
    /// `est_tokens`. Waits (yielding to the runtime) until both the concurrency
    /// limit and the windowed request/token limits admit the call.
    pub async fn acquire(&self, est_tokens: u64) -> RatePermit {
        // 1. Concurrency gate. Cloned semaphore -> owned permit so the guard is
        //    self-contained.
        let permit = Arc::clone(&self.concurrency)
            .acquire_owned()
            .await
            .expect("rate limiter semaphore is never closed");

        // 2. Windowed request/token gate.
        loop {
            let wait = {
                let mut w = self.window.lock().unwrap();
                let now = Instant::now();
                if now.duration_since(w.start) >= self.cfg.window {
                    w.start = now;
                    w.requests_used = 0;
                    w.tokens_used = 0;
                }

                let fits_requests = w.requests_used < self.cfg.max_requests_per_window;
                // A single call larger than the whole window budget would never
                // "fit"; allow it through on a fresh window to avoid deadlock.
                let fits_tokens = w.tokens_used + est_tokens <= self.cfg.max_tokens_per_window
                    || w.tokens_used == 0;

                if fits_requests && fits_tokens {
                    w.requests_used += 1;
                    w.tokens_used += est_tokens;
                    None
                } else {
                    Some(self.cfg.window - now.duration_since(w.start))
                }
            };

            match wait {
                None => return RatePermit { _permit: permit },
                Some(d) => tokio::time::sleep(d).await,
            }
        }
    }

    /// Number of concurrency slots currently free (diagnostics).
    pub fn available_concurrency(&self) -> usize {
        self.concurrency.available_permits()
    }
}

/// Held for the duration of a rate-limited request. Releases the concurrency
/// slot on drop.
#[derive(Debug)]
pub struct RatePermit {
    _permit: OwnedSemaphorePermit,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn windowed_token_limit_throttles() {
        let rl = RateLimiter::new(RateLimitConfig {
            max_concurrency: 100,
            max_requests_per_window: 1000,
            max_tokens_per_window: 100,
            window: Duration::from_secs(1),
        });

        // First call consumes the whole token window.
        let _p = rl.acquire(100).await;

        // Second call must wait for the window to roll over.
        let start = Instant::now();
        let _p2 = rl.acquire(100).await;
        assert!(
            start.elapsed() >= Duration::from_secs(1),
            "second call should have waited a full window"
        );
    }

    #[tokio::test]
    async fn concurrency_is_bounded() {
        let rl = RateLimiter::new(RateLimitConfig {
            max_concurrency: 2,
            max_requests_per_window: 1000,
            max_tokens_per_window: 1_000_000,
            window: Duration::from_secs(60),
        });
        let _a = rl.acquire(1).await;
        let _b = rl.acquire(1).await;
        assert_eq!(rl.available_concurrency(), 0);
    }
}
