//! One in-flight deep check per local core. HTTP headers and gRPC status are
//! rendered by each caller after the shared scheduler check completes.

use std::sync::Mutex;
use std::time::Duration;

use futures::future::{BoxFuture, FutureExt, WeakShared};

use super::{CoreError, HealthStatus};

type ProbeResult = Result<HealthStatus, CoreError>;

#[derive(Default)]
pub(super) struct HealthProbes {
    // Only callers own the future. Dropping one waiter leaves the others
    // running. Dropping the last waiter immediately retires the runtime call,
    // even while it is blocked on intake. No detached task or result cache.
    current: Mutex<Option<WeakShared<BoxFuture<'static, ProbeResult>>>>,
}

impl HealthProbes {
    pub(super) async fn check(
        &self,
        timeout: Duration,
        probe: impl Future<Output = ProbeResult> + Send + 'static,
    ) -> ProbeResult {
        if timeout.is_zero() {
            return Ok(HealthStatus::Stalled);
        }
        let shared = {
            let mut current = self.current.lock().unwrap();
            match current.as_ref().and_then(WeakShared::upgrade) {
                Some(running) if running.peek().is_none() => running,
                _ => {
                    // Include admission in the deadline. Later arrivals cannot
                    // keep a stuck probe alive by extending its deadline.
                    let running = async move {
                        tokio::time::timeout(timeout, probe)
                            .await
                            .unwrap_or(Ok(HealthStatus::Stalled))
                    }
                    .boxed()
                    .shared();
                    *current = running.downgrade();
                    running
                }
            }
        };
        // A caller with a shorter budget may leave without cancelling peers.
        tokio::time::timeout(timeout, shared)
            .await
            .unwrap_or(Ok(HealthStatus::Stalled))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::pending;
    use tokio::sync::oneshot;

    #[tokio::test]
    async fn disconnect_and_short_deadline_do_not_retire_another_waiters_check() {
        let checks = HealthProbes::default();
        let budget = Duration::from_secs(2);
        let (tx, rx) = oneshot::channel();
        let mut first = Box::pin(checks.check(budget, async move { rx.await.unwrap() }));
        let mut other = Box::pin(checks.check(budget, async { panic!("duplicate probe") }));
        assert!(futures::poll!(&mut first).is_pending());
        assert!(futures::poll!(&mut other).is_pending());
        drop(first);
        let impatient = checks.check(Duration::from_millis(5), async {
            panic!("duplicate probe")
        });
        assert_eq!(impatient.await.unwrap(), HealthStatus::Stalled);
        tx.send(Ok(HealthStatus::Healthy)).unwrap();
        assert_eq!(other.await.unwrap(), HealthStatus::Healthy);
    }

    #[tokio::test]
    async fn independent_ranks_and_last_waiter_drop_leave_no_cached_success() {
        let left = HealthProbes::default();
        let right = HealthProbes::default();
        let budget = Duration::from_secs(2);
        let (tx, rx) = oneshot::channel::<ProbeResult>();
        let mut slow = Box::pin(left.check(budget, async move { rx.await.unwrap() }));
        assert!(futures::poll!(&mut slow).is_pending());
        assert_eq!(
            right
                .check(budget, async { Ok(HealthStatus::Healthy) })
                .await
                .unwrap(),
            HealthStatus::Healthy
        );
        drop(slow);
        assert!(tx.is_closed());
        assert_eq!(
            left.check(Duration::from_millis(5), pending())
                .await
                .unwrap(),
            HealthStatus::Stalled
        );
        assert_eq!(
            left.check(budget, async { Ok(HealthStatus::Healthy) })
                .await
                .unwrap(),
            HealthStatus::Healthy
        );
    }
}
