//! Scheduler-published diagnostics. Discovery never submits scheduler work.
use crate::message::info::InternalState;
use std::sync::RwLock;
use std::time::{Duration, Instant};

#[derive(Debug, Default)]
pub struct RuntimeStateCache {
    latest: RwLock<Option<(Instant, InternalState)>>,
}

impl RuntimeStateCache {
    pub fn publish(&self, bytes: &[u8], age_ms: u64) -> Result<(), String> {
        if bytes.len() > 256 * 1024 || age_ms > 300_000 {
            return Err("runtime state exceeds bounds".into());
        }
        let state: InternalState = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        let taken = Instant::now()
            .checked_sub(Duration::from_millis(age_ms))
            .ok_or("invalid state age")?;
        let mut latest = self
            .latest
            .write()
            .map_err(|_| "runtime state lock poisoned")?;
        if latest.as_ref().is_none_or(|(old, _)| *old <= taken) {
            *latest = Some((taken, state));
        }
        Ok(())
    }

    pub(crate) fn snapshot(&self, ttl_ms: u64) -> (Vec<InternalState>, serde_json::Value) {
        let latest = self.latest.read().unwrap();
        match latest.as_ref() {
            None => (
                vec![],
                serde_json::json!({"available":false,"status":"warming","age_ms":null,"ttl_ms":ttl_ms}),
            ),
            Some((taken, state)) => {
                let age = taken.elapsed().as_millis().min(u64::MAX as u128) as u64;
                (
                    vec![state.clone()],
                    serde_json::json!({"available":true,"status":if age<ttl_ms {"fresh"} else {"stale"},"age_ms":age,"ttl_ms":ttl_ms}),
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_preserves_state_and_marks_age_without_scheduler_io() {
        let cache = RuntimeStateCache::default();
        assert!(cache.snapshot(100).0.is_empty());
        cache
            .publish(
                br#"{"last_gen_throughput":17.0,"rust_server_startup_time":{"tokenizer_e2e":12}}"#,
                200,
            )
            .unwrap();
        let (state, meta) = cache.snapshot(100);
        assert_eq!(state[0].last_gen_throughput, Some(17.0));
        assert_eq!(meta["status"], "stale");
        assert!(state[0].rust_server_startup_time.is_some());
        cache
            .publish(br#"{"last_gen_throughput":1.0}"#, 1000)
            .unwrap();
        assert_eq!(cache.snapshot(100).0[0].last_gen_throughput, Some(17.0));
        assert!(cache.publish(b"{}", 300001).is_err());
    }
}
