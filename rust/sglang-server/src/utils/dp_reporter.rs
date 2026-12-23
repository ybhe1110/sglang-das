//! One latest-value slot per HTTP owner; never performs I/O on the scheduler.
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde_json::Value;
use tokio::sync::watch;

use crate::api_server::core::CoreHandle;
use crate::api_server::core::dp_registry::{
    DpConfig, GroupView, Lease, Registration, Report, validate_load,
};

/// Without SHM (multi-node attention DP) retain just this listener's
/// latest SGLang msgpack snapshot. Readers never extend its lifetime.
#[derive(Clone, Debug, Default)]
pub(crate) struct HttpSnapshot {
    latest: Arc<std::sync::Mutex<Option<(Instant, bytes::Bytes)>>>,
}

impl HttpSnapshot {
    const TTL: Duration = Duration::from_secs(5);

    pub fn publish(&self, data: &[u8]) -> Result<(), &'static str> {
        if data.is_empty() || data.len() > crate::api_server::core::dp_registry::MAX_LOAD_BYTES {
            return Err("invalid HTTP load snapshot length");
        }
        let payload = bytes::Bytes::copy_from_slice(data);
        *self.latest.lock().unwrap() = Some((Instant::now(), payload));
        Ok(())
    }

    pub fn read(&self) -> Option<bytes::Bytes> {
        let guard = self.latest.lock().unwrap();
        let (at, bytes) = guard.as_ref()?;
        (at.elapsed() < Self::TTL).then(|| bytes.clone())
    }
}

#[test]
fn http_snapshot_does_not_refresh_on_read() {
    let slot = HttpSnapshot::default();
    assert!(slot.read().is_none());
    slot.publish(b"one").unwrap();
    slot.publish(b"two").unwrap();
    assert_eq!(slot.read().unwrap(), &b"two"[..]);
    slot.latest.lock().unwrap().as_mut().unwrap().0 -= HttpSnapshot::TTL;
    assert!(slot.read().is_none());
}

#[derive(Clone)]
pub struct Sample {
    seq: u64,
    taken: Instant,
    load: Value,
}

pub struct SampleSlot {
    config: DpConfig,
    sequence: AtomicU64,
    latest: watch::Sender<Option<Arc<Sample>>>,
}

impl SampleSlot {
    pub fn new(config: DpConfig) -> Arc<Self> {
        let (latest, _) = watch::channel(None);
        Arc::new(Self {
            config,
            sequence: AtomicU64::new(0),
            latest,
        })
    }

    pub fn publish(&self, bytes: &[u8], sample_age_ms: u64) -> Result<(), String> {
        if bytes.len() > super::super::api_server::core::dp_registry::MAX_LOAD_BYTES {
            return Err("load sample is too large".into());
        }
        let load = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        validate_load(&load, &self.config.member.key)?;
        if sample_age_ms >= self.config.sample_ttl_ms {
            return Ok(());
        }
        self.latest.send_replace(Some(Arc::new(Sample {
            seq: self.sequence.fetch_add(1, Ordering::Relaxed) + 1,
            taken: Instant::now() - Duration::from_millis(sample_age_ms),
            load,
        })));
        Ok(())
    }

    async fn registration(&self, client: &reqwest::Client) -> Result<Lease, String> {
        let base = self.config.collector_url.trim_end_matches('/');
        let view: GroupView =
            response(client.get(format!("{base}/v1/dp_state")).send().await).await?;
        if view.schema_version != 1 || view.group_id != self.config.group_id {
            return Err("collector group mismatch".into());
        }
        let body = Registration {
            group_id: self.config.group_id.clone(),
            collector_epoch: view.collector_epoch,
            deployment_revision: view.deployment_revision,
            member: self.config.member.clone(),
            source_instance_id: self.config.source_instance_id.clone(),
        };
        response(
            client
                .post(format!("{base}/internal/dp_members"))
                .json(&body)
                .send()
                .await,
        )
        .await
    }

    async fn send(
        &self,
        client: &reqwest::Client,
        lease: &Lease,
        sample: &Sample,
        draining: bool,
    ) -> Result<(), String> {
        let body = Report {
            group_id: self.config.group_id.clone(),
            collector_epoch: lease.collector_epoch.clone(),
            member: self.config.member.key.clone(),
            source_instance_id: self.config.source_instance_id.clone(),
            membership_token: lease.membership_token.clone(),
            sample_seq: sample.seq + u64::from(draining),
            sample_age_ms: sample.taken.elapsed().as_millis().min(u64::MAX as u128) as u64,
            load: sample.load.clone(),
            draining,
        };
        let _: Value = response(
            client
                .put(format!(
                    "{}/internal/dp_reports",
                    self.config.collector_url.trim_end_matches('/')
                ))
                .json(&body)
                .send()
                .await,
        )
        .await?;
        Ok(())
    }

    pub async fn run(self: Arc<Self>, core: CoreHandle, shutdown: flume::Receiver<()>) {
        let client = match reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_millis(self.config.request_timeout_ms))
            .pool_max_idle_per_host(1)
            .build()
        {
            Ok(client) => client,
            Err(error) => {
                tracing::error!(%error, "DP reporter client failed");
                return;
            }
        };
        let mut lease: Option<(Lease, Instant)> = None;
        let mut accepted = 0;
        let mut delay = self.config.sample_interval_ms;
        loop {
            tokio::select! {
                _ = shutdown.recv_async() => {
                    let sample = self.latest.borrow().clone();
                    if let (Some((lease, _)), Some(sample)) = (&lease, sample) {
                        let _ = self.send(&client, lease, &sample, true).await;
                    }
                    break;
                }
                _ = tokio::time::sleep(Duration::from_millis(delay)) => {}
            }
            let result = async {
                if lease
                    .as_ref()
                    .is_none_or(|(_, until)| Instant::now() >= *until)
                {
                    let started = Instant::now();
                    let next = self.registration(&client).await?;
                    if lease.as_ref().is_none_or(|(old, _)| {
                        old.collector_epoch != next.collector_epoch
                            || old.membership_token != next.membership_token
                    }) {
                        accepted = 0;
                    }
                    let renew_at = started + Duration::from_millis(next.registration_ttl_ms / 2);
                    lease = Some((next, renew_at));
                }
                let sample = self.latest.borrow().clone();
                if let Some(sample) = sample {
                    if core.is_ready()
                        && sample.seq > accepted
                        && sample.taken.elapsed().as_millis()
                            + (self.config.transport_budget_ms as u128)
                            < self.config.sample_ttl_ms as u128
                    {
                        self.send(&client, &lease.as_ref().unwrap().0, &sample, false)
                            .await?;
                        accepted = sample.seq;
                    }
                }
                Ok::<_, String>(())
            }
            .await;
            match result {
                Ok(()) => delay = self.config.sample_interval_ms,
                Err(error) => {
                    if delay == self.config.sample_interval_ms {
                        tracing::warn!(%error, "DP publication unavailable; samples retain their original age");
                    }
                    lease = None;
                    delay = delay
                        .saturating_mul(2)
                        .min(2000)
                        .max(self.config.sample_interval_ms);
                }
            }
        }
    }
}

async fn response<T: DeserializeOwned>(
    r: Result<reqwest::Response, reqwest::Error>,
) -> Result<T, String> {
    let mut r = r
        .map_err(|e| e.to_string())?
        .error_for_status()
        .map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    while let Some(chunk) = r.chunk().await.map_err(|e| e.to_string())? {
        if bytes.len() + chunk.len() > 16 * 1024 * 1024 {
            return Err("collector response too large".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_server::core::dp_registry::tests::{config, load};

    #[test]
    fn coalesces_without_consumers_and_drops_expired_scheduler_samples() {
        let config = config();
        let bytes = serde_json::to_vec(&load(&config.member.key)).unwrap();
        let slot = SampleSlot::new(config);
        for _ in 0..1000 {
            slot.publish(&bytes, 0).unwrap();
        }
        assert_eq!(slot.latest.borrow().as_ref().unwrap().seq, 1000);
        slot.publish(&bytes, 5000).unwrap();
        assert_eq!(slot.latest.borrow().as_ref().unwrap().seq, 1000);
        assert!(slot.publish(b"{}", 0).is_err());
        assert_eq!(slot.latest.borrow().as_ref().unwrap().seq, 1000);
    }
}
