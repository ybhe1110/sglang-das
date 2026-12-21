//! Direct-rank identity and a single scheduler-owned latest sample.
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

use crate::api_server::core::dp_registry::{MAX_LOAD_BYTES, MemberKey, validate_load};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sglang_api_types::loadmonitor::v2 as wire;
use tokio::sync::watch;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RoutingIdentity {
    pub group_id: String,
    pub engine_id: String,
    pub engine_generation: String,
    pub role: String,
    pub global_dp_rank: u32,
    pub source_instance_id: String,
    pub http_address: String,
    pub grpc_address: String,
    pub bootstrap_address: Option<String>,
}

impl RoutingIdentity {
    pub fn wire(&self) -> wire::MemberIdentity {
        wire::MemberIdentity {
            group_id: self.group_id.clone(),
            engine_id: self.engine_id.clone(),
            engine_generation: self.engine_generation.clone(),
            role: self.role.clone(),
            global_dp_rank: self.global_dp_rank,
            source_instance_id: self.source_instance_id.clone(),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoutingConfig {
    pub identity: RoutingIdentity,
    pub dp_listeners: Vec<RoutingIdentity>,
    pub sample_interval_ms: u64,
    pub sample_ttl_ms: u64,
    pub max_subscribers: usize,
    #[serde(skip)]
    pub engine_ready: Arc<AtomicBool>,
    #[serde(skip)]
    pub runtime_state: Arc<super::runtime_state::RuntimeStateCache>,
}

impl RoutingConfig {
    /// Shared HTTP/gRPC rule: explicit P selection wins over room modulo.
    pub(crate) fn check_pd_ranks(
        &self,
        rank: Option<i64>,
        prefill_rank: Option<i64>,
    ) -> Result<(), String> {
        let own = i64::from(self.identity.global_dp_rank);
        if rank.is_some_and(|rank| rank != own) {
            return Err("routed_dp_rank does not match ingress rank".into());
        }
        let prefill =
            prefill_rank.ok_or("direct-rank PD requests require disagg_prefill_dp_rank")?;
        if prefill < 0 || (self.identity.role == "prefill" && prefill != own) {
            return Err("invalid selected prefill rank".into());
        }
        Ok(())
    }

    pub(crate) fn check_prefill_instance(&self, instance: Option<&str>) -> Result<(), String> {
        crate::message::request::validate_prefill_instance(instance).map_err(|e| e.to_string())?;
        // Older gateways select a P rank without carrying its process identity.
        // Keep absence as None through IPC/recompute; never invent or refresh
        // an identity. Explicit identities still fence requests on P restart.
        let Some(instance) = instance else {
            return Ok(());
        };
        if self.identity.role == "prefill" && instance != self.identity.source_instance_id {
            return Err("disagg_prefill_instance_id does not match the selected P process".into());
        }
        Ok(())
    }

    pub fn validate(&self, args: &crate::message::config::ServerArgs) -> Result<(), String> {
        if args.dp_state.is_some() || args.grpc_port.is_none() {
            return Err("direct routing excludes collector mode and requires gRPC".into());
        }
        let role = match args.disaggregation_mode {
            crate::message::config::DisaggregationMode::Prefill => "prefill",
            crate::message::config::DisaggregationMode::Decode => "decode",
            _ => return Err("direct routing requires a P/D listener".into()),
        };
        if !(10..self.sample_ttl_ms).contains(&self.sample_interval_ms)
            || self.sample_interval_ms > self.sample_ttl_ms / 2
            || self.sample_ttl_ms > 300_000
            || !(1..=1024).contains(&self.max_subscribers)
            || self.dp_listeners.is_empty()
            || self.dp_listeners.len() > 4096
        {
            return Err("invalid direct routing bounds".into());
        }
        let mut ranks = std::collections::BTreeSet::new();
        let mut addresses = std::collections::BTreeSet::new();
        for member in &self.dp_listeners {
            for id in [
                &member.group_id,
                &member.engine_id,
                &member.engine_generation,
                &member.source_instance_id,
            ] {
                if id.is_empty()
                    || id.len() > 256
                    || id.chars().any(|c| c.is_control() || c.is_whitespace())
                {
                    return Err("invalid routing identity".into());
                }
            }
            if member.group_id != self.identity.group_id
                || member.engine_id != self.identity.engine_id
                || member.engine_generation != self.identity.engine_generation
                || member.role != role
                || !ranks.insert(member.global_dp_rank)
            {
                return Err("inconsistent Engine directory".into());
            }
            for address in [&member.http_address, &member.grpc_address] {
                let parsed: std::net::SocketAddr =
                    address.parse().map_err(|_| "invalid routing address")?;
                if parsed.port() == 0
                    || parsed.ip().is_unspecified()
                    || parsed.ip().is_multicast()
                    || !addresses.insert(parsed)
                {
                    return Err("unreachable or overlapping routing address".into());
                }
            }
            let bootstrap = (role == "prefill").then_some(&member.http_address);
            if member.bootstrap_address.as_ref() != bootstrap {
                return Err("bootstrap must name the P listener".into());
            }
        }
        if ranks.iter().copied().ne(0..self.dp_listeners.len() as u32)
            || !self.dp_listeners.contains(&self.identity)
        {
            return Err("incomplete Engine directory".into());
        }
        args.check_ingress_rank(Some(self.identity.global_dp_rank.into()))?;
        Ok(())
    }

    pub fn ready(&self) -> bool {
        self.engine_ready.load(Ordering::Acquire)
    }
}

#[derive(Clone)]
pub struct Sample {
    pub seq: u64,
    pub tick_ms: u64,
    pub taken: Instant,
    pub load: wire::Load,
    // Retain the validated scheduler payload for HTTP, including optional sections.
    pub scheduler_load: Value,
}

pub struct SampleSlot {
    pub config: RoutingConfig,
    origin: Instant,
    pub latest: watch::Sender<Option<Arc<Sample>>>,
    pub subscribers: Arc<tokio::sync::Semaphore>,
}

impl SampleSlot {
    pub fn new(config: RoutingConfig) -> Arc<Self> {
        let (latest, _) = watch::channel(None);
        let subscribers = Arc::new(tokio::sync::Semaphore::new(config.max_subscribers));
        Arc::new(Self {
            config,
            origin: Instant::now(),
            latest,
            subscribers,
        })
    }

    pub fn serving_state(&self, core_ready: bool, age_ms: Option<u64>) -> wire::ServingState {
        if !self.config.ready() || !core_ready {
            wire::ServingState::Warming
        } else if age_ms.is_some_and(|age| age < self.config.sample_ttl_ms) {
            wire::ServingState::Ready
        } else {
            wire::ServingState::Stale
        }
    }

    pub fn tick_ms(&self) -> u64 {
        self.origin.elapsed().as_millis().min(u64::MAX as u128) as u64
    }

    pub fn publish(&self, bytes: &[u8], age_ms: u64) -> Result<(), String> {
        if bytes.len() > MAX_LOAD_BYTES {
            return Err("load sample exceeds limit".into());
        }
        let value: Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        let identity = &self.config.identity;
        validate_load(
            &value,
            &MemberKey {
                engine_id: identity.engine_id.clone(),
                role: identity.role.clone(),
                global_dp_rank: identity.global_dp_rank,
            },
        )?;
        let age = Duration::from_millis(age_ms);
        let now = Instant::now();
        if age_ms >= self.config.sample_ttl_ms || age > now.duration_since(self.origin) {
            return Ok(());
        }
        let taken = now - age;
        let count = |name: &str| -> Result<u64, String> {
            value
                .get(name)
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("missing/invalid load field {name}"))
        };
        let optional_count = |name: &str| -> Result<Option<u64>, String> {
            value
                .get(name)
                .map(|v| {
                    v.as_u64()
                        .ok_or_else(|| format!("invalid optional load field {name}"))
                })
                .transpose()
        };
        let load = wire::Load {
            num_running_reqs: count("num_running_reqs")?,
            num_waiting_reqs: count("num_waiting_reqs")?,
            num_waiting_uncached_tokens: count("num_waiting_uncached_tokens")?,
            num_used_tokens: count("num_used_tokens")?,
            num_total_tokens: count("num_total_tokens")?,
            max_total_num_tokens: count("max_total_num_tokens")?,
            max_running_requests: count("max_running_requests")?,
            total_prefill_uncached_tokens: optional_count("total_prefill_uncached_tokens")?,
            total_prefill_busy_us: optional_count("total_prefill_busy_us")?,
            scheduler_load_json: bytes.to_vec(),
        };
        // Serialize sequence assignment with publication; concurrent publishers
        // cannot replace a newer sample with an older sequence.
        let mut overflow = false;
        self.latest.send_modify(|latest| {
            let Some(seq) = latest
                .as_ref()
                .map_or(Some(1), |sample| sample.seq.checked_add(1))
            else {
                overflow = true;
                return;
            };
            if latest
                .as_ref()
                .is_some_and(|previous| previous.taken > taken)
            {
                return;
            }
            *latest = Some(Arc::new(Sample {
                seq,
                tick_ms: taken.duration_since(self.origin).as_millis() as u64,
                taken,
                load,
                scheduler_load: value,
            }));
        });
        if overflow {
            return Err("sample sequence exhausted; restart with a new instance identity".into());
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn config(http: std::net::SocketAddr, grpc: std::net::SocketAddr) -> RoutingConfig {
        let identity = RoutingIdentity {
            group_id: "pool".into(),
            engine_id: "decode-0".into(),
            engine_generation: "launch-1".into(),
            role: "decode".into(),
            global_dp_rank: 0,
            source_instance_id: "process-1".into(),
            http_address: http.to_string(),
            grpc_address: grpc.to_string(),
            bootstrap_address: None,
        };
        RoutingConfig {
            dp_listeners: vec![identity.clone()],
            identity,
            sample_interval_ms: 10,
            sample_ttl_ms: 120,
            max_subscribers: 1,
            engine_ready: Arc::new(AtomicBool::new(false)),
            runtime_state: Default::default(),
        }
    }

    pub fn sample() -> Vec<u8> {
        serde_json::to_vec(&crate::api_server::core::dp_registry::tests::load(
            &MemberKey {
                engine_id: "decode-0".into(),
                role: "decode".into(),
                global_dp_rank: 0,
            },
        ))
        .unwrap()
    }

    #[test]
    fn optional_prefill_identity_preserves_explicit_restart_fencing() {
        let mut cfg = config(
            "127.0.0.1:30000".parse().unwrap(),
            "127.0.0.1:31000".parse().unwrap(),
        );
        assert!(cfg.check_prefill_instance(None).is_ok());
        assert!(cfg.check_prefill_instance(Some("p-original")).is_ok());
        assert!(cfg.check_pd_ranks(Some(0), Some(3)).is_ok());
        assert!(cfg.check_pd_ranks(Some(0), None).is_err());
        assert!(cfg.check_pd_ranks(Some(1), Some(3)).is_err());
        assert!(cfg.check_pd_ranks(Some(0), Some(-1)).is_err());
        for bad in ["", "p\r\ninjected:yes", "p space", "非ASCII"] {
            assert!(cfg.check_prefill_instance(Some(bad)).is_err());
        }
        cfg.identity.role = "prefill".into();
        assert!(cfg.check_prefill_instance(None).is_ok());
        assert!(cfg.check_pd_ranks(Some(0), Some(3)).is_err());
        assert!(cfg.check_pd_ranks(Some(0), Some(0)).is_ok());
        cfg.identity.source_instance_id = "p-original".into();
        assert!(cfg.check_prefill_instance(Some("p-original")).is_ok());
        cfg.identity.source_instance_id = "p-replacement".into();
        assert!(cfg.check_prefill_instance(Some("p-original")).is_err());
        assert!(cfg.check_prefill_instance(None).is_ok());
        assert!(cfg.check_prefill_instance(Some(&"x".repeat(257))).is_err());
    }

    #[test]
    fn expired_and_invalid_samples_cannot_advance_the_sequence() {
        let slot = SampleSlot::new(config(
            "127.0.0.1:30000".parse().unwrap(),
            "127.0.0.1:31000".parse().unwrap(),
        ));
        slot.publish(&sample(), 0).unwrap();
        let first = slot.latest.borrow().as_ref().unwrap().clone();
        slot.publish(&sample(), 120).unwrap();
        let mut wrong: Value = serde_json::from_slice(&sample()).unwrap();
        wrong["dp_rank"] = 1.into();
        assert!(
            slot.publish(&serde_json::to_vec(&wrong).unwrap(), 0)
                .is_err()
        );
        let still = slot.latest.borrow().as_ref().unwrap().clone();
        assert_eq!(still.seq, first.seq);
        assert_eq!(still.taken, first.taken);
        // Identical values from a genuine new sampling call are a new sample.
        slot.publish(&sample(), 0).unwrap();
        assert_eq!(slot.latest.borrow().as_ref().unwrap().seq, 2);
    }

    #[test]
    fn directory_rejects_cross_rank_http_grpc_overlap() {
        let mut config = config(
            "127.0.0.1:30000".parse().unwrap(),
            "127.0.0.1:30001".parse().unwrap(),
        );
        let mut other = config.identity.clone();
        other.global_dp_rank = 1;
        other.http_address = "127.0.0.1:30001".into();
        other.grpc_address = "127.0.0.1:30002".into();
        config.dp_listeners.push(other);
        let args = crate::message::config::ServerArgs {
            grpc_port: Some(30001),
            disaggregation_mode: crate::message::config::DisaggregationMode::Decode,
            ..Default::default()
        };
        assert!(config.validate(&args).unwrap_err().contains("overlapping"));
    }
}
