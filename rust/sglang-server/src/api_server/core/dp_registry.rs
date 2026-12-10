//! A bounded, monotonic-clock directory for one deployment's P/D group.
//! HTTP reads never ask schedulers for work. Membership and samples are fenced
//! independently: renewing a registration cannot refresh a scheduler sample.
use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

pub const MAX_MEMBERS: usize = 1024;
pub const MAX_LOAD_BYTES: usize = 8192;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct MemberKey {
    pub engine_id: String,
    pub role: String,
    pub global_dp_rank: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct MemberSpec {
    #[serde(flatten)]
    pub key: MemberKey,
    pub http_address: String,
    pub grpc_address: Option<String>,
    pub bootstrap_address: Option<String>,
    pub context_length: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Topology {
    pub deployment_revision: u64,
    pub members: Vec<MemberSpec>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DpConfig {
    pub group_id: String,
    pub collector_url: String,
    pub collector: bool,
    pub member: MemberSpec,
    pub source_instance_id: String,
    pub topology: Topology,
    pub sample_interval_ms: u64,
    pub sample_ttl_ms: u64,
    pub request_timeout_ms: u64,
    pub transport_budget_ms: u64,
    pub registration_ttl_ms: u64,
}

fn identifier(value: &str) -> bool {
    !value.is_empty() && value.len() <= 256 && !value.chars().any(char::is_control)
}

pub fn valid_address(value: &str) -> bool {
    let Some(port) = value
        .rsplit_once(':')
        .and_then(|(_, port)| port.parse::<u16>().ok())
        .filter(|p| *p > 0)
    else {
        return false;
    };
    let Ok(url) = reqwest::Url::parse(&format!("http://{value}")) else {
        return false;
    };
    url.port_or_known_default() == Some(port)
        && url.username().is_empty()
        && url.password().is_none()
        && url.path() == "/"
        && url.query().is_none()
        && url.fragment().is_none()
        && url
            .host_str()
            .is_some_and(|host| !matches!(host, "0.0.0.0" | "::" | "[::]"))
}

impl Topology {
    pub fn validate(&self) -> Result<(), String> {
        if self.deployment_revision == 0
            || self.members.is_empty()
            || self.members.len() > MAX_MEMBERS
        {
            return Err("invalid deployment revision or member count".into());
        }
        let mut keys = BTreeSet::new();
        let mut addresses = BTreeSet::new();
        for m in &self.members {
            if !identifier(&m.key.engine_id)
                || !matches!(m.key.role.as_str(), "prefill" | "decode")
                || m.key.global_dp_rank > i32::MAX as u32
                || m.context_length == 0
                || !valid_address(&m.http_address)
                || m.grpc_address.as_ref().is_some_and(|v| !valid_address(v))
                || (m.key.role == "prefill"
                    && m.bootstrap_address.as_ref() != Some(&m.http_address))
                || (m.key.role == "decode" && m.bootstrap_address.is_some())
                || !keys.insert(m.key.clone())
                || !addresses.insert(m.http_address.clone())
            {
                return Err("invalid, duplicate or conflicting P/D member".into());
            }
        }
        Ok(())
    }
}

impl DpConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.topology.validate()?;
        let url = reqwest::Url::parse(&self.collector_url).map_err(|e| e.to_string())?;
        if !identifier(&self.group_id)
            || !identifier(&self.source_instance_id)
            || url.scheme() != "http"
            || !self
                .collector_url
                .strip_prefix("http://")
                .is_some_and(|v| valid_address(v.trim_end_matches('/')))
            || !url.username().is_empty()
            || url.password().is_some()
            || url.path() != "/"
            || url.query().is_some()
            || url.fragment().is_some()
            || !self.topology.members.contains(&self.member)
            || self.sample_interval_ms < 10
            || self.request_timeout_ms == 0
            || self.transport_budget_ms < self.request_timeout_ms
            || self.sample_ttl_ms
                <= self
                    .sample_interval_ms
                    .saturating_add(self.transport_budget_ms)
            || self.sample_ttl_ms > 300_000
            || self.registration_ttl_ms <= self.sample_ttl_ms
            || self.registration_ttl_ms > 3_600_000
        {
            return Err("invalid dp-state identity, URL, topology or time budgets".into());
        }
        if self.collector
            && self.collector_url.trim_end_matches('/')
                != format!("http://{}", self.member.http_address)
        {
            return Err("collector URL must name this representative listener".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Registration {
    pub group_id: String,
    pub collector_epoch: String,
    pub deployment_revision: u64,
    pub member: MemberSpec,
    pub source_instance_id: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Lease {
    pub collector_epoch: String,
    pub membership_token: String,
    pub registration_ttl_ms: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Report {
    pub group_id: String,
    pub collector_epoch: String,
    pub member: MemberKey,
    pub membership_token: String,
    pub source_instance_id: String,
    pub sample_seq: u64,
    pub sample_age_ms: u64,
    pub load: Value,
    #[serde(default)]
    pub draining: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemberView {
    #[serde(flatten)]
    pub member: MemberSpec,
    pub source_instance_id: Option<String>,
    pub sample_seq: u64,
    pub sample_age_ms: Option<u64>,
    pub remaining_ttl_ms: u64,
    pub status: String,
    pub load: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GroupView {
    pub schema_version: u32,
    pub group_id: String,
    pub collector_epoch: String,
    pub deployment_revision: u64,
    pub topology_revision: u64,
    pub report_revision: u64,
    pub expected_members: usize,
    pub complete: bool,
    pub members: Vec<MemberView>,
}

struct Sample {
    seq: u64,
    received: Instant,
    age_ms: u64,
    expires: Instant,
    load: Value,
    draining: bool,
}
struct Member {
    spec: MemberSpec,
    instance: Option<String>,
    token: String,
    lease_expires: Instant,
    sample: Option<Sample>,
}

pub struct Registry {
    config: DpConfig,
    epoch: String,
    topology_revision: u64,
    report_revision: u64,
    members: BTreeMap<MemberKey, Member>,
    // Retain tombstones across removal/re-addition. Bound memory by refusing
    // excessive incarnation churn, never by forgetting a still-replayable ID.
    retired: BTreeSet<(MemberKey, String)>,
}

impl Registry {
    pub fn new(config: DpConfig, now: Instant) -> Result<Self, String> {
        config.validate()?;
        let members = config
            .topology
            .members
            .iter()
            .map(|m| {
                (
                    m.key.clone(),
                    Member {
                        spec: m.clone(),
                        instance: None,
                        token: String::new(),
                        lease_expires: now,
                        sample: None,
                    },
                )
            })
            .collect();
        Ok(Self {
            config,
            epoch: Uuid::new_v4().to_string(),
            topology_revision: 1,
            report_revision: 0,
            members,
            retired: BTreeSet::new(),
        })
    }

    pub fn register(&mut self, r: Registration, now: Instant) -> Result<Lease, String> {
        if r.group_id != self.config.group_id
            || r.collector_epoch != self.epoch
            || r.deployment_revision != self.config.topology.deployment_revision
            || !identifier(&r.source_instance_id)
            || self
                .retired
                .contains(&(r.member.key.clone(), r.source_instance_id.clone()))
        {
            return Err("registration epoch, revision or incarnation rejected".into());
        }
        let m = self
            .members
            .get_mut(&r.member.key)
            .ok_or("member is not authorized by deployment")?;
        if m.spec != r.member {
            return Err("member metadata does not match deployment".into());
        }
        if m.instance.as_ref() != Some(&r.source_instance_id) {
            if self.retired.len() >= MAX_MEMBERS * 64 {
                return Err("incarnation history is full".into());
            }
            if let Some(old) = m.instance.take() {
                self.retired.insert((m.spec.key.clone(), old));
            }
            m.instance = Some(r.source_instance_id);
            m.token = Uuid::new_v4().to_string();
            m.sample = None;
            self.topology_revision += 1;
        }
        m.lease_expires = now + Duration::from_millis(self.config.registration_ttl_ms);
        Ok(Lease {
            collector_epoch: self.epoch.clone(),
            membership_token: m.token.clone(),
            registration_ttl_ms: self.config.registration_ttl_ms,
        })
    }

    pub fn report(&mut self, r: Report, now: Instant) -> Result<bool, String> {
        if r.group_id != self.config.group_id || r.collector_epoch != self.epoch {
            return Err("report belongs to another collector epoch".into());
        }
        let m = self.members.get_mut(&r.member).ok_or("unknown member")?;
        if m.instance.as_ref() != Some(&r.source_instance_id)
            || m.token != r.membership_token
            || now >= m.lease_expires
            || r.sample_seq == 0
        {
            return Err("expired or superseded membership".into());
        }
        validate_load(&r.load, &m.spec.key)?;
        if let Some(old) = &m.sample {
            if r.sample_seq < old.seq {
                return Err("out-of-order sample".into());
            }
            if r.sample_seq == old.seq {
                if old.load != r.load || old.draining != r.draining {
                    return Err("sample sequence reused with different payload".into());
                }
                return Ok(false); // No TTL, lease, report revision, or load refresh.
            }
        }
        let age = r
            .sample_age_ms
            .saturating_add(self.config.transport_budget_ms);
        let remaining = self.config.sample_ttl_ms.saturating_sub(age);
        m.sample = Some(Sample {
            seq: r.sample_seq,
            received: now,
            age_ms: age,
            expires: now + Duration::from_millis(remaining),
            load: r.load,
            draining: r.draining,
        });
        self.report_revision += 1;
        Ok(true)
    }

    pub fn replace_topology(
        &mut self,
        epoch: &str,
        expected: u64,
        next: Topology,
        now: Instant,
    ) -> Result<(), String> {
        next.validate()?;
        if self.config.collector && !next.members.contains(&self.config.member) {
            return Err("moving the representative requires a configured restart".into());
        }
        if epoch != self.epoch
            || expected != self.config.topology.deployment_revision
            || next.deployment_revision <= expected
        {
            return Err("topology compare-and-swap failed".into());
        }
        let retiring: Vec<_> = self
            .members
            .values()
            .filter(|m| !next.members.contains(&m.spec))
            .filter_map(|m| m.instance.as_ref().map(|i| (m.spec.key.clone(), i.clone())))
            .collect();
        if self.retired.len() + retiring.len() > MAX_MEMBERS * 64 {
            return Err("incarnation history is full".into());
        }
        self.retired.extend(retiring);
        let mut old = std::mem::take(&mut self.members);
        self.members = next
            .members
            .iter()
            .map(|spec| {
                let member = old
                    .remove(&spec.key)
                    .filter(|m| m.spec == *spec)
                    .unwrap_or(Member {
                        spec: spec.clone(),
                        instance: None,
                        token: String::new(),
                        lease_expires: now,
                        sample: None,
                    });
                (spec.key.clone(), member)
            })
            .collect();
        self.config.topology = next;
        self.topology_revision += 1;
        Ok(())
    }

    pub fn view(&self, now: Instant) -> GroupView {
        let members = self
            .members
            .values()
            .map(|m| {
                let live = now < m.lease_expires;
                let (seq, age, ttl, status, load) = match &m.sample {
                    None => (0, None, 0, "warming", None),
                    Some(s) => {
                        let ttl = s.expires.saturating_duration_since(now).as_millis() as u64;
                        let status = if s.draining {
                            "draining"
                        } else if !live || ttl == 0 {
                            "stale"
                        } else {
                            "ready"
                        };
                        (
                            s.seq,
                            Some(s.age_ms.saturating_add(
                                now.saturating_duration_since(s.received).as_millis() as u64,
                            )),
                            if live && !s.draining { ttl } else { 0 },
                            status,
                            Some(s.load.clone()),
                        )
                    }
                };
                MemberView {
                    member: m.spec.clone(),
                    source_instance_id: m.instance.clone(),
                    sample_seq: seq,
                    sample_age_ms: age,
                    remaining_ttl_ms: ttl,
                    status: status.into(),
                    load,
                }
            })
            .collect();
        GroupView {
            schema_version: 1,
            group_id: self.config.group_id.clone(),
            collector_epoch: self.epoch.clone(),
            deployment_revision: self.config.topology.deployment_revision,
            topology_revision: self.topology_revision,
            report_revision: self.report_revision,
            expected_members: self.members.len(),
            complete: self
                .members
                .values()
                .all(|m| m.instance.is_some() && now < m.lease_expires),
            members,
        }
    }
}

pub fn validate_load(load: &Value, member: &MemberKey) -> Result<(), String> {
    if !load.is_object()
        || serde_json::to_vec(load).map_err(|e| e.to_string())?.len() > MAX_LOAD_BYTES
    {
        return Err("load payload exceeds limits".into());
    }
    for name in [
        "num_running_reqs",
        "num_waiting_reqs",
        "num_used_tokens",
        "num_total_tokens",
        "num_waiting_uncached_tokens",
        "max_total_num_tokens",
        "max_running_requests",
    ] {
        if !load[name].as_u64().is_some_and(|n| n <= i64::MAX as u64) {
            return Err(format!("invalid load field {name}"));
        }
    }
    if load["dp_rank"].as_u64() != Some(member.global_dp_rank.into())
        || load["disaggregation"]["mode"].as_str() != Some(member.role.as_str())
        || load["max_total_num_tokens"] == 0
        || load["max_running_requests"] == 0
    {
        return Err("load rank, role or capacity is invalid".into());
    }
    for name in [
        "timestamp",
        "token_usage",
        "gen_throughput",
        "cache_hit_rate",
    ] {
        if !load[name]
            .as_f64()
            .is_some_and(|n| n.is_finite() && n >= 0.0)
        {
            return Err(format!("invalid load field {name}"));
        }
    }
    // Scheduler uses -1 for unavailable/not-applicable utilization (notably
    // Prefill). Preserve this sentinel through both collector and v2 reports;
    // rejecting it would discard the entire sample and leave the rank stale.
    // Estimates above one are valid; all other negative values remain invalid.
    if !load["utilization"]
        .as_f64()
        .is_some_and(|n| n.is_finite() && (n >= 0.0 || n == -1.0))
    {
        return Err("invalid load field utilization".into());
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) fn config() -> DpConfig {
        let members: Vec<_> = (0..9)
            .map(|i| {
                let address = format!("127.0.0.1:{}", 30000 + i);
                MemberSpec {
                    key: MemberKey {
                        engine_id: if i == 0 { "p" } else { "d" }.into(),
                        role: if i == 0 { "prefill" } else { "decode" }.into(),
                        global_dp_rank: if i == 0 { 3 } else { i - 1 },
                    },
                    http_address: address.clone(),
                    grpc_address: None,
                    bootstrap_address: (i == 0).then_some(address),
                    context_length: 32768,
                }
            })
            .collect();
        DpConfig {
            group_id: "pd-test".into(),
            collector_url: "http://127.0.0.1:30000".into(),
            collector: true,
            member: members[0].clone(),
            source_instance_id: "process-p".into(),
            topology: Topology {
                deployment_revision: 1,
                members,
            },
            sample_interval_ms: 200,
            sample_ttl_ms: 5000,
            request_timeout_ms: 300,
            transport_budget_ms: 300,
            registration_ttl_ms: 30000,
        }
    }

    pub(crate) fn load(key: &MemberKey) -> Value {
        json!({"dp_rank":key.global_dp_rank,"timestamp":1.0,"num_running_reqs":0,"num_waiting_reqs":0,
            "num_waiting_uncached_tokens":0,"num_used_tokens":0,"num_total_tokens":0,"max_total_num_tokens":32768,
            "max_running_requests":64,"token_usage":0.0,"gen_throughput":0.0,"cache_hit_rate":0.0,
            "utilization":if key.role == "prefill" { -1.0 } else { 0.0 },
            "disaggregation":{"mode":key.role}})
    }

    #[test]
    fn load_utilization_preserves_python_sentinel_and_overload_values() {
        for member in &config().topology.members {
            let mut sample = load(&member.key);
            // Python marks Prefill utilization as not applicable with -1.
            // Values above one are valid overload estimates, not percentages.
            for utilization in [-1.0, 0.0, 0.5, 1.0, 1.25] {
                sample["utilization"] = json!(utilization);
                validate_load(&sample, &member.key).unwrap();
            }
            for invalid in [
                json!(-2),
                json!(-0.5),
                json!(true),
                json!("-1"),
                Value::Null,
            ] {
                sample["utilization"] = invalid;
                assert_eq!(
                    validate_load(&sample, &member.key).unwrap_err(),
                    "invalid load field utilization"
                );
            }
            sample.as_object_mut().unwrap().remove("utilization");
            assert!(validate_load(&sample, &member.key).is_err());
            for name in [
                "timestamp",
                "token_usage",
                "gen_throughput",
                "cache_hit_rate",
            ] {
                let mut sample = load(&member.key);
                sample[name] = json!(-1);
                assert_eq!(
                    validate_load(&sample, &member.key).unwrap_err(),
                    format!("invalid load field {name}")
                );
            }
        }
    }

    fn registration(r: &Registry, index: usize, id: &str) -> Registration {
        Registration {
            group_id: r.config.group_id.clone(),
            collector_epoch: r.epoch.clone(),
            deployment_revision: r.config.topology.deployment_revision,
            member: r.config.topology.members[index].clone(),
            source_instance_id: id.into(),
        }
    }

    fn report(r: &Registry, reg: &Registration, lease: &Lease, seq: u64) -> Report {
        Report {
            group_id: r.config.group_id.clone(),
            collector_epoch: r.epoch.clone(),
            member: reg.member.key.clone(),
            membership_token: lease.membership_token.clone(),
            source_instance_id: reg.source_instance_id.clone(),
            sample_seq: seq,
            sample_age_ms: 100,
            load: load(&reg.member.key),
            draining: false,
        }
    }

    #[test]
    fn directory_covers_all_expected_ranks_and_one_report_changes_only_its_member() {
        let now = Instant::now();
        let mut r = Registry::new(config(), now).unwrap();
        assert_eq!(r.view(now).members.len(), 9);
        assert!(!r.view(now).complete);
        for i in 0..9 {
            let reg = registration(&r, i, &format!("process-{i}"));
            let lease = r.register(reg.clone(), now).unwrap();
            r.report(report(&r, &reg, &lease, 1), now).unwrap();
        }
        let before = r.view(now);
        assert!(before.complete);
        assert!(before.members.iter().all(|m| m.status == "ready"));
        let reg = registration(&r, 6, "process-6");
        let lease = r.register(reg.clone(), now).unwrap();
        let mut next = report(&r, &reg, &lease, 2);
        next.load["num_waiting_reqs"] = json!(19);
        r.report(next, now).unwrap();
        let after = r.view(now);
        assert_eq!(after.report_revision, before.report_revision + 1);
        assert_eq!(after.topology_revision, before.topology_revision);
        for (a, b) in before.members.iter().zip(after.members.iter()) {
            if b.member.key.global_dp_rank == 5 && b.member.key.role == "decode" {
                assert_eq!(b.load.as_ref().unwrap()["num_waiting_reqs"], 19);
            } else {
                assert_eq!(
                    serde_json::to_value(a).unwrap(),
                    serde_json::to_value(b).unwrap()
                );
            }
        }
    }

    #[test]
    fn retries_reads_and_lease_renewals_never_refresh_a_sample() {
        let now = Instant::now();
        let mut r = Registry::new(config(), now).unwrap();
        let reg = registration(&r, 0, "p1");
        let lease = r.register(reg.clone(), now).unwrap();
        let sample = report(&r, &reg, &lease, 1);
        r.report(sample.clone(), now).unwrap();
        let ttl = r
            .view(now)
            .members
            .iter()
            .find(|m| m.member.key.role == "prefill")
            .unwrap()
            .remaining_ttl_ms;
        assert_eq!(ttl, 4600);
        let later = now + Duration::from_secs(4);
        assert!(!r.report(sample.clone(), later).unwrap());
        r.register(reg, later).unwrap();
        let view = r.view(now + Duration::from_secs(5));
        let m = view
            .members
            .iter()
            .find(|m| m.member.key.role == "prefill")
            .unwrap();
        assert_eq!(m.status, "stale");
        assert_eq!(m.remaining_ttl_ms, 0);
        assert_eq!(view.report_revision, 1);
        let mut conflicting = sample;
        conflicting.load["num_waiting_reqs"] = json!(4);
        assert!(r.report(conflicting, later).is_err());
    }

    #[test]
    fn restart_fences_old_reports_and_old_registration() {
        let now = Instant::now();
        let mut r = Registry::new(config(), now).unwrap();
        let old = registration(&r, 0, "old");
        let lease = r.register(old.clone(), now).unwrap();
        let sample = report(&r, &old, &lease, 1);
        r.report(sample.clone(), now).unwrap();
        let next = registration(&r, 0, "new");
        r.register(next, now).unwrap();
        assert!(r.report(sample.clone(), now).is_err());
        assert!(r.register(old.clone(), now).is_err());
        assert!(
            r.view(now)
                .members
                .iter()
                .filter(|m| m.member.key.role == "prefill")
                .all(|m| m.status == "warming")
        );
        let mut restarted = Registry::new(config(), now).unwrap();
        assert!(restarted.report(sample, now).is_err());
        assert!(restarted.register(old, now).is_err());
    }

    #[test]
    fn topology_cas_scaling_preserves_unaffected_samples_and_tombstones() {
        let now = Instant::now();
        let mut r = Registry::new(config(), now).unwrap();
        let old = registration(&r, 8, "old-d7");
        let lease = r.register(old.clone(), now).unwrap();
        r.report(report(&r, &old, &lease, 1), now).unwrap();
        let epoch = r.epoch.clone();
        let mut topology = r.config.topology.clone();
        topology.deployment_revision = 2;
        topology.members.pop();
        r.replace_topology(&epoch, 1, topology.clone(), now)
            .unwrap();
        assert_eq!(r.view(now).expected_members, 8);
        assert!(r.replace_topology(&epoch, 1, topology, now).is_err());
        let mut full = config().topology;
        full.deployment_revision = 3;
        r.replace_topology(&epoch, 2, full, now).unwrap();
        let mut replay = old;
        replay.deployment_revision = 3;
        assert!(r.register(replay, now).is_err());
        let fresh = registration(&r, 8, "new-d7");
        assert!(r.register(fresh, now).is_ok());
    }

    #[test]
    fn invalid_or_frozen_samples_never_become_fresh() {
        let now = Instant::now();
        let mut r = Registry::new(config(), now).unwrap();
        let reg = registration(&r, 0, "p1");
        let lease = r.register(reg.clone(), now).unwrap();
        let mut sample = report(&r, &reg, &lease, 1);
        sample.load["dp_rank"] = json!(0);
        assert!(r.report(sample, now).is_err());
        let mut sample = report(&r, &reg, &lease, 1);
        sample.sample_age_ms = 8000;
        r.report(sample, now).unwrap();
        assert!(
            r.view(now)
                .members
                .iter()
                .filter(|m| m.member.key.role == "prefill")
                .all(|m| m.status == "stale")
        );
        let sample = report(&r, &reg, &lease, 2);
        assert!(r.report(sample, now + Duration::from_secs(31)).is_err());
    }

    #[test]
    fn conflicting_addresses_and_unreachable_bind_addresses_are_rejected() {
        let mut c = config();
        c.topology.members[1].http_address = c.topology.members[0].http_address.clone();
        assert!(c.validate().is_err());
        for a in [
            "0.0.0.0:30000",
            "[::]:30000",
            "http://host:30000",
            "user@host:30000",
            "host:30000/path",
        ] {
            assert!(!valid_address(a), "{a}");
        }
        assert!(valid_address("[::1]:30000"));
    }

    #[test]
    fn cross_language_fixture_roundtrips_global_rank_and_full_load_contract() {
        let raw: Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/dp_state/p1d8.json"))
                .unwrap();
        let view: GroupView = serde_json::from_value(raw.clone()).unwrap();
        assert_eq!(view.members.len(), 9);
        for member in &view.members {
            validate_load(member.load.as_ref().unwrap(), &member.member.key).unwrap();
        }
        assert_eq!(serde_json::to_value(view).unwrap(), raw);
    }
}
