//! `GET /v2/loads`: direct-rank live ledger and latest in-memory Scheduler sample.
//!
//! `GET /v1/loads`: the port of Python `entrypoints/v1_loads.py`. Each
//! scheduler publishes its per-DP-rank load snapshot into a shared-memory file
//! (`managers/load_snapshot.py`, `ShmLoadSnapshotWriter`); this reads that file
//! and renders Python's `LoadSnapshot.to_dict`, as JSON or Prometheus text.
//! With a ZMQ writer, the co-located scheduler provides the identical
//! msgpack representation through a bounded, expiring PyO3 slot.
//!
//! Unlike the Python server, which fronts every DP rank, a Rust listener serves
//! only its own scheduler's rank, so it reports itself as a single-rank engine:
//! its own slot, as rank 0. The direct-rank v2 API retains the global rank.

use std::collections::BTreeSet;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::{Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use rustix::fs::{FlockOperation, flock};
use rustix::io::Errno;
use serde::Deserialize;
use serde_json::{Map, Value};

use super::app::AppState;
use super::native_api::native_error;

/// The file header, Python's `HEADER_STRUCT` (`<4sHHI`): magic, version,
/// dp_size, slot_size. Each rank's slot follows at `HEADER_LEN + rank *
/// slot_size`: a little-endian `u32` length, then the msgpack snapshot.
const MAGIC: &[u8; 4] = b"SLNS";
const VERSION: u16 = 2;
const HEADER_LEN: u64 = 12;
const SLOT_LEN_PREFIX: u64 = 4;

/// The zero value a field takes when the snapshot omits it.
#[derive(Clone, Copy)]
enum Zero {
    Int,
    Float,
    Null,
}

impl Zero {
    fn value(self) -> Value {
        match self {
            Zero::Int => Value::from(0),
            Zero::Float => Value::from(0.0),
            Zero::Null => Value::Null,
        }
    }
}

/// `LoadSnapshot`'s flat fields in declaration order. The snapshot is encoded
/// with `omit_defaults`, so an absent key takes its zero.
const CORE: &[(&str, Zero)] = &[
    ("timestamp", Zero::Float),
    ("dp_rank", Zero::Int),
    ("num_running_reqs", Zero::Int),
    ("num_waiting_reqs", Zero::Int),
    ("num_waiting_uncached_tokens", Zero::Int),
    ("num_used_tokens", Zero::Int),
    ("num_total_tokens", Zero::Int),
    ("num_active_tokens", Zero::Int),
    ("num_prealloc_ready_tokens", Zero::Int),
    ("max_total_num_tokens", Zero::Int),
    ("max_running_requests", Zero::Int),
    ("token_usage", Zero::Float),
    ("gen_throughput", Zero::Float),
    ("cache_hit_rate", Zero::Float),
    ("utilization", Zero::Float),
    ("total_prefill_uncached_tokens", Zero::Int),
    ("total_prefill_busy_us", Zero::Int),
    ("decode_moments", Zero::Null),
];

/// One optional sub-struct of `LoadSnapshot`, encoded as a positional array.
/// `None` marks a field without a default.
struct Section {
    field: &'static str,
    include: &'static str,
    prometheus_prefix: &'static str,
    fields: &'static [(&'static str, Option<Zero>)],
}

const SECTIONS: &[Section] = &[
    Section {
        field: "memory",
        include: "memory",
        prometheus_prefix: "memory",
        fields: &[
            ("weight_gb", None),
            ("kv_cache_gb", None),
            ("graph_gb", None),
            ("token_capacity", None),
        ],
    },
    Section {
        field: "speculative",
        include: "spec",
        prometheus_prefix: "spec",
        fields: &[("accept_length", None), ("accept_rate", None)],
    },
    Section {
        field: "lora",
        include: "lora",
        prometheus_prefix: "lora",
        fields: &[
            ("slots_used", None),
            ("slots_total", None),
            ("utilization", None),
        ],
    },
    Section {
        field: "disaggregation",
        include: "disagg",
        prometheus_prefix: "disagg",
        fields: &[
            ("mode", None),
            ("prefill_bootstrap_queue_reqs", Some(Zero::Int)),
            ("prefill_inflight_queue_reqs", Some(Zero::Int)),
            ("decode_prealloc_queue_reqs", Some(Zero::Int)),
            ("decode_transfer_queue_reqs", Some(Zero::Int)),
            ("decode_retracted_queue_reqs", Some(Zero::Int)),
            ("kv_transfer_speed_gb_s", Some(Zero::Float)),
            ("kv_transfer_latency_ms", Some(Zero::Float)),
        ],
    },
    Section {
        field: "queues",
        include: "queues",
        prometheus_prefix: "queues",
        fields: &[
            ("waiting", None),
            ("grammar", None),
            ("paused", None),
            ("retracted", None),
            ("prealloc_ready", None),
        ],
    },
];

const VALID_INCLUDES: &[&str] = &[
    "all",
    "core",
    "disagg",
    "dp_budget",
    "lora",
    "memory",
    "queues",
    "spec",
];

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/v1/loads", get(loads))
        .route("/v2/loads", get(loads_v2))
}

/// Independent clocks: a fresh ledger never renews the scheduler's sample.
async fn loads_v2(State(state): State<Arc<AppState>>) -> Response {
    let Some(slot) = state.core.load_samples() else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let identity = &slot.config.identity;
    let sample = slot.latest.borrow().clone();
    let age_ms = sample
        .as_ref()
        .map(|s| s.taken.elapsed().as_millis() as u64);
    let ready = slot.serving_state(state.core.is_ready(), age_ms)
        == sglang_api_types::loadmonitor::v2::ServingState::Ready;
    let (now, ledger) = state.core.sample_ledger();
    // The envelope timestamp is the ledger cutoff. loads[].timestamp is
    // always the Scheduler's original sample time.
    let mut body = loads_body(
        &state.server_args,
        identity.global_dp_rank,
        slot.config.dp_listeners.len() as u32,
        now,
        sample.iter().map(|s| s.scheduler_load.clone()).collect(),
    );
    body.insert("role".into(), Value::from(identity.role.as_str()));
    body.insert(
        "ledger".into(),
        serde_json::json!({
            "num_inflight_reqs": ledger.reqs,
            "num_inflight_prompt_tokens": ledger.prompt_tokens,
            "num_inflight_uncached_tokens": ledger.uncached_tokens,
            "num_inflight_unknown_reqs": ledger.unknown_reqs,
            "num_remaining_prefill_tokens": ledger.remaining_prefill_tokens,
            "num_prefill_compute_reqs": ledger.prefill_compute_reqs,
            "num_prefill_kv_pending_reqs": ledger.prefill_kv_pending_reqs,
        }),
    );
    body.insert(
        "scheduler_status".into(),
        serde_json::json!({
            "ready": ready,
            "sample_seq": sample.as_ref().map(|s| s.seq),
            "age_ms": age_ms,
        }),
    );
    ([(header::CACHE_CONTROL, "no-store")], Json(body)).into_response()
}

#[derive(Deserialize)]
struct LoadsQuery {
    dp_rank: Option<i64>,
    include: Option<String>,
    format: Option<String>,
}

async fn loads(State(state): State<Arc<AppState>>, Query(query): Query<LoadsQuery>) -> Response {
    // A writer may hold the SHM flock. Waiting or reading it on an I/O worker
    // stalls unrelated SSE connections on the same executor.
    tokio::task::spawn_blocking(move || render_loads(&state.server_args, query))
        .await
        .unwrap_or_else(|_| {
            native_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "load snapshot reader stopped",
                false,
            )
        })
}

fn render_loads(args: &crate::message::config::ServerArgs, query: LoadsQuery) -> Response {
    let include = match parse_include(query.include.as_deref()) {
        Ok(include) => include,
        Err(message) => return native_error(StatusCode::BAD_REQUEST, &message, false),
    };
    let ranks = match query.dp_rank {
        None | Some(0) => vec![args.load_snapshot_dp_rank],
        Some(_) => Vec::new(),
    };
    let result = match args.load_snapshot_path.as_deref() {
        Some(path) => read_snapshots(Path::new(path), args.load_snapshot_dp_size, &ranks),
        None if args.is_disaggregation() && !ranks.is_empty() => args
            .http_snapshot
            .read()
            .and_then(|data| rmpv::decode::read_value(&mut data.as_ref()).ok())
            .filter(|value| value.is_map())
            .map(|value| vec![value])
            .ok_or("no fresh load snapshot for this listener"),
        None if args.is_disaggregation() => Ok(Vec::new()),
        None => Err("load snapshots are not published to shared memory in this deployment"),
    };
    let snapshots = match result {
        Ok(snapshots) => snapshots,
        Err(message) => {
            let mut response = native_error(StatusCode::SERVICE_UNAVAILABLE, message, false);
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, "1".parse().unwrap());
            return response;
        }
    };
    let loads: Vec<Map<String, Value>> = snapshots
        .iter()
        .filter_map(|snapshot| to_dict(snapshot, include.as_ref()))
        .map(|mut load| {
            load.insert("dp_rank".into(), Value::from(0));
            load
        })
        .collect();

    if query.format.as_deref() == Some("prometheus") {
        return (
            [(
                header::CONTENT_TYPE,
                "text/plain; version=0.0.4; charset=utf-8",
            )],
            prometheus(&loads),
        )
            .into_response();
    }
    Json(loads_body(
        args,
        args.deployment_info.dp_rank.unwrap_or(0),
        args.deployment_info.dp_size.max(1),
        chrono::Utc::now(),
        loads.into_iter().map(Value::Object).collect(),
    ))
    .into_response()
}

/// Shared /v1/loads envelope, including Python's UTC isoformat() timestamp.
fn loads_body(
    args: &crate::message::config::ServerArgs,
    global_dp_rank: u32,
    global_dp_size: u32,
    timestamp: chrono::DateTime<chrono::Utc>,
    loads: Vec<Value>,
) -> Map<String, Value> {
    let mut body = Map::new();
    body.insert("global_dp_rank".into(), global_dp_rank.into());
    body.insert("global_dp_size".into(), global_dp_size.into());
    body.insert(
        "timestamp".into(),
        timestamp
            .to_rfc3339_opts(chrono::SecondsFormat::Micros, false)
            .into(),
    );
    body.insert("version".into(), Value::from(args.version.as_str()));
    body.insert("accelerator".into(), args.accelerator.clone().into());
    body.insert(
        "num_accelerators".into(),
        Value::from(args.num_accelerators),
    );
    body.insert("loads".into(), Value::Array(loads));
    body
}

/// Python `to_dict`'s include rules: absent or `all` means every section.
/// Returns the selected section names, `None` for all of them.
fn parse_include(include: Option<&str>) -> Result<Option<BTreeSet<String>>, String> {
    let Some(include) = include.filter(|include| !include.is_empty()) else {
        return Ok(None);
    };
    let names: BTreeSet<String> = include
        .split(',')
        .map(|name| name.trim().to_owned())
        .collect();
    if names.contains("all") {
        return Ok(None);
    }
    let invalid: Vec<&String> = names
        .iter()
        .filter(|name| !VALID_INCLUDES.contains(&name.as_str()))
        .collect();
    if !invalid.is_empty() {
        return Err(format!(
            "Invalid include sections: {invalid:?}. Valid options: {VALID_INCLUDES:?}"
        ));
    }
    Ok(Some(names))
}

/// All DP ranks publish under one exclusive file lock. Give a short write
/// time to finish without pinning a blocking-pool thread behind a stuck writer.
/// Keep the budget well below the gateway's 100 ms polling interval.
fn lock_snapshot(file: &File) -> Result<(), &'static str> {
    let deadline = Instant::now() + Duration::from_millis(20);
    let mut delay = Duration::from_micros(100);
    loop {
        match flock(file, FlockOperation::NonBlockingLockShared) {
            Ok(()) => return Ok(()),
            Err(Errno::WOULDBLOCK | Errno::INTR) => {}
            Err(err) => {
                tracing::warn!(%err, "load snapshot lock failed");
                return Err("load snapshot lock failed");
            }
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err("load snapshot reader is busy; retry later");
        }
        std::thread::sleep(delay.min(remaining));
        delay = (delay * 2).min(Duration::from_millis(1));
    }
}

/// The decoded snapshots of `ranks`, read under the shared lock Python's
/// reader takes. A missing or mismatched file, or an empty or malformed slot,
/// yields nothing for that rank, as Python's reader does.
fn read_snapshots(
    path: &Path,
    dp_size: usize,
    ranks: &[usize],
) -> Result<Vec<rmpv::Value>, &'static str> {
    if ranks.is_empty() {
        return Ok(Vec::new());
    }
    let Ok(file) = File::open(path) else {
        return Ok(Vec::new());
    };
    lock_snapshot(&file)?;
    let mut header = [0u8; HEADER_LEN as usize];
    if file.read_exact_at(&mut header, 0).is_err() {
        return Ok(Vec::new());
    }
    let version = u16::from_le_bytes([header[4], header[5]]);
    let file_dp_size = usize::from(u16::from_le_bytes([header[6], header[7]]));
    let slot_size = u64::from(u32::from_le_bytes([
        header[8], header[9], header[10], header[11],
    ]));
    let file_len = file.metadata().map(|meta| meta.len()).unwrap_or(0);
    if &header[..4] != MAGIC
        || version != VERSION
        || file_dp_size != dp_size
        || slot_size < SLOT_LEN_PREFIX
        || file_len < HEADER_LEN + dp_size as u64 * slot_size
    {
        tracing::warn!(path = %path.display(), "load snapshot header mismatch");
        return Ok(Vec::new());
    }
    Ok(ranks
        .iter()
        .filter_map(|&rank| {
            let offset = HEADER_LEN + rank as u64 * slot_size;
            let mut len = [0u8; SLOT_LEN_PREFIX as usize];
            file.read_exact_at(&mut len, offset).ok()?;
            let len = u64::from(u32::from_le_bytes(len));
            if len == 0 || len > slot_size - SLOT_LEN_PREFIX {
                return None;
            }
            let mut payload = vec![0u8; len as usize];
            file.read_exact_at(&mut payload, offset + SLOT_LEN_PREFIX)
                .ok()?;
            rmpv::decode::read_value(&mut payload.as_slice()).ok()
        })
        .collect())
}

/// Python `LoadSnapshot.to_dict`: every flat field, then each present section
/// the include set selects (`None` selects all). `None` for a payload Python's
/// decoder would reject.
fn to_dict(
    snapshot: &rmpv::Value,
    include: Option<&BTreeSet<String>>,
) -> Option<Map<String, Value>> {
    let fields = snapshot.as_map()?;
    let get = |name: &str| {
        fields
            .iter()
            .find(|(key, _)| key.as_str() == Some(name))
            .map(|(_, value)| value)
    };
    let mut load = Map::new();
    for &(name, zero) in CORE {
        let value = match get(name) {
            Some(value) => json(value)?,
            None => zero.value(),
        };
        load.insert(name.to_owned(), value);
    }
    // Explicit opt-in. Direct Rust ingress bypasses the Python DP controller;
    // only forward a real scheduler snapshot, never manufacture tickets.
    if include.is_some_and(|fields| fields.contains("dp_budget"))
        && let Some(values) = get("dp_budget").and_then(rmpv::Value::as_array)
    {
        let keys = [
            "epoch",
            "generation",
            "publication",
            "confirmed_requests",
            "confirmed_tokens",
            "total_requests",
            "total_tokens",
        ];
        if values.len() == keys.len() {
            let mut budget = Map::new();
            for (key, value) in keys.into_iter().zip(values) {
                budget.insert(key.to_owned(), json(value)?);
            }
            load.insert("dp_budget".into(), Value::Object(budget));
        }
    }
    for section in SECTIONS {
        let selected = include.is_none_or(|include| include.contains(section.include));
        let Some(values) = get(section.field).filter(|value| !value.is_nil()) else {
            continue;
        };
        let values = values.as_array()?;
        let mut object = Map::new();
        for (i, &(name, zero)) in section.fields.iter().enumerate() {
            let value = match (values.get(i), zero) {
                (Some(value), _) => json(value)?,
                (None, Some(zero)) => zero.value(),
                (None, None) => return None,
            };
            object.insert(name.to_owned(), value);
        }
        if selected {
            load.insert(section.field.to_owned(), Value::Object(object));
        }
    }
    Some(load)
}

fn json(value: &rmpv::Value) -> Option<Value> {
    Some(match value {
        rmpv::Value::Nil => Value::Null,
        rmpv::Value::Boolean(b) => Value::from(*b),
        rmpv::Value::Integer(n) => n
            .as_i64()
            .map(Value::from)
            .or_else(|| n.as_u64().map(Value::from))?,
        rmpv::Value::F32(x) => Value::from(f64::from(*x)),
        rmpv::Value::F64(x) => Value::from(*x),
        rmpv::Value::String(s) => Value::from(s.as_str()?),
        rmpv::Value::Array(items) => Value::Array(items.iter().map(json).collect::<Option<_>>()?),
        _ => return None,
    })
}

/// Python `_format_loads_prometheus`: one gauge per numeric field, samples
/// labelled by `dp_rank`, metrics in first-seen order.
fn prometheus(loads: &[Map<String, Value>]) -> String {
    let mut metrics: Vec<(String, Vec<String>)> = Vec::new();
    let mut add = |name: String, rank: &str, value: &Value| {
        let sample = format!("{name}{{dp_rank=\"{rank}\"}} {}", prometheus_value(value));
        match metrics.iter_mut().find(|(seen, _)| *seen == name) {
            Some((_, samples)) => samples.push(sample),
            None => metrics.push((name, vec![sample])),
        }
    };
    for load in loads {
        let rank = load
            .get("dp_rank")
            .map(Value::to_string)
            .unwrap_or_default();
        for (key, value) in load.iter().filter(|(key, _)| *key != "dp_rank") {
            match value {
                Value::Object(section) => {
                    let prefix = SECTIONS
                        .iter()
                        .find(|s| s.field == key)
                        .map_or(key.as_str(), |s| s.prometheus_prefix);
                    for (sub_key, sub_value) in section.iter().filter(|(_, v)| v.is_number()) {
                        add(format!("sglang_{prefix}_{sub_key}"), &rank, sub_value);
                    }
                }
                Value::Number(_) => add(format!("sglang_{key}"), &rank, value),
                _ => {}
            }
        }
    }
    let mut lines = Vec::new();
    for (name, samples) in metrics {
        lines.push(format!("# TYPE {name} gauge"));
        lines.extend(samples);
    }
    lines.join("\n") + "\n"
}

/// Python's `str()` of a number: integers bare, floats with a decimal point.
fn prometheus_value(value: &Value) -> String {
    match value.as_f64() {
        Some(x) if !value.is_i64() && !value.is_u64() => format!("{x:?}"),
        _ => value.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::config::ServerArgs;
    use serde_json::json;

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../../../testdata/load_snapshot.json")).unwrap()
    }

    /// The fixture's payloads in Python's file format, one slot per rank.
    struct SnapshotFile(std::path::PathBuf);

    impl SnapshotFile {
        fn new(dp_size: usize) -> Self {
            let slot_size = 16 * 1024u32;
            let mut bytes = Vec::from(&MAGIC[..]);
            bytes.extend(VERSION.to_le_bytes());
            bytes.extend((dp_size as u16).to_le_bytes());
            bytes.extend(slot_size.to_le_bytes());
            for payload in fixture()["payloads"].as_array().unwrap() {
                let hex = payload.as_str().unwrap();
                let payload: Vec<u8> = (0..hex.len())
                    .step_by(2)
                    .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                    .collect();
                let mut slot = (payload.len() as u32).to_le_bytes().to_vec();
                slot.extend(payload);
                slot.resize(slot_size as usize, 0);
                bytes.extend(slot);
            }
            let path = std::env::temp_dir().join(format!("sglang-loads-{}", uuid::Uuid::new_v4()));
            std::fs::write(&path, bytes).unwrap();
            Self(path)
        }
    }

    impl Drop for SnapshotFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The JSON and Prometheus renderings match what Python produces from the
    /// same bytes, key order and float formatting included.
    #[test]
    fn dp_budget_requires_an_actual_snapshot_and_explicit_include() {
        let snapshot = rmpv::Value::Map(vec![(
            "dp_budget".into(),
            rmpv::Value::Array(vec![
                "epoch".into(),
                "gen".into(),
                3.into(),
                4.into(),
                5.into(),
                6.into(),
                7.into(),
            ]),
        )]);
        let include = parse_include(Some("dp_budget")).unwrap();
        assert!(to_dict(&snapshot, None).unwrap().get("dp_budget").is_none());
        let rendered = to_dict(&snapshot, include.as_ref()).unwrap();
        assert_eq!(rendered["dp_budget"]["confirmed_tokens"], 5);
        assert_eq!(rendered["dp_budget"]["total_requests"], 6);
        let empty = rmpv::Value::Map(vec![]);
        assert!(
            to_dict(&empty, include.as_ref())
                .unwrap()
                .get("dp_budget")
                .is_none()
        );
    }

    #[test]
    fn renders_snapshots_as_python_does() {
        let file = SnapshotFile::new(2);
        let snapshots = read_snapshots(&file.0, 2, &[0, 1]).unwrap();
        assert_eq!(snapshots.len(), 2);
        let expected = fixture();
        for name in ["all", "core", "core,queues"] {
            let include = parse_include(Some(name)).unwrap();
            let loads: Vec<_> = snapshots
                .iter()
                .map(|s| to_dict(s, include.as_ref()).unwrap())
                .collect();
            assert_eq!(
                serde_json::to_string(&loads).unwrap(),
                serde_json::to_string(&expected["to_dict"][name]).unwrap(),
                "to_dict({name})"
            );
            assert_eq!(
                prometheus(&loads),
                expected["prometheus"][name],
                "prometheus({name})"
            );
        }
    }

    #[tokio::test]
    async fn zmq_listener_reuses_the_shm_wire_format_and_local_rank_filter() {
        let mut args = ServerArgs {
            disaggregation_mode: crate::message::config::DisaggregationMode::Decode,
            ..Default::default()
        };
        args.deployment_info.dp_rank = Some(5);
        args.deployment_info.dp_size = 8;
        assert_eq!(
            get(args.clone(), "").await.0,
            StatusCode::SERVICE_UNAVAILABLE
        );
        let data = rmp_serde::to_vec_named(&serde_json::json!({
            "dp_rank": 5, "num_running_reqs": 7, "dp_budget": [1,2,3,4,5,6,7]
        }))
        .unwrap();
        args.http_snapshot.publish(&data).unwrap();
        let (status, body) = get(args.clone(), "include=dp_budget").await;
        assert_eq!(status, StatusCode::OK);
        let view: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(view["global_dp_rank"], 5);
        assert_eq!(view["loads"][0]["dp_rank"], 0);
        assert_eq!(view["loads"][0]["num_running_reqs"], 7);
        assert_eq!(view["loads"][0]["dp_budget"]["generation"], 2);
        let (_, body) = get(args, "dp_rank=5").await;
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["loads"],
            json!([])
        );
    }

    async fn get(server_args: ServerArgs, query: &str) -> (StatusCode, String) {
        let (intake_tx, _intake_rx) = flume::unbounded();
        let (abort_tx, _abort_rx) = flume::unbounded();
        let state = Arc::new(AppState {
            dp_registry: None,
            core: crate::api_server::core::CoreHandle::new(
                intake_tx,
                abort_tx,
                crate::api_server::core::CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    media_url_policy: Default::default(),
                    metadata: crate::api_server::core::CoreMetadata::default(),
                },
            ),
            generation_policy: crate::message::request::GenerationPolicy::from(&server_args),
            server_args: Arc::new(server_args),
            workers: Default::default(),
            codec: None,
            chat_formatter: None,
        });
        let query = Query::try_from_uri(&format!("/v1/loads?{query}").parse().unwrap()).unwrap();
        let response = loads(State(state), query).await;
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        (status, String::from_utf8(body.to_vec()).unwrap())
    }

    /// The endpoint wraps the listener's own slot, as rank 0, in Python's
    /// envelope, and degrades as Python's reader does; it rejects unknown
    /// sections and answers 503 when snapshots are not in shared memory.
    #[tokio::test]
    async fn serves_own_rank_in_python_envelope() {
        let file = SnapshotFile::new(2);
        let args = |path: &Path, dp_size, dp_rank| ServerArgs {
            load_snapshot_path: Some(path.display().to_string()),
            load_snapshot_dp_size: dp_size,
            load_snapshot_dp_rank: dp_rank,
            version: "1.2.3".into(),
            accelerator: Some("GPU".into()),
            num_accelerators: 4,
            deployment_info: crate::message::config::DeploymentInfo {
                dp_rank: Some(dp_rank as u32),
                dp_size: dp_size as u32,
                ..Default::default()
            },
            ..Default::default()
        };
        let json = |body: &str| serde_json::from_str::<Value>(body).unwrap();
        let expected = fixture();

        let (status, body) = get(args(&file.0, 2, 0), "include=core").await;
        assert_eq!(status, StatusCode::OK);
        let body = json(&body);
        let keys: Vec<_> = body.as_object().unwrap().keys().collect();
        assert_eq!(
            keys,
            [
                "global_dp_rank",
                "global_dp_size",
                "timestamp",
                "version",
                "accelerator",
                "num_accelerators",
                "loads"
            ]
        );
        let timestamp = body["timestamp"].as_str().unwrap();
        assert!(
            timestamp.len() == 32 && timestamp.ends_with("+00:00"),
            "{timestamp}"
        );
        assert_eq!(
            (&body["version"], &body["accelerator"]),
            (&json!("1.2.3"), &json!("GPU"))
        );
        assert_eq!(body["num_accelerators"], 4);
        assert_eq!(body["loads"], json!([expected["to_dict"]["core"][0]]));

        // The rank-1 listener reports the rank-1 slot, renumbered to 0.
        let (_, body) = get(args(&file.0, 2, 1), "dp_rank=0").await;
        let mut rank1 = expected["to_dict"]["all"][1].clone();
        rank1["dp_rank"] = json!(0);
        assert_eq!(json(&body)["loads"], json!([rank1]));
        assert_eq!(json(&body)["global_dp_rank"], 1);
        assert_eq!(json(&body)["global_dp_size"], 2);

        let ranks = |body: &str| json(body)["loads"].as_array().unwrap().len();
        assert_eq!(ranks(&get(args(&file.0, 2, 1), "dp_rank=1").await.1), 0);
        assert_eq!(
            ranks(&get(args(&file.0, 3, 0), "").await.1),
            0,
            "dp_size mismatch"
        );
        let missing = Path::new("/nonexistent/sglang_loads.shm");
        assert_eq!(ranks(&get(args(missing, 2, 0), "").await.1), 0);

        let (status, body) = get(args(&file.0, 2, 0), "format=prometheus").await;
        assert_eq!(status, StatusCode::OK);
        let rank0 = expected["to_dict"]["all"][0].as_object().unwrap().clone();
        assert_eq!(body, prometheus(&[rank0]));

        let (status, body) = get(args(&file.0, 2, 0), "include=core,bogus").await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body.contains("bogus"), "{body}");

        let (status, _) = get(ServerArgs::default(), "").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    }

    /// An EPP poll overlapping a short scheduler write must see the published
    /// slot, not a 503, a partial update, or a newly stamped old sample.
    #[test]
    fn poll_during_publish_reads_completed_snapshot() {
        let file = SnapshotFile::new(2);
        let writer = File::options().write(true).open(&file.0).unwrap();
        flock(&writer, FlockOperation::LockExclusive).unwrap();
        let offset = HEADER_LEN + 16 * 1024;
        let payload = rmp_serde::to_vec_named(&json!({
            "timestamp": 1234.5, "dp_rank": 1, "num_running_reqs": 17,
        }))
        .unwrap();
        writer.write_all_at(&0u32.to_le_bytes(), offset).unwrap();
        let args = ServerArgs {
            load_snapshot_path: Some(file.0.display().to_string()),
            load_snapshot_dp_size: 2,
            load_snapshot_dp_rank: 1,
            ..Default::default()
        };
        let query = LoadsQuery {
            dp_rank: None,
            include: Some("core,disagg,queues".into()),
            format: None,
        };
        let publish = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(2));
            writer
                .write_all_at(&payload, offset + SLOT_LEN_PREFIX)
                .unwrap();
            writer
                .write_all_at(&(payload.len() as u32).to_le_bytes(), offset)
                .unwrap();
        });
        let response = render_loads(&args, query);
        publish.join().unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body =
            futures::executor::block_on(axum::body::to_bytes(response.into_body(), 65536)).unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["loads"][0]["timestamp"], 1234.5);
        assert_eq!(body["loads"][0]["num_running_reqs"], 17);
        assert_eq!(body["loads"][0]["dp_rank"], 0);
    }

    /// A writer holding its flock must not look like a successfully sampled empty engine.
    #[tokio::test]
    async fn busy_writer_is_retryable_without_changing_rank_filtering() {
        let file = SnapshotFile::new(2);
        let writer = File::open(&file.0).unwrap();
        flock(&writer, FlockOperation::LockExclusive).unwrap();
        let args = || ServerArgs {
            load_snapshot_path: Some(file.0.display().to_string()),
            load_snapshot_dp_size: 2,
            load_snapshot_dp_rank: 1,
            ..Default::default()
        };
        let (status, body) = get(args(), "include=core").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(body.contains("busy"));
        let (status, body) = get(args(), "dp_rank=5").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["loads"],
            json!([])
        );
        drop(writer);
        let (status, body) = get(args(), "dp_rank=0").await;
        assert_eq!(status, StatusCode::OK);
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["loads"][0]["dp_rank"], 0);
        assert_eq!(
            body["loads"][0]["timestamp"],
            fixture()["to_dict"]["all"][1]["timestamp"]
        );
    }
}
