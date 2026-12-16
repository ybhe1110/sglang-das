//! PD KV bootstrap registry — rust port of Python `CommonKVBootstrapServer` (shared by all
//! transfer backends): prefill ranks PUT `/route`, decode ranks GET routes and the `-1`-sentinel
//! topology, the PD router tracks per-room dp ranks; the wire format is Python-owned parity.
//! P HTTP listeners serve the full registry before `init_disaggregation`.
//! HTTP v1 also exposes the configured bootstrap port once per P node.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{post, put};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};

use crate::utils::environ;
use crate::utils::response::json_error;
use crate::utils::serialize::{parse_int, parse_int_opt, parse_int_vec};

/// Python default: `SGLANG_DISAGGREGATION_BOOTSTRAP_ENTRY_CLEANUP_INTERVAL`.
const ENTRY_CLEANUP_INTERVAL_ENV: &str = "SGLANG_DISAGGREGATION_BOOTSTRAP_ENTRY_CLEANUP_INTERVAL";
const ENTRY_CLEANUP_INTERVAL_DEFAULT_SECS: u64 = 120;
const ROOM_SHARD_COUNT: usize = 64;

/// Python's (`PrefillRankInfo`).
#[derive(Clone, Serialize)]
struct PrefillRankInfo {
    rank_ip: String,
    rank_port: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    control_instance_id: Option<String>,
}

/// Python's (`PrefillServerInfo`).
#[derive(Serialize)]
struct PrefillServerInfo {
    attn_tp_size: i64,
    attn_cp_size: i64,
    dp_size: i64,
    pp_size: i64,
    page_size: Option<i64>,
    kv_cache_dtype: Option<String>,
    kv_cache_layout: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_layout: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dsv41_spec_layout: Option<serde_json::Value>,
    follow_bootstrap_room: bool,
    enable_dsa_cache_layer_split: bool,
    cp_cache_layer_split: bool,
    decode_allocation_policy: String,
    prefill_http_port: Option<i64>,
    #[serde(skip_serializing_if = "HashMap::is_empty")]
    prefill_http_endpoints: HashMap<i64, std::net::SocketAddr>,
}

struct RoomEntry {
    dp_rank: i64,
    registered_at: Instant,
}

/// Mirror of the Python server's mutable state, split by write pattern.
#[derive(Default)]
struct Registry {
    /// Copy-on-write topology.
    topology: ArcSwap<Topology>,
    /// Per shard locking map.
    rooms: RoomShards,
}

/// Room→dp-rank entries, sharded `room % `[`ROOM_SHARD_COUNT`].
struct RoomShards([Mutex<HashMap<i64, RoomEntry>>; ROOM_SHARD_COUNT]);

// Manual: `Default` is only derivable for arrays up to 32 elements.
impl Default for RoomShards {
    fn default() -> Self {
        Self(std::array::from_fn(|_| Mutex::new(HashMap::new())))
    }
}

impl RoomShards {
    fn shard(&self, room: i64) -> &Mutex<HashMap<i64, RoomEntry>> {
        &self.0[(room as u64 % ROOM_SHARD_COUNT as u64) as usize]
    }

    fn insert(&self, room: i64, entry: RoomEntry) {
        self.shard(room).lock().unwrap().insert(room, entry);
    }

    fn dp_rank(&self, room: i64) -> Option<i64> {
        self.shard(room)
            .lock()
            .unwrap()
            .get(&room)
            .map(|entry| entry.dp_rank)
    }

    /// Drop entries older than `ttl`, one shard at a time.
    fn sweep(&self, ttl: Duration) {
        for shard in &self.0 {
            shard
                .lock()
                .unwrap()
                .retain(|_, entry| entry.registered_at.elapsed() <= ttl);
        }
    }
}

/// The registration topology.
#[derive(Clone, Default)]
struct Topology {
    system_dp_size: Option<i64>,
    attn_tp_size: Option<i64>,
    attn_cp_size: Option<i64>,
    dp_size: Option<i64>,
    pp_size: Option<i64>,
    page_size: Option<i64>,
    kv_cache_dtype: Option<String>,
    kv_cache_layout: Option<String>,
    kv_layout: Option<String>,
    dsv41_spec_layout: Option<serde_json::Value>,
    follow_bootstrap_room: Option<bool>,
    enable_dsa_cache_layer_split: Option<bool>,
    cp_cache_layer_split: Option<bool>,
    decode_allocation_policy: Option<String>,
    prefill_http_port: Option<i64>,
    prefill_http_endpoints: HashMap<i64, std::net::SocketAddr>,
    /// Keyed `(dp_group, attn_cp_rank, attn_tp_rank, pp_rank)` — the flat form
    /// of Python's nested `prefill_port_table` dicts.
    prefill_ranks: HashMap<(i64, i64, i64, i64), PrefillRankInfo>,
}

impl Topology {
    /// `dp * cp * tp * pp` once every size is known (saturating: absurd sizes
    /// stay "never ready" instead of overflowing).
    fn expected(&self) -> Option<i64> {
        Some(
            self.dp_size?
                .saturating_mul(self.attn_cp_size?)
                .saturating_mul(self.attn_tp_size?)
                .saturating_mul(self.pp_size?),
        )
    }

    fn is_ready(&self) -> bool {
        self.expected()
            .is_some_and(|expected| self.prefill_ranks.len() as i64 == expected)
            && (self.prefill_http_endpoints.is_empty()
                || Some(self.prefill_http_endpoints.len() as i64) == self.dp_size)
    }
}

/// PUT /route payload (`CommonKVManager.register_to_bootstrap`).
#[derive(Deserialize)]
struct Route {
    attn_tp_size: i64,
    attn_tp_rank: i64,
    attn_cp_size: i64,
    attn_cp_rank: i64,
    attn_dp_size: i64,
    attn_dp_rank: i64,
    pp_size: i64,
    pp_rank: i64,
    system_dp_size: i64,
    system_dp_rank: i64,
    rank_ip: String,
    #[serde(deserialize_with = "parse_int")]
    rank_port: i64,
    #[serde(default)]
    control_instance_id: Option<String>,
    #[serde(deserialize_with = "parse_int")]
    page_size: i64,
    #[serde(default)]
    kv_cache_dtype: Option<String>,
    #[serde(default)]
    kv_cache_layout: Option<String>,
    #[serde(default)]
    kv_layout: Option<String>,
    #[serde(default)]
    dsv41_spec_layout: Option<serde_json::Value>,
    #[serde(default, deserialize_with = "parse_int_opt")]
    prefill_http_port: Option<i64>,
    #[serde(default)]
    prefill_http_endpoint: Option<std::net::SocketAddr>,
    #[serde(default)]
    load_balance_method: Option<String>,
    #[serde(default)]
    enable_dsa_cache_layer_split: Option<bool>,
    #[serde(default)]
    cp_cache_layer_split: Option<bool>,
    #[serde(default)]
    decode_allocation_policy: Option<String>,
}

async fn route_put(State(state): State<Arc<Registry>>, Json(body): Json<Route>) -> Response {
    // `system_dp_size == 1` → attention-dp topology; else system-dp topology.
    let dp_size = if body.system_dp_size == 1 {
        body.attn_dp_size
    } else {
        body.system_dp_size
    };
    let dp_group = if body.system_dp_size == 1 {
        body.attn_dp_rank
    } else {
        body.system_dp_rank
    };

    // Some schedulers pass its scheduler's global DP rank in both fields
    // under attention DP. Only attn_dp_rank indexes this topology. Accept
    // the mirrored value and the canonical system rank 0, never a third rank.
    let system_rank = if body.system_dp_size == 1 && body.system_dp_rank == body.attn_dp_rank {
        0
    } else {
        body.system_dp_rank
    };
    for (rank, size) in [
        (body.attn_tp_rank, body.attn_tp_size),
        (body.attn_cp_rank, body.attn_cp_size),
        (body.attn_dp_rank, body.attn_dp_size),
        (system_rank, body.system_dp_size),
        (body.pp_rank, body.pp_size),
    ] {
        if !(0..size).contains(&rank) {
            tracing::warn!(
                rank,
                size,
                attn_dp_rank = body.attn_dp_rank,
                system_dp_rank = body.system_dp_rank,
                "invalid prefill bootstrap coordinate"
            );
            return json_error(StatusCode::BAD_REQUEST, "Invalid prefill rank or dimension");
        }
    }
    if let Some(endpoint) = body.prefill_http_endpoint
        && (body.attn_tp_rank != 0
            || body.attn_cp_rank != 0
            || body.pp_rank != 0
            || endpoint.port() == 0
            || endpoint.ip().is_unspecified()
            || endpoint.ip().is_multicast())
    {
        return json_error(StatusCode::BAD_REQUEST, "Invalid prefill HTTP listener");
    }
    let sharding = body.cp_cache_layer_split.unwrap_or(false);
    let follow = body
        .load_balance_method
        .as_deref()
        .unwrap_or("follow_bootstrap_room")
        == "follow_bootstrap_room";
    let mut topology_mismatch = false;

    // Copy-on-write update. `rcu` may re-run the closure under write
    // contention, so it only reads `body` and clones what it stores.
    let mut layout_mismatch = false;
    let mut policy_mismatch = false;
    let allocation_policy = body.decode_allocation_policy.as_deref().unwrap_or("early");
    state.topology.rcu(|current| {
        let mut topo = (**current).clone();
        layout_mismatch =
            !topo.prefill_ranks.is_empty() && topo.dsv41_spec_layout != body.dsv41_spec_layout;
        policy_mismatch = !topo.prefill_ranks.is_empty()
            && topo.decode_allocation_policy.as_deref() != Some(allocation_policy);
        topology_mismatch = !topo.prefill_ranks.is_empty()
            && (topo.dp_size != Some(dp_size)
                || topo.system_dp_size != Some(body.system_dp_size)
                || topo.attn_tp_size != Some(body.attn_tp_size)
                || topo.attn_cp_size != Some(body.attn_cp_size)
                || topo.pp_size != Some(body.pp_size)
                || topo.page_size != Some(body.page_size)
                || topo.kv_layout != body.kv_layout
                || topo.kv_cache_layout != body.kv_cache_layout
                || topo.kv_cache_dtype != body.kv_cache_dtype
                || topo.follow_bootstrap_room != Some(follow)
                || topo.enable_dsa_cache_layer_split
                    != Some(body.enable_dsa_cache_layer_split.unwrap_or(false))
                || topo.cp_cache_layer_split != Some(sharding));
        if layout_mismatch || policy_mismatch || topology_mismatch {
            return topo;
        }
        topo.dsv41_spec_layout = body.dsv41_spec_layout.clone();
        topo.decode_allocation_policy = Some(allocation_policy.to_owned());
        topo.attn_tp_size.get_or_insert(body.attn_tp_size);
        topo.attn_cp_size.get_or_insert(body.attn_cp_size);
        topo.dp_size.get_or_insert(dp_size);
        topo.system_dp_size.get_or_insert(body.system_dp_size);
        topo.pp_size.get_or_insert(body.pp_size);
        topo.page_size.get_or_insert(body.page_size);
        if topo.kv_cache_dtype.is_none() {
            topo.kv_cache_dtype = body.kv_cache_dtype.clone();
        }
        if topo.kv_cache_layout.is_none() {
            topo.kv_cache_layout = body.kv_cache_layout.clone();
        }
        if topo.kv_layout.is_none() {
            topo.kv_layout = body.kv_layout.clone();
        }
        if topo.prefill_http_port.is_none() {
            topo.prefill_http_port = body.prefill_http_port;
        }
        if let Some(endpoint) = body.prefill_http_endpoint {
            topo.prefill_http_endpoints.insert(dp_group, endpoint);
        }
        topo.follow_bootstrap_room.get_or_insert(follow);
        topo.enable_dsa_cache_layer_split
            .get_or_insert(body.enable_dsa_cache_layer_split.unwrap_or(false));
        topo.cp_cache_layer_split
            .get_or_insert(body.cp_cache_layer_split.unwrap_or(false));
        topo.prefill_ranks.insert(
            (dp_group, body.attn_cp_rank, body.attn_tp_rank, body.pp_rank),
            PrefillRankInfo {
                rank_ip: body.rank_ip.clone(),
                rank_port: body.rank_port,
                control_instance_id: body.control_instance_id.clone(),
            },
        );
        topo
    });

    if layout_mismatch {
        return json_error(
            StatusCode::BAD_REQUEST,
            "DeepSeek-V4.1 DSpark PD layout differs across prefill ranks",
        );
    }
    if policy_mismatch {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Inconsistent prefill allocation policies",
        );
    }

    if topology_mismatch {
        return json_error(StatusCode::BAD_REQUEST, "Inconsistent prefill topology");
    }

    let topo = state.topology.load();
    tracing::debug!(
        dp_group,
        cp = body.attn_cp_rank,
        tp = body.attn_tp_rank,
        pp = body.pp_rank,
        rank_ip = %body.rank_ip,
        rank_port = body.rank_port,
        registered = topo.prefill_ranks.len(),
        expected = topo.expected(),
        "registered prefill bootstrap rank"
    );
    "OK".into_response()
}

async fn route_get(
    State(state): State<Arc<Registry>>,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    // A missing, empty (Python truthiness), or non-integer param → 400.
    let rank = |k: &str| query.get(k).and_then(|v| v.trim().parse::<i64>().ok());
    let (Some(dp), Some(cp), Some(tp), Some(pp)) = (
        rank("prefill_dp_rank"),
        rank("prefill_cp_rank"),
        rank("target_tp_rank"),
        rank("target_pp_rank"),
    ) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Missing inputs for bootstrap server.",
        );
    };

    let topo = state.topology.load();
    // Python checks readiness in both branches; hoisted, same behavior.
    if !topo.is_ready() {
        let registered_count = topo.prefill_ranks.len();
        return json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            &format!(
                "Prefill server not fully registered yet ({registered_count} workers registered)."
            ),
        );
    }

    if (dp, cp, tp, pp) == (-1, -1, -1, -1) {
        // Aggregate-topology sentinel.
        return Json(PrefillServerInfo {
            attn_tp_size: topo.attn_tp_size.unwrap(),
            attn_cp_size: topo.attn_cp_size.unwrap(),
            dp_size: topo.dp_size.unwrap(),
            pp_size: topo.pp_size.unwrap(),
            page_size: topo.page_size,
            kv_cache_dtype: topo.kv_cache_dtype.clone(),
            kv_cache_layout: topo.kv_cache_layout.clone(),
            kv_layout: topo.kv_layout.clone(),
            dsv41_spec_layout: topo.dsv41_spec_layout.clone(),
            follow_bootstrap_room: topo.follow_bootstrap_room.unwrap_or(true),
            enable_dsa_cache_layer_split: topo.enable_dsa_cache_layer_split.unwrap_or(false),
            cp_cache_layer_split: topo.cp_cache_layer_split.unwrap_or(false),
            decode_allocation_policy: topo.decode_allocation_policy.clone().unwrap(),
            prefill_http_port: topo.prefill_http_port,
            prefill_http_endpoints: topo.prefill_http_endpoints.clone(),
        })
        .into_response();
    }

    match topo.prefill_ranks.get(&(dp, cp, tp, pp)) {
        Some(info) => Json(info.clone()).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            format!(
                "Bootstrap info not found for dp_rank={dp} cp_rank={cp} \
                 tp_rank={tp} pp_rank={pp}"
            ),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct RegisterDpRank {
    #[serde(deserialize_with = "parse_int")]
    bootstrap_room: i64,
    #[serde(deserialize_with = "parse_int")]
    dp_rank: i64,
}

async fn register_dp_rank(
    State(state): State<Arc<Registry>>,
    Json(body): Json<RegisterDpRank>,
) -> Response {
    state.rooms.insert(
        body.bootstrap_room,
        RoomEntry {
            dp_rank: body.dp_rank,
            registered_at: Instant::now(),
        },
    );
    "OK".into_response()
}

#[derive(Deserialize)]
struct QueryDpRanks {
    #[serde(deserialize_with = "parse_int_vec")]
    bootstrap_rooms: Vec<i64>,
}

/// Unknown rooms are silently omitted from the response, not an error. JSON
/// object keys are strings — Python's `str(room_int)` for free.
async fn query_dp_ranks(
    State(state): State<Arc<Registry>>,
    Json(body): Json<QueryDpRanks>,
) -> Response {
    let result: HashMap<String, i64> = body
        .bootstrap_rooms
        .iter()
        .filter_map(|room| Some((room.to_string(), state.rooms.dp_rank(*room)?)))
        .collect();
    Json(result).into_response()
}

/// The API listener owns its scheduler-backed `/health`. The dedicated
/// bootstrap listener adds Python-compatible liveness when these routes are
/// assembled in `http::app`, without weakening API readiness.
fn router(state: Arc<Registry>) -> Router {
    Router::new()
        // Unmatched methods on a routed path get axum's built-in 405, matching
        // Python's explicit method_not_allowed branch.
        .route("/route", put(route_put).get(route_get))
        .route("/register_dp_rank", post(register_dp_rank))
        .route("/query_dp_ranks", post(query_dp_ranks))
        .with_state(state)
}

/// Drop room entries
async fn cleanup_sweeper(state: Arc<Registry>) {
    let cleanup_interval = Duration::from_secs(
        environ::env_i64(
            ENTRY_CLEANUP_INTERVAL_ENV,
            ENTRY_CLEANUP_INTERVAL_DEFAULT_SECS as i64,
        )
        .max(0) as u64,
    );
    loop {
        tokio::time::sleep(cleanup_interval).await;
        state.rooms.sweep(cleanup_interval);
    }
}

pub(crate) fn router_and_sweeper() -> (Router, impl std::future::Future<Output = ()>) {
    let state = Arc::new(Registry::default());
    let sweeper = cleanup_sweeper(state.clone());
    (router(state), sweeper)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::config::{
        DisaggregationMode, RuntimeConfig, RustServerServerArgs, ServerArgs,
    };
    use crate::runtime::Runtime;
    use std::io::{Read, Write};
    use std::net::SocketAddr;

    /// Minimal HTTP/1.1 client (same style as the `runtime` tests): returns
    /// `(status, body)`.
    fn request(
        addr: SocketAddr,
        method: &str,
        path_query: &str,
        body: Option<&serde_json::Value>,
    ) -> (u16, String) {
        let body = body.map(|b| b.to_string()).unwrap_or_default();
        let mut conn = std::net::TcpStream::connect(addr).expect("connect");
        let req = format!(
            "{method} {path_query} HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        conn.write_all(req.as_bytes()).unwrap();
        let mut response = String::new();
        conn.read_to_string(&mut response).unwrap();
        let status = response
            .split_whitespace()
            .nth(1)
            .expect("status line")
            .parse()
            .expect("status code");
        let body = response
            .split_once("\r\n\r\n")
            .map(|(_, b)| b.to_string())
            .unwrap_or_default();
        (status, body)
    }

    fn put_route(overrides: serde_json::Value) -> serde_json::Value {
        let mut body = serde_json::json!({
            "attn_tp_size": 1, "attn_tp_rank": 0,
            "attn_cp_size": 1, "attn_cp_rank": 0,
            "attn_dp_size": 1, "attn_dp_rank": 0,
            "pp_size": 1, "pp_rank": 0,
            "system_dp_size": 1, "system_dp_rank": 0,
            "rank_ip": "10.0.0.1", "rank_port": 17000,
            "page_size": 64, "kv_cache_dtype": "auto",
            "load_balance_method": "follow_bootstrap_room",
            "enable_dsa_cache_layer_split": false,
            "prefill_http_port": 30000,
        });
        body.as_object_mut()
            .unwrap()
            .extend(overrides.as_object().unwrap().clone());
        body
    }

    const SENTINEL: &str =
        "/route?prefill_dp_rank=-1&prefill_cp_rank=-1&target_tp_rank=-1&target_pp_rank=-1";

    #[test]
    fn shared_registry_retains_the_http_listener_of_each_p_rank() {
        let (_rt, addr) = start_on_free_port();
        for (rank, endpoint) in [(0, "10.0.0.1:30000"), (1, "[2001:db8::2]:30000")] {
            let row = put_route(serde_json::json!({
                "attn_dp_size": 2, "attn_dp_rank": rank,
                "prefill_http_endpoint": endpoint,
            }));
            assert_eq!(request(addr, "PUT", "/route", Some(&row)).0, 200);
            if rank == 0 {
                let mut partial = row.clone();
                partial["attn_dp_rank"] = 1.into();
                partial
                    .as_object_mut()
                    .unwrap()
                    .remove("prefill_http_endpoint");
                assert_eq!(request(addr, "PUT", "/route", Some(&partial)).0, 200);
                assert_eq!(request(addr, "GET", SENTINEL, None).0, 503);
            }
        }
        let (status, body) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 200);
        let info: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(info["prefill_http_port"], 30000);
        assert_eq!(info["prefill_http_endpoints"]["0"], "10.0.0.1:30000");
        assert_eq!(info["prefill_http_endpoints"]["1"], "[2001:db8::2]:30000");
    }

    /// Minimal boot config (same shape as the `runtime` tests): no tokenizer
    /// load, a complete default `model_config`, and the given PD role.
    fn test_server_args(disaggregation_mode: DisaggregationMode) -> ServerArgs {
        ServerArgs {
            skip_tokenizer_init: true,
            disaggregation_mode,
            ..Default::default()
        }
    }

    /// Pick a free port (probe-bind pattern, as in the `runtime` tests) and
    /// boot the full runtime there with the bootstrap registry mounted — the
    /// registry serves on the api listener, so these tests also pin the merge
    /// wiring (including the `enable_pd_bootstrap()` derivation from the
    /// role), not just the handlers.
    fn start_on_free_port() -> (Runtime, SocketAddr) {
        start_runtime(test_server_args(DisaggregationMode::Prefill))
    }

    fn start_runtime(server_args: ServerArgs) -> (Runtime, SocketAddr) {
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);
        let cfg = RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr: addr,
                http_api_worker_num: 1,
                ..Default::default()
            },
            server_args: Arc::new(server_args),
        };
        (
            crate::runtime::start(cfg, None).expect("start runtime"),
            addr,
        )
    }

    /// Decode heartbeats use the dedicated bootstrap port, not the inference
    /// port. A missing liveness route marks healthy prefill peers as failed.
    #[test]
    fn dedicated_bootstrap_heartbeat_preserves_api_readiness() {
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let bootstrap_addr = probe.local_addr().unwrap();
        let mut args = test_server_args(DisaggregationMode::Prefill);
        args.deployment_info.disaggregation_bootstrap_port = Some(bootstrap_addr.port());
        drop(probe);
        let (_rt, api_addr) = start_runtime(args);

        // Python answers liveness even before ranks have registered. The API
        // must remain unready until its scheduler completes warmup.
        assert_eq!(
            request(bootstrap_addr, "GET", "/health", None),
            (200, "OK".into())
        );
        assert_eq!(request(bootstrap_addr, "GET", SENTINEL, None).0, 503);
        assert_eq!(request(api_addr, "GET", "/health", None).0, 503);
        assert_eq!(
            request(bootstrap_addr, "GET", "/health_live", None),
            (200, "OK".into())
        );
        assert_eq!(request(api_addr, "GET", "/health_live", None).0, 503);

        let body = put_route(serde_json::json!({}));
        assert_eq!(request(bootstrap_addr, "PUT", "/route", Some(&body)).0, 200);
        // Both listeners must share the same registry.
        assert_eq!(request(api_addr, "GET", SENTINEL, None).0, 200);
        assert_eq!(
            request(bootstrap_addr, "GET", "/health", None),
            (200, "OK".into())
        );
        assert_eq!(request(api_addr, "GET", "/health", None).0, 503);
        assert_eq!(request(bootstrap_addr, "POST", "/health", None).0, 405);
    }

    /// The full wire contract the Python decode side / PD router depends on:
    /// 503 until every rank is registered, the `-1` sentinel returning
    /// `PrefillServerInfo` with Python's exact field names, per-rank lookup
    /// returning `PrefillRankInfo`, 404 for an unknown rank, 400 for missing
    /// params, and `int(...)`-style acceptance of a string `rank_port`. Field
    /// names and status codes are external literals owned by
    /// disaggregation/common/conn.py — this pins the copy.
    #[test]
    fn route_contract_matches_python_client() {
        let (_rt, addr) = start_on_free_port();

        // Not registered yet → 503 (the decode side retries on exactly this).
        let (status, _) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 503);

        // Missing/empty params → 400.
        let (status, _) = request(addr, "GET", "/route?prefill_dp_rank=0", None);
        assert_eq!(status, 400);
        let (status, _) = request(
            addr,
            "GET",
            "/route?prefill_dp_rank=0&prefill_cp_rank=&target_tp_rank=0&target_pp_rank=0",
            None,
        );
        assert_eq!(status, 400);

        // Register the single rank; rank_port as a STRING (Python coerces
        // with `int(data["rank_port"])`, so the wire tolerates it).
        let body = put_route(serde_json::json!({"rank_port": "17000"}));
        let (status, text) = request(addr, "PUT", "/route", Some(&body));
        assert_eq!((status, text.as_str()), (200, "OK"));

        // Sentinel now serves the topology, keys verbatim from
        // `dataclasses.asdict(PrefillServerInfo)`.
        let (status, body) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 200);
        let info: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            info,
            serde_json::json!({
                "attn_tp_size": 1, "attn_cp_size": 1, "dp_size": 1, "pp_size": 1,
                "page_size": 64, "kv_cache_dtype": "auto",
                "kv_cache_layout": null,
                "follow_bootstrap_room": true,
                "enable_dsa_cache_layer_split": false,
                "cp_cache_layer_split": false,
                "decode_allocation_policy": "early",
                "prefill_http_port": 30000,
            })
        );

        // Per-rank lookup: `PrefillRankInfo` shape, rank_port back as an int.
        let (status, body) = request(
            addr,
            "GET",
            "/route?prefill_dp_rank=0&prefill_cp_rank=0&target_tp_rank=0&target_pp_rank=0",
            None,
        );
        assert_eq!(status, 200);
        let rank: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            rank,
            serde_json::json!({"rank_ip": "10.0.0.1", "rank_port": 17000})
        );

        // Unknown rank → 404 (ready, but no such entry).
        let (status, _) = request(
            addr,
            "GET",
            "/route?prefill_dp_rank=1&prefill_cp_rank=0&target_tp_rank=0&target_pp_rank=0",
            None,
        );
        assert_eq!(status, 404);
    }

    #[test]
    fn rank_process_identity_survives_endpoint_reuse() {
        let (_rt, addr) = start_on_free_port();
        let path = "/route?prefill_dp_rank=0&prefill_cp_rank=0&target_tp_rank=0&target_pp_rank=0";
        for instance in [
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        ] {
            let body = put_route(serde_json::json!({"control_instance_id": instance}));
            let (status, _) = request(addr, "PUT", "/route", Some(&body));
            assert_eq!(status, 200);
            let (status, body) = request(addr, "GET", path, None);
            assert_eq!(status, 200);
            let rank: serde_json::Value = serde_json::from_str(&body).unwrap();
            assert_eq!(rank["rank_ip"], "10.0.0.1");
            assert_eq!(rank["rank_port"], 17000);
            assert_eq!(rank["control_instance_id"], instance);
        }
    }

    #[test]
    fn dspark_layout_round_trip_and_rank_mismatch() {
        let (_rt, addr) = start_on_free_port();
        let layout = serde_json::json!({"num_draft_tokens": 6, "state_item_lens": [[4096]]});
        let body = put_route(serde_json::json!({"dsv41_spec_layout": layout}));
        assert_eq!(request(addr, "PUT", "/route", Some(&body)).0, 200);
        let (status, body) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 200);
        let info: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(info["dsv41_spec_layout"], layout);

        let incompatible = put_route(serde_json::json!({"dsv41_spec_layout": null}));
        assert_eq!(request(addr, "PUT", "/route", Some(&incompatible)).0, 400);
        let (_, body) = request(addr, "GET", SENTINEL, None);
        let info: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(info["dsv41_spec_layout"], layout);
    }

    /// The V4.1 decode guard must see CP LayerSplit independently of the older
    /// DSA flag. Dropping it made a healthy CP8 prefill crash decode at first use.
    #[test]
    fn cp_layer_split_and_allocation_policy_reach_decode() {
        let (_rt, addr) = start_on_free_port();
        let layout = serde_json::json!({"num_draft_tokens": 6, "state_item_lens": [[4096]]});
        for rank in 0..8 {
            let row = put_route(serde_json::json!({
                "attn_cp_size": 8, "attn_cp_rank": rank,
                "cp_cache_layer_split": true,
                "kv_cache_layout": "layer_first",
                "dsv41_spec_layout": layout,
                "decode_allocation_policy": "prefill_complete",
            }));
            assert_eq!(request(addr, "PUT", "/route", Some(&row)).0, 200);
        }
        let (status, body) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 200);
        let info: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(info["attn_tp_size"], 1);
        assert_eq!(info["attn_cp_size"], 8);
        assert_eq!(info["cp_cache_layer_split"], true);
        assert_eq!(info["enable_dsa_cache_layer_split"], false);
        assert_eq!(info["kv_cache_layout"], "layer_first");
        assert_eq!(info["dsv41_spec_layout"], layout);
        assert_eq!(info["decode_allocation_policy"], "prefill_complete");

        let incompatible = put_route(serde_json::json!({"dsv41_spec_layout": layout}));
        let (status, body) = request(addr, "PUT", "/route", Some(&incompatible));
        assert_eq!(status, 400);
        assert!(body.contains("allocation policies"));
        let (_, body) = request(addr, "GET", SENTINEL, None);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&body).unwrap(),
            info
        );
    }

    /// System-dp topology derivation: with `system_dp_size > 1` the dp axis
    /// (readiness expectation AND rank keying) comes from `system_dp_*`, not
    /// `attn_dp_*` — a "looks equivalent" simplification to always using
    /// `attn_dp_*` passes single-dp tests but strands multi-dp deployments at
    /// 503 / wrong-rank routes.
    #[test]
    fn attention_dp_accepts_mirrored_scheduler_ranks_and_preserves_kv_endpoints() {
        let (_rt, addr) = start_on_free_port();
        for (attn, system) in [(8, 8), (-1, -1), (2, 3), (7, -1)] {
            let row = put_route(serde_json::json!({
                "attn_dp_size": 8, "attn_dp_rank": attn, "system_dp_rank": system,
            }));
            assert_eq!(request(addr, "PUT", "/route", Some(&row)).0, 400);
        }
        for rank in (0..8).rev() {
            let row = put_route(serde_json::json!({
                "attn_dp_size": 8, "attn_dp_rank": rank, "system_dp_rank": rank,
                "rank_port": 41000 + rank,
            }));
            for _ in 0..2 {
                assert_eq!(request(addr, "PUT", "/route", Some(&row)).0, 200);
            }
            if rank != 0 {
                assert_eq!(request(addr, "GET", SENTINEL, None).0, 503);
            }
        }
        let (status, body) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 200);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&body).unwrap()["dp_size"],
            8
        );
        for rank in 0..8 {
            let path = format!(
                "/route?prefill_dp_rank={rank}&prefill_cp_rank=0&target_tp_rank=0&target_pp_rank=0"
            );
            let (status, body) = request(addr, "GET", &path, None);
            assert_eq!(status, 200);
            let endpoint: serde_json::Value = serde_json::from_str(&body).unwrap();
            assert_eq!(endpoint["rank_port"], 41000 + rank);
        }
    }

    #[test]
    fn system_dp_drives_readiness_and_rank_keys() {
        let (_rt, addr) = start_on_free_port();

        let rank0 = put_route(serde_json::json!({
            "system_dp_size": 2, "system_dp_rank": 0, "rank_ip": "10.0.0.1",
        }));
        let (status, _) = request(addr, "PUT", "/route", Some(&rank0));
        assert_eq!(status, 200);

        // An HTTP retry may replace the endpoint but cannot fill a different slot.
        assert_eq!(request(addr, "PUT", "/route", Some(&rank0)).0, 200);
        for bad in [
            serde_json::json!({"system_dp_size": 2, "system_dp_rank": 2}),
            serde_json::json!({"system_dp_size": 2, "attn_tp_rank": -1}),
            serde_json::json!({"system_dp_size": 3, "system_dp_rank": 1}),
            serde_json::json!({"attn_dp_size": 2, "attn_dp_rank": 1}),
            serde_json::json!({"system_dp_size": 2, "system_dp_rank": 1, "cp_cache_layer_split": true}),
        ] {
            assert_eq!(request(addr, "PUT", "/route", Some(&put_route(bad))).0, 400);
        }
        // dp_size resolved to system_dp_size=2 → one registration isn't ready.
        let (status, _) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 503);

        let rank1 = put_route(serde_json::json!({
            "system_dp_size": 2, "system_dp_rank": 1, "rank_ip": "10.0.0.2",
        }));
        let (status, _) = request(addr, "PUT", "/route", Some(&rank1));
        assert_eq!(status, 200);

        let (status, body) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 200);
        let info: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(info["dp_size"], 2);

        // Ranks are keyed by system_dp_rank: dp=1 must be the second rank's ip.
        let (status, body) = request(
            addr,
            "GET",
            "/route?prefill_dp_rank=1&prefill_cp_rank=0&target_tp_rank=0&target_pp_rank=0",
            None,
        );
        assert_eq!(status, 200);
        let rank: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(rank["rank_ip"], "10.0.0.2");
    }

    /// The PD router's room→dp-rank side channel: register/query round-trip
    /// with Python's `{str(room): dp_rank}` response shape, unknown rooms
    /// silently omitted (not an error). (`/health` liveness now belongs to the
    /// api router the registry is merged into.)
    #[test]
    fn dp_rank_round_trip() {
        let (_rt, addr) = start_on_free_port();

        let (status, text) = request(
            addr,
            "POST",
            "/register_dp_rank",
            Some(&serde_json::json!({"bootstrap_room": 42, "dp_rank": 3})),
        );
        assert_eq!((status, text.as_str()), (200, "OK"));

        let (status, body) = request(
            addr,
            "POST",
            "/query_dp_ranks",
            Some(&serde_json::json!({"bootstrap_rooms": [42, 99]})),
        );
        assert_eq!(status, 200);
        let result: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(result, serde_json::json!({"42": 3}));
    }

    /// The registry mounts only on prefill (`enable_pd_bootstrap()`): a
    /// non-prefill server must 404 the bootstrap routes rather than host an
    /// empty replica — that replica would answer 503 "not registered" forever,
    /// hiding a misdirected decode/router behind its retry loop.
    #[test]
    fn routes_absent_off_prefill() {
        let (_rt, addr) = start_runtime(test_server_args(DisaggregationMode::Null));

        let (status, _) = request(addr, "GET", SENTINEL, None);
        assert_eq!(status, 404);
        let (status, _) = request(
            addr,
            "PUT",
            "/route",
            Some(&put_route(serde_json::json!({}))),
        );
        assert_eq!(status, 404);
    }
}
