//! Optional bounded DP diagnostics, separate from the nonblocking discovery read.
use super::app::AppState;
use crate::message::info::InternalState;
use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use futures::{StreamExt, stream};
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};

fn rank_snapshot(config: &crate::utils::load_stream::RoutingConfig) -> Value {
    let identity = &config.identity;
    let (states, cache) = config.runtime_state.snapshot(config.sample_ttl_ms);
    json!({
        "listener_identity": {
            "group_id": identity.group_id,
            "engine_id": identity.engine_id,
            "engine_generation": identity.engine_generation,
            "role": identity.role,
            "global_dp_rank": identity.global_dp_rank,
            "source_instance_id": identity.source_instance_id,
        },
        "runtime_state_cache": cache,
        "load_monitor": {"engine_ready": config.ready()},
        "internal_states": states,
    })
}

/// Internal leaf of on-demand /server_info/dp diagnostics. AIgate discovery
/// reads complete startup identities from the base /server_info directory.
/// Keep this bounded snapshot separate from full launch metadata.
pub(super) async fn rank(State(state): State<Arc<AppState>>) -> Response {
    let Some(config) = &state.server_args.routing else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    (
        [(axum::http::header::CACHE_CONTROL, "no-store")],
        Json(rank_snapshot(config)),
    )
        .into_response()
}

pub(super) async fn dp(State(state): State<Arc<AppState>>) -> Response {
    let Some(config) = &state.server_args.routing else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":"DP diagnostics require a direct-rank directory"})),
        )
            .into_response();
    };
    let Ok(_request) = state.workers.diagnostics.requests.try_acquire() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error":"DP diagnostics capacity exhausted"})),
        )
            .into_response();
    };
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    let client = CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_millis(750))
            .build()
            .unwrap()
    });
    let semaphore = state.workers.diagnostics.peers.clone();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
    // Keep at most 16 response futures alive, even for a 4096-rank directory.
    // The deadline includes queueing behind other diagnostic queries.
    let tasks = stream::iter(config.dp_listeners.iter().cloned())
        .map(|member| {
            let client = client.clone();
            let semaphore = semaphore.clone();
            let state = state.clone();
            async move {
                let identity = json!({
                    "group_id": member.group_id,
                    "engine_id": member.engine_id,
                    "engine_generation": member.engine_generation,
                    "role": member.role,
                    "global_dp_rank": member.global_dp_rank,
                    "source_instance_id": member.source_instance_id,
                });
                let read = async {
                    let _permit = semaphore.acquire().await.map_err(|_| "unavailable")?;
                    if tokio::time::Instant::now() >= deadline {
                        return Err("timeout");
                    }
                    let sent = std::time::Instant::now();
                    let own_id = &state
                        .server_args
                        .routing
                        .as_ref()
                        .unwrap()
                        .identity
                        .source_instance_id;
                    let body = if &member.source_instance_id == own_id {
                        rank_snapshot(state.server_args.routing.as_ref().unwrap())
                    } else {
                        let mut response = client
                            .get(format!("http://{}/server_info/rank", member.http_address))
                            .header("x-sglang-instance-id", &member.source_instance_id)
                            .send()
                            .await
                            .map_err(|_| "unreachable")?;
                        if response.status() == reqwest::StatusCode::CONFLICT {
                            return Err("identity_mismatch");
                        }
                        if !response.status().is_success() {
                            return Err("http_error");
                        }
                        let mut bytes = Vec::new();
                        while let Some(chunk) = response.chunk().await.map_err(|_| "unreachable")? {
                            if bytes.len() + chunk.len() > 512 * 1024 {
                                return Err("response_too_large");
                            }
                            bytes.extend_from_slice(&chunk);
                        }
                        serde_json::from_slice::<Value>(&bytes).map_err(|_| "invalid_response")?
                    };
                    if body.get("listener_identity") != Some(&identity) {
                        return Err("identity_mismatch");
                    }
                    let states: Vec<InternalState> =
                        serde_json::from_value(body["internal_states"].clone())
                            .map_err(|_| "invalid_response")?;
                    if states.len() > 1 {
                        return Err("invalid_response");
                    }
                    let mut cache = body["runtime_state_cache"].clone();
                    let reported = cache["status"]
                        .as_str()
                        .filter(|v| matches!(*v, "fresh" | "stale" | "warming"))
                        .ok_or("invalid_response")?
                        .to_owned();
                    let ready = body["load_monitor"]["engine_ready"]
                        .as_bool()
                        .ok_or("invalid_response")?;
                    let ttl = cache["ttl_ms"]
                        .as_u64()
                        .filter(|n| *n > 0 && *n <= 300_000)
                        .ok_or("invalid_response")?;
                    let status = if cache["available"] == false {
                        if !states.is_empty() || reported != "warming" {
                            return Err("invalid_response");
                        }
                        "warming"
                    } else {
                        if cache["available"] != true || states.len() != 1 || reported == "warming"
                        {
                            return Err("invalid_response");
                        }
                        // Receipt must never renew a remote sample. Charge the full RTT
                        // conservatively, including remote processing and body transfer.
                        let age =
                            cache["age_ms"]
                                .as_u64()
                                .ok_or("invalid_response")?
                                .saturating_add(
                                    sent.elapsed().as_millis().min(u64::MAX as u128) as u64
                                );
                        cache["age_ms"] = age.into();
                        if age < ttl && reported != "stale" {
                            "fresh"
                        } else {
                            "stale"
                        }
                    };
                    cache["status"] = status.into();
                    Ok(json!({
                        "identity": identity,
                        "url": format!("http://{}", member.http_address),
                        "status": status,
                        "runtime_state_cache": cache,
                        "engine_ready": ready,
                        "internal_states": states,
                    }))
                };
                let result = tokio::time::timeout_at(deadline, read)
                    .await
                    .unwrap_or(Err("timeout"));
                result.unwrap_or_else(|error| {
                    json!({
                        "identity": identity,
                        "url": format!("http://{}", member.http_address),
                        "status": error,
                        "runtime_state_cache": null,
                        "internal_states": [],
                        "error": error,
                    })
                })
            }
        })
        .buffer_unordered(16);
    futures::pin_mut!(tasks);
    let mut ranks = Vec::new();
    let mut state_bytes = 0;
    while let Some(mut rank) = tasks.next().await {
        let bytes = serde_json::to_vec(&rank["internal_states"]).unwrap().len();
        if state_bytes + bytes > 8 * 1024 * 1024 {
            rank["status"] = "aggregate_limit".into();
            rank["error"] = "aggregate diagnostic state exceeds limit".into();
            rank["internal_states"] = json!([]);
            rank["runtime_state_cache"] = Value::Null;
            rank["engine_ready"] = Value::Null;
        } else {
            state_bytes += bytes;
        }
        ranks.push(rank);
    }
    ranks.sort_by_key(|v| v["identity"]["global_dp_rank"].as_u64());
    let partial = ranks.iter().any(|v| v["status"] != "fresh");
    (
        [(axum::http::header::CACHE_CONTROL, "no-store")],
        Json(json!({
            "schema_version": 1,
            "scope": "engine",
            "group_id": config.identity.group_id,
            "engine_id": config.identity.engine_id,
            "engine_generation": config.identity.engine_generation,
            "partial": partial,
            "ranks": ranks,
        })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        api_server::core::{CoreConfig, CoreHandle, CoreMetadata},
        message::{config::ServerArgs, request::GenerationPolicy},
    };

    #[tokio::test]
    async fn concurrent_diagnostics_share_admission_and_peer_limits() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let peak = Arc::new(AtomicUsize::new(0));
        let active = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let peer_address = listener.local_addr().unwrap();
        let mut config = crate::utils::load_stream::tests::config(
            "127.0.0.1:30000".parse().unwrap(),
            "127.0.0.1:30001".parse().unwrap(),
        );
        let original = config.identity.clone();
        // One mock HTTP server supplies independently fenced rank responses.
        for rank in 1..=24 {
            let mut peer = original.clone();
            peer.global_dp_rank = rank;
            peer.source_instance_id = format!("rank-{rank}");
            peer.http_address = peer_address.to_string();
            config.dp_listeners.push(peer);
        }
        config
            .runtime_state
            .publish(br#"{"world_size":25}"#, 0)
            .unwrap();
        let app = axum::Router::new().route("/server_info/rank", axum::routing::get({
            let peak = peak.clone();
            move |headers: axum::http::HeaderMap| {
                let active = active.clone(); let peak = peak.clone(); let original = original.clone();
                async move {
                    let n = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(n, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(30)).await;
                    active.fetch_sub(1, Ordering::SeqCst);
                    let id = headers["x-sglang-instance-id"].to_str().unwrap();
                    let rank: u32 = id.strip_prefix("rank-").unwrap().parse().unwrap();
                    Json(json!({"listener_identity":{"group_id":original.group_id,"engine_id":original.engine_id,
                        "engine_generation":original.engine_generation,"role":original.role,"global_dp_rank":rank,"source_instance_id":id},
                        "runtime_state_cache":{"available":true,"status":"fresh","age_ms":0,"ttl_ms":5000},
                        "load_monitor":{"engine_ready":true},"internal_states":[{"world_size":25}]}))
                }
            }
        }));
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let args = Arc::new(ServerArgs {
            routing: Some(config),
            ..Default::default()
        });
        let (tx, rx) = flume::unbounded();
        let state = Arc::new(AppState {
            core: CoreHandle::new(
                tx,
                flume::unbounded().0,
                CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    startup_ready: false,
                    is_disaggregation: true,
                    mm_limits: Default::default(),
                    media_url_policy: Default::default(),
                    metadata: CoreMetadata::from(args.as_ref()),
                },
            ),
            generation_policy: GenerationPolicy::from(args.as_ref()),
            server_args: args,
            workers: Default::default(),
            codec: None,
            chat_formatter: None,
            dp_registry: None,
        });
        let first = state.workers.diagnostics.requests.try_acquire().unwrap();
        let second = state.workers.diagnostics.requests.try_acquire().unwrap();
        assert_eq!(
            dp(State(state.clone())).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        drop((first, second));
        let (a, b) = tokio::join!(dp(State(state.clone())), dp(State(state.clone())));
        for response in [a, b] {
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let view: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(view["ranks"].as_array().unwrap().len(), 25);
            assert_eq!(view["partial"], false, "{view}");
        }
        assert!(peak.load(Ordering::SeqCst) <= 16);
        assert!(rx.try_recv().is_err());
        let compact = rank_snapshot(state.server_args.routing.as_ref().unwrap());
        assert!(compact.get("dp_listeners").is_none());
        assert!(compact.get("launch_command").is_none());
        server.abort();
    }
    #[tokio::test]
    async fn peer_restart_is_reported_without_exposing_retired_state() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let peer_address = listener.local_addr().unwrap();
        let mut config = crate::utils::load_stream::tests::config(
            "127.0.0.1:30000".parse().unwrap(),
            "127.0.0.1:30001".parse().unwrap(),
        );
        let mut peer = config.identity.clone();
        peer.global_dp_rank = 1;
        peer.source_instance_id = "expected-peer".into();
        peer.http_address = peer_address.to_string();
        config.dp_listeners.push(peer);
        let body = json!({"listener_identity":{"group_id":config.identity.group_id,"engine_id":config.identity.engine_id,
            "engine_generation":"retired-generation","role":config.identity.role,"global_dp_rank":1,"source_instance_id":"expected-peer"},
            "runtime_state_cache":{"available":true,"status":"fresh","age_ms":0,"ttl_ms":1000},"internal_states":[{"last_gen_throughput":999}]});
        let server = tokio::spawn(async move {
            let app = axum::Router::new().route(
                "/server_info/rank",
                axum::routing::get(move |headers: axum::http::HeaderMap| {
                    let body = body.clone();
                    async move {
                        assert_eq!(headers["x-sglang-instance-id"], "expected-peer");
                        Json(body)
                    }
                }),
            );
            axum::serve(listener, app).await.unwrap();
        });
        let args = Arc::new(ServerArgs {
            routing: Some(config),
            ..Default::default()
        });
        let (tx, rx) = flume::unbounded();
        let core = CoreHandle::new(
            tx,
            flume::unbounded().0,
            CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                startup_ready: false,
                is_disaggregation: true,
                mm_limits: Default::default(),
                media_url_policy: Default::default(),
                metadata: CoreMetadata::from(args.as_ref()),
            },
        );
        let state = Arc::new(AppState {
            core,
            server_args: args.clone(),
            generation_policy: GenerationPolicy::from(args.as_ref()),
            workers: Default::default(),
            codec: None,
            chat_formatter: None,
            dp_registry: None,
        });
        let response = dp(State(state)).await;
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let view: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(view["ranks"][0]["status"], "warming");
        assert_eq!(view["ranks"][1]["status"], "identity_mismatch");
        assert_eq!(view["ranks"][1]["internal_states"], json!([]));
        assert!(!String::from_utf8_lossy(&bytes).contains("999"));
        assert!(
            rx.try_recv().is_err(),
            "diagnostics must never enqueue scheduler work"
        );
        server.abort();
    }
}
