//! Rank-local checks, aggregated over the immutable Engine directory. No
//! scheduler collective may wait for a different HTTP listener to receive work.
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{app::AppState, info::CheckWeightsBody, native_api::native_error};
use crate::utils::load_stream::RoutingIdentity;

const TIMEOUT: Duration = Duration::from_secs(300);
const MAX_RANK_BYTES: usize = 16 * 1024 * 1024;

pub(super) async fn check_engine(state: Arc<AppState>, body: CheckWeightsBody) -> Response {
    let config = state
        .server_args
        .routing
        .as_ref()
        .expect("direct-rank directory");
    match collect(&config.dp_listeners, &body, TIMEOUT).await {
        Ok(value) => Json(value).into_response(),
        Err(error) => native_error(StatusCode::SERVICE_UNAVAILABLE, &error, false),
    }
}

async fn collect(
    members: &[RoutingIdentity],
    body: &CheckWeightsBody,
    timeout: Duration,
) -> Result<Value, String> {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    let client = CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(5))
            .timeout(TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("weights HTTP client")
    });
    let permits = Arc::new(tokio::sync::Semaphore::new(16));
    let mut pending = tokio::task::JoinSet::new();
    for member in members {
        let (member, body, client, permits) = (
            member.clone(),
            body.clone(),
            client.clone(),
            permits.clone(),
        );
        pending.spawn(async move {
            let result = async {
                let _permit = permits.acquire().await.map_err(|e| e.to_string())?;
                let mut response = client
                    .post(format!(
                        "http://{}/weights_checker/rank",
                        member.http_address
                    ))
                    .header("x-sglang-instance-id", &member.source_instance_id)
                    .json(&body)
                    .send()
                    .await
                    .map_err(|e| e.to_string())?;
                if !response.status().is_success()
                    || response
                        .headers()
                        .get("x-sglang-instance-id")
                        .and_then(|v| v.to_str().ok())
                        != Some(member.source_instance_id.as_str())
                {
                    return Err("rank unavailable or instance changed".to_string());
                }
                let mut bytes = Vec::new();
                while let Some(chunk) = response.chunk().await.map_err(|e| e.to_string())? {
                    if bytes.len() + chunk.len() > MAX_RANK_BYTES {
                        return Err("rank response too large".into());
                    }
                    bytes.extend_from_slice(&chunk);
                }
                let value: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
                if value["success"] != true || value["scope"] != "rank" {
                    return Err("rank check failed or incompatible rank endpoint".into());
                }
                Ok(value)
            };
            let result = tokio::time::timeout(timeout, result)
                .await
                .map_err(|_| "rank check timed out".to_string())
                .and_then(|v| v);
            (member.global_dp_rank, result)
        });
    }
    let mut replies = BTreeMap::new();
    while let Some(result) = pending.join_next().await {
        let (rank, value) = result.map_err(|e| e.to_string())?;
        let value = value.map_err(|e| {
            format!("weights_checker DP rank {rank}: {e}; Engine result incomplete")
        })?;
        if replies.insert(rank, value).is_some() {
            return Err("duplicate DP rank".into());
        }
    }
    merge(replies, members.len())
}

fn merge(replies: BTreeMap<u32, Value>, count: usize) -> Result<Value, String> {
    if count == 0 || replies.len() != count {
        return Err("incomplete Engine checksums".into());
    }
    let mut records = BTreeMap::new();
    let mut with_records = 0;
    for (dp_rank, reply) in replies {
        if let Some(ranks) = reply.get("ranks") {
            with_records += 1;
            let ranks = ranks
                .as_array()
                .filter(|v| !v.is_empty())
                .ok_or("empty rank checksum records")?;
            for record in ranks {
                let infos = record["parallelism_info"]
                    .as_array()
                    .filter(|v| !v.is_empty())
                    .ok_or("missing checksum placement")?;
                let info = &infos[0];
                let rank = info["rank"].as_u64().ok_or("missing WORLD rank")?;
                let tp_rank = info["tp_rank"].as_u64().ok_or("missing TP rank")?;
                let tp_size = info["tp_size"].as_u64().ok_or("missing TP size")?;
                if tp_size < count as u64
                    || tp_size % count as u64 != 0
                    || tp_rank >= tp_size
                    || tp_rank / (tp_size / count as u64) != u64::from(dp_rank)
                    || infos.iter().any(|v| v["rank"].as_u64() != Some(rank))
                    || record["per_gpu_checksum"].as_str().is_none()
                    || records.insert(rank, record.clone()).is_some()
                {
                    return Err("checksum placement does not match the Engine directory".into());
                }
            }
            let tp_size = ranks[0]["parallelism_info"][0]["tp_size"].as_u64().unwrap();
            if ranks.len() as u64 != tp_size / count as u64 {
                return Err("incomplete attention-group checksums".into());
            }
        }
    }
    if with_records != 0 && with_records != count {
        return Err("inconsistent checksum payloads".into());
    }
    let mut result =
        json!({"success":true,"message":"Success.","scope":"engine","dp_ranks_checked":count});
    if !records.is_empty() {
        let mut digest = Sha256::new();
        for record in records.values() {
            digest.update(record["per_gpu_checksum"].as_str().unwrap().as_bytes());
        }
        result["per_engine_checksum"] = format!("{:x}", digest.finalize()).into();
        result["ranks"] = records.into_values().collect::<Vec<_>>().into();
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, http::HeaderMap, routing::post};

    fn record(rank: u32) -> Value {
        json!({"success":true,"scope":"rank","ranks":[{"per_gpu_checksum":format!("sum-{rank}"),
            "parallelism_info":[{"rank":rank,"tp_rank":rank,"tp_size":2}]}]})
    }

    async fn peer(
        rank: u32,
        stale: bool,
        delay: Duration,
    ) -> (RoutingIdentity, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let id = format!("process-{rank}");
        let expected = id.clone();
        let app = Router::new().route(
            "/weights_checker/rank",
            post(move |headers: HeaderMap, Json(body): Json<Value>| {
                let expected = expected.clone();
                async move {
                    assert_eq!(headers["x-sglang-instance-id"], expected);
                    assert_eq!(body["action"], "checksum");
                    tokio::time::sleep(delay).await;
                    (
                        [(
                            "x-sglang-instance-id",
                            if stale {
                                "replacement".to_owned()
                            } else {
                                expected
                            },
                        )],
                        Json(record(rank)),
                    )
                }
            }),
        );
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (
            RoutingIdentity {
                group_id: "g".into(),
                engine_id: "e".into(),
                engine_generation: "gen".into(),
                role: "decode".into(),
                global_dp_rank: rank,
                source_instance_id: id,
                http_address: address,
                grpc_address: "127.0.0.1:1".into(),
                bootstrap_address: None,
            },
            task,
        )
    }

    #[tokio::test]
    async fn collects_all_ranks_and_rejects_restarts_and_unresponsive_peers() {
        for (stale, delay, success) in [
            (false, Duration::ZERO, true),
            (true, Duration::ZERO, false),
            (false, Duration::from_secs(2), false),
        ] {
            let (a, ta) = peer(0, false, Duration::ZERO).await;
            let (b, tb) = peer(1, stale, delay).await;
            let result = collect(
                &[b, a],
                &CheckWeightsBody::default(),
                Duration::from_millis(200),
            )
            .await;
            ta.abort();
            tb.abort();
            assert_eq!(result.is_ok(), success, "{result:?}");
            if let Ok(value) = result {
                assert_eq!(value["ranks"][0]["per_gpu_checksum"], "sum-0");
                assert_eq!(value["ranks"][1]["per_gpu_checksum"], "sum-1");
                assert_eq!(
                    value["per_engine_checksum"],
                    format!("{:x}", Sha256::digest(b"sum-0sum-1"))
                );
            }
        }
    }

    #[test]
    fn a_partial_or_misrouted_checksum_is_never_an_engine_checksum() {
        let records = BTreeMap::from([(0, record(0)), (1, record(1))]);
        assert!(merge(records.clone(), 2).is_ok());
        assert!(merge(BTreeMap::from([(0, record(0))]), 2).is_err());
        let mut wrong = records.clone();
        wrong.insert(1, record(0));
        assert!(merge(wrong, 2).is_err());
        let mut missing = records;
        missing
            .get_mut(&1)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove("ranks");
        assert!(merge(missing, 2).is_err());
    }
}
