//! `GET /metrics`: the port of Python's `add_prometheus_middleware`. With
//! `--enable-metrics` every process writes its prometheus_client samples
//! under `PROMETHEUS_MULTIPROC_DIR`; each scrape merges all of them and
//! renders the text format (see [`crate::utils::prometheus`]), off the GIL.

use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;

use super::app::AppState;
use crate::utils::prometheus;

/// Python's `CONTENT_TYPE_PLAIN_0_0_4`, the type it answers a scrape that
/// does not ask for OpenMetrics.
const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Native counters on every listener, without re-merging Python mmap files.
/// The base listener uses this endpoint to cover the node's complete directory.
pub(super) fn rank_routes() -> Router<Arc<AppState>> {
    Router::new().route("/metrics/rust", get(rank_metrics))
}

async fn rank_metrics(State(state): State<Arc<AppState>>) -> Response {
    let mut response = (
        [(header::CONTENT_TYPE, CONTENT_TYPE)],
        format!(
            "{}{}",
            state
                .workers
                .metrics(state.server_args.deployment_info.dp_rank.unwrap_or(0)),
            state.core.metrics().render()
        ),
    )
        .into_response();
    if let Some(config) = &state.server_args.routing {
        if let Ok(value) = config.identity.source_instance_id.parse() {
            response.headers_mut().insert("x-sglang-instance-id", value);
        }
    }
    response
}

async fn collect_native(state: &AppState) -> String {
    use std::fmt::Write;
    let own_rank = state.server_args.deployment_info.dp_rank.unwrap_or(0);
    let mut result = format!(
        "{}{}",
        state.workers.metrics(own_rank),
        state.core.metrics().render()
    );
    let Some(config) = &state.server_args.routing else {
        return result;
    };
    let own: std::net::SocketAddr = config
        .identity
        .http_address
        .parse()
        .expect("validated address");
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    let client = CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .no_proxy()
            .timeout(std::time::Duration::from_millis(750))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("metrics HTTP client")
    });
    let _ = writeln!(
        result,
        "sglang:rust_http_metrics_rank_up{{dp_rank=\"{own_rank}\"}} 1"
    );
    let semaphore = state.workers.metric_scrapes.peers.clone();
    let mut pending = tokio::task::JoinSet::new();
    for member in &config.dp_listeners {
        let address: std::net::SocketAddr = member.http_address.parse().expect("validated address");
        if address.ip() != own.ip() || member.global_dp_rank == own_rank {
            continue;
        }
        let member = member.clone();
        let client = client.clone();
        let semaphore = semaphore.clone();
        pending.spawn(async move {
            let read = async {
                let _permit = semaphore.acquire().await.ok()?;
                let mut response = client
                    .get(format!("http://{}/metrics/rust", member.http_address))
                    .header("x-sglang-instance-id", &member.source_instance_id)
                    .send()
                    .await
                    .ok()?;
                if !response.status().is_success()
                    || response
                        .headers()
                        .get("x-sglang-instance-id")
                        .and_then(|v| v.to_str().ok())
                        != Some(member.source_instance_id.as_str())
                {
                    return None;
                }
                let mut bytes = Vec::new();
                while let Some(chunk) = response.chunk().await.ok()? {
                    if bytes.len() + chunk.len() > 8 * 1024 * 1024 {
                        return None;
                    };
                    bytes.extend_from_slice(&chunk);
                }
                String::from_utf8(bytes).ok()
            };
            // Bound the entire scrape, including time waiting for fanout slots.
            let text = tokio::time::timeout(std::time::Duration::from_secs(1), read)
                .await
                .ok()
                .flatten();
            (member.global_dp_rank, text)
        });
    }
    while let Some(Ok((rank, text))) = pending.join_next().await {
        let _ = writeln!(
            result,
            "sglang:rust_http_metrics_rank_up{{dp_rank=\"{rank}\"}} {}",
            u8::from(text.is_some())
        );
        if let Some(text) = text {
            result.push_str(&text);
        }
    }
    merge_native(&result)
}

/// Ranks expose the same Python label sets. Sum counters, histogram buckets
/// and live gauges before publishing so a scrape never contains duplicate series.
fn merge_native(text: &str) -> String {
    use std::{
        collections::{BTreeMap, BTreeSet},
        fmt::Write,
    };
    let mut headers = BTreeMap::<String, Vec<String>>::new();
    let mut samples = BTreeMap::<String, f64>::new();
    let mut order = Vec::new();
    let mut seen_headers = BTreeSet::new();
    for line in text.lines() {
        if line.starts_with("# ") {
            if let Some(name) = line.split_whitespace().nth(2) {
                if seen_headers.insert(line.to_owned()) {
                    headers
                        .entry(name.to_owned())
                        .or_default()
                        .push(line.to_owned());
                }
            }
        } else if let Some((key, value)) = line.rsplit_once(' ') {
            if let Ok(value) = value.parse::<f64>() {
                if !samples.contains_key(key) {
                    order.push(key.to_owned());
                }
                *samples.entry(key.to_owned()).or_default() += value;
            }
        }
    }
    let mut families = BTreeMap::<String, Vec<String>>::new();
    for key in order {
        let name = key.split('{').next().unwrap();
        let family = if headers.contains_key(name) {
            name
        } else {
            ["_total", "_bucket", "_sum", "_count"]
                .into_iter()
                .find_map(|suffix| {
                    name.strip_suffix(suffix)
                        .filter(|base| headers.contains_key(*base))
                })
                .unwrap_or(name)
        };
        families.entry(family.to_owned()).or_default().push(key);
    }
    let mut result = String::new();
    for (family, keys) in families {
        if let Some(headers) = headers.get(&family) {
            for header in headers {
                let _ = writeln!(result, "{header}");
            }
        }
        // Preserve the producer's numeric bucket order and family grouping.
        for key in keys {
            let _ = writeln!(result, "{key} {}", samples[&key]);
        }
    }
    result
}

/// Mounted only when metrics are enabled; Python has no `/metrics` otherwise.
/// Python's mount also answers any `/metrics` subpath.
pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/metrics", get(metrics))
        .route("/metrics/", get(metrics))
        .route("/metrics/{*path}", get(metrics))
}

async fn metrics(State(state): State<Arc<AppState>>) -> Response {
    let Some(config) = &state.server_args.metrics else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(_request) = state.workers.metric_scrapes.requests.try_acquire() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            "metrics scrape capacity exhausted",
        )
            .into_response();
    };
    let dir = PathBuf::from(&config.multiproc_dir);
    // Reading and merging every process's files is blocking file I/O.
    let collected = tokio::task::spawn_blocking(move || {
        let files = prometheus::read_dir_files(&dir)?;
        let families = prometheus::merge(
            files
                .iter()
                .map(|(name, data)| (name.as_str(), data.as_slice())),
        );
        Ok::<_, std::io::Error>(prometheus::render(&families))
    })
    .await;
    match collected {
        Ok(Ok(mut text)) => {
            text.push_str(&collect_native(&state).await);
            ([(header::CONTENT_TYPE, CONTENT_TYPE)], text).into_response()
        }
        Ok(Err(error)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("reading {}: {error}", config.multiproc_dir),
        )
            .into_response(),
        Err(error) => (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::config::{MetricsConfig, ServerArgs};
    use axum::body::Body;
    use axum::http::Request;
    use tower::ServiceExt;

    fn app(metrics: Option<MetricsConfig>) -> Router {
        let server_args = Arc::new(ServerArgs {
            metrics,
            ..Default::default()
        });
        let state = Arc::new(AppState {
            dp_registry: None,
            core: crate::api_server::core::CoreHandle::new(
                flume::unbounded().0,
                flume::unbounded().0,
                crate::api_server::core::CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    media_url_policy: Default::default(),
                    metadata: Default::default(),
                },
            ),
            generation_policy: crate::message::request::GenerationPolicy::from(
                server_args.as_ref(),
            ),
            server_args,
            workers: Default::default(),
            codec: None,
            chat_formatter: None,
        });
        routes().with_state(state)
    }

    async fn get(app: Router, uri: &str) -> (StatusCode, String, String) {
        let response = app
            .oneshot(Request::get(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let content_type = response
            .headers()
            .get(header::CONTENT_TYPE)
            .map(|value| value.to_str().unwrap().to_owned())
            .unwrap_or_default();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        (
            status,
            content_type,
            String::from_utf8(body.to_vec()).unwrap(),
        )
    }

    /// A scrape merges every process's file in the directory; a missing
    /// directory is a 500, as Python's collector raises.
    #[tokio::test]
    async fn serves_the_merged_directory() {
        let dir = std::env::temp_dir().join(format!("metrics-route-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Two processes' counter files for one series.
        let file = |value: f64| {
            let key = br#"["sglang:x", "sglang:x_total", {}, "X."]"#;
            let mut data = vec![0u8; 8];
            data.extend_from_slice(&(key.len() as u32).to_le_bytes());
            data.extend_from_slice(key);
            data.extend_from_slice(b"    ");
            data.extend_from_slice(&value.to_le_bytes());
            data.extend_from_slice(&0f64.to_le_bytes());
            let used = data.len() as u32;
            data[..4].copy_from_slice(&used.to_le_bytes());
            data
        };
        std::fs::write(dir.join("counter_1.db"), file(2.0)).unwrap();
        std::fs::write(dir.join("counter_2.db"), file(3.0)).unwrap();
        let config = MetricsConfig {
            multiproc_dir: dir.to_string_lossy().into_owned(),
        };
        let expected =
            "# HELP sglang:x_total X.\n# TYPE sglang:x_total counter\nsglang:x_total 5.0\n";
        for uri in ["/metrics", "/metrics/", "/metrics/any"] {
            let (status, content_type, body) = get(app(Some(config.clone())), uri).await;
            assert_eq!(status, StatusCode::OK, "{uri}");
            assert_eq!(content_type, CONTENT_TYPE);
            assert!(body.starts_with(expected));
            assert!(
                body.lines()
                    .any(|line| line == r#"sglang:rust_http_in_flight{lane="long",dp_rank="0"} 0"#)
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
        let (status, _, _) = get(app(Some(config)), "/metrics").await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    }
}
