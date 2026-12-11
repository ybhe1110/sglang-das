use super::app::AppState;
use axum::{
    body::Body,
    extract::{MatchedPath, Request, State},
    middleware::Next,
    response::Response,
};
use futures::StreamExt;
use std::sync::Arc;

/// The guard covers upload, handler execution and the entire response body.
/// Dropping an unpolled/partially consumed SSE body releases active gauges too.
pub(super) async fn track(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    // Bound unknown-path cardinality. Matched route templates match Python's labels.
    let endpoint = request
        .extensions()
        .get::<MatchedPath>()
        .map(|p| p.as_str())
        .unwrap_or("unmatched")
        .to_owned();
    let method = request.method().as_str().to_owned();
    let routing_key = request
        .headers()
        .get("x-smg-routing-key")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let guard = state
        .core
        .metrics()
        .http(endpoint.clone(), method, routing_key);
    let started = std::time::Instant::now();
    let response = next.run(request).await;
    if endpoint == "/v1/loads" {
        state
            .core
            .metrics()
            .loads_duration(started.elapsed().as_secs_f64());
    }
    guard.response(response.status().as_u16());
    let (parts, body) = response.into_parts();
    let stream = async_stream::stream! {
        let _guard = guard;
        let mut stream = body.into_data_stream();
        while let Some(chunk) = stream.next().await { yield chunk; }
    };
    Response::from_parts(parts, Body::from_stream(stream))
}
