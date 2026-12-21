//! Deployment-internal directory routes. Gate this listener at the deployment
//! network boundary, just like the existing PD bootstrap registration routes.
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::{
    Json, Router,
    body::Body,
    extract::{Request, State},
    http::StatusCode,
    middleware::Next,
    response::{IntoResponse, Response},
    routing::{get, post, put},
};
use serde::Deserialize;
use serde_json::json;

use super::app::AppState;
use crate::api_server::core::dp_registry::{Registration, Registry, Report, Topology};

pub type SharedRegistry = Arc<Mutex<Registry>>;

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/v1/dp_state", get(view))
        .route("/internal/dp_members", post(register))
        .route("/internal/dp_reports", put(report))
        .route("/internal/dp_topology", put(topology))
        .layer(axum::extract::DefaultBodyLimit::max(1024 * 1024))
}

fn error(message: String) -> Response {
    (
        StatusCode::CONFLICT,
        Json(json!({"error": {"code": "dp_state_conflict", "message": message}})),
    )
        .into_response()
}

async fn view(State(s): State<Arc<AppState>>) -> Response {
    (
        [(axum::http::header::CACHE_CONTROL, "no-store")],
        Json(
            s.dp_registry
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .view(Instant::now()),
        ),
    )
        .into_response()
}

async fn register(State(s): State<Arc<AppState>>, Json(body): Json<Registration>) -> Response {
    match s
        .dp_registry
        .as_ref()
        .unwrap()
        .lock()
        .unwrap()
        .register(body, Instant::now())
    {
        Ok(lease) => Json(lease).into_response(),
        Err(e) => error(e),
    }
}

async fn report(State(s): State<Arc<AppState>>, Json(body): Json<Report>) -> Response {
    match s
        .dp_registry
        .as_ref()
        .unwrap()
        .lock()
        .unwrap()
        .report(body, Instant::now())
    {
        Ok(accepted) => Json(json!({"accepted": accepted})).into_response(),
        Err(e) => error(e),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TopologyUpdate {
    collector_epoch: String,
    expected_deployment_revision: u64,
    topology: Topology,
}

async fn topology(State(s): State<Arc<AppState>>, Json(body): Json<TopologyUpdate>) -> Response {
    let mut registry = s.dp_registry.as_ref().unwrap().lock().unwrap();
    match registry.replace_topology(
        &body.collector_epoch,
        body.expected_deployment_revision,
        body.topology,
        Instant::now(),
    ) {
        Ok(()) => Json(registry.view(Instant::now())).into_response(),
        Err(e) => error(e),
    }
}

/// Readiness and optional instance fencing precede body preparation/admission.
/// AIgate dispatches and cancels by listener address and public RID without an
/// instance header. Internal callers can still fence a known incarnation by
/// supplying the header; a stale value must never silently become unfenced.
pub(super) async fn fence(
    State(s): State<Arc<AppState>>,
    request: Request<Body>,
    next: Next,
) -> Response {
    let direct = s.server_args.routing.as_ref();
    let path = request.uri().path();
    // Prepared execution also submits work to the scheduler. Fence it before
    // upload and RID reservation, without blocking CPU-only prompt preparation.
    if matches!(
        path,
        "/generate"
            | "/v1/chat/completions"
            | "/v1/completions"
            | "/internal/v1/chat/completions/prepared"
    ) && !s.core.is_ready()
    {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": {
            "code": "engine_not_ready", "message": "Startup warmup is not complete"
        }}))).into_response();
    }
    if let Some(config) = direct {
        if !config.ready()
            && !matches!(
                path,
                "/server_info"
                    | "/v2/loads"
                    | "/server_info/dp"
                    | "/server_info/rank"
                    | "/get_server_info"
                    | "/get_model_info"
                    | "/model_info"
                    | "/v1/models"
            )
            && !path.starts_with("/metrics")
        {
            return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error":{"code":"engine_not_ready","message":"Engine startup is not complete"}}))).into_response();
        }
    }
    if let Some(expected) = request.headers().get("x-sglang-instance-id") {
        let actual = direct
            .map(|c| c.identity.source_instance_id.as_str())
            .or_else(|| {
                s.server_args
                    .dp_state
                    .as_ref()
                    .map(|c| c.source_instance_id.as_str())
            });
        if actual.is_none() || expected.to_str().ok() != actual {
            return error("selected scheduler instance is no longer serving".into());
        }
    }
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_server::core::dp_registry::tests::config;
    use crate::api_server::core::{CoreConfig, CoreHandle, CoreMetadata};
    use crate::message::{config::ServerArgs, request::GenerationPolicy};
    use axum::{body::to_bytes, middleware};
    use tower::ServiceExt;

    fn app() -> Router {
        let config = config();
        let registry = Registry::new(config.clone(), Instant::now()).unwrap();
        let args = Arc::new(ServerArgs {
            dp_state: Some(config),
            ..Default::default()
        });
        let core = CoreHandle::new(
            flume::unbounded().0,
            flume::unbounded().0,
            CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                startup_ready: false,
                is_disaggregation: false,
                mm_limits: Default::default(),
                media_url_policy: Default::default(),
                metadata: CoreMetadata::from(args.as_ref()),
            },
        );
        let state = Arc::new(AppState {
            core,
            generation_policy: GenerationPolicy::from(args.as_ref()),
            server_args: args,
            workers: Default::default(),
            codec: None,
            chat_formatter: None,
            dp_registry: Some(Arc::new(Mutex::new(registry))),
        });
        routes()
            .merge(super::super::native_api::routes())
            .merge(super::super::openai::routes())
            .layer(middleware::from_fn_with_state(state.clone(), fence))
            .layer(axum::extract::DefaultBodyLimit::disable())
            .with_state(state)
    }

    #[tokio::test]
    async fn warming_fences_public_and_prepared_generation_before_body_parsing() {
        let app = app();
        for path in [
            "/generate",
            "/v1/chat/completions",
            "/v1/completions",
            "/internal/v1/chat/completions/prepared",
        ] {
            let request = Request::post(path).body(Body::empty()).unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            let body = to_bytes(response.into_body(), 4096).await.unwrap();
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(json["error"]["code"], "engine_not_ready", "{path}");
        }
    }

    #[tokio::test]
    async fn directory_is_uncached_bounded_and_fenced_before_body_parsing() {
        let app = app();
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/dp_state")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["cache-control"], "no-store");
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                .unwrap();
        assert_eq!(body["expected_members"], 9);
        assert_eq!(body["members"].as_array().unwrap().len(), 9);
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/internal/dp_members")
                    .header("x-sglang-instance-id", "retired")
                    .body(Body::from("invalid json"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/internal/dp_members")
                    .header("content-type", "application/json")
                    .body(Body::from(" ".repeat(1024 * 1024 + 1)))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }
}
