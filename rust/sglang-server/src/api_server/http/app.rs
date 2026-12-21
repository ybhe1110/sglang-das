//! Router assembly and the shared handler state: every endpoint module
//! registers its routes here, and [`serve`] runs the assembled app on the
//! pre-bound listener until shutdown.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;

use super::{info, loads, metrics, native_api, openai};
use crate::HttpLayer;
use crate::api_server::core::CoreHandle;
use crate::api_server::disaggregation::bootstrap as pd_bootstrap;
use crate::api_server::log;
use crate::message::config::ServerArgs;
use crate::message::request::GenerationPolicy;
use crate::utils::environ;

/// HTTP adapter state: the shared core capability, immutable server
/// configuration needed for HTTP request preparation, and the chat formatter.
///
/// axum clones the router state into **every** request, so it is mounted as
/// `Arc<AppState>` — one refcount bump per request instead of cloning the
/// core handle and chat formatter. Deliberately not `Clone`, so it
/// can only be shared through that `Arc`.
pub(super) struct AppState {
    pub(super) core: CoreHandle,
    pub(super) server_args: Arc<ServerArgs>,
    pub(super) generation_policy: GenerationPolicy,
    pub(super) workers: super::work::HttpWorkers,
    pub(super) codec: Option<Arc<dyn super::work::Codec>>,
    pub(super) dp_registry: Option<super::dp_state::SharedRegistry>,
    pub(super) chat_formatter: Option<openai::ChatFormatter>,
}

/// Bootstrap must be reachable during PD initialization. Start the warmup
/// clock only when the embedded scheduler actually polls its ingress queue.
#[derive(Default)]
pub(crate) struct Startup {
    started: std::sync::OnceLock<()>,
    wake: tokio::sync::Notify,
    failure: std::sync::OnceLock<String>,
}

impl Startup {
    pub(crate) fn scheduler_started(&self) {
        self.started.get_or_init(|| self.wake.notify_one());
    }

    pub(crate) fn failure(&self) -> Option<&str> {
        self.failure.get().map(String::as_str)
    }

    pub(crate) async fn run(
        &self,
        core: &CoreHandle,
        args: &ServerArgs,
        budget: Duration,
    ) {
        if core.is_ready() {
            return;
        }
        self.wake.notified().await;
        // Dropping the future cancels the active internal generation via
        // RuntimeCall before publishing the failure to the scheduler.
        let error = match tokio::time::timeout(budget, core.warm_up(args)).await {
            Ok(Ok(())) => {
                core.mark_ready();
                tracing::info!("The server is fired up and ready to roll!");
                return;
            }
            Ok(Err(e)) => format!("startup warmup failed: {e}"),
            Err(_) => format!("startup warmup timed out after {budget:?}"),
        };
        tracing::error!(%error, "scheduler startup failed");
        let _ = self.failure.set(error);
    }
}

/// Serve the configured listener with the supplied core, workers and codec.
/// Reuse the formatter that produced the Prepared Chat identity when provided.
/// Returns on shutdown or when the listener stops.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn serve(
    listener: std::net::TcpListener,
    core: CoreHandle,
    server_args: Arc<ServerArgs>,
    // Whether this listener serves the node's `/metrics`.
    metrics_listener: bool,
    http_layer: Option<HttpLayer>,
    // The runtime's shutdown signal, shared with every worker stage: it fires
    // (disconnects) when `Runtime::request_shutdown` drops the sender, at
    // which point `serve` stops accepting and its in-flight handlers are
    // aborted with the api runtime.
    shutdown: flume::Receiver<()>,
    workers: super::work::HttpWorkers,
    codec: Option<Arc<dyn super::work::Codec>>,
    prepared_formatter: Option<openai::ChatFormatter>,
    bootstrap_listener: Option<std::net::TcpListener>,
    startup: Arc<Startup>,
) {
    let chat_formatter = prepared_formatter.or_else(|| {
        openai::load_chat_support(&server_args, false)
            .expect("ordinary chat support is optional")
            .map(|(formatter, _)| formatter)
    });
    let generation_policy = GenerationPolicy::from(server_args.as_ref());
    let state = Arc::new(AppState {
        dp_registry: server_args
            .dp_state
            .as_ref()
            .filter(|c| c.collector)
            .map(|config| {
                Arc::new(std::sync::Mutex::new(
                    crate::api_server::core::dp_registry::Registry::new(
                        config.clone(),
                        std::time::Instant::now(),
                    )
                    .expect("validated dp-state configuration"),
                ))
            }),
        core,
        server_args: server_args.clone(),
        generation_policy,
        chat_formatter,
        workers,
        codec,
    });
    // Cancelled with the api runtime on shutdown.
    let warmup_core = state.core.clone();
    let args = server_args.clone();
    tokio::spawn(async move {
        let secs = match environ::env_i64("SGLANG_WARMUP_TIMEOUT", -1) {
            t if t > 0 => t as u64,
            _ if args.is_disaggregation() => 1800,
            _ => 600,
        };
        startup
            .run(&warmup_core, &args, Duration::from_secs(secs))
            .await;
    });

    // Each endpoint module registers its own routes and merges here.
    let mut router = Router::new()
        .merge(info::routes())
        .merge(loads::routes())
        .merge(native_api::routes())
        .merge(openai::routes());
    if server_args.metrics.is_some() {
        router = router.merge(metrics::rank_routes());
    }
    if server_args.metrics.is_some() && metrics_listener {
        router = router.merge(metrics::routes());
    }
    if state.dp_registry.is_some() {
        router = router.merge(super::dp_state::routes());
    }
    router = router.layer(axum::middleware::from_fn_with_state(
        state.clone(),
        super::dp_state::fence,
    ));

    if server_args.metrics.is_some() {
        router = router.layer(axum::middleware::from_fn_with_state(
            state.clone(),
            super::observability::track,
        ));
    }

    // API-key auth is not implemented. Both Python and Rust startup validation
    // reject configured API/admin keys instead of silently ignoring them.
    //
    // Utility and generation preparation enforce their limits while streaming the body.
    let mut app = router
        .layer(axum::extract::DefaultBodyLimit::disable())
        .with_state(state);
    if let Some(http_layer) = http_layer {
        app = http_layer(app);
    }

    // Prefill-only KV bootstrap registry. Merged AFTER `with_state` — its
    // router carries its own Arc<Registry> state, so it cannot merge into the
    // Router<Arc<AppState>> above — and before `log::apply`, so bootstrap traffic
    // shows in the access log.
    if server_args.enable_pd_bootstrap() {
        let (routes, sweeper) = pd_bootstrap::router_and_sweeper();
        tokio::spawn(sweeper); // cancelled with the runtime on shutdown
        if let Some(listener) = bootstrap_listener {
            let listener =
                tokio::net::TcpListener::from_std(listener).expect("adopt bootstrap listener");
            app = app.merge(routes.clone());
            // Decode heartbeats probe the independent bootstrap port, even
            // while no inference is running. Match CommonKVBootstrapServer's
            // liveness response without replacing the API's readiness probe.
            let routes = routes
                .route("/health", axum::routing::get(|| async { "OK" }))
                .route("/health_live", axum::routing::get(|| async { "OK" }));
            tokio::spawn(async move {
                if let Err(error) = axum::serve(listener, routes).await {
                    tracing::error!(%error, "PD bootstrap listener exited");
                }
            });
        } else {
            app = app.merge(routes);
        }
        tracing::info!("PD KV bootstrap registry mounted on the api listener");
    }

    // Apply logging and access log middleware.
    let app = log::apply(app, &server_args);

    // The listener was already bound synchronously in `runtime::start` (so a port
    // conflict fails startup); adopt it into the tokio reactor here.
    let listener = match tokio::net::TcpListener::from_std(listener) {
        Ok(l) => l,
        Err(e) => {
            tracing::error!(error = %e, "failed to adopt pre-bound listener");
            return;
        }
    };
    // `with_connect_info` exposes the peer address to the access-log middleware.
    let serve = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    );
    tokio::select! {
        r = serve => {
            if let Err(e) = r {
                tracing::error!(error = %e, "axum serve exited");
            }
        }
        _ = shutdown.recv_async() => {
            tracing::info!("shutdown: stopping accepts, aborting in-flight handlers");
        }
    }
}
