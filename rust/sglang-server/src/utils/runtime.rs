//! Runtime bootstrap: wires channels, pins CPU-bound pools, starts the tokio
//! API server, and returns a handle the Python boundary uses for
//! `recv_requests` and `push_decode_result_batch`.
//!
//! Thread layout:
//!   * API transports — one tokio multi-thread runtime (I/O bound), pinned core set A
//!   * Tokenizer      — N pinned OS threads (CPU bound), core set B
//!   * Detokenizer    — M pinned OS threads (CPU bound), core set C
//!   * To_scheduler   — 1 thread driving the FSM
//!   * From_scheduler — 1 thread draining the scheduler → detok shards
//!   * MM workers     — K unpinned OS threads, spawned late via
//!     [`Runtime::start_mm_workers`] (multimodal models only)
//!
//! Keeping CPU-bound tokenize/detokenize off the async executor avoids stalling
//! the HTTP/gRPC worker threads.

use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::HttpLayer;
use crate::message::config::RuntimeConfig;
use crate::message::detok::DetokMsg;

use super::threads::{join_all_with_timeout, plan_cores, spawn_pool};
use crate::tokenizer_manager::channel::{
    FromSchedulerRx, FromSchedulerTx, ToSchedulerRx, ToSchedulerTx, from_scheduler, to_scheduler,
};
use crate::tokenizer_manager::wiring::{Senders, TmEvent};
use crate::utils::sock::bind_tcp_listener;
use crate::{
    api_server, tokenizer_manager, tokenizer_manager::detokenizer, tokenizer_manager::tokenizer,
};

/// A pipeline stage that owns its channel handles + config and runs a blocking
/// loop until its inbox closes.
pub trait Runnable: Send + 'static {
    fn run(self);
}

/// Live runtime. Held by the pyo3 bridge; the Python boundary reads the `to_scheduler_rx` channel,
/// and write to `from_scheduler_tx` channel. `request_shutdown` (also run on `Drop`) stops every stage.
pub struct Runtime {
    pub(crate) startup: Arc<api_server::http::app::Startup>,
    pub dp_samples: Option<Arc<super::dp_reporter::SampleSlot>>,
    pub load_samples: Option<Arc<super::load_stream::SampleSlot>>,
    pub to_scheduler_rx: ToSchedulerRx,
    pub from_scheduler_tx: FromSchedulerTx,
    /// Wiring for the late-spawned MM pool ([`Runtime::start_mm_workers`]).
    mm_wiring: crate::multi_modality::worker::MmWiring,
    /// Worker join handles, joined by `request_shutdown` / `Drop`.
    threads: Mutex<Vec<JoinHandle<()>>>,
    /// The single shutdown sender.
    shutdown_tx: Mutex<Option<flume::Sender<()>>>,
}

/// Deadline for joining worker threads on shutdown. Past it we abandon the join
/// so process teardown can't deadlock on a worker that somehow failed to exit.
const SHUTDOWN_JOIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

impl Runtime {
    /// Build the family context from `spec` and spawn `workers`
    /// `mm-worker-{i}` threads into the shutdown join set — late, once Python
    /// has built the mm spec (`Server.start_mm_workers`).
    ///
    /// Deliberately unpinned: the threads inherit the launch thread's affinity,
    /// already narrowed by `RustServer.launch` to the server cores, so bursty
    /// MM preprocessing floats over that whole set (rather than owning cores
    /// that idle between bursts) and never preempts the scheduler's reserved
    /// cores.
    pub fn start_mm_workers(
        &self,
        spec: crate::message::config::MmSpec,
        workers: usize,
    ) -> Result<(), String> {
        let ctx = Arc::new(crate::multi_modality::worker::MmContext::new(spec)?);
        self.spawn_mm_pool(workers, ctx);
        Ok(())
    }

    /// Start the shared worker pool with a processor supplied by an external
    /// model package. `feature_shm` is that package's `_use_feature_shm`
    /// answer: place feature tensors in POSIX shm for the TP broadcast.
    pub fn start_mm_workers_with_processor(
        &self,
        processor: Arc<dyn crate::multi_modality::worker::MmProcessor>,
        workers: usize,
        feature_shm: bool,
    ) {
        let ctx = Arc::new(crate::multi_modality::worker::MmContext::with_processor(
            processor,
            feature_shm,
        ));
        self.spawn_mm_pool(workers, ctx);
    }

    fn spawn_mm_pool(&self, workers: usize, ctx: Arc<crate::multi_modality::worker::MmContext>) {
        let mut threads = self.threads.lock().unwrap();
        spawn_pool("mm-worker", None, workers.max(1), &mut threads, |_| {
            crate::multi_modality::worker::MmWorker::new(
                self.mm_wiring.mm_rx.clone(),
                self.mm_wiring.tm_tx.clone(),
                ctx.clone(),
            )
        });
    }

    /// Stop the runtime and join every worker thread (with a bounded wait).
    pub fn request_shutdown(&self) {
        drop(self.shutdown_tx.lock().unwrap().take());
        // Idempotent: a `Drop` after an explicit shutdown finds nothing to join.
        let handles = std::mem::take(&mut *self.threads.lock().unwrap());
        if !join_all_with_timeout(handles, SHUTDOWN_JOIN_TIMEOUT) {
            tracing::warn!(
                "shutdown: workers did not exit within {SHUTDOWN_JOIN_TIMEOUT:?}; abandoning join"
            );
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.request_shutdown();
    }
}

/// Boot the whole frontend, `http_layer` wrapping the HTTP app (see
/// [`HttpLayer`]). Returns once threads are spawned (non-blocking).
/// The provided config also selects the optional Prepared Chat renderer and identity.
/// `Err` on a startup misconfiguration (e.g. no tokenizer for a non-skip server).
pub fn start(cfg: RuntimeConfig, http_layer: Option<HttpLayer>) -> Result<Runtime, String> {
    let rt = start_embedded(cfg, http_layer)?;
    // Standalone runtime callers already own a scheduler.
    rt.startup.scheduler_started();
    Ok(rt)
}

pub(crate) fn start_embedded(
    cfg: RuntimeConfig,
    http_layer: Option<HttpLayer>,
) -> Result<Runtime, String> {
    let startup = Arc::new(api_server::http::app::Startup::default());
    if let Some(config) = &cfg.server_args.routing {
        config.validate(&cfg.server_args)?;
        let http: std::net::SocketAddr = config
            .identity
            .http_address
            .parse()
            .map_err(|_| "invalid routing HTTP address")?;
        let grpc: std::net::SocketAddr = config
            .identity
            .grpc_address
            .parse()
            .map_err(|_| "invalid routing gRPC address")?;
        if http.port() != cfg.rust_server_args.http_addr.port()
            || Some(grpc.port()) != cfg.rust_server_args.grpc_addr.map(|a| a.port())
        {
            return Err("routing address does not match actual listener ports".into());
        }
    }
    if let Some(config) = &cfg.server_args.dp_state {
        config.validate()?;
        let port = reqwest::Url::parse(&format!("http://{}", config.member.http_address))
            .map_err(|e| e.to_string())?
            .port_or_known_default();
        if port != Some(cfg.rust_server_args.http_addr.port()) {
            return Err("dp-state advertised port does not match the bound listener".into());
        }
        cfg.server_args
            .check_ingress_rank(Some(config.member.key.global_dp_rank.into()))?;
        let role = match cfg.server_args.disaggregation_mode {
            crate::message::config::DisaggregationMode::Prefill => "prefill",
            crate::message::config::DisaggregationMode::Decode => "decode",
            _ => return Err("DP state requires a P/D listener".into()),
        };
        if config.member.key.role != role {
            return Err("DP member role does not match listener".into());
        }
    }
    let dp_samples = cfg
        .server_args
        .dp_state
        .clone()
        .map(super::dp_reporter::SampleSlot::new);
    let (shutdown_tx, shutdown_rx) = flume::unbounded::<()>();
    let mut threads = Vec::new();
    // Resolve the opt-in protocol once, before allocating any workers or CPUs.
    let prepared = api_server::http::work::PreparedStartup::load(&cfg.server_args)
        .map_err(|e| format!("loading prepared chat: {e}"))?;
    let plan = plan_cores(&cfg, prepared.is_some());

    // --- rings (Rust ↔ Python) ---
    let (to_scheduler_tx, to_scheduler_rx): (ToSchedulerTx, ToSchedulerRx) =
        to_scheduler(cfg.rust_server_args.to_scheduler_cap);
    let (from_scheduler_tx, from_scheduler_rx): (FromSchedulerTx, FromSchedulerRx) =
        from_scheduler(cfg.rust_server_args.from_scheduler_cap);

    // --- inter-stage channels ---
    let (tok_manager_tx, tok_manager_rx) =
        flume::bounded::<TmEvent>(cfg.rust_server_args.stage_channel_cap);
    let (tokenizer_tx, tokenizer_rx) =
        flume::bounded::<crate::message::request::Request>(cfg.rust_server_args.stage_channel_cap);
    // Encoding → MM worker pool. Bounded like the other stage edges so a slow
    // pool back-pressures instead of buffering unboundedly.
    let (mm_worker_tx, mm_worker_rx) =
        flume::bounded::<crate::message::request::Request>(cfg.rust_server_args.stage_channel_cap);
    let detokenizer_worker_num = cfg.server_args.detokenizer_worker_num;
    let mut detokenizer_tx = Vec::with_capacity(detokenizer_worker_num);
    let mut detokenizer_rx = Vec::with_capacity(detokenizer_worker_num);
    for _ in 0..detokenizer_worker_num {
        let (tx, rx) = flume::bounded::<DetokMsg>(cfg.rust_server_args.stage_channel_cap);
        detokenizer_tx.push(tx);
        detokenizer_rx.push(rx);
    }

    // Aborts get their own UNBOUNDED lane: on the bounded inbox they are dropped
    // exactly under the overload that makes them necessary (see `Senders::abort`).
    let (abort_tx, abort_rx) = flume::unbounded::<crate::tokenizer_manager::wiring::AbortSource>();
    let senders = Senders {
        tok_manager_tx: tok_manager_tx.clone(),
        abort_tx: abort_tx.clone(),
        tokenizer_tx,
        detokenizer_tx,
    };

    // `skip_tokenizer_init`: clients send token ids and receive token ids — no
    // tokenizer is loaded, and the server emits raw `output_ids` (no decode).
    let skip_tokenizer_init = cfg.server_args.skip_tokenizer_init;

    // The same instance is shared by the tokenizer pool (encode) and the detok
    // shards (decode); `None` only under `skip_tokenizer_init`.
    let dyn_tokenizer = tokenizer::load_tokenizer(
        // Empty only in standalone (test) configs (the Python handoff always
        // resolves it); empty → no tokenizer, allowed only under
        // `skip_tokenizer_init`.
        (!cfg.server_args.tokenizer_path.is_empty()).then_some(&*cfg.server_args.tokenizer_path),
        cfg.server_args.revision.as_deref(),
        skip_tokenizer_init,
    )?;
    // The `TextTokenizer` view of it, for the tokenizer pool. The MM workers
    // never tokenize: a multimodal text prompt passes through the pool first.
    let text_tokenizer: Option<Arc<dyn tokenizer::TextTokenizer>> = dyn_tokenizer
        .as_ref()
        .map(|t| Arc::new(tokenizer::DynamoTokenizer::new(t.clone())) as _);

    // The potentially slow/fallible tokenizer load above happens before the
    // ports become visible. Own both sockets before starting any worker or
    // transport thread, though, so startup remains all-or-nothing: if either
    // configured port is unavailable, both local listeners are dropped and no
    // partial runtime needs cleanup.
    let http_addr = cfg.rust_server_args.http_addr;
    let bind = |kind: &str, addr| -> std::io::Result<std::net::TcpListener> {
        if cfg.server_args.prebound_fds.is_empty() {
            bind_tcp_listener(addr)
        } else {
            let fd = cfg
                .server_args
                .prebound_fds
                .get(kind)
                .ok_or_else(|| std::io::Error::other(format!("missing {kind} reservation")))?;
            super::sock::adopt_listener(*fd, addr)
        }
    };
    let http_listener = bind("http", http_addr)
        .map_err(|e| format!("binding HTTP listener on {http_addr} failed: {e}"))?;
    let grpc_listener = match cfg.rust_server_args.grpc_addr {
        Some(addr) => Some(
            bind("grpc", addr)
                .map_err(|e| format!("binding gRPC listener on {addr} failed: {e}"))?,
        ),
        None => None,
    };

    let bootstrap_listener = if cfg.server_args.enable_pd_bootstrap()
        && cfg.server_args.deployment_info.dp_rank.unwrap_or(0) == 0
    {
        cfg.server_args
            .deployment_info
            .disaggregation_bootstrap_port
            .filter(|&p| p != http_addr.port())
            .map(|port| {
                bind("bootstrap", std::net::SocketAddr::new(http_addr.ip(), port))
                    .map_err(|e| format!("binding PD bootstrap port {port}: {e}"))
            })
            .transpose()?
    } else {
        None
    };
    let (codec, prepared, prepared_formatter) = if let Some(with_specials) = &dyn_tokenizer {
        let without_specials = sglang_processor::load_tokenizer(
            Some(&cfg.server_args.tokenizer_path),
            cfg.server_args.revision.as_deref(),
            false,
        )?;
        let (prepared, formatter, pieces) = if let Some(startup) = prepared {
            let (config, formatter, pieces) = startup.finish(&cfg.server_args)?;
            (Some(config), Some(formatter), Some(pieces))
        } else {
            // Ordinary chat tolerates missing token-piece metadata.
            let pieces = sglang_processor::resolve_model_file(
                &cfg.server_args.tokenizer_path,
                cfg.server_args.revision.as_deref(),
                "tokenizer.json",
            )
            .and_then(|path| std::fs::read(path).ok())
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .map(|json| sglang_processor::openai::TokenPieces::from_tokenizer_json(&json));
            (None, None, pieces)
        };
        let codec = Arc::new(api_server::http::work::DynamoCodec::new(
            api_server::http::work::Dsv41Encoder::load(&cfg.server_args)?,
            with_specials.clone(),
            without_specials,
            pieces,
        )) as Arc<dyn api_server::http::work::Codec>;
        (Some(codec), prepared, formatter)
    } else {
        (None, None, None)
    };
    let workers = api_server::http::work::HttpWorkers::with_prepared(
        &cfg.server_args,
        plan.as_ref().map_or(&[], |p| p.utility.as_slice()),
        plan.as_ref().map_or(&[], |p| p.prepare.as_slice()),
        plan.as_ref().map_or(&[], |p| p.prompt.as_slice()),
        &mut threads,
        prepared,
    )
    .map_err(|e| format!("starting HTTP preparation workers: {e}"))?;

    // --- Detokenizer shards (pinned, CPU bound) ---
    {
        // Default: a real tokenizer decodes to text. `None` (→ `Skip`, raw
        // `output_ids`) only happens under `skip_tokenizer_init` —
        // `load_tokenizer` rejects a non-skip server with no tokenizer.
        let backend = match &dyn_tokenizer {
            Some(t) => detokenizer::DetokenizerBackend::Dynamo(t.clone()),
            None => detokenizer::DetokenizerBackend::Skip,
        };
        let detok_cores = plan.as_ref().map(|p| p.detok.clone());
        // Each shard owns its receiver outright (one consumer per shard), so the
        // owned `detok_rx` Vec is moved out element-by-element via the iterator.
        let count = detokenizer_rx.len();
        let mut detokenizer_rxs = detokenizer_rx.into_iter();
        spawn_pool("detokenizer", detok_cores, count, &mut threads, |i| {
            detokenizer::DetokenizerWorker::new(
                i,
                detokenizer_rxs.next().unwrap(),
                backend.clone(),
                abort_tx.clone(),
            )
        });
    }

    // --- Tokenizer pool (pinned, CPU bound) ---
    // Only spawned when a real tokenizer is loaded; under `skip_tokenizer_init`
    // there is none and request never routes to the pool, so we skip it.
    if let Some(tokenizer) = &text_tokenizer {
        // Reuse the single loaded tokenizer (shared with the detok shards).
        let tokenizer = tokenizer.clone();
        let tok_cores = plan.as_ref().map(|p| p.tok.clone());
        // Workers share the MPMC inbox (`tok_rx`) and the read-only backend, so
        // each gets a cheap clone of both.
        spawn_pool(
            "tokenizer",
            tok_cores,
            cfg.server_args.tokenizer_workers(),
            &mut threads,
            |_i| {
                tokenizer::TokenizerWorker::new(
                    tokenizer_rx.clone(),
                    tok_manager_tx.clone(),
                    tokenizer.clone(),
                )
            },
        );
    }

    // Response heartbeat: bumped per drained frame, watched by `/health_generate`.
    let response_activity: tokenizer_manager::from_scheduler::ActivityCounter =
        Arc::new(std::sync::atomic::AtomicU64::new(0));

    // --- Response dispatcher: drains from_scheduler channel → routes chunks to shards ---
    {
        // First TM core; from_scheduler is the hotter router (every output token). One
        // worker today via `spawn_pool`, so sharding by `Rid::shard` later (see
        // `TM_CORES`) is just a larger count + per-shard receivers.
        let cores = plan
            .as_ref()
            .and_then(|p| p.tm.first().copied())
            .map(|c| vec![c]);
        let mut from_scheduler_rx = Some(from_scheduler_rx); // moved into the single worker
        let activity = response_activity.clone();
        let shutdown_rx = shutdown_rx.clone();
        spawn_pool("from-scheduler", cores, 1, &mut threads, |_| {
            tokenizer_manager::from_scheduler::Dispatcher::new(
                from_scheduler_rx.take().unwrap(),
                senders.clone(),
                activity.clone(),
                shutdown_rx.clone(),
            )
        });
    }

    // --- TokenizerManager to_scheduler loop ---
    {
        // Second TM core when present, else share the first (1-core / API-set
        // fallback) — still off the CPU-bound pool cores either way.
        let cores = plan
            .as_ref()
            .and_then(|p| p.tm.get(1).or_else(|| p.tm.first()).copied())
            .map(|c| vec![c]);
        let limits = tokenizer_manager::to_scheduler::Limits::from(&*cfg.server_args);
        let mm = tokenizer_manager::to_scheduler::MmDispatch {
            enabled: cfg.server_args.model_is_multimodal(),
            tx: mm_worker_tx,
        };
        let mut parts = Some((tok_manager_rx, to_scheduler_tx)); // moved into the single worker
        let shutdown_rx = shutdown_rx.clone();
        spawn_pool("to-scheduler", cores, 1, &mut threads, |_| {
            let (tok_manager_rx, to_scheduler_tx) = parts.take().unwrap();
            tokenizer_manager::to_scheduler::Intake::new(
                tok_manager_rx,
                abort_rx.clone(),
                senders.clone(),
                to_scheduler_tx,
                limits.clone(),
                mm.clone(),
                shutdown_rx.clone(),
            )
        });
    }

    // One transport-neutral entrance to the runtime. Each configured listener
    // receives a clone; no listener owns or reconstructs scheduler wiring.
    let core = crate::api_server::core::CoreHandle::new(
        senders.tok_manager_tx.clone(),
        senders.abort_tx.clone(),
        crate::api_server::core::CoreConfig {
            response_capacity: cfg.rust_server_args.stage_channel_cap,
            response_activity: response_activity.clone(),
            startup_ready: cfg.server_args.skip_server_warmup,
            is_disaggregation: cfg.server_args.is_disaggregation(),
            mm_limits: cfg.server_args.limit_mm_data_per_request.clone(),
            media_url_policy: sglang_mm::common::fetch::MediaUrlPolicy {
                allowed_domains: cfg.server_args.allowed_media_domains.clone(),
                max_file_size_bytes: cfg
                    .server_args
                    .media_url_max_file_size_mb
                    .saturating_mul(1024 * 1024),
            },
            metadata: crate::api_server::core::CoreMetadata::from(cfg.server_args.as_ref()),
        },
    );

    // PyO3 publication, gRPC streaming and HTTP polling share one latest sample.
    let load_samples = core.load_samples().cloned();

    // --- HTTP + optional gRPC adapters (one tokio runtime, I/O bound) ---
    {
        let dp_reporter = dp_samples.clone();
        let startup = startup.clone();
        let load_slot = load_samples.clone();
        let cfg = cfg.clone();
        let api_cores = plan.as_ref().map(|p| p.api.clone());
        let shutdown_rx = shutdown_rx.clone();
        let grpc_server = grpc_listener.map(|listener| {
            let service =
                api_server::grpc::service::GrpcService::new(core.clone(), &cfg.server_args);
            let load_service = load_slot.map(|slot| {
                api_server::grpc::load_monitor::LoadService::new(
                    slot,
                    core.clone(),
                    shutdown_rx.clone(),
                )
            });
            (listener, service, load_service)
        });
        let handle = std::thread::Builder::new()
            .name("api-runtime".into())
            .spawn(move || {
                let mut builder = tokio::runtime::Builder::new_multi_thread();
                builder
                    .worker_threads(cfg.rust_server_args.http_api_worker_num)
                    .enable_all();
                if let Some(cores) = api_cores {
                    let next = std::sync::atomic::AtomicUsize::new(0);
                    builder.on_thread_start(move || {
                        let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if let Some(c) = cores.get(idx % cores.len()) {
                            core_affinity::set_for_current(*c);
                        }
                    });
                }
                let rt = builder.build().expect("build api runtime");
                rt.block_on(async move {
                    let reporter = dp_reporter
                        .map(|slot| tokio::spawn(slot.run(core.clone(), shutdown_rx.clone())));
                    let http = api_server::http::app::serve(
                        http_listener,
                        core,
                        cfg.server_args.clone(),
                        cfg.rust_server_args.metrics_listener,
                        http_layer,
                        shutdown_rx.clone(),
                        workers,
                        codec,
                        prepared_formatter,
                        bootstrap_listener,
                        startup,
                    );
                    if let Some((listener, service, load_service)) = grpc_server {
                        tokio::join!(
                            http,
                            api_server::grpc::app::serve(
                                listener,
                                service,
                                load_service,
                                shutdown_rx
                            )
                        );
                    } else {
                        http.await;
                    }
                    if let Some(reporter) = reporter {
                        let _ = reporter.await;
                    }
                })
            })
            .expect("spawn api runtime");
        threads.push(handle);
    }

    Ok(Runtime {
        startup,
        dp_samples,
        load_samples,
        to_scheduler_rx,
        from_scheduler_tx,
        mm_wiring: crate::multi_modality::worker::MmWiring {
            mm_rx: mm_worker_rx,
            tm_tx: tok_manager_tx,
        },
        threads: Mutex::new(threads),
        shutdown_tx: Mutex::new(Some(shutdown_tx)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::config::{RuntimeConfig, RustServerServerArgs, ServerArgs};
    use crate::message::response::{BatchHeader, frame_decode_batch_cols};
    use sglang_api_types::api::v1 as proto;
    use sglang_api_types::api::v1::sglang_service_client::SglangServiceClient;

    fn free_loopback_addrs() -> (std::net::SocketAddr, std::net::SocketAddr) {
        // Hold both probes at once so the OS cannot return the same ephemeral
        // port twice. Release them together immediately before runtime startup.
        let first = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let second = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addrs = (first.local_addr().unwrap(), second.local_addr().unwrap());
        drop((first, second));
        addrs
    }

    fn test_config(
        http_addr: std::net::SocketAddr,
        grpc_addr: Option<std::net::SocketAddr>,
    ) -> RuntimeConfig {
        RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr,
                grpc_addr,
                http_api_worker_num: 1,
                ..Default::default()
            },
            server_args: Arc::new(test_server_args()),
        }
    }

    async fn connect_grpc(
        addr: std::net::SocketAddr,
    ) -> SglangServiceClient<tonic::transport::Channel> {
        let endpoint = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
            .unwrap()
            .connect_timeout(std::time::Duration::from_secs(2));
        SglangServiceClient::new(endpoint.connect().await.expect("connect gRPC client"))
    }

    fn grpc_ids_request(ids: &[i64], rid: &str) -> proto::GenerateRequest {
        proto::GenerateRequest {
            input_ids: Some(proto::TokenIdsOrList {
                value: Some(proto::token_ids_or_list::Value::One(proto::TokenIds {
                    ids: ids.to_vec(),
                })),
            }),
            rid: Some(proto::StringOrList {
                value: Some(proto::string_or_list::Value::One(rid.into())),
            }),
            stream: Some(true),
            ..Default::default()
        }
    }

    fn scheduler_rid(header: &[u8]) -> String {
        let value = rmpv::decode::read_value(&mut std::io::Cursor::new(header)).unwrap();
        value
            .as_array()
            .and_then(|fields| fields.get(1))
            .and_then(rmpv::Value::as_str)
            .expect("TokenizedGenerateReqInput rid")
            .to_owned()
    }

    fn terminal_token_frame(rid: String, output_ids: &[i64]) -> bytes::Bytes {
        let header = BatchHeader {
            rids: vec![rid],
            finish_reasons: vec![Some(
                serde_json::from_value(serde_json::json!({"type": "stop"})).unwrap(),
            )],
            prompt_tokens: vec![3],
            tok_lens: vec![output_ids.len() as u32],
            cached_tokens: vec![0],
            reasoning_tokens: vec![0],
            ..Default::default()
        };
        let header = rmp_serde::to_vec(&header).unwrap();
        let data = output_ids
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect::<Vec<_>>();
        frame_decode_batch_cols(&header, &[&data])
    }

    /// Minimal boot config: no tokenizer load, complete `model_config` (from
    /// `Default`), unified role.
    fn test_server_args() -> ServerArgs {
        ServerArgs {
            skip_tokenizer_init: true,
            // No scheduler answers here, so a startup warmup would only
            // occupy the scheduler ring that the tests inspect.
            skip_server_warmup: true,
            ..Default::default()
        }
    }

    #[test]
    fn direct_rank_monitor_identity_readiness_and_expiry() {
        check_direct_rank_monitor_identity_readiness_and_expiry(false);
    }

    #[test]
    fn prefill_monitor_publishes_python_utilization_sentinel_and_expires() {
        check_direct_rank_monitor_identity_readiness_and_expiry(true);
    }

    fn check_direct_rank_monitor_identity_readiness_and_expiry(prefill: bool) {
        use sglang_api_types::loadmonitor::v2 as wire;
        use std::time::Duration;
        use wire::load_monitor_service_client::LoadMonitorServiceClient;
        let (http, grpc) = free_loopback_addrs();
        let mut routing = super::super::load_stream::tests::config(http, grpc);
        if prefill {
            routing.identity.role = "prefill".into();
            routing.identity.engine_id = "prefill-0".into();
            routing.identity.bootstrap_address = Some(http.to_string());
            routing.dp_listeners = vec![routing.identity.clone()];
        }
        let sample = serde_json::to_vec(&crate::api_server::core::dp_registry::tests::load(
            &crate::api_server::core::dp_registry::MemberKey {
                engine_id: routing.identity.engine_id.clone(),
                role: routing.identity.role.clone(),
                global_dp_rank: routing.identity.global_dp_rank,
            },
        ))
        .unwrap();
        let identity = routing.identity.wire();
        let mut cfg = test_config(http, Some(grpc));
        {
            let args = Arc::make_mut(&mut cfg.server_args);
            args.port = http.port();
            args.grpc_port = Some(grpc.port());
            args.disaggregation_mode = if prefill {
                crate::message::config::DisaggregationMode::Prefill
            } else {
                crate::message::config::DisaggregationMode::Decode
            };
            args.routing = Some(routing);
        }
        let rt = start(cfg, None).unwrap();
        let slot = rt.load_samples.as_ref().unwrap().clone();
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
            let channel = tonic::transport::Endpoint::from_shared(format!("http://{grpc}")).unwrap().connect().await.unwrap();
            let mut client = LoadMonitorServiceClient::new(channel);
            let register = |id| wire::RouterFrame { payload: Some(wire::router_frame::Payload::Register(wire::RegisterRequest {
                router_id: "epp-1".into(), expected_identity: Some(id), report_interval_ms: 10, lease_ttl_ms: 1000, probe_id: 7,
            })) };
            let mut old = identity.clone(); old.source_instance_id = "retired".into();
            assert_eq!(client.monitor(tokio_stream::iter([register(old)])).await.unwrap_err().code(), tonic::Code::FailedPrecondition);
            let (tx, rx) = tokio::sync::mpsc::channel(2);
            tx.send(register(identity.clone())).await.unwrap();
            let mut stream = client.monitor(tokio_stream::wrappers::ReceiverStream::new(rx)).await.unwrap().into_inner();
            let first = stream.message().await.unwrap().unwrap();
            assert!(matches!(first.payload, Some(wire::worker_frame::Payload::Registered(r)) if r.identity == Some(identity.clone()) && r.probe_id == 7));
            assert_eq!(client.monitor(tokio_stream::iter([register(identity.clone())])).await.unwrap_err().code(), tonic::Code::ResourceExhausted);

            let http_client = reqwest::Client::new();
            let mut native = connect_grpc(grpc).await;
            assert_eq!(native.generate(grpc_ids_request(&[1], "warming")).await.unwrap_err().code(), tonic::Code::Unavailable);
            assert_eq!(http_client.get(format!("http://{http}/health")).send().await.unwrap().status(), 503);
            let info: serde_json::Value = http_client.get(format!("http://{http}/server_info")).send().await.unwrap().json().await.unwrap();
            assert_eq!(info["listener_identity"]["engine_generation"], "launch-1");
            assert_eq!(info["dp_listeners"][0]["url"], format!("http://{http}"));
            assert_eq!(info["load_monitor"]["address"], grpc.to_string());
            let v2_url = format!("http://{http}/v2/loads");
            let warming: serde_json::Value = http_client.get(&v2_url).send().await.unwrap().json().await.unwrap();
            assert_eq!(warming["scheduler_status"]["ready"], false);
            assert_eq!(warming["loads"], serde_json::json!([]));
            assert_eq!(warming["source_instance_id"], identity.source_instance_id);
            assert_eq!(http_client.get(&v2_url).header("X-SGLang-Instance-ID","retired").send().await.unwrap().status(),409);
            assert_eq!(info["internal_states"], serde_json::json!([]));
            assert_eq!(info["runtime_state_cache"]["available"], false);
            slot.config.runtime_state.publish(br#"{"last_gen_throughput":42.0,"effective_max_running_requests_per_dp":64,"rust_server_startup_time":{"tokenizer_e2e":12.5}}"#,200).unwrap();
            let cached:serde_json::Value=http_client.get(format!("http://{http}/server_info")).send().await.unwrap().json().await.unwrap();
            assert_eq!(cached["startup_time"]["tokenizer_e2e"],12.5);
            assert_eq!(cached["internal_states"][0]["last_gen_throughput"],42.0);
            assert_eq!(cached["runtime_state_cache"]["status"],"stale");
            slot.config.engine_ready.store(true, std::sync::atomic::Ordering::Release);
            assert_eq!(native.generate(grpc_ids_request(&[1], "unfenced")).await.unwrap_err().code(), tonic::Code::FailedPrecondition);
            // Headerless HTTP reaches body validation; native gRPC keeps its fence.
            assert_eq!(http_client.post(format!("http://{http}/generate")).header("Content-Type", "application/json").body("{}").send().await.unwrap().status(), 400);
            assert_eq!(http_client.post(format!("http://{http}/generate")).header("X-SGLang-Instance-ID", "retired").body("{}").send().await.unwrap().status(), 409);
            let cancelled = http_client.post(format!("http://{http}/abort_request")).header("Content-Type", "application/json").body(r#"{"rid":"unknown"}"#).send().await.unwrap();
            assert_eq!(cancelled.status(), 200, "{}", cancelled.text().await.unwrap());
            slot.publish(&sample, 0).unwrap();
            let report = tokio::time::timeout(Duration::from_secs(2), async {
                loop { if let Some(wire::worker_frame::Payload::Report(report)) = stream.message().await.unwrap().unwrap().payload { break report; } }
            }).await.unwrap();
            assert_eq!(report.sample_seq, 1);
            let reported: serde_json::Value = serde_json::from_slice(&report.load.as_ref().unwrap().scheduler_load_json).unwrap();
            assert_eq!(reported["utilization"], if prefill { -1.0 } else { 0.0 });
            let polled: serde_json::Value = http_client.get(&v2_url).send().await.unwrap().json().await.unwrap();
            assert_eq!(polled["loads"][0], reported);
            assert_eq!(polled["scheduler_status"]["sample_seq"], report.sample_seq);
            assert_eq!(polled["ledger"]["num_inflight_reqs"], 0);
            assert_eq!(reported["disaggregation"]["mode"], if prefill { "prefill" } else { "decode" });
            let first_sample = slot.latest.borrow().as_ref().unwrap().clone();
            let mut invalid: serde_json::Value = serde_json::from_slice(&sample).unwrap();
            invalid["utilization"] = serde_json::json!(-0.5);
            assert!(slot.publish(&serde_json::to_vec(&invalid).unwrap(), 0).is_err());
            assert_eq!(slot.latest.borrow().as_ref().unwrap().seq, first_sample.seq);
            assert_eq!(slot.latest.borrow().as_ref().unwrap().taken, first_sample.taken);
            tx.send(wire::RouterFrame { payload: Some(wire::router_frame::Payload::KeepAlive(wire::KeepAlive { probe_id: 42 })) }).await.unwrap();
            let mut saw_ack = false;
            tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    match stream.message().await.unwrap().unwrap().payload {
                        Some(wire::worker_frame::Payload::KeepAliveAck(ack)) => { assert_eq!(ack.probe_id, 42); saw_ack = true; }
                        Some(wire::worker_frame::Payload::Report(_)) => panic!("keepalive manufactured a scheduler sample"),
                        Some(wire::worker_frame::Payload::Status(s)) if s.state == wire::ServingState::Stale as i32 => break,
                        _ => {}
                    }
                }
            }).await.unwrap();
            assert!(saw_ack);
            assert_eq!(slot.latest.borrow().as_ref().unwrap().seq, 1);
            // Keep the upstream open but stop renewing. The lease must close
            // the stream and release its subscription slot independently of
            // sample expiry or the client dropping the connection.
            tokio::time::timeout(Duration::from_secs(2), async {
                while stream.message().await.unwrap().is_some() {}
            }).await.unwrap();
            let (next_tx, next_rx) = tokio::sync::mpsc::channel(2);
            next_tx.send(register(identity.clone())).await.unwrap();
            let mut reconnected = client.monitor(tokio_stream::wrappers::ReceiverStream::new(next_rx)).await.unwrap().into_inner();
            assert!(matches!(reconnected.message().await.unwrap().unwrap().payload, Some(wire::worker_frame::Payload::Registered(_))));
            let state = reconnected.message().await.unwrap().unwrap();
            assert!(matches!(state.payload, Some(wire::worker_frame::Payload::Status(s)) if s.state == wire::ServingState::Stale as i32));
            slot.publish(&sample, 0).unwrap();
            let next = tokio::time::timeout(Duration::from_secs(2), async {
                loop { if let Some(wire::worker_frame::Payload::Report(report)) = reconnected.message().await.unwrap().unwrap().payload { break report; } }
            }).await.unwrap();
            assert_eq!(next.sample_seq, 2);
            assert!(next.sample_tick_ms > report.sample_tick_ms);
        });
        rt.request_shutdown();
    }

    #[cfg(unix)]
    #[test]
    fn adopts_reserved_sockets_without_rebinding_or_stealing_python_ownership() {
        use std::os::fd::AsRawFd;
        let http = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let grpc = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let http_addr = http.local_addr().unwrap();
        let grpc_addr = grpc.local_addr().unwrap();
        let mut cfg = test_config(http_addr, Some(grpc_addr));
        Arc::make_mut(&mut cfg.server_args).prebound_fds = [
            ("http".into(), i64::from(http.as_raw_fd())),
            ("grpc".into(), i64::from(grpc.as_raw_fd())),
        ]
        .into();
        let rt = start(cfg, None).unwrap();
        drop(http);
        drop(grpc);
        assert!(std::net::TcpListener::bind(http_addr).is_err());
        rt.request_shutdown();
        assert!(std::net::TcpListener::bind(http_addr).is_ok());
        assert!(std::net::TcpListener::bind(grpc_addr).is_ok());
    }

    /// Regression: `request_shutdown` must actually stop the API server — it joins
    /// the api thread once the listener closes, so the port stops accepting.
    /// (Previously it set an unread flag and the port kept accepting.)
    #[test]
    fn request_shutdown_closes_listener() {
        // Pick a free port: bind :0, read the assigned addr, release it.
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);

        // `skip_tokenizer_init` → no tokenizer/detok model load; minimal boot.
        let server_args = test_server_args();
        let cfg = RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr: addr,
                http_api_worker_num: 1,
                ..Default::default()
            },
            server_args: Arc::new(server_args),
        };
        // Bind is synchronous in `start`, so the port is already accepting.
        let rt = start(cfg, None).expect("start runtime");
        assert!(
            std::net::TcpStream::connect(addr).is_ok(),
            "server not listening on {addr} after start returned",
        );

        // Joins the api thread; the listener is closed by the time it returns.
        rt.request_shutdown();

        assert!(
            std::net::TcpStream::connect(addr).is_err(),
            "port still accepting connections after shutdown",
        );
    }

    /// Regression: shutdown must return promptly even with an in-flight
    /// `/generate`.
    #[test]
    fn shutdown_returns_with_in_flight_request() {
        use std::io::Write;
        use std::time::{Duration, Instant};

        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);

        let server_args = test_server_args();
        let cfg = RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr: addr,
                http_api_worker_num: 1,
                ..Default::default()
            },
            server_args: Arc::new(server_args),
        };
        let rt = start(cfg, None).expect("start runtime");

        // Fire a request that will block (already-tokenized → valid → pushed to the
        // ring, then the handler awaits decode frames that never arrive).
        let mut conn = std::net::TcpStream::connect(addr).expect("connect");
        let body = r#"{"input_ids":[1,2,3],"stream":false,"sampling_params":{"max_new_tokens":8}}"#;
        let req = format!(
            "POST /generate HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        conn.write_all(req.as_bytes()).unwrap();
        conn.flush().unwrap();
        std::thread::sleep(Duration::from_millis(300)); // reach the blocked state

        let t = Instant::now();
        rt.request_shutdown();
        let elapsed = t.elapsed();
        assert!(
            elapsed < Duration::from_secs(3),
            "shutdown took {elapsed:?} with an in-flight request (deadlock?)",
        );
        drop(conn);
    }

    /// Only the base listener serves the node's `/metrics`; a DP rank's
    /// offset listener answers 404, as it would without metrics.
    #[test]
    fn only_the_metrics_listener_serves_metrics() {
        use std::io::{Read, Write};

        let dir = std::env::temp_dir().join(format!("runtime-metrics-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (metrics_listener, expected) in [(true, "200"), (false, "404")] {
            let (addr, _) = free_loopback_addrs();
            let mut cfg = test_config(addr, None);
            cfg.rust_server_args.metrics_listener = metrics_listener;
            cfg.server_args = Arc::new(ServerArgs {
                metrics: Some(crate::message::config::MetricsConfig {
                    multiproc_dir: dir.to_string_lossy().into_owned(),
                }),
                ..test_server_args()
            });
            let rt = start(cfg, None).expect("start runtime");
            let mut conn = std::net::TcpStream::connect(addr).expect("connect");
            conn.write_all(b"GET /metrics HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n")
                .unwrap();
            let mut response = String::new();
            conn.read_to_string(&mut response).unwrap();
            rt.request_shutdown();
            let status = response.split(' ').nth(1).unwrap_or_default();
            assert_eq!(status, expected, "metrics_listener={metrics_listener}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn base_metrics_covers_all_local_direct_ranks_and_reports_missing_peer() {
        use crate::message::config::{DisaggregationMode, MetricsConfig};
        let (http0, grpc0) = free_loopback_addrs();
        let (http1, grpc1) = free_loopback_addrs();
        let mut route0 = super::super::load_stream::tests::config(http0, grpc0);
        let mut route1 = super::super::load_stream::tests::config(http1, grpc1);
        route1.identity.global_dp_rank = 1;
        route1.identity.source_instance_id = "process-2".into();
        route0.sample_ttl_ms = 60_000;
        route1.sample_ttl_ms = 60_000;
        let members = vec![route0.identity.clone(), route1.identity.clone()];
        route0.dp_listeners = members.clone();
        route1.dp_listeners = members;
        let dir = std::env::temp_dir().join(format!("direct-metrics-{}", http0.port()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = |http: std::net::SocketAddr, grpc: std::net::SocketAddr, rank, routing| {
            let mut cfg = test_config(http, Some(grpc));
            cfg.rust_server_args.metrics_listener = rank == 0;
            let args = Arc::make_mut(&mut cfg.server_args);
            args.port = http.port();
            args.grpc_port = Some(grpc.port());
            args.disaggregation_mode = DisaggregationMode::Decode;
            args.deployment_info.dp_rank = Some(rank);
            args.routing = Some(routing);
            args.metrics_base_port = Some(http0.port());
            args.metrics = Some(MetricsConfig {
                multiproc_dir: dir.to_string_lossy().into_owned(),
            });
            cfg
        };
        route0.runtime_state.publish(br#"{"world_size":16,"effective_ep_size":8,"scale_phase":"idle","api_key":"secret"}"#,0).unwrap();
        route1.runtime_state.publish(br#"{"last_gen_throughput":17,"disaggregation_mode":"decode","decode_cuda_graph_bs":[1,2,4]}"#,100_000).unwrap();
        let rt0 = start(config(http0, grpc0, 0, route0), None).unwrap();
        let rt1 = start(config(http1, grpc1, 1, route1), None).unwrap();
        let tokio = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        tokio.block_on(async {
            let client = reqwest::Client::new();
            for http in [http0, http1] {
                let info: serde_json::Value = client
                    .get(format!("http://{http}/server_info"))
                    .send()
                    .await
                    .unwrap()
                    .json()
                    .await
                    .unwrap();
                assert_eq!(info["server_info_scope"], "listener");
            }
            let alias: serde_json::Value = client
                .get(format!("http://{http0}/get_server_info"))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            assert_eq!(alias["internal_states"][0]["effective_ep_size"], 8);
            assert!(alias["internal_states"][0].get("api_key").is_none());
            let view: serde_json::Value = client
                .get(format!("http://{http0}/server_info/dp"))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            assert_eq!(view["ranks"].as_array().unwrap().len(), 2, "{view}");
            assert_eq!(view["ranks"][0]["status"], "fresh", "{view}");
            assert_eq!(view["ranks"][1]["status"], "stale", "{view}");
            assert_eq!(
                view["ranks"][1]["identity"]["source_instance_id"],
                "process-2"
            );
            assert_eq!(
                view["ranks"][1]["internal_states"][0]["decode_cuda_graph_bs"],
                serde_json::json!([1, 2, 4])
            );
            assert_eq!(view["partial"], true);
            let text = client
                .get(format!("http://{http0}/metrics"))
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap();
            // Each rank was read once above; diagnostics use the compact route.
            // Identical labels must be merged, not emitted as duplicate samples.
            let series = "sglang:http_requests_total{endpoint=\"/server_info\",method=\"GET\"}";
            let samples: Vec<_> = text
                .lines()
                .filter(|line| line.starts_with(series))
                .collect();
            assert_eq!(samples.len(), 1, "{text}");
            assert_eq!(samples[0], format!("{series} 2"));
            assert!(text.contains(
                "sglang:http_requests_total{endpoint=\"/server_info/rank\",method=\"GET\"} 1"
            ));
            for rank in [0, 1] {
                assert!(
                    text.contains(&format!(
                        "sglang:rust_http_in_flight{{lane=\"short\",dp_rank=\"{rank}\"}}"
                    )),
                    "{text}"
                );
                assert!(
                    text.contains(&format!(
                        "sglang:rust_http_metrics_rank_up{{dp_rank=\"{rank}\"}} 1"
                    )),
                    "{text}"
                );
            }
            assert_eq!(
                client
                    .get(format!("http://{http1}/metrics/rust"))
                    .header("x-sglang-instance-id", "wrong")
                    .send()
                    .await
                    .unwrap()
                    .status(),
                409
            );
        });
        rt1.request_shutdown();
        tokio.block_on(async {
            let view: serde_json::Value = reqwest::Client::new()
                .get(format!("http://{http0}/server_info/dp"))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            assert_eq!(view["ranks"].as_array().unwrap().len(), 2);
            assert!(
                matches!(
                    view["ranks"][1]["status"].as_str(),
                    Some("unreachable" | "timeout")
                ),
                "{view}"
            );
            assert_eq!(view["ranks"][1]["internal_states"], serde_json::json!([]));
            let text = reqwest::Client::new()
                .get(format!("http://{http0}/metrics"))
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap();
            assert!(
                text.contains("sglang:rust_http_metrics_rank_up{dp_rank=\"1\"} 0"),
                "{text}"
            );
            assert!(!text.contains("sglang:rust_http_in_flight{lane=\"short\",dp_rank=\"1\"}"));
        });
        rt0.request_shutdown();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn each_node_base_scrapes_only_its_local_ranks() {
        use crate::message::config::{DisaggregationMode, MetricsConfig};
        let endpoints: Vec<_> = (0..4)
            .map(|rank| {
                let (mut http, mut grpc) = free_loopback_addrs();
                if rank >= 2 {
                    http.set_ip("127.0.0.2".parse().unwrap());
                    grpc.set_ip("127.0.0.2".parse().unwrap());
                }
                (http, grpc)
            })
            .collect();
        let mut routes: Vec<_> = endpoints
            .iter()
            .enumerate()
            .map(|(rank, (http, grpc))| {
                let mut c = crate::utils::load_stream::tests::config(*http, *grpc);
                c.identity.global_dp_rank = rank as u32;
                c.identity.source_instance_id = format!("process-{rank}");
                c
            })
            .collect();
        let members = routes
            .iter()
            .map(|r| r.identity.clone())
            .collect::<Vec<_>>();
        for route in &mut routes {
            route.dp_listeners = members.clone();
        }
        let dir = std::env::temp_dir().join(format!("two-node-metrics-{}", endpoints[0].0.port()));
        std::fs::create_dir_all(&dir).unwrap();
        let runtimes: Vec<_> = routes
            .into_iter()
            .enumerate()
            .map(|(rank, routing)| {
                let (http, grpc) = endpoints[rank];
                let mut cfg = test_config(http, Some(grpc));
                cfg.rust_server_args.metrics_listener = rank % 2 == 0;
                let args = Arc::make_mut(&mut cfg.server_args);
                args.port = http.port();
                args.grpc_port = Some(grpc.port());
                args.disaggregation_mode = DisaggregationMode::Decode;
                args.deployment_info.dp_rank = Some(rank as u32);
                args.routing = Some(routing);
                args.metrics_base_port = Some(endpoints[rank / 2 * 2].0.port());
                args.metrics = Some(MetricsConfig {
                    multiproc_dir: dir.to_string_lossy().into_owned(),
                });
                start(cfg, None).unwrap()
            })
            .collect();
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let client = reqwest::Client::builder().no_proxy().build().unwrap();
                for (http, _) in &endpoints {
                    client
                        .get(format!("http://{http}/server_info"))
                        .send()
                        .await
                        .unwrap()
                        .bytes()
                        .await
                        .unwrap();
                }
                for base in [0, 2] {
                    let text = client
                        .get(format!("http://{}/metrics", endpoints[base].0))
                        .send()
                        .await
                        .unwrap()
                        .text()
                        .await
                        .unwrap();
                    assert!(
                        text.contains(
                            "sglang:http_requests_total{endpoint=\"/server_info\",method=\"GET\"} 2"
                        ),
                        "{text}"
                    );
                    for rank in 0..4 {
                        assert_eq!(
                            text.contains(&format!(
                                "sglang:rust_http_metrics_rank_up{{dp_rank=\"{rank}\"}} 1"
                            )),
                            rank / 2 == base / 2,
                            "{text}"
                        );
                    }
                    assert_eq!(
                        client
                            .get(format!("http://{}/metrics", endpoints[base + 1].0))
                            .send()
                            .await
                            .unwrap()
                            .status(),
                        404
                    );
                }
            });
        for runtime in runtimes {
            runtime.request_shutdown();
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Regression: a >2MB body must reach the JSON layer and fail on its
    /// *content* (unknown field → 4xx), never on size (413).
    #[test]
    fn accepts_multi_megabyte_generate_body() {
        use std::io::{Read, Write};

        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);

        let server_args = test_server_args();
        let cfg = RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr: addr,
                http_api_worker_num: 1,
                ..Default::default()
            },
            server_args: Arc::new(server_args),
        };
        let rt = start(cfg, None).expect("start runtime");

        // ~3MB of input_ids plus a `text`, which is mutually exclusive with them:
        // the body parses in full and is then rejected by `into_requests` with a
        // 400, proving it got past any size limit (a 413 would fire before
        // parsing). The rejection must come from OUR validation, not from serde —
        // an unknown field used to serve here, but unknown fields are now ignored
        // to match Python, so such a body would be accepted, dispatched to a ring
        // nobody drains in this test, and hang the connection.
        let ids = "1,".repeat(1_500_000);
        let body = format!(
            r#"{{"input_ids":[{}1],"text":"x","sampling_params":{{"max_new_tokens":1}}}}"#,
            ids
        );
        assert!(body.len() > 2 * 1024 * 1024, "test body must exceed 2MB");

        let mut conn = std::net::TcpStream::connect(addr).expect("connect");
        let req = format!(
            "POST /generate HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        conn.write_all(req.as_bytes()).unwrap();
        conn.flush().unwrap();

        let mut response = String::new();
        conn.read_to_string(&mut response).unwrap();
        let status_line = response.lines().next().unwrap_or("");
        let code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        // A 400 from the mutually-exclusive-inputs check proves the body was read
        // and parsed in full; 413 would mean it was rejected on size beforehand.
        assert!(
            (400..500).contains(&code) && code != 413,
            "expected a JSON-layer 4xx (not 413), got: {status_line}"
        );

        rt.request_shutdown();
    }

    /// An embedding package's `http_layer` wraps the served app: its own route
    /// serves, and its middleware sees the built-in routes' responses.
    #[test]
    fn http_layer_wraps_the_served_app() {
        use std::io::{Read, Write};

        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);
        let layer: HttpLayer = Arc::new(|app: axum::Router| {
            app.route("/embedder", axum::routing::get(|| async { "embedded" }))
                .layer(axum::middleware::map_response(
                    |mut response: axum::response::Response| async move {
                        response
                            .headers_mut()
                            .insert("x-embedder", axum::http::HeaderValue::from_static("1"));
                        response
                    },
                ))
        });
        let rt = start(test_config(addr, None), Some(layer)).expect("start runtime");
        let get = |path: &str| {
            let mut conn = std::net::TcpStream::connect(addr).expect("connect");
            write!(
                conn,
                "GET {path} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
            let mut response = String::new();
            conn.read_to_string(&mut response).unwrap();
            response
        };
        let model_info = get("/model_info");
        assert!(model_info.starts_with("HTTP/1.1 200"), "{model_info}");
        assert!(model_info.contains("x-embedder: 1"), "{model_info}");
        let embedded = get("/embedder");
        assert!(embedded.starts_with("HTTP/1.1 200"), "{embedded}");
        assert!(embedded.ends_with("\r\n\r\nembedded"), "{embedded}");

        rt.request_shutdown();
    }

    /// Regression: a port conflict must fail `start` (so the scheduler doesn't
    /// advertise ready), not return an `Ok` runtime whose listener never binds.
    #[test]
    fn start_fails_on_port_conflict() {
        // Hold the port so the runtime's bind conflicts (EADDRINUSE).
        let hog = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = hog.local_addr().unwrap();

        let server_args = test_server_args();
        let cfg = RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr: addr,
                http_api_worker_num: 1,
                ..Default::default()
            },
            server_args: Arc::new(server_args),
        };
        let err = match start(cfg, None) {
            Ok(_) => panic!("bind conflict must fail startup, got Ok"),
            Err(e) => e,
        };
        assert!(err.contains("bind"), "error should mention bind: {err}");
    }

    /// A configured gRPC bind is part of startup, not a best-effort side task:
    /// failure returns synchronously and releases the HTTP listener acquired
    /// immediately before it.
    #[test]
    fn grpc_port_conflict_fails_startup_without_leaking_http_listener() {
        let grpc_hog = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let grpc_addr = grpc_hog.local_addr().unwrap();
        // Choose HTTP while the gRPC port remains occupied, guaranteeing that
        // the two addresses differ.
        let http_probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let http_addr = http_probe.local_addr().unwrap();
        drop(http_probe);

        let error = match start(test_config(http_addr, Some(grpc_addr)), None) {
            Ok(_) => panic!("gRPC bind conflict must fail startup"),
            Err(error) => error,
        };
        assert!(error.contains("gRPC listener"), "unexpected error: {error}");
        assert!(error.contains(&grpc_addr.to_string()));

        let rebound = std::net::TcpListener::bind(http_addr)
            .expect("failed startup must release its pre-bound HTTP listener");
        drop(rebound);
    }

    /// End to end over the configured socket: the generated api.v1 client
    /// reaches the existing scheduler ring, and an existing scheduler frame is
    /// translated back into a protobuf frame. Shutdown then closes both
    /// transport listeners.
    #[test]
    fn configured_grpc_serves_generation_and_closes_with_http() {
        use std::time::Duration;

        let (http_addr, grpc_addr) = free_loopback_addrs();
        let rt = start(test_config(http_addr, Some(grpc_addr)), None).expect("start runtime");
        assert!(std::net::TcpStream::connect(http_addr).is_ok());

        let client_runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut stream = client_runtime.block_on(async {
            let mut client = connect_grpc(grpc_addr).await;
            tokio::time::timeout(
                Duration::from_secs(5),
                client.generate(grpc_ids_request(&[1, 2, 3], "network-generation")),
            )
            .await
            .expect("timed out starting Generate RPC")
            .expect("Generate RPC")
            .into_inner()
        });

        assert!(
            rt.to_scheduler_rx.wait(Duration::from_secs(2)),
            "gRPC request did not reach the scheduler ring"
        );
        let requests = rt.to_scheduler_rx.drain(1);
        assert_eq!(requests.len(), 1);
        let input = requests[0]
            .buffers
            .iter()
            .find(|buffer| buffer.name == "input_ids")
            .expect("input token buffer");
        assert_eq!(input.shape, vec![3]);
        let rid = scheduler_rid(&requests[0].header);
        assert!(
            rt.from_scheduler_tx
                .push(terminal_token_frame(rid, &[9, 10]))
        );

        let item = client_runtime
            .block_on(async {
                tokio::time::timeout(Duration::from_secs(2), stream.message()).await
            })
            .expect("timed out waiting for gRPC response")
            .expect("gRPC stream error")
            .expect("gRPC stream ended without a response");
        let Some(proto::generate_stream_item::Item::Frame(response)) = item.item else {
            panic!("expected a frame, got {item:?}");
        };
        assert_eq!(response.output_ids.map(|ids| ids.ids), Some(vec![9, 10]));
        let meta_info = response.meta_info.expect("frame meta_info");
        assert_eq!(meta_info.id, "network-generation");
        assert!(meta_info.finish_reason.is_some());

        rt.request_shutdown();
        assert!(std::net::TcpStream::connect(http_addr).is_err());
        assert!(std::net::TcpStream::connect(grpc_addr).is_err());
    }

    /// The Python-backed gRPC listener accepts bodies above Tonic's 4 MiB
    /// default. Keep that transport policy on the Rust frontend; reaching
    /// adapter validation proves the body decoded.
    #[test]
    fn grpc_listener_preserves_existing_large_message_limit() {
        use tonic::Code;

        let (http_addr, grpc_addr) = free_loopback_addrs();
        let rt = start(test_config(http_addr, Some(grpc_addr)), None).expect("start runtime");
        let client_runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let error = client_runtime.block_on(async {
            let client = connect_grpc(grpc_addr).await;
            let mut client = client.max_encoding_message_size(64 * 1024 * 1024);
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                client.generate(proto::GenerateRequest {
                    // `text` and `input_ids` together is a normalization
                    // error: an INVALID_ARGUMENT status proves the >4 MiB
                    // protobuf reached the adapter instead of Tonic rejecting
                    // it on size.
                    text: Some(proto::StringOrList {
                        value: Some(proto::string_or_list::Value::One(
                            "x".repeat(5 * 1024 * 1024),
                        )),
                    }),
                    ..grpc_ids_request(&[1], "large")
                }),
            )
            .await
            .expect("timed out sending large Generate RPC")
            .expect_err("text and input_ids together must fail")
        });
        assert_eq!(error.code(), Code::InvalidArgument);

        rt.request_shutdown();
        assert!(std::net::TcpStream::connect(grpc_addr).is_err());
    }

    /// Tonic's unbounded graceful-drain API waits for open HTTP/2 connections.
    /// Keep a generated response stream live to ensure the frontend's shared
    /// shutdown remains bounded and cancels it instead.
    #[test]
    fn grpc_shutdown_returns_promptly_with_in_flight_generation() {
        use std::time::{Duration, Instant};

        let (http_addr, grpc_addr) = free_loopback_addrs();
        let rt = start(test_config(http_addr, Some(grpc_addr)), None).expect("start runtime");
        let client_runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let (_client, _stream) = client_runtime.block_on(async {
            let mut client = connect_grpc(grpc_addr).await;
            let stream = tokio::time::timeout(
                Duration::from_secs(5),
                client.generate(grpc_ids_request(&[1, 2, 3], "in-flight")),
            )
            .await
            .expect("timed out starting Generate RPC")
            .expect("Generate RPC")
            .into_inner();
            (client, stream)
        });
        assert!(rt.to_scheduler_rx.wait(Duration::from_secs(2)));

        let started = Instant::now();
        rt.request_shutdown();
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "shutdown waited for an open gRPC stream: {:?}",
            started.elapsed()
        );
        assert!(std::net::TcpStream::connect(http_addr).is_err());
        assert!(std::net::TcpStream::connect(grpc_addr).is_err());
    }
}
