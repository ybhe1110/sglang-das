//! The shared handle: submission with admission and cancellation ownership,
//! runtime-to-semantic event translation, and the typed control operations
//! (model info, model list, server info, flush cache, weights check, tokenize,
//! detokenize, health probe).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

use sglang_api_types::api::v1 as api;
use tokio::sync::{mpsc, oneshot};

use crate::message::config::{DisaggregationMode, ServerArgs};
use crate::message::ids::Rid;
use crate::message::io_struct::{
    CheckWeightsReqInput, ControlRequest, FlushCacheReqInput, GetInternalStateReq,
};
use crate::message::request::{GenerateRequest, Request, RequestKind};
use crate::message::response::{ResponseItem, ResponseSink};
use crate::message::sampling::SamplingParams;
use crate::message::types::TokenIds;
use crate::tokenizer_manager::from_scheduler::ActivityCounter;
use crate::tokenizer_manager::wiring::{AbortSource, RequestAdmission, TmEvent};
use crate::utils::error::Error;
use crate::utils::fsm::RequestState;
use crate::utils::load_stream::SampleSlot;

use super::{CoreError, CoreEvent, HealthStatus, PrefillReady, prefetch};
use crate::message::info::{
    InternalState, ListenerIdentity, ModelInfo, ObservabilityInfo, RoutingCapabilities, ServerInfo,
};

/// Sentinel host that makes the KV connector no-op. Parity with
/// `sglang.srt.disaggregation.utils.FAKE_BOOTSTRAP_HOST`.
const FAKE_BOOTSTRAP_HOST: &str = "2.2.2.2";

pub(crate) struct CoreConfig {
    pub(crate) response_capacity: usize,
    pub(crate) response_activity: ActivityCounter,
    pub(crate) startup_ready: bool,
    pub(crate) is_disaggregation: bool,
    pub(crate) mm_limits: BTreeMap<String, usize>,
    pub(crate) media_url_policy: sglang_mm::common::fetch::MediaUrlPolicy,
    pub(crate) metadata: CoreMetadata,
}

/// Immutable, transport-independent metadata retained by the core.
/// Keeping this snapshot narrow avoids making adapters or the shared handle
/// depend on the full launch-configuration object.
#[derive(Clone, Debug, Default)]
pub(crate) struct CoreMetadata {
    model_path: String,
    served_model_name: String,
    tokenizer_path: String,
    preferred_sampling_params: Option<crate::message::config::PreferredSamplingParams>,
    weight_version: Option<String>,
    load_format: Option<String>,
    reasoning_parser: Option<String>,
    tool_call_parser: Option<String>,
    disaggregation_mode: DisaggregationMode,
    max_context_length: u64,
    max_total_num_tokens: u64,
    version: String,
    host: String,
    port: u16,
    incremental_streaming_output: bool,
    deployment_info: crate::message::config::DeploymentInfo,
    launch_server_info: Arc<serde_json::Map<String, serde_json::Value>>,
    routing_capabilities: RoutingCapabilities,
    listener_identity: Option<ListenerIdentity>,
    routing: Option<crate::utils::load_stream::RoutingConfig>,
    observability: ObservabilityInfo,
    metrics: Arc<crate::utils::request_metrics::Metrics>,
}

impl CoreMetadata {
    fn dp_listeners(&self) -> Vec<serde_json::Value> {
        if let Some(config) = &self.routing {
            return config
                .dp_listeners
                .iter()
                .map(|member| {
                    serde_json::json!({
                        "dp_rank": member.global_dp_rank,
                        "url": format!("http://{}", member.http_address),
                        "grpc_address": member.grpc_address,
                        "bootstrap_address": member.bootstrap_address,
                        "identity": ListenerIdentity::from(member),
                    })
                })
                .collect();
        }

        // HTTP v1 has no instance identity. The registry is reachable at T
        // on each P node, including nodes that don't host global rank zero.
        let info = &self.deployment_info;
        let port = info
            .disaggregation_bootstrap_port
            .filter(|p| *p != 0 && self.disaggregation_mode == DisaggregationMode::Prefill);
        info.rust_server_endpoints
            .iter()
            .map(|member| {
                let mut row = serde_json::json!({
                    "dp_rank": member.dp_rank,
                    "url": member.endpoint,
                });
                if let Some(port) = port
                    && let Some(mut address) = member
                        .endpoint
                        .strip_prefix("http://")
                        .and_then(|addr| addr.parse::<std::net::SocketAddr>().ok())
                {
                    address.set_port(port);
                    row["bootstrap_address"] = address.to_string().into();
                }
                row
            })
            .collect()
    }
}

impl From<&ServerArgs> for CoreMetadata {
    fn from(args: &ServerArgs) -> Self {
        Self {
            model_path: args.model_path.clone(),
            served_model_name: args.served_model_name.clone(),
            tokenizer_path: args.tokenizer_path.clone(),
            preferred_sampling_params: args.preferred_sampling_params.clone(),
            weight_version: args.weight_version.clone(),
            load_format: args.load_format.clone(),
            reasoning_parser: args.reasoning_parser.clone(),
            tool_call_parser: args.tool_call_parser.clone(),
            disaggregation_mode: args.disaggregation_mode,
            max_context_length: args.model_config.context_len,
            max_total_num_tokens: args.max_total_num_tokens,
            version: args.version.clone(),
            host: args.host.clone(),
            port: args.port,
            incremental_streaming_output: args.incremental_streaming_output,
            deployment_info: args.deployment_info.clone(),
            launch_server_info: args.launch_server_info.0.clone(),
            routing_capabilities: RoutingCapabilities {
                rank_directory_version: u32::from(args.routing.is_some()),
                schema_version: if args.routing.is_some() { 2 } else { 1 },
                direct_rank_http: true,
                optimistic_pd: args.deployment_info.optimistic_pd,
                dp_state_schema_versions: if args.dp_state.is_some() {
                    vec![1]
                } else {
                    vec![]
                },
                load_monitor_versions: if args.routing.is_some() {
                    vec![2]
                } else {
                    vec![]
                },
                routing_mode: if args.routing.is_some() {
                    "direct_rank_v2"
                } else if args.dp_state.is_some() {
                    "collector_v1"
                } else {
                    "legacy"
                },
            },
            routing: args.routing.clone(),
            listener_identity: args
                .routing
                .as_ref()
                .map(|config| ListenerIdentity::from(&config.identity))
                .or_else(|| {
                    args.dp_state.as_ref().map(|config| ListenerIdentity {
                        group_id: config.group_id.clone(),
                        engine_id: config.member.key.engine_id.clone(),
                        role: config.member.key.role.clone(),
                        global_dp_rank: config.member.key.global_dp_rank,
                    })
                }),
            observability: ObservabilityInfo::from_args(args),
            metrics: crate::utils::request_metrics::Metrics::from_args(args),
        }
    }
}

/// Cloneable capability for submitting work to the runtime pipeline.
///
/// Only the runtime constructs this handle. Protocol adapters receive clones;
/// they cannot reach the raw stage wiring directly.
#[derive(Clone)]
pub(crate) struct CoreHandle {
    inner: Arc<CoreInner>,
}

struct CoreInner {
    intake_tx: flume::Sender<TmEvent>,
    abort_tx: flume::Sender<AbortSource>,
    response_capacity: usize,
    response_activity: ActivityCounter,
    health_probes: super::health::HealthProbes,
    startup_ready: AtomicBool,
    is_disaggregation: bool,
    mm_limits: BTreeMap<String, usize>,
    media_url_policy: sglang_mm::common::fetch::MediaUrlPolicy,
    metadata: CoreMetadata,
    generations: Generations,
    load_samples: Option<Arc<SampleSlot>>,
}

impl CoreHandle {
    pub(crate) fn new(
        intake_tx: flume::Sender<TmEvent>,
        abort_tx: flume::Sender<AbortSource>,
        config: CoreConfig,
    ) -> Self {
        Self {
            inner: Arc::new(CoreInner {
                intake_tx,
                abort_tx,
                response_capacity: config.response_capacity,
                response_activity: config.response_activity,
                health_probes: Default::default(),
                startup_ready: AtomicBool::new(config.startup_ready),
                is_disaggregation: config.is_disaggregation,
                mm_limits: config.mm_limits,
                media_url_policy: config.media_url_policy,
                load_samples: config.metadata.routing.clone().map(SampleSlot::new),
                metadata: config.metadata,
                generations: Generations::default(),
            }),
        }
    }

    pub(crate) fn metrics(&self) -> &Arc<crate::utils::request_metrics::Metrics> {
        &self.inner.metadata.metrics
    }

    pub(crate) fn load_samples(&self) -> Option<&Arc<SampleSlot>> {
        self.inner.load_samples.as_ref()
    }

    /// Sample the totals and their wall-clock boundary under the same lock.
    pub(crate) fn sample_ledger(&self) -> (chrono::DateTime<chrono::Utc>, InflightLoad) {
        let index = self.inner.generations.0.lock().unwrap();
        (chrono::Utc::now(), index.ledger)
    }

    /// One local scheduler batch. A concurrent poll sees either side of the
    /// whole batch, and cancellation uses the very same index lock.
    pub(crate) fn update_prefill_remaining(&self, updates: Vec<(String, u64, u64, u64)>) {
        let mut index = self.inner.generations.0.lock().unwrap();
        for (rid, epoch, step, remaining) in updates {
            index.update_prefill(&Rid::from(rid), (epoch, step), remaining);
        }
    }

    pub(crate) fn is_ready(&self) -> bool {
        self.inner.startup_ready.load(Ordering::Acquire)
    }

    /// Record successful completion of the startup warmup. The state is
    /// shared by every transport.
    pub(crate) fn mark_ready(&self) {
        self.inner.startup_ready.store(true, Ordering::Release);
    }

    pub(crate) async fn generate(&self, request: GenerateRequest) -> Result<CoreCall, CoreError> {
        let generation = self.reserve_generation(request.rid.clone(), None);
        self.generate_reserved(request, generation).await
    }

    /// Own cancellation before HTTP rendering/tokenization starts. The ticket
    /// is moved, not re-registered, when the adapter finally submits its work.
    pub(crate) fn reserve_generation(&self, rid: Rid, parent: Option<String>) -> Generation {
        let metrics = self
            .inner
            .metadata
            .metrics
            .request()
            .map(|metrics| Arc::new(Mutex::new(metrics)));
        self.inner.generations.register_with_parent(
            rid,
            parent,
            self.inner.abort_tx.clone(),
            metrics,
        )
    }

    pub(crate) async fn generate_reserved(
        &self,
        mut request: GenerateRequest,
        mut generation: Generation,
    ) -> Result<CoreCall, CoreError> {
        if let Some(metrics) = &mut generation.metrics {
            metrics.lock().unwrap().request(&request);
        }
        if request.rid != generation.rid {
            return Err(CoreError::Internal(
                "generation ticket identity changed".into(),
            ));
        }
        tokio::select! {
            biased;
            _ = generation.cancelled() => return Err(CoreError::Cancelled("request aborted".into())),
            result = self.prepare_generations(std::slice::from_mut(&mut request)) => result.map_err(|e| { generation.fail(&e); e })?,
        }
        self.submit_generation(request, generation)
            .await
            .map(CoreCall::new)
    }

    /// Submit core-owned work without exposing it through the public Abort
    /// registry. Drop still owns cancellation through `RuntimeCall`.
    async fn generate_internal(&self, mut request: GenerateRequest) -> Result<CoreCall, CoreError> {
        self.prepare_generations(std::slice::from_mut(&mut request))
            .await?;
        self.submit(RequestKind::Generate(Box::new(request)))
            .await
            .map(CoreCall::new)
    }

    /// Prepare the group before submitting any surviving request. Explicit
    /// cancellation produces only that item's terminal result, preserving batch
    /// order. Other preparation/admission failures still reject the group and
    /// dropping already-created calls aborts any accepted requests.
    pub(crate) async fn generate_batch(
        &self,
        mut requests: Vec<GenerateRequest>,
    ) -> Result<Vec<CoreCall>, CoreError> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let mut generations: Vec<_> = requests
            .iter()
            .map(|request| {
                let mut generation = self.reserve_generation(request.rid.clone(), None);
                if let Some(metrics) = &mut generation.metrics {
                    metrics.lock().unwrap().request(request);
                }
                generation
            })
            .collect();
        // Fetch concurrently, but stop only the cancelled item's preparation.
        // Per-item cancellation lets try_join_all use wake-driven polling for
        // large batches, without rescanning every receiver on each media wake.
        let prepared = futures::future::try_join_all(requests.iter_mut().zip(&mut generations).map(
            |(request, generation)| async move {
                tokio::select! {
                    biased;
                    _ = generation.cancelled() => Ok(()),
                    result = self.prepare_generations(std::slice::from_mut(request)) => result.map_err(|e| { generation.fail(&e); e }),
                }
            },
        ))
        .await;
        if let Err(error) = prepared {
            for generation in &mut generations {
                generation.fail(&error);
            }
            return Err(error);
        }

        let mut calls = Vec::with_capacity(requests.len());
        for (request, generation) in requests.into_iter().zip(generations) {
            let rid = request.rid.clone();
            let call = match self.submit_generation(request, generation).await {
                Ok(call) => CoreCall::new(call),
                // Cancellation may happen during preparation or while waiting
                // for intake. Keep this slot without rolling back siblings.
                Err(CoreError::Cancelled(_)) => {
                    CoreCall::cancelled(rid, self.inner.abort_tx.clone())
                }
                Err(error) => return Err(error),
            };
            calls.push(call);
        }
        Ok(calls)
    }

    /// Cancel active generations by public ID, or all active generations.
    /// The admission gate and internal IDs keep cancellation safe across
    /// preprocessing, queueing, duplicate public IDs, and ID reuse.
    pub(crate) fn abort(&self, rid: Option<&str>) -> bool {
        self.inner.generations.abort(rid, &self.inner.abort_tx)
    }

    pub(crate) fn push_prefill_ready(
        &self,
        id: &str,
        room: i64,
        host: Option<String>,
        port: u16,
        rank: u32,
    ) -> bool {
        self.inner
            .generations
            .publish_ready(&Rid::from(id), room, host, port, rank)
    }

    async fn submit_generation(
        &self,
        request: GenerateRequest,
        mut generation: Generation,
    ) -> Result<RuntimeCall, CoreError> {
        // Install the one-shot before intake. A local prefill may notify us
        // before the HTTP task even observes the submit future completing.
        if self.inner.metadata.deployment_info.optimistic_pd
            && self.inner.metadata.disaggregation_mode == DisaggregationMode::Prefill
            && request.stream
            && let Some(room) = request.bootstrap_room
        {
            generation.arm_ready(room);
        }
        self.submit_with_generation(RequestKind::Generate(Box::new(request)), Some(generation))
            .await
    }

    async fn prepare_generations(&self, requests: &mut [GenerateRequest]) -> Result<(), CoreError> {
        prefetch::prefetch_all(
            requests,
            &self.inner.mm_limits,
            &self.inner.media_url_policy,
        )
        .await
        .map_err(CoreError::InvalidArgument)
    }

    /// Return static model metadata without exposing the full launch config.
    pub(crate) fn model_info(&self) -> ModelInfo {
        let metadata = &self.inner.metadata;
        ModelInfo {
            model_path: metadata.model_path.clone(),
            served_model_name: metadata.served_model_name.clone(),
            tokenizer_path: metadata.tokenizer_path.clone(),
            is_generation: true,
            preferred_sampling_params: metadata.preferred_sampling_params.clone(),
            weight_version: metadata.weight_version.clone(),
            load_format: metadata.load_format.clone(),
            reasoning_parser: metadata.reasoning_parser.clone(),
            tool_call_parser: metadata.tool_call_parser.clone(),
            disaggregation_mode: metadata.disaggregation_mode,
        }
    }

    /// Return the served model cards shared by HTTP and gRPC discovery.
    /// This is static metadata; no runtime request is submitted.
    pub(crate) fn list_models(&self) -> Vec<api::ModelCard> {
        let metadata = &self.inner.metadata;
        vec![api::ModelCard {
            id: metadata.served_model_name.clone(),
            root: metadata.served_model_name.clone(),
            parent: None,
            max_model_len: metadata.max_context_length,
        }]
    }

    /// Return public server metadata with the current scheduler metrics.
    /// Raw control bytes and the scheduler's full launch-argument dump never
    /// cross the core boundary.
    pub(crate) async fn server_info(&self) -> Result<ServerInfo, CoreError> {
        // Direct discovery must not wait on a scheduler which is still
        // initializing (or stalled). Load and readiness use the separate stream.
        let (mut internal_states, runtime_state_cache) =
            if let Some(config) = &self.inner.metadata.routing {
                let (states, cache) = config.runtime_state.snapshot(config.sample_ttl_ms);
                (states, Some(cache))
            } else {
                (vec![self.internal_state().await?], None)
            };
        let startup_time = internal_states
            .first_mut()
            .and_then(|s| s.rust_server_startup_time.take());
        let metadata = &self.inner.metadata;
        Ok(ServerInfo {
            launch_fields: metadata.launch_server_info.clone(),
            model_path: metadata.model_path.clone(),
            served_model_name: metadata.served_model_name.clone(),
            tokenizer_path: metadata.tokenizer_path.clone(),
            max_context_length: metadata.max_context_length,
            context_length: metadata.max_context_length,
            max_total_num_tokens: metadata.max_total_num_tokens,
            version: metadata.version.clone(),
            frontend: "rust",
            startup_time,
            internal_states,
            runtime_state_cache,
            host: metadata.host.clone(),
            port: metadata.port,
            incremental_streaming_output: metadata.incremental_streaming_output,
            disaggregation_mode: metadata.disaggregation_mode,
            deployment_info: metadata.deployment_info.clone(),
            server_info_scope: "listener",
            routing_capabilities: metadata.routing_capabilities.clone(),
            listener_identity: metadata.listener_identity.clone(),
            dp_listeners: metadata.dp_listeners(),
            load_monitor: metadata.routing.as_ref().map(|config| serde_json::json!({
                "schema_version": 2, "transport": "grpc", "service": "sglang.router.loadmonitor.v2.LoadMonitorService",
                "address": config.identity.grpc_address, "sample_interval_ms": config.sample_interval_ms,
                "sample_ttl_ms": config.sample_ttl_ms, "engine_ready": config.ready(),
            })),
            observability: metadata.observability.clone(),
        })
    }

    async fn internal_state(&self) -> Result<InternalState, CoreError> {
        let bytes = self
            .control(ControlRequest::GetInternalStateReq(
                GetInternalStateReq::new(Rid::new().to_string()),
            ))
            .await?;
        rmp_serde::from_slice::<InternalStateEnvelope>(&bytes)
            .map(|response| response.internal_state)
            .map_err(|error| {
                CoreError::InvalidResponse(format!("invalid internal-state response: {error}"))
            })
    }

    /// Ask the scheduler to flush its caches, waiting up to `timeout_s` for it
    /// to go idle. The scheduler runs its own flush handler in its own loop;
    /// this only relays the request and its outcome.
    pub(crate) async fn flush_cache(&self, timeout_s: f64) -> Result<FlushCacheOutcome, CoreError> {
        let bytes = self
            .control(ControlRequest::FlushCacheReqInput(FlushCacheReqInput::new(
                Rid::new().to_string(),
                Some(timeout_s),
            )))
            .await?;
        rmp_serde::from_slice::<FlushCacheOutcome>(&bytes).map_err(|error| {
            CoreError::InvalidResponse(format!("invalid flush-cache response: {error}"))
        })
    }

    /// Ask every scheduler rank to run the weight checker's `action` on the
    /// runners `selector` names, and relay each rank's checksum record.
    pub(crate) async fn check_weights(
        &self,
        action: String,
        allow_quant_error: bool,
        skip_tensor_list: Option<Vec<String>>,
        selector: String,
    ) -> Result<CheckWeightsOutcome, CoreError> {
        let bytes = self
            .control(ControlRequest::CheckWeightsReqInput(
                CheckWeightsReqInput::new(
                    Rid::new().to_string(),
                    action,
                    allow_quant_error,
                    skip_tensor_list,
                    selector,
                ),
            ))
            .await?;
        rmp_serde::from_slice::<CheckWeightsOutcome>(&bytes).map_err(|error| {
            CoreError::InvalidResponse(format!("invalid weights-check response: {error}"))
        })
    }

    async fn control(&self, request: ControlRequest) -> Result<bytes::Bytes, CoreError> {
        let mut call = self.submit(RequestKind::Control(Box::new(request))).await?;
        match call.recv().await {
            Some(ResponseItem::Control(bytes)) => Ok(bytes),
            Some(ResponseItem::Error(error)) => Err(translate_runtime_error(error)),
            Some(_) => Err(CoreError::InvalidResponse(
                "unexpected generation output for control request".into(),
            )),
            None => Err(CoreError::ResponseTruncated),
        }
    }

    /// Decode token IDs into text without exposing the runtime's byte payload.
    pub(crate) async fn detokenize(
        &self,
        token_ids: TokenIds,
        skip_special_tokens: bool,
    ) -> Result<String, CoreError> {
        let mut call = self
            .submit(RequestKind::Detokenize {
                token_ids,
                skip_special_tokens,
            })
            .await?;
        let bytes = match call.recv().await {
            Some(ResponseItem::Data(bytes)) => bytes,
            Some(ResponseItem::Error(Error::Validation(message))) => {
                return Err(CoreError::InvalidArgument(message));
            }
            Some(ResponseItem::Error(error)) => return Err(translate_runtime_error(error)),
            Some(_) => {
                return Err(CoreError::InvalidResponse(
                    "unexpected output for detokenize request".into(),
                ));
            }
            None => {
                return Err(CoreError::Internal("reply channel closed".into()));
            }
        };
        String::from_utf8(bytes.to_vec())
            .map_err(|_| CoreError::InvalidResponse("detokenized prompt is not valid UTF-8".into()))
    }

    /// Encode one text into token IDs on the tokenizer pool.
    pub(crate) async fn tokenize(
        &self,
        text: String,
        add_special_tokens: bool,
    ) -> Result<TokenIds, CoreError> {
        let mut call = self
            .submit(RequestKind::Tokenize {
                text,
                add_special_tokens,
            })
            .await?;
        match call.recv().await {
            Some(ResponseItem::TokenIds(ids)) => Ok(ids),
            Some(ResponseItem::Error(Error::Validation(message))) => {
                Err(CoreError::InvalidArgument(message))
            }
            Some(ResponseItem::Error(error)) => Err(translate_runtime_error(error)),
            Some(_) => Err(CoreError::InvalidResponse(
                "unexpected output for tokenize request".into(),
            )),
            None => Err(CoreError::Internal("reply channel closed".into())),
        }
    }

    /// Each direct-rank listener owns one core. Never fan out a local check
    /// across DP peers or let a healthy peer vouch for this listener.
    pub(crate) async fn probe_health(&self, timeout: Duration) -> Result<HealthStatus, CoreError> {
        if !self.is_ready() {
            return Ok(HealthStatus::NotReady);
        }
        let core = self.clone();
        self.inner
            .health_probes
            .check(timeout, async move { core.run_health_probe().await })
            .await
    }

    async fn run_health_probe(&self) -> Result<HealthStatus, CoreError> {
        let dp = self.inner.metadata.deployment_info.enable_dp_attention;
        let activity = &self.inner.response_activity;
        let user_start = activity.user_batches.load(Ordering::Relaxed);
        let ack_start = activity.health_acks.load(Ordering::Relaxed);
        let probe = GenerateRequest {
            rid: Rid::new_health_check(),
            input_ids: Some(vec![0]),
            sampling_params: SamplingParams {
                max_new_tokens: Some(1),
                temperature: 0.0,
                ..Default::default()
            },
            stream: false,
            bootstrap_host: self
                .inner
                .is_disaggregation
                .then(|| FAKE_BOOTSTRAP_HOST.into()),
            bootstrap_room: self.inner.is_disaggregation.then_some(0),
            ..Default::default()
        };
        let mut call = self.generate_internal(probe).await?;
        // Prefer the probe's own terminal result, including failures, over
        // concurrent activity. recv() disarms the guard on a terminal frame.
        let mut tick = tokio::time::interval(Duration::from_millis(50));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                biased;
                event = call.recv() => match event {
                    Some(CoreEvent::Finished(output)) => {
                        // An abort without an HTTP status is also delivered as
                        // Done. PD prefill may finish with length=0.
                        let kind = output.finish_reason.as_ref().and_then(|r| r.kind_name());
                        return Ok(match kind {
                            Some("stop" | "length") => HealthStatus::Healthy,
                            _ => HealthStatus::Stalled,
                        });
                    }
                    Some(CoreEvent::Delta(_)) => continue,
                    Some(CoreEvent::Failed(_)) | None => return Ok(HealthStatus::Stalled),
                },
                _ = tick.tick() => {
                    // Non-DP schedulers skip busy probes and acknowledge a step
                    // on the ring. DP workers must finish their own probe unless
                    // there is live user work AND new non-probe output.
                    let skipped = !dp && activity.health_acks.load(Ordering::Relaxed) != ack_start;
                    let busy = activity.user_batches.load(Ordering::Relaxed) != user_start
                        && (!dp || self.inner.generations.has_user_work());
                    if skipped || busy {
                        call.runtime.cancel_internal();
                        return Ok(HealthStatus::Healthy);
                    }
                }
            }
        }
    }

    /// Keep the tokenizer smoke test, then exercise real P scheduling and
    /// chunked forward before readiness. Only the remote KV sender is fake.
    pub(crate) async fn warm_up(&self, args: &ServerArgs) -> Result<(), CoreError> {
        let (text, input_ids) = if args.skip_tokenizer_init {
            (None, Some(vec![10, 11, 12]))
        } else {
            (Some("The capital city of France is".to_string()), None)
        };
        self.warm_up_request(text, input_ids, 8).await?;

        let tokens = args.deployment_info.prefill_warmup_tokens;
        if args.disaggregation_mode == DisaggregationMode::Prefill && tokens > 0 {
            let model = &args.model_config;
            if tokens as u64 >= model.context_len.saturating_sub(1) || model.vocab_size == 0 {
                return Err(CoreError::InvalidArgument(
                    "invalid prefill warmup length or vocabulary".into(),
                ));
            }
            // Deterministic, varied text IDs avoid sending every row to the
            // same experts. Bypass the tokenizer so the chunk lengths are exact.
            let upper = model.vocab_size.min(32768);
            let lower = if upper > 256 { 256 } else { 0 };
            let ids = (0..tokens)
                .map(|i| (lower + (i as u64 * 7919) % (upper - lower)) as i64)
                .collect();
            let started = std::time::Instant::now();
            tracing::info!(tokens, "starting long prefill warmup");
            self.warm_up_request(None, Some(ids), 1).await?;
            tracing::info!(
                tokens,
                elapsed_ms = started.elapsed().as_millis() as u64,
                "long prefill warmup completed"
            );
        }
        Ok(())
    }

    async fn warm_up_request(
        &self,
        text: Option<String>,
        input_ids: Option<TokenIds>,
        max_new_tokens: i64,
    ) -> Result<(), CoreError> {
        // Only retry queue saturation, which guarantees that the scheduler
        // never received this attempt. Never retry a forward or an abort.
        let first = self
            .warm_up_attempt(text.clone(), input_ids.clone(), max_new_tokens)
            .await;
        if !matches!(first, Err(CoreError::Overloaded(_))) {
            return first;
        }
        tracing::warn!("startup queue full, retrying once");
        tokio::time::sleep(Duration::from_millis(50)).await;
        self.warm_up_attempt(text, input_ids, max_new_tokens).await
    }

    async fn warm_up_attempt(
        &self,
        text: Option<String>,
        input_ids: Option<TokenIds>,
        max_new_tokens: i64,
    ) -> Result<(), CoreError> {
        let expected = input_ids.as_ref().map(Vec::len);
        let rid = if max_new_tokens == 1 && self.inner.is_disaggregation {
            Rid::from(format!("HCU_PREFILL_WARMUP_{}", Rid::new().as_str()))
        } else {
            Rid::new()
        };
        let mut call = self
            .generate_internal(GenerateRequest {
                rid,
                text,
                input_ids,
                sampling_params: SamplingParams {
                    max_new_tokens: Some(max_new_tokens),
                    temperature: 0.0,
                    ..Default::default()
                },
                stream: false,
                bootstrap_host: self
                    .inner
                    .is_disaggregation
                    .then(|| FAKE_BOOTSTRAP_HOST.into()),
                bootstrap_room: self.inner.is_disaggregation.then_some(0),
                ..Default::default()
            })
            .await?;
        loop {
            match call.recv().await {
                Some(CoreEvent::Finished(output)) => {
                    // A plain scheduler abort is a terminal output for public
                    // clients, but must never open the startup gate.
                    let kind = output.finish_reason.as_ref().and_then(|r| r.kind_name());
                    if !matches!(kind, Some("stop" | "length"))
                        || expected.is_some_and(|n| n != output.prompt_tokens as usize)
                    {
                        return Err(CoreError::InvalidResponse(format!(
                            "warmup finish={kind:?}, expected prompt={expected:?}, got {}",
                            output.prompt_tokens
                        )));
                    }
                    return Ok(());
                }
                Some(CoreEvent::Failed(e)) => return Err(e),
                Some(CoreEvent::Delta(_)) => {}
                None => return Err(CoreError::ResponseTruncated),
            }
        }
    }

    /// Submit one already-parsed in-process request.
    ///
    /// The async send preserves TokenizerManager inbox backpressure. Once the
    /// request is accepted, the returned call owns cancellation until it
    /// observes a terminal response.
    async fn submit(&self, kind: RequestKind) -> Result<RuntimeCall, CoreError> {
        self.submit_with_generation(kind, None).await
    }

    async fn submit_with_generation(
        &self,
        kind: RequestKind,
        generation: Option<Generation>,
    ) -> Result<RuntimeCall, CoreError> {
        let rid = request_rid(&kind);
        let expected_response = ExpectedResponse::for_request(&kind);
        let (response_tx, response_rx) = mpsc::channel(self.inner.response_capacity);
        let admission = generation
            .as_ref()
            .map(|g| g.admission.clone())
            .unwrap_or_else(RequestAdmission::pending);
        // Arm ownership before awaiting the bounded handoff. If this future is
        // cancelled after the event is queued but before the await observes
        // success, dropping `call` still cancels the request.
        let mut call = RuntimeCall {
            rid: rid.clone(),
            response_rx,
            abort_tx: self.inner.abort_tx.clone(),
            admission: admission.clone(),
            expected_response,
            in_flight: true,
            generation,
        };
        // Public generation submission starts here. Preparing a prompt,
        // reserving a RID, and internal health/warmup calls carry no load.
        let load = match (&kind, &call.generation, self.load_samples()) {
            (RequestKind::Generate(g), Some(ticket), Some(slot)) => {
                Some(ticket.charge(g, slot.config.identity.role == "prefill"))
            }
            _ => None,
        };
        let metrics = call.generation.as_ref().and_then(|g| g.metrics.clone());
        let request = Request {
            rid: rid.clone(),
            state: RequestState::Received,
            sink: if metrics.is_some() || load.is_some() {
                ResponseSink::ObservedLocal {
                    tx: response_tx,
                    metrics,
                    load,
                }
            } else {
                ResponseSink::Local(response_tx)
            },
            kind,
        };

        let sent = tokio::select! {
            biased;
            _ = async {
                match call.generation.as_mut() {
                    Some(generation) => generation.cancelled().await,
                    None => std::future::pending().await,
                }
            } => return Err(CoreError::Cancelled("request aborted".into())),
            result = self.inner.intake_tx.send_async(TmEvent::Intake { request, admission }) => result,
        };
        if sent.is_err() {
            // The channel returned the event, so Intake cannot own this request.
            // Disarm before returning the transport-neutral rejection.
            call.in_flight = false;
            if let Some(generation) = &mut call.generation {
                generation.fail(&CoreError::Unavailable);
            }
            tracing::error!(%rid, "tm inbox closed; request rejected");
            return Err(CoreError::Unavailable);
        }

        Ok(call)
    }
}

fn translate_runtime_error(error: Error) -> CoreError {
    match error {
        Error::Validation(message) => {
            CoreError::InvalidArgument(format!("validation failed: {message}"))
        }
        Error::QueueFull => CoreError::Overloaded("to_scheduler channel full".into()),
        Error::Disconnected => CoreError::Cancelled("client disconnected".into()),
        error => CoreError::Internal(error.to_string()),
    }
}

/// One generation's semantic response stream, including pre-admission cancellation.
///
/// Runtime response variants are translated here so adapters cannot depend on
/// scheduler/control encodings. Dropping an unfinished call retains the
/// cancellation guarantees owned by [`RuntimeCall`].
pub(crate) struct CoreCall {
    runtime: RuntimeCall,
    events_finished: bool,
}

impl CoreCall {
    fn new(runtime: RuntimeCall) -> Self {
        Self {
            runtime,
            events_finished: false,
        }
    }

    /// Retain a cancelled batch item's ID and position without runtime work.
    fn cancelled(rid: Rid, abort_tx: flume::Sender<AbortSource>) -> Self {
        let (response_tx, response_rx) = mpsc::channel(1);
        response_tx
            .try_send(ResponseItem::Error(Error::Disconnected))
            .expect("new response channel has room for its terminal error");
        Self::new(RuntimeCall {
            rid,
            response_rx,
            abort_tx,
            admission: RequestAdmission::pending(),
            expected_response: ExpectedResponse::Generate,
            in_flight: false,
            generation: None,
        })
    }

    pub(crate) fn take_ready(&mut self) -> Option<oneshot::Receiver<PrefillReady>> {
        self.runtime.generation.as_mut()?.ready.take()
    }

    /// ID that adapters should return to their client.
    pub(crate) fn public_id(&self) -> &str {
        self.runtime.rid.client_facing()
    }

    /// Receive the next semantic event. A runtime channel that closes before a
    /// terminal response is converted into one terminal failure event; adapters
    /// never need to infer whether an empty runtime channel means success.
    pub(crate) async fn recv(&mut self) -> Option<CoreEvent> {
        if self.events_finished {
            return None;
        }

        let event = match self.runtime.recv().await {
            Some(item) => generation_event(item),
            None => CoreEvent::Failed(CoreError::Internal(
                "response truncated before completion".into(),
            )),
        };
        self.events_finished = event.is_terminal();
        Some(event)
    }

    /// Append every semantic event that is ready without waiting. Channel
    /// emptiness and closure remain private runtime details.
    pub(crate) fn drain_ready(&mut self, events: &mut Vec<CoreEvent>) {
        while !self.events_finished {
            let event = match self.runtime.try_recv() {
                Ok(item) => generation_event(item),
                // Preserve every queued event before reporting a premature
                // close. The next awaited `recv` translates that close into
                // one terminal failure, maintaining stream order while still
                // hiding channel mechanics from adapters.
                Err(mpsc::error::TryRecvError::Disconnected | mpsc::error::TryRecvError::Empty) => {
                    break;
                }
            };
            self.events_finished = event.is_terminal();
            events.push(event);
        }
    }

    #[cfg(test)]
    pub(crate) fn from_test_generation_parts(
        rid: Rid,
        response_rx: mpsc::Receiver<ResponseItem>,
        abort_tx: flume::Sender<AbortSource>,
    ) -> Self {
        let admission = RequestAdmission::pending();
        assert!(admission.try_accept(), "test calls start already admitted");
        Self::new(RuntimeCall {
            rid,
            response_rx,
            abort_tx,
            admission,
            expected_response: ExpectedResponse::Generate,
            in_flight: true,
            generation: None,
        })
    }
}

/// Await the next event from `call`, then drain whatever queued behind it (so the
/// caller can coalesce a backlog, as Python's `state.out_list` does), handing the
/// call back for `FuturesUnordered` to re-poll. An empty result means the semantic
/// stream was already exhausted. Shared by the HTTP and gRPC batch multiplexers.
pub(crate) async fn recv_indexed(
    index: usize,
    mut call: CoreCall,
) -> (usize, CoreCall, Vec<CoreEvent>) {
    let mut items = Vec::new();
    match call.recv().await {
        Some(item) => items.push(item),
        None => return (index, call, items), // already exhausted
    }
    call.drain_ready(&mut items);
    (index, call, items)
}

fn generation_event(item: ResponseItem) -> CoreEvent {
    match item {
        ResponseItem::Frame(output) => CoreEvent::Delta(output.into()),
        ResponseItem::Done(output) => {
            if let Some((legacy_http_status, message)) = output
                .finish_reason
                .as_ref()
                .and_then(|reason| reason.abort_status())
            {
                CoreEvent::Failed(CoreError::from_runtime_rejection(
                    message.to_owned(),
                    legacy_http_status,
                ))
            } else {
                CoreEvent::Finished(output.into())
            }
        }
        ResponseItem::Error(error) => CoreEvent::Failed(translate_runtime_error(error)),
        ResponseItem::Control(_) | ResponseItem::Data(_) | ResponseItem::TokenIds(_) => {
            CoreEvent::Failed(CoreError::InvalidResponse(
                "unexpected non-generation response".into(),
            ))
        }
    }
}

/// The scheduler's `FlushCacheReqOutput`: whether the flush ran, and why not.
#[derive(Debug, serde::Deserialize, PartialEq)]
pub(crate) struct FlushCacheOutcome {
    pub(crate) success: bool,
    #[serde(default)]
    pub(crate) message: String,
}

/// The scheduler's `CheckWeightsReqOutput`: whether every rank succeeded, why
/// not, and one checksum record per rank (`None` when no rank produced one).
#[derive(Debug, serde::Deserialize, PartialEq)]
pub(crate) struct CheckWeightsOutcome {
    pub(crate) success: bool,
    #[serde(default)]
    pub(crate) message: String,
    #[serde(default)]
    pub(crate) payload: Option<Vec<serde_json::Map<String, serde_json::Value>>>,
}

/// Private scheduler response envelope. This MessagePack shape is decoded at
/// the runtime boundary and deliberately is not part of the core contract.
#[derive(serde::Deserialize)]
struct InternalStateEnvelope {
    #[serde(default)]
    internal_state: InternalState,
}

type Entries = HashMap<String, HashMap<Rid, Entry>>;

/// Public-ID lookup for explicit cancellation. Internal IDs remain unique;
/// this index never replaces the runtime's request identity or admission gate.
#[derive(Clone, Default)]
struct Generations(Arc<Mutex<GenerationIndex>>);

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct InflightLoad {
    pub(crate) reqs: u64,
    pub(crate) prompt_tokens: u64,
    pub(crate) uncached_tokens: u64,
    pub(crate) unknown_reqs: u64,
    pub(crate) remaining_prefill_tokens: u64,
    pub(crate) prefill_compute_reqs: u64,
    pub(crate) prefill_kv_pending_reqs: u64,
}

#[derive(Clone, Copy)]
struct PrefillProgress {
    remaining: u64,
    // None is an estimate, including an estimated full cache hit. Only the
    // scheduler can establish that computation has actually completed.
    cursor: Option<(u64, u64)>,
}

impl PrefillProgress {
    fn kv_pending(self) -> bool {
        self.cursor.is_some() && self.remaining == 0
    }
}

#[derive(Clone, Copy)]
struct Charge {
    prompt: u64,
    // None means the P estimate was unknown. D does no prefill work.
    uncached: Option<u64>,
    prefill: Option<PrefillProgress>,
}

impl InflightLoad {
    fn add_prefill(&mut self, progress: PrefillProgress) {
        self.remaining_prefill_tokens += progress.remaining;
        self.prefill_compute_reqs += u64::from(!progress.kv_pending());
        self.prefill_kv_pending_reqs += u64::from(progress.kv_pending());
    }

    fn release_prefill(&mut self, progress: PrefillProgress) {
        self.remaining_prefill_tokens -= progress.remaining;
        self.prefill_compute_reqs -= u64::from(!progress.kv_pending());
        self.prefill_kv_pending_reqs -= u64::from(progress.kv_pending());
    }

    fn add(&mut self, charge: Charge) {
        self.reqs += 1;
        self.prompt_tokens += charge.prompt;
        self.uncached_tokens += charge.uncached.unwrap_or(charge.prompt);
        self.unknown_reqs += u64::from(charge.uncached.is_none());
        if let Some(p) = charge.prefill {
            self.add_prefill(p);
        }
    }

    fn release(&mut self, charge: Charge) {
        self.reqs -= 1;
        self.prompt_tokens -= charge.prompt;
        self.uncached_tokens -= charge.uncached.unwrap_or(charge.prompt);
        self.unknown_reqs -= u64::from(charge.uncached.is_none());
        if let Some(p) = charge.prefill {
            self.release_prefill(p);
        }
    }
}

#[derive(Default)]
struct GenerationIndex {
    ledger: InflightLoad,
    entries: Entries,
    parents: HashMap<String, HashSet<Rid>>,
}

impl GenerationIndex {
    fn entry_mut(&mut self, rid: &Rid) -> Option<&mut Entry> {
        self.entries.get_mut(rid.client_facing())?.get_mut(rid)
    }

    fn update_prefill(&mut self, rid: &Rid, cursor: (u64, u64), remaining: u64) {
        // Never look up by public RID alone or recreate an already retired charge.
        let Some(charge) = self.entry_mut(rid).and_then(|e| e.charge.as_mut()) else {
            return;
        };
        let Some(previous) = charge.prefill else {
            return;
        };
        if remaining > charge.prompt || previous.cursor.is_some_and(|last| cursor <= last) {
            return;
        }
        let next = PrefillProgress {
            remaining,
            cursor: Some(cursor),
        };
        charge.prefill = Some(next);
        self.ledger.release_prefill(previous);
        self.ledger.add_prefill(next);
    }

    fn remove(&mut self, rid: &Rid) -> Option<Entry> {
        let group = self.entries.get_mut(rid.client_facing())?;
        let mut entry = group.remove(rid)?;
        if let Some(charge) = entry.charge.take() {
            self.ledger.release(charge);
        }
        if group.is_empty() {
            self.entries.remove(rid.client_facing());
        }
        if let Some(parent) = &entry.parent {
            if let Some(children) = self.parents.get_mut(parent) {
                children.remove(rid);
                if children.is_empty() {
                    self.parents.remove(parent);
                }
            }
        }
        Some(entry)
    }
}

struct Entry {
    charge: Option<Charge>,
    ready: Option<(i64, oneshot::Sender<PrefillReady>)>,
    admission: RequestAdmission,
    cancelled: oneshot::Sender<()>,
    parent: Option<String>,
    metrics: Option<Arc<Mutex<crate::utils::request_metrics::RequestMetrics>>>,
}

impl Generations {
    // Only public generations register here. Internal probes and warmups
    // never enter this index, even when request metrics are enabled.
    fn has_user_work(&self) -> bool {
        !self.0.lock().unwrap().entries.is_empty()
    }

    fn publish_ready(
        &self,
        rid: &Rid,
        room: i64,
        host: Option<String>,
        port: u16,
        rank: u32,
    ) -> bool {
        let tx = {
            let mut index = self.0.lock().unwrap();
            let Some(entry) = index
                .entries
                .get_mut(rid.client_facing())
                .and_then(|group| group.get_mut(rid))
            else {
                return false;
            };
            if !matches!(&entry.ready, Some((expected, _)) if *expected == room) {
                return false;
            }
            entry.ready.take().unwrap().1
        };
        // Never block scheduler execution on a slow or disconnected SSE client.
        let public = rid.client_facing();
        tx.send(PrefillReady::new(public, room, host, port, rank))
            .is_ok()
    }

    fn register_with_parent(
        &self,
        rid: Rid,
        parent: Option<String>,
        abort_tx: flume::Sender<AbortSource>,
        metrics: Option<Arc<Mutex<crate::utils::request_metrics::RequestMetrics>>>,
    ) -> Generation {
        let admission = RequestAdmission::pending();
        let (cancelled, cancellation) = oneshot::channel();
        let mut index = self.0.lock().unwrap();
        if let Some(parent) = &parent {
            index
                .parents
                .entry(parent.clone())
                .or_default()
                .insert(rid.clone());
        }
        index
            .entries
            .entry(rid.client_facing().into())
            .or_default()
            .insert(
                rid.clone(),
                Entry {
                    charge: None,
                    ready: None,
                    admission: admission.clone(),
                    cancelled,
                    parent,
                    metrics: metrics.clone(),
                },
            );
        Generation {
            ready: None,
            registry: self.clone(),
            rid,
            admission,
            cancellation,
            abort_tx,
            armed: true,
            metrics,
        }
    }

    fn abort(&self, rid: Option<&str>, abort_tx: &flume::Sender<AbortSource>) -> bool {
        // Detach a snapshot under the lock, then notify outside it. Completion
        // and a new request reusing the same public ID cannot remove each other.
        let selected = {
            let mut index = self.0.lock().unwrap();
            match rid {
                Some(rid) => {
                    // Exact aliases, indexed without scanning unrelated active
                    // requests. Private Rids also protect alias cleanup on reuse.
                    let mut ids = index.parents.remove(rid).unwrap_or_default();
                    if let Some(direct) = index.entries.get(rid) {
                        ids.extend(direct.keys().cloned());
                    }
                    ids.into_iter()
                        .filter_map(|id| index.remove(&id).map(|entry| (id, entry)))
                        .collect::<Vec<_>>()
                }
                None => {
                    index.parents.clear();
                    index.ledger = InflightLoad::default();
                    std::mem::take(&mut index.entries)
                        .into_values()
                        .flat_map(|group| group.into_iter())
                        .collect()
                }
            }
        };
        let mut matched = false;
        for (rid, entry) in selected {
            matched = true;
            if let Some(metrics) = &entry.metrics {
                metrics.lock().unwrap().finish("aborted");
            }
            // Stop backend work immediately, even if the client is not
            // polling its response stream. The same admission gate also
            // prevents a queued request from starting after cancellation.
            if entry.admission.cancel_requires_abort() {
                let _ = abort_tx.send(AbortSource::Guard(rid));
            }
            let _ = entry.cancelled.send(());
        }
        matched
    }

    fn remove(&self, rid: &Rid) {
        self.0.lock().unwrap().remove(rid);
    }
}

/// Lives from preprocessing through the terminal response. Drop owns both
/// removal from the public-ID index and cancellation of unfinished work.
pub(crate) struct Generation {
    ready: Option<oneshot::Receiver<PrefillReady>>,
    registry: Generations,
    rid: Rid,
    admission: RequestAdmission,
    cancellation: oneshot::Receiver<()>,
    abort_tx: flume::Sender<AbortSource>,
    armed: bool,
    metrics: Option<Arc<Mutex<crate::utils::request_metrics::RequestMetrics>>>,
}

/// The producer may finish before a slow HTTP client consumes its final frame.
/// Share the existing private RID index with abort/drop; taking the charge
/// releases it once without changing cancellation or public RID lifetime.
#[derive(Clone)]
pub(crate) struct GenerationLoad {
    registry: Generations,
    rid: Rid,
    submitted_prompt: u64,
}

impl std::fmt::Debug for GenerationLoad {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GenerationLoad")
            .field("rid", &self.rid)
            .finish()
    }
}

impl GenerationLoad {
    pub(crate) fn set_prompt_tokens(&self, count: u64) {
        // Prepared Chat already supplied the final count on submission.
        if count == self.submitted_prompt {
            return;
        }
        let mut index = self.registry.0.lock().unwrap();
        let Some(charge) = index
            .entry_mut(&self.rid)
            .and_then(|entry| entry.charge.as_mut())
        else {
            return;
        };
        let old = *charge;
        charge.prompt = count;
        if let Some(p) = charge.prefill.as_mut()
            && p.cursor.is_none()
        {
            p.remaining = charge.uncached.unwrap_or(count).min(count);
        }
        let new = *charge;
        index.ledger.release(old);
        index.ledger.add(new);
    }

    pub(crate) fn finish(&self) {
        let mut index = self.registry.0.lock().unwrap();
        if let Some(charge) = index
            .entry_mut(&self.rid)
            .and_then(|entry| entry.charge.take())
        {
            index.ledger.release(charge);
        }
    }
}

impl Generation {
    fn charge(&self, request: &GenerateRequest, prefill: bool) -> GenerationLoad {
        let prompt = request.input_ids.as_ref().map_or(0, |ids| ids.len() as u64);
        let uncached = if prefill {
            request.uncached_tokens
        } else {
            Some(0)
        };
        let mut index = self.registry.0.lock().unwrap();
        if let Some(entry) = index.entry_mut(&self.rid) {
            let charge = Charge {
                prompt,
                uncached,
                prefill: prefill.then_some(PrefillProgress {
                    remaining: uncached.unwrap_or(prompt).min(prompt),
                    cursor: None,
                }),
            };
            entry.charge = Some(charge);
            index.ledger.add(charge);
        }
        GenerationLoad {
            registry: self.registry.clone(),
            rid: self.rid.clone(),
            submitted_prompt: prompt,
        }
    }

    fn arm_ready(&mut self, room: i64) {
        let mut index = self.registry.0.lock().unwrap();
        if let Some(entry) = index
            .entries
            .get_mut(self.rid.client_facing())
            .and_then(|group| group.get_mut(&self.rid))
        {
            let (tx, rx) = oneshot::channel();
            entry.ready = Some((room, tx));
            self.ready = Some(rx);
        }
    }

    pub(crate) fn configure_metrics(
        &mut self,
        stream: bool,
        priority: Option<i64>,
        custom: &BTreeMap<String, String>,
    ) {
        if let Some(metrics) = &mut self.metrics {
            metrics.lock().unwrap().configure(stream, priority, custom);
        }
    }
    fn fail(&mut self, error: &CoreError) {
        if let Some(metrics) = &mut self.metrics {
            metrics
                .lock()
                .unwrap()
                .finish(if matches!(error, CoreError::Cancelled(_)) {
                    "aborted"
                } else {
                    "error"
                });
        }
    }
    pub(crate) fn preparation_failed(&mut self) {
        if let Some(metrics) = &mut self.metrics {
            metrics.lock().unwrap().finish("error");
        }
    }
    /// Keep only the idempotent metric sink while the ticket is borrowed or
    /// moved into the admission future. Record an observed terminal failure
    /// before upload draining or future drop can classify it as a disconnect.
    pub(crate) fn preparation_failure_handler(
        &self,
        outcome: &'static str,
    ) -> impl FnOnce() + Send + 'static + use<> {
        let metrics = self.metrics.clone();
        move || {
            if let Some(metrics) = metrics {
                metrics.lock().unwrap().finish(outcome);
            }
        }
    }

    pub(crate) async fn cancelled(&mut self) {
        // Preparation and submission may both observe the same cancellation;
        // do not poll a oneshot receiver again after consuming its notification.
        if !self.is_cancelled() {
            let _ = (&mut self.cancellation).await;
        }
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.admission.is_cancelled()
    }

    fn complete(&mut self) {
        self.admission.complete();
        self.registry.remove(&self.rid);
        self.armed = false;
    }
}

impl Drop for Generation {
    fn drop(&mut self) {
        if let Some(metrics) = &mut self.metrics {
            metrics
                .lock()
                .unwrap()
                .finish(if self.admission.is_cancelled() {
                    "aborted"
                } else {
                    "disconnected"
                });
        }
        if self.armed {
            self.registry.remove(&self.rid);
            if self.admission.cancel_requires_abort() {
                let _ = self.abort_tx.send(AbortSource::Guard(self.rid.clone()));
            }
        }
    }
}

/// Runtime-facing request guard kept private behind [`CoreCall`].
///
/// This type is the only owner of the raw response channel and admission/abort
/// capabilities. It is also used directly by typed unary operations such as
/// detokenization and internal-state lookup.
struct RuntimeCall {
    rid: Rid,
    response_rx: mpsc::Receiver<ResponseItem>,
    abort_tx: flume::Sender<AbortSource>,
    admission: RequestAdmission,
    expected_response: ExpectedResponse,
    in_flight: bool,
    generation: Option<Generation>,
}

impl RuntimeCall {
    async fn recv(&mut self) -> Option<ResponseItem> {
        let item = tokio::select! {
            biased;
            _ = async {
                match self.generation.as_mut() {
                    Some(generation) => generation.cancelled().await,
                    None => std::future::pending().await,
                }
            } => Some(ResponseItem::Error(Error::Disconnected)),
            item = self.response_rx.recv() => item,
        };
        self.observe(item.as_ref());
        item
    }

    fn try_recv(&mut self) -> Result<ResponseItem, mpsc::error::TryRecvError> {
        let item = if self
            .generation
            .as_ref()
            .is_some_and(Generation::is_cancelled)
        {
            ResponseItem::Error(Error::Disconnected)
        } else {
            self.response_rx.try_recv()?
        };
        self.observe(Some(&item));
        Ok(item)
    }

    fn observe(&mut self, item: Option<&ResponseItem>) {
        if let Some(metrics) = self.generation.as_mut().and_then(|g| g.metrics.as_mut()) {
            match item {
                // Real outputs are observed at the producer, before HTTP backpressure.
                Some(ResponseItem::Frame(_) | ResponseItem::Done(_)) => {}
                Some(ResponseItem::Error(Error::Disconnected)) => {
                    metrics.lock().unwrap().finish("aborted")
                }
                Some(ResponseItem::Error(_)) | None => metrics.lock().unwrap().finish("error"),
                _ => {}
            }
        }
        if item.is_some_and(|item| self.expected_response.is_terminal(item)) {
            self.in_flight = false;
            if let Some(generation) = &mut self.generation {
                generation.complete();
            }
        }
    }

    fn cancel_internal(&mut self) {
        if self.in_flight && self.generation.is_none() {
            // Pending cancellation is consumed by Intake before it starts work.
            // Once Intake has accepted the request, use the normal abort lane.
            if self.admission.cancel_requires_abort() {
                let rid = self.rid.clone();
                let source = match self.expected_response {
                    ExpectedResponse::Tokenize | ExpectedResponse::Detokenize => {
                        AbortSource::Local(rid)
                    }
                    ExpectedResponse::Generate | ExpectedResponse::Control => {
                        AbortSource::Guard(rid)
                    }
                };
                let _ = self.abort_tx.send(source);
            }
            self.in_flight = false;
        }
    }
}

impl Drop for RuntimeCall {
    fn drop(&mut self) {
        // Also covers timeout, last-waiter disconnect and cancelled admission.
        self.cancel_internal();
    }
}

fn request_rid(kind: &RequestKind) -> Rid {
    match kind {
        // Generate IDs are finalized while the transport request is normalized.
        RequestKind::Generate(request) => request.rid.clone(),
        RequestKind::Control(request) => request.rid().into(),
        // Internal service calls are not client-addressable.
        RequestKind::Detokenize { .. } | RequestKind::Tokenize { .. } => Rid::new(),
    }
}

#[derive(Clone, Copy)]
enum ExpectedResponse {
    Generate,
    Control,
    Detokenize,
    Tokenize,
}

impl ExpectedResponse {
    fn for_request(kind: &RequestKind) -> Self {
        match kind {
            RequestKind::Generate(_) => Self::Generate,
            RequestKind::Control(_) => Self::Control,
            RequestKind::Detokenize { .. } => Self::Detokenize,
            RequestKind::Tokenize { .. } => Self::Tokenize,
        }
    }

    fn is_terminal(self, item: &ResponseItem) -> bool {
        matches!(item, ResponseItem::Error(_))
            || matches!(
                (self, item),
                (Self::Generate, ResponseItem::Done(_))
                    | (Self::Control, ResponseItem::Control(_))
                    | (Self::Detokenize, ResponseItem::Data(_))
                    | (Self::Tokenize, ResponseItem::TokenIds(_))
            )
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use bytes::Bytes;

    use super::*;
    use crate::api_server::core::{CoreErrorKind, CoreOutput};
    use crate::message::io_struct::GetInternalStateReq;
    use crate::message::multimodal::MmItem;
    use crate::message::request::MmData;
    use crate::message::response::{ChunkEvent, frame_health_ack};
    use crate::runtime::Runnable;
    use crate::tokenizer_manager::from_scheduler::Dispatcher;
    use crate::tokenizer_manager::wiring::Senders;

    #[test]
    fn http_v1_publishes_node_local_bootstrap_only_on_prefill() {
        let mut metadata = CoreMetadata {
            disaggregation_mode: DisaggregationMode::Prefill,
            ..Default::default()
        };
        metadata.deployment_info.disaggregation_bootstrap_port = Some(19098);
        metadata.deployment_info.rust_server_endpoints = (0..8)
            .map(|rank| crate::message::config::RustServerEndpoint {
                dp_rank: rank,
                endpoint: format!("http://10.0.0.{}:{}", 1 + rank / 4, 30000 + rank % 4),
            })
            .collect();
        let rows = metadata.dp_listeners();
        assert_eq!(rows.len(), 8);
        assert_eq!(rows[2]["bootstrap_address"], "10.0.0.1:19098");
        assert_eq!(rows[6]["url"], "http://10.0.0.2:30002");
        assert_eq!(rows[6]["bootstrap_address"], "10.0.0.2:19098");
        assert!(rows[6].get("identity").is_none());
        metadata.disaggregation_mode = DisaggregationMode::Decode;
        let rows = metadata.dp_listeners();
        assert_eq!(rows[6]["dp_rank"], 6);
        assert!(
            rows.iter()
                .all(|row| row.get("bootstrap_address").is_none())
        );
    }

    struct Harness {
        handle: CoreHandle,
        intake_rx: flume::Receiver<TmEvent>,
        abort_rx: flume::Receiver<AbortSource>,
    }

    impl Harness {
        fn unbounded(response_capacity: usize) -> Self {
            let (intake_tx, intake_rx) = flume::unbounded();
            let (abort_tx, abort_rx) = flume::unbounded();
            Self {
                handle: test_handle(intake_tx, abort_tx, response_capacity),
                intake_rx,
                abort_rx,
            }
        }
    }

    fn test_handle(
        intake_tx: flume::Sender<TmEvent>,
        abort_tx: flume::Sender<AbortSource>,
        response_capacity: usize,
    ) -> CoreHandle {
        configured_handle(
            intake_tx,
            abort_tx,
            response_capacity,
            Default::default(),
            false,
            false,
            BTreeMap::new(),
        )
    }

    fn configured_handle(
        intake_tx: flume::Sender<TmEvent>,
        abort_tx: flume::Sender<AbortSource>,
        response_capacity: usize,
        response_activity: ActivityCounter,
        startup_ready: bool,
        is_disaggregation: bool,
        mm_limits: BTreeMap<String, usize>,
    ) -> CoreHandle {
        CoreHandle::new(
            intake_tx,
            abort_tx,
            CoreConfig {
                response_capacity,
                response_activity,
                startup_ready,
                is_disaggregation,
                mm_limits,
                media_url_policy: Default::default(),
                metadata: CoreMetadata::default(),
            },
        )
    }

    fn generate(rid: &str) -> RequestKind {
        RequestKind::Generate(Box::new(GenerateRequest {
            rid: rid.into(),
            ..Default::default()
        }))
    }

    fn accept_intake(event: TmEvent) -> Request {
        let TmEvent::Intake { request, admission } = event else {
            panic!("expected fresh intake request");
        };
        assert!(admission.try_accept(), "test request should still be live");
        request
    }

    #[tokio::test]
    async fn metrics_observe_producer_completion_before_slow_http_consumes_it() {
        use crate::message::config::MetricsConfig;
        let args = ServerArgs {
            metrics: Some(MetricsConfig {
                multiproc_dir: String::new(),
            }),
            ..Default::default()
        };
        let (tx, rx) = flume::unbounded();
        let core = CoreHandle::new(
            tx,
            flume::unbounded().0,
            CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Default::default(),
                media_url_policy: Default::default(),
                metadata: CoreMetadata::from(&args),
            },
        );
        let call = core
            .generate(GenerateRequest {
                rid: Rid::from_client("slow"),
                ..Default::default()
            })
            .await
            .unwrap();
        let request = accept_intake(rx.recv().unwrap());
        request
            .sink
            .try_send(ResponseItem::Done(ChunkEvent {
                prompt_tokens: 3,
                completion_tokens: 2,
                finish_reason: Some(
                    crate::message::finish_reason::FinishKind::Length { length: Some(2) }.into(),
                ),
                ..Default::default()
            }))
            .unwrap();
        // No CoreCall::recv and no HTTP body poll: telemetry is already complete.
        let before = core.metrics().render();
        assert!(before.contains("sglang:num_requests_total{"));
        assert!(core.abort(Some("slow")));
        drop(call);
        assert_eq!(
            core.metrics().render(),
            before,
            "late abort/drop cannot count a completed request twice"
        );

        let call = core
            .generate(GenerateRequest {
                rid: Rid::from_client("cancel"),
                ..Default::default()
            })
            .await
            .unwrap();
        let request = accept_intake(rx.recv().unwrap());
        assert!(core.abort(Some("cancel")));
        // Cancellation wins before the producer publishes a late terminal frame.
        request
            .sink
            .try_send(ResponseItem::Done(ChunkEvent {
                prompt_tokens: 99,
                completion_tokens: 99,
                finish_reason: Some(
                    crate::message::finish_reason::FinishKind::Length { length: Some(99) }.into(),
                ),
                ..Default::default()
            }))
            .unwrap();
        drop(call);
        let text = core.metrics().render();
        assert!(text.contains("outcome=\"aborted\"} 1"), "{text}");
        assert!(
            !text
                .lines()
                .any(|l| l.starts_with("sglang:generation_tokens_total{") && !l.ends_with(" 2")),
            "{text}"
        );
    }

    #[test]
    fn list_models_returns_static_cards_without_runtime_work() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, abort_rx) = flume::unbounded();
        let handle = CoreHandle::new(
            intake_tx,
            abort_tx,
            CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                startup_ready: false,
                is_disaggregation: false,
                mm_limits: BTreeMap::new(),
                media_url_policy: Default::default(),
                metadata: CoreMetadata {
                    served_model_name: "served-model".into(),
                    max_context_length: 1_u64 << 32,
                    ..Default::default()
                },
            },
        );

        assert_eq!(
            handle.list_models(),
            vec![api::ModelCard {
                id: "served-model".into(),
                root: "served-model".into(),
                parent: None,
                max_model_len: 1_u64 << 32,
            }]
        );
        assert!(intake_rx.try_recv().is_err());
        assert!(abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn cancellation_after_intake_acceptance_aborts_unobserved_handoff() {
        let (intake_tx, intake_rx) = flume::bounded(0);
        let (abort_tx, abort_rx) = flume::unbounded();
        let handle = test_handle(intake_tx, abort_tx, 8);
        let mut submit = Box::pin(handle.submit(generate("accepted-before-cancel")));

        // Park the send on the rendezvous channel. Receiving the event wakes
        // `submit`, but deliberately do not poll it again to observe success.
        assert!(matches!(
            futures::poll!(submit.as_mut()),
            std::task::Poll::Pending
        ));
        let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap() else {
            panic!("expected fresh intake request");
        };
        assert!(admission.try_accept());

        drop(submit);
        drop(request);
        assert!(matches!(
            abort_rx
                .try_recv()
                .expect("accepted cancellation must emit an abort"),
            AbortSource::Guard(rid) if rid.as_str() == "accepted-before-cancel"
        ));
        assert!(abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn cancellation_before_intake_acceptance_suppresses_the_request() {
        let (intake_tx, intake_rx) = flume::bounded(0);
        let (abort_tx, abort_rx) = flume::unbounded();
        let handle = test_handle(intake_tx, abort_tx, 8);
        let mut submit = Box::pin(handle.submit(generate("cancelled-before-accept")));

        assert!(matches!(
            futures::poll!(submit.as_mut()),
            std::task::Poll::Pending
        ));
        let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap() else {
            panic!("expected fresh intake request");
        };

        drop(submit);
        assert!(!admission.try_accept());
        drop(request);
        assert!(abort_rx.try_recv().is_err());
    }

    #[test]
    fn runtime_errors_become_transport_neutral_categories() {
        assert!(matches!(
            translate_runtime_error(Error::Validation("bad input".into())),
            CoreError::InvalidArgument(message)
                if message == "validation failed: bad input"
        ));
        assert!(matches!(
            translate_runtime_error(Error::QueueFull),
            CoreError::Overloaded(message) if message == "to_scheduler channel full"
        ));
        assert!(matches!(
            translate_runtime_error(Error::Disconnected),
            CoreError::Cancelled(message) if message == "client disconnected"
        ));

        assert!(matches!(
            translate_runtime_error(Error::Internal("bug".into())),
            CoreError::Internal(message) if message == "internal error: bug"
        ));
    }

    #[test]
    fn scheduler_status_is_classified_once_for_non_http_adapters() {
        for (status, expected) in [
            (400, CoreErrorKind::InvalidArgument),
            (404, CoreErrorKind::NotFound),
            (408, CoreErrorKind::DeadlineExceeded),
            (412, CoreErrorKind::FailedPrecondition),
            (413, CoreErrorKind::ResourceExhausted),
            (429, CoreErrorKind::ResourceExhausted),
            (432, CoreErrorKind::InvalidArgument),
            (499, CoreErrorKind::Cancelled),
            (500, CoreErrorKind::Internal),
            (503, CoreErrorKind::Unavailable),
            (504, CoreErrorKind::DeadlineExceeded),
        ] {
            let error = CoreError::from_runtime_rejection("rejected".into(), status);
            assert_eq!(error.kind(), expected, "legacy status {status}");
            assert!(matches!(
                error,
                CoreError::RuntimeRejected {
                    legacy_http_status,
                    ..
                } if legacy_http_status == status
            ));
        }
    }

    #[tokio::test]
    async fn generation_exposes_public_id_and_semantic_events() {
        let harness = Harness::unbounded(8);
        let mut call = harness
            .handle
            .generate(GenerateRequest {
                rid: Rid::from_client("public-id"),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(call.public_id(), "public-id");
        assert_ne!(call.runtime.rid.as_str(), "public-id");

        let request = accept_intake(harness.intake_rx.recv().unwrap());
        request
            .sink
            .try_send(ResponseItem::Frame(ChunkEvent {
                text: "delta".into(),
                ..Default::default()
            }))
            .unwrap();
        request
            .sink
            .try_send(ResponseItem::Done(ChunkEvent {
                text: "final".into(),
                ..Default::default()
            }))
            .unwrap();

        assert!(matches!(
            call.recv().await,
            Some(CoreEvent::Delta(CoreOutput { text, .. })) if text == "delta"
        ));
        assert!(matches!(
            call.recv().await,
            Some(CoreEvent::Finished(CoreOutput { text, .. })) if text == "final"
        ));
        assert!(call.recv().await.is_none());
        drop(call);
        assert!(harness.abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn plain_scheduler_abort_remains_a_terminal_output() {
        let harness = Harness::unbounded(8);
        let mut call = harness
            .handle
            .generate(GenerateRequest {
                rid: "plain-abort".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        let request = accept_intake(harness.intake_rx.recv().unwrap());
        request
            .sink
            .try_send(ResponseItem::Done(ChunkEvent {
                finish_reason: serde_json::from_value(serde_json::json!({
                    "type": "abort",
                    "message": "Aborted",
                    "status_code": null,
                    "err_type": null
                }))
                .unwrap(),
                ..Default::default()
            }))
            .unwrap();

        assert!(matches!(
            call.recv().await,
            Some(CoreEvent::Finished(CoreOutput {
                finish_reason: Some(_),
                ..
            }))
        ));
        assert!(call.recv().await.is_none());
        drop(call);
        assert!(harness.abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn generate_batch_failure_aborts_already_accepted_calls() {
        let (intake_tx, intake_rx) = flume::bounded(0);
        let (abort_tx, abort_rx) = flume::unbounded();
        let handle = test_handle(intake_tx, abort_tx, 8);

        let submitter = tokio::spawn(async move {
            handle
                .generate_batch(vec![
                    GenerateRequest {
                        rid: "accepted".into(),
                        ..Default::default()
                    },
                    GenerateRequest {
                        rid: "rejected".into(),
                        ..Default::default()
                    },
                ])
                .await
        });

        // Accept the first rendezvous, then close the channel before the batch
        // task can submit its second item. Rolling the batch back must abort the
        // request that Intake already claimed.
        let request = accept_intake(intake_rx.recv_async().await.unwrap());
        assert_eq!(request.rid.as_str(), "accepted");
        drop(intake_rx);
        assert!(matches!(
            submitter.await.unwrap(),
            Err(CoreError::Unavailable)
        ));

        assert!(matches!(
            abort_rx.recv().unwrap(),
            AbortSource::Guard(rid) if rid.as_str() == "accepted"
        ));
        assert!(abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn generation_preprocessing_rejects_before_intake() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, abort_rx) = flume::unbounded();
        let handle = configured_handle(
            intake_tx,
            abort_tx,
            8,
            Default::default(),
            false,
            false,
            BTreeMap::from([("image".to_owned(), 1)]),
        );
        let request = GenerateRequest {
            mm: Some(Box::new(MmData {
                image_data: vec![
                    MmItem::Source("/not-read-before-limit-1".into()),
                    MmItem::Source("/not-read-before-limit-2".into()),
                ],
                ..Default::default()
            })),
            ..Default::default()
        };

        assert!(matches!(
            handle.generate(request).await,
            Err(CoreError::InvalidArgument(message))
                if message == "Image count 2 exceeds limit 1 per request."
        ));
        assert!(intake_rx.try_recv().is_err());
        assert!(abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn pd_ready_isolated_by_internal_id_and_released_on_abort_or_drop() {
        let h = Harness::unbounded(2);
        let one = Rid::from_client("reuse");
        let two = Rid::from_client("reuse");
        let mut first = h.handle.reserve_generation(one.clone(), None);
        let mut second = h.handle.reserve_generation(two.clone(), None);
        first.arm_ready(0);
        second.arm_ready(0);
        let mut rx = second.ready.take().unwrap();
        drop(first);
        assert!(!h.handle.push_prefill_ready(one.as_str(), 0, None, 8998, 1));
        assert!(matches!(
            rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        assert!(h.handle.abort(Some("reuse")));
        assert!(!h.handle.push_prefill_ready(two.as_str(), 0, None, 8998, 2));
        assert!(rx.await.is_err());
    }

    /// A busy scheduler skips the probe and acknowledges it after its next step.
    /// The dispatcher counts the acknowledgement as scheduler output, so the
    /// probe passes without any batch frame.
    #[tokio::test]
    async fn skipped_probe_passes_on_health_ack_and_cleans_up() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, abort_rx) = flume::unbounded();
        let activity: ActivityCounter = Default::default();
        let (from_scheduler_tx, from_scheduler_rx) =
            crate::tokenizer_manager::channel::from_scheduler(8);
        let (detok_tx, detok_rx) = flume::unbounded();
        let (_shutdown_tx, shutdown_rx) = flume::bounded(1);
        let dispatcher = Dispatcher::new(
            from_scheduler_rx,
            Senders {
                tok_manager_tx: flume::unbounded().0,
                abort_tx: flume::unbounded().0,
                tokenizer_tx: flume::unbounded().0,
                detokenizer_tx: vec![detok_tx],
            },
            activity.clone(),
            shutdown_rx,
        );
        let dispatcher = std::thread::spawn(move || dispatcher.run());
        let handle = configured_handle(
            intake_tx,
            abort_tx,
            8,
            activity,
            true,
            false,
            BTreeMap::new(),
        );
        let probe_handle = handle.clone();
        let probe =
            tokio::spawn(async move { probe_handle.probe_health(Duration::from_secs(1)).await });

        let request = accept_intake(intake_rx.recv_async().await.unwrap());
        let rid = request.rid.clone();
        assert!(rid.as_str().starts_with("HEALTH_CHECK_"));
        assert!(
            !handle.abort(None),
            "internal probes must not enter the public abort-all registry"
        );
        assert!(from_scheduler_tx.push(frame_health_ack()));

        assert_eq!(probe.await.unwrap().unwrap(), HealthStatus::Healthy);
        assert!(matches!(
            abort_rx.recv().unwrap(),
            AbortSource::Guard(aborted) if aborted == rid
        ));
        assert!(abort_rx.try_recv().is_err());
        drop(from_scheduler_tx);
        dispatcher.join().unwrap();
        assert!(
            detok_rx.try_recv().is_err(),
            "an acknowledgement routes nothing"
        );
    }

    #[tokio::test]
    async fn dp_probe_ignores_peer_ack_and_idle_activity_then_finishes_without_abort() {
        let mut h = Harness::unbounded(8);
        Arc::get_mut(&mut h.handle.inner)
            .unwrap()
            .metadata
            .deployment_info
            .enable_dp_attention = true;
        h.handle.mark_ready();
        let activity = &h.handle.inner.response_activity;
        let mut probe = Box::pin(h.handle.probe_health(Duration::from_secs(2)));
        assert!(futures::poll!(&mut probe).is_pending());
        let request = accept_intake(h.intake_rx.try_recv().unwrap());
        activity.health_acks.fetch_add(1, Ordering::Relaxed);
        activity.user_batches.fetch_add(1, Ordering::Relaxed);
        assert!(
            tokio::time::timeout(Duration::from_millis(100), &mut probe)
                .await
                .is_err()
        );
        request.sink.try_send(warmup_done(1)).unwrap();
        assert_eq!(probe.await.unwrap(), HealthStatus::Healthy);
        assert!(h.abort_rx.is_empty());
    }

    #[tokio::test]
    async fn busy_dp_requires_fresh_user_progress_and_retires_once() {
        let mut h = Harness::unbounded(8);
        Arc::get_mut(&mut h.handle.inner)
            .unwrap()
            .metadata
            .deployment_info
            .enable_dp_attention = true;
        h.handle.mark_ready();
        let _user = h
            .handle
            .generate(GenerateRequest {
                rid: Rid::new(),
                input_ids: Some(vec![1]),
                ..Default::default()
            })
            .await
            .unwrap();
        let _request = accept_intake(h.intake_rx.try_recv().unwrap());
        let activity = &h.handle.inner.response_activity;
        activity.user_batches.fetch_add(1, Ordering::Relaxed);
        let mut probe = Box::pin(h.handle.probe_health(Duration::from_secs(2)));
        assert!(futures::poll!(&mut probe).is_pending());
        let request = accept_intake(h.intake_rx.try_recv().unwrap());
        activity.health_acks.fetch_add(1, Ordering::Relaxed);
        assert!(
            tokio::time::timeout(Duration::from_millis(100), &mut probe)
                .await
                .is_err()
        );
        activity.user_batches.fetch_add(1, Ordering::Relaxed);
        assert_eq!(probe.await.unwrap(), HealthStatus::Healthy);
        assert_eq!(h.abort_rx.try_recv().unwrap().rid(), &request.rid);
        assert!(h.abort_rx.is_empty());
    }

    #[tokio::test]
    async fn overlapping_checks_share_one_rid_but_never_reuse_a_completed_check() {
        let h = Harness::unbounded(8);
        h.handle.mark_ready();
        let start = || Box::pin(h.handle.probe_health(Duration::from_secs(2)));
        let mut first = start();
        let mut second = start();
        let mut third = start();
        assert!(futures::poll!(&mut first).is_pending());
        assert!(futures::poll!(&mut second).is_pending());
        assert!(futures::poll!(&mut third).is_pending());
        let request = accept_intake(h.intake_rx.try_recv().unwrap());
        assert!(h.intake_rx.is_empty());
        drop(first);
        assert!(h.abort_rx.is_empty());
        request.sink.try_send(warmup_done(1)).unwrap();
        assert_eq!(second.await.unwrap(), HealthStatus::Healthy);
        // The third waiter still holds the completed result.
        let mut next = start();
        assert!(futures::poll!(&mut next).is_pending());
        let fresh = accept_intake(h.intake_rx.try_recv().unwrap());
        assert_ne!(fresh.rid, request.rid);
        assert_eq!(third.await.unwrap(), HealthStatus::Healthy);
        drop(next);
        assert_eq!(h.abort_rx.try_recv().unwrap().rid(), &fresh.rid);
        assert!(h.abort_rx.is_empty());
    }

    #[tokio::test]
    async fn failed_probe_wins_over_simultaneous_heartbeat_and_fans_out_failure() {
        let h = Harness::unbounded(8);
        h.handle.mark_ready();
        let mut a = Box::pin(h.handle.probe_health(Duration::from_secs(2)));
        let mut b = Box::pin(h.handle.probe_health(Duration::from_secs(2)));
        assert!(futures::poll!(&mut a).is_pending());
        assert!(futures::poll!(&mut b).is_pending());
        let request = accept_intake(h.intake_rx.try_recv().unwrap());
        request
            .sink
            .try_send(ResponseItem::Error(Error::QueueFull))
            .unwrap();
        h.handle
            .inner
            .response_activity
            .health_acks
            .fetch_add(1, Ordering::Relaxed);
        assert_eq!(a.await.unwrap(), HealthStatus::Stalled);
        assert_eq!(b.await.unwrap(), HealthStatus::Stalled);
        assert!(h.abort_rx.is_empty());
        assert!(h.intake_rx.is_empty());
    }

    #[tokio::test]
    async fn plain_abort_or_truncation_is_not_a_healthy_probe() {
        for truncated in [false, true] {
            let h = Harness::unbounded(8);
            h.handle.mark_ready();
            let mut check = Box::pin(h.handle.probe_health(Duration::from_secs(2)));
            assert!(futures::poll!(&mut check).is_pending());
            let request = accept_intake(h.intake_rx.try_recv().unwrap());
            let rid = request.rid.clone();
            if !truncated {
                let abort = ChunkEvent {
                    finish_reason: serde_json::from_value(serde_json::json!({
                        "type": "abort", "status_code": null
                    }))
                    .unwrap(),
                    ..Default::default()
                };
                request.sink.try_send(ResponseItem::Done(abort)).unwrap();
            }
            drop(request);
            assert_eq!(check.await.unwrap(), HealthStatus::Stalled);
            if truncated {
                assert_eq!(h.abort_rx.try_recv().unwrap().rid(), &rid);
            }
            assert!(h.abort_rx.is_empty());
        }
    }

    #[tokio::test]
    async fn health_timeout_covers_blocked_intake_without_leaving_an_orphan() {
        let (tx, rx) = flume::bounded(0);
        let (abort_tx, abort_rx) = flume::unbounded();
        let handle = configured_handle(
            tx,
            abort_tx,
            8,
            Default::default(),
            true,
            true,
            BTreeMap::new(),
        );
        let status = tokio::time::timeout(
            Duration::from_secs(1),
            handle.probe_health(Duration::from_millis(10)),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(status, HealthStatus::Stalled);
        assert!(rx.try_recv().is_err());
        assert!(abort_rx.is_empty());
    }

    #[tokio::test]
    async fn stalled_pd_probe_has_bootstrap_pair_and_cleans_up() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, abort_rx) = flume::unbounded();
        let handle = configured_handle(
            intake_tx,
            abort_tx,
            8,
            Default::default(),
            true,
            true,
            BTreeMap::new(),
        );

        let probe_task = tokio::spawn(async move {
            handle
                .probe_health(Duration::from_millis(50))
                .await
                .unwrap()
        });
        let request = accept_intake(intake_rx.recv_async().await.unwrap());
        let rid = request.rid.clone();
        let RequestKind::Generate(probe) = request.kind else {
            panic!("health must submit a generation request");
        };
        assert_eq!(probe.bootstrap_host.as_deref(), Some(FAKE_BOOTSTRAP_HOST));
        assert_eq!(probe.bootstrap_room, Some(0));
        assert_eq!(probe_task.await.unwrap(), HealthStatus::Stalled);
        assert!(matches!(
            abort_rx.recv().unwrap(),
            AbortSource::Guard(aborted) if aborted == rid
        ));
    }

    fn warmup_done(prompt_tokens: u32) -> ResponseItem {
        ResponseItem::Done(ChunkEvent {
            prompt_tokens,
            finish_reason: serde_json::from_value(serde_json::json!({
                "type": "length", "length": 0
            })).unwrap(),
            ..Default::default()
        })
    }

    #[tokio::test]
    async fn warm_up_succeeds_on_finished_generation() {
        let harness = Harness::unbounded(8);
        let handle = harness.handle.clone();
        let warm_up = tokio::spawn(async move { handle.warm_up(&ServerArgs::default()).await });

        let request = accept_intake(harness.intake_rx.recv_async().await.unwrap());
        let RequestKind::Generate(warmup) = &request.kind else {
            panic!("warmup must submit a generation request");
        };
        assert_eq!(
            warmup.text.as_deref(),
            Some("The capital city of France is")
        );
        assert_eq!(warmup.input_ids, None);
        assert_eq!(warmup.sampling_params.max_new_tokens, Some(8));
        assert_eq!(warmup.bootstrap_host, None);
        assert!(
            !harness.handle.abort(None),
            "startup warmup must not enter the public abort-all registry"
        );
        request
            .sink
            .try_send(warmup_done(3))
            .unwrap();

        assert!(warm_up.await.unwrap().is_ok());
        assert!(!harness.handle.is_ready());
    }

    #[tokio::test]
    async fn pd_warm_up_without_tokenizer_fails_on_truncated_stream() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, _abort_rx) = flume::unbounded();
        let handle = configured_handle(
            intake_tx,
            abort_tx,
            8,
            Default::default(),
            false,
            true,
            BTreeMap::new(),
        );
        let args = ServerArgs {
            skip_tokenizer_init: true,
            disaggregation_mode: DisaggregationMode::Prefill,
            ..Default::default()
        };
        let warm_up = tokio::spawn(async move { handle.warm_up(&args).await });

        let request = accept_intake(intake_rx.recv_async().await.unwrap());
        let RequestKind::Generate(warmup) = &request.kind else {
            panic!("warmup must submit a generation request");
        };
        assert_eq!(warmup.text, None);
        assert_eq!(warmup.input_ids, Some(vec![10, 11, 12]));
        assert_eq!(warmup.bootstrap_host.as_deref(), Some(FAKE_BOOTSTRAP_HOST));
        assert_eq!(warmup.bootstrap_room, Some(0));
        drop(request);

        assert!(warm_up.await.unwrap().is_err());
    }

    fn pd_startup(mode: DisaggregationMode, tokens: usize) -> (Harness, ServerArgs) {
        let (tx, intake_rx) = flume::unbounded();
        let (abort, abort_rx) = flume::unbounded();
        let handle = configured_handle(tx, abort, 8, Default::default(), false, true, BTreeMap::new());
        let mut args = ServerArgs {
            disaggregation_mode: mode,
            skip_tokenizer_init: true,
            ..Default::default()
        };
        args.model_config.context_len = 131072;
        args.model_config.vocab_size = 128000;
        args.deployment_info = serde_json::from_value(serde_json::json!({
            "prefill_warmup_tokens": tokens
        })).unwrap();
        (Harness { handle, intake_rx, abort_rx }, args)
    }

    #[tokio::test]
    async fn warm_up_prefill_waits_for_long_generation_and_preserves_abort_ownership() {
        for outcome in ["done", "failed", "abort", "shortened", "timeout"] {
            let (h, args) = pd_startup(DisaggregationMode::Prefill, 65536);
            let handle = h.handle.clone();
            let task = tokio::spawn(async move { handle.warm_up(&args).await });
            let short = accept_intake(h.intake_rx.recv_async().await.unwrap());
            assert!(h.intake_rx.is_empty());
            short.sink.try_send(warmup_done(3)).unwrap();
            let long = accept_intake(h.intake_rx.recv_async().await.unwrap());
            assert_ne!(short.rid, long.rid);
            let RequestKind::Generate(req) = &long.kind else {
                panic!("expected a prefill generation");
            };
            let ids = req.input_ids.as_ref().unwrap();
            assert_eq!(ids.len(), 65536);
            assert_ne!(ids[0], ids[1]);
            assert!(ids.iter().all(|id| (256..32768).contains(id)));
            assert_eq!(req.sampling_params.max_new_tokens, Some(1));
            assert_eq!(req.bootstrap_host.as_deref(), Some(FAKE_BOOTSTRAP_HOST));
            assert_eq!(req.bootstrap_room, Some(0));
            assert!(!h.handle.abort(None));
            assert!(!task.is_finished());
            assert!(!h.handle.is_ready());
            match outcome {
                "done" => {
                    long.sink.try_send(warmup_done(65536)).unwrap();
                    task.await.unwrap().unwrap();
                }
                "abort" => {
                    long.sink.try_send(ResponseItem::Done(ChunkEvent {
                        prompt_tokens: 65536,
                        finish_reason: serde_json::from_value(serde_json::json!({
                            "type": "abort", "status_code": null
                        })).unwrap(),
                        ..Default::default()
                    })).unwrap();
                    assert!(task.await.unwrap().is_err());
                }
                "shortened" => {
                    long.sink.try_send(warmup_done(32768)).unwrap();
                    assert!(task.await.unwrap().is_err());
                }
                "failed" => {
                    long.sink.try_send(ResponseItem::Error(Error::Validation("rejected".into()))).unwrap();
                    assert!(task.await.unwrap().is_err());
                }
                _ => {
                    task.abort();
                    assert!(task.await.unwrap_err().is_cancelled());
                    assert!(matches!(
                        h.abort_rx.try_recv().unwrap(),
                        AbortSource::Guard(rid) if rid == long.rid
                    ));
                }
            }
            assert!(!h.handle.is_ready(), "only the startup owner may mark ready");
            assert!(h.intake_rx.is_empty());
        }
    }

    #[tokio::test]
    async fn warm_up_decode_and_disabled_prefill_keep_the_short_request_only() {
        for (mode, tokens) in [(DisaggregationMode::Decode, 65536), (DisaggregationMode::Prefill, 0)] {
            let (h, args) = pd_startup(mode, tokens);
            let handle = h.handle.clone();
            let task = tokio::spawn(async move { handle.warm_up(&args).await });
            let req = accept_intake(h.intake_rx.recv_async().await.unwrap());
            req.sink.try_send(warmup_done(3)).unwrap();
            tokio::time::timeout(Duration::from_secs(2), task).await.unwrap().unwrap().unwrap();
            assert!(h.intake_rx.is_empty());
        }
    }

    #[tokio::test]
    async fn optimistic_prefill_warmup_never_publishes_a_business_ready_event() {
        use crate::api_server::http::app::Startup;

        let mut args = ServerArgs {
            disaggregation_mode: DisaggregationMode::Prefill,
            skip_tokenizer_init: true,
            ..Default::default()
        };
        args.model_config.context_len = 131072;
        args.model_config.vocab_size = 128000;
        args.deployment_info.optimistic_pd = true;
        args.deployment_info.prefill_warmup_tokens = 65536;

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
                metadata: CoreMetadata::from(&args),
            },
        );
        let startup = Startup::default();
        startup.scheduler_started();
        let scheduler = async {
            for tokens in [3, 65536] {
                let request = accept_intake(rx.recv_async().await.unwrap());
                let RequestKind::Generate(req) = &request.kind else {
                    panic!("expected warmup generation");
                };
                assert!(!req.stream);
                assert_eq!(req.bootstrap_host.as_deref(), Some(FAKE_BOOTSTRAP_HOST));
                assert_eq!(req.bootstrap_room, Some(0));
                assert!(!core.is_ready());
                assert!(!core.push_prefill_ready(request.rid.as_str(), 0, None, 8998, 0));
                assert!(!core.abort(Some(request.rid.as_str())));
                request.sink.try_send(warmup_done(tokens)).unwrap();
            }
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(startup.run(&core, &args, Duration::from_secs(2)), scheduler);
        })
        .await
        .expect("optimistic PD startup stalled");
        assert_eq!(startup.failure(), None);
        assert!(core.is_ready());
        assert!(rx.is_empty());
    }

    #[tokio::test]
    async fn startup_reports_timeout_and_cancels_only_the_active_request() {
        use crate::api_server::http::app::Startup;
        let (h, args) = pd_startup(DisaggregationMode::Prefill, 65536);
        let startup = Arc::new(Startup::default());
        let state = startup.clone();
        let handle = h.handle.clone();
        let task = tokio::spawn(async move {
            state.run(&handle, &args, Duration::from_millis(500)).await;
        });
        tokio::task::yield_now().await;
        assert!(h.intake_rx.is_empty());
        startup.scheduler_started();
        let short = accept_intake(h.intake_rx.recv_async().await.unwrap());
        short.sink.try_send(warmup_done(3)).unwrap();
        let long = accept_intake(h.intake_rx.recv_async().await.unwrap());
        task.await.unwrap();
        assert!(startup.failure().unwrap().contains("timed out"));
        assert!(!h.handle.is_ready());
        assert!(matches!(
            h.abort_rx.try_recv().unwrap(),
            AbortSource::Guard(rid) if rid == long.rid
        ));
    }

    #[tokio::test]
    async fn startup_retries_only_queue_full_and_propagates_failure() {
        use crate::api_server::http::app::Startup;
        for success in [true, false] {
            let (h, args) = pd_startup(DisaggregationMode::Prefill, 0);
            let startup = Arc::new(Startup::default());
            startup.scheduler_started();
            let state = startup.clone();
            let handle = h.handle.clone();
            let task = tokio::spawn(async move {
                state.run(&handle, &args, Duration::from_secs(3)).await;
            });
            let first = accept_intake(h.intake_rx.recv_async().await.unwrap());
            first.sink.try_send(ResponseItem::Error(Error::QueueFull)).unwrap();
            let retry = accept_intake(h.intake_rx.recv_async().await.unwrap());
            assert_ne!(first.rid, retry.rid);
            let result = if success {
                warmup_done(3)
            } else {
                ResponseItem::Error(Error::QueueFull)
            };
            retry.sink.try_send(result).unwrap();
            task.await.unwrap();
            assert_eq!(startup.failure().is_none(), success);
            assert_eq!(h.handle.is_ready(), success);
            assert!(h.intake_rx.is_empty());
        }
    }

    #[tokio::test]
    async fn control_operation_returns_transport_neutral_payload() {
        let harness = Harness::unbounded(8);
        let handle = harness.handle.clone();
        let task = tokio::spawn(async move {
            handle
                .control(ControlRequest::GetInternalStateReq(
                    GetInternalStateReq::new("control-id".into()),
                ))
                .await
        });

        let request = accept_intake(harness.intake_rx.recv_async().await.unwrap());
        assert_eq!(request.rid.as_str(), "control-id");
        request
            .sink
            .try_send(ResponseItem::Control(Bytes::from_static(b"payload")))
            .unwrap();
        assert_eq!(task.await.unwrap().unwrap(), Bytes::from_static(b"payload"));
        assert!(harness.abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn token_operations_mint_internal_rids() {
        let harness = Harness::unbounded(8);
        let handle = harness.handle.clone();
        let task = tokio::spawn(async move {
            handle
                .detokenize(vec![1, 2], false /* skip_special_tokens */)
                .await
        });

        let request = accept_intake(harness.intake_rx.recv_async().await.unwrap());
        assert!(!request.rid.as_str().is_empty());
        assert!(matches!(
            request.kind,
            RequestKind::Detokenize {
                skip_special_tokens: false,
                ..
            }
        ));
        request
            .sink
            .try_send(ResponseItem::Data(Bytes::from_static(b"decoded")))
            .unwrap();
        assert_eq!(task.await.unwrap().unwrap(), "decoded");

        let handle = harness.handle.clone();
        let task = tokio::spawn(async move {
            handle
                .tokenize("hi".into(), true /* add_special_tokens */)
                .await
        });
        let request = accept_intake(harness.intake_rx.recv_async().await.unwrap());
        assert!(!request.rid.as_str().is_empty());
        assert!(matches!(
            &request.kind,
            RequestKind::Tokenize {
                text,
                add_special_tokens: true,
            } if text == "hi"
        ));
        request
            .sink
            .try_send(ResponseItem::TokenIds(vec![1, 2]))
            .unwrap();
        assert_eq!(task.await.unwrap().unwrap(), vec![1, 2]);
        assert!(harness.abort_rx.try_recv().is_err());
    }

    fn public_request(rid: &str) -> GenerateRequest {
        GenerateRequest {
            rid: Rid::from_client(rid),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn explicit_abort_during_batch_preprocessing_preserves_other_items() {
        for aborted in ["A", "B"] {
            let harness = Harness::unbounded(8);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let requests = ["A", "B"]
                .into_iter()
                .map(|rid| {
                    let mut request = public_request(rid);
                    if rid == aborted {
                        request.mm = Some(Box::new(MmData {
                            image_data: vec![MmItem::Source(format!("http://{addr}/blocked.png"))],
                            ..Default::default()
                        }));
                    }
                    request
                })
                .collect();
            let mut batch = Box::pin(harness.handle.generate_batch(requests));
            assert!(futures::poll!(batch.as_mut()).is_pending());
            // Hold the media response open so cancellation happens during
            // preprocessing, not after the request reaches intake.
            let (media, _) = tokio::time::timeout(Duration::from_secs(5), listener.accept())
                .await
                .unwrap()
                .unwrap();
            assert!(harness.intake_rx.try_recv().is_err());
            assert!(harness.handle.abort(Some(aborted)));
            let mut calls = tokio::time::timeout(Duration::from_secs(5), batch)
                .await
                .expect("cancelled media must not hold up its sibling")
                .unwrap();
            drop(media);

            assert_eq!(
                calls.iter().map(CoreCall::public_id).collect::<Vec<_>>(),
                ["A", "B"]
            );
            let request = accept_intake(harness.intake_rx.try_recv().unwrap());
            assert_ne!(request.rid.client_facing(), aborted);
            assert!(harness.intake_rx.try_recv().is_err());
            request
                .sink
                .try_send(ResponseItem::Done(ChunkEvent::default()))
                .unwrap();
            for call in &mut calls {
                let was_aborted = call.public_id() == aborted;
                let event = call.recv().await;
                if was_aborted {
                    assert!(matches!(
                        event,
                        Some(CoreEvent::Failed(CoreError::Cancelled(_)))
                    ));
                } else {
                    assert!(matches!(event, Some(CoreEvent::Finished(_))));
                }
                assert!(call.recv().await.is_none());
            }
            assert!(!harness.handle.abort(None));
            assert!(harness.abort_rx.try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn explicit_abort_during_batch_admission_preserves_other_items() {
        let (intake_tx, intake_rx) = flume::bounded(0);
        let (abort_tx, abort_rx) = flume::unbounded();
        let handle = test_handle(intake_tx, abort_tx, 8);
        let mut batch = Box::pin(
            handle.generate_batch(["A", "B", "C"].into_iter().map(public_request).collect()),
        );
        assert!(futures::poll!(batch.as_mut()).is_pending());
        let first = accept_intake(intake_rx.recv_async().await.unwrap());
        assert_eq!(first.rid.client_facing(), "A");

        // A is accepted; B is blocked on intake; C has not been submitted yet.
        assert!(futures::poll!(batch.as_mut()).is_pending());
        assert!(handle.abort(Some("B")));
        assert!(futures::poll!(batch.as_mut()).is_pending());
        let last = accept_intake(intake_rx.recv_async().await.unwrap());
        assert_eq!(last.rid.client_facing(), "C");
        let mut calls = batch.await.unwrap();
        assert_eq!(
            calls.iter().map(CoreCall::public_id).collect::<Vec<_>>(),
            ["A", "B", "C"]
        );
        assert!(intake_rx.try_recv().is_err());
        assert!(abort_rx.try_recv().is_err(), "A must remain active");

        for request in [first, last] {
            request
                .sink
                .try_send(ResponseItem::Done(ChunkEvent::default()))
                .unwrap();
        }
        for (index, call) in calls.iter_mut().enumerate() {
            let event = call.recv().await;
            if index == 1 {
                assert!(matches!(
                    event,
                    Some(CoreEvent::Failed(CoreError::Cancelled(_)))
                ));
            } else {
                assert!(matches!(event, Some(CoreEvent::Finished(_))));
            }
            assert!(call.recv().await.is_none());
        }
        assert!(!handle.abort(None));
        assert!(abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn explicit_abort_cancels_duplicates_but_not_later_id_reuse() {
        let harness = Harness::unbounded(8);
        let mut first = harness
            .handle
            .generate(public_request("same"))
            .await
            .unwrap();
        let mut second = harness
            .handle
            .generate(public_request("same"))
            .await
            .unwrap();
        let old_a = accept_intake(harness.intake_rx.recv().unwrap());
        let old_b = accept_intake(harness.intake_rx.recv().unwrap());
        assert!(harness.handle.abort(Some("same")));
        assert!(!harness.handle.abort(Some("same")));
        // Backend cancellation does not depend on polling either response.
        let aborted: std::collections::HashSet<_> = (0..2)
            .map(|_| harness.abort_rx.try_recv().unwrap().rid().clone())
            .collect();
        assert_eq!(aborted, [old_a.rid, old_b.rid].into_iter().collect());

        let new = harness
            .handle
            .generate(public_request("same"))
            .await
            .unwrap();
        let new_request = accept_intake(harness.intake_rx.recv().unwrap());
        for call in [&mut first, &mut second] {
            assert!(matches!(
                call.recv().await,
                Some(CoreEvent::Failed(CoreError::Cancelled(_)))
            ));
            assert!(call.recv().await.is_none());
        }
        drop((first, second));
        assert!(harness.abort_rx.try_recv().is_err());
        assert!(harness.handle.abort(Some("same")));
        assert_eq!(harness.abort_rx.try_recv().unwrap().rid(), &new_request.rid);
        drop(new);
        assert!(harness.abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn explicit_abort_before_admission_prevents_intake_acceptance() {
        let harness = Harness::unbounded(8);
        let mut call = harness
            .handle
            .generate(public_request("queued"))
            .await
            .unwrap();
        assert!(harness.handle.abort(Some("queued")));
        let TmEvent::Intake { admission, .. } = harness.intake_rx.recv().unwrap() else {
            panic!("expected intake");
        };
        assert!(!admission.try_accept());
        assert!(matches!(
            call.recv().await,
            Some(CoreEvent::Failed(CoreError::Cancelled(_)))
        ));
        drop(call);
        assert!(harness.abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn explicit_abort_wakes_a_submission_blocked_on_admission() {
        let (intake_tx, intake_rx) = flume::bounded(0);
        let (abort_tx, abort_rx) = flume::unbounded();
        let handle = test_handle(intake_tx, abort_tx, 8);
        let mut submit = Box::pin(handle.generate(public_request("blocked")));
        assert!(futures::poll!(submit.as_mut()).is_pending());
        assert!(handle.abort(Some("blocked")));
        assert!(matches!(submit.await, Err(CoreError::Cancelled(_))));
        if let Ok(TmEvent::Intake { admission, .. }) = intake_rx.try_recv() {
            assert!(!admission.try_accept());
        }
        assert!(abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn completed_and_dropped_calls_are_removed_from_abort_lookup() {
        let harness = Harness::unbounded(8);
        let mut call = harness
            .handle
            .generate(public_request("done"))
            .await
            .unwrap();
        let request = accept_intake(harness.intake_rx.recv().unwrap());
        request
            .sink
            .try_send(ResponseItem::Done(ChunkEvent::default()))
            .unwrap();
        assert!(matches!(call.recv().await, Some(CoreEvent::Finished(_))));
        assert!(!harness.handle.abort(Some("done")));
        drop(call);
        assert!(harness.abort_rx.try_recv().is_err());

        let call = harness
            .handle
            .generate(public_request("dropped"))
            .await
            .unwrap();
        let request = accept_intake(harness.intake_rx.recv().unwrap());
        drop(call);
        assert_eq!(harness.abort_rx.try_recv().unwrap().rid(), &request.rid);
        assert!(!harness.handle.abort(Some("dropped")));
        assert!(!harness.handle.abort(None));
    }

    #[tokio::test]
    async fn abort_all_excludes_detokenization_and_preserves_future_requests() {
        let harness = Harness::unbounded(8);
        let mut decode = Box::pin(harness.handle.detokenize(vec![1], true));
        assert!(futures::poll!(decode.as_mut()).is_pending());
        let decoder = accept_intake(harness.intake_rx.recv().unwrap());
        let a = harness.handle.generate(public_request("a")).await.unwrap();
        let b = harness.handle.generate(public_request("b")).await.unwrap();
        let req_a = accept_intake(harness.intake_rx.recv().unwrap());
        let req_b = accept_intake(harness.intake_rx.recv().unwrap());
        assert!(harness.handle.abort(None));
        let aborted: std::collections::HashSet<_> = (0..2)
            .map(|_| harness.abort_rx.try_recv().unwrap().rid().clone())
            .collect();
        assert_eq!(aborted, [req_a.rid, req_b.rid].into_iter().collect());
        decoder
            .sink
            .try_send(ResponseItem::Data(Bytes::from_static(b"text")))
            .unwrap();
        assert_eq!(decode.await.unwrap(), "text");
        drop((a, b));
        assert!(harness.abort_rx.try_recv().is_err());
        assert!(!harness.handle.abort(None));
        let future = harness
            .handle
            .generate(public_request("future"))
            .await
            .unwrap();
        let request = accept_intake(harness.intake_rx.recv().unwrap());
        drop(future);
        assert_eq!(harness.abort_rx.try_recv().unwrap().rid(), &request.rid);
    }

    #[tokio::test]
    async fn abort_is_observed_when_draining_buffered_frames() {
        let harness = Harness::unbounded(8);
        let mut call = harness
            .handle
            .generate(public_request("buffered"))
            .await
            .unwrap();
        let request = accept_intake(harness.intake_rx.recv().unwrap());
        request
            .sink
            .try_send(ResponseItem::Frame(ChunkEvent::default()))
            .unwrap();
        assert!(harness.handle.abort(Some("buffered")));
        let mut events = Vec::new();
        call.drain_ready(&mut events);
        assert!(matches!(
            events.as_slice(),
            [CoreEvent::Failed(CoreError::Cancelled(_))]
        ));
        assert!(call.recv().await.is_none());
    }
    #[tokio::test]
    async fn media_policy_rejection_preserves_rid_reuse_pd_pairing_and_abort() {
        let mut harness = Harness::unbounded(8);
        Arc::get_mut(&mut harness.handle.inner)
            .unwrap()
            .media_url_policy
            .allowed_domains = vec!["images.example".into()];
        let mut rejected = public_request("aigate-image");
        rejected.mm = Some(Box::new(MmData {
            image_data: vec![MmItem::Source("http://127.0.0.1:1/blocked.png".into())],
            ..Default::default()
        }));
        let error = harness.handle.generate(rejected).await.err().unwrap();
        assert!(matches!(error, CoreError::InvalidArgument(_)));
        assert!(harness.intake_rx.try_recv().is_err());
        assert!(!harness.handle.abort(Some("aigate-image")));
        assert!(harness.abort_rx.try_recv().is_err());
        let mut valid = public_request("aigate-image");
        valid.bootstrap_room = Some(42);
        valid.bootstrap_pair_key = Some("pair-image".into());
        valid.disagg_prefill_dp_rank = Some(2);
        valid.mm = Some(Box::new(MmData {
            image_data: vec![MmItem::Source("data:image/png;base64,AA==".into())],
            ..Default::default()
        }));
        let call = harness.handle.generate(valid).await.unwrap();
        assert_eq!(call.public_id(), "aigate-image");
        let request = accept_intake(harness.intake_rx.recv().unwrap());
        let RequestKind::Generate(g) = &request.kind else {
            panic!("generate");
        };
        assert_eq!(g.bootstrap_room, Some(42));
        assert_eq!(g.bootstrap_pair_key.as_deref(), Some("pair-image"));
        assert_eq!(g.disagg_prefill_dp_rank, Some(2));
        assert!(harness.handle.abort(Some("aigate-image")));
        assert_eq!(harness.abort_rx.try_recv().unwrap().rid(), &request.rid);
        drop(call);
        assert!(harness.abort_rx.try_recv().is_err());
    }
}
