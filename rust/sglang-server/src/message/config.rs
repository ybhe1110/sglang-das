//! Runtime configuration: the rust-server boot knobs
//! ([`RustServerServerArgs`]), the scheduler's typed `server_args` handoff
//! ([`ServerArgs`] / [`ModelConfig`] / [`MetricsConfig`]), the
//! [`RuntimeConfig`] pairing them for `runtime::start`, and the Rust MM
//! pipeline handoff ([`MmSpec`]).
//!
//! [`ServerArgs`] / [`ModelConfig`] / [`MetricsConfig`] /
//! [`DefaultSamplingParams`] / [`DisaggregationMode`] / [`MmSpec`] /
//! [`MmFamily`] / [`MmResample`] are
//! also `#[pyclass]`es: the Python scheduler (`RustServer._build_server_args`
//! / `_build_mm_spec`) constructs them directly by keyword and hands them to
//! `Server`. There is one schema — this file — and
//! pyo3 enforces it at construction: every field is a required, typed
//! constructor argument, so a drifted caller fails at boot rather than running
//! on a silently-defaulted knob. The `#[pyo3::pymethods]` constructors below
//! each struct — plus the hand-written extractions,
//! [`PreferredSamplingParams`] and [`LaunchServerInfo`] — are the only
//! Python-facing code in this file;
//! the rest is pure Rust.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Boot knobs specific to the embedded rust server — none of these exist in
/// the Python-built [`ServerArgs`]; they arrive as explicit
/// `Server::start` parameters.
#[derive(Clone, Debug)]
pub struct RustServerServerArgs {
    pub http_addr: SocketAddr,
    /// The gRPC transport's listen address; `None` keeps it disabled.
    pub grpc_addr: Option<SocketAddr>,
    pub http_api_worker_num: usize,
    pub to_scheduler_cap: usize,
    pub from_scheduler_cap: usize,
    pub stage_channel_cap: usize,
    /// CPU core ids the pools pin to (e.g. this rank's NUMA-local cores minus
    /// the scheduler's reserved launch cores). `None` → run unpinned.
    pub cores: Option<Vec<usize>>,
    /// This listener serves the node's `/metrics` (when metrics are on). Only
    /// the base port does: every listener would render the same node-wide
    /// files, so a scraper of each DP rank's port would count them N times.
    pub metrics_listener: bool,
}

impl Default for RustServerServerArgs {
    fn default() -> Self {
        Self {
            http_addr: "127.0.0.1:30000".parse().unwrap(),
            grpc_addr: None,
            http_api_worker_num: 2,
            to_scheduler_cap: 8192,
            from_scheduler_cap: 8192,
            stage_channel_cap: 8192,
            cores: None,
            metrics_listener: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RuntimeConfig {
    /// Rust-server-only boot knobs (listen address, pool/ring sizes, pinning).
    pub rust_server_args: RustServerServerArgs,
    /// The scheduler's [`ServerArgs`] (worker counts, tokenizer source,
    /// config-endpoint metadata). `Arc` so cloning the config (and, downstream,
    /// each `AppState`) is cheap; immutable after construction.
    pub server_args: Arc<ServerArgs>,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            rust_server_args: RustServerServerArgs::default(),
            server_args: Arc::new(ServerArgs::default()),
        }
    }
}

/// The scheduler's launch-time handoff (`RustServer._build_server_args`):
/// the `server_args` fields the rust server reads, the resolved
/// [`ModelConfig`], and launch-time stamps. Values are post-`__post_init__`
/// (all paths and names resolved). Constructed from Python via the `#[new]` in
/// `lib.rs`, whose keyword parameters are exactly these fields.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug)]
pub struct ServerArgs {
    /// HF repo id / local dir of the model, reported by `/get_model_info`.
    pub model_path: String,
    /// Model name reported by `/v1/models` and `/server_info`.
    pub served_model_name: String,
    /// Tokenizer source (model dir / `tokenizer.json` / HF repo id). Empty only
    /// in standalone (test) configs — then boot requires `skip_tokenizer_init`.
    pub tokenizer_path: String,
    /// HF revision, used only when `tokenizer_path` is a repo id. `None` → main.
    pub revision: Option<String>,
    /// Weight format selected by `--load-format`, reported by `/get_model_info`.
    /// The blob carries the post-`__post_init__` value (`auto` is already
    /// narrowed to `gguf` / `mistral` / `runai_streamer` / `remote` where the
    /// checkpoint demands it). Not consumed for loading -- the scheduler owns
    /// that; `None` only when the blob omits the key.
    pub load_format: Option<String>,
    /// Operator-supplied weight version, reported by `/model_info`. Defaults to
    /// `"default"` on the Python side, so it is present in every blob; `None`
    /// only when the blob omits the key.
    pub weight_version: Option<String>,
    /// HTTP bind address (see [`Self::bind`]).
    pub host: String,
    pub port: u16,
    /// Optional gRPC base port. The same per-rank offset as HTTP is applied at
    /// the Python→Rust startup boundary; `None` keeps gRPC disabled.
    pub grpc_port: Option<u16>,
    /// Log levels driving the access log — uvicorn runs at
    /// `log_level_http or log_level` (see [`Self::http_access_log_enabled`]).
    pub log_level: String,
    pub log_level_http: Option<String>,
    /// Optional built-in chat-template name or path to a Jinja/legacy JSON
    /// template file. Without an override, uses the tokenizer config template.
    pub chat_template: Option<String>,
    /// Parser selected by `--tool-call-parser`.
    pub tool_call_parser: Option<String>,
    /// Reasoning splitter selected by `--reasoning-parser` (e.g. deepseek-r1).
    /// When set, chat completions strip the model's reasoning markers out of
    /// `content` into `reasoning_content` — both unary and streaming.
    pub reasoning_parser: Option<String>,
    /// Python's global default for whether an SSE stream ends with a usage chunk.
    pub stream_response_default_include_usage: bool,
    /// Include the actual cached prompt tokens in OpenAI response usage.
    pub enable_cache_report: bool,
    /// Pinned tokenizer threads / detok shards (Python asserts both ≥ 1).
    pub tokenizer_worker_num: usize,
    /// Optional DeepSeek V4.1 HTTP prompt encoder, shared by counting and generation.
    pub dsv41_prompt_encoder: String,
    /// Independent per-listener pools; None preserves the legacy shared count.
    pub rust_chat_prepare_workers: Option<usize>,
    pub rust_tokenizer_workers: Option<usize>,
    pub rust_http_workers: Option<usize>,
    pub rust_prompt_prepare_workers: Option<usize>,
    pub rust_prompt_prepare_capacity: Option<usize>,
    pub detokenizer_worker_num: usize,
    /// Token-ids-in / token-ids-out mode: no tokenizer load, raw `output_ids`
    /// frames.
    pub skip_tokenizer_init: bool,
    /// Start accepting health checks immediately instead of waiting for the
    /// main process's startup warmup request to finish.
    pub skip_server_warmup: bool,
    /// Extra headers on a successful `/health_generate` response, for a router
    /// that reads deployment metadata off the deep health probe.
    pub health_generate_headers: BTreeMap<String, String>,
    /// Priority given to a generation request that sets none; `None` unless
    /// priority scheduling is on (Python `_set_default_priority`).
    pub default_priority_value: Option<i64>,
    /// Apply the router's `x-override-*` headers to `/generate` bodies
    /// (`SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES`).
    pub enable_request_header_overrides: bool,
    /// Streamed `/generate` frames carry per-step deltas instead of cumulative
    /// text. Matches the Python `TokenizerManager`.
    pub incremental_streaming_output: bool,
    /// PD-disaggregation role. (On prefill, the KV bootstrap registry is mounted
    /// on the api router — see [`Self::enable_pd_bootstrap`].)
    pub disaggregation_mode: DisaggregationMode,
    /// The resolved Python `ModelConfig`, attached at handoff time.
    pub model_config: ModelConfig,
    /// Launch-time sampling defaults merged beneath per-request values and
    /// advertised by `/get_model_info`.
    pub preferred_sampling_params: Option<PreferredSamplingParams>,
    /// Native-generation launch policy normally applied by Python ingress.
    pub lora_ids: BTreeMap<String, String>,
    pub enable_strict_thinking: bool,
    /// Per-modality media-count limits from `--limit-mm-data-per-request`.
    pub limit_mm_data_per_request: BTreeMap<String, usize>,
    pub allowed_media_domains: Vec<String>,
    pub media_url_max_file_size_mb: u64,
    /// Over-long inputs are truncated to fit the context instead of 400ing, and
    /// `max_new_tokens` is clamped rather than rejected (Python
    /// `TokenizerManager._validate_one_request`).
    pub allow_auto_truncate: bool,
    /// `return_hidden_states` is refused unless the server was launched with it:
    /// the scheduler simply won't produce them, so the request would 200 with the
    /// field silently missing.
    pub enable_return_hidden_states: bool,
    /// Output slots reserved per request on top of its input (eagle stores draft
    /// tokens there). Not a `server_args` field — `TokenizerManager` derives it and
    /// `RustServer._build_server_args` stamps it in, so both sides count alike.
    pub num_reserved_tokens: u64,
    /// `/v1/tokenize`'s `max_model_len`: the Python tokenizer's
    /// `model_max_length` (`-1` when it has none), or the context length when
    /// that is not a 64-bit integer.
    pub tokenizer_model_max_length: i64,
    pub bos_token_id: Option<i64>,
    pub default_chat_template_kwargs: std::collections::HashMap<String, serde_json::Value>,
    pub utility_workers: usize,
    pub utility_capacity: usize,
    /// Launch-time stamps (not `server_args` fields): sglang package version
    /// and the scheduler-derived KV token capacity, reported by `/server_info`.
    pub version: String,
    pub max_total_num_tokens: u64,
    /// Resolved deployment metadata used by out-of-process orchestrators.
    pub deployment_info: DeploymentInfo,
    /// Python's `/server_info` fields that are fixed at launch, which
    /// `/server_info` reports beneath its runtime fields.
    pub launch_server_info: LaunchServerInfo,
    /// The scheduler's shared-memory load snapshot file, its DP rank count and
    /// this listener's own slot, which `/v1/loads` reads (`None` when snapshots
    /// go over ZMQ instead), plus the accelerator name and per-rank count that
    /// endpoint reports.
    pub(crate) http_snapshot: crate::utils::dp_reporter::HttpSnapshot,
    pub load_snapshot_path: Option<String>,
    pub load_snapshot_dp_size: usize,
    pub load_snapshot_dp_rank: usize,
    pub accelerator: Option<String>,
    pub num_accelerators: u32,
    /// Prometheus metrics (`--enable-metrics`); `None` serves no `/metrics`.
    pub metrics: Option<MetricsConfig>,
    /// Stamped before applying the node-local listener offset; not a Python argument.
    pub metrics_base_port: Option<u16>,
    pub dp_state: Option<crate::api_server::core::dp_registry::DpConfig>,
    pub routing: Option<crate::utils::load_stream::RoutingConfig>,
    pub prebound_fds: BTreeMap<String, i64>,
    pub(crate) mooncake_probe: Option<crate::prequery::Probe>,
}

#[pyo3::pymethods]
impl ServerArgs {
    #[new]
    #[pyo3(signature = (*,
        model_path,
        served_model_name,
        tokenizer_path,
        revision,
        load_format,
        weight_version,
        host,
        port,
        grpc_port,
        log_level,
        log_level_http,
        chat_template,
        tool_call_parser,
        reasoning_parser,
        stream_response_default_include_usage,
        tokenizer_worker_num,
        detokenizer_worker_num,
        skip_tokenizer_init,
        skip_server_warmup,
        health_generate_headers,
        default_priority_value,
        enable_request_header_overrides,
        incremental_streaming_output,
        disaggregation_mode,
        model_config,
        preferred_sampling_params,
        lora_ids,
        enable_strict_thinking,
        limit_mm_data_per_request,
        allowed_media_domains,
        media_url_max_file_size_mb,
        allow_auto_truncate,
        enable_return_hidden_states,
        num_reserved_tokens,
        tokenizer_model_max_length,
        bos_token_id, default_chat_template_kwargs, utility_workers, utility_capacity,
        version,
        max_total_num_tokens,
        deployment_info,
        launch_server_info,
        load_snapshot_path,
        load_snapshot_dp_size,
        load_snapshot_dp_rank,
        accelerator,
        num_accelerators,
        metrics,
        dp_state_config = None,
        mooncake_prequery = None,
        routing_config = None,
        rust_chat_prepare_workers = None,
        rust_tokenizer_workers = None,
        rust_http_workers = None,
        rust_prompt_prepare_workers = None,
        rust_prompt_prepare_capacity = None,
        dsv41_prompt_encoder = "default",
        enable_cache_report = false,
    ))]
    // The parameter list IS the schema; one keyword per field, all required.
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        model_path: String,
        served_model_name: String,
        tokenizer_path: String,
        revision: Option<String>,
        load_format: Option<String>,
        weight_version: Option<String>,
        host: String,
        port: u16,
        grpc_port: Option<u16>,
        log_level: String,
        log_level_http: Option<String>,
        chat_template: Option<String>,
        tool_call_parser: Option<String>,
        reasoning_parser: Option<String>,
        stream_response_default_include_usage: bool,
        tokenizer_worker_num: usize,
        detokenizer_worker_num: usize,
        skip_tokenizer_init: bool,
        skip_server_warmup: bool,
        health_generate_headers: BTreeMap<String, String>,
        default_priority_value: Option<i64>,
        enable_request_header_overrides: bool,
        incremental_streaming_output: bool,
        disaggregation_mode: DisaggregationMode,
        model_config: ModelConfig,
        preferred_sampling_params: Option<PreferredSamplingParams>,
        lora_ids: BTreeMap<String, String>,
        enable_strict_thinking: bool,
        limit_mm_data_per_request: BTreeMap<String, usize>,
        allowed_media_domains: Vec<String>,
        media_url_max_file_size_mb: u64,
        allow_auto_truncate: bool,
        enable_return_hidden_states: bool,
        num_reserved_tokens: u64,
        tokenizer_model_max_length: i64,
        bos_token_id: Option<i64>,
        default_chat_template_kwargs: &str,
        utility_workers: usize,
        utility_capacity: usize,
        version: String,
        max_total_num_tokens: u64,
        deployment_info: DeploymentInfo,
        launch_server_info: LaunchServerInfo,
        load_snapshot_path: Option<String>,
        load_snapshot_dp_size: usize,
        load_snapshot_dp_rank: usize,
        accelerator: Option<String>,
        num_accelerators: u32,
        metrics: Option<MetricsConfig>,
        dp_state_config: Option<&str>,
        mooncake_prequery: Option<(String, Option<pyo3::Py<pyo3::PyAny>>, u64)>,
        routing_config: Option<&str>,
        rust_chat_prepare_workers: Option<usize>,
        rust_tokenizer_workers: Option<usize>,
        rust_http_workers: Option<usize>,
        rust_prompt_prepare_workers: Option<usize>,
        rust_prompt_prepare_capacity: Option<usize>,
        dsv41_prompt_encoder: &str,
        enable_cache_report: bool,
    ) -> pyo3::PyResult<Self> {
        Ok(Self {
            model_path,
            served_model_name,
            tokenizer_path,
            revision,
            load_format,
            weight_version,
            host,
            port,
            grpc_port,
            log_level,
            log_level_http,
            chat_template,
            tool_call_parser,
            reasoning_parser,
            stream_response_default_include_usage,
            enable_cache_report,
            tokenizer_worker_num,
            rust_chat_prepare_workers,
            rust_tokenizer_workers,
            dsv41_prompt_encoder: dsv41_prompt_encoder.to_owned(),
            rust_http_workers,
            rust_prompt_prepare_workers,
            rust_prompt_prepare_capacity,
            detokenizer_worker_num,
            skip_tokenizer_init,
            skip_server_warmup,
            health_generate_headers,
            default_priority_value,
            enable_request_header_overrides,
            incremental_streaming_output,
            disaggregation_mode,
            model_config,
            preferred_sampling_params,
            lora_ids,
            enable_strict_thinking,
            limit_mm_data_per_request,
            allowed_media_domains,
            media_url_max_file_size_mb,
            allow_auto_truncate,
            enable_return_hidden_states,
            num_reserved_tokens,
            tokenizer_model_max_length,
            bos_token_id,
            default_chat_template_kwargs: serde_json::from_str(default_chat_template_kwargs)
                .map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "invalid default_chat_template_kwargs: {e}"
                    ))
                })?,
            utility_workers,
            utility_capacity,
            version,
            max_total_num_tokens,
            deployment_info,
            launch_server_info,
            http_snapshot: Default::default(),
            load_snapshot_path,
            load_snapshot_dp_size,
            load_snapshot_dp_rank,
            accelerator,
            num_accelerators,
            metrics,
            metrics_base_port: None,
            prebound_fds: BTreeMap::new(),
            mooncake_probe: mooncake_prequery.map(crate::prequery::Probe::start),
            routing: routing_config
                .map(serde_json::from_str)
                .transpose()
                .map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("invalid routing_config: {e}"))
                })?,
            dp_state: dp_state_config
                .map(serde_json::from_str)
                .transpose()
                .map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("invalid dp_state_config: {e}"))
                })?,
        })
    }
}

impl Default for ServerArgs {
    /// A standalone (test) config: no model, no tokenizer, unified role, but a
    /// complete `model_config` so the runtime boots. Real launches never use
    /// this — Python supplies every field.
    fn default() -> Self {
        Self {
            model_path: String::new(),
            served_model_name: String::new(),
            tokenizer_path: String::new(),
            revision: None,
            load_format: None,
            weight_version: None,
            host: "127.0.0.1".into(),
            port: 30000,
            grpc_port: None,
            log_level: "info".into(),
            log_level_http: None,
            chat_template: None,
            tool_call_parser: None,
            reasoning_parser: None,
            stream_response_default_include_usage: false,
            enable_cache_report: false,
            tokenizer_worker_num: 1,
            rust_chat_prepare_workers: None,
            rust_tokenizer_workers: None,
            rust_http_workers: None,
            rust_prompt_prepare_workers: None,
            rust_prompt_prepare_capacity: None,
            dsv41_prompt_encoder: "default".into(),
            detokenizer_worker_num: 1,
            skip_tokenizer_init: false,
            skip_server_warmup: false,
            health_generate_headers: BTreeMap::new(),
            default_priority_value: None,
            enable_request_header_overrides: false,
            incremental_streaming_output: false,
            disaggregation_mode: DisaggregationMode::Null,
            model_config: ModelConfig::default(),
            preferred_sampling_params: None,
            lora_ids: BTreeMap::new(),
            enable_strict_thinking: false,
            limit_mm_data_per_request: BTreeMap::new(),
            allowed_media_domains: Vec::new(),
            media_url_max_file_size_mb: 64,
            allow_auto_truncate: false,
            enable_return_hidden_states: false,
            num_reserved_tokens: 0,
            tokenizer_model_max_length: -1,
            bos_token_id: None,
            default_chat_template_kwargs: Default::default(),
            utility_workers: 1,
            utility_capacity: 8,
            version: String::new(),
            max_total_num_tokens: 0,
            deployment_info: DeploymentInfo::default(),
            launch_server_info: LaunchServerInfo::default(),
            http_snapshot: Default::default(),
            load_snapshot_path: None,
            load_snapshot_dp_size: 0,
            load_snapshot_dp_rank: 0,
            accelerator: None,
            num_accelerators: 0,
            metrics: None,
            metrics_base_port: None,
            dp_state: None,
            routing: None,
            prebound_fds: BTreeMap::new(),
            mooncake_probe: None,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct DeploymentInfo {
    pub disaggregation_bootstrap_port: Option<u16>,
    #[serde(skip_serializing)]
    pub require_prefill_bootstrap: bool,
    // Optimistic PD admission policy. D must not fall back to room % DP.
    #[serde(skip_serializing)]
    pub optimistic_pd: bool,
    pub node_rank: u32,
    pub nnodes: u32,
    pub dp_size: u32,
    pub dp_rank: Option<u32>,
    pub dist_init_addr: Option<String>,
    pub base_gpu_id: u32,
    pub page_size: Option<u32>,
    pub dcp_size: u32,
    pub max_running_requests: Option<u64>,
    pub max_prefill_tokens: u64,
    /// Scheduler-bounded, internal P startup generation. Zero keeps the short probe only.
    #[serde(skip_serializing)]
    pub prefill_warmup_tokens: usize,
    pub enable_dp_attention: bool,
    pub speculative_algorithm: Option<String>,
    pub enable_hierarchical_cache: bool,
    pub hicache_ratio: Option<f64>,
    pub hicache_size: u64,
    pub hicache_write_policy: Option<String>,
    pub hicache_host_total_tokens: Option<u64>,
    pub kv_event_sources: Vec<KvEventSource>,
    pub node_listeners: Vec<NodeRustListener>,
    pub rust_server_endpoints: Vec<RustServerEndpoint>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct NodeRustListener {
    pub port_offset: u16,
    pub dp_rank: u32,
    pub http_port: u16,
    pub grpc_port: Option<u16>,
}

/// Discovery addresses only. Controls retain the v2 per-instance fencing path.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct RustServerEndpoint {
    pub dp_rank: u32,
    pub endpoint: String,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct KvEventSource {
    pub dp_rank: u32,
    pub endpoint: String,
    pub topic: String,
    pub block_size: u32,
}

impl<'py> pyo3::FromPyObject<'_, 'py> for DeploymentInfo {
    type Error = pyo3::PyErr;

    fn extract(obj: pyo3::Borrowed<'_, 'py, pyo3::PyAny>) -> pyo3::PyResult<Self> {
        let text = obj.extract::<String>()?;
        serde_json::from_str(&text).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "deployment_info is not valid JSON: {e}"
            ))
        })
    }
}

/// Prometheus metrics, as Python serves them with `--enable-metrics`.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug)]
pub struct MetricsConfig {
    /// `PROMETHEUS_MULTIPROC_DIR`: every process's prometheus_client files,
    /// which `/metrics` merges on each scrape.
    pub multiproc_dir: String,
}

#[pyo3::pymethods]
impl MetricsConfig {
    #[new]
    #[pyo3(signature = (*, multiproc_dir))]
    fn py_new(multiproc_dir: String) -> Self {
        Self { multiproc_dir }
    }
}

/// `--preferred-sampling-params`, carried verbatim: `/get_model_info` echoes
/// whatever Python advertises, and the keys are whatever `SamplingParams`
/// accepts, so there is no fixed field list to model as a `#[pyclass]`.
#[derive(Clone, Debug, Serialize)]
#[serde(transparent)]
pub struct PreferredSamplingParams(pub serde_json::Value);

impl<'py> pyo3::FromPyObject<'_, 'py> for PreferredSamplingParams {
    type Error = pyo3::PyErr;

    fn extract(obj: pyo3::Borrowed<'_, 'py, pyo3::PyAny>) -> pyo3::PyResult<Self> {
        let text = obj.extract::<String>()?;
        serde_json::from_str(&text).map(Self).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "preferred_sampling_params is not valid JSON: {e}"
            ))
        })
    }
}

/// Python's launch-time `/server_info` fields (`rust_server/config.py`'s
/// `_launch_server_info`: the resolved `server_args`, `launch_command`, the
/// scheduler's init info, `kv_events`), carried verbatim as one JSON object.
/// `Arc` because every `/server_info` response starts from a copy.
#[derive(Clone, Debug, Default)]
pub struct LaunchServerInfo(pub Arc<serde_json::Map<String, serde_json::Value>>);

impl<'py> pyo3::FromPyObject<'_, 'py> for LaunchServerInfo {
    type Error = pyo3::PyErr;

    fn extract(obj: pyo3::Borrowed<'_, 'py, pyo3::PyAny>) -> pyo3::PyResult<Self> {
        let text = obj.extract::<String>()?;
        match serde_json::from_str(&text) {
            Ok(serde_json::Value::Object(fields)) => Ok(Self(Arc::new(fields))),
            Ok(_) => Err(pyo3::exceptions::PyValueError::new_err(
                "launch_server_info must be a JSON object",
            )),
            Err(e) => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "launch_server_info is not valid JSON: {e}"
            ))),
        }
    }
}

/// PD-disaggregation role, the values of `--disaggregation-mode`. Exposed to
/// Python as an enum (`DisaggregationMode.Null` / `.Prefill` / `.Decode`).
#[pyo3::pyclass(
    eq,
    frozen,
    from_py_object,
    module = "sglang.srt.rust_extensions._server"
)]
// Lowercase to match the values Python reports for the same field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DisaggregationMode {
    /// Unified prefill + decode.
    #[default]
    Null,
    Prefill,
    Decode,
}

/// HTTP and gRPC both terminate on the chosen scheduler. The target is
/// an optional assertion about that listener, never a second dispatch.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PdRankPolicy {
    mode: DisaggregationMode,
    listener: Option<u32>,
    require_source: bool,
}

impl PdRankPolicy {
    pub(crate) fn is_pd(&self) -> bool {
        self.mode != DisaggregationMode::Null
    }

    pub(crate) fn check_listener(&self, rank: i64) -> Result<(), String> {
        let own = self.listener.ok_or("unknown DP listener rank")?;
        if rank != i64::from(own) {
            return Err(format!(
                "routed_dp_rank {rank} does not match ingress rank {own}"
            ));
        }
        Ok(())
    }

    /// Preserve the unified frontend's wire contract. In PD mode the target
    /// slot stays nil even when the gateway supplied a matching assertion.
    pub(crate) fn scheduler_target(
        &self,
        target: Option<i64>,
        prefill: Option<i64>,
    ) -> Result<Option<i64>, String> {
        if let Some(rank) = target {
            self.check_listener(rank)?;
        }
        if prefill.is_some_and(|v| !(0..=i64::from(i32::MAX)).contains(&v)) {
            return Err("invalid prefill rank".into());
        }
        if !self.is_pd() {
            return Ok(target);
        }
        if self.require_source && self.listener.is_none() {
            return Err("unknown DP listener rank".into());
        }
        match self.mode {
            DisaggregationMode::Prefill => {
                if prefill.is_some_and(|rank| Some(rank) != self.listener.map(i64::from)) {
                    return Err("prefill rank does not match the selected P listener".into());
                }
            }
            DisaggregationMode::Decode if self.require_source && prefill.is_none() => {
                return Err("decode requires disagg_prefill_dp_rank from READY".into());
            }
            _ => {}
        }
        Ok(None)
    }
}

/// The slice of the resolved Python `ModelConfig` the rust server reads.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug)]
pub struct ModelConfig {
    /// Authoritative HF model type, used to select a native chat formatter.
    pub model_type: Option<String>,
    /// Resolved context length (`max_model_len` in `/v1/models`); the ceiling
    /// for input + `max_new_tokens`.
    pub context_len: u64,
    /// Bounds client-supplied token ids — return 400s out-of-vocab ids before
    /// they crash the scheduler's embedding lookup.
    pub vocab_size: u64,
    /// Whether the model accepts multimodal inputs. Gates the MM Encoding branch
    /// in to-scheduler; `false` silently ignores mm fields, as the Python
    /// `TokenizerManager` does with `mm_processor is None`.
    pub is_multimodal: bool,
    /// Resolved default sampling parameters, from Python's
    /// `ModelConfig.get_default_sampling_params()`. Already gated on
    /// `--sampling-defaults`: holds the model's generation_config.json values
    /// in "model" mode, and is all-`None` in "openai" mode. Consumed when a chat
    /// request omits `temperature`/`top_p` — the conversion must not skip
    /// straight to the OpenAI terminal defaults.
    pub default_sampling_params: DefaultSamplingParams,
}

#[pyo3::pymethods]
impl ModelConfig {
    #[new]
    #[pyo3(signature = (*, context_len, vocab_size, is_multimodal, default_sampling_params, model_type))]
    fn py_new(
        context_len: u64,
        vocab_size: u64,
        is_multimodal: bool,
        default_sampling_params: DefaultSamplingParams,
        model_type: Option<String>,
    ) -> Self {
        Self {
            context_len,
            vocab_size,
            is_multimodal,
            default_sampling_params,
            model_type,
        }
    }
}

impl Default for ModelConfig {
    /// Test-only: a small but complete model so the runtime boots.
    fn default() -> Self {
        Self {
            context_len: 2048,
            model_type: None,
            vocab_size: 1000,
            is_multimodal: false,
            default_sampling_params: DefaultSamplingParams::default(),
        }
    }
}

/// One `SamplingParams` field per key `get_default_sampling_params()` may emit
/// (`repetition_penalty`, `temperature`, `top_k`, `top_p`, `min_p`); `None`
/// where the generation config does not set it.
///
/// `top_k` / `min_p` / `repetition_penalty` are carried for parity with the
/// Python dict but not yet consumed: the Dynamo chat request type only carries
/// `temperature` and `top_p`, so the conversion resolves just those two.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub struct DefaultSamplingParams {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
}

#[pyo3::pymethods]
impl DefaultSamplingParams {
    #[new]
    #[pyo3(signature = (*, temperature = None, top_p = None, top_k = None, min_p = None, repetition_penalty = None))]
    fn py_new(
        temperature: Option<f64>,
        top_p: Option<f64>,
        top_k: Option<i64>,
        min_p: Option<f64>,
        repetition_penalty: Option<f64>,
    ) -> Self {
        Self {
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
        }
    }
}

/// The Rust MM pipeline handoff, built by `RustServer._build_mm_spec` from
/// the resolved `RustMmSpec` and passed to `Server.start_mm_workers`. Same
/// contract as [`ServerArgs`]: every field is a required, typed constructor
/// keyword, so a drifted Python caller fails at boot.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug)]
pub struct MmSpec {
    /// Park feature buffers in POSIX shm rather than inline. Set by the Python
    /// launcher (`RustMmProcessor._use_feature_shm`) exactly when the scheduler
    /// broadcasts across TP ranks and will unwrap `ShmPointerMMData`.
    pub feature_shm: bool,
    /// The family pipeline and its resolved processor parameters.
    pub pipeline: sglang_mm::registry::PipelineSpec,
}

#[pyo3::pymethods]
impl MmSpec {
    #[staticmethod]
    #[pyo3(signature = (*, feature_shm, image_token_id, patch_size, downsample_ratio, min_pixels, max_image_tokens, max_wh_ratio=None))]
    #[allow(clippy::too_many_arguments)]
    fn dsv41(
        feature_shm: bool,
        image_token_id: i64,
        patch_size: usize,
        downsample_ratio: usize,
        min_pixels: usize,
        max_image_tokens: usize,
        max_wh_ratio: Option<f64>,
    ) -> Self {
        Self {
            feature_shm,
            pipeline: sglang_mm::registry::PipelineSpec::Dsv41(sglang_mm::dsv41::Dsv41Spec {
                image_token_id,
                patch_size,
                downsample_ratio,
                min_pixels,
                max_image_tokens,
                max_wh_ratio,
            }),
        }
    }

    /// The parameter list is flat because every family so far shares the
    /// Qwen-VL processor geometry; a family with different knobs adds its own
    /// keywords and match arm here.
    #[new]
    #[pyo3(signature = (*,
        family,
        feature_shm,
        image_token_id,
        patch_size,
        merge_size,
        temporal_patch_size,
        min_pixels,
        max_pixels,
        image_mean,
        image_std,
        resample,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        family: MmFamily,
        feature_shm: bool,
        image_token_id: i64,
        patch_size: usize,
        merge_size: usize,
        temporal_patch_size: usize,
        min_pixels: usize,
        max_pixels: usize,
        image_mean: [f32; 3],
        image_std: [f32; 3],
        resample: MmResample,
    ) -> Self {
        use sglang_mm::registry::PipelineSpec;
        let pipeline = match family {
            MmFamily::QwenVl => PipelineSpec::QwenVl(sglang_mm::qwen_vl::QwenVlSpec {
                image_token_id,
                patch_size,
                merge_size,
                temporal_patch_size,
                min_pixels,
                max_pixels,
                image_mean,
                image_std,
                resample: resample.into(),
            }),
        };
        Self {
            feature_shm,
            pipeline,
        }
    }
}

/// Which `sglang_mm` family pipeline serves the model — one variant per
/// [`sglang_mm::registry::PipelineSpec`] arm. Exposed to Python as an enum
/// (`MmFamily.QwenVl`); `RustMmFamily.name` maps onto it at handoff.
#[pyo3::pyclass(
    eq,
    frozen,
    from_py_object,
    module = "sglang.srt.rust_extensions._server"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmFamily {
    QwenVl,
}

/// The HF image processor the Rust resize must reproduce bit-exactly (see
/// [`sglang_mm::qwen_vl::Resampler`]). Exposed to Python as an enum
/// (`MmResample.AtenU8` / `.Pil`); `RustMmFamily.image_processors` maps each
/// processor class onto it.
#[pyo3::pyclass(
    eq,
    frozen,
    from_py_object,
    module = "sglang.srt.rust_extensions._server"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmResample {
    /// `Qwen2VLImageProcessor` / `…Fast` — torchvision on a uint8 tensor.
    AtenU8,
    /// `Qwen2VLImageProcessorPil`, behind `--disable-fast-image-processor`.
    Pil,
}

impl From<MmResample> for sglang_mm::qwen_vl::Resampler {
    fn from(r: MmResample) -> Self {
        match r {
            MmResample::AtenU8 => Self::AtenU8,
            MmResample::Pil => Self::Pil,
        }
    }
}

fn join_host_port(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}") // bare IPv6 (`::`) needs brackets to bind
    } else {
        format!("{host}:{port}")
    }
}

impl ServerArgs {
    /// Fail fast at startup on values the types cannot express.
    pub fn validate(&self) -> Result<(), String> {
        // Also protect embedded callers which bypass Python launch validation.
        for key in ["api_key", "admin_api_key"] {
            if self
                .launch_server_info
                .0
                .get(key)
                .is_some_and(|value| !value.is_null() && value.as_str() != Some(""))
            {
                return Err(format!(
                    "Rust server does not support {key}: HTTP authentication is not implemented"
                ));
            }
        }
        if self.served_model_name.is_empty() {
            return Err("empty 'served_model_name' in server_args".into());
        }
        if !(1..=64).contains(&self.utility_workers) || !(1..=1024).contains(&self.utility_capacity)
        {
            return Err(
                "utility_workers must be in [1,64] and utility_capacity in [1,1024]".into(),
            );
        }
        for (name, value) in &self.health_generate_headers {
            if http::HeaderName::from_bytes(name.as_bytes()).is_err()
                || http::HeaderValue::from_str(value).is_err()
            {
                return Err(format!(
                    "invalid 'health_generate_headers' entry {name:?}: {value:?}"
                ));
            }
        }
        let workers = [
            self.tokenizer_workers(),
            self.chat_prepare_workers(),
            self.prompt_prepare_workers(),
            self.http_api_worker_num(),
            self.detokenizer_worker_num,
        ];
        if workers.contains(&0) || self.prompt_prepare_capacity() == 0 {
            return Err("Rust frontend workers and prompt capacity must be positive".into());
        }
        if self.prompt_prepare_capacity()
            > tokio::sync::Semaphore::MAX_PERMITS.min(u32::MAX as usize)
        {
            return Err("Rust prompt preparation capacity exceeds admission limit".into());
        }
        if self
            .chat_prepare_workers()
            .checked_mul(8)
            .is_none_or(|capacity| capacity > tokio::sync::Semaphore::MAX_PERMITS)
        {
            return Err("Rust chat preparation worker count exceeds admission capacity".into());
        }
        if workers
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .is_none_or(|n| n > u32::MAX as usize)
        {
            return Err("Rust frontend worker count exceeds supported capacity".into());
        }
        if let Some(grpc_port) = self.grpc_port {
            if grpc_port == 0 {
                return Err("'grpc_port' must be between 1 and 65535".into());
            }
            if grpc_port == self.port {
                return Err(format!(
                    "'grpc_port' ({grpc_port}) must differ from 'port' ({})",
                    self.port
                ));
            }
        }
        if let Some(preferred) = &self.preferred_sampling_params {
            // The wire schema is the contract: a preferred value the decoder
            // rejects would 400 every request, so reject it at boot instead.
            serde_json::from_value::<sglang_api_types::api::v1::SamplingParams>(
                preferred.0.clone(),
            )
            .map_err(|e| format!("invalid preferred_sampling_params: {e}"))?;
        }
        Ok(())
    }

    /// True on a prefill or decode node — requests need bootstrap routing.
    pub fn is_disaggregation(&self) -> bool {
        self.disaggregation_mode != DisaggregationMode::Null
    }

    /// Global DP rank of this listener, preferring the direct-rank identity.
    pub(crate) fn own_dp_rank(&self) -> Option<i64> {
        self.routing
            .as_ref()
            .map(|config| i64::from(config.identity.global_dp_rank))
            .or_else(|| self.deployment_info.dp_rank.map(i64::from))
    }

    pub(crate) fn pd_rank_policy(&self) -> PdRankPolicy {
        let info = &self.deployment_info;
        PdRankPolicy {
            mode: self.disaggregation_mode,
            listener: info.dp_rank.or_else(|| (info.dp_size <= 1).then_some(0)),
            require_source: info.optimistic_pd || self.routing.is_some(),
        }
    }

    /// HTTP v1 uses a node-local bootstrap port. Direct v2 and the
    /// collector manifest instead register on the selected P HTTP endpoint.
    pub(crate) fn check_pd_bootstrap(
        &self,
        host: Option<&str>,
        port: Option<i64>,
        room: Option<i64>,
        prefill_rank: Option<i64>,
    ) -> Result<(), String> {
        let info = &self.deployment_info;
        let strict = info.optimistic_pd && self.is_disaggregation();
        if (strict || info.require_prefill_bootstrap)
            && (host.is_none_or(|s| s.trim().is_empty())
                || room.is_none_or(|v| v < 0)
                || port.is_some_and(|v| !(1..=65535).contains(&v))
                || (strict && port.is_none()))
        {
            return Err(
                "invalid PD bootstrap metadata: expected host, nonnegative room and valid port"
                    .into(),
            );
        }
        let is_p = self.disaggregation_mode == DisaggregationMode::Prefill;
        if is_p && let Some(cfg) = &self.routing {
            // V2 registers the complete topology on each P HTTP listener.
            let address = cfg
                .identity
                .http_address
                .parse::<std::net::SocketAddr>()
                .map_err(|_| "invalid P routing address")?;
            let ip = host.and_then(|h| h.trim_matches(['[', ']']).parse::<std::net::IpAddr>().ok());
            if ip != Some(address.ip()) || port != Some(i64::from(address.port())) {
                return Err("bootstrap endpoint differs from this P listener".into());
            }
            return Ok(());
        }
        if is_p
            && self.dp_state.is_none()
            && let (Some(given), Some(actual)) = (port, info.disaggregation_bootstrap_port)
            && given != i64::from(actual)
        {
            return Err("bootstrap_port differs from P's Mooncake registry".into());
        }
        if is_p
            && self.dp_state.is_none()
            && !info.rust_server_endpoints.is_empty()
            && (strict || info.require_prefill_bootstrap)
        {
            // v1 advertises a node-local registry for the selected listener.
            // Compare IPs, including bracketed IPv6, without resolving DNS.
            let own = self.pd_rank_policy().listener;
            let address = info
                .rust_server_endpoints
                .iter()
                .find(|member| Some(member.dp_rank) == own)
                .and_then(|member| member.endpoint.strip_prefix("http://"))
                .and_then(|addr| addr.parse::<std::net::SocketAddr>().ok())
                .ok_or("missing P listener in the bootstrap directory")?;
            let host = host.unwrap_or_default();
            let ip = host
                .strip_prefix('[')
                .and_then(|h| h.strip_suffix(']'))
                .unwrap_or(host)
                .parse::<std::net::IpAddr>();
            if ip.ok() != Some(address.ip()) || address.ip().is_unspecified() {
                return Err("bootstrap_host differs from P's Mooncake registry".into());
            }
        }
        let Some(cfg) = &self.dp_state else {
            return Ok(());
        };
        let matches_registry = |member: &crate::api_server::core::dp_registry::MemberSpec| {
            let Some(addr) = member
                .bootstrap_address
                .as_deref()
                .and_then(|v| v.parse::<http::uri::Authority>().ok())
            else {
                return false;
            };
            let Some(host) = host else { return false };
            let unbracket = |h: &str| h.trim_matches(['[', ']']).parse::<std::net::IpAddr>().ok();
            let matched = match (unbracket(host), unbracket(addr.host())) {
                (Some(a), Some(b)) => a == b,
                _ => host.eq_ignore_ascii_case(addr.host()),
            };
            matched && port.is_none_or(|p| addr.port_u16().map(i64::from) == Some(p))
        };
        if is_p && !matches_registry(&cfg.member) {
            return Err("bootstrap endpoint differs from this P engine's registry".into());
        }
        if self.disaggregation_mode == DisaggregationMode::Decode
            && let Some(rank) = prefill_rank
            && !cfg.topology.members.iter().any(|m| {
                m.key.role == "prefill"
                    && i64::from(m.key.global_dp_rank) == rank
                    && matches_registry(m)
            })
        {
            return Err("READY registry and prefill rank do not identify a P member".into());
        }
        Ok(())
    }

    /// In attention DP every P listener has the full topology. For HTTP v1
    /// expose it once on each node at the configured port. If T already
    /// belongs to a local HTTP listener its registry is directly reachable.
    pub(crate) fn extra_bootstrap_port(&self) -> Option<u16> {
        let info = &self.deployment_info;
        let port = info.disaggregation_bootstrap_port.filter(|p| *p != 0)?;
        if !self.enable_pd_bootstrap() || port == self.port {
            return None;
        }
        let mut owner = 0;
        if self.routing.is_none()
            && self.dp_state.is_none()
            && !info.rust_server_endpoints.is_empty()
        {
            if info.node_listeners.iter().any(|l| l.http_port == port) {
                return None;
            }
            if let Some(first) = info.node_listeners.iter().min_by_key(|l| l.port_offset) {
                owner = first.dp_rank;
            }
        }
        (info.dp_rank.unwrap_or(0) == owner).then_some(port)
    }

    /// Prefill listeners host the registry on their HTTP API.
    pub fn enable_pd_bootstrap(&self) -> bool {
        self.disaggregation_mode == DisaggregationMode::Prefill
    }

    /// Whether the served model is multimodal, from the scheduler's config. See
    /// [`ModelConfig::is_multimodal`].
    pub fn model_is_multimodal(&self) -> bool {
        self.model_config.is_multimodal
    }

    /// Bind address `host:port`. `host` is expected to be an IP — the result is
    /// parsed as a `SocketAddr`, so a bare IPv6 host gets bracketed.
    pub fn bind(&self) -> String {
        join_host_port(&self.host, self.port)
    }

    /// Whether the HTTP access log is emitted, mirroring the Python server:
    /// uvicorn runs at `log_level_http or log_level` and prints access lines
    /// only at info/debug. `--log-level-http warning` turns them off.
    pub fn http_access_log_enabled(&self) -> bool {
        let level = self
            .log_level_http
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.log_level);
        matches!(
            level.to_ascii_lowercase().as_str(),
            "trace" | "debug" | "info"
        )
    }

    /// Preserve the legacy HTTP runtime size when only CPU pools are overridden.
    pub fn http_api_worker_num(&self) -> usize {
        self.rust_http_workers.unwrap_or_else(|| {
            4.max(self.tokenizer_worker_num)
                .max(self.detokenizer_worker_num)
        })
    }

    pub fn prompt_prepare_workers(&self) -> usize {
        self.rust_prompt_prepare_workers.unwrap_or(1)
    }

    pub fn prompt_prepare_capacity(&self) -> usize {
        self.rust_prompt_prepare_capacity
            .unwrap_or_else(|| 4.max(self.prompt_prepare_workers()))
    }

    pub fn chat_prepare_workers(&self) -> usize {
        self.rust_chat_prepare_workers
            .unwrap_or(self.tokenizer_worker_num)
    }

    pub fn tokenizer_workers(&self) -> usize {
        self.rust_tokenizer_workers
            .unwrap_or(self.tokenizer_worker_num)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_pools_fall_back_separately_and_reject_invalid_capacity() {
        let mut args = ServerArgs {
            served_model_name: "test".into(),
            tokenizer_worker_num: 3,
            ..Default::default()
        };
        assert_eq!(
            (args.chat_prepare_workers(), args.tokenizer_workers()),
            (3, 3)
        );
        args.rust_chat_prepare_workers = Some(2);
        assert_eq!(
            (args.chat_prepare_workers(), args.tokenizer_workers()),
            (2, 3)
        );
        args.rust_tokenizer_workers = Some(6);
        assert_eq!(
            (args.chat_prepare_workers(), args.tokenizer_workers()),
            (2, 6)
        );
        assert_eq!(args.http_api_worker_num(), 4);
        assert_eq!(
            (
                args.prompt_prepare_workers(),
                args.prompt_prepare_capacity()
            ),
            (1, 4)
        );
        args.rust_http_workers = Some(3);
        args.rust_prompt_prepare_workers = Some(8);
        assert_eq!(args.prompt_prepare_capacity(), 8);
        args.rust_prompt_prepare_capacity = Some(64);
        assert_eq!(args.http_api_worker_num(), 3);
        assert_eq!(
            (
                args.prompt_prepare_workers(),
                args.prompt_prepare_capacity()
            ),
            (8, 64)
        );
        assert!(args.validate().is_ok());
        args.rust_tokenizer_workers = Some(0);
        assert!(args.validate().unwrap_err().contains("positive"));
        args.rust_tokenizer_workers = Some(1);
        args.rust_chat_prepare_workers = Some(0);
        assert!(args.validate().unwrap_err().contains("positive"));
        args.rust_chat_prepare_workers = Some(usize::MAX);
        assert!(args.validate().unwrap_err().contains("capacity"));
    }

    #[test]
    fn prompt_and_http_limits_reject_invalid_values_before_startup() {
        for (http, prompt, capacity) in [
            (0, 1, 4),
            (4, 0, 4),
            (4, 1, 0),
            (usize::MAX, 1, 4),
            (4, usize::MAX, 4),
            (4, 1, usize::MAX),
        ] {
            let args = ServerArgs {
                served_model_name: "test".into(),
                rust_http_workers: Some(http),
                rust_prompt_prepare_workers: Some(prompt),
                rust_prompt_prepare_capacity: Some(capacity),
                ..Default::default()
            };
            assert!(
                args.validate().is_err(),
                "accepted {http}, {prompt}, {capacity}"
            );
        }
    }

    #[test]
    fn bind_brackets_bare_ipv6() {
        let sa = ServerArgs {
            host: "::".into(),
            port: 30001,
            ..Default::default()
        };
        assert_eq!(sa.bind(), "[::]:30001");
        assert_eq!(ServerArgs::default().bind(), "127.0.0.1:30000");
    }

    #[test]
    fn disaggregation_mode_wire_values_match_python() {
        let json = |m| serde_json::to_string(&m).unwrap();
        assert_eq!(json(DisaggregationMode::Null), "\"null\"");
        assert_eq!(json(DisaggregationMode::Prefill), "\"prefill\"");
        assert_eq!(json(DisaggregationMode::Decode), "\"decode\"");
    }

    #[test]
    fn pd_role_derivations() {
        let prefill = ServerArgs {
            disaggregation_mode: DisaggregationMode::Prefill,
            ..Default::default()
        };
        assert!(prefill.is_disaggregation());
        assert!(prefill.enable_pd_bootstrap());
        let decode = ServerArgs {
            disaggregation_mode: DisaggregationMode::Decode,
            ..Default::default()
        };
        assert!(decode.is_disaggregation());
        assert!(!decode.enable_pd_bootstrap());
        assert!(!ServerArgs::default().is_disaggregation());
    }

    #[test]
    fn http_v1_checks_bootstrap_host_against_the_selected_p_rank() {
        let mut args = ServerArgs {
            disaggregation_mode: DisaggregationMode::Prefill,
            ..Default::default()
        };
        args.deployment_info.optimistic_pd = true;
        args.deployment_info.dp_rank = Some(2);
        args.deployment_info.disaggregation_bootstrap_port = Some(19098);
        args.deployment_info.rust_server_endpoints = vec![
            RustServerEndpoint {
                dp_rank: 0,
                endpoint: "http://10.0.0.1:30000".into(),
            },
            RustServerEndpoint {
                dp_rank: 2,
                endpoint: "http://[2001:db8::2]:30000".into(),
            },
        ];
        let check = |host, port| args.check_pd_bootstrap(Some(host), Some(port), Some(0), None);
        assert!(check("[2001:db8::2]", 19098).is_ok());
        assert!(check("2001:db8:0::2", 19098).is_ok());
        assert!(check("10.0.0.1", 19098).is_err());
        assert!(check("2001:db8::2", 30000).is_err());
        args.deployment_info.dp_rank = Some(0);
        assert!(
            args.check_pd_bootstrap(Some("10.0.0.1"), Some(19098), Some(0), None)
                .is_ok()
        );
        args.disaggregation_mode = DisaggregationMode::Decode;
        assert!(
            args.check_pd_bootstrap(Some("10.0.0.8"), Some(8998), Some(0), Some(2))
                .is_ok()
        );
    }

    #[test]
    fn http_v1_binds_one_registry_per_node_and_reuses_http_ports() {
        let mut args = ServerArgs {
            disaggregation_mode: DisaggregationMode::Prefill,
            port: 30000,
            ..Default::default()
        };
        args.deployment_info.disaggregation_bootstrap_port = Some(19098);
        args.deployment_info
            .rust_server_endpoints
            .push(Default::default());
        args.deployment_info.node_listeners = (0..4)
            .rev()
            .map(|offset| NodeRustListener {
                dp_rank: 4 + u32::from(offset),
                http_port: 30000 + offset,
                port_offset: offset,
                grpc_port: None,
            })
            .collect();
        args.deployment_info.dp_rank = Some(4);
        assert_eq!(args.extra_bootstrap_port(), Some(19098));
        args.deployment_info.dp_rank = Some(5);
        assert_eq!(args.extra_bootstrap_port(), None);
        args.deployment_info.dp_rank = Some(4);
        args.deployment_info.disaggregation_bootstrap_port = Some(30002);
        assert_eq!(args.extra_bootstrap_port(), None);
        args.disaggregation_mode = DisaggregationMode::Decode;
        args.deployment_info.disaggregation_bootstrap_port = Some(19098);
        assert_eq!(args.extra_bootstrap_port(), None);
    }

    #[test]
    fn direct_pd_drops_targets_and_preserves_independent_prefill_selection() {
        let mut args = ServerArgs {
            disaggregation_mode: DisaggregationMode::Prefill,
            ..Default::default()
        };
        args.deployment_info.dp_rank = Some(3);
        let p = args.pd_rank_policy();
        assert_eq!(p.scheduler_target(None, None), Ok(None));
        assert_eq!(p.scheduler_target(Some(3), Some(3)), Ok(None));
        assert!(p.scheduler_target(None, Some(0)).is_err());
        assert!(p.scheduler_target(Some(0), Some(3)).is_err());

        args.disaggregation_mode = DisaggregationMode::Decode;
        args.deployment_info.dp_rank = Some(5);
        let d = args.pd_rank_policy();
        assert_eq!(d.scheduler_target(Some(5), Some(3)), Ok(None));
        assert!(d.scheduler_target(Some(5), Some(-1)).is_err());
        // The legacy, non-optimistic D still permits native rank discovery.
        assert_eq!(d.scheduler_target(None, None), Ok(None));

        args.disaggregation_mode = DisaggregationMode::Null;
        let unified = args.pd_rank_policy();
        assert_eq!(unified.scheduler_target(None, None), Ok(None));
        assert_eq!(unified.scheduler_target(Some(5), None), Ok(Some(5)));
    }

    #[test]
    fn v2_requires_the_source_only_on_decode() {
        let mut args = ServerArgs {
            disaggregation_mode: DisaggregationMode::Decode,
            routing: Some(crate::utils::load_stream::tests::config(
                "127.0.0.1:30000".parse().unwrap(),
                "127.0.0.1:31000".parse().unwrap(),
            )),
            ..Default::default()
        };
        args.deployment_info.dp_rank = Some(0);
        let d = args.pd_rank_policy();
        for target in [None, Some(0)] {
            assert_eq!(d.scheduler_target(target, Some(3)), Ok(None));
            assert!(d.scheduler_target(target, None).is_err());
            assert!(d.scheduler_target(target, Some(-1)).is_err());
        }
        assert!(d.scheduler_target(Some(1), Some(3)).is_err());

        args.disaggregation_mode = DisaggregationMode::Prefill;
        args.routing.as_mut().unwrap().identity.role = "prefill".into();
        let p = args.pd_rank_policy();
        assert_eq!(p.scheduler_target(None, None), Ok(None));
        assert_eq!(p.scheduler_target(Some(0), Some(0)), Ok(None));
        assert!(p.scheduler_target(None, Some(3)).is_err());
    }

    #[test]
    fn optimistic_admission_checks_both_ranks_and_the_collector_registry() {
        let mut cfg = crate::api_server::core::dp_registry::tests::config();
        cfg.member.http_address = "10.1.1.1:30003".into();
        cfg.member.bootstrap_address = Some(cfg.member.http_address.clone());
        cfg.topology.members[0] = cfg.member.clone();
        let mut args = ServerArgs {
            disaggregation_mode: DisaggregationMode::Prefill,
            dp_state: Some(cfg),
            ..Default::default()
        };
        args.deployment_info.optimistic_pd = true;
        args.deployment_info.disaggregation_bootstrap_port = Some(8998);
        args.deployment_info.dp_rank = Some(3);
        let room = Some(1834135000467572237);
        let host = Some("10.1.1.1");
        let p = args.pd_rank_policy();
        assert_eq!(p.scheduler_target(Some(3), None), Ok(None));
        assert_eq!(p.scheduler_target(None, None), Ok(None));
        assert!(
            args.check_pd_bootstrap(host, Some(30003), room, None)
                .is_ok()
        );
        assert!(
            args.check_pd_bootstrap(host, Some(8999), room, None)
                .is_err()
        );
        assert!(
            args.check_pd_bootstrap(Some("10.1.1.2"), Some(30003), room, None)
                .is_err()
        );
        args.disaggregation_mode = DisaggregationMode::Decode;
        args.deployment_info.dp_size = 2;
        args.deployment_info.dp_rank = None;
        let unknown = args.pd_rank_policy();
        assert!(unknown.scheduler_target(None, Some(3)).is_err());
        assert!(unknown.scheduler_target(Some(0), Some(3)).is_err());
        args.deployment_info.dp_rank = Some(1);
        let d = args.pd_rank_policy();
        for target in [None, Some(1)] {
            assert_eq!(d.scheduler_target(target, Some(3)), Ok(None));
            assert_eq!(d.scheduler_target(target, Some(0)), Ok(None));
            assert!(d.scheduler_target(target, None).is_err());
        }
        assert!(d.scheduler_target(Some(3), Some(3)).is_err());
        assert!(
            args.check_pd_bootstrap(host, Some(30003), room, Some(3))
                .is_ok()
        );
        assert!(args.check_pd_bootstrap(host, None, room, Some(3)).is_err());
        assert!(
            args.check_pd_bootstrap(host, Some(30003), room, Some(1))
                .is_err()
        );
        assert!(
            args.check_pd_bootstrap(Some("10.1.1.2"), Some(30003), room, Some(3))
                .is_err()
        );
    }

    #[test]
    fn validate_requires_served_model_name_and_valid_health_headers() {
        assert!(ServerArgs::default().validate().is_err());
        let sa = ServerArgs {
            served_model_name: "m".into(),
            ..Default::default()
        };
        assert!(sa.validate().is_ok());
        let bad = ServerArgs {
            health_generate_headers: [("bad header".into(), "v".into())].into(),
            ..sa
        };
        assert!(
            bad.validate()
                .unwrap_err()
                .contains("health_generate_headers")
        );
    }

    #[test]
    fn rejects_unenforced_auth_in_embedded_launches() {
        for key in ["api_key", "admin_api_key"] {
            for value in [serde_json::json!("secret"), serde_json::json!(["secret"])] {
                let args = ServerArgs {
                    launch_server_info: LaunchServerInfo(Arc::new(
                        [(key.to_owned(), value)].into_iter().collect(),
                    )),
                    ..Default::default()
                };
                let error = args.validate().unwrap_err();
                assert!(error.contains(key));
                assert!(!error.contains("secret"));
            }
        }
    }

    #[test]
    fn grpc_is_disabled_by_default_and_rejects_invalid_ports() {
        assert!(ServerArgs::default().grpc_port.is_none());
        assert!(RustServerServerArgs::default().grpc_addr.is_none());

        let base = ServerArgs {
            served_model_name: "m".into(),
            ..Default::default()
        };
        assert!(base.validate().is_ok());
        assert!(
            ServerArgs {
                grpc_port: Some(0),
                ..base.clone()
            }
            .validate()
            .unwrap_err()
            .contains("between 1 and 65535")
        );
        assert!(
            ServerArgs {
                grpc_port: Some(base.port),
                ..base
            }
            .validate()
            .unwrap_err()
            .contains("must differ")
        );
    }

    /// `--log-level-http` overrides `--log-level` for the access log; unset or
    /// empty falls through.
    #[test]
    fn access_log_follows_http_level_then_global() {
        let mut sa = ServerArgs::default();
        assert!(sa.http_access_log_enabled());
        sa.log_level_http = Some("warning".into());
        assert!(!sa.http_access_log_enabled());
        sa.log_level_http = Some(String::new());
        sa.log_level = "error".into();
        assert!(!sa.http_access_log_enabled());
    }
}
