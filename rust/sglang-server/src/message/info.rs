//! Public model and server metadata: the typed results of `/get_model_info`
//! and `/server_info` on every transport.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::config::{DeploymentInfo, DisaggregationMode, PreferredSamplingParams, ServerArgs};

/// Versioned ingress capabilities, independent of whether this listener is the collector.
#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct RoutingCapabilities {
    pub(crate) schema_version: u32,
    pub(crate) direct_rank_http: bool,
    pub(crate) dp_state_schema_versions: Vec<u32>,
    pub(crate) instance_fencing: bool,
    pub(crate) load_monitor_versions: Vec<u32>,
    pub(crate) routing_mode: &'static str,
    /// Complete per-rank startup identities in /server_info.dp_listeners.
    pub(crate) rank_directory_version: u32,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct ListenerIdentity {
    pub(crate) group_id: String,
    pub(crate) engine_id: String,
    pub(crate) role: String,
    pub(crate) global_dp_rank: u32,
    pub(crate) source_instance_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) engine_generation: Option<String>,
}

impl From<&crate::utils::load_stream::RoutingIdentity> for ListenerIdentity {
    fn from(identity: &crate::utils::load_stream::RoutingIdentity) -> Self {
        Self {
            group_id: identity.group_id.clone(),
            engine_id: identity.engine_id.clone(),
            role: identity.role.clone(),
            global_dp_rank: identity.global_dp_rank,
            source_instance_id: identity.source_instance_id.clone(),
            engine_generation: Some(identity.engine_generation.clone()),
        }
    }
}

/// The metrics endpoint is node-wide; the inference address may belong to another rank.
#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct ObservabilityInfo {
    pub(crate) metrics_enabled: bool,
    pub(crate) metrics_address: Option<String>,
    pub(crate) metrics_port: Option<u16>,
    pub(crate) metrics_path: &'static str,
    pub(crate) metrics_scope: &'static str,
    pub(crate) rust_http_metrics_scope: &'static str,
}

impl ObservabilityInfo {
    pub(crate) fn from_args(args: &ServerArgs) -> Self {
        // Launch fields retain the node's base port after the bound listener
        // receives its local DP offset. Never subtract the global DP rank.
        let port = args
            .metrics_base_port
            .or_else(|| {
                args.launch_server_info
                    .0
                    .get("port")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|port| u16::try_from(port).ok())
            })
            .unwrap_or(args.port);
        let host = args
            .routing
            .as_ref()
            .map(|c| c.identity.http_address.clone())
            .or_else(|| {
                args.dp_state
                    .as_ref()
                    .map(|config| config.member.http_address.clone())
            })
            .and_then(|address| {
                reqwest::Url::parse(&format!("http://{address}"))
                    .ok()
                    .and_then(|url| url.host_str().map(str::to_owned))
            })
            .unwrap_or_else(|| args.host.clone());
        let host = host.trim_matches(['[', ']']);
        let reachable = !matches!(host, "" | "0.0.0.0" | "::");
        let enabled = args.metrics.is_some();
        Self {
            metrics_enabled: enabled,
            metrics_address: (enabled && reachable).then(|| {
                if host.contains(':') {
                    format!("[{host}]:{port}")
                } else {
                    format!("{host}:{port}")
                }
            }),
            metrics_port: enabled.then_some(port),
            metrics_path: "/metrics",
            metrics_scope: "node",
            rust_http_metrics_scope: if args.routing.is_some() {
                "node"
            } else {
                "listener"
            },
        }
    }
}

/// Static model metadata shared by every public transport.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct ModelInfo {
    pub(crate) model_path: String,
    pub(crate) served_model_name: String,
    pub(crate) tokenizer_path: String,
    pub(crate) is_generation: bool,
    pub(crate) preferred_sampling_params: Option<PreferredSamplingParams>,
    pub(crate) weight_version: Option<String>,
    pub(crate) load_format: Option<String>,
    pub(crate) reasoning_parser: Option<String>,
    pub(crate) tool_call_parser: Option<String>,
    pub(crate) disaggregation_mode: DisaggregationMode,
}

/// Public server metadata plus scheduler-owned runtime metrics.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct ServerInfo {
    /// Python's launch-time `/server_info` fields, which the HTTP response
    /// carries beneath the fields below.
    #[serde(skip)]
    pub(crate) launch_fields: Arc<serde_json::Map<String, serde_json::Value>>,
    pub(crate) model_path: String,
    pub(crate) served_model_name: String,
    pub(crate) tokenizer_path: String,
    pub(crate) max_context_length: u64,
    /// Effective context, rather than a possibly-null launch override.
    pub(crate) context_length: u64,
    pub(crate) max_total_num_tokens: u64,
    pub(crate) version: String,
    pub(crate) frontend: &'static str,
    /// The server's startup phase durations in seconds, Python's
    /// `TokenizerManager.startup_time` shape.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) startup_time: Option<serde_json::Value>,
    pub(crate) internal_states: Vec<InternalState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) runtime_state_cache: Option<serde_json::Value>,
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) incremental_streaming_output: bool,
    pub(crate) disaggregation_mode: DisaggregationMode,
    pub(crate) deployment_info: DeploymentInfo,
    pub(crate) server_info_scope: &'static str,
    pub(crate) routing_capabilities: RoutingCapabilities,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) listener_identity: Option<ListenerIdentity>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) dp_listeners: Vec<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) load_monitor: Option<serde_json::Value>,
    pub(crate) observability: ObservabilityInfo,
}

impl ServerInfo {
    /// The HTTP body: the launch-time fields, with every field of this struct
    /// over them.
    pub(crate) fn to_json(&self) -> serde_json::Result<serde_json::Value> {
        let mut body = (*self.launch_fields).clone();
        if let serde_json::Value::Object(fields) = serde_json::to_value(self)? {
            body.extend(fields);
        }
        // Discovery needs a boolean capability, not the launch mode ("start"/"end").
        if self.deployment_info.optimistic_pd {
            body.insert("optimistic_pd".into(), true.into());
        } else {
            body.shift_remove("optimistic_pd");
        }
        Ok(serde_json::Value::Object(body))
    }
}

/// Scheduler-owned runtime metrics used by the public server-info operation.
///
/// Deserializing into this allowlisted shape is intentional: the scheduler's
/// raw state also contains its full launch arguments, including credentials.
/// Unknown fields are discarded before any transport receives the result.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default)]
pub(crate) struct InternalState {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) world_size: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) disaggregation_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) decode_cuda_graph_bs: Option<Vec<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) decode_cuda_graph_memory_gb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) is_scaling_elastic_ep: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) effective_ep_size: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) pending_ep_size: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) scale_phase: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) elastic_ep_last_error: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) last_gen_throughput: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) memory_usage: Option<MemoryUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) effective_max_running_requests_per_dp: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) avg_spec_accept_length: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) step_time_dict: Option<BTreeMap<u64, Vec<f64>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) rust_mm_transport: Option<BTreeMap<String, u64>>,
    /// The embedded server's own startup timings, which `/server_info`
    /// reports at the top level as `startup_time`.
    #[serde(skip_serializing)]
    pub(crate) rust_server_startup_time: Option<serde_json::Value>,
}

/// Public subset of scheduler memory metrics.
///
/// This nested allowlist is intentional: adding a scheduler field does not
/// silently add different public data to HTTP before the gRPC contract can add
/// the same field. New metrics should be promoted here deliberately.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default)]
pub(crate) struct MemoryUsage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) weight: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) kvcache: Option<MemoryMeasurement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) startup_available: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) token_capacity: Option<u64>,
    pub(crate) token_capacity_swa: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) graph: Option<BTreeMap<String, f64>>,
}

/// The scheduler's KV-cache measurement can be a native float or a NumPy
/// scalar stringified by the MessagePack bridge. Preserve that representation
/// so extracting the typed contract does not change public responses.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged)]
pub(crate) enum MemoryMeasurement {
    Number(f64),
    String(String),
}
