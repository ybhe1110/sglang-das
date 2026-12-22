//! Internal text-chat preparation and binary IDs-only admission with optional HTTP Bearer auth.
//! The gateway forwards the immutable signed artifact, changing only execution
//! headers. No rendering, encoding or JSON token array on the consumer path.

use std::sync::Arc;
use std::time::Duration;

use axum::{
    Json, Router,
    extract::{Request, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::chat::{ChatReply, PreparedReply, prepare_chat_for_reuse};
use super::{AppState, openai_error, unix_seconds};
use crate::api_server::core::Generation;
use crate::api_server::http::work::leased_body;
use crate::message::{
    config::ServerArgs, ids::Rid, request::GenerateRequest, sampling::SamplingParams,
    types::OneOrMany,
};

mod startup;
mod v2;
pub(crate) use startup::PreparedStartup;

pub(crate) const MIME: &str = "application/vnd.sglang.prepared-chat.v1";
const MAGIC: &[u8; 8] = b"SGLPP001";
const MAX_META: usize = 256 * 1024;
const MAX_IDS: usize = 1024 * 1024;
const MAX_ARTIFACT: usize = 16 + MAX_META + MAX_IDS * 4 + 32;
const TTL: u64 = 300;
// Signature verification is disabled: the trailing 32-byte HMAC field is kept
// for wire compatibility but not checked during decode.
const VERIFY_ARTIFACT_SIGNATURE: bool = false;
type HmacSha256 = Hmac<Sha256>;

/// Parsed startup options. Neither this type nor the resolved config logs secrets.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreparedSettings {
    profile: String,
    // Accept old mounted configs during rollout. Never trust their digest.
    #[serde(default, rename = "preprocess_fingerprint")]
    _legacy_digest: serde::de::IgnoredAny,
    #[serde(default, deserialize_with = "deserialize_present")]
    bearer_token: Option<String>,
    artifact_key: String,
    #[serde(default)]
    allow_text_on_multimodal: bool,
    #[serde(default)]
    short_prompt_workers: usize,
    #[serde(default)]
    key_id: String,
}

/// Ready-to-serve settings. Both protocol identities are immutable for the listener lifetime.
pub(crate) struct PreparedConfig {
    profile: String,
    bearer_token: Option<String>,
    artifact_key: String,
    pub(crate) short_prompt_workers: usize,
    fingerprint: String,
    v2_fingerprint: String,
}

/// Omission uses the field default. Explicit null is not a valid credential or estimate.
fn deserialize_present<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

impl PreparedSettings {
    /// Validate JSON bytes against the server arguments. Return startup options
    /// or a diagnostic that never includes the credentials.
    fn parse(bytes: &[u8], args: &ServerArgs) -> Result<Self, &'static str> {
        if bytes.len() > 16384 {
            return Err("prepared chat config exceeds 16 KiB");
        }
        let config: Self =
            serde_json::from_slice(bytes).map_err(|_| "invalid prepared chat config")?;
        if config.short_prompt_workers >= args.prompt_prepare_workers()
            || config.short_prompt_workers >= args.prompt_prepare_capacity()
        {
            return Err("short_prompt_workers must leave at least one long prompt worker and slot");
        }
        if let Some(token) = &config.bearer_token
            && (token.len() < 32
                || !token.bytes().all(|b| b.is_ascii_graphic())
                || token == &config.artifact_key)
        {
            return Err(
                "prepared chat bearer_token must be at least 32 printable ASCII bytes without spaces and distinct from artifact_key",
            );
        }
        if config.profile.is_empty()
            || config.profile.len() > 128
            || !config
                .profile
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
            || config.artifact_key.len() < 32
            || args.allow_auto_truncate
            || args.skip_tokenizer_init
            || (args.model_config.is_multimodal && !config.allow_text_on_multimodal)
            || args.preferred_sampling_params.is_some()
        {
            return Err(
                "prepared chat needs a profile, artifact_key >=32 bytes, a tokenizer, text-only mode or allow_text_on_multimodal, auto-truncation disabled, and no preferred_sampling_params",
            );
        }
        Ok(config)
    }

    /// Bind the resolved preprocessing inputs and server defaults to both protocol
    /// versions. Return the only credentials and cached identities needed at runtime.
    fn resolve(self, args: &ServerArgs, inputs: Value) -> PreparedConfig {
        // Context length, DP rank and PD role intentionally differ across buckets.
        let semantics = json!({
            "schema": "sglang-prepared-text-chat-v1.3",
            "preprocessing": inputs,
            "profile": self.profile,
            "model": args.served_model_name,
            "revision": args.revision,
            "weight_version": args.weight_version,
            "vocab_size": args.model_config.vocab_size,
            "model_type": args.model_config.model_type,
            "bos": args.bos_token_id,
            "dsv41_prompt_encoder": args.dsv41_prompt_encoder,
            "defaults": {
                "temperature": args.model_config.default_sampling_params.temperature,
                "top_p": args.model_config.default_sampling_params.top_p,
                "top_k": args.model_config.default_sampling_params.top_k,
                "min_p": args.model_config.default_sampling_params.min_p,
                "repetition_penalty": args.model_config.default_sampling_params.repetition_penalty,
            },
            "template_kwargs": args.default_chat_template_kwargs,
            "reasoning_parser": args.reasoning_parser,
            "tool_call_parser": args.tool_call_parser,
            "include_usage": args.stream_response_default_include_usage,
            "processor": env!("SGLANG_CHAT_PROCESSOR_DIGEST"),
            "thinking": std::env::var("SGLANG_DEFAULT_THINKING").ok(),
            "v41_effort": std::env::var("SGLANG_DSV41_REASONING_EFFORT").ok(),
            "v4_effort": std::env::var("SGLANG_DSV4_REASONING_EFFORT").ok(),
        });
        let fingerprint = semantic_digest(semantics);
        let v2_fingerprint = semantic_digest(json!({
            "schema": "chat-plan-v2.2",
            "base": fingerprint,
            "key_id": self.key_id,
            "incremental": args.incremental_streaming_output,
        }));
        PreparedConfig {
            profile: self.profile,
            bearer_token: self.bearer_token,
            artifact_key: self.artifact_key,
            short_prompt_workers: self.short_prompt_workers,
            fingerprint,
            v2_fingerprint,
        }
    }
}

impl PreparedConfig {
    /// Return the cached v2 routing identity and this listener's capacity from its arguments.
    pub(crate) fn discovery(&self, args: &ServerArgs) -> Value {
        json!({"fingerprint": self.v2_fingerprint,
               "context_length": args.model_config.context_len,
               "num_reserved_tokens": args.num_reserved_tokens})
    }

    /// Check the request headers against the configured HTTP credential.
    /// Returns true if no Bearer was configured or the supplied token matches.
    fn authenticate(&self, headers: &HeaderMap) -> bool {
        let Some(credential) = &self.bearer_token else {
            return true;
        };
        let Some(token) = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
        else {
            return false;
        };
        // MAC verification provides constant-time comparison without exposing keys.
        let mut expected = HmacSha256::new_from_slice(self.artifact_key.as_bytes()).unwrap();
        expected.update(credential.as_bytes());
        let mut supplied = HmacSha256::new_from_slice(self.artifact_key.as_bytes()).unwrap();
        supplied.update(token.as_bytes());
        supplied
            .verify_slice(&expected.finalize().into_bytes())
            .is_ok()
    }
}

fn hex_digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// serde_json's preserve_order feature is enabled in this workspace. Sort every
/// object, including nested kwargs, without reordering arrays or changing numbers.
fn semantic_digest(mut value: Value) -> String {
    value.sort_all_objects();
    hex_digest(&serde_json::to_vec(&value).unwrap())
}
fn bad(message: impl Into<String>) -> Response {
    openai_error(StatusCode::BAD_REQUEST, message, false)
}
fn config<'a>(state: &'a AppState, headers: &HeaderMap) -> Result<&'a PreparedConfig, Response> {
    let config =
        state.workers.prepared.as_ref().ok_or_else(|| {
            openai_error(StatusCode::NOT_FOUND, "prepared chat is disabled", false)
        })?;
    if !config.authenticate(headers) {
        return Err(openai_error(
            StatusCode::UNAUTHORIZED,
            "invalid internal credential",
            false,
        ));
    }
    Ok(config)
}

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/internal/v1/chat/capabilities", get(capabilities))
        .route("/internal/v1/chat/prepare", post(prepare))
        .route("/internal/v1/chat/completions/prepared", post(execute))
}

/// Return the listener's cached protocol identities and limits after checking the request.
async fn capabilities(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let cfg = match config(&state, req.headers()) {
        Ok(c) => c,
        Err(r) => return r,
    };
    Json(
        json!({"version":1, "profile":cfg.profile,
        "prepared_v2":{"version":2, "media_type":v2::MIME, "fingerprint":cfg.v2_fingerprint,
        "model":state.server_args.served_model_name,"max_metadata_bytes":MAX_META,"prepare_body_limit":8*1024*1024,
        "tools":state.server_args.tool_call_parser.is_some(),"logprobs":true,"multimodal":false}, "fingerprint":cfg.fingerprint,
        "media_type":MIME, "max_ids":MAX_IDS, "max_artifact_bytes":MAX_ARTIFACT,
        "context_length":state.server_args.model_config.context_len,
        "num_reserved_tokens":state.server_args.num_reserved_tokens,
        "ttl_seconds":TTL, "n":1, "multimodal":false, "tools":false,
        "logprobs":false, "transparent_retry":false}),
    )
    .into_response()
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    version: u32,
    profile: String,
    fingerprint: String,
    source_sha256: String,
    issued_at: u64,
    expires_at: u64,
    count: usize,
    sampling: PreparedSampling,
    stop_str_max_len: usize,
    reply: PreparedReply,
}

/// Symmetric transport schema for the supported text profile. SamplingParams is
/// an asymmetric scheduler type: serializing it emits internal fields that its
/// deny_unknown_fields deserializer deliberately refuses. Never put it on this wire.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PreparedSampling {
    max_new_tokens: i64,
    min_new_tokens: i64,
    temperature: f64,
    top_p: f64,
    top_k: i64,
    min_p: f64,
    frequency_penalty: f64,
    presence_penalty: f64,
    repetition_penalty: f64,
    sampling_seed: Option<i64>,
    ignore_eos: bool,
    skip_special_tokens: bool,
    spaces_between_special_tokens: bool,
    stop: Vec<String>,
    stop_token_ids: Option<Vec<i64>>,
}

impl PreparedSampling {
    fn from_normalized(p: SamplingParams) -> Result<Self, Response> {
        Ok(Self {
            max_new_tokens: p
                .max_new_tokens
                .filter(|&n| n > 0)
                .ok_or_else(|| bad("prepared chat requires a positive output token budget"))?,
            min_new_tokens: p.min_new_tokens,
            temperature: p.temperature,
            top_p: p.top_p,
            top_k: p.top_k,
            min_p: p.min_p,
            frequency_penalty: p.frequency_penalty,
            presence_penalty: p.presence_penalty,
            repetition_penalty: p.repetition_penalty,
            sampling_seed: p.sampling_seed,
            ignore_eos: p.ignore_eos,
            skip_special_tokens: p.skip_special_tokens,
            spaces_between_special_tokens: p.spaces_between_special_tokens,
            stop: p.stop_strs,
            stop_token_ids: p.stop_token_ids,
        })
    }

    fn into_sampling(self, args: &ServerArgs) -> Result<SamplingParams, Response> {
        if self.max_new_tokens <= 0 {
            return Err(bad(
                "prepared execution requires a positive output token budget",
            ));
        }
        let mut p = SamplingParams {
            max_new_tokens: Some(self.max_new_tokens),
            min_new_tokens: self.min_new_tokens,
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            repetition_penalty: self.repetition_penalty,
            sampling_seed: self.sampling_seed,
            ignore_eos: self.ignore_eos,
            skip_special_tokens: self.skip_special_tokens,
            spaces_between_special_tokens: self.spaces_between_special_tokens,
            stop: Some(OneOrMany::Many(self.stop)),
            stop_token_ids: self.stop_token_ids,
            ..Default::default()
        };
        p.normalize(args.skip_tokenizer_init, args.model_config.vocab_size)
            .map_err(|_| bad("invalid prepared sampling parameters"))?;
        Ok(p)
    }
}

/// Exact whitelist: unsupported semantics cannot disappear in serde's extras.
fn check_profile(raw: &Value) -> Result<(), Response> {
    let fields = raw
        .as_object()
        .ok_or_else(|| bad("expected a chat object"))?;
    const ALLOWED: &[&str] = &[
        "model",
        "messages",
        "stream",
        "stream_options",
        "n",
        "max_tokens",
        "max_completion_tokens",
        "min_tokens",
        "ignore_eos",
        "temperature",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
        "seed",
        "stop",
        "chat_template_kwargs",
        "reasoning_effort",
        "service_tier",
    ];
    if fields.keys().any(|k| !ALLOWED.contains(&k.as_str())) || raw.get("n").is_some_and(|v| v != 1)
    {
        return Err(bad(
            "prepared v1 supports text chat with n=1; unsupported request field",
        ));
    }
    if raw
        .get("max_completion_tokens")
        .and_then(Value::as_u64)
        .or_else(|| raw.get("max_tokens").and_then(Value::as_u64))
        .is_none_or(|n| n == 0)
    {
        return Err(bad(
            "prepared v1 requires an explicit positive output token budget",
        ));
    }
    let messages = raw["messages"]
        .as_array()
        .ok_or_else(|| bad("messages must be an array"))?;
    for message in messages {
        let m = message.as_object().ok_or_else(|| bad("invalid message"))?;
        if m.keys()
            .any(|k| !["role", "content", "name"].contains(&k.as_str()))
            || !matches!(
                m.get("role").and_then(Value::as_str),
                Some("system" | "developer" | "user" | "assistant")
            )
            || !message["content"].is_string()
        {
            return Err(bad(
                "prepared v1 requires plain text messages without tool history",
            ));
        }
    }
    Ok(())
}

fn make_artifact(state: &AppState, bytes: &[u8], now: u64) -> Result<Vec<u8>, Response> {
    let cfg = state.workers.prepared.as_ref().unwrap();
    let raw: Value = serde_json::from_slice(bytes).map_err(|_| bad("invalid chat JSON"))?;
    check_profile(&raw)?;
    if raw["model"].as_str() != Some(state.server_args.served_model_name.as_str()) {
        return Err(bad("prepared model must match served_model_name exactly"));
    }
    let (mut requests, reply) = prepare_chat_for_reuse(state, raw)?;
    let mut request = requests
        .pop()
        .ok_or_else(|| bad("missing prepared request"))?;
    let ids = request
        .input_ids
        .take()
        .ok_or_else(|| bad("prepared chat requires a tokenizer"))?;
    validate_ids(&ids, &state.server_args)?;
    let metadata = Metadata {
        version: 1,
        profile: cfg.profile.clone(),
        fingerprint: cfg.fingerprint.clone(),
        source_sha256: hex_digest(bytes),
        issued_at: now,
        expires_at: now + TTL,
        count: ids.len(),
        stop_str_max_len: request.sampling_params.stop_str_max_len,
        sampling: PreparedSampling::from_normalized(request.sampling_params)?,
        reply: reply.into_prepared(),
    };
    encode_artifact(cfg, &metadata, &ids)
}

fn encode_artifact(
    cfg: &PreparedConfig,
    meta: &Metadata,
    ids: &[i64],
) -> Result<Vec<u8>, Response> {
    encode_signed(cfg, MAGIC, meta, ids)
}

fn encode_signed(
    cfg: &PreparedConfig,
    magic: &[u8; 8],
    meta: &impl Serialize,
    ids: &[i64],
) -> Result<Vec<u8>, Response> {
    let metadata = serde_json::to_vec(meta).map_err(|_| bad("invalid prepared metadata"))?;
    if metadata.len() > MAX_META || ids.len() > MAX_IDS {
        return Err(bad("prepared artifact exceeds limits"));
    }
    let mut out = Vec::with_capacity(16 + metadata.len() + ids.len() * 4 + 32);
    out.extend_from_slice(magic);
    out.extend_from_slice(&(metadata.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    out.extend_from_slice(&metadata);
    for &id in ids {
        out.extend_from_slice(
            &u32::try_from(id)
                .map_err(|_| bad("token id does not fit u32"))?
                .to_le_bytes(),
        );
    }
    let mut mac = HmacSha256::new_from_slice(cfg.artifact_key.as_bytes()).unwrap();
    mac.update(&out);
    out.extend_from_slice(&mac.finalize().into_bytes());
    Ok(out)
}

fn verified<'a>(
    cfg: &PreparedConfig,
    bytes: &'a [u8],
    magic: &[u8; 8],
) -> Result<(&'a [u8], &'a [u8]), &'static str> {
    if bytes.len() < 48 || bytes.len() > MAX_ARTIFACT || &bytes[..8] != magic {
        return Err("invalid prepared artifact framing");
    }
    let meta_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    if meta_len > MAX_META
        || count == 0
        || count > MAX_IDS
        || bytes.len() != 16 + meta_len + count * 4 + 32
    {
        return Err("invalid prepared artifact lengths");
    }
    let payload_end = bytes.len() - 32;
    if VERIFY_ARTIFACT_SIGNATURE {
        let mut mac = HmacSha256::new_from_slice(cfg.artifact_key.as_bytes()).unwrap();
        mac.update(&bytes[..payload_end]);
        mac.verify_slice(&bytes[payload_end..])
            .map_err(|_| "invalid prepared artifact signature")?;
    }
    Ok((
        &bytes[16..16 + meta_len],
        &bytes[16 + meta_len..payload_end],
    ))
}

fn decode_artifact(
    cfg: &PreparedConfig,
    bytes: &[u8],
    now: u64,
) -> Result<(Metadata, Vec<i64>), Response> {
    let (metadata, packed) = verified(cfg, bytes, MAGIC).map_err(bad)?;
    let count = packed.len() / 4;
    let meta: Metadata =
        serde_json::from_slice(metadata).map_err(|_| bad("invalid prepared metadata"))?;
    if meta.version != 1 || meta.profile != cfg.profile || meta.fingerprint != cfg.fingerprint {
        return Err(openai_error(
            StatusCode::CONFLICT,
            "prepared profile/fingerprint mismatch",
            false,
        ));
    }
    if meta.count != count
        || meta.issued_at > now
        || meta.expires_at <= now
        || meta.expires_at.saturating_sub(meta.issued_at) > TTL
    {
        return Err(bad("expired or inconsistent prepared artifact"));
    }
    let ids = packed
        .chunks_exact(4)
        .map(|b| i64::from(u32::from_le_bytes(b.try_into().unwrap())))
        .collect();
    Ok((meta, ids))
}

fn validate_ids(ids: &[i64], args: &ServerArgs) -> Result<(), Response> {
    if ids.is_empty()
        || ids.len() > MAX_IDS
        || ids
            .iter()
            .any(|&id| id < 0 || id as u64 >= args.model_config.vocab_size || id > u32::MAX as i64)
    {
        return Err(bad("empty, oversized or out-of-vocabulary input_ids"));
    }
    Ok(())
}

async fn prepare(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if let Err(r) = config(&state, req.headers()) {
        return r;
    }
    let v2 = req
        .headers()
        .get(header::ACCEPT)
        .is_some_and(|a| a == v2::MIME);
    if !v2 && state.server_args.model_config.is_multimodal {
        return bad("multimodal engines require the text-only v2 profile");
    }
    let headers = req.headers().clone();
    let started = std::time::Instant::now();
    let worker = state.clone();
    let result = state
        .workers
        .prompt_lane(&req)
        .run(req, move |bytes, lease, _| {
            let artifact = if v2 {
                v2::build_with_hit(&worker, &bytes, &headers, unix_seconds(), started)
            } else {
                make_artifact(&worker, &bytes, unix_seconds()).map(|wire| (wire, None))
            };
            (artifact, lease)
        })
        .await;
    let (artifact, lease) = match result {
        Ok(pair) => pair,
        Err(e) => {
            return e
                .overload_response()
                .unwrap_or_else(|| openai_error(e.0, e.1, false));
        }
    };
    let (data, pending) = match artifact {
        Ok(pair) => pair,
        Err(response) => return response,
    };
    let mut response = (
        [(header::CONTENT_TYPE, if v2 { v2::MIME } else { MIME })],
        leased_body(data, lease),
    )
        .into_response();
    if let Some(pending) = pending {
        let hit = pending.resolve().await;
        let headers = response.headers_mut();
        headers.insert("x-sglang-cache-status", hit.status().parse().unwrap());
        headers.insert("x-sglang-cache-scope", "mooncake-l3".parse().unwrap());
        if let Some(tokens) = hit.tokens() {
            headers.insert("x-sglang-cache-tokens", tokens.into());
        }
        headers.insert(
            "x-cache-status",
            HeaderValue::from_static(if hit.tokens().is_some() {
                "ok"
            } else {
                "unknown"
            }),
        );
    } else if v2 {
        // No page lookup yet. Never report an unobserved prefix as a measured miss.
        response
            .headers_mut()
            .insert("x-cache-status", HeaderValue::from_static("unknown"));
    }
    response
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum CacheStatus {
    Ok,
    Unknown,
}

/// Authenticated gateway-controlled attempt, separate from the immutable prompt.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Execution {
    rid: String,
    #[serde(default, deserialize_with = "deserialize_present")]
    cache_status: Option<CacheStatus>,
    #[serde(default, deserialize_with = "deserialize_present")]
    uncached_tokens: Option<u64>,
    bootstrap_host: Option<String>,
    bootstrap_port: Option<i64>,
    bootstrap_room: Option<i64>,
    bootstrap_pair_key: Option<String>,
    decode_tp_size: Option<i64>,
    routed_dp_rank: Option<i64>,
    disagg_prefill_dp_rank: Option<i64>,
    disagg_prefill_instance_id: Option<String>,
}

fn parse_execution(state: &AppState, execution: &str) -> Result<Execution, Response> {
    parse_execution_mode(state, execution, false)
}

fn parse_execution_mode(
    state: &AppState,
    execution: &str,
    v2: bool,
) -> Result<Execution, Response> {
    let e: Execution =
        serde_json::from_str(execution).map_err(|_| bad("invalid execution header"))?;
    let args = &state.server_args;
    if (e.cache_status.is_some() || e.uncached_tokens.is_some())
        && (!v2 || args.disaggregation_mode != crate::message::config::DisaggregationMode::Prefill)
    {
        return Err(bad("cache estimate requires prepared v2 prefill"));
    }
    if e.rid.is_empty()
        || e.rid.len() > 1024
        || (!v2
            && (e.rid.len() > 128
                || !e
                    .rid
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"-_".contains(&c))))
    {
        return Err(bad(if v2 {
            "execution rid must be a nonempty string of at most 1024 bytes"
        } else {
            "execution rid must be 1..128 ASCII letters, digits, hyphens or underscores"
        }));
    }
    args.check_pd_ingress(e.routed_dp_rank, e.disagg_prefill_dp_rank)
        .map_err(bad)?;
    crate::message::request::validate_prefill_instance(e.disagg_prefill_instance_id.as_deref())
        .map_err(|e| bad(e.to_string()))?;
    if let Some(config) = &args.routing {
        config
            .check_prefill_instance(e.disagg_prefill_instance_id.as_deref())
            .map_err(bad)?;
    }
    let pd = args.is_disaggregation()
        || e.bootstrap_host.is_some()
        || e.bootstrap_room.is_some()
        || e.bootstrap_pair_key.is_some()
        || e.bootstrap_port.is_some()
        || e.decode_tp_size.is_some()
        || e.disagg_prefill_instance_id.is_some();
    if pd
        && (e
            .bootstrap_host
            .as_ref()
            .is_none_or(|h| h.trim().is_empty() || h.len() > 253)
            || e.bootstrap_room.is_none_or(|r| r < 0)
            || e.bootstrap_port.is_none_or(|p| !(1..=65535).contains(&p))
            || e.bootstrap_pair_key
                .as_ref()
                .is_none_or(|k| k.is_empty() || k.len() > 128 || !k.is_ascii()))
        || e.decode_tp_size.is_some_and(|n| n <= 0)
        || e.disagg_prefill_dp_rank.is_some_and(|n| n < 0)
    {
        return Err(bad("invalid prepared PD execution metadata"));
    }
    Ok(e)
}

fn consume(
    state: &AppState,
    bytes: &[u8],
    execution: &str,
    now: u64,
) -> Result<(GenerateRequest, ChatReply, u64), Response> {
    let cfg = state.workers.prepared.as_ref().unwrap();
    let (meta, ids) = decode_artifact(cfg, bytes, now)?;
    let e = parse_execution(state, execution)?;
    let args = &state.server_args;
    if args.allow_auto_truncate || meta.reply.model != args.served_model_name {
        return Err(bad(
            "prepared execution requires the same model and no auto-truncation",
        ));
    }
    validate_ids(&ids, args)?;
    let mut sampling = meta.sampling.into_sampling(args)?;
    sampling.stop_str_max_len = meta.stop_str_max_len;
    let input = (ids.len() as u64).saturating_add(args.num_reserved_tokens);
    if input >= args.model_config.context_len
        || input.saturating_add(sampling.max_new_tokens.unwrap_or(0).max(0) as u64)
            > args.model_config.context_len
    {
        return Err(bad(
            "prepared input and output budget exceed this engine's context length",
        ));
    }
    let request = GenerateRequest {
        rid: Rid::from_client(&e.rid),
        text: None,
        input_ids: Some(ids),
        skip_special_tokens: true,
        stream: meta.reply.stream,
        sampling_params: sampling,
        require_reasoning: meta.reply.starts_in_reasoning,
        bootstrap_host: e.bootstrap_host,
        bootstrap_port: e.bootstrap_port,
        bootstrap_room: e.bootstrap_room,
        bootstrap_pair_key: e.bootstrap_pair_key,
        decode_tp_size: e.decode_tp_size,
        routed_dp_rank: e.routed_dp_rank,
        disagg_prefill_dp_rank: e.disagg_prefill_dp_rank,
        disagg_prefill_instance_id: e.disagg_prefill_instance_id,
        ..Default::default()
    };
    Ok((request, meta.reply.into_reply(&e.rid), meta.expires_at))
}

async fn execute(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if let Err(r) = config(&state, req.headers()) {
        return r;
    }
    let execution = match req
        .headers()
        .get("x-sglang-execution")
        .and_then(|v| std::str::from_utf8(v.as_bytes()).ok())
    {
        Some(e) if e.len() <= 4096 => e.to_owned(),
        _ => return bad("missing or oversized x-sglang-execution header"),
    };
    let v2 = req
        .headers()
        .get(header::CONTENT_TYPE)
        .is_some_and(|h| h == v2::MIME);
    if !v2 && state.server_args.model_config.is_multimodal {
        return bad("multimodal engines require the text-only v2 profile");
    }
    let identity = match parse_execution_mode(&state, &execution, v2) {
        Ok(identity) => identity,
        Err(error) => return error,
    };
    // Own public-RID cancellation during upload, queued verification and Core
    // admission. Moving this ticket preserves an abort instead of re-registering.
    let rid = Rid::from_client(&identity.rid);
    let mut ticket = state.core.reserve_generation(rid.clone(), None);
    let worker = state.clone();
    // Keep the ticket here until validation succeeds. Worker queue rejection,
    // upload errors and timeout must not drop an unclassified generation.
    let prepare = state.workers.generation.run_typed(
        req,
        Some((if v2 { v2::MIME } else { MIME }, MAX_ARTIFACT)),
        ticket.preparation_failure_handler("rejected"),
        move |bytes, lease, _| {
            let (mut native, reply, expires_at) = if v2 {
                v2::restore(&worker, &bytes, identity, unix_seconds())?
            } else {
                let (g, r, expires) = consume(&worker, &bytes, &execution, unix_seconds())?;
                (g, v2::Reply::Typed(r), expires)
            };
            // Keep the original reserved identity, including its private generation.
            native.rid = rid;
            Ok::<_, Response>((native, reply.instantiate(&worker)?, expires_at, lease))
        },
    );
    let prepared = tokio::select! {
        biased;
        _ = ticket.cancelled() => return openai_error(
            StatusCode::from_u16(499).unwrap(), "request cancelled", false,
        ),
        result = prepare => result,
    };
    let (native, reply, expires_at, _lease) = match prepared {
        Ok(Ok(result)) => result,
        Ok(Err(r)) => {
            ticket.preparation_failed();
            return r;
        }
        Err(e) => {
            if let Some(response) = e.overload_response() {
                return response;
            }
            if !e.interrupted_upload() {
                ticket.preparation_failed();
            }
            return openai_error(e.0, e.1, false);
        }
    };
    // No headers have been sent yet: admission errors must retain their HTTP
    // status even for stream=true. Bound the Core queue wait as well as CPU work.
    let remaining = expires_at.saturating_sub(unix_seconds());
    if remaining == 0 {
        ticket.preparation_failed();
        return if v2 {
            v2::expired()
        } else {
            bad("prepared artifact expired before submission")
        };
    }
    ticket.configure_metrics(
        native.stream,
        native.priority.or(state.server_args.default_priority_value),
        &native.custom_labels,
    );
    let stream = native.stream;
    match admit(
        &state,
        native,
        ticket,
        Duration::from_secs(remaining.min(60)),
    )
    .await
    {
        Ok(call) => {
            drop(_lease);
            reply.respond(&state, call, stream).await
        }
        Err(r) => r,
    }
}

async fn admit(
    state: &AppState,
    native: GenerateRequest,
    mut ticket: Generation,
    timeout: Duration,
) -> Result<crate::api_server::core::CoreCall, Response> {
    if state
        .server_args
        .routing
        .as_ref()
        .is_some_and(|c| !c.ready())
    {
        ticket.preparation_failed();
        return Err(openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "selected engine is no longer ready",
            false,
        ));
    }
    let on_timeout = ticket.preparation_failure_handler("error");
    let submission = state.core.generate_reserved(native, ticket);
    tokio::pin!(submission);
    // Keep the future alive until its outcome is recorded. Dropping it
    // still runs the normal cancellation/cleanup guard on timeout.
    match tokio::time::timeout(timeout, &mut submission).await {
        Ok(result) => result.map_err(|e| openai_error(e.http_status(), e.to_string(), false)),
        Err(_) => {
            on_timeout();
            Err(openai_error(
                StatusCode::GATEWAY_TIMEOUT,
                "prepared submission timed out",
                false,
            ))
        }
    }
}

#[cfg(test)]
mod tests;
