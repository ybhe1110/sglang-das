//! Transport the results of the real Chat adapter, not a second Chat implementation.
use super::super::{
    ingress::Ingress,
    prepare::{self, Prepared},
};
use super::*;
use sglang_processor::openai::{ChatReplySpec, Responder};

pub(super) const MIME: &str = "application/vnd.sglang.prepared-chat.v2";
const MAGIC: &[u8; 8] = b"SGLPP002";
const MAX_CLOCK_SKEW_SECS: u64 = 3;

// This endpoint receives an internal plan, never the user's Chat JSON.
// Keep protocol failures distinct from invalid Chat parameters and overload.
fn invalid_plan(message: &'static str) -> Response {
    openai_error(StatusCode::BAD_GATEWAY, message, false)
}

pub(super) fn expired() -> Response {
    openai_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "prepared chat plan expired",
        false,
    )
}

fn check_window(issued_at: u64, expires_at: u64, now: u64) -> Result<(), Response> {
    // Validate the signed duration separately. Skew applies only to the
    // issuer being ahead, never to expiry or the maximum plan lifetime.
    if issued_at == 0 || expires_at <= issued_at || expires_at - issued_at > TTL {
        return Err(invalid_plan("invalid prepared chat validity interval"));
    }
    if expires_at <= now {
        return Err(expired());
    }
    if issued_at > now.saturating_add(MAX_CLOCK_SKEW_SECS) {
        return Err(openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared chat issuance time is ahead of this engine",
            false,
        ));
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
pub(super) enum Reply<T = ChatReplySpec> {
    Processor(T),
    Typed(ChatReply),
}

impl Reply {
    pub(super) fn instantiate(
        self,
        state: &AppState,
        prompt_ids: Option<&[i64]>,
    ) -> Result<Reply<Responder>, Response> {
        match self {
            Self::Typed(reply) => Ok(Reply::Typed(reply)),
            Self::Processor(spec) => {
                let tokenizer = state.codec.clone().map(|codec| {
                    Arc::new(prepare::CodecView(codec))
                        as Arc<dyn sglang_processor::openai::OpenAiTokenizer>
                });
                let Some(mut responder) = spec.instantiate(prepare::settings(state), tokenizer)
                else {
                    return Err(invalid_plan("prepared parser is unavailable"));
                };
                if let Some(ids) = prompt_ids {
                    responder.set_prompt_ids(ids);
                }
                Ok(Reply::Processor(Responder::Chat(Box::new(responder))))
            }
        }
    }
}

impl Reply<Responder> {
    pub(super) async fn respond(
        self,
        state: &AppState,
        call: crate::api_server::core::CoreCall,
        stream: bool,
    ) -> Response {
        match self {
            Self::Typed(reply) => {
                reply
                    .respond(vec![(0, call)], state.server_args.enable_cache_report)
                    .await
            }
            Self::Processor(responder) => {
                prepare::respond(
                    responder,
                    vec![call],
                    stream,
                    state.server_args.incremental_streaming_output,
                )
                .await
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    fingerprint: String,
    issued_at: u64,
    expires_at: u64,
    max_new_tokens: i64,
    sampling: Value,
    stop_window: usize,
    ebnf_full_assistant: bool,
    stream: bool,
    require_reasoning: bool,
    skip_special_tokens: bool,
    return_logprob: bool,
    logprob_start_len: i64,
    top_logprobs_num: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    return_text_in_logprobs: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cache_salt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    extra_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    priority: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    routing_key: Option<String>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    custom_labels: std::collections::BTreeMap<String, String>,
    reply: Reply,
}

/// Prepare the request bytes and headers with the listener's cached identity.
/// Return a signed plan issued at `now` or the request error.
#[cfg(test)]
pub(super) fn build(
    state: &AppState,
    bytes: &[u8],
    headers: &HeaderMap,
    now: u64,
) -> Result<Vec<u8>, Response> {
    build_with_hit(state, bytes, headers, now).map(|(wire, _)| wire)
}

pub(super) fn build_with_hit(
    state: &AppState,
    bytes: &[u8],
    headers: &HeaderMap,
    now: u64,
) -> Result<(Vec<u8>, Option<crate::prequery::Pending>), Response> {
    let cfg = state.workers.prepared.as_ref().unwrap();
    let raw: Value = serde_json::from_slice(bytes).map_err(|_| bad("invalid chat JSON"))?;
    if super::super::contains_media(&raw["messages"]) {
        return Err(bad("prepared v2 requires text chat"));
    }
    if raw["max_completion_tokens"]
        .as_u64()
        .or_else(|| raw["max_tokens"].as_u64())
        .is_none_or(|n| n == 0)
    {
        return Err(bad("explicit positive output budget required"));
    }
    let ingress = Ingress::for_plan(state, raw, headers)?;
    let (mut requests, reply) = match prepare::prepare(state, &ingress)? {
        Prepared::Processor(requests, Responder::Chat(r)) => {
            (requests, Reply::Processor(r.into_spec()))
        }
        Prepared::Chat(requests, r) => (requests, Reply::Typed(r)),
        _ => return Err(bad("unsupported prepared reply")),
    };
    ingress.bind(state, &mut requests)?;
    let mut g = requests
        .pop()
        .ok_or_else(|| bad("missing prepared request"))?;
    if g.mm.is_some()
        || g.lora_id.is_some()
        || g.kv_hints.is_some()
        || g.token_ids_logprob.is_some()
        || g.return_sampling_mask
        || g.return_hidden_states
    {
        return Err(bad("unsupported prepared generation extension"));
    }
    let ids = g
        .input_ids
        .take()
        .ok_or_else(|| bad("prepared request requires token IDs"))?;
    validate_ids(&ids, &state.server_args)?;
    let p = g.sampling_params;
    let max_new_tokens = p
        .max_new_tokens
        .filter(|n| *n > 0)
        .ok_or_else(|| bad("explicit positive output budget required"))?;
    let mut sampling = super::super::ingress::sampling_input(&p)?;
    if let Some(obj) = sampling.as_object_mut() {
        obj.remove("max_new_tokens");
    }
    let plan = Plan {
        fingerprint: cfg.v2_fingerprint.clone(),
        issued_at: now,
        expires_at: now
            .checked_add(TTL)
            .ok_or_else(|| invalid_plan("invalid prepared chat issuance time"))?,
        max_new_tokens,
        sampling,
        stop_window: p.stop_str_max_len,
        ebnf_full_assistant: p.ebnf_full_assistant,
        stream: g.stream,
        require_reasoning: g.require_reasoning,
        skip_special_tokens: g.skip_special_tokens,
        return_logprob: g.return_logprob,
        logprob_start_len: g.logprob_start_len,
        top_logprobs_num: g.top_logprobs_num,
        return_text_in_logprobs: g.return_text_in_logprobs,
        cache_salt: g.cache_salt,
        extra_key: g.extra_key,
        priority: g.priority,
        routing_key: g.routing_key,
        custom_labels: g.custom_labels,
        reply,
    };
    let wire = encode_wire(MAGIC, &plan, &ids)?;
    // Volatile routing information never becomes part of the execution plan.
    // Start the probe budget at submit time so long-context tokenization does
    // not exhaust the prequery timeout before Mooncake is even queried.
    let hit = state.server_args.mooncake_probe.as_ref().map(|probe| {
        let limit = plan
            .return_logprob
            .then(|| usize::try_from(plan.logprob_start_len).ok())
            .flatten();
        probe.submit(
            std::time::Instant::now(),
            ids,
            plan.extra_key,
            plan.cache_salt,
            limit,
        )
    });
    Ok((wire, hit))
}

/// Validate the supplied plan and execution identity against this listener at `now`.
/// Return the request, reply state and deadline, or a protocol error.
pub(super) fn restore(
    state: &AppState,
    bytes: &[u8],
    e: Execution,
    now: u64,
) -> Result<(GenerateRequest, Reply, u64), Response> {
    let cfg = state.workers.prepared.as_ref().unwrap();
    let args = &state.server_args;
    let (metadata, packed) = decode_wire(bytes, MAGIC).map_err(invalid_plan)?;
    let count = packed.len() / 4;
    let fingerprint = wire_fingerprint(metadata).map_err(|_| invalid_plan("invalid v2 plan"))?;
    if fingerprint != cfg.v2_fingerprint {
        return Err(openai_error(
            StatusCode::CONFLICT,
            "prepared v2 fingerprint mismatch",
            false,
        ));
    }
    let plan: Plan =
        serde_json::from_slice(metadata).map_err(|_| invalid_plan("invalid v2 plan"))?;
    check_window(plan.issued_at, plan.expires_at, now)?;
    if plan.max_new_tokens <= 0 {
        return Err(invalid_plan("inconsistent prepared v2 plan"));
    }
    // Presence of uncached_tokens carries a measured estimate (<= count);
    // absence charges the full prompt as unknown.
    let uncached_tokens = match e.uncached_tokens {
        Some(u) if u <= count as u64 => Some(u),
        None => None,
        Some(_) => return Err(bad("invalid prepared prefill cache estimate")),
    };
    let input = (count as u64).saturating_add(args.num_reserved_tokens);
    if input >= args.model_config.context_len
        || plan.max_new_tokens as u64 > args.model_config.context_len - input
    {
        return Err(bad(
            "prepared input and output budget exceed this engine's context length",
        ));
    }
    let vocab_size = args.model_config.vocab_size;
    let mut ids = Vec::with_capacity(count);
    for b in packed.chunks_exact(4) {
        let id = u32::from_le_bytes(b.try_into().unwrap());
        if u64::from(id) >= vocab_size {
            return Err(invalid_plan("invalid prepared token IDs"));
        }
        ids.push(i64::from(id));
    }
    let mut sampling_value = plan.sampling;
    if let Some(obj) = sampling_value.as_object_mut() {
        obj.insert("max_new_tokens".into(), plan.max_new_tokens.into());
    }
    let mut sampling: SamplingParams = serde_json::from_value(sampling_value)
        .map_err(|_| invalid_plan("invalid prepared sampling"))?;
    sampling.ebnf_full_assistant = plan.ebnf_full_assistant;
    sampling
        .normalize(false, args.model_config.vocab_size)
        .map_err(|_| invalid_plan("invalid prepared sampling"))?;
    if sampling.max_new_tokens != Some(plan.max_new_tokens) || sampling.n != 1 {
        return Err(invalid_plan("inconsistent prepared sampling"));
    }
    sampling.stop_str_max_len = plan.stop_window;
    let g = GenerateRequest {
        input_ids: Some(ids),
        uncached_tokens,
        sampling_params: sampling,
        stream: plan.stream,
        require_reasoning: plan.require_reasoning,
        skip_special_tokens: plan.skip_special_tokens,
        return_logprob: plan.return_logprob,
        logprob_start_len: plan.logprob_start_len,
        top_logprobs_num: plan.top_logprobs_num,
        return_text_in_logprobs: plan.return_text_in_logprobs,
        cache_salt: plan.cache_salt,
        extra_key: plan.extra_key,
        priority: plan.priority,
        routing_key: plan.routing_key,
        custom_labels: plan.custom_labels,
        bootstrap_host: e.bootstrap_host,
        bootstrap_port: e.bootstrap_port,
        bootstrap_room: e.bootstrap_room,
        bootstrap_pair_key: e.bootstrap_pair_key,
        routed_dp_rank: args
            .is_disaggregation()
            .then(|| args.own_dp_rank())
            .flatten(),
        disagg_prefill_dp_rank: e.disagg_prefill_dp_rank.or_else(|| {
            (args.disaggregation_mode == DisaggregationMode::Prefill)
                .then(|| args.own_dp_rank())
                .flatten()
        }),
        ..Default::default()
    };
    let reply = match plan.reply {
        Reply::Typed(r) => Reply::Typed(r.start_execution(g.input_ids.as_deref())),
        other => other,
    };
    Ok((g, reply, plan.expires_at))
}
