//! One identity/parameter contract for processor and typed OpenAI adapters.
//! No adapter may select another P/D instance or mint another public request ID.
use super::pd_routing::{NormalizedPDRouting, PDRoutingFields};
use super::{AppState, MAX_OPENAI_CHOICES, openai_error};
use crate::api_server::core::Generation;
use crate::message::{ids::Rid, request::GenerateRequest, sampling::SamplingParams};
use axum::{
    http::{HeaderMap, StatusCode},
    response::Response,
};
use serde_json::{Value, json};

pub(super) fn bad(message: impl ToString) -> Response {
    openai_error(StatusCode::BAD_REQUEST, message.to_string(), false)
}

pub(super) struct Ingress {
    pub raw: Value,
    pub chat: bool,
    pub deferred: bool,
    pub prompts: usize,
    pub choices: usize,
    pub rids: Vec<Rid>,
    pub tickets: Vec<Generation>,
    routing: NormalizedPDRouting,
    decode_tp_size: Option<i64>,
    routing_key: Option<String>,
}

impl Ingress {
    pub fn new(
        state: &AppState,
        raw: Value,
        headers: &HeaderMap,
        chat: bool,
    ) -> Result<Self, Response> {
        Self::parse(state, raw, headers, chat, false)
    }

    pub(super) fn for_plan(
        state: &AppState,
        raw: Value,
        headers: &HeaderMap,
    ) -> Result<Self, Response> {
        Self::parse(state, raw, headers, true, true)
    }

    fn parse(
        state: &AppState,
        mut raw: Value,
        headers: &HeaderMap,
        chat: bool,
        deferred: bool,
    ) -> Result<Self, Response> {
        let fields = raw
            .as_object_mut()
            .ok_or_else(|| bad("request must be an object"))?;
        for (alias, name) in [
            ("request_id", "rid"),
            ("data_parallel_rank", "routed_dp_rank"),
        ] {
            if let Some(value) = fields.remove(alias) {
                if fields.insert(name.into(), value).is_some() {
                    return Err(bad(format!("duplicate {name}")));
                }
            }
        }
        if state.server_args.enable_request_header_overrides {
            super::super::request_headers::apply_header_overrides(&mut raw, headers)
                .map_err(bad)?;
        }
        if let Some(rank) = headers.get("x-data-parallel-rank") {
            // The explicit override header takes precedence over the ordinary hint.
            if !(state.server_args.enable_request_header_overrides
                && headers.contains_key("x-override-routed-dp-rank"))
            {
                raw["routed_dp_rank"] = rank
                    .to_str()
                    .map_err(bad)?
                    .parse::<i64>()
                    .map_err(bad)?
                    .into();
            }
        }
        // These affect execution/output but have no complete local OpenAI path.
        // Never turn a processor refusal into a typed request that drops them.
        for key in [
            "input_ids",
            "input_embeds",
            "session_id",
            "session_params",
            "custom_logit_processor",
            "return_hidden_states",
            "return_routed_experts",
            "return_sampling_mask",
            "return_cached_tokens_details",
            "return_spec_tokens_details",
            "return_prompt_token_ids",
            "return_meta_info",
            "return_input_ids_in_sglext",
            "return_output_ids_in_sglext",
            "return_flat_raw_output_top_logprobs",
            "sampling_logprobs_mode",
            "lora_path",
            "video_config",
            "max_dynamic_patch",
            "min_dynamic_patch",
            "use_audio_in_video",
        ] {
            let flag = key.starts_with("return_") || key == "use_audio_in_video";
            if raw
                .get(key)
                .is_some_and(|v| !v.is_null() && !(flag && v == false))
            {
                return Err(bad(format!(
                    "{key} is not supported by the Rust OpenAI server"
                )));
            }
        }
        if ["x-sglext-return-input-ids", "x-sglext-return-output-ids"]
            .iter()
            .any(|k| headers.get(*k).is_some_and(|v| v == "1"))
        {
            return Err(bad("sglext token-id output is not supported"));
        }
        if let Some(value) = raw.get("return_token_ids") {
            if !value.is_null() && !value.is_boolean() {
                return Err(bad("return_token_ids must be a boolean"));
            }
            if value == true && chat && super::contains_media(&raw["messages"]) {
                // Media placeholders are expanded after HTTP tokenization.
                return Err(bad("return_token_ids is not supported for multimodal chat"));
            }
            if value == true && (!chat || state.codec.is_none()) {
                return Err(bad("return_token_ids requires chat with a tokenizer"));
            }
        }
        for key in ["separate_reasoning", "stream_reasoning", "stream"] {
            if raw.get(key).is_some_and(|v| !v.is_boolean()) {
                return Err(bad(format!("{key} must be a boolean")));
            }
        }
        if let Some(model) = raw.get("model").and_then(Value::as_str) {
            if let Some(error) = super::model_error(model, &state.server_args.served_model_name) {
                return Err(bad(error));
            }
        }
        if !chat {
            if raw.get("suffix").is_some_and(|v| !v.is_null())
                || raw.get("prompt_embeds").is_some_and(|v| !v.is_null())
            {
                return Err(bad("suffix and prompt_embeds are not supported"));
            }
            if raw.get("best_of").is_some_and(|v| !v.is_null() && v != 1) {
                return Err(bad("best_of must be 1"));
            }
        }
        let choices = match raw.get("n") {
            None | Some(Value::Null) => 1,
            Some(v) => usize::try_from(
                v.as_u64()
                    .ok_or_else(|| bad("n must be a positive integer"))?,
            )
            .map_err(bad)?,
        };
        let prompts = if chat {
            1
        } else {
            match raw.get("prompt") {
                Some(Value::Array(v))
                    if v.first().is_some_and(|v| v.is_array() || v.is_string()) =>
                {
                    v.len()
                }
                _ => 1,
            }
        };
        let count = prompts
            .checked_mul(choices)
            .filter(|n| (1..=MAX_OPENAI_CHOICES).contains(n))
            .ok_or_else(|| bad("prompt count times n is outside the supported range"))?;
        optional_i64(&raw, "priority")?;
        for i in 0..prompts {
            string_column(&raw, "cache_salt", i, prompts)?;
            string_column(&raw, "extra_key", i, prompts)?;
        }
        if deferred
            && (count != 1
                || [
                    "rid",
                    "bootstrap_host",
                    "bootstrap_port",
                    "bootstrap_room",
                    "bootstrap_pair_key",
                    "decode_tp_size",
                    "routed_dp_rank",
                    "disagg_prefill_dp_rank",
                ]
                .iter()
                .any(|k| raw.get(*k).is_some()))
        {
            return Err(bad("prepared chat expects n=1 without execution metadata"));
        }
        let fields: PDRoutingFields = serde::Deserialize::deserialize(&raw).map_err(bad)?;
        let mut routing = fields.normalize(prompts, choices).map_err(bad)?;
        if !deferred {
            routing.routed_dp_rank = state
                .server_args
                .pd_rank_policy()
                .scheduler_target(routing.routed_dp_rank, routing.disagg_prefill_dp_rank)
                .map_err(bad)?;
        }
        let pd = (!deferred && state.server_args.is_disaggregation())
            || routing
                .bootstrap
                .bootstrap_hosts
                .iter()
                .any(Option::is_some)
            || routing
                .bootstrap
                .bootstrap_rooms
                .iter()
                .any(Option::is_some)
            || routing
                .bootstrap
                .bootstrap_ports
                .iter()
                .any(Option::is_some)
            || routing.bootstrap_pair_keys.iter().any(Option::is_some);
        if pd
            && (choices != 1
                || routing
                    .bootstrap
                    .bootstrap_hosts
                    .iter()
                    .any(|h| h.as_ref().is_none_or(|h| h.trim().is_empty()))
                || routing
                    .bootstrap
                    .bootstrap_rooms
                    .iter()
                    .any(|r| r.is_none_or(|r| r < 0)))
        {
            return Err(bad(
                "PD OpenAI requests require n=1, bootstrap_host and a nonnegative bootstrap_room",
            ));
        }
        if routing
            .bootstrap
            .bootstrap_ports
            .iter()
            .any(|p| p.is_some_and(|p| !(1..=65535).contains(&p)))
        {
            return Err(bad("invalid bootstrap_port"));
        }
        if !deferred {
            for ((host, port), room) in routing
                .bootstrap
                .bootstrap_hosts
                .iter()
                .zip(&routing.bootstrap.bootstrap_ports)
                .zip(&routing.bootstrap.bootstrap_rooms)
            {
                state
                    .server_args
                    .check_pd_bootstrap(
                        host.as_deref(),
                        *port,
                        *room,
                        routing.disagg_prefill_dp_rank,
                    )
                    .map_err(bad)?;
            }
        }
        let decode_tp_size = match raw.get("decode_tp_size") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_i64()
                    .filter(|v| *v > 0)
                    .ok_or_else(|| bad("decode_tp_size must be a positive integer"))?,
            ),
        };
        let public = match raw.get("rid") {
            None | Some(Value::Null) => uuid::Uuid::new_v4().simple().to_string(),
            Some(Value::String(id)) if !id.is_empty() && id.len() <= 1024 => id.clone(),
            _ => return Err(bad("rid must be a nonempty string of at most 1024 bytes")),
        };
        raw["rid"] = public.clone().into();
        let rids: Vec<_> = (0..count)
            .map(|i| {
                Rid::from_client(&if count == 1 {
                    public.clone()
                } else {
                    format!("{public}-{i}")
                })
            })
            .collect();
        let custom = state
            .core
            .metrics()
            .custom_labels(raw.get("custom_labels"))
            .map_err(bad)?;
        let tickets = rids
            .iter()
            .filter(|_| !deferred)
            .map(|rid| {
                let mut ticket = state
                    .core
                    .reserve_generation(rid.clone(), (count > 1).then(|| public.clone()));
                ticket.configure_metrics(
                    raw["stream"] == true,
                    raw.get("priority")
                        .and_then(Value::as_i64)
                        .or(state.server_args.default_priority_value),
                    &custom,
                );
                ticket
            })
            .collect();
        let routing_key = headers
            .get("x-smg-routing-key")
            .map(|v| v.to_str().map(str::to_owned))
            .transpose()
            .map_err(bad)?;
        Ok(Self {
            raw,
            chat,
            deferred,
            prompts,
            choices,
            rids,
            tickets,
            routing,
            decode_tp_size,
            routing_key,
        })
    }

    pub fn cancelled(&self) -> bool {
        self.tickets.iter().any(Generation::is_cancelled)
    }

    /// Bind only after either adapter has finished. All transport identity is
    /// owned here, not by a renderer or by Dynamo's narrower request schema.
    pub fn bind(&self, state: &AppState, requests: &mut [GenerateRequest]) -> Result<(), Response> {
        if requests.len() != self.rids.len() {
            return Err(openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "adapter changed request cardinality",
                false,
            ));
        }
        for (i, request) in requests.iter_mut().enumerate() {
            self.bind_one(state, request, i)?;
        }
        Ok(())
    }

    /// Bind the indexed input's routing and sampling to one generated request.
    /// Return an HTTP error on invalid parameters or an unusable target context.
    pub fn bind_one(
        &self,
        state: &AppState,
        request: &mut GenerateRequest,
        i: usize,
    ) -> Result<(), Response> {
        if !self.deferred
            && state
                .server_args
                .routing
                .as_ref()
                .is_some_and(|c| !c.ready())
        {
            return Err(openai_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "selected engine is no longer ready",
                false,
            ));
        }
        request.custom_labels = state
            .core
            .metrics()
            .custom_labels(self.raw.get("custom_labels"))
            .map_err(bad)?;
        let prompt = i / self.choices;
        request.rid = self.rids[i].clone();
        // The lowering processor can choose its own transport mode. READY
        // needs the client's actual stream flag on the scheduler request.
        request.stream = self.raw["stream"] == true;
        request.bootstrap_host = self.routing.bootstrap.bootstrap_hosts[prompt].clone();
        request.bootstrap_port = self.routing.bootstrap.bootstrap_ports[prompt];
        request.bootstrap_room = self.routing.bootstrap.bootstrap_rooms[prompt];
        request.bootstrap_pair_key = self.routing.bootstrap_pair_keys[prompt].clone();
        request.disagg_prefill_dp_rank = self.routing.disagg_prefill_dp_rank;
        request.routed_dp_rank = self.routing.routed_dp_rank;
        request.decode_tp_size = self.decode_tp_size;
        request.priority = optional_i64(&self.raw, "priority")?;
        request.cache_salt = string_column(&self.raw, "cache_salt", prompt, self.prompts)?;
        request.extra_key = string_column(&self.raw, "extra_key", prompt, self.prompts)?;
        request.routing_key = self.routing_key.clone();
        request.sampling_params =
            sampling(state, &self.raw, self.chat, &request.sampling_params, true)?;
        if self.chat && !self.deferred && !request.has_multimodal() {
            if let Some(ids) = &request.input_ids {
                let args = &state.server_args;
                request
                    .sampling_params
                    .limit_chat_output(
                        ids.len(),
                        args.num_reserved_tokens,
                        args.model_config.context_len,
                    )
                    .map_err(bad)?;
            } else {
                // The tokenizer pool will supply the final prompt length.
                request.defer_chat_output_limit = true;
            }
        }
        Ok(())
    }
}

fn optional_i64(raw: &Value, key: &str) -> Result<Option<i64>, Response> {
    match raw.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .map(Some)
            .ok_or_else(|| bad(format!("{key} must be an integer"))),
    }
}

fn string_column(
    raw: &Value,
    key: &str,
    index: usize,
    prompts: usize,
) -> Result<Option<String>, Response> {
    match raw.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(Value::Array(v)) if v.len() == prompts => v[index]
            .as_str()
            .map(|v| Some(v.into()))
            .ok_or_else(|| bad(format!("invalid {key}"))),
        _ => Err(bad(format!(
            "{key} must be a string or a per-prompt string list"
        ))),
    }
}

/// One final sampling resolver for both adapters. Restore normalized aliases
/// before deserializing; otherwise a second normalize silently erases stops.
pub(super) fn sampling(
    state: &AppState,
    raw: &Value,
    chat: bool,
    base: &SamplingParams,
    include_preferred: bool,
) -> Result<SamplingParams, Response> {
    let mut value = sampling_input(base)?;
    // These native fields are not emitted by the OpenAI sampling builder.
    // Preferred values therefore fill beneath generated tool constraints.
    if include_preferred && let Some(preferred) = &state.server_args.preferred_sampling_params {
        for key in [
            "stream_interval",
            "beam_width",
            "structural_tag",
            "json_schema",
        ] {
            if key == "json_schema" && !chat {
                continue;
            }
            if value[key].is_null() {
                if let Some(v) = preferred.0.get(key) {
                    value[key] = v.clone();
                }
            }
        }
        if !chat {
            if let Some(v) = preferred.0.get("spaces_between_special_tokens") {
                value["spaces_between_special_tokens"] = v.clone();
            }
        }
    }
    let defaults = &state.server_args.model_config.default_sampling_params;
    for (key, configured, fallback) in [
        (
            "temperature",
            defaults.temperature.map(Value::from),
            json!(1.0),
        ),
        ("top_p", defaults.top_p.map(Value::from), json!(1.0)),
        ("top_k", defaults.top_k.map(Value::from), json!(-1)),
        ("min_p", defaults.min_p.map(Value::from), json!(0.0)),
        (
            "repetition_penalty",
            defaults.repetition_penalty.map(Value::from),
            json!(1.0),
        ),
    ] {
        value[key] = raw
            .get(key)
            .filter(|v| !v.is_null())
            .cloned()
            .or(if chat { configured } else { None })
            .unwrap_or(fallback);
    }
    for key in [
        "frequency_penalty",
        "presence_penalty",
        "stop_token_ids",
        "stop_regex",
        "regex",
        "ebnf",
        "no_stop_trim",
        "ignore_eos",
        "skip_special_tokens",
        "logit_bias",
        "custom_params",
        "watermark",
    ] {
        if let Some(v) = raw.get(key) {
            value[key] = v.clone();
        }
    }
    for (from, to) in [("min_tokens", "min_new_tokens"), ("seed", "sampling_seed")] {
        if let Some(v) = raw.get(from) {
            value[to] = v.clone();
        }
    }
    // Tool/reasoning parsers need their marker tokens even when the caller
    // requested ordinary special-token stripping (Python applies this last).
    if !base.skip_special_tokens {
        value["skip_special_tokens"] = false.into();
    }
    if let Some(v) = raw.pointer("/chat_template_kwargs/spaces_between_special_tokens") {
        value["spaces_between_special_tokens"] = v.clone();
    }
    if !chat && raw.get("response_format").is_none_or(Value::is_null) {
        if let Some(v) = raw.get("json_schema") {
            value["json_schema"] = v.clone();
        }
    }
    if !chat && let Some(format) = raw.get("response_format") {
        if let Some(schema) =
            sglang_processor::openai::response_format_schema(format, false).map_err(|e| bad(e.0))?
        {
            value["json_schema"] = schema.into();
        }
    }
    value["n"] = 1.into();
    let mut result: SamplingParams = serde_json::from_value(value).map_err(bad)?;
    result.ebnf_full_assistant = base.ebnf_full_assistant;
    result
        .normalize(
            state.server_args.skip_tokenizer_init,
            state.server_args.model_config.vocab_size,
        )
        .map_err(bad)?;
    Ok(result)
}

pub(super) fn sampling_input(base: &SamplingParams) -> Result<Value, Response> {
    let mut value = serde_json::to_value(base).map_err(bad)?;
    // Scheduler-only fields serialize on the wire but deliberately cannot be
    // deserialized from API input. Restore only the two public stop aliases.
    for key in [
        "stop_strs",
        "stop_regex_strs",
        "stop_str_max_len",
        "stop_regex_max_len",
        "is_normalized",
        "ebnf_full_assistant",
    ] {
        value.as_object_mut().unwrap().remove(key);
    }
    if base.is_normalized {
        value["stop"] = json!(base.stop_strs);
        value["stop_regex"] = json!(base.stop_regex_strs);
    }
    Ok(value)
}
