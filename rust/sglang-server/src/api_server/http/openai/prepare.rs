//! Processor-first OpenAI preparation. Fallback is possible only before core
//! submission; both adapters share admission identity and sampling resolution.
use super::super::{native_api, work::Codec};
use super::{
    AppState, ChatFormatter, chat, completions,
    ingress::{Ingress, bad},
    openai_error,
};
use crate::api_server::core::CoreCall;
use crate::message::request::GenerateRequest;
use crate::tokenizer_manager::to_scheduler::Limits;
use axum::{
    body::Body,
    extract::{Request, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use futures::StreamExt;
use serde_json::{Value, json};
use sglang_processor::openai::{
    self, ChatModel, LoweringFailure, OpenAiHeaders, OpenAiSettings, OpenAiTokenizer, Responder,
};
use std::{convert::Infallible, sync::Arc};

pub(super) struct CodecView(pub(super) Arc<dyn Codec>);
impl OpenAiTokenizer for CodecView {
    fn decode(&self, ids: &[u32]) -> Option<String> {
        self.0.decode(ids, true).ok()
    }
    fn byte_level_bytes(&self, id: u32) -> Option<Vec<u8>> {
        self.0.byte_level_bytes(id)
    }
}

pub(super) enum Prepared {
    Processor(Vec<GenerateRequest>, Responder),
    Chat(Vec<GenerateRequest>, chat::ChatReply),
    Completion,
}

pub(super) async fn chat_route(State(state): State<Arc<AppState>>, request: Request) -> Response {
    run(state, request, true).await
}
pub(super) async fn completion_route(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> Response {
    run(state, request, false).await
}

async fn run(state: Arc<AppState>, request: Request, chat: bool) -> Response {
    let headers = request.headers().clone();
    let worker = state.clone();
    let prepared = state
        .workers
        .generation
        .run(request, move |bytes, _lease, reply| {
            let raw = serde_json::from_slice(&bytes).map_err(bad)?;
            let mut ingress = Ingress::new(&worker, raw, &headers, chat)?;
            if reply.is_closed() || ingress.cancelled() {
                return Err(openai_error(
                    StatusCode::from_u16(499).unwrap(),
                    "request cancelled",
                    false,
                ));
            }
            let mut prepared = match prepare(&worker, &ingress) {
                Ok(prepared) => prepared,
                Err(error) => {
                    for ticket in &mut ingress.tickets {
                        ticket.preparation_failed();
                    }
                    return Err(error);
                }
            };
            match &mut prepared {
                Prepared::Processor(requests, _) | Prepared::Chat(requests, _) => {
                    if let Err(error) = ingress.bind(&worker, requests) {
                        for ticket in &mut ingress.tickets {
                            ticket.preparation_failed();
                        }
                        return Err(error);
                    }
                }
                Prepared::Completion => {}
            }
            if reply.is_closed() || ingress.cancelled() {
                return Err(openai_error(
                    StatusCode::from_u16(499).unwrap(),
                    "request cancelled",
                    false,
                ));
            }
            Ok((ingress, prepared))
        })
        .await;
    let (mut ingress, prepared) = match prepared {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => return error,
        Err(error) => {
            return error
                .overload_response()
                .unwrap_or_else(|| openai_error(error.0, error.1, false));
        }
    };
    if matches!(prepared, Prepared::Completion) {
        return completions::typed_completions(state, ingress).await;
    }
    let (requests, responder, typed) = match prepared {
        Prepared::Processor(requests, reply) => (requests, Some(reply), None),
        Prepared::Chat(requests, reply) => (requests, None, Some(reply)),
        Prepared::Completion => unreachable!(),
    };
    if state
        .server_args
        .routing
        .as_ref()
        .is_some_and(|c| !c.ready())
    {
        for ticket in &mut ingress.tickets {
            ticket.preparation_failed();
        }
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "selected engine is no longer ready",
            false,
        );
    }
    let mut calls = Vec::with_capacity(requests.len());
    for (request, ticket) in requests
        .into_iter()
        .zip(std::mem::take(&mut ingress.tickets))
    {
        match state.core.generate_reserved(request, ticket).await {
            Ok(call) => calls.push(call),
            Err(error) => {
                return openai_error(error.http_status(), error.to_string(), false);
            }
        }
    }
    match (responder, typed) {
        (Some(reply), _) => {
            respond(
                reply,
                calls,
                ingress.raw["stream"] == true,
                state.server_args.incremental_streaming_output,
            )
            .await
        }
        (_, Some(reply)) => {
            reply
                .respond(calls.into_iter().enumerate().collect(), &state.server_args)
                .await
        }
        _ => unreachable!(),
    }
}

/// Build OpenAI adapter settings from this listener. The Chat execution
/// engine owns the final output cap once the prompt length is known.
pub(super) fn settings(state: &AppState) -> OpenAiSettings {
    OpenAiSettings {
        allow_auto_truncate: state.server_args.allow_auto_truncate,
        defer_chat_output_limit: true,
        context_length: Some(state.server_args.model_config.context_len),
        default_chat_template_kwargs: Some(
            state
                .server_args
                .default_chat_template_kwargs
                .clone()
                .into_iter()
                .collect(),
        ),
        incremental_streaming_output: state.server_args.incremental_streaming_output,
        enable_cache_report: state.server_args.enable_cache_report,
        weight_version: state.server_args.weight_version.clone(),
        reasoning_parser: state.server_args.reasoning_parser.clone(),
        tool_call_parser: state.server_args.tool_call_parser.clone(),
        stream_response_default_include_usage: state
            .server_args
            .stream_response_default_include_usage,
        ..Default::default()
    }
}

/// Lower a validated OpenAI request using the listener's adapters.
/// Return native requests with their responder or an HTTP preparation error.
pub(super) fn prepare(state: &AppState, ingress: &Ingress) -> Result<Prepared, Response> {
    let raw = &ingress.raw;
    // These are deliberate capabilities of the typed adapter, not a generic
    // "try something else" error handler. Check them before rendering.
    if ingress.chat
        && (state.codec.is_none()
            || super::contains_media(&raw["messages"])
            || raw.get("service_tier").is_some_and(|v| !v.is_null()))
    {
        return if ingress.deferred {
            chat::prepare_chat_for_reuse(state, raw.clone())
                .map(|(requests, reply)| Prepared::Chat(requests, reply))
        } else {
            typed_chat(state, raw.clone())
        };
    }
    if !ingress.chat && state.codec.is_none() {
        return Ok(Prepared::Completion);
    }
    let tokenizer = state
        .codec
        .as_ref()
        .map(|codec| Arc::new(CodecView(codec.clone())) as Arc<dyn OpenAiTokenizer>);
    let config = settings(state);
    let headers = OpenAiHeaders::default();
    let mut chat_input = None;
    let result = if ingress.chat {
        let mut parsed = chat::parse_chat(state, raw).map_err(bad)?;
        chat::validate_chat_request(&parsed.request)?;
        let tools = sglang_processor::chat_tool_definitions(
            parsed.request.tools.as_deref(),
            &parsed.request.messages,
        )
        .map_err(bad)?;
        if !tools.is_empty()
            && sglang_processor::dynamo_tool_choice(&parsed.request.tool_choice)
                != dynamo_parsers::ToolChoice::None
            && state.server_args.tool_call_parser.is_none()
        {
            return Err(bad("tool calls require --tool-call-parser"));
        }
        let prepared_prompt = chat::prepare_prompt(
            state,
            raw.clone(),
            &parsed.request,
            parsed.chat_template_kwargs.take(),
        )
        .map_err(bad)?;
        let (prompt, ids, _) = &prepared_prompt;
        if ids.is_none() {
            return Err(bad("chat tokenization is unavailable"));
        }
        if ids
            .as_ref()
            .is_some_and(|v| v.iter().any(|&id| u32::try_from(id).is_err()))
        {
            return Err(bad("token id out of range"));
        }
        let defaults = &state.server_args.model_config.default_sampling_params;
        let mut model = ChatModel {
            context_length: Some(state.server_args.model_config.context_len),
            always_thinks: chat::starts_in_reasoning(config.reasoning_parser.as_deref(), prompt),
            chat_encoding_spec: state
                .server_args
                .model_config
                .model_type
                .as_deref()
                .filter(|name| *name == "kimi_k3")
                .map(str::to_owned),
            ..Default::default()
        };
        for (key, value) in [
            ("temperature", defaults.temperature.map(Value::from)),
            ("top_p", defaults.top_p.map(Value::from)),
            ("top_k", defaults.top_k.map(Value::from)),
            ("min_p", defaults.min_p.map(Value::from)),
            (
                "repetition_penalty",
                defaults.repetition_penalty.map(Value::from),
            ),
        ] {
            if let Some(value) = value {
                model.generation_config.insert(key.into(), value);
            }
        }
        let extra_stops: Option<Vec<String>> = state
            .chat_formatter
            .as_ref()
            .and_then(ChatFormatter::stop_strs)
            .map(|stops| match stops {
                crate::message::types::OneOrMany::One(s) => vec![s],
                crate::message::types::OneOrMany::Many(v) => v,
            });
        // A supported typed fallback must reuse this exact rendering and encoding.
        chat_input = Some((parsed, prepared_prompt));
        openai::lower_chat_value(
            raw,
            extra_stops.as_deref(),
            &headers,
            &config,
            &model,
            None,
            tokenizer,
        )
        .map(|(body, reply)| (body, Responder::Chat(Box::new(reply))))
    } else {
        openai::lower_completion(
            &serde_json::to_vec(raw).map_err(bad)?,
            &headers,
            &config,
            tokenizer,
        )
        .map(|(body, reply)| (body, Responder::Completion(Box::new(reply))))
    };
    let (mut body, mut responder) = match result {
        Ok(result) => result,
        Err(error) => {
            return match error.failure() {
                LoweringFailure::InvalidRequest => {
                    Err(bad(format!("invalid OpenAI request ({})", error.0)))
                }
                LoweringFailure::PreparationFailed => Err(openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("OpenAI preparation failed ({})", error.0),
                    false,
                )),
                LoweringFailure::UnsupportedFeature => {
                    // Only capabilities implemented by the local typed handler may
                    // fall back. Output features were already refused by ingress.
                    match error.0 {
                        "tool_parser"
                        | "reasoning_parser"
                        | "tool_grammar"
                        | "unsupported_chat_feature"
                        | "tool_choice"
                        | "tool_definition"
                            if ingress.chat =>
                        {
                            let (parsed, prompt) = chat_input.take().expect("prepared chat input");
                            chat::prepare_chat_parsed(
                                state,
                                raw,
                                parsed,
                                Some(prompt),
                                ingress.deferred,
                            )
                            .map(|(requests, reply)| Prepared::Chat(requests, reply))
                        }
                        "response_format" if !ingress.chat => Ok(Prepared::Completion),
                        _ => Err(bad(format!("unsupported OpenAI feature: {}", error.0))),
                    }
                }
            };
        }
    };
    let mut out_of_band_ids = chat_input.take().and_then(|(_, (_, ids, _))| ids);
    if !ingress.deferred
        && let Some(ids) = &mut out_of_band_ids
    {
        Limits::from(state.server_args.as_ref()).truncate_input_ids(ids);
    }
    if let Some(ids) = &out_of_band_ids
        && ids.is_empty()
    {
        return Err(bad("input_ids cannot be empty"));
    }
    expand_choices(
        &mut body,
        ingress,
        out_of_band_ids.as_ref().map(Vec::len),
    )?;
    // The host owns local routing extensions. Validate the full native body.
    for key in ["bootstrap_pair_key", "decode_tp_size"] {
        if let Some(value) = raw.get(key) {
            body[key] = value.clone();
        }
    }
    let (mut requests, _, _) = native_api::prepare_generation(
        state,
        Default::default(),
        body,
        ingress.deferred,
        |code, message, _| openai_error(code, message, false),
    )?;
    if let Some(ids) = out_of_band_ids
        && let Some((last, rest)) = requests.split_last_mut()
    {
        if !ingress.deferred
            && let Responder::Chat(chat) = &mut responder
        {
            chat.set_prompt_ids(&ids);
        }
        for req in rest {
            req.input_ids = Some(ids.clone());
        }
        last.input_ids = Some(ids);
    }
    Ok(Prepared::Processor(requests, responder))
}

fn typed_chat(state: &AppState, raw: Value) -> Result<Prepared, Response> {
    let (requests, reply) = chat::prepare_chat(state, raw)?;
    Ok(Prepared::Chat(requests, reply))
}

fn expand_choices(
    body: &mut Value,
    ingress: &Ingress,
    out_of_band_ids_len: Option<usize>,
) -> Result<(), Response> {
    let n = ingress.choices;
    if n > 1 {
        let per_clone = match out_of_band_ids_len {
            Some(ids_len) => ids_len.saturating_mul(8),
            None => serde_json::to_vec(body).map_err(bad)?.len(),
        };
        crate::message::request::check_broadcast_budget(per_clone, n, "OpenAI choices")
            .map_err(bad)?;
    }
    if n > 1 {
        let key = if body.get("input_ids").is_some_and(|v| !v.is_null()) {
            "input_ids"
        } else {
            "text"
        };
        let source = body[key].take();
        let prompts = if ingress.prompts > 1 {
            source
                .as_array()
                .cloned()
                .ok_or_else(|| bad("invalid prompt batch"))?
        } else {
            // A one-element text/id batch is still a batch.
            if source.is_array() && (key == "text" || source[0].is_array()) {
                source.as_array().unwrap().clone()
            } else {
                vec![source]
            }
        };
        body[key] = prompts
            .into_iter()
            .flat_map(|prompt| std::iter::repeat_n(prompt, n))
            .collect::<Vec<_>>()
            .into();
        for key in [
            "bootstrap_host",
            "bootstrap_port",
            "bootstrap_room",
            "bootstrap_pair_key",
            "decode_tp_size",
            "cache_salt",
            "extra_key",
            "lora_path",
        ] {
            if let Some(Value::Array(values)) = body.get_mut(key) {
                *values = values
                    .iter()
                    .flat_map(|v| std::iter::repeat_n(v.clone(), n))
                    .collect();
            }
        }
    }
    body["sampling_params"]["n"] = 1.into();
    body["rid"] = if ingress.rids.len() == 1 {
        ingress.rids[0].client_facing().into()
    } else {
        json!(
            ingress
                .rids
                .iter()
                .map(|r| r.client_facing())
                .collect::<Vec<_>>()
        )
    };
    Ok(())
}

fn reply_response(reply: openai::Reply) -> Response {
    (
        StatusCode::from_u16(reply.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        [(header::CONTENT_TYPE, "application/json")],
        reply.body,
    )
        .into_response()
}

pub(super) async fn respond(
    mut responder: Responder,
    mut calls: Vec<CoreCall>,
    stream: bool,
    incremental: bool,
) -> Response {
    if !stream {
        let frames = futures::future::try_join_all(calls.into_iter().map(|mut call| async move {
            let rid = call.public_id().to_owned();
            let (status, frame) =
                native_api::drain_unary(&mut call, &rid, native_api::RequestTiming::new()).await;
            if !status.is_success() {
                return Err(openai_error(
                    status,
                    serde_json::to_string(&frame).unwrap(),
                    false,
                ));
            }
            Ok(frame)
        }))
        .await;
        let frames = match frames {
            Ok(frames) => frames,
            Err(error) => return error,
        };
        let body = if frames.len() == 1 {
            serde_json::to_vec(&frames[0])
        } else {
            serde_json::to_vec(&frames)
        }
        .unwrap();
        return responder
            .unary(&body)
            .map(reply_response)
            .unwrap_or_else(|| {
                openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "processor could not convert generation response",
                    false,
                )
            });
    }
    let ready = super::super::collect_ready(&mut calls);
    let batch = calls.len() > 1;
    let frames = native_api::generation_event_stream(
        calls
            .into_iter()
            .map(|call| (call, native_api::RequestTiming::new()))
            .collect(),
        incremental,
        batch,
    );
    let events = async_stream::stream! {
        futures::pin_mut!(frames);
        while let Some(frame) = frames.next().await {
            match responder.stream_data(frame.as_bytes()) {
                Ok(events) => for event in events { yield Ok::<_, openai::Reply>(event); },
                Err(error) => { yield Err(error); break; }
            }
            if responder.done() { break; }
        }
    };
    // Multiplex before the first-frame probe. D may not be submitted
    // until the gateway has received this event.
    let events = super::super::pd_ready::merge(ready, events, false, |data| {
        Ok(format!("event: READY\ndata: {data}\n\n"))
    });
    let mut events = Box::pin(events);
    // Before the first event, errors retain their HTTP status. Afterwards they
    // terminate this stream; there is never another generation/fallback.
    let first = match events.next().await {
        Some(Ok(first)) => first,
        Some(Err(error)) => return reply_response(error),
        None => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "empty processor stream",
                false,
            );
        }
    };
    let output = async_stream::stream! {
        yield Ok::<_, Infallible>(first);
        while let Some(event) = events.next().await {
            match event {
                Ok(data) => yield Ok(data),
                Err(error) => { yield Ok(format!("data: {{\"error\":{}}}\n\ndata: [DONE]\n\n", error.body)); break; }
            }
        }
    };
    (
        [
            (header::CONTENT_TYPE, "text/event-stream"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        Body::from_stream(output),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::super::test_utils::{body_json, chunk, post_json};
    use super::*;
    use crate::{
        api_server::core::{CoreConfig, CoreHandle, CoreMetadata, Generation},
        message::{
            config::{DisaggregationMode, ServerArgs},
            request::{GenerationPolicy, RequestKind},
        },
        tokenizer_manager::wiring::TmEvent,
    };
    use axum::{Router, middleware};
    use std::sync::{Mutex, atomic::Ordering};

    struct TestCodec;
    impl Codec for TestCodec {
        fn encode(&self, _: &str, _: bool) -> Result<Vec<i64>, String> {
            Ok(vec![1, 2, 3])
        }
        fn decode(&self, _: &[u32], _: bool) -> Result<String, String> {
            Ok("token".into())
        }
    }

    fn state(args: ServerArgs, codec: Arc<dyn Codec>) -> (Arc<AppState>, flume::Receiver<TmEvent>) {
        let args = Arc::new(args);
        let (tx, rx) = flume::unbounded();
        let core = CoreHandle::new(
            tx,
            flume::unbounded().0,
            CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                startup_ready: true,
                is_disaggregation: args.is_disaggregation(),
                mm_limits: Default::default(),
                media_url_policy: Default::default(),
                metadata: CoreMetadata::from(args.as_ref()),
            },
        );
        (
            Arc::new(AppState {
                core,
                generation_policy: GenerationPolicy::from(args.as_ref()),
                server_args: args,
                workers: Default::default(),
                codec: Some(codec),
                dp_registry: None,
                chat_formatter: Some(ChatFormatter::Legacy(Box::new(
                    super::super::template::LegacyFormatter {
                        spec: super::super::template::builtin_template("chatml").unwrap(),
                    },
                ))),
            }),
            rx,
        )
    }

    fn request() -> Value {
        json!({"model":"model", "rid":"aigate-id", "messages":[{"role":"user","content":"hello"}], "max_tokens":8})
    }

    fn app(state: Arc<AppState>) -> Router {
        super::super::routes()
            .merge(native_api::routes())
            .layer(middleware::from_fn_with_state(
                state.clone(),
                super::super::super::dp_state::fence,
            ))
            .layer(middleware::from_fn_with_state(
                state.clone(),
                super::super::super::observability::track,
            ))
            .with_state(state)
    }

    /// Exercise both text Chat adapters with a three-token prompt and seven reserved
    /// tokens. Assert that only the output is capped and impossible inputs get 400.
    #[tokio::test]
    async fn chat_output_uses_the_remaining_context() {
        for typed in [false, true] {
            for (context, max, completion, minimum, expected) in [
                (104_492, Some(128_000), None, 0, Some(104_482)),
                (104_492, Some(128_000), Some(9), 0, Some(9)),
                (1_048_576, None, None, 0, Some(1_048_566)),
                (11, None, None, 0, Some(1)),
                (11, Some(8), None, 2, None),
                (10, Some(1), None, 0, None),
                (9, None, None, 0, None),
            ] {
                let mut args = ServerArgs::default();
                args.num_reserved_tokens = 7;
                args.model_config.context_len = context;
                let (state, _rx) = state(args, Arc::new(TestCodec));
                let mut raw = request();
                raw["max_tokens"] = json!(max);
                raw["max_completion_tokens"] = json!(completion);
                raw["min_tokens"] = minimum.into();
                if typed {
                    raw["service_tier"] = "auto".into();
                }
                let ingress = Ingress::new(&state, raw, &Default::default(), true).unwrap();
                let mut requests = match prepare(&state, &ingress).unwrap() {
                    Prepared::Processor(requests, _) | Prepared::Chat(requests, _) => requests,
                    Prepared::Completion => panic!("expected Chat"),
                };
                let result = ingress.bind(&state, &mut requests);
                assert_eq!(requests[0].input_ids.as_deref(), Some([1, 2, 3].as_slice()));
                if let Some(limit) = expected {
                    result.unwrap();
                    assert_eq!(requests[0].sampling_params.max_new_tokens, Some(limit));
                } else {
                    assert_eq!(result.unwrap_err().status(), StatusCode::BAD_REQUEST);
                }
            }
        }
    }

    /// Verify text Chat without a local codec leaves its cap unchanged until
    /// the tokenizer pool supplies IDs, for both explicit and omitted limits.
    #[tokio::test]
    async fn chat_without_local_ids_defers_the_output_limit() {
        let (mut state, _rx) = state(ServerArgs::default(), Arc::new(TestCodec));
        Arc::get_mut(&mut state).unwrap().codec = None;
        for limit in [None, Some(128_000)] {
            let mut raw = request();
            raw["max_tokens"] = json!(limit);
            let ingress = Ingress::new(&state, raw, &Default::default(), true).unwrap();
            let Prepared::Chat(mut requests, _) = prepare(&state, &ingress).unwrap() else {
                panic!("expected typed Chat")
            };
            ingress.bind(&state, &mut requests).unwrap();
            assert!(requests[0].input_ids.is_none());
            assert!(requests[0].defer_chat_output_limit);
            assert_eq!(requests[0].sampling_params.max_new_tokens, limit);
        }
    }

    /// Submission fails before headers are sent, even for a streaming typed fallback.
    #[tokio::test]
    async fn closed_intake_preserves_http_error_before_streaming() {
        for fallback in [false, true] {
            for stream in [false, true] {
                let (state, rx) = state(ServerArgs::default(), Arc::new(TestCodec));
                drop(rx);
                let mut raw = request();
                raw["stream"] = stream.into();
                if fallback {
                    raw["service_tier"] = "auto".into();
                }
                let response = post_json(app(state.clone()), "/v1/chat/completions", raw).await;
                assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
                assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
                assert!(body_json(response).await["error"].is_object());
                assert!(!state.core.abort(Some("aigate-id")));
            }
        }
    }

    /// A supported tool fallback must reuse the first prompt and token buffer.
    #[tokio::test]
    async fn tool_fallback_encodes_prompt_once_and_preserves_routing() {
        struct CountingCodec(std::sync::atomic::AtomicUsize);
        impl Codec for CountingCodec {
            fn encode(&self, _: &str, special: bool) -> Result<Vec<i64>, String> {
                // ChatML encodes the prompt without special tokens. Stop strings
                // may be encoded separately while resolving sampling parameters.
                if !special {
                    self.0.fetch_add(1, Ordering::SeqCst);
                }
                Ok(vec![1, 2, 3])
            }
            fn decode(&self, _: &[u32], _: bool) -> Result<String, String> {
                Ok("token".into())
            }
        }
        for (parser, choice) in [("llama3", "required"), ("glm47", "auto")] {
            let codec = Arc::new(CountingCodec(Default::default()));
            let (state, rx) = state(
                ServerArgs {
                    tool_call_parser: Some(parser.into()),
                    ..Default::default()
                },
                codec.clone(),
            );
            let mut raw = request();
            raw["tools"] = json!([{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]);
            raw["tool_choice"] = choice.into();
            raw["bootstrap_host"] = "127.0.0.1".into();
            raw["bootstrap_port"] = 8998.into();
            raw["bootstrap_room"] = 42.into();
            raw["bootstrap_pair_key"] = "pair".into();
            raw["decode_tp_size"] = 4.into();
            let ingress = Ingress::new(&state, raw, &Default::default(), true).unwrap();
            let Prepared::Chat(mut requests, _) = prepare(&state, &ingress).unwrap() else {
                panic!("expected supported typed tool fallback")
            };
            ingress.bind(&state, &mut requests).unwrap();
            assert_eq!(codec.0.load(Ordering::SeqCst), 1, "{parser}");
            assert_eq!(requests.len(), 1);
            let request = &requests[0];
            assert_eq!(request.input_ids.as_deref(), Some([1, 2, 3].as_slice()));
            assert_eq!(request.rid.client_facing(), "aigate-id");
            assert_eq!(request.bootstrap_host.as_deref(), Some("127.0.0.1"));
            assert_eq!(request.bootstrap_port, Some(8998));
            assert_eq!(request.bootstrap_room, Some(42));
            assert_eq!(request.bootstrap_pair_key.as_deref(), Some("pair"));
            assert_eq!(request.decode_tp_size, Some(4));
            assert!(rx.try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn token_ids_follow_the_scheduler_auto_truncation_boundary() {
        let (state, rx) = state(
            ServerArgs {
                allow_auto_truncate: true,
                model_config: crate::message::config::ModelConfig {
                    context_len: 2,
                    ..Default::default()
                },
                ..Default::default()
            },
            Arc::new(TestCodec),
        );
        let actor = tokio::spawn(async move {
            let TmEvent::Intake { request, admission } = rx.recv_async().await.unwrap() else {
                panic!("intake");
            };
            assert!(admission.try_accept());
            let RequestKind::Generate(g) = &request.kind else {
                panic!("generation");
            };
            assert_eq!(g.input_ids.as_deref(), Some([1, 2].as_slice()));
            request
                .sink
                .try_send(chunk(request.rid.as_str(), "ok", true))
                .unwrap();
        });
        let mut raw = request();
        raw["return_token_ids"] = true.into();
        let response = post_json(app(state), "/v1/chat/completions", raw).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            body_json(response).await["choices"][0]["prompt_token_ids"],
            json!([1, 2])
        );
        actor.await.unwrap();
    }

    /// Real adapter -> shared ticket -> scheduler response boundary. A fallback
    /// must never register a second request, and dropping an SSE body must settle it.
    #[tokio::test]
    async fn metrics_cover_both_adapters_terminal_cancel_error_and_disconnect() {
        use crate::message::{config::MetricsConfig, response::ResponseItem};
        for fallback in [false, true] {
            for outcome in ["completed", "aborted", "error", "disconnected"] {
                let args = ServerArgs {
                    served_model_name: "model".into(),
                    metrics: Some(MetricsConfig {
                        multiproc_dir: String::new(),
                    }),
                    ..Default::default()
                };
                let (state, rx) = state(args, Arc::new(TestCodec));
                let mut raw = request();
                raw["stream"] = true.into();
                if fallback {
                    raw["service_tier"] = "auto".into();
                }
                let actor = tokio::spawn(async move {
                    let TmEvent::Intake { request, admission } = rx.recv_async().await.unwrap()
                    else {
                        panic!("intake")
                    };
                    assert!(admission.try_accept());
                    request
                        .sink
                        .try_send(chunk(request.rid.as_str(), "hello", false))
                        .unwrap();
                    if outcome == "completed" {
                        request
                            .sink
                            .try_send(chunk(request.rid.as_str(), "done", true))
                            .unwrap();
                    } else if outcome == "error" {
                        request
                            .sink
                            .try_send(ResponseItem::Error(crate::utils::error::Error::Validation(
                                "bad input".into(),
                            )))
                            .unwrap();
                    }
                    (request, rx)
                });
                let response = post_json(app(state.clone()), "/v1/chat/completions", raw).await;
                let (request, rx) = actor.await.unwrap();
                assert!(rx.try_recv().is_err(), "fallback submitted twice");
                if outcome == "aborted" {
                    assert!(state.core.abort(Some("aigate-id")));
                }
                if outcome == "disconnected" {
                    drop(response);
                } else {
                    let _ = axum::body::to_bytes(response.into_body(), usize::MAX)
                        .await
                        .unwrap();
                }
                drop(request);
                let text = state.core.metrics().render();
                assert_eq!(
                    text.lines()
                        .filter(|l| l.starts_with("sglang:rust_request_outcomes_total{"))
                        .count(),
                    1,
                    "{fallback} {outcome}: {text}"
                );
                assert!(
                    text.contains(&format!("outcome=\"{outcome}\"}} 1")),
                    "{fallback} {outcome}: {text}"
                );
                assert_eq!(
                    text.contains("sglang:num_requests_total{"),
                    outcome == "completed",
                    "{text}"
                );
                assert!(!state.core.abort(Some("aigate-id")));
                assert!(text.contains("sglang:http_requests_active{endpoint=\"/v1/chat/completions\",method=\"POST\"} 0"),"{text}");
            }
        }
    }

    #[tokio::test]
    async fn processor_and_typed_submit_identical_sampling_and_public_identity() {
        let mut captures = Vec::new();
        for fallback in [false, true] {
            let (state, rx) = state(ServerArgs::default(), Arc::new(TestCodec));
            let mut raw = request();
            raw.as_object_mut().unwrap().extend(json!({"top_k":2,"min_p":0.2,"repetition_penalty":1.5,
                "stop_token_ids":[2],"stop_regex":"END", "regex":"[a-z]+", "skip_special_tokens":false,
                "no_stop_trim":true,"priority":7,"cache_salt":"tenant","extra_key":"class","seed":42}).as_object().unwrap().clone());
            if fallback {
                raw["service_tier"] = "auto".into();
            }
            let ingress = Ingress::new(&state, raw.clone(), &Default::default(), true).unwrap();
            assert_eq!(
                matches!(prepare(&state, &ingress).unwrap(), Prepared::Chat(..)),
                fallback
            );
            drop(ingress);
            let actor = tokio::spawn(async move {
                let TmEvent::Intake { request, admission } = rx.recv_async().await.unwrap() else {
                    panic!("intake")
                };
                assert!(admission.try_accept());
                let RequestKind::Generate(g) = &request.kind else {
                    panic!("generation")
                };
                assert_eq!(g.rid.client_facing(), "aigate-id");
                assert_eq!(
                    (g.priority, g.cache_salt.as_deref(), g.extra_key.as_deref()),
                    (Some(7), Some("tenant"), Some("class"))
                );
                let result = serde_json::to_value(&g.sampling_params).unwrap();
                request
                    .sink
                    .try_send(chunk(request.rid.as_str(), "ok", true))
                    .unwrap();
                result
            });
            let response = post_json(app(state), "/v1/chat/completions", raw).await;
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "{}",
                body_json(response).await
            );
            captures.push(actor.await.unwrap());
        }
        assert_eq!(captures[0], captures[1]);
        assert_eq!(captures[0]["top_k"], 2);
        assert_eq!(captures[0]["min_p"], 0.2);
        assert_eq!(captures[0]["repetition_penalty"], 1.5);
        assert_eq!(captures[0]["sampling_seed"], 42);
        assert_eq!(captures[0]["stop_regex_strs"], json!(["END"]));
    }

    #[tokio::test]
    async fn invalid_extensions_never_fall_back_or_reach_intake() {
        let (state, rx) = state(ServerArgs::default(), Arc::new(TestCodec));
        for fallback in [false, true] {
            for (key, value) in [
                ("input_ids", json!([1, true])),
                ("top_k", json!(true)),
                ("min_p", json!(2)),
                ("priority", json!(true)),
                ("return_sampling_mask", json!(true)),
                ("session_id", json!("s")),
                ("bootstrap_pair_key", json!("line\nbreak")),
                ("separate_reasoning", json!("false")),
            ] {
                let mut raw = request();
                raw[key] = value;
                if fallback {
                    raw["service_tier"] = "auto".into();
                }
                let response = post_json(app(state.clone()), "/v1/chat/completions", raw).await;
                assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{key}");
                assert!(rx.try_recv().is_err());
                assert!(!state.core.abort(Some("aigate-id")));
            }
        }
    }

    #[tokio::test]
    async fn both_adapters_keep_pd_routing_and_cancel() {
        for fallback in [false, true] {
            for role in ["prefill", "decode"] {
                let mut config = crate::utils::load_stream::tests::config(
                    "127.0.0.1:30000".parse().unwrap(),
                    "127.0.0.1:31000".parse().unwrap(),
                );
                config.identity.role = role.into();
                config.identity.global_dp_rank = if role == "prefill" { 3 } else { 5 };
                config.engine_ready.store(true, Ordering::Release);
                let mut args = ServerArgs::default();
                args.disaggregation_mode = if role == "prefill" {
                    DisaggregationMode::Prefill
                } else {
                    DisaggregationMode::Decode
                };
                args.routing = Some(config.clone());
                args.deployment_info.dp_rank = Some(config.identity.global_dp_rank);
                let (state, rx) = state(args, Arc::new(TestCodec));
                let mut raw = request();
                // Both PD peers must accept clients sending both names for prior reasoning.
                raw["messages"] = json!([
                    {"role":"user","content":"first"},
                    {"role":"assistant","content":"ok","reasoning":"old","reasoning_content":"keep"},
                    {"role":"user","content":"hello"}
                ]);
                raw.as_object_mut().unwrap().extend(json!({"bootstrap_host":"127.0.0.1","bootstrap_port":30000,"bootstrap_room":9007199254740993_i64,
                "bootstrap_pair_key":"shared-pair","decode_tp_size":8,"routed_dp_rank":config.identity.global_dp_rank,
                "disagg_prefill_dp_rank":3}).as_object().unwrap().clone());
                if fallback {
                    raw["service_tier"] = "auto".into();
                }
                let ingress = Ingress::new(&state, raw.clone(), &Default::default(), true).unwrap();
                let mut requests = match prepare(&state, &ingress).unwrap() {
                    Prepared::Chat(r, _) | Prepared::Processor(r, _) => r,
                    _ => panic!("chat"),
                };
                ingress.bind(&state, &mut requests).unwrap();
                let r = &requests[0];
                assert_eq!(r.rid.client_facing(), "aigate-id");
                assert_eq!(r.bootstrap_pair_key.as_deref(), Some("shared-pair"));
                assert_eq!(r.bootstrap_room, Some(9007199254740993));
                assert_eq!(r.decode_tp_size, Some(8));
                assert_eq!(r.routed_dp_rank, None);
                drop(ingress);

                // No HTTP instance header on either role. Exercise real ingress,
                // submission and public-RID cancellation, not just JSON parsing.
                // P is addressed before READY supplies the source rank. Only D
                // must reject an omitted or null source rank before admission.
                raw["stream"] = true.into();
                let mut missing = raw.clone();
                missing
                    .as_object_mut()
                    .unwrap()
                    .remove("disagg_prefill_dp_rank");
                let mut null = raw.clone();
                null["disagg_prefill_dp_rank"] = Value::Null;
                for (stream, mut body, source_rank) in [
                    (false, raw.clone(), Some(3)),
                    (true, raw.clone(), Some(3)),
                    (true, missing, None),
                    (true, null, None),
                ] {
                    body["stream"] = stream.into();
                    if role == "decode" && source_rank.is_none() {
                        let response =
                            post_json(app(state.clone()), "/v1/chat/completions", body).await;
                        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                        assert!(
                            rx.try_recv().is_err(),
                            "D admitted a request without a P rank"
                        );
                        continue;
                    }
                    let intake = rx.clone();
                    let actor = tokio::spawn(async move {
                        let TmEvent::Intake { request, admission } =
                            intake.recv_async().await.unwrap()
                        else {
                            panic!("intake")
                        };
                        assert!(admission.try_accept());
                        request
                            .sink
                            .try_send(chunk(request.rid.as_str(), "ok", !stream))
                            .unwrap();
                        request
                    });
                    let response =
                        post_json(app(state.clone()), "/v1/chat/completions", body.clone()).await;
                    assert_eq!(
                        response.status(),
                        StatusCode::OK,
                        "{}",
                        body_json(response).await
                    );
                    let submitted = actor.await.unwrap();
                    let RequestKind::Generate(g) = &submitted.kind else {
                        panic!("generation")
                    };
                    assert_eq!(g.rid.client_facing(), "aigate-id");
                    assert_eq!(g.disagg_prefill_dp_rank, source_rank);
                    assert_eq!(g.routed_dp_rank, None);
                    assert_eq!(g.bootstrap_room, Some(9007199254740993));
                    assert_eq!(g.bootstrap_pair_key.as_deref(), Some("shared-pair"));
                    if stream {
                        // A similar RID must survive cancellation of this exact ID.
                        let mut other_body = body;
                        other_body["rid"] = "aigate-id-other".into();
                        let other =
                            Ingress::new(&state, other_body, &Default::default(), true).unwrap();
                        let cancelled = post_json(
                            app(state.clone()),
                            "/abort_request",
                            json!({"rid":"aigate-id"}),
                        )
                        .await;
                        assert_eq!(cancelled.status(), StatusCode::OK);
                        assert!(!other.cancelled());
                        let bytes = tokio::time::timeout(
                            std::time::Duration::from_secs(3),
                            axum::body::to_bytes(response.into_body(), 65536),
                        )
                        .await
                        .unwrap()
                        .unwrap();
                        let text = String::from_utf8(bytes.to_vec()).unwrap();
                        assert!(text.contains("[DONE]"), "{text}");
                        assert!(!state.core.abort(Some("aigate-id")));
                    } else {
                        assert_eq!(
                            body_json(response).await["choices"][0]["message"]["content"],
                            "ok"
                        );
                    }
                    assert!(rx.try_recv().is_err(), "adapter submitted twice");
                }
                // Body-level PD validation rejects wrong rank and (on decode) missing prefill rank.
                let mut invalid_cases = vec![("n", json!(2)), ("routed_dp_rank", json!(7))];
                if role == "decode" {
                    invalid_cases.push(("disagg_prefill_dp_rank", Value::Null));
                } else {
                    invalid_cases.push(("disagg_prefill_dp_rank", json!(9)));
                }
                for (key, value) in invalid_cases {
                    let mut invalid = raw.clone();
                    invalid[key] = value;
                    let response =
                        post_json(app(state.clone()), "/v1/chat/completions", invalid).await;
                    assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{key}");
                    assert!(rx.try_recv().is_err());
                }
                // Recompute uses /generate; completions must preserve all PD metadata.
                for endpoint in ["/generate", "/v1/completions"] {
                    let mut body = raw.clone();
                    body["stream"] = false.into();
                    body.as_object_mut().unwrap().remove("messages");
                    if endpoint == "/generate" {
                        body["input_ids"] = json!([1, 2, 3]);
                        body["sampling_params"] = json!({"max_new_tokens":1});
                    } else {
                        body["prompt"] = json!([1, 2, 3]);
                    }
                    let intake = rx.clone();
                    let actor = tokio::spawn(async move {
                        let TmEvent::Intake { request, admission } =
                            intake.recv_async().await.unwrap()
                        else {
                            panic!("intake");
                        };
                        assert!(admission.try_accept());
                        request
                            .sink
                            .try_send(chunk(request.rid.as_str(), "ok", true))
                            .unwrap();
                        request
                    });
                    let response = post_json(app(state.clone()), endpoint, body).await;
                    assert_eq!(
                        response.status(),
                        StatusCode::OK,
                        "{endpoint}: {}",
                        body_json(response).await
                    );
                    let _ = body_json(response).await;
                    let submitted = actor.await.unwrap();
                    let RequestKind::Generate(g) = &submitted.kind else {
                        panic!("generation");
                    };
                    assert_eq!(g.rid.client_facing(), "aigate-id");
                    assert_eq!(g.disagg_prefill_dp_rank, Some(3));
                    assert_eq!(g.routed_dp_rank, None);
                    assert_eq!(g.bootstrap_room, Some(9007199254740993));
                    assert_eq!(g.bootstrap_pair_key.as_deref(), Some("shared-pair"));
                    assert!(rx.try_recv().is_err());
                }
            }
        }
    }

    #[tokio::test]
    async fn completion_batch_maps_extensions_before_submission_in_both_adapters() {
        let mut captures = Vec::new();
        for fallback in [false, true] {
            let (mut state, rx) = state(ServerArgs { metrics: Some(crate::message::config::MetricsConfig { multiproc_dir:String::new() }),
                launch_server_info:crate::message::config::LaunchServerInfo(Arc::new(json!({"enable_priority_scheduling":true,"tokenizer_metrics_allowed_custom_labels":["tenant"]}).as_object().unwrap().clone())),..Default::default() }, Arc::new(TestCodec));
            if fallback {
                Arc::get_mut(&mut state).unwrap().codec = None;
            }
            let raw = json!({"model":"model","rid":"completion-parent","prompt":[[1,2],[3]],"n":2,"max_tokens":8,
                "top_k":3,"min_p":0.1,"min_tokens":2,"repetition_penalty":1.2,"seed":19,
                "custom_labels":{"tenant":"team"},"priority":2,"cache_salt":["a","b"],"extra_key":"class","stop_token_ids":[3],
                "response_format":{"type":"json_object"},"json_schema":"ignored by response_format"});
            let actor = tokio::spawn(async move {
                let mut sampling = Vec::new();
                for i in 0..4 {
                    let TmEvent::Intake { request, admission } = rx.recv_async().await.unwrap()
                    else {
                        panic!("intake")
                    };
                    assert!(admission.try_accept());
                    let RequestKind::Generate(g) = &request.kind else {
                        panic!("generation")
                    };
                    assert_eq!(g.rid.client_facing(), format!("completion-parent-{i}"));
                    assert_eq!(g.cache_salt.as_deref(), Some(if i < 2 { "a" } else { "b" }));
                    assert_eq!(g.priority, Some(2));
                    assert_eq!(g.sampling_params.min_new_tokens, 2);
                    assert_eq!(g.sampling_params.sampling_seed, Some(19));
                    assert_eq!(g.sampling_params.top_k, 3);
                    assert_eq!(g.sampling_params.n, 1);
                    assert_eq!(
                        serde_json::from_str::<Value>(
                            g.sampling_params.json_schema.as_ref().unwrap()
                        )
                        .unwrap(),
                        json!({"type":"object"})
                    );
                    sampling.push(serde_json::to_value(&g.sampling_params).unwrap());
                    request
                        .sink
                        .try_send(chunk(request.rid.as_str(), "ok", true))
                        .unwrap();
                }
                sampling
            });
            let response = post_json(app(state.clone()), "/v1/completions", raw).await;
            let status = response.status();
            let response = body_json(response).await;
            assert_eq!(status, StatusCode::OK, "{response}");
            assert_eq!(response["choices"].as_array().unwrap().len(), 4);
            assert!(!state.core.abort(Some("completion-parent")));
            captures.push(actor.await.unwrap());
            let text = state.core.metrics().render();
            let count = text
                .lines()
                .find(|line| line.starts_with("sglang:num_requests_total{"))
                .unwrap();
            assert!(
                count.contains("priority=\"2\"")
                    && count.contains("tenant=\"team\"")
                    && count.ends_with(" 4"),
                "{text}"
            );
        }
        assert_eq!(captures[0], captures[1]);
    }

    #[tokio::test]
    async fn sampling_precedence_and_template_stops_match_across_adapters() {
        let mut captured = Vec::new();
        for fallback in [false, true] {
            let mut args = ServerArgs::default();
            args.model_config.default_sampling_params.temperature = Some(0.7);
            args.model_config.default_sampling_params.top_k = Some(7);
            args.preferred_sampling_params = Some(crate::message::config::PreferredSamplingParams(
                json!({"top_k":99,"stream_interval":4}),
            ));
            let (state, _) = state(args, Arc::new(TestCodec));
            let mut raw = request();
            raw["temperature"] = 0.25.into();
            raw["stop"] = json!(["USER"]);
            if fallback {
                raw["service_tier"] = "auto".into();
            }
            let ingress = Ingress::new(&state, raw, &Default::default(), true).unwrap();
            let mut requests = match prepare(&state, &ingress).unwrap() {
                Prepared::Chat(r, _) | Prepared::Processor(r, _) => r,
                _ => panic!("chat"),
            };
            ingress.bind(&state, &mut requests).unwrap();
            let params = &requests[0].sampling_params;
            assert_eq!(params.temperature, 0.25);
            assert_eq!(params.top_k, 7);
            assert_eq!(params.stream_interval, Some(4));
            assert_eq!(params.stop_strs.last().map(String::as_str), Some("USER"));
            captured.push(serde_json::to_value(params).unwrap());
        }
        assert_eq!(captured[0], captured[1]);
    }

    #[tokio::test]
    async fn typed_fallback_does_not_discard_output_constraint_or_bad_batch_metadata() {
        for fallback in [false, true] {
            let mut args = ServerArgs::default();
            args.tool_call_parser = Some("llama3".into());
            let (state, rx) = state(args, Arc::new(TestCodec));
            for constraint in [
                json!({"regex":"[a-z]+"}),
                json!({"response_format":{"type":"json_object"}}),
            ] {
                let mut raw = request();
                raw.as_object_mut()
                    .unwrap()
                    .extend(constraint.as_object().unwrap().clone());
                raw["tools"] = json!([{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]);
                raw["tool_choice"] = "required".into();
                raw["stream"] = true.into();
                if fallback {
                    raw["service_tier"] = "auto".into();
                }
                let response = post_json(app(state.clone()), "/v1/chat/completions", raw).await;
                assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                assert_eq!(
                    body_json(response).await["error"]["type"],
                    "BadRequestError"
                );
                assert!(rx.try_recv().is_err());
            }
            let response = post_json(
                app(state.clone()),
                "/v1/completions",
                json!({"model":"model","prompt":[[1],[2]],"cache_salt":["valid",true]}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(rx.try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn generated_tool_constraint_overrides_native_preference() {
        let mut args = ServerArgs::default();
        args.tool_call_parser = Some("llama3".into());
        args.preferred_sampling_params = Some(crate::message::config::PreferredSamplingParams(
            json!({"json_schema":"{\"type\":\"string\"}"}),
        ));
        let (state, _) = state(args, Arc::new(TestCodec));
        let mut raw = request();
        raw["tools"] = json!([{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]);
        raw["tool_choice"] = "required".into();
        let ingress = Ingress::new(&state, raw, &Default::default(), true).unwrap();
        // Required tools are a deliberate typed capability fallback.
        let Prepared::Chat(mut requests, _) = prepare(&state, &ingress).unwrap() else {
            panic!("typed fallback")
        };
        ingress.bind(&state, &mut requests).unwrap();
        let schema: Value =
            serde_json::from_str(requests[0].sampling_params.json_schema.as_deref().unwrap())
                .unwrap();
        assert_eq!(schema["type"], "array");
        assert!(schema.to_string().contains("lookup"));
    }

    #[tokio::test]
    async fn reasoning_flags_match_across_adapters() {
        for separate in [false, true] {
            for stream in [false, true] {
                for fallback in [false, true] {
                    let mut args = ServerArgs::default();
                    args.reasoning_parser = Some("qwen3".into());
                    let (state, rx) = state(args, Arc::new(TestCodec));
                    let actor = tokio::spawn(async move {
                        let TmEvent::Intake { request, admission } = rx.recv_async().await.unwrap()
                        else {
                            panic!("intake")
                        };
                        assert!(admission.try_accept());
                        request
                            .sink
                            .try_send(chunk(
                                request.rid.as_str(),
                                "<think>secret</think>answer",
                                true,
                            ))
                            .unwrap();
                    });
                    let mut raw = request();
                    raw["separate_reasoning"] = separate.into();
                    raw["stream_reasoning"] = false.into();
                    raw["stream"] = stream.into();
                    if fallback {
                        raw["service_tier"] = "auto".into();
                    }
                    let response = post_json(app(state), "/v1/chat/completions", raw).await;
                    assert_eq!(response.status(), StatusCode::OK);
                    let frames: Vec<Value> = if stream {
                        let text = String::from_utf8(
                            axum::body::to_bytes(response.into_body(), 65536)
                                .await
                                .unwrap()
                                .to_vec(),
                        )
                        .unwrap();
                        assert_eq!(text.matches("data: [DONE]").count(), 1);
                        text.lines()
                            .filter_map(|s| s.strip_prefix("data: "))
                            .filter(|s| *s != "[DONE]")
                            .map(|s| serde_json::from_str(s).unwrap())
                            .collect()
                    } else {
                        vec![body_json(response).await]
                    };
                    let key = if stream { "delta" } else { "message" };
                    let content: String = frames
                        .iter()
                        .filter_map(|v| v["choices"][0][key]["content"].as_str())
                        .collect();
                    let reasoning: String = frames
                        .iter()
                        .filter_map(|v| v["choices"][0][key]["reasoning_content"].as_str())
                        .collect();
                    assert_eq!(
                        content,
                        if separate {
                            "answer"
                        } else {
                            "<think>secret</think>answer"
                        }
                    );
                    assert_eq!(reasoning, if separate { "secret" } else { "" });
                    actor.await.unwrap();
                }
            }
        }
    }

    struct BlockingCodec {
        started: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        release: Mutex<std::sync::mpsc::Receiver<()>>,
    }
    impl Codec for BlockingCodec {
        fn encode(&self, _: &str, _: bool) -> Result<Vec<i64>, String> {
            if let Some(tx) = self.started.lock().unwrap().take() {
                let _ = tx.send(());
                self.release.lock().unwrap().recv().unwrap();
            }
            Ok(vec![1, 2])
        }
        fn decode(&self, _: &[u32], _: bool) -> Result<String, String> {
            Ok("x".into())
        }
    }

    #[tokio::test]
    async fn abort_during_processor_or_typed_encoding_prevents_submission() {
        for fallback in [false, true] {
            let config = crate::utils::load_stream::tests::config(
                "127.0.0.1:30000".parse().unwrap(),
                "127.0.0.1:31000".parse().unwrap(),
            );
            config.engine_ready.store(true, Ordering::Release);
            let (started, began) = tokio::sync::oneshot::channel();
            let (release, barrier) = std::sync::mpsc::channel();
            let (state, rx) = state(
                ServerArgs {
                    routing: Some(config),
                    disaggregation_mode: DisaggregationMode::Decode,
                    ..Default::default()
                },
                Arc::new(BlockingCodec {
                    started: Mutex::new(Some(started)),
                    release: Mutex::new(barrier),
                }),
            );
            let mut raw = request();
            raw.as_object_mut().unwrap().extend(
                json!({
                    "bootstrap_host":"p-host", "bootstrap_port":30000, "bootstrap_room":123,
                    "bootstrap_pair_key":"encoding-pair", "routed_dp_rank":0,
                    "disagg_prefill_dp_rank":3
                })
                .as_object()
                .unwrap()
                .clone(),
            );
            if fallback {
                raw["service_tier"] = "auto".into();
            }
            let router = app(state.clone());
            let response = tokio::spawn(post_json(router, "/v1/chat/completions", raw));
            tokio::time::timeout(std::time::Duration::from_secs(3), began)
                .await
                .unwrap()
                .unwrap();
            let cancelled = post_json(
                app(state.clone()),
                "/abort_request",
                json!({"rid":"aigate-id"}),
            )
            .await;
            assert_eq!(cancelled.status(), StatusCode::OK);
            release.send(()).unwrap();
            assert_eq!(response.await.unwrap().status().as_u16(), 499);
            assert!(rx.try_recv().is_err());
            assert!(!state.core.abort(Some("aigate-id")));
        }
    }

    #[tokio::test]
    async fn parent_abort_is_exact_and_public_id_reuse_is_independent() {
        let (state, _) = state(ServerArgs::default(), Arc::new(TestCodec));
        let mut body = request();
        body["n"] = 2.into();
        let old = Ingress::new(&state, body.clone(), &Default::default(), true).unwrap();
        let mut unrelated = body.clone();
        unrelated["rid"] = "aigate-id-other".into();
        let other = Ingress::new(&state, unrelated, &Default::default(), true).unwrap();
        assert!(state.core.abort(Some("aigate-id")));
        assert!(old.tickets.iter().all(Generation::is_cancelled));
        assert!(!other.cancelled());
        let next = Ingress::new(&state, body, &Default::default(), true).unwrap();
        drop(old);
        assert!(!next.cancelled());
        assert!(state.core.abort(Some("aigate-id")));
        assert!(next.cancelled());
    }

    #[tokio::test]
    async fn pd_ready_rejects_missing_bootstrap_before_admission() {
        let mut args = ServerArgs {
            disaggregation_mode: DisaggregationMode::Prefill,
            ..Default::default()
        };
        args.deployment_info.require_prefill_bootstrap = true;
        let (state, rx) = state(args, Arc::new(TestCodec));
        for body in [
            json!({"text":"hello", "stream":true}),
            json!({"text":"hello", "bootstrap_host":"  ", "bootstrap_room":123}),
            json!({"text":"hello", "bootstrap_host":"p", "bootstrap_room":-1}),
            json!({"text":"hello", "bootstrap_host":"p", "bootstrap_room":1, "bootstrap_port":65536}),
        ] {
            let response = post_json(app(state.clone()), "/generate", body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(rx.is_empty());
        }
    }

    #[tokio::test]
    async fn pd_ready_precedes_decode_on_all_http_paths() {
        for route in ["processor", "typed", "native", "completion"] {
            let mut args = ServerArgs {
                disaggregation_mode: DisaggregationMode::Prefill,
                ..Default::default()
            };
            args.deployment_info.dp_rank = Some(2);
            args.deployment_info.require_prefill_bootstrap = true;
            args.deployment_info.optimistic_pd = true;
            let (state, rx) = state(args, Arc::new(TestCodec));
            let core = state.core.clone();
            let public = "pd-wire-chat-99dfba8203";
            let room: i64 = 1834135000467572237;
            let mut raw = request();
            let path = match route {
                "native" => {
                    raw = json!({"text":"hello","sampling_params":{"max_new_tokens":8}});
                    "/generate"
                }
                "completion" => {
                    raw = json!({"model":"model","prompt":"hello","max_tokens":8});
                    "/v1/completions"
                }
                _ => "/v1/chat/completions",
            };
            if route == "typed" {
                raw["service_tier"] = "auto".into();
            }
            raw["stream"] = true.into();
            raw["rid"] = public.into();
            raw["bootstrap_host"] = "26.5.37.102".into();
            raw["bootstrap_port"] = 8998.into();
            raw["bootstrap_room"] = room.into();
            // The HTTP address alone selects P, including typed fallbacks.
            assert!(raw.get("routed_dp_rank").is_none());

            // Emulate AIgate. Do not allow the scheduler to finish P until D
            // could have read the named control event from the HTTP body.
            let (resume, wait) = tokio::sync::oneshot::channel();
            let actor = tokio::spawn(async move {
                let TmEvent::Intake { request, admission } = rx.recv_async().await.unwrap() else {
                    panic!("expected intake")
                };
                assert!(admission.try_accept());
                let id = request.rid.as_str();
                assert_ne!(id, public);
                assert!(!core.push_prefill_ready(public, room, None, 8998, 2));
                assert!(!core.push_prefill_ready(id, room + 1, None, 8998, 2));
                assert!(core.push_prefill_ready(id, room, Some("26.5.37.102".into()), 8998, 2));
                assert!(!core.push_prefill_ready(id, room, None, 8998, 2));
                wait.await.unwrap();
                let RequestKind::Generate(g) = &request.kind else {
                    panic!("generate expected")
                };
                assert_eq!(g.routed_dp_rank, None);
                request.sink.try_send(chunk(id, "hello", true)).unwrap();
            });
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                let response = post_json(app(state), path, raw).await;
                assert_eq!(response.status(), StatusCode::OK, "{route}");
                let mut body = response.into_body().into_data_stream();
                let first = body.next().await.unwrap().unwrap();
                let data = std::str::from_utf8(&first)
                    .unwrap()
                    .strip_prefix("event: READY\ndata: ")
                    .unwrap()
                    .strip_suffix("\n\n")
                    .unwrap();
                assert_eq!(
                    serde_json::from_str::<Value>(data).unwrap(),
                    json!({
                        "event":"READY", "rid":public, "bootstrap_room":room,
                        "bootstrap_host":"26.5.37.102", "bootstrap_port":8998,
                        "disagg_prefill_dp_rank":2, "meta_info":{"id":public}
                    })
                );
                resume.send(()).unwrap();
                let mut tail = String::new();
                while let Some(bytes) = body.next().await {
                    tail.push_str(std::str::from_utf8(&bytes.unwrap()).unwrap());
                }
                assert!(!tail.contains("event: READY"));
                assert_eq!(tail.matches("data: [DONE]").count(), 1, "{route} {tail}");
                actor.await.unwrap();
            })
            .await
            .expect("READY must not depend on Decode");
        }
    }

    #[tokio::test]
    async fn token_id_ingress_rejects_media_and_accepts_null_as_disabled() {
        let (state, _rx) = state(ServerArgs::default(), Arc::new(TestCodec));
        for flag in [json!(true), json!(false), Value::Null] {
            let mut raw = request();
            raw["return_token_ids"] = flag;
            let ingress = Ingress::new(&state, raw, &Default::default(), true).unwrap();
            assert!(matches!(
                prepare(&state, &ingress),
                Ok(Prepared::Processor(..))
            ));
        }
        for flag in [json!("true"), json!(1), json!(true)] {
            let mut raw = request();
            raw["return_token_ids"] = flag.clone();
            if flag == true {
                raw["messages"][0]["content"] =
                    json!([{"type":"image_url","image_url":{"url":"test"}}]);
            }
            let err = Ingress::new(&state, raw, &Default::default(), true)
                .err()
                .unwrap();
            assert_eq!(err.status(), StatusCode::BAD_REQUEST);
            assert!(
                body_json(err)
                    .await
                    .to_string()
                    .contains("return_token_ids")
            );
        }
    }

    fn reasoning_chunk(
        rid: &str,
        text: &str,
        done: bool,
        total: u64,
    ) -> crate::message::response::ResponseItem {
        use crate::message::response::ResponseItem;
        let mut item = chunk(rid, text, done);
        match &mut item {
            ResponseItem::Frame(out) | ResponseItem::Done(out) => out.reasoning_tokens = total,
            _ => unreachable!(),
        }
        item
    }

    #[tokio::test]
    async fn typed_stream_usage_skips_empty_terminal_frames_per_choice() {
        let (state, rx) = state(ServerArgs::default(), Arc::new(TestCodec));
        let mut raw = request();
        raw["stream"] = true.into();
        raw["n"] = 2.into();
        raw["service_tier"] = "auto".into();
        raw["stream_options"] = json!({"continuous_usage_stats":true,"include_usage":true});
        let actor = tokio::spawn(async move {
            for choice in 0..2 {
                let TmEvent::Intake { request, admission } = rx.recv_async().await.unwrap() else {
                    panic!("intake")
                };
                assert!(admission.try_accept());
                for (text, done) in [("a", false), ("b", false), ("", true)] {
                    request
                        .sink
                        .try_send(reasoning_chunk(
                            request.rid.as_str(),
                            text,
                            done,
                            1 + choice,
                        ))
                        .unwrap();
                }
            }
        });
        let response = post_json(app(state), "/v1/chat/completions", raw).await;
        assert_eq!(response.status(), StatusCode::OK);
        actor.await.unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), 65536)
            .await
            .unwrap();
        let mut counts = [0, 0];
        let mut finished = 0;
        let mut totals = 0;
        for data in std::str::from_utf8(&bytes)
            .unwrap()
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|s| *s != "[DONE]")
        {
            let frame: Value = serde_json::from_str(data).unwrap();
            if frame["choices"] == json!([]) {
                totals += 1;
                assert_eq!(frame["usage"]["completion_tokens"], 6);
                assert_eq!(frame["usage"]["reasoning_tokens"], 3);
                continue;
            }
            let choice = &frame["choices"][0];
            let index = choice["index"].as_u64().unwrap() as usize;
            if choice["delta"]["content"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
            {
                counts[index] += 1;
                assert_eq!(frame["usage"]["completion_tokens"], counts[index]);
                assert_eq!(frame["usage"]["reasoning_tokens"], index + 1);
            } else {
                assert!(frame["usage"].is_null());
                if !choice["finish_reason"].is_null() {
                    assert_eq!(choice["matched_stop"], "</s>");
                    finished += 1;
                }
            }
        }
        assert_eq!((counts, finished, totals), ([2, 2], 2, 1));
    }

    #[tokio::test]
    async fn chat_token_ids_and_continuous_usage_follow_stream_options() {
        for (stream, ids, usage, continuous, typed) in [
            (false, true, false, false, false),
            (true, true, true, true, false),
            (true, true, false, false, false),
            (true, false, false, true, true),
            (false, true, false, false, true),
            (true, true, true, true, true),
        ] {
            // Cumulative mode may coalesce a backlog; here we assert each delta.
            let (state, rx) = state(
                ServerArgs {
                    incremental_streaming_output: true,
                    weight_version: Some("v77".into()),
                    ..Default::default()
                },
                Arc::new(TestCodec),
            );
            let mut raw = request();
            raw["stream"] = stream.into();
            raw["return_token_ids"] = ids.into();
            if typed {
                raw["service_tier"] = "auto".into();
            }
            if stream {
                raw["stream_options"] = json!({
                    "include_usage": usage, "continuous_usage_stats": continuous,
                });
            }
            let actor = tokio::spawn(async move {
                let TmEvent::Intake { request, admission } = rx.recv_async().await.unwrap() else {
                    panic!("intake")
                };
                assert!(admission.try_accept());
                for (text, done) in [("hel", false), ("lo", true)] {
                    request
                        .sink
                        .try_send(reasoning_chunk(request.rid.as_str(), text, done, 1))
                        .unwrap();
                }
            });
            let response = post_json(app(state), "/v1/chat/completions", raw).await;
            assert_eq!(response.status(), StatusCode::OK);
            actor.await.unwrap();
            if !stream {
                let body = body_json(response).await;
                assert_eq!(body["id"], "aigate-id");
                assert_eq!(body["choices"][0]["matched_stop"], "</s>");
                assert_eq!(body["usage"]["reasoning_tokens"], 1);
                assert_eq!(body["metadata"]["weight_version"], "v77");
                assert_eq!(body["choices"][0]["prompt_token_ids"], json!([1, 2, 3]));
                assert_eq!(body["choices"][0]["response_token_ids"], json!([1, 1]));
                assert_eq!(body["metadata"]["output_ids"], json!([[1, 1]]));
                continue;
            }
            let bytes = axum::body::to_bytes(response.into_body(), 65536)
                .await
                .unwrap();
            let text = std::str::from_utf8(&bytes).unwrap();
            assert_eq!(text.matches("data: [DONE]").count(), 1);
            let frames: Vec<Value> = text
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter(|s| *s != "[DONE]")
                .map(|s| serde_json::from_str(s).unwrap())
                .collect();
            assert!(frames.iter().all(|f| f["id"] == "aigate-id"));
            let stop = frames
                .iter()
                .find(|f| f["choices"][0]["finish_reason"] == "stop")
                .unwrap();
            assert_eq!(stop["choices"][0]["matched_stop"], "</s>");
            let deltas: Vec<_> = frames
                .iter()
                .filter(|f| {
                    f["choices"][0]["delta"]["content"]
                        .as_str()
                        .is_some_and(|s| !s.is_empty())
                })
                .collect();
            assert_eq!(deltas.len(), 2);
            for (i, delta) in deltas.iter().enumerate() {
                assert!(delta.get("metadata").is_none());
                if continuous {
                    assert_eq!(delta["usage"]["completion_tokens"], json!(i + 1));
                    assert_eq!(delta["usage"]["reasoning_tokens"], 1);
                } else {
                    assert!(delta["usage"].is_null());
                }
            }
            let last = frames.last().unwrap();
            assert_eq!(last["choices"] == json!([]), usage);
            if usage {
                assert_eq!(last["usage"]["reasoning_tokens"], 1);
                assert_eq!(last["metadata"]["input_ids"], json!([1, 2, 3]));
                assert_eq!(last["metadata"]["output_ids"], json!([[1, 1]]));
            } else {
                assert!(last.get("metadata").is_none());
            }
        }
    }

    #[tokio::test]
    async fn processor_stream_has_one_done_and_stable_response_id() {
        for incremental in [false, true] {
            let mut args = ServerArgs::default();
            args.incremental_streaming_output = incremental;
            let (state, rx) = state(args, Arc::new(TestCodec));
            let actor = tokio::spawn(async move {
                let TmEvent::Intake { request, admission } = rx.recv_async().await.unwrap() else {
                    panic!("intake")
                };
                assert!(admission.try_accept());
                request
                    .sink
                    .try_send(chunk(request.rid.as_str(), "hel", false))
                    .unwrap();
                request
                    .sink
                    .try_send(chunk(request.rid.as_str(), "lo", true))
                    .unwrap();
            });
            let mut raw = request();
            raw["stream"] = true.into();
            raw["stream_options"] = json!({"include_usage":true});
            raw["return_token_ids"] = true.into();
            let response = post_json(app(state), "/v1/chat/completions", raw).await;
            assert_eq!(response.status(), StatusCode::OK);
            let text = String::from_utf8(
                axum::body::to_bytes(response.into_body(), 65536)
                    .await
                    .unwrap()
                    .to_vec(),
            )
            .unwrap();
            assert_eq!(text.matches("data: [DONE]").count(), 1, "{text}");
            let frames: Vec<Value> = text
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter(|s| *s != "[DONE]")
                .map(|s| serde_json::from_str(s).unwrap())
                .collect();
            let content: String = frames
                .iter()
                .filter_map(|v| {
                    v.pointer("/choices/0/delta/content")
                        .and_then(Value::as_str)
                })
                .collect();
            assert_eq!(content, "hello");
            assert!(frames.iter().all(|v| v["id"] == frames[0]["id"]));
            assert_eq!(frames.last().unwrap()["usage"]["completion_tokens"], 2);
            assert_eq!(
                frames.last().unwrap()["metadata"]["output_ids"],
                json!([[1, 1]])
            );
            actor.await.unwrap();
        }
    }
}
