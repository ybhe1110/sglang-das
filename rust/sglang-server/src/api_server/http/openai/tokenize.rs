//! `/v1/tokenize` and `/v1/detokenize` (+ the unversioned aliases), Python's
//! `OpenAIServingTokenize` / `OpenAIServingDetokenize`: the same request and
//! response shapes and the same flat error body. Encoding runs on the
//! dedicated HTTP utility workers, including rendering, JSON parsing and serialization.

use super::AppState;
use super::chat::{parse_chat, prepare_prompt};
use crate::api_server::http::work::{RESPONSE_BYTES, leased_body};
use crate::message::types::{OneOrMany, TokenIds};
use crate::prequery::{Hit, Pending};
use axum::{
    Json, Router,
    extract::{Request, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::post,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/v1/tokenize", post(tokenize))
        .route("/tokenize", post(tokenize))
        .route("/v1/detokenize", post(detokenize))
        .route("/detokenize", post(detokenize))
}

fn default_true() -> bool {
    true
}

/// Python's `TokenizeRequest`. Unknown keys are kept for the chat-template
/// path, as its `extra="allow"` does.
#[derive(Deserialize)]
struct TokenizeBody {
    #[serde(default)]
    prompt: Option<OneOrMany<String>>,
    #[serde(default)]
    messages: Option<Value>,
    #[serde(default = "default_true")]
    add_special_tokens: bool,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

/// Python's `DetokenizeRequest`.
#[derive(Deserialize)]
struct DetokenizeBody {
    tokens: OneOrMany<TokenIds>,
    #[serde(default = "default_true")]
    skip_special_tokens: bool,
}

/// Python's `ErrorResponse`, which these endpoints return flat rather than
/// under an `error` key.
fn error_body(status: StatusCode, error_type: &str, message: impl Into<String>) -> Response {
    let body = json!({
        "object": "error",
        "message": message.into(),
        "type": error_type,
        "param": null,
        "code": status.as_u16(),
    });
    let mut response = (status, Json(body)).into_response();
    if status == StatusCode::SERVICE_UNAVAILABLE {
        response
            .headers_mut()
            .insert(header::RETRY_AFTER, "1".parse().unwrap());
    }
    response
}

struct Failure(StatusCode, &'static str, String);
impl Failure {
    fn invalid(e: impl ToString) -> Self {
        Self(StatusCode::BAD_REQUEST, "Bad Request", e.to_string())
    }
    fn bad(e: impl ToString) -> Self {
        Self(StatusCode::BAD_REQUEST, "BadRequestError", e.to_string())
    }
    fn large() -> Self {
        Self(
            StatusCode::PAYLOAD_TOO_LARGE,
            "PayloadTooLarge",
            "utility batch or result exceeds its limit".into(),
        )
    }
    fn internal(e: impl ToString) -> Self {
        Self(
            StatusCode::INTERNAL_SERVER_ERROR,
            "InternalServerError",
            e.to_string(),
        )
    }
}

/// Serialize one item at a time so a batch of expanding decodes never builds
/// an unbounded intermediate array of strings or JSON values.
#[derive(Default)]
struct Output {
    bytes: Vec<u8>,
    pending: Option<Pending>,
}
impl Write for Output {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() > RESPONSE_BYTES - self.bytes.len() {
            return Err(io::Error::other("response too large"));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
impl Output {
    async fn finish(mut self) -> Result<Vec<u8>, Failure> {
        if let Some(pending) = self.pending.take() {
            let hit = pending.resolve().await;
            self.push(br#","cache_tokens":"#)?;
            self.json(&hit.tokens())?;
            self.push(br#","cache_hit_info":"#)?;
            self.json(
                &json!({"backend":"mooncake","scope":"l3","estimated":true,"status":hit.status()}),
            )?;
            self.push(b"}")?;
        }
        Ok(self.bytes)
    }

    fn json(&mut self, v: &impl Serialize) -> Result<(), Failure> {
        serde_json::to_writer(self, v).map_err(|_| Failure::large())
    }
    fn push(&mut self, bytes: &[u8]) -> Result<(), Failure> {
        self.write_all(bytes).map_err(|_| Failure::large())
    }
}

async fn tokenize(State(state): State<Arc<AppState>>, req: Request) -> Response {
    utility(state, req, true).await
}
async fn detokenize(State(state): State<Arc<AppState>>, req: Request) -> Response {
    utility(state, req, false).await
}
async fn utility(state: Arc<AppState>, req: Request, encode: bool) -> Response {
    let started = Instant::now();
    let worker_state = state.clone();
    let result = state
        .workers
        .utility(&req)
        .run(req, move |bytes, lease, reply| {
            let result = if encode {
                encode_body(&worker_state, &bytes, || reply.is_closed(), started)
            } else {
                decode_body(&worker_state, &bytes, || reply.is_closed())
            };
            (result, lease)
        })
        .await;
    let (output, lease) = match result {
        Ok(pair) => pair,
        Err(error) => {
            return error_body(
                error.0,
                error.0.canonical_reason().unwrap_or("Error"),
                error.1,
            );
        }
    };
    // Keep the response memory permit, but release the CPU worker before waiting.
    let result = match output {
        Ok(out) => out.finish().await,
        Err(error) => Err(error),
    };
    let (status, data) = match result {
        Ok(bytes) => (StatusCode::OK, bytes),
        Err(Failure(status, typ, mut msg)) => {
            if msg.len() > 2048 {
                msg.truncate(msg.floor_char_boundary(2048));
            }
            (status, serde_json::to_vec(&json!({"object":"error","message":msg,"type":typ,"param":null,"code":status.as_u16()})).unwrap())
        }
    };
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        leased_body(data, lease),
    )
        .into_response()
}

fn encode_body(
    state: &AppState,
    bytes: &[u8],
    cancelled: impl Fn() -> bool,
    started: Instant,
) -> Result<Output, Failure> {
    let body: TokenizeBody = serde_json::from_slice(bytes).map_err(Failure::invalid)?;
    let codec = || {
        state.codec.as_ref().ok_or_else(|| {
            Failure::bad("tokenization is unavailable when skip_tokenizer_init=True")
        })
    };
    let encode = |text: &str, specials| codec()?.encode(text, specials).map_err(Failure::internal);
    let mut out = Output::default();
    out.push(br#"{"tokens":"#)?;
    let probe = state.server_args.mooncake_probe.as_ref();
    out.pending = probe.map(|_| Pending::Ready(Hit::Unknown("unsupported")));
    match (body.prompt, body.messages) {
        (Some(OneOrMany::Many(texts)), None) => {
            if texts.len() > 1024 {
                return Err(Failure::large());
            }
            let mut counts = Vec::with_capacity(texts.len());
            out.push(b"[")?;
            for text in texts {
                if cancelled() {
                    return Err(Failure::bad("request cancelled"));
                }
                let ids = encode(&text, body.add_special_tokens)?;
                if !counts.is_empty() {
                    out.push(b",")?;
                }
                counts.push(ids.len());
                out.json(&ids)?;
            }
            out.push(br#"],"count":"#)?;
            out.json(&counts)?;
        }
        (prompt, messages) => {
            let fields = &body.rest;
            // Text completions with echo + logprobs need logits from position zero.
            let limit = (prompt.is_some()
                && fields.get("echo") == Some(&Value::Bool(true))
                && fields.get("logprobs").is_some_and(Value::is_u64))
            .then_some(0);
            let eligible = probe.is_some()
                && !messages.as_ref().is_some_and(super::contains_media)
                && ["extra_key", "cache_salt"]
                    .iter()
                    .all(|k| fields.get(*k).is_none_or(|v| v.is_null() || v.is_string()))
                && [
                    "lora_path",
                    "input_embeds",
                    "image_data",
                    "video_data",
                    "audio_data",
                ]
                .iter()
                .all(|k| fields.get(*k).is_none_or(Value::is_null));
            let namespace = eligible.then(|| {
                let key = |k| fields.get(k).and_then(Value::as_str).map(str::to_owned);
                (key("extra_key"), key("cache_salt"))
            });
            let ids = match (prompt, messages) {
                (Some(OneOrMany::One(text)), None) => encode(&text, body.add_special_tokens)?,
                (None, Some(messages)) => {
                    let mut fields = body.rest;
                    fields.insert("messages".into(), messages);
                    fields
                        .entry("model")
                        .or_insert_with(|| Value::from("default"));
                    let raw = Value::Object(fields);
                    let chat = parse_chat(state, &raw).map_err(Failure::invalid)?;
                    if chat.request.messages.is_empty() {
                        return Err(Failure::bad("messages cannot be empty"));
                    }
                    let (text, ids, _media) =
                        prepare_prompt(state, raw, &chat.request, chat.chat_template_kwargs)
                            .map_err(Failure::bad)?;
                    match ids {
                        Some(ids) => ids,
                        None => encode(&text, false)?,
                    }
                }
                _ => {
                    return Err(Failure::invalid(
                        "Exactly one of 'prompt' or 'messages' must be provided.",
                    ));
                }
            };
            out.json(&ids)?;
            out.push(br#","count":"#)?;
            out.json(&ids.len())?;
            if let (Some(probe), Some((key, salt))) = (probe, namespace) {
                if !cancelled() {
                    out.pending = Some(probe.submit(started, ids, key, salt, limit));
                }
            }
        }
    }
    out.push(br#","max_model_len":"#)?;
    out.json(&state.server_args.tokenizer_model_max_length)?;
    if out.pending.is_none() {
        out.push(b"}")?;
    }
    Ok(out)
}

fn decode_body(
    state: &AppState,
    bytes: &[u8],
    cancelled: impl Fn() -> bool,
) -> Result<Output, Failure> {
    let body: DetokenizeBody = serde_json::from_slice(bytes).map_err(Failure::invalid)?;
    let decode = |tokens: TokenIds| {
        let ids = tokens
            .into_iter()
            .map(|id| {
                u32::try_from(id)
                    .map_err(|_| Failure::bad(format!("Token ID {id} is out of range")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        state
            .codec
            .as_ref()
            .ok_or_else(|| {
                Failure::bad("detokenization is unavailable when skip_tokenizer_init=True")
            })?
            .decode(&ids, body.skip_special_tokens)
            .map_err(Failure::internal)
    };
    let mut out = Output::default();
    out.push(br#"{"text":"#)?;
    match body.tokens {
        OneOrMany::One(tokens) if tokens.is_empty() => out.json(&"")?,
        OneOrMany::One(tokens) => out.json(&decode(tokens)?)?,
        OneOrMany::Many(lists) => {
            if lists.len() > 1024 {
                return Err(Failure::large());
            }
            out.push(b"[")?;
            for (i, list) in lists.into_iter().enumerate() {
                if cancelled() {
                    return Err(Failure::bad("request cancelled"));
                }
                if i > 0 {
                    out.push(b",")?;
                }
                out.json(&decode(list)?)?;
            }
            out.push(b"]")?;
        }
    }
    out.push(b"}")?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use serde_json::json;

    use super::super::template_loader::load_chat_formatter;
    use super::super::test_utils::{body_json, post_json};
    use super::*;
    use crate::api_server::core::{CoreConfig, CoreHandle, CoreMetadata};
    use crate::api_server::http::work::Codec;
    use crate::message::config::ServerArgs;
    struct Words;
    impl Codec for Words {
        fn encode(&self, text: &str, specials: bool) -> Result<Vec<i64>, String> {
            Ok(specials
                .then_some(0)
                .into_iter()
                .chain(text.split_whitespace().map(|w| w.len() as i64))
                .collect())
        }
        fn decode(&self, ids: &[u32], skip: bool) -> Result<String, String> {
            Ok(format!("{ids:?} {skip}"))
        }
    }
    fn answering_state() -> Arc<AppState> {
        answering_state_with_probe(None)
    }

    fn answering_state_with_probe(mooncake_probe: Option<crate::prequery::Probe>) -> Arc<AppState> {
        // No intake receiver: routing either utility through generation fails this test.
        let intake_tx = flume::unbounded().0;
        let server_args = Arc::new(ServerArgs {
            tokenizer_model_max_length: 131072,
            mooncake_probe,
            ..Default::default()
        });
        Arc::new(AppState {
            dp_registry: None,
            core: CoreHandle::new(
                intake_tx,
                flume::unbounded().0,
                CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    media_url_policy: Default::default(),
                    metadata: CoreMetadata::from(server_args.as_ref()),
                },
            ),
            generation_policy: crate::message::request::GenerationPolicy::from(
                server_args.as_ref(),
            ),
            server_args,
            workers: Default::default(),
            codec: Some(Arc::new(Words)),
            chat_formatter: Some(
                load_chat_formatter(
                    None,           /* config_file */
                    None,           /* model_path */
                    None,           /* model_type */
                    Some("chatml"), /* chat_template_arg */
                )
                .unwrap(),
            ),
        })
    }

    async fn call(path: &str, body: serde_json::Value) -> (StatusCode, serde_json::Value) {
        let app = routes().with_state(answering_state());
        let response = post_json(app, path, body).await;
        (response.status(), body_json(response).await)
    }

    #[tokio::test]
    async fn tokenize_keeps_ids_and_distinguishes_a_miss_from_a_failed_probe() {
        use crate::prequery::{Hit, controlled_probe};
        use std::time::Duration;

        let (probe, arrivals) = controlled_probe();
        let app = routes().with_state(answering_state_with_probe(Some(probe)));
        let launch = |path| tokio::spawn(post_json(app.clone(), path, json!({"prompt":"a bcd"})));
        let first = launch("/v1/tokenize");
        let next = || tokio::time::timeout(Duration::from_secs(3), arrivals.recv_async());
        let first_reply = next().await.unwrap().unwrap();
        let second = launch("/tokenize");
        let second_reply = next().await.unwrap().unwrap();
        assert!(!first.is_finished());
        second_reply.send(Hit::Unknown("error")).unwrap();
        first_reply.send(Hit::Known(0)).unwrap();

        for (request, status, tokens) in [(first, "ok", json!(0)), (second, "error", Value::Null)] {
            let response = request.await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let body = body_json(response).await;
            assert_eq!(body["tokens"], json!([0, 1, 3]));
            assert_eq!(body["count"], 3);
            assert_eq!(body["cache_tokens"], tokens);
            assert_eq!(
                body["cache_hit_info"],
                json!({"backend":"mooncake","scope":"l3","estimated":true,"status":status})
            );
        }
    }

    #[tokio::test]
    async fn tokenize_skips_ineligible_requests_and_respects_prompt_logprobs() {
        let (probe, arrivals) = crate::prequery::controlled_probe();
        let app = routes().with_state(answering_state_with_probe(Some(probe)));
        for input in [
            json!({"prompt":["a","b"]}),
            json!({"prompt":"a b","cache_salt":["private"]}),
            json!({"prompt":"a b","lora_path":"adapter"}),
        ] {
            let body = body_json(post_json(app.clone(), "/v1/tokenize", input).await).await;
            assert_eq!(body["cache_hit_info"]["status"], "unsupported");
            assert_eq!(body.get("cache_tokens"), Some(&Value::Null));
        }
        let echo = json!({"prompt":"a b","echo":true,"logprobs":0});
        let body = body_json(post_json(app.clone(), "/tokenize", echo).await).await;
        assert_eq!(body["cache_tokens"], 0);
        let detok = post_json(app, "/detokenize", json!({"tokens":[1,2]})).await;
        assert_eq!(detok.status(), StatusCode::OK);
        assert!(body_json(detok).await.get("cache_hit_info").is_none());
        assert!(arrivals.is_empty());
    }

    #[tokio::test]
    async fn tokenize_returns_python_response_shape() {
        for path in ["/v1/tokenize", "/tokenize"] {
            let (status, body) = call(path, json!({"model": "m", "prompt": "a bcd"})).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(
                body.to_string(),
                r#"{"tokens":[0,1,3],"count":3,"max_model_len":131072}"#
            );
        }
        let (_, body) = call(
            "/v1/tokenize",
            json!({"prompt": ["a", "bb cc"], "add_special_tokens": false}),
        )
        .await;
        assert_eq!(body["tokens"], json!([[1], [2, 2]]));
        assert_eq!(body["count"], json!([1, 2]));
        let (_, body) = call("/v1/tokenize", json!({"prompt": []})).await;
        assert_eq!((&body["tokens"], &body["count"]), (&json!([]), &json!([])));

        // `messages` render through the chat template, whose output keeps
        // its own specials: encoded without auto-added ones.
        let (status, body) = call(
            "/v1/tokenize",
            json!({"messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_ne!(body["tokens"][0], 0, "no auto BOS on a rendered template");
        assert_eq!(body["count"], body["tokens"].as_array().unwrap().len());
    }

    #[tokio::test]
    async fn detokenize_returns_python_response_shape() {
        for path in ["/v1/detokenize", "/detokenize"] {
            let (status, body) = call(path, json!({"tokens": [1, 2]})).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(body, json!({"text": "[1, 2] true"}));
        }
        let (_, body) = call(
            "/v1/detokenize",
            json!({"tokens": [[1], []], "skip_special_tokens": false}),
        )
        .await;
        assert_eq!(body, json!({"text": ["[1] false", "[] false"]}));
        let (_, body) = call("/v1/detokenize", json!({"tokens": []})).await;
        assert_eq!(body, json!({"text": ""}));
    }

    /// Bad bodies get Python's flat `ErrorResponse` with a 400.
    #[tokio::test]
    async fn invalid_requests_get_the_flat_python_error() {
        for (path, body) in [
            ("/v1/tokenize", json!({"model": "m"})),
            (
                "/v1/tokenize",
                json!({"prompt": "a", "messages": [{"role": "user", "content": "hi"}]}),
            ),
            ("/v1/tokenize", json!({"prompt": 3})),
            ("/v1/detokenize", json!({"tokens": [1, [2]]})),
            ("/v1/detokenize", json!({})),
        ] {
            let (status, error) = call(path, body.clone()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(error["object"], "error", "{body}");
            assert_eq!(error["type"], "Bad Request", "{body}");
            assert_eq!(error["code"], 400, "{body}");
            assert!(error["param"].is_null(), "{body}");
        }
        let (status, error) = call("/v1/tokenize", json!({"messages": []})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["type"], "BadRequestError");
    }

    #[tokio::test]
    async fn assistant_reasoning_alias_respects_explicit_content() {
        let state = answering_state();
        for (fields, expected) in [
            (json!({"reasoning":"alias"}), json!("alias")),
            (json!({"reasoning_content":"only"}), json!("only")),
            (
                json!({"reasoning":"same","reasoning_content":"same"}),
                json!("same"),
            ),
            (
                json!({"reasoning_content":"keep","reasoning":"drop"}),
                json!("keep"),
            ),
            (
                json!({"reasoning":"drop","reasoning_content":""}),
                json!(""),
            ),
            (
                json!({"reasoning":{"ignored":true},"reasoning_content":"keep"}),
                json!("keep"),
            ),
            (
                json!({"reasoning":"drop","reasoning_content":null}),
                Value::Null,
            ),
        ] {
            let mut message = fields;
            message["role"] = json!("assistant");
            message["content"] = json!("ok");
            let body = json!({"model":"m","messages":[message]});
            let parsed = parse_chat(&state, &body).unwrap();
            let assistant = serde_json::to_value(&parsed.request.messages[0]).unwrap();
            assert_eq!(assistant["reasoning_content"], expected, "{body}");
        }
        let invalid = json!({"model":"m","messages":[{
            "role":"assistant","content":"ok","reasoning":"fallback","reasoning_content":["bad"]
        }]});
        assert!(parse_chat(&state, &invalid).is_err());
    }

    #[tokio::test]
    async fn v41_reasoning_alias_matches_canonical_chat_and_tokenize() {
        use super::super::chat::prepare_chat;
        use super::super::test_utils::fast_codec;

        let mut state = answering_state();
        let inner = Arc::get_mut(&mut state).unwrap();
        inner.codec = Some(fast_codec("fastokens-segmented"));
        Arc::make_mut(&mut inner.server_args).tool_call_parser = Some("deepseekv41".into());
        inner.chat_formatter = Some(super::super::ChatFormatter::DeepSeek(
            sglang_processor::ChatFormatter::DeepSeekV41,
        ));
        let mut body = json!({
            "model":"m", "max_tokens":4, "reasoning":{"enabled":true},
            "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],
            "messages":[
                {"role":"user","content":"Hi"},
                {"role":"assistant","content":"","reasoning_content":"keep this",
                 "tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"a","content":"snow"}
            ]
        });
        let (canonical, _) = prepare_chat(&state, body.clone()).unwrap();
        let expected = canonical[0].input_ids.as_ref().unwrap();
        let mut empty = body.clone();
        empty["messages"][1]["reasoning_content"] = json!("");
        let (without, _) = prepare_chat(&state, empty).unwrap();
        assert_ne!(without[0].input_ids.as_ref(), Some(expected));

        body["messages"][1]["reasoning"] = json!("discard this other value");
        let (requests, _) = prepare_chat(&state, body.clone()).unwrap();
        assert_eq!(requests[0].input_ids.as_ref(), Some(expected));
        let response = post_json(routes().with_state(state), "/v1/tokenize", body).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(body_json(response).await["tokens"], json!(expected));
    }

    #[tokio::test]
    async fn aigate_count_and_pd_chat_use_identical_native_prompt_ids() {
        for formatter in [
            sglang_processor::ChatFormatter::DeepSeekV41,
            sglang_processor::ChatFormatter::DeepSeekV4(
                sglang_processor::DeepSeekV4Profile::Official,
            ),
        ] {
            assert_native_count_matches_generation(formatter).await;
        }
    }

    async fn assert_native_count_matches_generation(formatter: sglang_processor::ChatFormatter) {
        use super::super::chat::prepare_chat;
        let mut state = answering_state();
        let inner = Arc::get_mut(&mut state).unwrap();
        inner.chat_formatter = Some(super::super::ChatFormatter::DeepSeek(formatter));
        let args = Arc::get_mut(&mut inner.server_args);
        // The immutable model config is also held by the generation policy on some builds.
        if let Some(args) = args {
            args.bos_token_id = Some(0);
        }
        let body = json!({"model":"m", "messages":[{"role":"user","content":"中文 test"}],
            "rid":"client-17","bootstrap_host":"prefill","bootstrap_port":8998,"bootstrap_room":9007199254740993_i64,
            "bootstrap_pair_key":"pair-17","decode_tp_size":16,"data_parallel_rank":0,"disagg_prefill_dp_rank":0,"disagg_prefill_instance_id":"p-original",
            "min_tokens":2,"max_tokens":4,"ignore_eos":true});
        let response = post_json(
            routes().with_state(state.clone()),
            "/v1/tokenize",
            body.clone(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let counted = body_json(response).await;
        let (requests, _) = prepare_chat(&state, body.clone()).unwrap();
        let req = &requests[0];
        assert_eq!(req.rid.client_facing(), "client-17");
        assert_eq!(json!(req.input_ids), counted["tokens"]);
        assert_eq!(counted["count"], req.input_ids.as_ref().unwrap().len());
        assert_eq!(req.bootstrap_pair_key.as_deref(), Some("pair-17"));
        assert_eq!(
            req.disagg_prefill_instance_id.as_deref(),
            Some("p-original")
        );
        assert_eq!(
            (req.decode_tp_size, req.routed_dp_rank, req.bootstrap_room),
            (Some(16), Some(0), Some(9007199254740993))
        );
        assert_eq!(req.sampling_params.min_new_tokens, 2);
        assert!(req.sampling_params.ignore_eos);
        // DeepSeek's native body accepts Python tool history shapes and numeric effort.
        let mut history = body.clone();
        history["reasoning_effort"] = json!(0.33);
        history["messages"] = json!([
            {"role":"user","content":"Hi"},
            {"role":"assistant","content":"","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"a","content":[{"type":"text","text":"snow"}]}
        ]);
        let counted = post_json(
            routes().with_state(state.clone()),
            "/v1/tokenize",
            history.clone(),
        )
        .await;
        assert_eq!(counted.status(), StatusCode::OK);
        let (requests, _) = prepare_chat(&state, history).unwrap();
        assert_eq!(
            body_json(counted).await["tokens"],
            json!(requests[0].input_ids)
        );
        for (field, value) in [("data_parallel_rank", json!(1)), ("n", json!(2))] {
            let mut invalid = body.clone();
            invalid[field] = value;
            assert!(prepare_chat(&state, invalid).is_err());
        }
    }

    #[tokio::test]
    async fn fastokens_preserves_pd_and_image_counting_boundaries() {
        use super::super::chat::prepare_chat;
        use super::super::test_utils::fast_codec;
        for mode in ["default", "fastokens", "fastokens-segmented"] {
            let mut state = answering_state();
            let inner = Arc::get_mut(&mut state).unwrap();
            inner.codec = Some(fast_codec(mode));
            inner.chat_formatter = Some(super::super::ChatFormatter::DeepSeek(
                sglang_processor::ChatFormatter::DeepSeekV41,
            ));
            inner.server_args = Arc::new(ServerArgs {
                bos_token_id: Some(259),
                model_config: crate::message::config::ModelConfig {
                    is_multimodal: true,
                    ..Default::default()
                },
                ..Default::default()
            });
            inner.generation_policy =
                crate::message::request::GenerationPolicy::from(inner.server_args.as_ref());
            for thinking in [false, true] {
                let body = json!({"model":"m","max_tokens":4,
                    "messages":[{"role":"user","content":[
                        {"type":"text","text":"中文👩🏽‍💻<think>"},
                        {"type":"image_url","image_url":{"url":"https://example.invalid/1.png"}},
                        {"type":"image_url","image_url":{"url":"https://example.invalid/2.png"}}
                    ]},{"role":"assistant","content":"<｜begin▁of▁sentence｜>abc"}],
                    "continue_final_message":true, "chat_template_kwargs":{"thinking":thinking}});
                let response = post_json(
                    routes().with_state(state.clone()),
                    "/v1/tokenize",
                    body.clone(),
                )
                .await;
                assert_eq!(response.status(), StatusCode::OK);
                let counted = body_json(response).await;
                let (requests, _) = prepare_chat(&state, body).unwrap();
                let ids = requests[0].input_ids.as_ref().unwrap();
                assert_eq!(counted["tokens"], json!(ids));
                assert_eq!(counted["count"], ids.len());
                assert_eq!(ids.iter().filter(|&&id| id == 259).count(), 1);
                assert_eq!(ids.iter().filter(|&&id| id == 258).count(), 2);
                assert_eq!(
                    ids.iter().filter(|&&id| id == 256).count(),
                    usize::from(thinking) + usize::from(mode != "fastokens-segmented")
                );
                assert!(requests[0].mm.is_some());
            }
        }
    }

    /// Counting image placeholders must use exactly the generation renderer,
    /// without fetching the image or charging a generation slot.
    #[tokio::test]
    async fn aigate_image_count_matches_v41_generation_for_both_thinking_modes() {
        use super::super::chat::prepare_chat;
        let mut state = answering_state();
        let inner = Arc::get_mut(&mut state).unwrap();
        inner.chat_formatter = Some(super::super::ChatFormatter::DeepSeek(
            sglang_processor::ChatFormatter::DeepSeekV41,
        ));
        inner.server_args = Arc::new(ServerArgs {
            bos_token_id: Some(0),
            model_config: crate::message::config::ModelConfig {
                is_multimodal: true,
                ..Default::default()
            },
            ..Default::default()
        });
        inner.generation_policy =
            crate::message::request::GenerationPolicy::from(inner.server_args.as_ref());
        for thinking in [false, true] {
            let body = json!({"model":"m", "max_tokens":4,
                "messages":[{"role":"user","content":[
                    {"type":"text","text":"Describe this image"},
                    {"type":"image_url","image_url":{"url":"https://example.invalid/not-fetched.png"}}
                ]}], "chat_template_kwargs":{"thinking":thinking}});
            let response = post_json(
                routes().with_state(state.clone()),
                "/v1/tokenize",
                body.clone(),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let counted = body_json(response).await;
            let (requests, _) = prepare_chat(&state, body).unwrap();
            assert!(requests[0].mm.is_some());
            assert_eq!(counted["tokens"], json!(requests[0].input_ids));
        }
    }

    /// Slow response consumers keep their CPU leases; excess counting requests
    /// must expose retryable overload without entering the Scheduler.
    #[tokio::test]
    async fn utility_overload_has_retry_after_and_recovers_on_body_drop() {
        let app = routes().with_state(answering_state());
        let mut held = Vec::new();
        for _ in 0..ServerArgs::default().utility_capacity {
            let response = post_json(app.clone(), "/v1/tokenize", json!({"prompt":"hello"})).await;
            assert_eq!(response.status(), StatusCode::OK);
            held.push(response);
        }
        let response = post_json(app.clone(), "/v1/tokenize", json!({"prompt":"hello"})).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response.headers()[header::RETRY_AFTER], "1");
        assert_eq!(body_json(response).await["code"], 503);
        drop(held.pop());
        let response = post_json(app, "/v1/tokenize", json!({"prompt":"hello"})).await;
        assert_eq!(response.status(), StatusCode::OK);
    }
}
