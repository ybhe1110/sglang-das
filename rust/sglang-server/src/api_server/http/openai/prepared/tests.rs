use super::super::test_utils::{body_json, chunk, oneshot};
use super::*;
use crate::api_server::core::{CoreConfig, CoreHandle, CoreMetadata};
use crate::api_server::http::work::{Codec, HttpWorkers};
use crate::message::request::{GenerationPolicy, RequestKind};
use crate::tokenizer_manager::wiring::TmEvent;
use axum::body::{Body, to_bytes};
use std::sync::atomic::{AtomicUsize, Ordering};

mod identity;
mod ledger;

const KEY: &str = "test-only-credential-32-bytes-long";
const LEGACY_SIGNING_KEY: &str = "test-only-artifact-signing-key-32-bytes";

struct CountingCodec(AtomicUsize);
impl Codec for CountingCodec {
    fn encode(&self, text: &str, _: bool) -> Result<Vec<i64>, String> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(text.bytes().map(i64::from).collect())
    }
    fn decode(&self, _: &[u32], _: bool) -> Result<String, String> {
        panic!("unexpected decode")
    }
}

/// Resolve settings for the mock codec and formatter without reading model files.
/// Returns cached protocol identities derived from the supplied server defaults.
fn settings(args: &ServerArgs) -> PreparedConfig {
    let mut config = PreparedSettings::parse(
        &serde_json::to_vec(&json!({
            "profile":"test-v1",
            "bearer_token":KEY,
        }))
        .unwrap(),
        args,
    )
    .unwrap()
    .resolve(args, json!("mock-codec"));
    // Existing fixture coverage exercises the deprecated wire during its
    // explicit compatibility window. Production startup defaults this false.
    config.allow_v1 = true;
    config
}

fn fixture() -> (Arc<AppState>, Arc<CountingCodec>) {
    fixture_with_args(ServerArgs::default())
}

fn fixture_with_args(args: ServerArgs) -> (Arc<AppState>, Arc<CountingCodec>) {
    let (state, codec, rx) = fixture_with_intake(args);
    tokio::spawn(async move {
        while let Ok(TmEvent::Intake { request, admission }) = rx.recv_async().await {
            assert!(admission.try_accept());
            let RequestKind::Generate(g) = &request.kind else {
                panic!("not generation")
            };
            assert!(g.text.is_none());
            assert!(g.input_ids.as_ref().is_some_and(|v| !v.is_empty()));
            request
                .sink
                .try_send(chunk(request.rid.as_str(), "ok", true))
                .unwrap();
        }
    });
    (state, codec)
}

fn fixture_with_intake(
    mut args: ServerArgs,
) -> (Arc<AppState>, Arc<CountingCodec>, flume::Receiver<TmEvent>) {
    args.served_model_name = "model".into();
    let args = Arc::new(args);
    let (tx, rx) = flume::unbounded();
    let codec = Arc::new(CountingCodec(AtomicUsize::new(0)));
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
    let workers =
        HttpWorkers::with_prepared(&args, &[], &[], &[], &mut vec![], Some(settings(&args)))
            .unwrap();
    (
        Arc::new(AppState {
            core,
            dp_registry: None,
            generation_policy: GenerationPolicy::from(args.as_ref()),
            server_args: args,
            workers,
            codec: Some(codec.clone()),
            chat_formatter: Some(
                super::super::template_loader::load_chat_formatter(
                    None,
                    None,
                    None,
                    Some("chatml"),
                )
                .unwrap(),
            ),
        }),
        codec,
        rx,
    )
}

/// DSV4.1 prepared execution must reuse the exact IDs from the selected
/// encoder, even when user text contains a spelling reserved by the template.
#[tokio::test]
async fn v41_prepared_plan_matches_chat_and_rejects_mixed_encoders() {
    use super::super::{chat::prepare_chat, test_utils::fast_codec};

    let mut identities: Vec<(String, Vec<u8>)> = Vec::new();
    let body = json!({"model":"model", "max_tokens":4,
        "messages":[{"role":"user","content":"literal <think>"}],
        "chat_template_kwargs":{"thinking":false}});
    for mode in ["default", "fastokens", "fastokens-segmented"] {
        let (mut state, _) = fixture_with_args(ServerArgs {
            dsv41_prompt_encoder: mode.into(),
            bos_token_id: Some(259),
            ..Default::default()
        });
        let inner = Arc::get_mut(&mut state).unwrap();
        inner.codec = Some(fast_codec(mode));
        inner.chat_formatter = Some(super::super::ChatFormatter::DeepSeek(
            sglang_processor::ChatFormatter::DeepSeekV41,
        ));
        let (requests, _) = prepare_chat(&state, body.clone()).unwrap();
        let expected = requests[0].input_ids.as_ref().unwrap();
        assert_eq!(expected.contains(&256), mode != "fastokens-segmented");
        let plan = v2::build(
            &state,
            &serde_json::to_vec(&body).unwrap(),
            &HeaderMap::new(),
            100,
        )
        .unwrap();
        let inner = Arc::get_mut(&mut state).unwrap();
        inner.codec = None;
        let cfg = state.workers.prepared.as_ref().unwrap();
        let restore = |wire: &[u8]| {
            let exec = parse_execution_mode(&state, r#"{"rid":"target"}"#, true).unwrap();
            v2::restore(&state, wire, exec, 101)
        };
        assert_eq!(restore(&plan).unwrap().0.input_ids.as_ref(), Some(expected));
        for (fingerprint, previous) in &identities {
            assert_ne!(&cfg.fingerprint, fingerprint);
            assert_eq!(
                restore(previous).err().unwrap().status(),
                StatusCode::CONFLICT
            );
        }
        identities.push((cfg.fingerprint.clone(), plan));
    }
}

#[tokio::test]
async fn v2_reasoning_alias_preserves_v41_tool_history_ids() {
    use super::super::{chat::prepare_chat, test_utils::fast_codec};

    let (mut state, _) = fixture_with_args(ServerArgs {
        tool_call_parser: Some("deepseekv41".into()),
        dsv41_prompt_encoder: "fastokens-segmented".into(),
        ..Default::default()
    });
    let inner = Arc::get_mut(&mut state).unwrap();
    inner.codec = Some(fast_codec("fastokens-segmented"));
    inner.chat_formatter = Some(super::super::ChatFormatter::DeepSeek(
        sglang_processor::ChatFormatter::DeepSeekV41,
    ));
    let mut body = json!({
        "model":"model", "max_tokens":4, "chat_template_kwargs":{"thinking":true},
        "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],
        "messages":[
            {"role":"user","content":"Hi"},
            {"role":"assistant","content":"","reasoning_content":"keep this",
             "tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"a","content":"snow"}
        ]
    });
    let (expected, _) = prepare_chat(&state, body.clone()).unwrap();
    body["messages"][1]["reasoning"] = json!("discard");
    let source = serde_json::to_vec(&body).unwrap();
    let plan = v2::build(&state, &source, &HeaderMap::new(), 100).unwrap();
    Arc::get_mut(&mut state).unwrap().codec = None;
    let exec = parse_execution_mode(&state, r#"{"rid":"target"}"#, true).unwrap();
    let (request, _, _) = v2::restore(&state, &plan, exec, 101).unwrap();
    assert_eq!(request.input_ids, expected[0].input_ids);
}

fn chat(stream: bool) -> Vec<u8> {
    serde_json::to_vec(
        &json!({"model":"model", "messages":[{"role":"user", "content":"你好 world"}],
        "stream":stream, "stream_options":{"include_usage":true}, "stop":"STOP", "max_tokens":16}),
    )
    .unwrap()
}

fn request(path: &str, mime: &str, body: Vec<u8>, execution: Option<&str>) -> Request {
    let mut b = Request::builder()
        .method("POST")
        .uri(path)
        .header(header::CONTENT_TYPE, mime)
        .header(header::AUTHORIZATION, format!("Bearer {KEY}"));
    if let Some(e) = execution {
        b = b.header("x-sglang-execution", e);
    }
    b.body(Body::from(body)).unwrap()
}

// Synchronize inside encoding, not before HTTP admission: a serial implementation
// cannot produce both arrival notifications while the first encode is blocked.
struct GatedCodec {
    inner: Arc<CountingCodec>,
    started: flume::Sender<std::thread::ThreadId>,
    release: flume::Receiver<()>,
}

impl Codec for GatedCodec {
    fn encode(&self, text: &str, special: bool) -> Result<Vec<i64>, String> {
        if text.contains("parallel-input-") {
            self.started.send(std::thread::current().id()).unwrap();
            self.release
                .recv_timeout(Duration::from_secs(10))
                .map_err(|e| e.to_string())?;
        }
        self.inner.encode(text, special)
    }

    fn decode(&self, ids: &[u32], special: bool) -> Result<String, String> {
        self.inner.decode(ids, special)
    }
}

fn gated_prompt(
    workers: usize,
) -> (
    Arc<AppState>,
    flume::Receiver<std::thread::ThreadId>,
    flume::Sender<()>,
) {
    let (mut state, inner) = fixture_with_args(ServerArgs {
        tokenizer_worker_num: 1,
        rust_prompt_prepare_workers: Some(workers),
        rust_prompt_prepare_capacity: Some(2),
        ..Default::default()
    });
    let (started, arrivals) = flume::unbounded();
    let (release, wait) = flume::unbounded();
    Arc::get_mut(&mut state).unwrap().codec = Some(Arc::new(GatedCodec {
        inner,
        started,
        release: wait,
    }));
    (state, arrivals, release)
}

fn parallel_source(id: usize) -> Vec<u8> {
    let mut body: Value = serde_json::from_slice(&chat(false)).unwrap();
    body["messages"][0]["content"] = json!(format!("parallel-input-{id}"));
    serde_json::to_vec(&body).unwrap()
}

fn prompt_request(id: usize) -> Request {
    request(
        "/internal/v1/chat/prepare",
        "application/json",
        parallel_source(id),
        None,
    )
}

#[tokio::test]
async fn parallel_prompt_encoding_is_isolated_and_preserves_single_worker_ids() {
    let (reference, _) = fixture();
    let (state, arrivals, release) = gated_prompt(2);
    let app = routes().with_state(state.clone());
    let tasks = [0, 1].map(|id| tokio::spawn(oneshot(app.clone(), prompt_request(id))));
    let (first, second) = tokio::time::timeout(Duration::from_secs(3), async {
        (
            arrivals.recv_async().await.unwrap(),
            arrivals.recv_async().await.unwrap(),
        )
    })
    .await
    .expect("both prompt workers must enter the tokenizer concurrently");
    assert_ne!(first, second);
    let full = oneshot(app.clone(), prompt_request(2)).await;
    assert_eq!(full.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(full.headers()[header::RETRY_AFTER], "1");
    assert_eq!(body_json(full).await["error"]["code"], "overloaded");
    release.send(()).unwrap();
    release.send(()).unwrap();

    let mut held = Vec::new();
    for (id, task) in tasks.into_iter().enumerate() {
        let response = task.await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), MAX_ARTIFACT).await.unwrap();
        let now = unix_seconds();
        let cfg = state.workers.prepared.as_ref().unwrap();
        let (_, ids) = decode_artifact(cfg, &bytes, now).unwrap();
        let source = parallel_source(id);
        let expected = make_artifact(&reference, &source, now).unwrap();
        let (_, expected_ids) = decode_artifact(cfg, &expected, now).unwrap();
        assert_eq!(ids, expected_ids);
        held.push(bytes);
    }
    // Both response bodies still own their slots even after encoding finished.
    assert_eq!(
        oneshot(app.clone(), prompt_request(3)).await.status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    drop(held);
    release.send(()).unwrap();
    assert_eq!(
        oneshot(app, prompt_request(4)).await.status(),
        StatusCode::OK
    );
}

#[tokio::test]
async fn cancelled_prompt_skips_queued_encoding_and_running_work_stays_charged() {
    let (state, arrivals, release) = gated_prompt(1);
    let running = tokio::spawn(prepare(State(state.clone()), prompt_request(0)));
    tokio::time::timeout(Duration::from_secs(3), arrivals.recv_async())
        .await
        .unwrap()
        .unwrap();
    let mut queued = Box::pin(prepare(State(state.clone()), prompt_request(1)));
    assert!(futures::poll!(&mut queued).is_pending());
    running.abort();
    assert!(running.await.unwrap_err().is_cancelled());
    // The worker cannot stop an in-progress encode on client disconnect.
    assert_eq!(
        prepare(State(state.clone()), prompt_request(2))
            .await
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    drop(queued);
    release.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while !state
            .workers
            .metrics(0)
            .contains("sglang:rust_http_in_flight{lane=\"prompt\",dp_rank=\"0\"} 0")
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(
        arrivals.is_empty(),
        "cancelled queued prompt reached encoding"
    );
    release.send(()).unwrap();
    assert_eq!(
        prepare(State(state), prompt_request(3)).await.status(),
        StatusCode::OK
    );
}

#[tokio::test]
async fn prepares_once_and_both_consumers_preserve_ids_sampling_and_stops() {
    let (mut state, codec) = fixture();
    let source = chat(false);
    let artifact = make_artifact(&state, &source, 1000).unwrap();
    let after_prepare = codec.0.load(Ordering::Relaxed);
    assert!(after_prepare > 0);
    let cfg = state.workers.prepared.as_ref().unwrap();
    let (_, ids) = decode_artifact(cfg, &artifact, 1001).unwrap();
    assert!(!ids.is_empty());
    // Consumers must work without HTTP rendering/encoding support at all.
    let consumer = Arc::get_mut(&mut state).unwrap();
    consumer.chat_formatter = None;
    consumer.codec = None;
    for rid in ["prefill", "decode"] {
        let (g, _, _) = consume(
            &state,
            &artifact,
            &json!({"rid":rid, "bootstrap_host":"127.0.0.1",
            "bootstrap_port":8998, "bootstrap_room":9007199254740993_i64,
            "bootstrap_pair_key":"same-pair"})
            .to_string(),
            1001,
        )
        .unwrap();
        assert!(g.text.is_none());
        assert_eq!(g.input_ids.as_ref().unwrap(), &ids);
        assert_eq!(g.bootstrap_room, Some(9007199254740993));
        assert_eq!(g.sampling_params.max_new_tokens, Some(16));
        assert!(g.sampling_params.stop_strs.contains(&"STOP".into()));
        assert!(g.sampling_params.stop_strs.contains(&"<|im_end|>".into()));
    }
    assert_eq!(codec.0.load(Ordering::Relaxed), after_prepare);
}

#[tokio::test]
async fn binary_http_preserves_unary_and_sse_chat_responses() {
    let (state, codec) = fixture_with_args(ServerArgs {
        weight_version: Some("v77".into()),
        ..Default::default()
    });
    let app = routes().with_state(state);
    for stream in [false, true] {
        let response = oneshot(
            app.clone(),
            request(
                "/internal/v1/chat/prepare",
                "application/json",
                {
                    let mut body: Value = serde_json::from_slice(&chat(stream)).unwrap();
                    body["stream_options"]["continuous_usage_stats"] = stream.into();
                    serde_json::to_vec(&body).unwrap()
                },
                None,
            ),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], MIME);
        let artifact = to_bytes(response.into_body(), MAX_ARTIFACT)
            .await
            .unwrap()
            .to_vec();
        let calls = codec.0.load(Ordering::Relaxed);
        let response = oneshot(
            app.clone(),
            request(
                "/internal/v1/chat/completions/prepared",
                MIME,
                artifact,
                Some(r#"{"rid":"attempt-1"}"#),
            ),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(codec.0.load(Ordering::Relaxed), calls);
        if stream {
            let bytes = to_bytes(response.into_body(), 65536).await.unwrap();
            let text = std::str::from_utf8(&bytes).unwrap();
            assert!(text.contains("data: [DONE]"));
            assert!(text.contains("\"content\":\"ok\""));
            let content = text
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter_map(|s| serde_json::from_str::<Value>(s).ok())
                .find(|f| f["choices"][0]["delta"]["content"] == "ok")
                .unwrap();
            assert_eq!(content["id"], "attempt-1");
            assert_eq!(content["choices"][0]["matched_stop"], "</s>");
            assert_eq!(content["usage"]["reasoning_tokens"], 0);
            assert_eq!(content["usage"]["completion_tokens"], 1);
            assert!(text.contains("\"choices\":[]"));
        } else {
            let body = body_json(response).await;
            assert_eq!(body["id"], "attempt-1");
            assert_eq!(body["choices"][0]["message"]["content"], "ok");
            assert_eq!(body["metadata"]["weight_version"], "v77");
            assert_eq!(body["choices"][0]["matched_stop"], "</s>");
        }
    }
}

#[tokio::test]
async fn rejects_corruption_expiry_fingerprint_and_invalid_lengths_before_admission() {
    let (state, _) = fixture();
    let artifact = make_artifact(&state, &chat(false), 1000).unwrap();
    let cfg = state.workers.prepared.as_ref().unwrap();
    for offset in [0, 8, 12, 16] {
        let mut broken = artifact.clone();
        broken[offset] ^= 1;
        assert!(decode_artifact(cfg, &broken, 1001).is_err());
    }
    for end in [0, 8, 15, 16, artifact.len() - 1] {
        assert!(decode_artifact(cfg, &artifact[..end], 1001).is_err());
    }
    let mut extra = artifact.clone();
    extra.push(0);
    assert!(decode_artifact(cfg, &extra, 1001).is_err());
    assert!(decode_artifact(cfg, &artifact, 999).is_err());
    assert!(decode_artifact(cfg, &artifact, 1300).is_err());
    let mut other = settings(&state.server_args);
    other.fingerprint = "different".into();
    assert_eq!(
        decode_artifact(&other, &artifact, 1001)
            .err()
            .unwrap()
            .status(),
        StatusCode::CONFLICT
    );
}

#[tokio::test]
async fn foreign_reply_schema_is_a_conflict_before_strict_decoding() {
    let (state, codec, rx) = fixture_with_intake(ServerArgs::default());
    let app = super::super::routes().with_state(state.clone());
    for version in [1, 2] {
        let (mime, magic, wire, malformed) = if version == 1 {
            (
                MIME,
                MAGIC,
                make_artifact(&state, &chat(false), unix_seconds()).unwrap(),
                400,
            )
        } else {
            (
                v2::MIME,
                b"SGLPP002",
                v2::build(&state, &chat(false), &HeaderMap::new(), unix_seconds()).unwrap(),
                502,
            )
        };
        let before = codec.0.load(Ordering::Relaxed);
        let (metadata, _) = decode_wire(&wire, magic).unwrap();
        let mut plan: Value = serde_json::from_slice(metadata).unwrap();
        let reply = if version == 1 {
            &mut plan["reply"]
        } else {
            &mut plan["reply"]["Processor"]
        };
        assert!(reply.is_object());
        reply["future_reply_option"] = true.into();
        let mut foreign = plan.clone();
        foreign["fingerprint"] = "other-build".into();
        for (value, expected) in [(foreign, 409), (plan, malformed), (json!({}), malformed)] {
            let artifact = encode_wire(magic, &value, &[1, 2]).unwrap();
            let res = oneshot(
                app.clone(),
                request(
                    "/internal/v1/chat/completions/prepared",
                    mime,
                    artifact,
                    Some(r#"{"rid":"mixed"}"#),
                ),
            )
            .await;
            assert_eq!(
                res.status(),
                expected,
                "v{version}: {:?}",
                body_json(res).await
            );
            assert!(rx.is_empty());
            assert_eq!(codec.0.load(Ordering::Relaxed), before);
        }
    }
}

/// A rolling deployment must never execute an artifact signed with the
/// previous semantic protocol generation. The fingerprint check must reject
/// it before admission on both wire formats.
#[tokio::test]
async fn mixed_prepared_schema_generations_fail_closed_before_admission() {
    let (state, codec, rx) = fixture_with_intake(ServerArgs::default());
    let app = super::super::routes().with_state(state.clone());
    let capabilities = oneshot(
        app.clone(),
        Request::get("/internal/v1/chat/capabilities")
            .header(header::AUTHORIZATION, format!("Bearer {KEY}"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    let capabilities = body_json(capabilities).await;
    assert_eq!(capabilities["schema"], PREPARED_V1_SCHEMA);
    assert_eq!(capabilities["prepared_v2"]["schema"], PREPARED_V2_SCHEMA);
    assert_eq!(PREPARED_V1_SCHEMA, "sglang-prepared-text-chat-v1.7");
    assert_eq!(PREPARED_V2_SCHEMA, "chat-plan-v2.6");

    for version in [1, 2] {
        let (mime, magic, wire) = if version == 1 {
            (
                MIME,
                MAGIC,
                make_artifact(&state, &chat(false), unix_seconds()).unwrap(),
            )
        } else {
            (
                v2::MIME,
                b"SGLPP002",
                v2::build(&state, &chat(false), &HeaderMap::new(), unix_seconds()).unwrap(),
            )
        };
        let (metadata, _) = decode_wire(&wire, magic).unwrap();
        let mut legacy: Value = serde_json::from_slice(metadata).unwrap();
        legacy["fingerprint"] = format!(
            "legacy-{}",
            if version == 1 {
                "sglang-prepared-text-chat-v1.5"
            } else {
                "chat-plan-v2.4"
            }
        )
        .into();
        let artifact = encode_wire(magic, &legacy, &[1, 2]).unwrap();
        let before = codec.0.load(Ordering::Relaxed);
        let response = oneshot(
            app.clone(),
            request(
                "/internal/v1/chat/completions/prepared",
                mime,
                artifact,
                Some(r#"{"rid":"legacy-schema"}"#),
            ),
        )
        .await;
        assert_eq!(response.status(), StatusCode::CONFLICT, "v{version}");
        assert!(rx.is_empty());
        assert_eq!(codec.0.load(Ordering::Relaxed), before);
    }
}

/// Check unsupported chat and execution fields and the target context limit.
/// Takes no input and asserts that only admissible requests reach encoding or execution.
#[tokio::test]
async fn rejects_unsupported_semantics_and_context_overflow() {
    let (mut state, codec) = fixture();
    for (key, value) in [
        ("tools", json!([])),
        ("logprobs", json!(true)),
        ("n", json!(2)),
        ("input_ids", json!([1])),
    ] {
        let mut raw: Value = serde_json::from_slice(&chat(false)).unwrap();
        raw[key] = value;
        assert!(make_artifact(&state, &serde_json::to_vec(&raw).unwrap(), 1000).is_err());
    }
    assert_eq!(codec.0.load(Ordering::Relaxed), 0);
    let artifact = make_artifact(&state, &chat(false), 1000).unwrap();
    for execution in [
        r#"{"rid":"a","bootstrap_host":"p"}"#,
        r#"{"rid":"a","routed_dp_rank":2}"#,
        r#"{"rid":"a","temperature":1}"#,
    ] {
        assert!(consume(&state, &artifact, execution, 1001).is_err());
    }
    Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().server_args)
        .unwrap()
        .model_config
        .context_len = 8;
    assert!(consume(&state, &artifact, r#"{"rid":"a"}"#, 1001).is_err());
    // Preparation precedes bucket selection, even on a PD worker with a small window.
    Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().server_args)
        .unwrap()
        .disaggregation_mode = crate::message::config::DisaggregationMode::Prefill;
    assert!(make_artifact(&state, &chat(false), 1000).is_ok());
}

#[tokio::test]
async fn invalid_ids_are_rejected_before_admission() {
    let (state, _) = fixture();
    let cfg = state.workers.prepared.as_ref().unwrap();
    let artifact = make_artifact(&state, &chat(false), 1000).unwrap();
    let (meta, mut ids) = decode_artifact(cfg, &artifact, 1001).unwrap();
    ids[0] = state.server_args.model_config.vocab_size as i64;
    let invalid = encode_artifact(&meta, &ids).unwrap();
    assert!(consume(&state, &invalid, r#"{"rid":"a"}"#, 1001).is_err());
}

#[tokio::test]
async fn wire_ids_are_fixed_width_little_endian_and_feature_is_opt_in() {
    let (mut state, _) = fixture();
    let cfg = state.workers.prepared.as_ref().unwrap();
    let artifact = make_artifact(&state, &chat(false), 1000).unwrap();
    let (meta, _) = decode_artifact(cfg, &artifact, 1001).unwrap();
    let wire = encode_artifact(&meta, &[0x01020304, u32::MAX as i64]).unwrap();
    assert_eq!(&wire[wire.len() - 8..], &[4, 3, 2, 1, 255, 255, 255, 255]);
    assert_eq!(
        decode_artifact(cfg, &wire, 1001).unwrap().1,
        vec![0x01020304, u32::MAX as i64]
    );
    Arc::get_mut(&mut state).unwrap().workers.prepared = None;
    assert_eq!(
        oneshot(
            routes().with_state(state),
            request(
                "/internal/v1/chat/prepare",
                "application/json",
                chat(false),
                None
            )
        )
        .await
        .status(),
        StatusCode::NOT_FOUND
    );
}

#[test]
fn config_identity_tracks_semantics_but_not_context_buckets() {
    let mut args = ServerArgs {
        served_model_name: "model".into(),
        ..Default::default()
    };
    let original = settings(&args).fingerprint;
    args.model_config.context_len *= 2;
    assert_eq!(settings(&args).fingerprint, original);
    args.reasoning_parser = Some("deepseek-v4".into());
    assert_ne!(settings(&args).fingerprint, original);
}

#[tokio::test]
async fn sampling_wire_is_symmetric_and_matches_normal_chat() {
    let (state, _) = fixture();
    for temperature in [0.0, 0.7] {
        let mut raw: Value = serde_json::from_slice(&chat(false)).unwrap();
        raw["temperature"] = json!(temperature);
        raw["seed"] = json!(42);
        raw["min_tokens"] = json!(2);
        raw["ignore_eos"] = json!(true);
        raw["frequency_penalty"] = json!(0.25);
        let (mut native, _) = super::super::chat::prepare_chat(&state, raw.clone()).unwrap();
        let expected = native.pop().unwrap().sampling_params;
        // The old code serializes this asymmetric type and then refuses its own
        // stop_strs/is_normalized fields. Do not weaken its public deserializer.
        assert!(
            serde_json::from_value::<SamplingParams>(serde_json::to_value(&expected).unwrap())
                .is_err()
        );
        let artifact = make_artifact(&state, &serde_json::to_vec(&raw).unwrap(), 1000).unwrap();
        let (g, _, _) = consume(&state, &artifact, r#"{"rid":"sample"}"#, 1001).unwrap();
        assert_eq!(g.sampling_params, expected);
    }
}

/// Verify v1 discovery and execution agree on the target's seven reserved tokens.
#[tokio::test]
async fn capabilities_report_reserved_tokens_and_consumer_enforces_them() {
    let (mut state, _) = fixture();
    let artifact = make_artifact(&state, &chat(false), 1000).unwrap();
    let (_, ids) =
        decode_artifact(state.workers.prepared.as_ref().unwrap(), &artifact, 1001).unwrap();
    let args = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().server_args).unwrap();
    args.num_reserved_tokens = 7;
    args.model_config.context_len = ids.len() as u64 + 16 + 6;
    let (g, _, _) = consume(&state, &artifact, r#"{"rid":"reserved"}"#, 1001).unwrap();
    assert_eq!(g.sampling_params.max_new_tokens, Some(15));
    assert_eq!(g.input_ids.as_ref(), Some(&ids));
    let response = oneshot(
        routes().with_state(state),
        Request::builder()
            .method("GET")
            .uri("/internal/v1/chat/capabilities")
            .header(header::AUTHORIZATION, format!("Bearer {KEY}"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["num_reserved_tokens"], 7);
    assert_eq!(body["context_length"], ids.len() as u64 + 16 + 6);
}

#[tokio::test]
async fn prepared_defaults_to_v2_and_rejects_v1_without_compatibility_mode() {
    let (mut state, _) = fixture();
    Arc::get_mut(&mut state).unwrap().workers.prepared.as_mut().unwrap().allow_v1 = false;
    let artifact = make_artifact(&state, &chat(false), unix_seconds()).unwrap();
    let app = routes().with_state(state);

    let capabilities = oneshot(
        app.clone(),
        Request::get("/internal/v1/chat/capabilities")
            .header(header::AUTHORIZATION, format!("Bearer {KEY}"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    let capabilities = body_json(capabilities).await;
    assert_eq!(capabilities["version"], 2);
    assert_eq!(capabilities["schema"], PREPARED_V2_SCHEMA);
    assert_eq!(capabilities["media_type"], v2::MIME);
    assert!(capabilities["prepared_v1"].is_null());

    let v1 = Request::post("/internal/v1/chat/prepare")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::ACCEPT, MIME)
        .header(header::AUTHORIZATION, format!("Bearer {KEY}"))
        .body(Body::from(chat(false)))
        .unwrap();
    let response = oneshot(app.clone(), v1).await;
    assert_eq!(response.status(), StatusCode::NOT_ACCEPTABLE);
    assert!(
        body_json(response).await["error"]["message"]
            .as_str()
            .unwrap()
            .contains(v2::MIME)
    );

    let v1_exec = Request::post("/internal/v1/chat/completions/prepared")
        .header(header::CONTENT_TYPE, MIME)
        .header(header::AUTHORIZATION, format!("Bearer {KEY}"))
        .header("x-sglang-execution", r#"{"rid":"v1-disabled"}"#)
        .body(Body::from(artifact))
        .unwrap();
    assert_eq!(
        oneshot(app.clone(), v1_exec).await.status(),
        StatusCode::NOT_ACCEPTABLE
    );

    let v2 = Request::post("/internal/v1/chat/prepare")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::ACCEPT, v2::MIME)
        .header(header::AUTHORIZATION, format!("Bearer {KEY}"))
        .body(Body::from(chat(false)))
        .unwrap();
    assert_eq!(oneshot(app, v2).await.status(), StatusCode::OK);
}

/// Verify that the mock listener normalizes object ordering but preserves arrays
/// and sampling defaults. Takes no input and asserts identity comparisons.
#[test]
fn fingerprint_is_independent_of_nested_object_order() {
    let mut a = ServerArgs {
        served_model_name: "model".into(),
        ..Default::default()
    };
    let mut b = a.clone();
    a.default_chat_template_kwargs =
        serde_json::from_str(r#"{"z":1,"a":{"y":true,"x":[1,2]}}"#).unwrap();
    b.default_chat_template_kwargs =
        serde_json::from_str(r#"{"a":{"x":[1,2],"y":true},"z":1}"#).unwrap();
    assert_eq!(settings(&a).fingerprint, settings(&b).fingerprint);
    b.default_chat_template_kwargs.get_mut("a").unwrap()["x"] = json!([2, 1]);
    assert_ne!(settings(&a).fingerprint, settings(&b).fingerprint);
    b = a.clone();
    b.model_config.default_sampling_params.temperature = Some(0.3);
    assert_ne!(settings(&a).fingerprint, settings(&b).fingerprint);
}

#[tokio::test]
async fn streaming_submission_failure_is_http_503_not_a_successful_sse() {
    let (mut state, _) = fixture();
    let artifact = make_artifact(&state, &chat(true), unix_seconds()).unwrap();
    Arc::get_mut(&mut state).unwrap().core = super::super::test_utils::frontend_closed();
    let response = oneshot(
        routes().with_state(state),
        request(
            "/internal/v1/chat/completions/prepared",
            MIME,
            artifact,
            Some(r#"{"rid":"closed"}"#),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body_json(response).await["error"]["code"], 503);
}

#[tokio::test]
async fn blocked_submission_times_out_and_unregisters_its_cancellation_owner() {
    let mut state = metrics_fixture();
    let artifact = make_artifact(&state, &chat(true), 1000).unwrap();
    let (tx, rx) = flume::bounded(1);
    Arc::get_mut(&mut state).unwrap().core = CoreHandle::new(
        tx,
        flume::unbounded().0,
        CoreConfig {
            response_capacity: 8,
            response_activity: Default::default(),
            startup_ready: true,
            is_disaggregation: false,
            mm_limits: Default::default(),
            media_url_policy: Default::default(),
            metadata: CoreMetadata::from(state.server_args.as_ref()),
        },
    );
    let (first, _, _) = consume(&state, &artifact, r#"{"rid":"first"}"#, 1001).unwrap();
    let _first_call = state.core.generate(first).await.unwrap();
    assert_eq!(rx.len(), 1);
    let (blocked, _, _) = consume(&state, &artifact, r#"{"rid":"blocked"}"#, 1001).unwrap();
    let ticket = state.core.reserve_generation(blocked.rid.clone(), None);
    let response = admit(&state, blocked, ticket, Duration::from_millis(1))
        .await
        .err()
        .unwrap();
    assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
    assert!(
        !state.core.abort(Some("blocked")),
        "timed-out generation remained registered"
    );
    assert_eq!(rx.len(), 1, "timed-out request reached intake");
    check_outcome(&state, "error", false);
}

/// Exercise both protocol versions without an HTTP credential or signing key.
#[tokio::test]
async fn omitted_bearer_and_artifact_key_allow_prepared_routes() {
    let (mut state, codec) = fixture();
    let raw = json!({
        "profile":"test-v1",
        "artifact_key": LEGACY_SIGNING_KEY,
        "key_id": "legacy-key",
    });
    let mut cfg = PreparedSettings::parse(&serde_json::to_vec(&raw).unwrap(), &state.server_args)
        .unwrap()
        .resolve(&state.server_args, json!("mock-codec"));
    assert!(cfg.bearer_token.is_none());
    cfg.allow_v1 = true;
    // Minimal config without profile/artifact_key/key_id is also valid.
    let minimal = PreparedSettings::parse(b"{}", &state.server_args)
        .unwrap()
        .resolve(&state.server_args, json!("mock-codec"));
    assert_eq!(minimal.profile, "default");
    // Clients may still send the old credential during a rolling migration.
    let mut legacy = HeaderMap::new();
    legacy.insert(header::AUTHORIZATION, "Bearer old".parse().unwrap());
    assert!(cfg.authenticate(&legacy));
    let protected = state.workers.prepared.as_ref().unwrap();
    assert_eq!(cfg.fingerprint, protected.fingerprint);
    assert_eq!(cfg.v2_fingerprint, protected.v2_fingerprint);
    Arc::get_mut(&mut state).unwrap().workers.prepared = Some(cfg);
    let app = routes().with_state(state);
    let caps = Request::get("/internal/v1/chat/capabilities")
        .body(Body::empty())
        .unwrap();
    let caps = body_json(oneshot(app.clone(), caps).await).await;
    assert_eq!(caps["version"], 1);
    assert_eq!(caps["schema"], PREPARED_V1_SCHEMA);
    assert_eq!(caps["media_type"], MIME);
    assert!(caps["prepared_v1"]["deprecated"].as_bool().unwrap());
    assert_eq!(
        caps["prepared_v1"]["compatibility_env"],
        "SGLANG_ENABLE_RUST_PREPARED_CHAT_V1"
    );
    for (mime, rid) in [(MIME, "no-bearer-v1"), (v2::MIME, "no-bearer-v2")] {
        let prep = Request::post("/internal/v1/chat/prepare")
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::ACCEPT, mime)
            .body(Body::from(chat(false)))
            .unwrap();
        let res = oneshot(app.clone(), prep).await;
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.headers()[header::CONTENT_TYPE], mime);
        assert!(!res.headers().contains_key("x-sglang-cache-hint"));
        assert!(!res.headers().contains_key("x-cache-status"));
        assert!(!res.headers().contains_key("x-cache-hit-tokens"));
        let wire = to_bytes(res.into_body(), MAX_ARTIFACT).await.unwrap();
        let calls = codec.0.load(Ordering::Relaxed);
        let exec = Request::post("/internal/v1/chat/completions/prepared")
            .header(header::CONTENT_TYPE, mime)
            .header("x-sglang-execution", json!({"rid":rid}).to_string())
            .body(Body::from(wire))
            .unwrap();
        let res = oneshot(app.clone(), exec).await;
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(
            body_json(res).await["choices"][0]["message"]["content"],
            "ok"
        );
        assert_eq!(codec.0.load(Ordering::Relaxed), calls);
    }
}

/// Check the existing token-protected and disabled configurations on all
/// three routes. Takes no input and asserts rejection before request processing.
#[tokio::test]
async fn prepared_routes_enforce_explicit_bearer_and_feature_gate() {
    for enabled in [true, false] {
        let (mut state, codec) = fixture();
        if !enabled {
            Arc::get_mut(&mut state).unwrap().workers.prepared = None;
        }
        let app = routes().with_state(state);
        for auth in [None, Some("Bearer wrong"), Some("Basic wrong")] {
            for (mut req, body) in [
                (
                    Request::get("/internal/v1/chat/capabilities"),
                    Body::empty(),
                ),
                (
                    Request::post("/internal/v1/chat/prepare")
                        .header(header::CONTENT_TYPE, "application/json"),
                    Body::from(chat(false)),
                ),
                (
                    Request::post("/internal/v1/chat/completions/prepared"),
                    Body::empty(),
                ),
            ] {
                if let Some(value) = auth {
                    req = req.header(header::AUTHORIZATION, value);
                }
                let res = oneshot(app.clone(), req.body(body).unwrap()).await;
                assert_eq!(
                    res.status(),
                    if enabled {
                        StatusCode::UNAUTHORIZED
                    } else {
                        StatusCode::NOT_FOUND
                    }
                );
            }
        }
        assert_eq!(codec.0.load(Ordering::Relaxed), 0);
    }
}

/// Verify that invalid explicit credentials fail closed.
#[test]
fn credentials_must_be_header_safe() {
    let args = ServerArgs::default();
    for token in [
        Value::Null,
        json!(false),
        json!(""),
        json!("short"),
        json!(" ".repeat(32)),
        json!("\n".repeat(32)),
    ] {
        let bytes = serde_json::to_vec(&json!({"profile":"test", "bearer_token":token})).unwrap();
        assert!(PreparedSettings::parse(&bytes, &args).is_err());
    }
    let mut raw = json!({"profile":"test"});
    assert!(PreparedSettings::parse(&serde_json::to_vec(&raw).unwrap(), &args).is_ok());
    // A misspelled credential must not silently disable authentication.
    raw["bearer_tokne"] = json!(KEY);
    assert!(PreparedSettings::parse(&serde_json::to_vec(&raw).unwrap(), &args).is_err());
    let cfg = settings(&args);
    let mut headers = HeaderMap::new();
    headers.insert(
        header::AUTHORIZATION,
        format!("Bearer {KEY}").parse().unwrap(),
    );
    assert!(cfg.authenticate(&headers));
    headers.insert(
        header::AUTHORIZATION,
        format!("Bearer {LEGACY_SIGNING_KEY}").parse().unwrap(),
    );
    assert!(!cfg.authenticate(&headers));
}

#[tokio::test]
async fn binary_ingress_enforces_media_type_and_upload_limit() {
    let (state, _) = fixture();
    let app = routes().with_state(state);
    let path = "/internal/v1/chat/completions/prepared";
    let wrong = request(path, "application/json", vec![], Some(r#"{"rid":"a"}"#));
    assert_eq!(
        oneshot(app.clone(), wrong).await.status(),
        StatusCode::BAD_REQUEST
    );
    let mut large = request(path, MIME, vec![], Some(r#"{"rid":"a"}"#));
    large.headers_mut().insert(
        header::CONTENT_LENGTH,
        (MAX_ARTIFACT + 1).to_string().parse().unwrap(),
    );
    assert_eq!(
        oneshot(app, large).await.status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
}

#[tokio::test]
async fn direct_rank_prepare_is_route_independent_and_execution_uses_slim_pd_header() {
    use crate::message::config::DisaggregationMode;
    let (mut state, codec) = fixture();
    let s = Arc::get_mut(&mut state).unwrap();
    let args = Arc::make_mut(&mut s.server_args);
    let mut routing = crate::utils::load_stream::tests::config(
        "127.0.0.1:30000".parse().unwrap(),
        "127.0.0.1:31000".parse().unwrap(),
    );
    routing.identity.role = "prefill".into();
    args.disaggregation_mode = DisaggregationMode::Prefill;
    args.deployment_info.dp_rank = Some(0);
    args.routing = Some(routing);
    let context = args.model_config.context_len;
    args.model_config.context_len = 1;
    // Prepare must not require P/D selection or fit the preparation host's bucket.
    let artifact = make_artifact(&state, &chat(false), 1000).unwrap();
    let after_prepare = codec.0.load(Ordering::Relaxed);
    Arc::make_mut(&mut Arc::get_mut(&mut state).unwrap().server_args)
        .model_config
        .context_len = context;
    // Prefill fills routed_dp_rank and disagg_prefill_dp_rank from its own rank when omitted.
    let mut execution = json!({"rid":"paired", "bootstrap_host":"127.0.0.1",
        "bootstrap_port":8998,"bootstrap_room":1,"bootstrap_pair_key":"pair"});
    let (g, _, _) = consume(&state, &artifact, &execution.to_string(), 1001).unwrap();
    assert_eq!(g.routed_dp_rank, Some(0));
    assert_eq!(g.disagg_prefill_dp_rank, Some(0));
    execution["disagg_prefill_dp_rank"] = 1.into();
    assert!(consume(&state, &artifact, &execution.to_string(), 1001).is_err());
    let args = Arc::make_mut(&mut Arc::get_mut(&mut state).unwrap().server_args);
    args.disaggregation_mode = DisaggregationMode::Decode;
    args.routing.as_mut().unwrap().identity.role = "decode".into();
    let (g, _, _) = consume(&state, &artifact, &execution.to_string(), 1001).unwrap();
    assert_eq!(g.routed_dp_rank, Some(0));
    assert_eq!(g.disagg_prefill_dp_rank, Some(1));
    execution
        .as_object_mut()
        .unwrap()
        .remove("disagg_prefill_dp_rank");
    assert!(consume(&state, &artifact, &execution.to_string(), 1001).is_err());
    assert_eq!(codec.0.load(Ordering::Relaxed), after_prepare);
}

#[tokio::test]
async fn reasoning_and_detokenization_state_survive_consumption() {
    let (state, codec) = fixture();
    let artifact = make_artifact(&state, &chat(false), 1000).unwrap();
    let cfg = state.workers.prepared.as_ref().unwrap();
    let (mut meta, ids) = decode_artifact(cfg, &artifact, 1001).unwrap();
    meta.reply.starts_in_reasoning = true;
    meta.sampling.skip_special_tokens = false;
    meta.sampling.spaces_between_special_tokens = false;
    let artifact = encode_artifact(&meta, &ids).unwrap();
    let count = codec.0.load(Ordering::Relaxed);
    let (g, _, _) = consume(&state, &artifact, r#"{"rid":"reasoning"}"#, 1001).unwrap();
    assert!(g.require_reasoning);
    assert!(!g.sampling_params.skip_special_tokens);
    assert!(!g.sampling_params.spaces_between_special_tokens);
    assert_eq!(codec.0.load(Ordering::Relaxed), count);
}

#[tokio::test]
async fn abort_before_admission_is_not_lost_by_reregistering() {
    let (state, _) = fixture();
    let artifact = make_artifact(&state, &chat(false), 1000).unwrap();
    let (g, _, _) = consume(&state, &artifact, r#"{"rid":"cancelled"}"#, 1001).unwrap();
    let ticket = state.core.reserve_generation(g.rid.clone(), None);
    assert!(state.core.abort(Some("cancelled")));
    let response = admit(&state, g, ticket, Duration::from_secs(1))
        .await
        .err()
        .unwrap();
    assert_eq!(response.status().as_u16(), 499);
    assert!(!state.core.abort(Some("cancelled")));
}

#[tokio::test]
async fn v2_preserves_real_chat_adapter_json_and_sse_without_consumer_encoding() {
    for mode in [
        "plain",
        "stream",
        "token_ids",
        "token_ids_stream",
        "typed_token_ids_stream",
        "thinking",
        "typed",
        "v41",
        "structured",
        "tools",
        "logprobs",
        "continue",
    ] {
        let mut args = ServerArgs {
            weight_version: Some("v77".into()),
            ..Default::default()
        };
        if mode == "thinking" {
            args.reasoning_parser = Some("qwen3".into());
        }
        if mode == "v41" {
            args.reasoning_parser = Some("deepseek-v41".into());
        }
        if mode == "tools" {
            args.tool_call_parser = Some("deepseekv41".into());
        }
        let (mut state, codec) = fixture_with_args(args);
        if mode == "v41" {
            Arc::get_mut(&mut state).unwrap().chat_formatter = Some(
                super::super::ChatFormatter::DeepSeek(sglang_processor::ChatFormatter::DeepSeekV41),
            );
        }
        let app = super::super::routes().with_state(state);
        let mut body = json!({"model":"model","messages":[{"role":"user","content":"Hi"}],"max_tokens":8,"seed":42,"top_k":2,"stop":"STOP"});
        match mode {
            "thinking" | "v41" => {
                body["chat_template_kwargs"] = json!({"thinking":true});
                body["reasoning_effort"] = "high".into();
            }
            "typed" => body["service_tier"] = "auto".into(),
            "token_ids" | "token_ids_stream" | "typed_token_ids_stream" => {
                body["return_token_ids"] = true.into();
                if mode == "typed_token_ids_stream" {
                    body["service_tier"] = "auto".into();
                }
                if mode.ends_with("_stream") {
                    body["stream"] = true.into();
                    body["stream_options"] =
                        json!({"include_usage":true,"continuous_usage_stats":true});
                }
            }
            "structured" => body["response_format"] = json!({"type":"json_object"}),
            "tools" => {
                body["tools"] = json!([{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{}}}}])
            }
            "logprobs" => body["logprobs"] = true.into(),
            "continue" => {
                body["messages"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"role":"assistant","content":"prefix"}));
                body["continue_final_message"] = true.into();
            }
            "stream" => {
                body["stream"] = true.into();
                body["stream_options"] =
                    json!({"include_usage":true,"continuous_usage_stats":true});
            }
            _ => {}
        }
        let mut prep = request(
            "/internal/v1/chat/prepare",
            "application/json",
            serde_json::to_vec(&body).unwrap(),
            None,
        );
        prep.headers_mut()
            .insert(header::ACCEPT, v2::MIME.parse().unwrap());
        let res = oneshot(app.clone(), prep).await;
        assert_eq!(res.status(), 200, "{mode}: {:?}", body_json(res).await);
        assert_eq!(res.headers()[header::CONTENT_TYPE], v2::MIME);
        let bytes = to_bytes(res.into_body(), MAX_ARTIFACT).await.unwrap();
        assert_eq!(&bytes[..8], b"SGLPP002");
        let after = codec.0.load(Ordering::Relaxed);
        let res = oneshot(
            app.clone(),
            request(
                "/internal/v1/chat/completions/prepared",
                v2::MIME,
                bytes.to_vec(),
                Some(r#"{"rid":"rid@42"}"#),
            ),
        )
        .await;
        assert_eq!(res.status(), 200, "{mode}: {:?}", body_json(res).await);
        let actual = to_bytes(res.into_body(), 65536).await.unwrap();
        assert_eq!(codec.0.load(Ordering::Relaxed), after);
        body["rid"] = "rid@42".into();
        let res = oneshot(
            app,
            request(
                "/v1/chat/completions",
                "application/json",
                serde_json::to_vec(&body).unwrap(),
                None,
            ),
        )
        .await;
        assert_eq!(res.status(), 200, "{mode}");
        let expected = to_bytes(res.into_body(), 65536).await.unwrap();
        let canonical = |bytes: &[u8]| {
            let mut frames = vec![];
            for line in std::str::from_utf8(bytes)
                .unwrap()
                .lines()
                .filter(|l| !l.is_empty())
            {
                let value = line.strip_prefix("data: ").unwrap_or(line);
                if value == "[DONE]" {
                    frames.push(json!("done"));
                    continue;
                }
                let mut frame: Value = serde_json::from_str(value).unwrap();
                frame.as_object_mut().unwrap().remove("created");
                assert_eq!(frame["id"], "rid@42", "{mode}");
                frames.push(frame);
            }
            frames
        };
        let frames = canonical(&actual);
        assert_eq!(frames, canonical(&expected), "{mode}");
        if body["stream"] != true {
            assert_eq!(frames[0]["metadata"]["weight_version"], "v77", "{mode}");
            assert_eq!(frames[0]["choices"][0]["matched_stop"], "</s>", "{mode}");
        }
        if mode.contains("token_ids") {
            let (metadata, packed) = decode_wire(&bytes, b"SGLPP002").unwrap();
            let plan: Value = serde_json::from_slice(metadata).unwrap();
            let adapter = if mode.starts_with("typed") {
                "Typed"
            } else {
                "Processor"
            };
            assert_eq!(plan["reply"][adapter]["return_token_ids"], true);
            assert!(plan["reply"][adapter].get("input_ids").is_none());
            let ids: Vec<_> = packed
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let frame = frames.iter().find(|f| f.get("metadata").is_some()).unwrap();
            assert_eq!(frame["metadata"]["input_ids"], json!(ids));
            assert_eq!(frame["metadata"]["output_ids"], json!([[1]]));
            if adapter == "Processor" {
                assert_eq!(frame["id"], "rid@42");
            }
            if mode.ends_with("_stream") {
                let delta = frames
                    .iter()
                    .find(|f| f["choices"][0]["delta"]["content"] == "ok")
                    .unwrap();
                assert_eq!(delta["usage"]["completion_tokens"], 1);
            }
        }
    }
}

/// Check both wire versions preserve omitted, null and explicit caps across
/// different preparation and execution buckets. Only the consumer limits output.
#[tokio::test]
async fn prepared_chat_resolves_the_output_cap_at_execution() {
    let (mut state, _) = fixture();
    for v2 in [false, true] {
        for (limits, expected) in [
            (json!({}), None),
            (
                json!({"max_tokens":null, "max_completion_tokens":null}),
                None,
            ),
            (
                json!({"max_tokens":128000, "max_completion_tokens":null}),
                Some(128_000),
            ),
            (
                json!({"max_tokens":6, "max_completion_tokens":131072}),
                Some(131_072),
            ),
            (json!({"max_completion_tokens":1000000}), Some(1_000_000)),
        ] {
            let args = Arc::make_mut(&mut Arc::get_mut(&mut state).unwrap().server_args);
            args.model_config.context_len = 1;
            args.num_reserved_tokens = 7;
            let mut body = json!({"model":"model","messages":[{"role":"user","content":"Hi"}]});
            body.as_object_mut()
                .unwrap()
                .extend(limits.as_object().unwrap().clone());
            let input = serde_json::to_vec(&body).unwrap();
            let (magic, bytes) = if v2 {
                (
                    b"SGLPP002",
                    v2::build(&state, &input, &HeaderMap::new(), 100).unwrap(),
                )
            } else {
                (MAGIC, make_artifact(&state, &input, 100).unwrap())
            };
            let (metadata, packed) = decode_wire(&bytes, magic).unwrap();
            let mut plan: Value = serde_json::from_slice(metadata).unwrap();
            let cap = if v2 { &mut plan } else { &mut plan["sampling"] };
            assert_eq!(
                cap.as_object_mut().unwrap().remove("max_new_tokens"),
                Some(json!(expected))
            );
            let used = (packed.len() / 4) as u64 + 7;
            Arc::make_mut(&mut Arc::get_mut(&mut state).unwrap().server_args)
                .model_config
                .context_len = used + 700_000;
            let restore = |wire: &[u8]| {
                let execution = r#"{"rid":"cap"}"#;
                if v2 {
                    let e = parse_execution_mode(&state, execution, true).unwrap();
                    v2::restore(&state, wire, e, 101).map(|r| r.0)
                } else {
                    consume(&state, wire, execution, 101).map(|r| r.0)
                }
            };
            let g = restore(&bytes).unwrap();
            assert_eq!(
                g.sampling_params.max_new_tokens,
                Some(expected.unwrap_or(700_000).min(700_000))
            );
            let missing = encode_wire(magic, &plan, g.input_ids.as_ref().unwrap()).unwrap();
            assert!(restore(&missing).is_err());
        }
    }
}

/// Verify v2 rejects malformed Chat caps and binds PD routing only on execution.
#[tokio::test]
async fn v2_binds_pd_only_on_consumption_and_rejects_invalid_plans() {
    let (state, codec) = fixture_with_args(ServerArgs {
        disaggregation_mode: crate::message::config::DisaggregationMode::Prefill,
        ..Default::default()
    });
    let body = json!({"model":"model","messages":[{"role":"user","content":"Hi"}],"max_tokens":12,"min_tokens":1,"cache_salt":"tenant","top_k":3,"seed":91,"priority":5,"stop":["END"]});
    let encode = |v: &Value| {
        v2::build(
            &state,
            &serde_json::to_vec(v).unwrap(),
            &HeaderMap::new(),
            100,
        )
    };
    for limits in [
        json!({"max_tokens":0}),
        json!({"max_tokens":-1}),
        json!({"max_tokens":1.5}),
        json!({"max_tokens":"8"}),
        json!({"max_completion_tokens":0}),
        json!({"max_tokens":0, "max_completion_tokens":12}),
    ] {
        let mut invalid = body.clone();
        invalid
            .as_object_mut()
            .unwrap()
            .extend(limits.as_object().unwrap().clone());
        assert_eq!(
            encode(&invalid).unwrap_err().status(),
            StatusCode::BAD_REQUEST
        );
    }
    let mut invalid = body.clone();
    invalid["rid"] = "spoofed".into();
    assert!(encode(&invalid).is_err());
    invalid = body.clone();
    invalid["messages"][0]["content"] = json!([{"type":"image_url","image_url":{"url":"image"}}]);
    assert!(encode(&invalid).is_err());
    let mut bytes = encode(&body).unwrap();
    let calls = codec.0.load(Ordering::Relaxed);
    let exec = || {
        parse_execution_mode(&state,r#"{"rid":"r@1","bootstrap_host":"p","bootstrap_port":30000,"bootstrap_room":9007199254740993,"bootstrap_pair_key":"pair"}"#,true).unwrap()
    };
    for _ in 0..2 {
        let (g, _, _) = v2::restore(&state, &bytes, exec(), 101).unwrap();
        assert_eq!(g.bootstrap_room, Some(9007199254740993));
        assert_eq!(g.sampling_params.top_k, 3);
        assert_eq!(g.sampling_params.sampling_seed, Some(91));
        assert_eq!(g.priority, Some(5));
        assert_eq!(g.cache_salt.as_deref(), Some("tenant"));
        assert!(g.sampling_params.stop_strs.contains(&"END".into()));
    }
    assert_eq!(codec.0.load(Ordering::Relaxed), calls);
    assert!(v2::restore(&state, &bytes, exec(), 400).is_err());
    bytes[20] ^= 1;
    assert!(v2::restore(&state, &bytes, exec(), 101).is_err());
}

#[tokio::test]
async fn v2_probe_wait_releases_the_only_encoder_and_keeps_both_plans_valid() {
    use crate::prequery::{Hit, controlled_probe};

    let (probe, arrivals) = controlled_probe();
    let (state, _) = fixture_with_args(ServerArgs {
        rust_prompt_prepare_workers: Some(1),
        rust_prompt_prepare_capacity: Some(2),
        mooncake_probe: Some(probe),
        ..Default::default()
    });
    let app = routes().with_state(state.clone());
    let launch = |id| {
        let mut req = prompt_request(id);
        req.headers_mut()
            .insert(header::ACCEPT, v2::MIME.parse().unwrap());
        tokio::spawn(oneshot(app.clone(), req))
    };
    let first = launch(1);
    let first_reply = tokio::time::timeout(Duration::from_secs(3), arrivals.recv_async())
        .await
        .unwrap()
        .unwrap();
    let second = launch(2);
    let second_reply = tokio::time::timeout(Duration::from_secs(3), arrivals.recv_async())
        .await
        .expect("the only prompt worker must encode request 2 while request 1 waits")
        .unwrap();
    assert!(!first.is_finished());
    second_reply.send(Hit::Unknown("timeout")).unwrap();
    let unknown = second.await.unwrap();
    assert!(!unknown.headers().contains_key("x-sglang-cache-hint"));
    assert!(!unknown.headers().contains_key("x-sglang-cache-status"));
    assert!(!unknown.headers().contains_key("x-sglang-cache-scope"));
    assert!(!unknown.headers().contains_key("x-sglang-cache-tokens"));
    assert!(!unknown.headers().contains_key("x-cache-status"));
    first_reply.send(Hit::Known(8)).unwrap();
    let known = first.await.unwrap();
    assert_eq!(known.headers()["x-sglang-cache-hint"], "l3=8");
    assert!(!known.headers().contains_key("x-sglang-cache-status"));
    assert!(!known.headers().contains_key("x-sglang-cache-scope"));
    assert!(!known.headers().contains_key("x-sglang-cache-tokens"));
    assert!(!known.headers().contains_key("x-cache-status"));

    for response in [known, unknown] {
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), MAX_ARTIFACT).await.unwrap();
        let e = parse_execution_mode(&state, r#"{"rid":"a@1"}"#, true).unwrap();
        v2::restore(&state, &bytes, e, unix_seconds()).unwrap();
    }
}

/// Check one full encoding and per-target limits with an in-memory mock listener.
/// Takes no input and asserts capacity and fingerprint errors during restore.
#[tokio::test]
async fn v2_exactly_one_full_encoding_and_per_target_limits() {
    let (mut state, codec) = fixture();
    Arc::get_mut(&mut state).unwrap().chat_formatter = Some(super::super::ChatFormatter::DeepSeek(
        sglang_processor::ChatFormatter::DeepSeekV41,
    ));
    let body = json!({"model":"model","messages":[{"role":"user","content":"Hi"}],"max_tokens":128_000,"min_tokens":2});
    let bytes = v2::build(
        &state,
        &serde_json::to_vec(&body).unwrap(),
        &HeaderMap::new(),
        100,
    )
    .unwrap();
    assert_eq!(codec.0.load(Ordering::Relaxed), 1);
    let restore = |s: &AppState| {
        let e = parse_execution_mode(s, r#"{"rid":"a@1"}"#, true).unwrap();
        v2::restore(s, &bytes, e, 101)
    };
    let (g, _, _) = restore(&state).unwrap();
    let ids = g.input_ids.unwrap();
    let used = ids.len() as u64 + state.server_args.num_reserved_tokens;
    {
        let target = Arc::get_mut(&mut state).unwrap();
        target.codec = None;
        target.chat_formatter = None;
        Arc::make_mut(&mut target.server_args)
            .model_config
            .context_len = used + 128_000;
    }
    let (g, _, _) = restore(&state).unwrap();
    assert_eq!(g.input_ids.as_ref(), Some(&ids));
    assert_eq!(g.sampling_params.max_new_tokens, Some(128_000));
    assert_eq!(codec.0.load(Ordering::Relaxed), 1);
    Arc::make_mut(&mut Arc::get_mut(&mut state).unwrap().server_args)
        .model_config
        .context_len = used + 104_482;
    let (g, _, _) = restore(&state).unwrap();
    assert_eq!(g.sampling_params.max_new_tokens, Some(104_482));
    assert_eq!(g.input_ids, Some(ids));
    for room in [0, 1] {
        Arc::make_mut(&mut Arc::get_mut(&mut state).unwrap().server_args)
            .model_config
            .context_len = used + room;
        assert_eq!(
            restore(&state).err().unwrap().status(),
            StatusCode::BAD_REQUEST
        );
    }
    let target = Arc::get_mut(&mut state).unwrap();
    Arc::make_mut(&mut target.server_args)
        .model_config
        .context_len = used + 128_000;
    target.workers.prepared.as_mut().unwrap().v2_fingerprint = "different".into();
    assert_eq!(
        restore(&state).err().unwrap().status(),
        StatusCode::CONFLICT
    );
}

#[tokio::test]
async fn reserved_short_queue_remains_available_during_long_overload() {
    let args = ServerArgs {
        rust_prompt_prepare_workers: Some(2),
        rust_prompt_prepare_capacity: Some(2),
        ..Default::default()
    };
    let mut cfg = settings(&args);
    cfg.short_prompt_workers = 1;
    let (mut state, _) = fixture();
    Arc::get_mut(&mut state).unwrap().workers =
        HttpWorkers::with_prepared(&args, &[], &[], &[], &mut vec![], Some(cfg)).unwrap();
    let app = routes().with_state(state);
    let held = oneshot(app.clone(), prompt_request(0)).await;
    assert_eq!(held.status(), 200);
    assert_eq!(oneshot(app.clone(), prompt_request(1)).await.status(), 503);
    let mut short = prompt_request(2);
    short
        .headers_mut()
        .insert(header::CONTENT_LENGTH, parallel_source(2).len().into());
    assert_eq!(oneshot(app, short).await.status(), 200);
}

#[tokio::test]
async fn v2_long_continuation_keeps_ids_and_chat_semantics_without_copying_history() {
    let mut args = ServerArgs {
        reasoning_parser: Some("deepseek-v41".into()),
        ..Default::default()
    };
    args.model_config.context_len = 1_048_576;
    let (mut state, codec) = fixture_with_args(args);
    Arc::get_mut(&mut state).unwrap().chat_formatter = Some(super::super::ChatFormatter::DeepSeek(
        sglang_processor::ChatFormatter::DeepSeekV41,
    ));
    let app = super::super::routes().with_state(state.clone());
    for ending in ["", "</think>"] {
        let history = "history-".repeat(34000);
        let continuation = format!("<think>{history}{ending}");
        let body = json!({"model":"model","messages":[{"role":"user","content":"Hello"},{"role":"assistant","content":continuation}],"max_tokens":16,"continue_final_message":true});
        let data = serde_json::to_vec(&body).unwrap();
        let mut prep = request(
            "/internal/v1/chat/prepare",
            "application/json",
            data.clone(),
            None,
        );
        prep.headers_mut()
            .insert(header::ACCEPT, v2::MIME.parse().unwrap());
        let res = oneshot(app.clone(), prep).await;
        assert_eq!(res.status(), 200, "{:?}", body_json(res).await);
        let bytes = to_bytes(res.into_body(), MAX_ARTIFACT).await.unwrap();
        let after = codec.0.load(Ordering::Relaxed);
        let (meta, packed) = decode_wire(&bytes, b"SGLPP002").unwrap();
        assert!(meta.len() < 8192);
        assert!(!std::str::from_utf8(meta).unwrap().contains("history-"));
        // The fixture encodes one byte per token. Only the response state
        // was compacted, never the assistant prefix given to the scheduler.
        assert!(packed.len() / 4 >= history.len());
        let text: Vec<u8> = packed.chunks_exact(4).map(|x| x[0]).collect();
        assert!(std::str::from_utf8(&text).unwrap().contains(&history));
        let exec = request(
            "/internal/v1/chat/completions/prepared",
            v2::MIME,
            bytes.to_vec(),
            Some(r#"{"rid":"long@42"}"#),
        );
        let res = oneshot(app.clone(), exec).await;
        assert_eq!(res.status(), 200);
        let actual = body_json(res).await;
        assert_eq!(codec.0.load(Ordering::Relaxed), after);
        let normal = oneshot(
            app.clone(),
            request("/v1/chat/completions", "application/json", data, None),
        )
        .await;
        assert_eq!(normal.status(), 200);
        let expected = body_json(normal).await;
        assert_eq!(actual["choices"], expected["choices"]);
        assert_eq!(actual["usage"], expected["usage"]);
    }
}

#[tokio::test]
async fn v2_clock_skew_only_applies_to_issuance_and_preserves_signed_lifetime() {
    let (state, _) = fixture();
    let artifact = v2::build(&state, &chat(false), &HeaderMap::new(), 1000).unwrap();
    let restore = |wire: &[u8], now| {
        let exec = parse_execution_mode(&state, r#"{"rid":"clock"}"#, true).unwrap();
        v2::restore(&state, wire, exec, now)
    };
    for now in [997, 999, 1000, 1299] {
        assert!(restore(&artifact, now).is_ok(), "{now}");
    }
    for now in [996, 1300, 1301] {
        assert_eq!(
            restore(&artifact, now).err().unwrap().status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
    }
    let (metadata, packed) = decode_wire(&artifact, b"SGLPP002").unwrap();
    let mut plan: Value = serde_json::from_slice(metadata).unwrap();
    assert!(plan.get("version").is_none());
    assert!(plan.get("profile").is_none());
    assert!(plan.get("source_sha256").is_none());
    assert!(plan.get("count").is_none());
    assert!(plan["sampling"].get("max_new_tokens").is_none());
    let ids: Vec<i64> = packed
        .chunks_exact(4)
        .map(|b| i64::from(u32::from_le_bytes(b.try_into().unwrap())))
        .collect();
    for expiry in [999, 1000, 1301, u64::MAX] {
        plan["expires_at"] = expiry.into();
        let invalid = encode_wire(b"SGLPP002", &plan, &ids).unwrap();
        assert_eq!(
            restore(&invalid, 997).err().unwrap().status(),
            StatusCode::BAD_GATEWAY
        );
    }
}

fn metrics_fixture() -> Arc<AppState> {
    fixture_with_args(ServerArgs {
        metrics: Some(crate::message::config::MetricsConfig {
            multiproc_dir: String::new(),
        }),
        ..Default::default()
    })
    .0
}

fn check_outcome(state: &AppState, outcome: &str, aborted: bool) {
    let text = state.core.metrics().render();
    let outcomes: Vec<_> = text
        .lines()
        .filter(|s| s.starts_with("sglang:rust_request_outcomes_total{"))
        .collect();
    assert_eq!(outcomes.len(), 1, "{text}");
    assert!(
        outcomes[0].contains(&format!("outcome=\"{outcome}\"")) && outcomes[0].ends_with(" 1"),
        "{text}"
    );
    assert_eq!(
        text.contains("sglang:num_aborted_requests_total{"),
        aborted,
        "{text}"
    );
    assert!(!text.contains("sglang:num_requests_total{"));
}

#[tokio::test]
async fn prepared_capacity_rejection_is_not_a_disconnect_or_an_abort() {
    for mime in [MIME, v2::MIME] {
        let state = metrics_fixture();
        let _slots = state.workers.generation.occupy_all_slots();
        let req = request(
            "/internal/v1/chat/completions/prepared",
            mime,
            vec![0; 1024],
            Some(r#"{"rid":"busy"}"#),
        );
        let response = execute(State(state.clone()), req).await;
        assert_eq!(response.status(), 503);
        assert_eq!(response.headers()[header::RETRY_AFTER], "1");
        assert_eq!(body_json(response).await["error"]["code"], "overloaded");
        assert!(!state.core.abort(Some("busy")));
        check_outcome(&state, "rejected", false);
        assert!(
            state
                .workers
                .metrics(0)
                .contains(r#"rust_http_rejected_total{lane="generation",dp_rank="0"} 1"#)
        );
    }
}

#[tokio::test]
async fn v2_execution_failure_is_an_internal_error_before_streaming() {
    for corrupt in [true, false] {
        let state = metrics_fixture();
        let now = unix_seconds();
        let mut bytes = v2::build(
            &state,
            &chat(true),
            &HeaderMap::new(),
            if corrupt { now } else { now - TTL },
        )
        .unwrap();
        if corrupt {
            bytes.pop();
        }
        let req = request(
            "/internal/v1/chat/completions/prepared",
            v2::MIME,
            bytes,
            Some(r#"{"rid":"failed"}"#),
        );
        let res = execute(State(state.clone()), req).await;
        assert_eq!(
            res.status(),
            if corrupt {
                StatusCode::BAD_GATEWAY
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            }
        );
        assert_eq!(res.headers()[header::CONTENT_TYPE], "application/json");
        assert!(!state.core.abort(Some("failed")));
        check_outcome(&state, "error", false);
    }
}

#[tokio::test]
async fn v2_upload_cancellation_and_disconnect_keep_their_original_outcomes() {
    for abort in [true, false] {
        let state = metrics_fixture();
        let mut req = request(
            "/internal/v1/chat/completions/prepared",
            v2::MIME,
            vec![],
            Some(r#"{"rid":"upload"}"#),
        );
        *req.body_mut() = Body::from_stream(futures::stream::pending::<
            Result<axum::body::Bytes, std::io::Error>,
        >());
        let mut pending = Box::pin(execute(State(state.clone()), req));
        assert!(futures::poll!(&mut pending).is_pending());
        if abort {
            assert!(state.core.abort(Some("upload")));
            let response = tokio::time::timeout(Duration::from_secs(1), pending)
                .await
                .unwrap();
            assert_eq!(response.status().as_u16(), 499);
            check_outcome(&state, "aborted", true);
        } else {
            drop(pending);
            check_outcome(&state, "disconnected", true);
        }
        assert!(!state.core.abort(Some("upload")));
        assert!(
            state
                .workers
                .metrics(0)
                .contains(r#"rust_http_in_flight{lane="generation",dp_rank="0"} 0"#)
        );
    }
}

#[tokio::test]
async fn v2_capabilities_advertises_64mib_prepare_body_and_2mib_meta_limits() {
    let (state, _) = fixture();
    let app = routes().with_state(state);
    let caps = Request::get("/internal/v1/chat/capabilities")
        .header(header::AUTHORIZATION, format!("Bearer {KEY}"))
        .body(Body::empty())
        .unwrap();
    let res = oneshot(app, caps).await;
    assert_eq!(res.status(), StatusCode::OK);
    let info = body_json(res).await;
    assert_eq!(info["prepared_v2"]["prepare_body_limit"], 64 * 1024 * 1024);
    assert_eq!(info["prepared_v2"]["max_metadata_bytes"], 2 * 1024 * 1024);
    assert_eq!(info["max_artifact_bytes"], 6 * 1024 * 1024 + 16);
}

#[test]
fn prepared_wire_limits_serialized_metadata_independently_of_id_bytes() {
    // JSON adds two quotes. Keep the frame below the total limit even on overflow.
    let mut value = "x".repeat(MAX_META - 2);
    let mut wire = encode_wire(b"SGLPP002", &value, &[42]).unwrap();
    let (meta, ids) = decode_wire(&wire, b"SGLPP002").unwrap();
    assert_eq!(meta.len(), MAX_META);
    assert_eq!(ids, 42_u32.to_le_bytes());

    value.push('x');
    let err = encode_wire(b"SGLPP002", &value, &[42]).unwrap_err();
    assert_eq!(err.status(), StatusCode::BAD_REQUEST);

    wire.insert(16, b' ');
    wire[8..12].copy_from_slice(&((MAX_META + 1) as u32).to_le_bytes());
    assert_eq!(
        decode_wire(&wire, b"SGLPP002").unwrap_err(),
        "invalid prepared artifact lengths"
    );
}

#[tokio::test]
async fn v2_compacts_large_tool_metadata() {
    let make_tools = |count: usize, with_pattern: bool| -> Vec<Value> {
        (0..count)
            .map(|i| {
                let mut text_prop = json!({"type": "string", "description": "d".repeat(1024)});
                if with_pattern && i == 0 {
                    text_prop["pattern"] = json!("^[a-z]+$");
                }
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("tool_{i}"),
                        "description": "d".repeat(1024),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "text": text_prop,
                                "count": {"type": "integer", "description": "d".repeat(1024)},
                                "enabled": {"type": "boolean"}
                            }
                        }
                    }
                })
            })
            .collect()
    };

    // 1) DeepSeek V4.1 processor path with 624 tools (>1.8 MiB raw): name-only compaction.
    let (state, _) = fixture_with_args(ServerArgs {
        tool_call_parser: Some("deepseekv41".into()),
        ..Default::default()
    });
    let body = json!({
        "model": "model",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8,
        "tools": make_tools(624, false)
    });
    let plan = v2::build(
        &state,
        &serde_json::to_vec(&body).unwrap(),
        &HeaderMap::new(),
        100,
    )
    .unwrap();
    let (meta, _) = decode_wire(&plan, b"SGLPP002").unwrap();
    assert!(
        meta.len() < 64 * 1024,
        "deepseekv41 processor metadata {} bytes",
        meta.len()
    );
    let plan_val: Value = serde_json::from_slice(meta).unwrap();
    let ds_tools = plan_val["reply"]["Processor"]["tools"][1]
        .as_array()
        .unwrap();
    assert_eq!(ds_tools.len(), 624);
    assert_eq!(
        ds_tools[0],
        json!({"type": "function", "function": {"name": "tool_0"}})
    );

    // 2) DeepSeek V4.1 typed fallback (triggered by `pattern` in schema): name-only compaction.
    let fallback_body = json!({
        "model": "model",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8,
        "tools": make_tools(624, true)
    });
    let fallback_plan = v2::build(
        &state,
        &serde_json::to_vec(&fallback_body).unwrap(),
        &HeaderMap::new(),
        100,
    )
    .unwrap();
    let (fallback_meta, _) = decode_wire(&fallback_plan, b"SGLPP002").unwrap();
    assert!(
        fallback_meta.len() < 64 * 1024,
        "deepseekv41 typed fallback metadata {} bytes",
        fallback_meta.len()
    );
    let fallback_val: Value = serde_json::from_slice(fallback_meta).unwrap();
    let typed_tools = fallback_val["reply"]["Typed"]["tools"].as_array().unwrap();
    assert_eq!(typed_tools.len(), 624);
    assert_eq!(typed_tools[0], json!(["tool_0", null, null]));

    // 3) Qwen3-Coder keeps non-string parameter types while dropping descriptions and string params.
    let (qwen_state, _) = fixture_with_args(ServerArgs {
        tool_call_parser: Some("qwen3_coder".into()),
        ..Default::default()
    });
    let qwen_body = json!({
        "model": "model",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8,
        "tools": make_tools(300, false)
    });
    let qwen_plan = v2::build(
        &qwen_state,
        &serde_json::to_vec(&qwen_body).unwrap(),
        &HeaderMap::new(),
        100,
    )
    .unwrap();
    let (qwen_meta, _) = decode_wire(&qwen_plan, b"SGLPP002").unwrap();
    assert!(
        qwen_meta.len() < 128 * 1024,
        "qwen3_coder metadata {} bytes",
        qwen_meta.len()
    );
    let qwen_val: Value = serde_json::from_slice(qwen_meta).unwrap();
    let tools = qwen_val["reply"]["Processor"]["tools"][1]
        .as_array()
        .unwrap();
    assert_eq!(tools.len(), 300);
    assert_eq!(tools[0]["function"]["name"], "tool_0");
    assert!(tools[0]["function"].get("description").is_none());
    let properties = &tools[0]["function"]["parameters"]["properties"];
    assert_eq!(properties["count"], json!({"type": "integer"}));
    assert_eq!(properties["enabled"], json!({"type": "boolean"}));
    assert!(properties.get("text").is_none());
}

#[tokio::test]
async fn encode_wire_reports_exceeded_metadata_bytes() {
    let meta = json!({"padding": "x".repeat(MAX_META)});
    let err = encode_wire(b"SGLPP001", &meta, &[1]).err().unwrap();
    assert_eq!(err.status(), StatusCode::BAD_REQUEST);
    let message = body_json(err).await["error"]["message"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(message.contains("metadata"), "{message}");
    assert!(message.contains(&MAX_META.to_string()), "{message}");
    assert!(
        message.contains(&serde_json::to_vec(&meta).unwrap().len().to_string()),
        "{message}"
    );
}
