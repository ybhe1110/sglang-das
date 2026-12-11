use super::super::test_utils::{body_json, chunk, oneshot};
use super::*;
use crate::api_server::core::{CoreConfig, CoreHandle, CoreMetadata};
use crate::api_server::http::work::{Codec, HttpWorkers};
use crate::message::request::{GenerationPolicy, RequestKind};
use crate::tokenizer_manager::wiring::TmEvent;
use axum::body::{Body, to_bytes};
use std::sync::atomic::{AtomicUsize, Ordering};

const KEY: &str = "test-only-credential-32-bytes-long";
const SIGNING_KEY: &str = "test-only-artifact-signing-key-32-bytes";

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

fn settings(args: &ServerArgs) -> PreparedConfig {
    PreparedConfig::parse(
        &serde_json::to_vec(&json!({
            "profile":"test-v1", "preprocess_fingerprint":"ab".repeat(32),
            "bearer_token":KEY, "artifact_key":SIGNING_KEY,
        }))
        .unwrap(),
        args,
    )
    .unwrap()
}

fn fixture() -> (Arc<AppState>, Arc<CountingCodec>) {
    let args = Arc::new(ServerArgs {
        served_model_name: "model".into(),
        ..Default::default()
    });
    let (tx, rx) = flume::unbounded();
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
    let codec = Arc::new(CountingCodec(AtomicUsize::new(0)));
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
            metadata: CoreMetadata::from(args.as_ref()),
        },
    );
    let workers =
        HttpWorkers::with_prepared(&args, &[], &[], &mut vec![], Some(settings(&args))).unwrap();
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
    )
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

#[tokio::test]
async fn prepares_once_and_both_consumers_preserve_ids_sampling_and_stops() {
    let (mut state, codec) = fixture();
    let source = chat(false);
    let artifact = make_artifact(&state, &source, 1000).unwrap();
    let after_prepare = codec.0.load(Ordering::Relaxed);
    assert!(after_prepare > 0);
    let cfg = state.workers.prepared.as_ref().unwrap();
    let (meta, ids) = decode_artifact(cfg, &artifact, 1001).unwrap();
    assert_eq!(meta.count, ids.len());
    assert_eq!(meta.source_sha256, hex_digest(&source));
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
    let (state, codec) = fixture();
    let app = routes().with_state(state);
    for stream in [false, true] {
        let response = oneshot(
            app.clone(),
            request(
                "/internal/v1/chat/prepare",
                "application/json",
                chat(stream),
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
            assert!(text.contains("\"usage\""));
        } else {
            assert_eq!(
                body_json(response).await["choices"][0]["message"]["content"],
                "ok"
            );
        }
    }
}

#[tokio::test]
async fn rejects_corruption_expiry_fingerprint_and_invalid_lengths_before_admission() {
    let (state, _) = fixture();
    let artifact = make_artifact(&state, &chat(false), 1000).unwrap();
    let cfg = state.workers.prepared.as_ref().unwrap();
    for offset in [0, 8, 12, 16, artifact.len() - 33, artifact.len() - 1] {
        let mut broken = artifact.clone();
        broken[offset] ^= 1;
        assert!(decode_artifact(cfg, &broken, 1001).is_err());
    }
    for end in [0, 8, 16, 47, artifact.len() - 1] {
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
async fn rejects_unsupported_semantics_auth_and_context_overflow() {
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
    let app = routes().with_state(state.clone());
    let mut req = request(
        "/internal/v1/chat/prepare",
        "application/json",
        chat(false),
        None,
    );
    req.headers_mut().remove(header::AUTHORIZATION);
    assert_eq!(oneshot(app, req).await.status(), StatusCode::UNAUTHORIZED);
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
async fn signed_invalid_ids_and_count_are_still_rejected() {
    let (state, _) = fixture();
    let cfg = state.workers.prepared.as_ref().unwrap();
    let artifact = make_artifact(&state, &chat(false), 1000).unwrap();
    let (mut meta, mut ids) = decode_artifact(cfg, &artifact, 1001).unwrap();
    ids[0] = state.server_args.model_config.vocab_size as i64;
    let invalid = encode_artifact(cfg, &meta, &ids).unwrap();
    assert!(consume(&state, &invalid, r#"{"rid":"a"}"#, 1001).is_err());
    meta.count += 1;
    assert!(decode_artifact(cfg, &encode_artifact(cfg, &meta, &ids).unwrap(), 1001).is_err());
}

#[tokio::test]
async fn wire_ids_are_fixed_width_little_endian_and_feature_is_opt_in() {
    let (mut state, _) = fixture();
    let cfg = state.workers.prepared.as_ref().unwrap();
    let artifact = make_artifact(&state, &chat(false), 1000).unwrap();
    let (mut meta, _) = decode_artifact(cfg, &artifact, 1001).unwrap();
    meta.count = 2;
    let wire = encode_artifact(cfg, &meta, &[0x01020304, u32::MAX as i64]).unwrap();
    assert_eq!(
        &wire[wire.len() - 40..wire.len() - 32],
        &[4, 3, 2, 1, 255, 255, 255, 255]
    );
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

#[tokio::test]
async fn capabilities_report_reserved_tokens_and_consumer_enforces_them() {
    let (mut state, _) = fixture();
    let artifact = make_artifact(&state, &chat(false), 1000).unwrap();
    let (_, ids) =
        decode_artifact(state.workers.prepared.as_ref().unwrap(), &artifact, 1001).unwrap();
    let args = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().server_args).unwrap();
    args.num_reserved_tokens = 7;
    args.model_config.context_len = ids.len() as u64 + 16 + 6;
    assert_eq!(
        consume(&state, &artifact, r#"{"rid":"reserved"}"#, 1001)
            .err()
            .unwrap()
            .status(),
        StatusCode::BAD_REQUEST
    );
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
    b.chat_template = Some("chatml".into());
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
    let (mut state, _) = fixture();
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
}

#[test]
fn credentials_must_be_distinct_and_header_safe() {
    let args = ServerArgs::default();
    for token in [SIGNING_KEY.to_string(), " ".repeat(32), "\n".repeat(32)] {
        let bytes = serde_json::to_vec(
            &json!({"profile":"test", "preprocess_fingerprint":"ab".repeat(32),
            "bearer_token":token, "artifact_key":SIGNING_KEY}),
        )
        .unwrap();
        assert!(PreparedConfig::parse(&bytes, &args).is_err());
    }
    let cfg = settings(&args);
    let mut headers = HeaderMap::new();
    headers.insert(
        header::AUTHORIZATION,
        format!("Bearer {KEY}").parse().unwrap(),
    );
    assert!(cfg.authenticate(&headers));
    headers.insert(
        header::AUTHORIZATION,
        format!("Bearer {SIGNING_KEY}").parse().unwrap(),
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
async fn direct_rank_prepare_is_route_independent_but_consumption_checks_p_identity() {
    use crate::message::config::DisaggregationMode;
    let (mut state, codec) = fixture();
    let s = Arc::get_mut(&mut state).unwrap();
    let args = Arc::make_mut(&mut s.server_args);
    let mut routing = crate::utils::load_stream::tests::config(
        "127.0.0.1:30000".parse().unwrap(),
        "127.0.0.1:31000".parse().unwrap(),
    );
    routing.identity.role = "prefill".into();
    routing.identity.source_instance_id = "p-current".into();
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
    let mut execution = json!({"rid":"paired", "bootstrap_host":"127.0.0.1",
        "bootstrap_port":8998,"bootstrap_room":1,"bootstrap_pair_key":"pair",
        "routed_dp_rank":0,"disagg_prefill_dp_rank":0,
        "disagg_prefill_instance_id":"p-current"});
    let (g, _, _) = consume(&state, &artifact, &execution.to_string(), 1001).unwrap();
    assert_eq!(g.disagg_prefill_instance_id.as_deref(), Some("p-current"));
    execution["disagg_prefill_instance_id"] = "p-old".into();
    assert!(consume(&state, &artifact, &execution.to_string(), 1001).is_err());
    execution
        .as_object_mut()
        .unwrap()
        .remove("disagg_prefill_instance_id");
    assert!(consume(&state, &artifact, &execution.to_string(), 1001).is_ok());
    execution["disagg_prefill_dp_rank"] = 1.into();
    assert!(consume(&state, &artifact, &execution.to_string(), 1001).is_err());
    let args = Arc::make_mut(&mut Arc::get_mut(&mut state).unwrap().server_args);
    args.disaggregation_mode = DisaggregationMode::Decode;
    args.routing.as_mut().unwrap().identity.role = "decode".into();
    assert!(consume(&state, &artifact, &execution.to_string(), 1001).is_ok());
    execution
        .as_object_mut()
        .unwrap()
        .remove("disagg_prefill_dp_rank");
    assert!(consume(&state, &artifact, &execution.to_string(), 1001).is_err());
    assert_eq!(codec.0.load(Ordering::Relaxed), after_prepare);
}

#[tokio::test]
async fn signed_reasoning_and_detokenization_state_survive_consumption() {
    let (state, codec) = fixture();
    let artifact = make_artifact(&state, &chat(false), 1000).unwrap();
    let cfg = state.workers.prepared.as_ref().unwrap();
    let (mut meta, ids) = decode_artifact(cfg, &artifact, 1001).unwrap();
    meta.reply.starts_in_reasoning = true;
    meta.sampling.skip_special_tokens = false;
    meta.sampling.spaces_between_special_tokens = false;
    let artifact = encode_artifact(cfg, &meta, &ids).unwrap();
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
