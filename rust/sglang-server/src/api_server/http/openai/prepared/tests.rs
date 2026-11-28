use super::super::test_utils::{body_json, chunk, oneshot};
use super::*;
use crate::api_server::core::{CoreConfig, CoreHandle, CoreMetadata};
use crate::api_server::http::work::{Codec, HttpWorkers};
use crate::message::request::{GenerationPolicy, RequestKind};
use crate::tokenizer_manager::wiring::TmEvent;
use axum::body::{Body, to_bytes};
use std::sync::atomic::{AtomicUsize, Ordering};

const KEY: &str = "test-only-credential-32-bytes-long";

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
            "bearer_token":KEY, "artifact_key":KEY,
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
            metadata: CoreMetadata::from(args.as_ref()),
        },
    );
    let workers =
        HttpWorkers::with_prepared(&args, &[], &[], &mut vec![], Some(settings(&args))).unwrap();
    (
        Arc::new(AppState {
            core,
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
        &json!({"model":"model", "messages":[{"role":"user", "content":"浣犲ソ world"}],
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
        let (g, _) = consume(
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
