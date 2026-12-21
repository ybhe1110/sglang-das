//! Exercise real HTTP handlers and Core submission, with a controlled Intake.
use super::*;
use crate::api_server::http::{dp_state, loads};
use crate::message::config::DisaggregationMode;
use crate::message::response::ResponseItem;
use crate::utils::error::Error;

fn listener(mode: DisaggregationMode) -> (Arc<AppState>, flume::Receiver<TmEvent>, Router) {
    let mut routing = crate::utils::load_stream::tests::config(
        "127.0.0.1:30000".parse().unwrap(),
        "127.0.0.1:31000".parse().unwrap(),
    );
    if mode == DisaggregationMode::Prefill {
        routing.identity.role = "prefill".into();
        routing.identity.bootstrap_address = Some(routing.identity.http_address.clone());
    }
    let mut peer = routing.identity.clone();
    peer.source_instance_id = "peer".into();
    peer.http_address = "127.0.0.1:30001".into();
    peer.grpc_address = "127.0.0.1:31001".into();
    if mode == DisaggregationMode::Prefill {
        peer.bootstrap_address = Some(peer.http_address.clone());
    }
    routing.identity.global_dp_rank = 1;
    routing.dp_listeners = vec![peer, routing.identity.clone()];
    routing.engine_ready.store(true, Ordering::Release);
    routing.sample_ttl_ms = 30000;
    let mut args = ServerArgs {
        version: "1.2.3".into(),
        accelerator: Some("GPU".into()),
        num_accelerators: 4,
        routing: Some(routing),
        grpc_port: Some(31000),
        disaggregation_mode: mode,
        ..Default::default()
    };
    args.deployment_info.dp_rank = Some(1);
    args.deployment_info.dp_size = 2;
    args.routing.as_ref().unwrap().validate(&args).unwrap();
    let (state, _, rx) = fixture_with_intake(args);
    let app = super::super::routes()
        .merge(loads::routes())
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            dp_state::fence,
        ))
        .with_state(state.clone());
    (state, rx, app)
}

async fn snapshot(app: &Router) -> Value {
    let response = oneshot(
        app.clone(),
        Request::get("/v2/loads").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()[header::CACHE_CONTROL], "no-store");
    let body = body_json(response).await;
    let timestamp = body["timestamp"].as_str().unwrap();
    assert!(timestamp.ends_with("+00:00") && timestamp.len() == 32);
    assert!(chrono::DateTime::parse_from_rfc3339(timestamp).is_ok());
    assert_eq!(body["version"], "1.2.3");
    assert_eq!(body["accelerator"], "GPU");
    assert_eq!(body["num_accelerators"], 4);
    assert_eq!(body["ledger"].as_object().unwrap().len(), 4);
    body
}

fn execution() -> Value {
    json!({"rid":"r1","bootstrap_host":"p","bootstrap_port":30000,"bootstrap_room":123,
           "bootstrap_pair_key":"pair1","routed_dp_rank":1,"disagg_prefill_dp_rank":1})
}

const EXECUTE: &str = "/internal/v1/chat/completions/prepared";

#[tokio::test]
async fn prepared_prefill_uses_verified_count_and_live_ledger_between_samples() {
    let (state, rx, app) = listener(DisaggregationMode::Prefill);
    let mut prep = request(
        "/internal/v1/chat/prepare",
        "application/json",
        br#"{"model":"model","messages":[{"role":"user","content":"hello"}],"max_tokens":8}"#
            .to_vec(),
        None,
    );
    prep.headers_mut()
        .insert(header::ACCEPT, v2::MIME.parse().unwrap());
    let response = oneshot(app.clone(), prep).await;
    assert_eq!(response.status(), 200);
    let plan = to_bytes(response.into_body(), MAX_ARTIFACT).await.unwrap();
    let empty = snapshot(&app).await;
    assert_eq!(empty["global_dp_rank"], 1);
    assert_eq!(empty["global_dp_size"], 2);
    assert_eq!(empty["role"], "prefill");
    assert_eq!(empty["source_instance_id"], "process-1");
    assert_eq!(empty["ledger"]["num_inflight_reqs"], 0);
    assert_eq!(empty["loads"], json!([]));
    assert_eq!(
        empty["scheduler_status"],
        json!({"ready":false,"sample_seq":null,"age_ms":null})
    );
    let slot = state.core.load_samples().unwrap();
    let mut load = crate::api_server::core::dp_registry::tests::load(
        &crate::api_server::core::dp_registry::MemberKey {
            engine_id: slot.config.identity.engine_id.clone(),
            role: "prefill".into(),
            global_dp_rank: 1,
        },
    );
    load["num_waiting_uncached_tokens"] = 999.into();
    slot.publish(&serde_json::to_vec(&load).unwrap(), 0)
        .unwrap();

    // Simulate a gateway with a known estimate, independently of the Prepare fallback.
    let mut e = execution();
    e["cache_status"] = "ok".into();
    e["uncached_tokens"] = 3.into();
    let req = request(EXECUTE, v2::MIME, plan.to_vec(), Some(&e.to_string()));
    let mut pending = tokio::spawn(oneshot(app.clone(), req));
    let event = tokio::select! {
        result = &mut pending => panic!("execution rejected: {:?}",body_json(result.unwrap()).await),
        event = rx.recv_async() => event.unwrap(),
    };
    let TmEvent::Intake { request, admission } = event else {
        panic!()
    };
    assert!(admission.try_accept());
    let RequestKind::Generate(g) = &request.kind else {
        panic!()
    };
    let before = snapshot(&app).await;
    assert_eq!(before["scheduler_status"]["ready"], true);
    assert_eq!(before["scheduler_status"]["sample_seq"], 1);
    assert_eq!(before["loads"], json!([load]));
    assert_eq!(before["ledger"]["num_inflight_reqs"], 1);
    assert_eq!(
        before["ledger"]["num_inflight_prompt_tokens"],
        g.input_ids.as_ref().unwrap().len()
    );
    assert_eq!(before["ledger"]["num_inflight_uncached_tokens"], 3);
    assert_eq!(before["ledger"]["num_inflight_unknown_reqs"], 0);
    request
        .sink
        .try_send(chunk(request.rid.as_str(), "ok", true))
        .unwrap();
    assert_eq!(pending.await.unwrap().status(), 200);
    let after = snapshot(&app).await;
    assert_eq!(after["ledger"]["num_inflight_uncached_tokens"], 0);
    assert_eq!(after["ledger"]["num_inflight_reqs"], 0);
    assert_eq!(after["scheduler_status"]["sample_seq"], 1);
    assert_eq!(after["loads"], before["loads"]);
}

#[tokio::test]
async fn ledger_cancellation_terminal_error_and_reused_public_id_release_once() {
    let (state, rx, app) = listener(DisaggregationMode::Prefill);
    let new_request = || GenerateRequest {
        rid: Rid::from_client("public"),
        input_ids: Some(vec![1; 96]),
        ..Default::default()
    };
    let ticket = state
        .core
        .reserve_generation(Rid::from_client("pending"), None);
    assert_eq!(state.core.sample_ledger().1.reqs, 0);
    drop(ticket);
    let a = state.core.generate(new_request()).await.unwrap();
    let b = state.core.generate(new_request()).await.unwrap();
    let TmEvent::Intake {
        request: first,
        admission,
    } = rx.recv().unwrap()
    else {
        panic!()
    };
    assert!(admission.try_accept());
    let ledger = &snapshot(&app).await["ledger"];
    assert_eq!(ledger["num_inflight_unknown_reqs"], 2);
    assert_eq!(ledger["num_inflight_uncached_tokens"], 192);
    first
        .sink
        .try_send(chunk(first.rid.as_str(), "hi", false))
        .unwrap();
    assert_eq!(state.core.sample_ledger().1.reqs, 2);
    first
        .sink
        .try_send(ResponseItem::Error(Error::QueueFull))
        .unwrap();
    assert_eq!(state.core.sample_ledger().1.reqs, 1);
    drop(a);
    assert_eq!(state.core.sample_ledger().1.uncached_tokens, 96);
    assert!(state.core.abort(Some("public")));
    let next = state.core.generate(new_request()).await.unwrap();
    drop(b);
    assert_eq!(state.core.sample_ledger().1.reqs, 1);
    assert!(state.core.abort(None));
    drop(next);
    assert_eq!(state.core.sample_ledger().1, Default::default());
    drop(state.core.generate(new_request()).await.unwrap());
    assert_eq!(state.core.sample_ledger().1, Default::default());
}

#[tokio::test]
async fn decode_counts_requests_and_stale_scheduler_never_renews_on_poll() {
    let (state, _rx, app) = listener(DisaggregationMode::Decode);
    let slot = state.core.load_samples().unwrap();
    let mut load: Value =
        serde_json::from_slice(&crate::utils::load_stream::tests::sample()).unwrap();
    load["dp_rank"] = 1.into();
    slot.publish(&serde_json::to_vec(&load).unwrap(), 0)
        .unwrap();
    slot.latest.send_modify(|sample| {
        Arc::make_mut(sample.as_mut().unwrap()).taken -= Duration::from_secs(31);
    });
    let call = state
        .core
        .generate(GenerateRequest {
            rid: Rid::new(),
            input_ids: Some(vec![1; 96]),
            ..Default::default()
        })
        .await
        .unwrap();
    let body = snapshot(&app).await;
    assert_eq!(body["role"], "decode");
    assert_eq!(body["ledger"]["num_inflight_reqs"], 1);
    assert_eq!(body["ledger"]["num_inflight_prompt_tokens"], 96);
    assert_eq!(body["ledger"]["num_inflight_uncached_tokens"], 0);
    assert_eq!(body["ledger"]["num_inflight_unknown_reqs"], 0);
    assert_eq!(body["scheduler_status"]["ready"], false);
    assert!(body["scheduler_status"]["age_ms"].as_u64().unwrap() >= 31000);
    assert_eq!(body["loads"], json!([load]));
    drop(call);
    assert_eq!(snapshot(&app).await["ledger"]["num_inflight_reqs"], 0);
}

#[tokio::test]
async fn cache_estimate_fallback_zero_and_invalid_inputs() {
    let (state, rx, _) = listener(DisaggregationMode::Prefill);
    let plan = v2::build(
        &state,
        br#"{"model":"model","messages":[{"role":"user","content":"hello"}],"max_tokens":8}"#,
        &HeaderMap::new(),
        100,
    )
    .unwrap();
    let restore = |fields: Value| {
        let mut e = execution();
        e.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let e = parse_execution_mode(&state, &e.to_string(), true)?;
        v2::restore(&state, &plan, e, 101).map(|(g, _, _)| g)
    };
    for fields in [
        json!({}),
        json!({"cache_status":"unknown"}),
        json!({"cache_status":"unknown","uncached_tokens":0}),
    ] {
        let g = restore(fields).unwrap();
        let count = g.input_ids.as_ref().unwrap().len() as u64;
        let call = state.core.generate(g).await.unwrap();
        let ledger = state.core.sample_ledger().1;
        assert_eq!(ledger.unknown_reqs, 1);
        assert_eq!(ledger.uncached_tokens, count);
        drop(call);
    }
    // A measured miss charges the same as unknown but must not raise unknown_reqs.
    let count = restore(json!({})).unwrap().input_ids.unwrap().len() as u64;
    for u in [0, count] {
        let g = restore(json!({"cache_status":"ok","uncached_tokens":u})).unwrap();
        let call = state.core.generate(g).await.unwrap();
        let ledger = state.core.sample_ledger().1;
        assert_eq!(
            (ledger.reqs, ledger.uncached_tokens, ledger.unknown_reqs),
            (1, u, 0)
        );
        drop(call);
    }
    for fields in [
        json!({"cache_status":"ok"}),
        json!({"cache_status":"ok","uncached_tokens":count + 1}),
        json!({"cache_status":"ok","uncached_tokens":-1}),
        json!({"cache_status":"miss"}),
        json!({"cache_status":null}),
        json!({"uncached_tokens":null}),
        json!({"uncached_tokens":1}),
    ] {
        assert_eq!(restore(fields).unwrap_err().status(), 400);
    }
    let mut e = execution();
    let (decode, _, _) = listener(DisaggregationMode::Decode);
    for status in [json!("unknown"), Value::Null] {
        e["cache_status"] = status;
        assert!(parse_execution(&state, &e.to_string()).is_err());
        assert!(parse_execution_mode(&decode, &e.to_string(), true).is_err());
    }
    drop(rx);
    assert!(
        state
            .core
            .generate(restore(json!({})).unwrap())
            .await
            .is_err()
    );
    assert_eq!(state.core.sample_ledger().1, Default::default());
}
