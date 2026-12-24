//! Exercise real HTTP handlers and Core submission, with a controlled Intake.
use super::*;
use crate::api_server::http::{dp_state, loads};
use crate::message::config::DisaggregationMode;
use crate::message::response::ResponseItem;
use crate::utils::error::Error;

fn listener(mode: DisaggregationMode) -> (Arc<AppState>, flume::Receiver<TmEvent>, Router) {
    pd_listener(mode, false)
}

fn pd_listener(
    mode: DisaggregationMode,
    optimistic: bool,
) -> (Arc<AppState>, flume::Receiver<TmEvent>, Router) {
    let mut routing = crate::utils::load_stream::tests::config(
        "127.0.0.1:30000".parse().unwrap(),
        "127.0.0.1:31000".parse().unwrap(),
    );
    if mode == DisaggregationMode::Prefill {
        routing.identity.role = "prefill".into();
        routing.identity.bootstrap_address = Some(routing.identity.http_address.clone());
    }
    let mut peer = routing.identity.clone();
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
    args.deployment_info.optimistic_pd = optimistic;
    args.deployment_info.require_prefill_bootstrap =
        optimistic && mode == DisaggregationMode::Prefill;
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
    assert_eq!(body["ledger"].as_object().unwrap().len(), 7);
    body
}

fn execution() -> Value {
    json!({"rid":"r1","bootstrap_host":"p","bootstrap_port":30000,"bootstrap_room":123,
           "bootstrap_pair_key":"pair1"})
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
    assert!(empty.get("source_instance_id").is_none());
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
    assert_eq!(before["ledger"]["num_remaining_prefill_tokens"], 3);
    let id = request.rid.as_str();
    state
        .core
        .update_prefill_remaining(vec![(id.into(), 0, 2, 0)]);
    let pending_kv = snapshot(&app).await;
    assert_eq!(pending_kv["ledger"]["num_remaining_prefill_tokens"], 0);
    assert_eq!(pending_kv["ledger"]["num_prefill_compute_reqs"], 0);
    assert_eq!(pending_kv["ledger"]["num_prefill_kv_pending_reqs"], 1);
    assert_eq!(pending_kv["ledger"]["num_inflight_reqs"], 1);
    assert_eq!(pending_kv["ledger"]["num_inflight_uncached_tokens"], 3);
    assert_eq!(pending_kv["scheduler_status"]["sample_seq"], 1);
    assert_eq!(pending_kv["loads"], before["loads"]);
    request
        .sink
        .try_send(chunk(request.rid.as_str(), "ok", true))
        .unwrap();
    assert_eq!(pending.await.unwrap().status(), 200);
    let after = snapshot(&app).await;
    assert_eq!(after["ledger"]["num_inflight_uncached_tokens"], 0);
    assert_eq!(after["ledger"]["num_inflight_reqs"], 0);
    assert_eq!(state.core.sample_ledger().1, Default::default());
    assert_eq!(after["scheduler_status"]["sample_seq"], 1);
    assert_eq!(after["loads"], before["loads"]);
}

#[tokio::test]
async fn chunk_progress_corrects_estimates_and_orders_retries_by_private_id() {
    let (state, _rx, app) = listener(DisaggregationMode::Prefill);
    let core = &state.core;
    let a = Rid::from_client("same");
    let b = Rid::from_client("same");
    let submit = |id, estimate| GenerateRequest {
        rid: id,
        input_ids: Some(vec![1; 31958]),
        uncached_tokens: estimate,
        ..Default::default()
    };
    let first = core.generate(submit(a.clone(), Some(0))).await.unwrap();
    let second = core.generate(submit(b.clone(), None)).await.unwrap();
    let a = a.as_str();
    let b = b.as_str();
    let initial = core.sample_ledger().1;
    assert_eq!(initial.remaining_prefill_tokens, 31958);
    assert_eq!(initial.prefill_compute_reqs, 2);
    assert_eq!(initial.prefill_kv_pending_reqs, 0);

    // Estimated full hit on A failed. B has an actual hit. Progress is absolute.
    core.update_prefill_remaining(vec![(a.into(), 0, 2, 31958), (b.into(), 0, 2, 1024)]);
    for (i, remaining) in [27862, 23766, 19670, 15574, 11478, 7382, 3286, 0]
        .into_iter()
        .enumerate()
    {
        core.update_prefill_remaining(vec![(a.into(), 0, i as u64 + 3, remaining)]);
        let l = core.sample_ledger().1;
        assert_eq!(l.remaining_prefill_tokens, remaining + 1024);
        assert_eq!(l.uncached_tokens, initial.uncached_tokens);
        assert_eq!(l.unknown_reqs, 1);
        assert_eq!(l.prompt_tokens, 63916);
        assert_eq!(l.prefill_compute_reqs, 1 + u64::from(remaining != 0));
        assert_eq!(l.prefill_kv_pending_reqs, u64::from(remaining == 0));
    }
    core.update_prefill_remaining(vec![
        (a.into(), 0, 10, 4096),  // duplicate
        (a.into(), 0, 7, 8192),   // out of order
        ("same".into(), 8, 1, 0), // public ID
        (b.into(), 7, 1, 31959),  // impossible length must not advance the cursor
    ]);
    assert_eq!(core.sample_ledger().1.remaining_prefill_tokens, 1024);
    core.update_prefill_remaining(vec![
        (a.into(), 1, 0, 0), // completed P yielded its row while waiting for D
        (a.into(), 0, 99, 0),
        (b.into(), 0, 3, 0),
    ]);
    let parked = snapshot(&app).await;
    assert_eq!(parked["ledger"]["num_remaining_prefill_tokens"], 0);
    assert_eq!(parked["ledger"]["num_prefill_compute_reqs"], 0);
    assert_eq!(parked["ledger"]["num_prefill_kv_pending_reqs"], 2);
    assert_eq!(parked["ledger"]["num_inflight_reqs"], 2);
    core.update_prefill_remaining(vec![
        (a.into(), 1, 1, 31958), // admitted, no confirmed prefix yet
        (a.into(), 1, 0, 0),     // replay after ambiguous publish failure
        (a.into(), 0, 100, 0),   // late previous attempt
    ]);
    let live = snapshot(&app).await;
    assert_eq!(live["ledger"]["num_remaining_prefill_tokens"], 31958);
    assert_eq!(live["ledger"]["num_prefill_compute_reqs"], 1);
    assert_eq!(live["ledger"]["num_prefill_kv_pending_reqs"], 1);
    core.update_prefill_remaining(vec![(a.into(), 1, 2, 128), (a.into(), 1, 3, 64)]);
    drop(second);
    assert_eq!(core.sample_ledger().1.remaining_prefill_tokens, 64);
    assert!(core.abort(Some("same")));
    let next = core
        .generate(submit(Rid::from_client("same"), Some(8)))
        .await
        .unwrap();
    core.update_prefill_remaining(vec![(a.into(), 1, 4, 0), (b.into(), 2, 0, 31958)]);
    drop(first);
    assert_eq!(core.sample_ledger().1.remaining_prefill_tokens, 8);
    drop(next);
    assert_eq!(core.sample_ledger().1, Default::default());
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
    let id = first.rid.as_str().to_owned();
    state
        .core
        .update_prefill_remaining(vec![(id.clone(), 0, 2, 4)]);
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
    state.core.update_prefill_remaining(vec![(id, 0, 3, 0)]);
    assert_eq!(state.core.sample_ledger().1.remaining_prefill_tokens, 96);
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
    assert_eq!(body["ledger"]["num_remaining_prefill_tokens"], 0);
    assert_eq!(body["ledger"]["num_prefill_compute_reqs"], 0);
    assert_eq!(body["ledger"]["num_prefill_kv_pending_reqs"], 0);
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
    {
        let g = restore(json!({})).unwrap();
        let count = g.input_ids.as_ref().unwrap().len() as u64;
        assert_eq!(g.routed_dp_rank, Some(1));
        assert_eq!(g.disagg_prefill_dp_rank, Some(1));
        let call = state.core.generate(g).await.unwrap();
        let ledger = state.core.sample_ledger().1;
        assert_eq!(ledger.unknown_reqs, 1);
        assert_eq!(ledger.uncached_tokens, count);
        drop(call);
    }
    // A measured miss charges the same as unknown but must not raise unknown_reqs.
    let count = restore(json!({})).unwrap().input_ids.unwrap().len() as u64;
    for u in [0, count] {
        let g = restore(json!({"uncached_tokens":u})).unwrap();
        let call = state.core.generate(g).await.unwrap();
        let ledger = state.core.sample_ledger().1;
        assert_eq!(
            (ledger.reqs, ledger.uncached_tokens, ledger.unknown_reqs),
            (1, u, 0)
        );
        drop(call);
    }
    for fields in [
        json!({"uncached_tokens":count + 1}),
        json!({"uncached_tokens":-1}),
        json!({"uncached_tokens":null}),
        json!({"cache_status":"ok"}),
        json!({"routed_dp_rank":1}),
        json!({"decode_tp_size":8}),
    ] {
        assert_eq!(restore(fields).unwrap_err().status(), 400);
    }
    let mut e = execution();
    let (decode, _, _) = listener(DisaggregationMode::Decode);
    let mut decode_e = execution();
    decode_e["disagg_prefill_dp_rank"] = 1.into();
    for val in [json!(0), Value::Null] {
        e["uncached_tokens"] = val.clone();
        decode_e["uncached_tokens"] = val;
        assert!(parse_execution(&state, &e.to_string()).is_err());
        assert!(parse_execution_mode(&decode, &decode_e.to_string(), true).is_err());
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

/// The same plan serves P and D. Wait for the READY frame before allowing
/// any model output, just like a gateway that has not chosen a D yet.
#[tokio::test]
async fn prepared_optimistic_ready_precedes_output_and_preserves_decode_transport() {
    use futures::StreamExt;

    for (typed, stream) in [(false, false), (true, false), (false, true), (true, true)] {
        let (p, p_rx, p_app) = pd_listener(DisaggregationMode::Prefill, true);
        let (d, d_rx, d_app) = pd_listener(DisaggregationMode::Decode, true);
        let mut input = json!({"model":"model", "messages":[{"role":"user","content":"hello"}],
            "max_tokens":8, "stream":stream});
        if typed {
            input["service_tier"] = "auto".into();
        }
        // Preparation has no route yet, even on a P listener with strict PD validation.
        let plan = v2::build(&p, &serde_json::to_vec(&input).unwrap(), &HeaderMap::new(), unix_seconds())
            .unwrap();
        let mut e = execution();
        e["bootstrap_host"] = "127.0.0.1".into();
        e["uncached_tokens"] = 3.into();
        let submit = |e: &Value| request(EXECUTE, v2::MIME, plan.clone(), Some(&e.to_string()));
        let mut wrong = e.clone();
        wrong["bootstrap_port"] = 8998.into();
        assert_eq!(oneshot(p_app.clone(), submit(&wrong)).await.status(), 400);
        assert!(p_rx.is_empty());

        tokio::time::timeout(Duration::from_secs(5), async {
            let pending = tokio::spawn(oneshot(p_app.clone(), submit(&e)));
            let TmEvent::Intake { request: prefill, admission } = p_rx.recv_async().await.unwrap()
            else { panic!("expected P intake") };
            assert!(admission.try_accept());
            let RequestKind::Generate(pg) = &prefill.kind else { panic!() };
            assert!(pg.stream);
            assert_eq!(pg.disagg_prefill_dp_rank, Some(1));
            assert_eq!(p.core.sample_ledger().1.uncached_tokens, 3);
            let id = prefill.rid.as_str();
            assert!(p.core.push_prefill_ready(id, 123, Some("127.0.0.1".into()), 30000, 1));
            assert_eq!(p.core.sample_ledger().1.remaining_prefill_tokens, 3);
            assert_eq!(p.core.sample_ledger().1.prefill_compute_reqs, 1);
            let response = pending.await.unwrap();
            assert_eq!(response.status(), 200);
            let mut body = response.into_body().into_data_stream();
            let frame = body.next().await.unwrap().unwrap();
            let event = std::str::from_utf8(&frame).unwrap()
                .strip_prefix("event: READY\ndata: ").unwrap().trim();
            let ready: Value = serde_json::from_str(event).unwrap();
            assert_eq!(ready["rid"], "r1");
            assert_eq!(ready["bootstrap_room"], 123);
            assert_eq!(ready["disagg_prefill_dp_rank"], 1);

            e.as_object_mut().unwrap().remove("uncached_tokens");
            assert_eq!(oneshot(d_app.clone(), submit(&e)).await.status(), 400);
            assert!(d_rx.is_empty());
            e["disagg_prefill_dp_rank"] = ready["disagg_prefill_dp_rank"].clone();
            let pending = tokio::spawn(oneshot(d_app.clone(), submit(&e)));
            let TmEvent::Intake { request: decode, admission } = d_rx.recv_async().await.unwrap()
            else { panic!("expected D intake") };
            assert!(admission.try_accept());
            let RequestKind::Generate(dg) = &decode.kind else { panic!() };
            assert_eq!(dg.input_ids, pg.input_ids);
            assert_eq!(dg.disagg_prefill_dp_rank, Some(1));
            assert_eq!(dg.stream, stream);
            assert!(!d.core.push_prefill_ready(decode.rid.as_str(), 123, None, 30000, 1));
            prefill.sink.try_send(chunk(id, "ok", true)).unwrap();
            decode.sink.try_send(chunk(decode.rid.as_str(), "ok", true)).unwrap();
            let mut tail = Vec::new();
            while let Some(bytes) = body.next().await {
                tail.extend_from_slice(&bytes.unwrap());
            }
            let tail = String::from_utf8(tail).unwrap();
            assert!(!tail.contains("event: READY"));
            assert_eq!(tail.matches("[DONE]").count(), 1);
            let response = pending.await.unwrap();
            assert_eq!(response.status(), 200);
            if stream {
                let data = to_bytes(response.into_body(), 65536).await.unwrap();
                let data = std::str::from_utf8(&data).unwrap();
                assert!(!data.contains("event: READY"));
                assert_eq!(data.matches("[DONE]").count(), 1);
            } else {
                assert_eq!(body_json(response).await["choices"][0]["message"]["content"], "ok");
            }
            assert_eq!(p.core.sample_ledger().1, Default::default());
            assert_eq!(d.core.sample_ledger().1, Default::default());
        }).await.expect("prepared P or D blocked waiting for its peer");
    }
}
