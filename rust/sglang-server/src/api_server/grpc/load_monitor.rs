//! AIgate's versioned, rank-local load subscription. No scheduler RPCs or KV-event dependency.
use std::sync::Arc;
use std::time::Duration;

use sglang_api_types::loadmonitor::v2::{
    self as wire, load_monitor_service_server::LoadMonitorService,
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status, Streaming};

use crate::api_server::core::CoreHandle;
use crate::utils::load_stream::SampleSlot;

pub(crate) struct LoadService {
    slot: Arc<SampleSlot>,
    core: CoreHandle,
    shutdown: flume::Receiver<()>,
}

impl LoadService {
    pub fn new(slot: Arc<SampleSlot>, core: CoreHandle, shutdown: flume::Receiver<()>) -> Self {
        Self {
            slot,
            core,
            shutdown,
        }
    }
}

async fn send(
    tx: &mpsc::Sender<Result<wire::WorkerFrame, Status>>,
    payload: wire::worker_frame::Payload,
    deadline: tokio::time::Instant,
) -> bool {
    matches!(
        tokio::time::timeout_at(
            deadline,
            tx.send(Ok(wire::WorkerFrame {
                payload: Some(payload)
            }))
        )
        .await,
        Ok(Ok(()))
    )
}

#[tonic::async_trait]
impl LoadMonitorService for LoadService {
    type MonitorStream = ReceiverStream<Result<wire::WorkerFrame, Status>>;

    async fn monitor(
        &self,
        request: Request<Streaming<wire::RouterFrame>>,
    ) -> Result<Response<Self::MonitorStream>, Status> {
        let permit = self
            .slot
            .subscribers
            .clone()
            .try_acquire_owned()
            .map_err(|_| Status::resource_exhausted("rank subscription limit reached"))?;
        let mut input = request.into_inner();
        let first = tokio::time::timeout(Duration::from_secs(5), input.message())
            .await
            .map_err(|_| Status::deadline_exceeded("registration deadline exceeded"))??;
        let Some(wire::RouterFrame {
            payload: Some(wire::router_frame::Payload::Register(register)),
        }) = first
        else {
            return Err(Status::invalid_argument(
                "first frame must be RegisterRequest",
            ));
        };
        let slot = self.slot.clone();
        if register.expected_identity.as_ref() != Some(&slot.config.identity.wire()) {
            return Err(Status::failed_precondition(
                "selected scheduler instance is no longer serving",
            ));
        }
        let interval = if register.report_interval_ms == 0 {
            slot.config.sample_interval_ms
        } else {
            register.report_interval_ms
        };
        let lease = if register.lease_ttl_ms == 0 {
            15000
        } else {
            register.lease_ttl_ms
        };
        if register.router_id.is_empty()
            || register.router_id.len() > 256
            || interval < slot.config.sample_interval_ms
            || interval > slot.config.sample_ttl_ms / 2
            || !(1000..=60000).contains(&lease)
        {
            return Err(Status::invalid_argument(
                "invalid router ID, report interval or lease",
            ));
        }
        let (tx, rx) = mpsc::channel(1);
        let core = self.core.clone();
        let shutdown = self.shutdown.clone();
        tokio::spawn(async move {
            let _permit = permit;
            let mut deadline = tokio::time::Instant::now() + Duration::from_millis(lease);
            if !send(
                &tx,
                wire::worker_frame::Payload::Registered(wire::RegisterResponse {
                    identity: Some(slot.config.identity.wire()),
                    report_interval_ms: interval,
                    lease_ttl_ms: lease,
                    renew_after_ms: lease / 3,
                    sample_ttl_ms: slot.config.sample_ttl_ms,
                    server_tick_ms: slot.tick_ms(),
                    probe_id: register.probe_id,
                }),
                deadline,
            )
            .await
            {
                return;
            }
            let mut timer = tokio::time::interval(Duration::from_millis(interval));
            timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            let mut sent_seq = 0;
            let mut state_seq = 0;
            let mut previous_state = wire::ServingState::Unspecified;
            loop {
                tokio::select! {
                    biased;
                    _ = shutdown.recv_async() => {
                        let _ = send(&tx, wire::worker_frame::Payload::Status(wire::StatusUpdate {
                            state: wire::ServingState::Draining as i32, state_seq: state_seq + 1,
                        }), tokio::time::Instant::now() + Duration::from_millis(100)).await;
                        break;
                    }
                    _ = tokio::time::sleep_until(deadline) => break,
                    _ = tx.closed() => break,
                    incoming = input.message() => {
                        match incoming {
                            Ok(Some(wire::RouterFrame { payload: Some(wire::router_frame::Payload::KeepAlive(keep)) })) => {
                                deadline = tokio::time::Instant::now() + Duration::from_millis(lease);
                                if !send(&tx, wire::worker_frame::Payload::KeepAliveAck(wire::KeepAliveAck {
                                    probe_id: keep.probe_id, server_tick_ms: slot.tick_ms(),
                                }), deadline).await { break; }
                            }
                            Ok(Some(wire::RouterFrame { payload: Some(wire::router_frame::Payload::Stop(_)) })) | Ok(None) | Err(_) => break,
                            _ => {
                                let _ = tx.try_send(Err(Status::invalid_argument("unexpected frame after registration")));
                                break;
                            }
                        }
                    }
                    _ = timer.tick() => {
                        let sample = slot.latest.borrow().clone();
                        let state = if !slot.config.ready() || !core.is_ready() { wire::ServingState::Warming }
                            else if sample.as_ref().is_some_and(|s| s.taken.elapsed().as_millis() < slot.config.sample_ttl_ms as u128) { wire::ServingState::Ready }
                            else { wire::ServingState::Stale };
                        if state != previous_state {
                            state_seq += 1;
                            if !send(&tx, wire::worker_frame::Payload::Status(wire::StatusUpdate { state: state as i32, state_seq }), deadline).await { break; }
                            previous_state = state;
                        }
                        if state == wire::ServingState::Ready && let Some(sample) = sample && sample.seq > sent_seq {
                            if !send(&tx, wire::worker_frame::Payload::Report(wire::LoadReport {
                                identity: Some(slot.config.identity.wire()), sample_seq: sample.seq,
                                sample_tick_ms: sample.tick_ms, sample_ttl_ms: slot.config.sample_ttl_ms,
                                load: Some(sample.load.clone()),
                            }), deadline).await { break; }
                            sent_seq = sample.seq;
                        }
                    }
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(rx)))
    }
}
