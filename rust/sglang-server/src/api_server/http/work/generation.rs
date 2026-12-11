//! Bounded generation uploads and fair, non-preemptive CPU preparation.
//! Body bytes follow the allocation; running-work credits follow the worker,
//! even after its HTTP receiver times out. Neither budget is a process RSS cap.
use super::*;
use std::collections::VecDeque;
use std::sync::{
    Condvar, Mutex, Weak,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};
use std::time::Instant;

const BODY_LIMIT: usize = 64 * 1024 * 1024;

struct ByteBudget {
    used: AtomicUsize,
    limit: usize,
}
struct BodyLease {
    budget: Arc<ByteBudget>,
    bytes: usize,
}
impl BodyLease {
    fn grow(&mut self, bytes: usize) -> Result<(), WorkError> {
        self.budget
            .used
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(bytes)
                    .filter(|next| *next <= self.budget.limit)
            })
            .map_err(|_| overloaded("HTTP preparation body byte budget exhausted"))?;
        self.bytes += bytes;
        Ok(())
    }
}
impl Drop for BodyLease {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}
struct BodyData {
    bytes: Vec<u8>,
    _lease: BodyLease,
}
impl AsRef<[u8]> for BodyData {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

struct Entry {
    id: u64,
    queued: Instant,
    weight: usize,
    run: Box<dyn FnOnce(WorkPermit) + Send>,
}
#[derive(Default)]
struct State {
    queues: [VecDeque<Entry>; 2],
    short_streak: usize,
    running: usize,
    work_bytes: usize,
    closed: bool,
}
struct Shared {
    state: Mutex<State>,
    wake: Condvar,
    capacities: [usize; 2],
    work_limit: usize,
    burst: usize,
    age: Duration,
    completed: [AtomicU64; 2],
    wait_ns: [AtomicU64; 2],
    run_ns: [AtomicU64; 2],
}
impl Shared {
    fn take(self: &Arc<Self>) -> Option<(Entry, WorkPermit)> {
        let mut state = self.state.lock().unwrap();
        loop {
            if state.closed {
                return None;
            }
            let available = self.work_limit - state.work_bytes;
            let short = state.queues[0]
                .front()
                .is_some_and(|e| e.weight <= available);
            let long_waiting = state.queues[1].front();
            let prefer_long = long_waiting.is_some_and(|e| {
                e.queued.elapsed() >= self.age || state.short_streak >= self.burst
            });
            // Stop admitting new short jobs when an aged long job needs running
            // work to drain. Otherwise small jobs could monopolize byte credits.
            let selected = if prefer_long {
                long_waiting.filter(|e| e.weight <= available).map(|_| 1)
            } else if short {
                Some(0)
            } else {
                long_waiting.filter(|e| e.weight <= available).map(|_| 1)
            };
            if let Some(class) = selected {
                let entry = state.queues[class].pop_front().unwrap();
                state.short_streak = if class == 0 {
                    state.short_streak.saturating_add(1)
                } else {
                    0
                };
                state.running += 1;
                state.work_bytes += entry.weight;
                self.wait_ns[class]
                    .fetch_add(entry.queued.elapsed().as_nanos() as u64, Ordering::Relaxed);
                let permit = WorkPermit {
                    shared: self.clone(),
                    weight: entry.weight,
                    class,
                    start: Instant::now(),
                };
                return Some((entry, permit));
            }
            state = self.wake.wait(state).unwrap();
        }
    }
}

pub(crate) struct WorkPermit {
    shared: Arc<Shared>,
    weight: usize,
    class: usize,
    start: Instant,
}
impl Drop for WorkPermit {
    fn drop(&mut self) {
        let mut state = self.shared.state.lock().unwrap();
        state.running -= 1;
        state.work_bytes -= self.weight;
        self.shared.run_ns[self.class]
            .fetch_add(self.start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.shared.completed[self.class].fetch_add(1, Ordering::Relaxed);
        self.shared.wake.notify_all();
    }
}
// Removing a queued entry drops its body immediately, even when all workers are
// stuck in non-preemptible encodes. Running entries retain their own leases.
struct QueueGuard {
    shared: Weak<Shared>,
    id: u64,
}
impl Drop for QueueGuard {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.upgrade() {
            let mut state = shared.state.lock().unwrap();
            for queue in &mut state.queues {
                if let Some(index) = queue.iter().position(|e| e.id == self.id) {
                    queue.remove(index);
                }
            }
            shared.wake.notify_all();
        }
    }
}

pub(crate) struct GenerationLane {
    shared: Arc<Shared>,
    body_budget: Arc<ByteBudget>,
    pub(super) slots: Arc<Semaphore>,
    pub(super) capacity: usize,
    short_bytes: usize,
    upload_timeout: Duration,
    queue_timeout: Duration,
    next_id: AtomicU64,
    rejected: AtomicU64,
}
impl Drop for GenerationLane {
    fn drop(&mut self) {
        let mut state = self.shared.state.lock().unwrap();
        state.closed = true;
        state.queues.iter_mut().for_each(VecDeque::clear);
        self.shared.wake.notify_all();
    }
}
fn overloaded(message: &'static str) -> WorkError {
    WorkError(StatusCode::SERVICE_UNAVAILABLE, message)
}
fn timed_out(message: &'static str) -> WorkError {
    WorkError(StatusCode::GATEWAY_TIMEOUT, message)
}

impl GenerationLane {
    pub(super) fn new(
        args: &ServerArgs,
        cores: &[CoreId],
        threads: &mut Vec<JoinHandle<()>>,
    ) -> std::io::Result<Self> {
        let values = [
            args.rust_prepare_short_capacity,
            args.rust_prepare_long_capacity,
            args.rust_prepare_upload_slots,
            args.rust_prepare_max_bytes,
            args.rust_prepare_work_bytes,
            args.rust_prepare_short_bytes,
            args.rust_prepare_upload_timeout_ms,
            args.rust_prepare_queue_timeout_ms,
            args.rust_prepare_short_burst,
            args.rust_prepare_long_wait_ms,
        ];
        if values.contains(&0) || args.rust_prepare_short_bytes > BODY_LIMIT {
            return Err(std::io::Error::other("invalid Rust preparation limits"));
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            wake: Condvar::new(),
            capacities: [
                args.rust_prepare_short_capacity,
                args.rust_prepare_long_capacity,
            ],
            work_limit: args.rust_prepare_work_bytes,
            burst: args.rust_prepare_short_burst,
            age: Duration::from_millis(args.rust_prepare_long_wait_ms as u64),
            completed: Default::default(),
            wait_ns: Default::default(),
            run_ns: Default::default(),
        });
        // Construct the owner first: a thread creation failure closes and wakes
        // any workers already spawned instead of leaking waiting threads.
        let lane = Self {
            shared,
            body_budget: Arc::new(ByteBudget {
                used: AtomicUsize::new(0),
                limit: args.rust_prepare_max_bytes,
            }),
            slots: Arc::new(Semaphore::new(args.rust_prepare_upload_slots)),
            capacity: args.rust_prepare_upload_slots,
            short_bytes: args.rust_prepare_short_bytes,
            upload_timeout: Duration::from_millis(args.rust_prepare_upload_timeout_ms as u64),
            queue_timeout: Duration::from_millis(args.rust_prepare_queue_timeout_ms as u64),
            next_id: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
        };
        for i in 0..args.chat_prepare_workers() {
            let shared = lane.shared.clone();
            let core = (!cores.is_empty()).then(|| cores[i % cores.len()]);
            threads.push(
                std::thread::Builder::new()
                    .name(format!("chat-prepare-{i}"))
                    .spawn(move || {
                        if let Some(core) = core {
                            core_affinity::set_for_current(core);
                        }
                        while let Some((entry, permit)) = shared.take() {
                            (entry.run)(permit);
                        }
                    })?,
            );
        }
        Ok(lane)
    }

    pub(crate) async fn run<T: Send + 'static>(
        &self,
        req: Request,
        work: impl FnOnce(Bytes, (), &oneshot::Sender<T>) -> T + Send + 'static,
    ) -> Result<T, WorkError> {
        let result = self.run_inner(req, work).await;
        if result
            .as_ref()
            .err()
            .is_some_and(|e| e.0 == StatusCode::SERVICE_UNAVAILABLE)
        {
            self.rejected.fetch_add(1, Ordering::Relaxed);
        }
        result
    }

    async fn run_inner<T: Send + 'static>(
        &self,
        req: Request,
        work: impl FnOnce(Bytes, (), &oneshot::Sender<T>) -> T + Send + 'static,
    ) -> Result<T, WorkError> {
        let mime = req
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if mime != "application/json"
            && !(mime.starts_with("application/") && mime.ends_with("+json"))
        {
            return Err(WorkError(
                StatusCode::BAD_REQUEST,
                "Expected request with JSON Content-Type",
            ));
        }
        let too_large = || {
            WorkError(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request exceeds the HTTP preparation byte limit",
            )
        };
        if content_length(&req).is_some_and(|n| n > BODY_LIMIT) {
            return Err(too_large());
        }
        let upload = match self.slots.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(_) => {
                discard(req, self.upload_timeout).await;
                return Err(overloaded("HTTP preparation upload capacity exhausted"));
            }
        };
        let mut byte_overload = false;
        let bytes = tokio::time::timeout(self.upload_timeout, async {
            let mut lease = BodyLease {
                budget: self.body_budget.clone(),
                bytes: 0,
            };
            let mut data = Vec::new();
            let mut stream = req.into_body().into_data_stream();
            while let Some(chunk) = stream.next().await {
                let chunk = chunk
                    .map_err(|_| WorkError(StatusCode::BAD_REQUEST, "incomplete request body"))?;
                if chunk.len() > BODY_LIMIT - data.len() {
                    return Err(too_large());
                }
                if let Err(error) = lease.grow(chunk.len()) {
                    byte_overload = true;
                    // Preserve the HTTP/1 overload response while the peer is
                    // still writing; no additional bytes are retained.
                    let mut remaining = BODY_LIMIT - data.len() - chunk.len();
                    drop(data);
                    drop(lease);
                    while let Some(Ok(chunk)) = stream.next().await {
                        let Some(left) = remaining.checked_sub(chunk.len()) else {
                            break;
                        };
                        remaining = left;
                    }
                    return Err(error);
                }
                data.extend_from_slice(&chunk);
            }
            Ok(Bytes::from_owner(BodyData {
                bytes: data,
                _lease: lease,
            }))
        })
        .await
        .map_err(|_| {
            if byte_overload {
                overloaded("HTTP preparation body byte budget exhausted")
            } else {
                timed_out("HTTP preparation upload timed out")
            }
        })??;
        drop(upload);
        let class = usize::from(bytes.len() > self.short_bytes);
        // Conservative scheduling estimate, separate from exact payload-byte
        // accounting. The tokenizer/JSON allocator can have additional scratch.
        let weight = bytes.len().saturating_mul(8).saturating_add(64 * 1024);
        if weight > self.shared.work_limit {
            return Err(overloaded("HTTP preparation working byte budget exhausted"));
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        let (start_tx, start_rx) = oneshot::channel();
        {
            let mut state = self.shared.state.lock().unwrap();
            if state.closed || state.queues[class].len() >= self.shared.capacities[class] {
                return Err(overloaded("HTTP preparation queue capacity exhausted"));
            }
            state.queues[class].push_back(Entry {
                id,
                queued: Instant::now(),
                weight,
                run: Box::new(move |permit| {
                    if !tx.is_closed() && start_tx.send(()).is_ok() {
                        let _running = permit;
                        let result = work(bytes, (), &tx);
                        let _ = tx.send(result);
                    }
                }),
            });
            self.shared.wake.notify_all();
        }
        let _queued = QueueGuard {
            shared: Arc::downgrade(&self.shared),
            id,
        };
        tokio::time::timeout(self.queue_timeout, start_rx)
            .await
            .map_err(|_| timed_out("HTTP preparation queue timed out"))?
            .map_err(|_| overloaded("HTTP preparation stopped"))?;
        tokio::time::timeout(Duration::from_secs(60), rx)
            .await
            .map_err(|_| timed_out("HTTP preparation timed out"))?
            .map_err(|_| overloaded("HTTP preparation stopped"))
    }

    pub(super) fn metrics(&self, rank: u32) -> String {
        use std::fmt::Write;
        let state = self.shared.state.lock().unwrap();
        let uploads = self.capacity - self.slots.available_permits();
        let mut out = format!(
            "sglang:rust_http_in_flight{{lane=\"generation\",dp_rank=\"{rank}\"}} {}\nsglang:rust_http_rejected_total{{lane=\"generation\",dp_rank=\"{rank}\"}} {}\n",
            uploads + state.running + state.queues.iter().map(VecDeque::len).sum::<usize>(),
            self.rejected.load(Ordering::Relaxed)
        );
        for (name, value) in [
            ("uploading", uploads),
            ("running", state.running),
            ("body_bytes", self.body_budget.used.load(Ordering::Relaxed)),
            ("work_bytes", state.work_bytes),
        ] {
            let _ = writeln!(
                out,
                "sglang:rust_prepare_{name}{{dp_rank=\"{rank}\"}} {value}"
            );
        }
        for (i, class) in ["short", "long"].iter().enumerate() {
            let _ = writeln!(
                out,
                "sglang:rust_prepare_queued{{class=\"{class}\",dp_rank=\"{rank}\"}} {}",
                state.queues[i].len()
            );
            for (name, value) in [
                (
                    "queue_seconds_total",
                    self.shared.wait_ns[i].load(Ordering::Relaxed) as f64 / 1e9,
                ),
                (
                    "work_seconds_total",
                    self.shared.run_ns[i].load(Ordering::Relaxed) as f64 / 1e9,
                ),
                (
                    "completed_total",
                    self.shared.completed[i].load(Ordering::Relaxed) as f64,
                ),
            ] {
                let _ = writeln!(
                    out,
                    "sglang:rust_prepare_{name}{{class=\"{class}\",dp_rank=\"{rank}\"}} {value}"
                );
            }
        }
        out
    }
}

async fn discard(req: Request, timeout: Duration) {
    if req
        .headers()
        .get(header::EXPECT)
        .is_some_and(|v| v.as_bytes().eq_ignore_ascii_case(b"100-continue"))
    {
        return;
    }
    let _ = tokio::time::timeout(timeout, async {
        let mut stream = req.into_body().into_data_stream();
        let mut remaining = BODY_LIMIT;
        while let Some(Ok(chunk)) = stream.next().await {
            let Some(left) = remaining.checked_sub(chunk.len()) else {
                break;
            };
            remaining = left;
        }
    })
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request(n: usize) -> Request {
        Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(vec![b'x'; n]))
            .unwrap()
    }
    fn make_lane(args: &ServerArgs) -> (Arc<GenerationLane>, Vec<JoinHandle<()>>) {
        let mut threads = Vec::new();
        let lane = Arc::new(GenerationLane::new(args, &[], &mut threads).unwrap());
        (lane, threads)
    }
    async fn queued(lane: &GenerationLane, count: usize) {
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if lane
                    .shared
                    .state
                    .lock()
                    .unwrap()
                    .queues
                    .iter()
                    .map(VecDeque::len)
                    .sum::<usize>()
                    == count
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }
    fn stop(lane: Arc<GenerationLane>, threads: Vec<JoinHandle<()>>) {
        drop(lane);
        for thread in threads {
            thread.join().unwrap();
        }
    }

    #[test]
    fn fair_selection_bounds_short_burst_and_ages_long_jobs() {
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            wake: Condvar::new(),
            capacities: [8, 8],
            work_limit: 100,
            burst: 2,
            age: Duration::from_secs(1),
            completed: Default::default(),
            wait_ns: Default::default(),
            run_ns: Default::default(),
        });
        {
            let mut state = shared.state.lock().unwrap();
            for id in 0..4 {
                state.queues[0].push_back(Entry {
                    id,
                    queued: Instant::now(),
                    weight: 1,
                    run: Box::new(drop),
                });
            }
            for id in 100..102 {
                state.queues[1].push_back(Entry {
                    id,
                    queued: Instant::now(),
                    weight: 80,
                    run: Box::new(drop),
                });
            }
        }
        for expected in [0, 1, 100] {
            let (entry, permit) = shared.take().unwrap();
            assert_eq!(entry.id, expected);
            drop(permit);
        }
        shared.state.lock().unwrap().queues[1][0].queued = Instant::now() - Duration::from_secs(2);
        let (entry, permit) = shared.take().unwrap();
        assert_eq!(entry.id, 101);
        drop(permit);
        let (entry, permit) = shared.take().unwrap();
        assert_eq!(entry.id, 2);
        drop(permit);
        assert_eq!(shared.state.lock().unwrap().work_bytes, 0);
    }

    #[tokio::test]
    async fn queued_disconnect_and_deadline_free_bytes_while_encoder_is_blocked() {
        for timeout in [false, true] {
            let args = ServerArgs {
                rust_chat_prepare_workers: Some(1),
                rust_prepare_queue_timeout_ms: if timeout { 30 } else { 60000 },
                ..Default::default()
            };
            let (lane, threads) = make_lane(&args);
            let (started, start) = oneshot::channel();
            let (release, gate) = flume::bounded(1);
            let owner = lane.clone();
            let first = tokio::spawn(async move {
                owner
                    .run(request(1), move |_body, _lease, _| {
                        started.send(()).unwrap();
                        gate.recv_timeout(Duration::from_secs(5)).unwrap();
                    })
                    .await
            });
            start.await.unwrap();
            let owner = lane.clone();
            let second = tokio::spawn(async move {
                owner
                    .run(request(100), |_, _, _| -> () {
                        panic!("cancelled queued job executed")
                    })
                    .await
            });
            queued(&lane, 1).await;
            assert_eq!(lane.body_budget.used.load(Ordering::Relaxed), 101);
            if timeout {
                assert_eq!(
                    second.await.unwrap().unwrap_err().0,
                    StatusCode::GATEWAY_TIMEOUT
                );
            } else {
                second.abort();
                let _ = second.await;
            }
            assert_eq!(lane.body_budget.used.load(Ordering::Relaxed), 1);
            assert_eq!(lane.shared.state.lock().unwrap().running, 1);
            release.send(()).unwrap();
            first.await.unwrap().unwrap();
            assert_eq!(lane.body_budget.used.load(Ordering::Relaxed), 0);
            stop(lane, threads);
        }
    }

    #[tokio::test]
    async fn running_disconnect_keeps_memory_charged_until_encode_finishes() {
        let (lane, threads) = make_lane(&ServerArgs::default());
        let (started, start) = oneshot::channel();
        let (release, gate) = flume::bounded(1);
        let owner = lane.clone();
        let first = tokio::spawn(async move {
            owner
                .run(request(100), move |_body, _lease, _| {
                    started.send(()).unwrap();
                    gate.recv_timeout(Duration::from_secs(5)).unwrap();
                })
                .await
        });
        start.await.unwrap();
        first.abort();
        let _ = first.await;
        assert_eq!(lane.body_budget.used.load(Ordering::Relaxed), 100);
        assert!(lane.shared.state.lock().unwrap().work_bytes > 0);
        release.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while lane.body_budget.used.load(Ordering::Relaxed) != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        stop(lane, threads);
    }

    #[tokio::test]
    async fn class_capacity_is_independent_and_full_long_queue_does_not_reject_short() {
        let args = ServerArgs {
            rust_chat_prepare_workers: Some(1),
            rust_prepare_short_bytes: 10,
            rust_prepare_short_capacity: 1,
            rust_prepare_long_capacity: 1,
            ..Default::default()
        };
        let (lane, threads) = make_lane(&args);
        let (started, start) = oneshot::channel();
        let (release, gate) = flume::bounded(1);
        let owner = lane.clone();
        let first = tokio::spawn(async move {
            owner
                .run(request(1), move |_, _, _| {
                    started.send(()).unwrap();
                    gate.recv_timeout(Duration::from_secs(5)).unwrap();
                })
                .await
        });
        start.await.unwrap();
        let owner = lane.clone();
        let long = tokio::spawn(async move { owner.run(request(20), |_, _, _| 20).await });
        queued(&lane, 1).await;
        assert_eq!(
            lane.run(request(21), |_, _, _| ()).await.unwrap_err().0,
            StatusCode::SERVICE_UNAVAILABLE
        );
        let owner = lane.clone();
        let short = tokio::spawn(async move { owner.run(request(2), |_, _, _| 2).await });
        queued(&lane, 2).await;
        assert_eq!(
            lane.slots.available_permits(),
            args.rust_prepare_upload_slots
        );
        release.send(()).unwrap();
        first.await.unwrap().unwrap();
        assert_eq!(short.await.unwrap().unwrap(), 2);
        assert_eq!(long.await.unwrap().unwrap(), 20);
        stop(lane, threads);
        for count in [1, 8] {
            let (lane, threads) = make_lane(&ServerArgs {
                rust_chat_prepare_workers: Some(count),
                ..args.clone()
            });
            assert_eq!(lane.shared.capacities, [1, 1]);
            stop(lane, threads);
        }
    }

    #[tokio::test]
    async fn chunked_upload_overload_returns_503_and_restores_byte_credits() {
        let (lane, threads) = make_lane(&ServerArgs {
            rust_prepare_max_bytes: 6,
            ..Default::default()
        });
        let chunks = futures::stream::iter([
            Ok::<_, std::io::Error>(Bytes::from_static(b"1234")),
            Ok(Bytes::from_static(b"5678")),
        ]);
        let req = Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from_stream(chunks))
            .unwrap();
        let error = lane.run(req, |_, _, _| ()).await.unwrap_err();
        assert_eq!(error.0, StatusCode::SERVICE_UNAVAILABLE);
        let response = error.overload_response().unwrap();
        assert_eq!(response.headers()[header::RETRY_AFTER], "1");
        assert_eq!(lane.body_budget.used.load(Ordering::Relaxed), 0);
        assert_eq!(lane.slots.available_permits(), lane.capacity);
        stop(lane, threads);
    }
}
