//! Bounded HTTP work. Each lane owns its workers and accepts a fixed
//! number of bodies, including clients still uploading or consuming results.
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::Request;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use bytes::BytesMut;
use core_affinity::CoreId;
use futures::StreamExt;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};

use crate::message::config::ServerArgs;

const SHORT_BYTES: usize = 32 * 1024;
const LONG_BYTES: usize = 8 * 1024 * 1024;
pub(crate) const RESPONSE_BYTES: usize = 16 * 1024 * 1024;
mod generation;
use generation::GenerationLane;

type Job = Box<dyn FnOnce() + Send>;

pub(crate) struct Lane {
    queue: flume::Sender<Job>,
    slots: Arc<Semaphore>,
    body_limit: usize,
    capacity: usize,
    rejected: std::sync::atomic::AtomicU64,
}

pub(crate) struct HttpWorkers {
    short: Lane,
    long: Lane,
    pub(crate) generation: GenerationLane,
    pub(crate) diagnostics: FanoutLimits,
    pub(crate) metric_scrapes: FanoutLimits,
}

/// Shared by all requests to this listener, not recreated for each HTTP call.
pub(crate) struct FanoutLimits {
    pub(crate) requests: Semaphore,
    pub(crate) peers: Arc<Semaphore>,
}

impl Default for FanoutLimits {
    fn default() -> Self {
        Self {
            requests: Semaphore::new(2),
            peers: Arc::new(Semaphore::new(16)),
        }
    }
}

impl HttpWorkers {
    pub(crate) fn new(
        args: &ServerArgs,
        utility_cores: &[CoreId],
        generation_cores: &[CoreId],
        threads: &mut Vec<JoinHandle<()>>,
    ) -> std::io::Result<Self> {
        let mut utility = utility_cores.iter().copied().cycle();
        Ok(Self {
            diagnostics: Default::default(),
            metric_scrapes: Default::default(),
            short: Lane::new(
                "utility-short",
                args.utility_workers,
                args.utility_capacity,
                SHORT_BYTES,
                &mut utility,
                threads,
            )?,
            long: Lane::new(
                "utility-long",
                args.utility_workers,
                args.utility_capacity,
                LONG_BYTES,
                &mut utility,
                threads,
            )?,
            generation: GenerationLane::new(args, generation_cores, threads)?,
        })
    }

    pub(crate) fn utility(&self, req: &Request) -> &Lane {
        if content_length(req).is_some_and(|n| n <= SHORT_BYTES) {
            &self.short
        } else {
            &self.long
        }
    }

    pub(crate) fn control(&self) -> &Lane {
        &self.short
    }

    pub(crate) fn metrics(&self, rank: u32) -> String {
        let mut metrics = String::new();
        for (name, lane) in [("short", &self.short), ("long", &self.long)] {
            use std::fmt::Write;
            let used = lane.capacity - lane.slots.available_permits();
            let rejected = lane.rejected.load(std::sync::atomic::Ordering::Relaxed);
            let _ = writeln!(
                metrics,
                "sglang:rust_http_in_flight{{lane=\"{name}\",dp_rank=\"{rank}\"}} {used}"
            );
            let _ = writeln!(
                metrics,
                "sglang:rust_http_rejected_total{{lane=\"{name}\",dp_rank=\"{rank}\"}} {rejected}"
            );
        }
        metrics.push_str(&self.generation.metrics(rank));
        metrics
    }
}

#[cfg(test)]
impl Default for HttpWorkers {
    fn default() -> Self {
        Self::new(&ServerArgs::default(), &[], &[], &mut Vec::new()).unwrap()
    }
}

fn content_length(req: &Request) -> Option<usize> {
    req.headers()
        .get(header::CONTENT_LENGTH)?
        .to_str()
        .ok()?
        .parse()
        .ok()
}

#[derive(Debug)]
pub(crate) struct WorkError(pub StatusCode, pub &'static str);

impl WorkError {
    /// A capacity rejection happens before generation/SSE starts. Both native
    /// and OpenAI routes expose the same machine-readable overload contract.
    pub(crate) fn overload_response(&self) -> Option<Response> {
        (self.0 == StatusCode::SERVICE_UNAVAILABLE
            && self.1.starts_with("HTTP preparation ")
            && self.1.ends_with("exhausted"))
        .then(|| {
            (
                self.0,
                [(header::RETRY_AFTER, "1")],
                axum::Json(serde_json::json!({"error": {
                    "message": self.1,
                    "type": "server_overloaded",
                    "code": "overloaded",
                    "param": null,
                }})),
            )
                .into_response()
        })
    }
}

impl Lane {
    fn new(
        name: &str,
        workers: usize,
        capacity: usize,
        body_limit: usize,
        cores: &mut impl Iterator<Item = CoreId>,
        threads: &mut Vec<JoinHandle<()>>,
    ) -> std::io::Result<Self> {
        let (queue, rx) = flume::bounded::<Job>(capacity);
        for i in 0..workers {
            let rx = rx.clone();
            let core = cores.next();
            threads.push(
                std::thread::Builder::new()
                    .name(format!("{name}-{i}"))
                    .spawn(move || {
                        if let Some(core) = core {
                            core_affinity::set_for_current(core);
                        }
                        while let Ok(job) = rx.recv() {
                            job();
                        }
                    })?,
            );
        }
        Ok(Self {
            queue,
            slots: Arc::new(Semaphore::new(capacity)),
            body_limit,
            capacity,
            rejected: Default::default(),
        })
    }

    /// Acquire before reading even a chunked upload. A dropped receiver marks a
    /// queued closure obsolete. Once started, the closure retains its lease.
    pub(crate) async fn run<T: Send + 'static>(
        &self,
        req: Request,
        work: impl FnOnce(Bytes, OwnedSemaphorePermit, &oneshot::Sender<T>) -> T + Send + 'static,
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
        if content_length(&req).is_some_and(|n| n > self.body_limit) {
            return Err(too_large());
        }
        let lease = match self.slots.clone().try_acquire_owned() {
            Ok(lease) => lease,
            Err(_) => {
                self.rejected
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // Dropping an unread large HTTP/1 upload can reset the socket
                // while AIgate is still writing, hiding our 503 as a broken
                // pipe/502. Discard frames without buffering or tokenization.
                // Byte and time limits still bound each rejected upload.
                self.discard_rejected_upload(req).await;
                return Err(WorkError(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "HTTP preparation capacity exhausted",
                ));
            }
        };
        tokio::time::timeout(Duration::from_secs(60), async {
            let mut stream = req.into_body().into_data_stream();
            let mut bytes = BytesMut::new();
            while let Some(chunk) = stream.next().await {
                let chunk = chunk
                    .map_err(|_| WorkError(StatusCode::BAD_REQUEST, "incomplete request body"))?;
                if chunk.len() > self.body_limit - bytes.len() {
                    return Err(too_large());
                }
                bytes.extend_from_slice(&chunk);
            }
            let (tx, rx) = oneshot::channel();
            self.queue
                .try_send(Box::new(move || {
                    if !tx.is_closed() {
                        let result = work(bytes.freeze(), lease, &tx);
                        let _ = tx.send(result);
                    }
                }))
                .map_err(|_| {
                    WorkError(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "HTTP preparation workers unavailable",
                    )
                })?;
            rx.await
                .map_err(|_| WorkError(StatusCode::SERVICE_UNAVAILABLE, "HTTP preparation stopped"))
        })
        .await
        .map_err(|_| WorkError(StatusCode::GATEWAY_TIMEOUT, "HTTP preparation timed out"))?
    }

    async fn discard_rejected_upload(&self, req: Request) {
        // An Expect client has not sent its body; return the final status
        // without eliciting 100 Continue or waiting for an upload it won't do.
        if req
            .headers()
            .get(header::EXPECT)
            .is_some_and(|value| value.as_bytes().eq_ignore_ascii_case(b"100-continue"))
        {
            return;
        }
        let _ = tokio::time::timeout(Duration::from_secs(60), async {
            let mut stream = req.into_body().into_data_stream();
            let mut remaining = self.body_limit;
            while let Some(Ok(chunk)) = stream.next().await {
                let Some(left) = remaining.checked_sub(chunk.len()) else {
                    break;
                };
                remaining = left;
            }
        })
        .await;
    }
}

/// Hyper may hold the last data frame after dropping the Axum body. Attach the
/// permit to the actual bytes so even a slow socket is charged until release.
pub(crate) fn leased_body(data: Vec<u8>, lease: OwnedSemaphorePermit) -> Body {
    struct Reply {
        data: Vec<u8>,
        _lease: OwnedSemaphorePermit,
    }
    impl AsRef<[u8]> for Reply {
        fn as_ref(&self) -> &[u8] {
            &self.data
        }
    }
    Body::from(Bytes::from_owner(Reply {
        data,
        _lease: lease,
    }))
}

pub(crate) trait Codec: Send + Sync {
    fn byte_level_bytes(&self, _id: u32) -> Option<Vec<u8>> {
        None
    }
    fn encode(&self, text: &str, specials: bool) -> Result<Vec<i64>, String>;
    fn dsv41_encoder(&self) -> Option<&Dsv41Encoder> {
        None
    }
    fn decode(&self, ids: &[u32], skip_specials: bool) -> Result<String, String>;
}

/// Per listener, not per worker. The default HF handles remain responsible
/// for continuations, detokenization, non-chat inputs and all other models.
pub(crate) struct Dsv41Encoder {
    pub segmented: bool,
    tokenizer: dynamo_tokenizers::Tokenizer,
}

impl Dsv41Encoder {
    pub(crate) fn load(args: &ServerArgs) -> Result<Option<Self>, String> {
        let segmented = match args.dsv41_prompt_encoder.as_str() {
            "default" => return Ok(None),
            "fastokens" => false,
            "fastokens-segmented" => true,
            other => return Err(format!("unknown V4.1 prompt encoder {other}")),
        };
        let file = sglang_processor::resolve_model_file(
            &args.tokenizer_path,
            args.revision.as_deref(),
            "tokenizer.json",
        )
        .ok_or("V4.1 fastokens requires tokenizer.json")?;
        let tokenizer = dynamo_tokenizers::FastTokenizer::from_file(&file)
            .map_err(|e| format!("failed to load V4.1 fastokens from {file}: {e}"))?;
        tracing::info!(segmented, "loaded DeepSeek V4.1 fastokens prompt encoder");
        Ok(Some(Self {
            segmented,
            tokenizer: Arc::new(tokenizer).into(),
        }))
    }

    pub(crate) fn encode(
        &self,
        prompt: &dynamo_renderer::RenderedPrompt,
    ) -> Result<Vec<i64>, String> {
        let encoding = if self.segmented {
            let segments = prompt
                .encode_segments()
                .ok_or("missing V4.1 prompt segments")?;
            self.tokenizer.encode_segments(&segments)
        } else {
            self.tokenizer.encode(prompt.as_str())
        }
        .map_err(|e| e.to_string())?;
        Ok(encoding
            .token_ids()
            .iter()
            .copied()
            .map(i64::from)
            .collect())
    }
}

pub(crate) struct DynamoCodec {
    dsv41: Option<Dsv41Encoder>,
    with_specials: dynamo_tokenizers::Tokenizer,
    without_specials: dynamo_tokenizers::Tokenizer,
    pieces: Option<sglang_processor::openai::TokenPieces>,
}
impl DynamoCodec {
    pub(crate) fn new(
        dsv41: Option<Dsv41Encoder>,
        with_specials: dynamo_tokenizers::Tokenizer,
        without_specials: dynamo_tokenizers::Tokenizer,
        pieces: Option<sglang_processor::openai::TokenPieces>,
    ) -> Self {
        Self {
            dsv41,
            with_specials,
            without_specials,
            pieces,
        }
    }
}
impl Codec for DynamoCodec {
    fn dsv41_encoder(&self) -> Option<&Dsv41Encoder> {
        self.dsv41.as_ref()
    }
    fn byte_level_bytes(&self, id: u32) -> Option<Vec<u8>> {
        self.pieces.as_ref()?.byte_level_bytes(id)
    }
    fn encode(&self, text: &str, specials: bool) -> Result<Vec<i64>, String> {
        let tokenizer = if specials {
            &self.with_specials
        } else {
            &self.without_specials
        };
        tokenizer
            .encode(text)
            .map(|e| e.token_ids().iter().copied().map(i64::from).collect())
            .map_err(|e| e.to_string())
    }
    fn decode(&self, ids: &[u32], skip_specials: bool) -> Result<String, String> {
        self.with_specials
            .decode(ids, skip_specials)
            .map(String::from)
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;

    fn request(size: usize) -> Request {
        Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_LENGTH, size)
            .body(Body::from(vec![b'x'; size]))
            .unwrap()
    }

    #[tokio::test]
    async fn generation_routes_preserve_overload_status_and_keep_cancellation_available() {
        use super::super::{app::AppState, native_api, openai};
        use crate::api_server::core::{CoreConfig, CoreHandle, CoreMetadata};
        use tower::ServiceExt;
        let args = Arc::new(ServerArgs::default());
        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, _abort_rx) = flume::unbounded();
        let workers = HttpWorkers::default();
        let _occupied = workers
            .generation
            .slots
            .clone()
            .acquire_many_owned(workers.generation.capacity as u32)
            .await
            .unwrap();
        let state = Arc::new(AppState {
            dp_registry: None,
            core: CoreHandle::new(
                intake_tx,
                abort_tx,
                CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    startup_ready: true,
                    is_disaggregation: true,
                    mm_limits: Default::default(),
                    media_url_policy: Default::default(),
                    metadata: CoreMetadata::from(args.as_ref()),
                },
            ),
            server_args: args,
            generation_policy: Default::default(),
            workers,
            codec: None,
            chat_formatter: None,
        });
        let router = native_api::routes()
            .merge(openai::routes())
            .with_state(state);
        for path in ["/generate", "/v1/chat/completions", "/v1/completions"] {
            for stream in [false, true] {
                let request = Request::post(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(format!(
                        r#"{{"rid":"paired-rid","stream":{stream}}}"#
                    )))
                    .unwrap();
                let response = router.clone().oneshot(request).await.unwrap();
                assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE, "{path}");
                assert_eq!(response.headers()[header::RETRY_AFTER], "1");
                let body: serde_json::Value =
                    serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap())
                        .unwrap();
                assert_eq!(body["error"]["code"], "overloaded");
                assert!(intake_rx.try_recv().is_err());
            }
        }
        let cancel = Request::post("/abort_request")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"rid":"paired-rid"}"#))
            .unwrap();
        assert_eq!(
            router.oneshot(cancel).await.unwrap().status(),
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn large_rejected_uploads_finish_with_503_instead_of_connection_reset() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let lane = Arc::new(
            Lane::new(
                "reject-test",
                1,
                1,
                64 * 1024 * 1024,
                &mut std::iter::empty(),
                &mut Vec::new(),
            )
            .unwrap(),
        );
        let _occupied = lane.slots.clone().acquire_owned().await.unwrap();
        let worker = lane.clone();
        let router = axum::Router::new().route(
            "/generate",
            axum::routing::post(move |req: Request| {
                let worker = worker.clone();
                async move {
                    worker
                        .run(req, |_, _, _| panic!("overload must not prepare a request"))
                        .await
                        .unwrap_err()
                        .overload_response()
                        .unwrap()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let result = tokio::time::timeout(Duration::from_secs(10), async {
            // Force the old early-drop path to close while the writer still has
            // data. Test both common Content-Length and chunked HTTP/1 uploads.
            for chunked in [false, true] {
                let mut socket = tokio::net::TcpStream::connect(addr).await.unwrap();
                let size = 16 * 1024 * 1024;
                let framing = if chunked { "Transfer-Encoding: chunked".to_string() }
                    else { format!("Content-Length: {size}") };
                socket.write_all(format!("POST /generate HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nConnection: close\r\n{framing}\r\n\r\n").as_bytes()).await.unwrap();
                let block = vec![b'x'; 64 * 1024];
                for _ in 0..size / block.len() {
                    if chunked { socket.write_all(b"10000\r\n").await.unwrap(); }
                    socket.write_all(&block).await.unwrap();
                    if chunked { socket.write_all(b"\r\n").await.unwrap(); }
                }
                if chunked { socket.write_all(b"0\r\n\r\n").await.unwrap(); }
                let mut response = String::new();
                socket.read_to_string(&mut response).await.unwrap();
                assert!(response.starts_with("HTTP/1.1 503"), "{response}");
                assert!(response.to_ascii_lowercase().contains("retry-after: 1\r\n"));
                let body: serde_json::Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
                assert_eq!(body["error"]["code"], "overloaded");
                assert_eq!(body["error"]["type"], "server_overloaded");
            }
            // Expect clients wait for the final status without uploading data.
            let mut socket = tokio::net::TcpStream::connect(addr).await.unwrap();
            socket.write_all(b"POST /generate HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: 16777216\r\nConnection: close\r\n\r\n").await.unwrap();
            let mut response = String::new();
            socket.read_to_string(&mut response).await.unwrap();
            assert!(response.starts_with("HTTP/1.1 503"), "{response}");
        }).await;
        server.abort();
        result.unwrap();
        assert_eq!(lane.rejected.load(std::sync::atomic::Ordering::Relaxed), 3);
        assert_eq!(lane.slots.available_permits(), 0);
    }

    #[tokio::test]
    async fn generation_preparation_runs_in_parallel_and_preserves_results() {
        // All jobs must enter before any can finish: a serial pool times out.
        for count in [2, 4] {
            let args = ServerArgs {
                tokenizer_worker_num: 1,
                rust_chat_prepare_workers: Some(count),
                rust_tokenizer_workers: Some(3),
                ..Default::default()
            };
            let mut threads = Vec::new();
            let workers = Arc::new(HttpWorkers::new(&args, &[], &[], &mut threads).unwrap());
            assert_eq!(workers.generation.capacity, args.rust_prepare_upload_slots);
            let (started_tx, mut started_rx) = tokio::sync::mpsc::unbounded_channel();
            let (release_tx, release_rx) = flume::unbounded();
            let mut tasks = Vec::new();
            for rid in 0..count {
                let workers = workers.clone();
                let started = started_tx.clone();
                let release = release_rx.clone();
                tasks.push(tokio::spawn(async move {
                    workers
                        .generation
                        .run(request(1), move |_, _lease, _| {
                            started.send(std::thread::current().id()).unwrap();
                            release.recv().unwrap();
                            rid
                        })
                        .await
                        .unwrap()
                }));
            }
            drop(started_tx);
            let parallel = tokio::time::timeout(Duration::from_secs(3), async {
                let mut ids = std::collections::HashSet::new();
                for _ in 0..count {
                    ids.insert(started_rx.recv().await.unwrap());
                }
                ids.len()
            })
            .await;
            // Always unblock workers, including when the timeout reports a regression.
            for _ in 0..count {
                release_tx.send(()).unwrap();
            }
            for (rid, task) in tasks.into_iter().enumerate() {
                assert_eq!(task.await.unwrap(), rid);
            }
            assert_eq!(
                workers.generation.slots.available_permits(),
                args.rust_prepare_upload_slots
            );
            drop(workers);
            for thread in threads {
                thread.join().unwrap();
            }
            assert_eq!(parallel.unwrap(), count);
        }
    }

    #[tokio::test]
    async fn cancelled_long_work_keeps_its_slot_without_delaying_short_or_generation() {
        let workers = Arc::new(
            HttpWorkers::new(
                &ServerArgs {
                    utility_capacity: 1,
                    ..Default::default()
                },
                &[],
                &[],
                &mut Vec::new(),
            )
            .unwrap(),
        );
        let (began, started) = oneshot::channel();
        let (release, barrier) = std::sync::mpsc::channel();
        let state = workers.clone();
        let task = tokio::spawn(async move {
            let req = request(SHORT_BYTES + 1);
            state
                .utility(&req)
                .run(req, move |_, _lease, _| {
                    began.send(()).unwrap();
                    barrier.recv().unwrap()
                })
                .await
        });
        started.await.unwrap();
        task.abort();
        let _ = task.await;
        let req = request(SHORT_BYTES + 1);
        assert!(matches!(
            workers.utility(&req).run(req, |_, _, _| ()).await,
            Err(WorkError(StatusCode::SERVICE_UNAVAILABLE, _))
        ));
        let req = request(1);
        assert!(workers.utility(&req).run(req, |_, _, _| ()).await.is_ok());
        assert!(
            workers
                .generation
                .run(request(1), |_, _, _| ())
                .await
                .is_ok()
        );
        release.send(()).unwrap();
        drop(
            tokio::time::timeout(Duration::from_secs(2), workers.long.slots.acquire())
                .await
                .unwrap()
                .unwrap(),
        );
    }

    #[tokio::test]
    async fn response_quota_follows_final_bytes_and_oversize_upload_is_rejected() {
        let workers = HttpWorkers::new(
            &ServerArgs {
                utility_capacity: 1,
                ..Default::default()
            },
            &[],
            &[],
            &mut Vec::new(),
        )
        .unwrap();
        let body = workers
            .short
            .run(request(1), |_, lease, _| leased_body(vec![0; 32], lease))
            .await
            .unwrap();
        let bytes = to_bytes(body, 32).await.unwrap();
        assert_eq!(workers.short.slots.available_permits(), 0);
        drop(bytes);
        assert_eq!(workers.short.slots.available_permits(), 1);
        let req = Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_LENGTH, 1)
            .body(Body::from(vec![0; SHORT_BYTES + 1]))
            .unwrap();
        assert!(matches!(
            workers.utility(&req).run(req, |_, _, _| ()).await,
            Err(WorkError(StatusCode::PAYLOAD_TOO_LARGE, _))
        ));
        assert_eq!(workers.short.slots.available_permits(), 1);
    }
}
