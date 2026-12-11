# Rust request preparation and CPU placement

The HTTP utility branch uses the existing AIgate request, RID, PD pairing and
cancellation contracts. This change requires Python and the Rust extension to be
built from the same source. No AIgate wire change is required.

## Structured Chat preparation

The processor host calls `lower_chat_value` with the already parsed request.
The rendered prompt's IDs stay in an owned Rust vector, separately from the
small lowered parameter object. They enter the existing native normalization
through `into_requests_with_ids`; they are never serialized as JSON numbers on
this path. Metadata still uses the same native schema and validation. The public
processor byte API remains compatible and assembles JSON only for callers that
need that wire representation.

Supported late typed fallback reuses the original parsed Chat and rendered
prompt. Full prompt encoding happens once; auxiliary stop strings can still be
encoded separately. Ingress owns the original public RID, internal generation
ticket and normalized PD fields throughout. There is no fallback after dispatch.
Single-choice token vectors move into the request without cloning. Non-PD
multiple choices retain the existing bounded fan-out; PD still requires `n=1`.
Multimodal requests retain the typed media path and truncation protections.

The source Chat JSON is released after preparation/binding, before waiting for
generation or streaming. Model renderers and typed parsing can still allocate
their own text views; this is not an assertion that every prompt copy is removed.

## CPU configuration

`--tokenizer-worker-num` remains the default count for both preparation and Core
encoding workers. `--rust-chat-prepare-workers` and `--rust-tokenizer-workers`
override those counts independently. Ordinary Chat already has IDs after the
preparation pool, so it usually bypasses the Core encoder pool.

An existing `--tokenizer-worker-num 8` deployment still creates eight preparation
and eight Core encoder threads per listener. For explicit independent sizing,
use `--rust-chat-prepare-workers 8 --rust-tokenizer-workers 8
--rust-http-workers 4`. These values do not change inference concurrency, DP
rank count, endpoint ports or AIgate request fields. Lower Core encoding workers
only after measuring native text-generation traffic; Chat and native text take
different paths through these pools.

`--rust-http-workers` defaults to **4**, independently of both encoding counts.
The Python CPU budget accounts for API, preparation, encoding, detokenization,
TM routing and utility workers, and retains the MM budget floor. With enough
CPUs, text worker groups get disjoint sets. With fewer CPUs, they share only the
assigned frontend set; they no longer fall back onto the scheduler reserve.
The frontend is fenced before Rust helper threads are created, so threads without
individual pinning also inherit the frontend CPU mask.

Local DP listeners partition CPU ownership using common NUMA CPU tables when
configured, otherwise global CPU IDs. Ownership is independent of each process's
position in its affinity list, so partial affinity overlap does not duplicate
ownership. Scheduler reserves are taken from each listener's assigned slice.
Each listener in a multi-listener partition needs at least two allowed CPUs;
insufficient or sparse masks fail with an actionable startup error. This planner
does not allocate resources across independent pods/process trees. Kubernetes
cpusets and quotas still determine actual resources; a visible quota mismatch is
reported, and increasing worker counts does not increase the quota.

## Generation admission and queues

These limits apply **per listener**, not per node. DP8 has eight independent
budgets; size container CPU/memory for their combined use.

| Flag | Default | Meaning |
|---|---:|---|
| `--rust-prepare-upload-slots` | 32 | Concurrent generation body uploads |
| `--rust-prepare-short-capacity` | 16 | Waiting short jobs, excluding running jobs |
| `--rust-prepare-long-capacity` | 16 | Waiting long jobs, excluding running jobs |
| `--rust-prepare-short-bytes` | 262144 | Actual received body byte threshold |
| `--rust-prepare-max-bytes` | 268435456 | Retained generation body payload bytes |
| `--rust-prepare-work-bytes` | 536870912 | Running preparation cost reservations |
| `--rust-prepare-upload-timeout-ms` | 60000 | Total body upload deadline |
| `--rust-prepare-queue-timeout-ms` | 60000 | Queue wait deadline after upload |
| `--rust-prepare-short-burst` | 3 | Maximum short selections before a waiting long job |
| `--rust-prepare-long-wait-ms` | 1000 | Long-job aging threshold |

The individual generation body limit stays 64 MiB; executing preparation has a
60-second response deadline after dequeue. None of these are inference deadlines.
Queue capacities no longer grow when the worker count increases. Upload permits
are released before queueing. Chunked bodies acquire byte credits before each
retained chunk; cancelled or rejected uploads release their credits.

Classification uses actual body bytes, not untrusted Content-Length or claimed
token counts. It is an estimate of preparation cost, not a model context limit.
Remote media URLs can represent much more work than their JSON size; the MM
workers and media limits continue to govern that stage.

One shared, non-preemptive pool serves both queues. Empty queues lend execution
capacity to the other class. Burst limits and aging prevent indefinite long-job
starvation. An aged long job also stops new short work from consuming the memory
credits it needs; existing work drains first. There is no reserved short-only
worker: a short request can still wait for running long encodes to finish.

Running work reserves `8 * body_bytes + 64 KiB`, with saturating arithmetic. This
is a conservative scheduling estimate, **not a hard RSS cap**: tokenizer scratch,
allocator overhead, Core/Scheduler buffers and media memory are additional.
A job larger than the configured work budget is rejected instead of queued
forever. Work credits remain charged until the CPU callback finishes, even when
the HTTP receiver is gone. Body credits follow the actual `Bytes` owner.
Prepared output passed to Core is governed by the existing Core limits.

Queue deadline/HTTP disconnect removes a waiting job and drops its body without
waiting for a worker to become available. An executing tokenizer call is not
preempted. The existing Ingress checks still stop cancelled generations from
being submitted; this change does not introduce a new pre-body RID protocol.

Capacity/byte-budget failures return HTTP 503, `Retry-After: 1`,
`error.type=server_overloaded`, `error.code=overloaded`. Overload uploads are
discarded without buffering within byte/time limits, preserving the existing
HTTP/1 handling. Body size failures return 413; deadlines return 504. Cancellation
and liveness endpoints do not enter the generation preparation queues.

## Observability and validation

Existing `rust_http_in_flight{lane="generation"}` and `rust_http_rejected_total`
remain available. Additional per-DP-rank metrics are:

- `sglang:rust_prepare_uploading`, `running`, `body_bytes`, `work_bytes`.
- `sglang:rust_prepare_queued{class="short|long"}`.
- `sglang:rust_prepare_queue_seconds_total`, `work_seconds_total`,
  `completed_total`, with the same bounded class/rank labels.

Work seconds measure callback wall time, not CPU utilization; completed counts
worker entries, not successful inference requests. These do not increment the
existing Python-compatible generation lifecycle counters. Node base-port metrics
aggregation uses the existing all-rank collection path.

CPU regressions cover token-buffer ownership, fallback encoding count, queue
fairness, class capacities, chunked overload, waiting/running cancellation,
CPU partitioning and config handoff. Existing AIgate/PD and request lifecycle
tests remain required. Real DCU performance must be measured with fixed prompt
lengths/concurrency and sufficient CPU quotas; CPU tests do not establish a PD
throughput gain.
