# sglang-server

`sglang-server` is SGLang's Rust HTTP frontend and request-processing pipeline. It exchanges typed requests and responses with the Python scheduler while keeping latency-sensitive work outside Python.

## Serving OpenAI traffic through AIgate

The four HTTP endpoints, discovery capabilities, metrics address and a
read-only interface probe are documented in
[AIgate HTTP interface contract](AIGATE_HTTP_INTERFACES.md).

For single-tokenization AIgate integration, use the current Chinese
[protocol and migration guide](AIGATE_SINGLE_TOKENIZATION_INTEGRATION.md).
It specifies the binary artifact, execution headers, supported text profile,
P/D routing and cancellation, and the changes needed in AIgate.
An [offline HTML edition](AIGATE_SINGLE_TOKENIZATION_INTEGRATION.html)
includes detailed request-dispatch, inference, load-routing, identity and
cancellation diagrams. Regenerate it with
`python scripts/render_aigate_integration.py` (requires Python-Markdown).

Current response fields, nested objects, freshness, and rank coverage are
documented separately (Chinese, checked 2026-12-10):

- [Server discovery and rank diagnostics](SERVER_INFO_API.md).
- [Legacy `/v1/loads` snapshots](V1_LOADS_API.md).
- [Direct-rank `/v2/loads` ledger and scheduler state](V2_LOADS_API.md).
- [Prometheus `/metrics` and node aggregation](METRICS_API.md).

The base listener's `/server_info` includes the Engine's v2 rank addresses and
startup identities (`rank_directory_version: 1`), but only its own runtime state.
AIgate reads this directory without peer HTTP discovery; v2 subscriptions still
validate each identity. Use `/server_info/dp` for bounded Engine-wide DP diagnostics.

For the opt-in single-collector P/D member directory, see
[the implementation and AIgate integration contract](DP_STATE_AIGATE.md).
It requires coordinated AIgate changes; the collector does not proxy inference.
The standalone [AIgate integration requirements](AIGATE_PD_STATE_INTEGRATION.md)
specify wire fields, paired requests, code touchpoints, and acceptance criteria.

Build the Rust extension and install the Python package from the same checkout.
Set `SGLANG_RUST_SERVER=1` on the engine and use its usual
`python -m sglang.launch_server` command. An image with the matching
extension already installed can also set `SGLANG_RUST_BUILD_MODE=never`.
To roll back an instance, drain its active streams and restart it with the Rust
server switch unset.

The versioned and unversioned tokenize/detokenize routes have two dedicated
worker pools. A declared body of at most 32 KiB uses the short pool. Larger
bodies and requests without Content-Length use the long pool (8 MiB maximum).
Each pool defaults to one OS worker and eight outstanding requests, including
queued jobs, uploads and buffered replies. Configure these per listener with
`SGLANG_RUST_UTILITY_WORKERS` and `SGLANG_RUST_UTILITY_CAPACITY`. Each utility
call accepts at most 1024 batch items and emits at most 16 MiB of JSON.
Capacity exhaustion returns 503, size limits return 413 and the 60-second
preparation deadline returns 504. Chat and native generation have a separate
preparation pool sized by the chat preparation worker count, eight slots per worker,
and a 64 MiB input limit. Streaming generation keeps its existing detokenizer
and scheduling pipeline. With metrics enabled, the metrics listener exposes
`sglang:rust_http_in_flight` and `sglang:rust_http_rejected_total` by lane and DP rank.

AIgate can post OpenAI messages to `/v1/tokenize` and read `count`. For
DeepSeek V4/V4.1, this route and `/v1/chat/completions` use the same renderer
and encode path. V4.1 supports `image_url` content parts (including mixed text,
multiple images and tool-result images) through its Rust image pipeline. Leave
`--language-model-only` unset to enable it; use the matching `deepseekv41` parser
when enabling tool calls. The native `/generate` route accepts `image_data`.
As in Python, `/v1/tokenize` counts the rendered placeholders; the generation
pipeline expands them into image tokens after preprocessing. This V4.1 processor
supports images; audio/video content remains unsupported by this model path.
Send the same messages, tool definitions and template options
on both requests. In PD mode the P/D requests use one choice, a shared request
ID and the same bootstrap room and pair key. Advertise the configured prefill
bootstrap port separately from each engine's HTTP port.

[Mooncake L3 prefix probes](MOONCAKE_PREQUERY.md) optionally add a cache
estimate to both tokenize routes and Prepared Chat v2 response headers.
Use a prefill listener connected to the target store. Probes default to off.

### PD liveness, overload and cancellation

PD peers probe `/health_live`: on the API listener it checks startup readiness
without submitting inference; on the standalone bootstrap listener it checks
that the registry is alive. Decode falls back to `/health` only on HTTP 404 for
older bootstrap servers. `/health_generate` remains the deep scheduler/output
check and must not determine whether long-running prefill KV writers are alive.
On P deployments, also set `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false` so
external `/health` probes do not wait for a generation. The default `/health`
behavior remains Python-compatible when this setting is absent.

Generation preparation rejects overload before starting SSE with HTTP 503,
`Retry-After: 1`, and `error.code="overloaded"`,
`error.type="server_overloaded"`. Large in-progress uploads are discarded frame
by frame (no JSON parsing/tokenization or full-body buffer), bounded by the
lane's 64 MiB limit and 60-second upload deadline, before returning the status.
`Expect: 100-continue` clients receive the rejection without uploading. Invalid,
oversized, disconnected or deadline-exceeding uploads may still close; this
does not promise delivery after the client/transport has failed. AIgate's
companion classifier preserves the overload code; it cancels the paired role
and does not automatically replay a partially dispatched PD request.

For PD transfers with Mooncake, keep
`SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE=true` (the default).
The device KV guarantee requires a backend that supports drain ACKs and
deferred release enabled on both sides.

An HTTP heartbeat failure does not prove remote writes stopped. Decode retries
ABORT to the original writer identities within the existing drain deadline,
retaining the original room, pair key, receiver generation and accumulated
ACKs. A replacement P process cannot accept the old cancellation or satisfy its
ACK tracker. Legacy peers without incarnation fencing stop on invalidation.
Cancellation before P admission fences the pair so a late P request cannot
write into released pages; active transfers must drain before every required
writer acknowledges. `/abort_request` HTTP 200 means cancellation accepted,
not that all KV pages have already been reclaimed.

By default, Decode holds device KV until all original writers acknowledge
and all ranks agree. If ACKs are missing when
`SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_TIMEOUT` expires (30 seconds
by default), Decode stops with the destination still reserved.

Two optional policies match release 0.5.22. Enabling either keeps Decode
running past the drain deadline. **Either policy can allow reuse without all
ACKs. Late RDMA writes can corrupt a new request's KV.**

- `SGLANG_DISAGGREGATION_RELEASE_KV_ON_PREFILL_FAILURE` (default `false`)
  allows reclaim after the drain deadline when all ranks report heartbeat
  failure for the original Prefill registration.
- `SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_FORCE_TIMEOUT` (default
  `0`, disabled) allows reclaim once every rank has held the allocation for
  the configured positive number of seconds, even if Prefill is reachable.
  The timer starts at deferral, independently of the drain deadline.

Host-staged destinations always wait for their receiver's drain confirmation.

### Tokenizer and preparation threads

With `SGLANG_RUST_SERVER=1` the following counts apply **per listener**.
The Rust native gRPC listener supports the same configuration. The Python
native gRPC server still requires `--tokenizer-worker-num 1`.

| CLI flag | Default | Controls |
| --- | --- | --- |
| `--rust-http-workers` | max(4, tokenizer-worker-num, detokenizer-worker-num) | Tokio HTTP runtime |
| `--rust-chat-prepare-workers` | tokenizer-worker-num | Chat rendering and encoding, native request preparation and prepared execution verification. Eight admission slots per worker |
| `--rust-tokenizer-workers` | tokenizer-worker-num | Core encoder for requests carrying text. Input IDs bypass this pool |
| `--rust-prompt-prepare-workers` | 1 | Parallel requests to `/internal/v1/chat/prepare` |
| `--rust-prompt-prepare-capacity` | max(4, prompt workers) | Total outstanding prompts, including uploads, queued jobs, running jobs and retained reply bytes |

All five flags require positive integers. The existing `--detokenizer-worker-num`
and utility settings remain independent. Without `SGLANG_RUST_PREPARED_CHAT_CONFIG`
there is no prompt pool or prompt CPU reservation. Setting its counts alone
does not enable the protocol. A capacity smaller than the worker count limits
parallelism to that capacity. Workers encode separate requests, preserving the
tokenization of each individual prompt.

All pools run inside the listener process. When possible the frontend uses
disjoint CPU sets for its pools. A small CPU set forces sharing within that
listener's assigned cores. Count all local DP listeners when sizing CPU and
memory. Inspect `/proc/<scheduler-pid>/task/*/comm` for `chat-prepare-*`,
`prompt-prepare-*` and `tokenizer-*`. The core tokenizer pool is absent with
`--skip-tokenizer-init`. See [P/D tuning examples](PREPARED_CHAT.md#pd-workers).

### Processor preparation and cancellation

`/v1/chat/completions` and `/v1/completions` now prefer the processor OpenAI
lowering/responder path. The server keeps its existing model-specific prompt
renderer and tokenizer. Local media, service-tier responses, and supported
parser/tool capabilities outside the processor use the typed adapter before
submission. Malformed input and preparation/submission failures never trigger
a second generation. No new launch flag or AIgate wire change is required.

Both adapters share request-header overrides, sampling extensions, priority,
cache salt and extra key. Request sampling values take precedence over model
defaults; preferred native parameters only fill fields omitted by the OpenAI
builder. Tool constraints cannot silently overwrite an explicit output
constraint. Unsupported execution/output extensions (including session state,
custom logit processors, hidden-state output and OpenAI `input_ids`) return 400.
Token-ID prompts remain supported by `/v1/completions` and `/generate`.

The admission layer reserves AIgate's `rid` before prompt encoding. That public
ID remains the cancellation key for either adapter; the scheduler uses a unique
private ID for each generation. Non-PD OpenAI `n > 1` uses explicit child IDs
and an exact parent-ID cancellation index. PD requests still require `n = 1`.
No prefix matching is used for cancellation, and completed reservations are
removed. Disconnect, explicit abort and preparation failure release ownership.

The same admission object owns `bootstrap_host/port/room`, `bootstrap_pair_key`,
`decode_tp_size`, `routed_dp_rank`, `disagg_prefill_dp_rank`, and
`disagg_prefill_instance_id`. Adapter selection cannot change these fields.
The P instance identity is optional: absent/null stays `None` through IPC and
recompute. A supplied value must be a nonempty printable ASCII string of at most
256 bytes; P also requires it to match its current process identity. D preserves
the original P identity for recompute and never refreshes it. Requests without
this identity do not have its cross-restart P fencing guarantee.
AIgate sends no `X-SGLang-Instance-ID` on HTTP generation, tokenization or abort.
It cancels P and D separately at their original addresses with the original RID.
The header is optional; a supplied stale value still returns 409. Readiness,
explicit body-level P identity validation, PD rank validation and v2 subscription
identities remain enforced. Native gRPC still requires its listener metadata.
Headerless dispatch does not provide an atomic fence against a D process restart
between selection and HTTP admission; load freshness alone cannot provide that fence.

Regression tests in `src/api_server/http/openai/prepare.rs` exercise both
adapters through the HTTP router and Core intake: sampling/metadata, PD rank
and identity fencing, cancellation during encoding, parent cancellation,
completion batches, reasoning flags, constraint rejection and SSE framing.
Run from `rust/`:

```sh
cargo test --locked -p sglang-server --lib
cargo test --locked -p sglang-processor --features openai
```

Processor fixture tests can skip tokenizer-dependent cases when the corresponding
checkpoint is not cached. These CPU tests do not replace DCU model-inference,
RDMA transfer, or live AIgate PD deployment validation.

Each attention-DP listener serves its own `/v1/loads` snapshot.
`loads[0].dp_rank` is listener-local zero. Use `global_dp_rank` and
`global_dp_size` for topology. In the two-node, eight-listeners-per-node
decode layout, both hosts use ports `base_port` through `base_port + 7`.
The discovery helpers in `scripts/render_aigate_dp16_registrations.py` and
`scripts/reconcile_aigate_dp16.py` describe this layout. The reconciler
requires an explicit `--apply` to change Kubernetes resources.

## Frontend metrics and DP diagnostics

With `--enable-metrics`, processor, typed fallback and native generation share
one metric lifecycle. The generation ticket starts before preprocessing; the
producer records output on the detokenizer-to-core handoff, before HTTP body
backpressure. Completion, scheduler error, explicit cancellation and disconnect
race through one terminal state. Internal warmup/health generations are excluded.

Python-compatible request metrics include prompt/generated/cached token totals,
request/abort/structured-output totals, speculative verification totals, token
histograms, TTFT, ITL, TPOT, E2E and outbound latency. Names, default buckets and
bucket label formatting are pinned to Python-produced fixtures. Configured
latency/token bucket rules, `extra_metric_labels`, priority scheduling and
allowlisted `custom_labels` are taken from the resolved launch snapshot. Request
IDs and routing keys are never metric labels. Changes to metric configuration
require a restart.
Native requests without an explicit priority use the scheduler's configured
default priority label. The in-process output path stamps emission time even
when pickle IPC is enabled and no serialization hook runs.

`engine_type` remains `prefill`, `decode` or `unified`. Prefill never records
TTFT, ITL, TPOT or outbound-first-token latency. Final usage is counted only when
a scheduler terminal output supplies authoritative totals, including a scheduler
abort. Local cancellation/error/disconnect without that output increments the
corresponding `sglang:rust_request_outcomes_total{outcome=...}` instead of
inventing usage. Abort/disconnect also increments `sglang:num_aborted_requests_total`.
A completed request cannot be counted again by a late abort or body drop. For PD
user-visible request/token totals, select the decode role; summing P and D counts
two engine executions. Non-PD `n > 1` counts each generated choice once.

HTTP middleware exports `sglang:http_requests_total`, `sglang:http_responses_total`,
`sglang:http_requests_active` and `sglang:routing_keys_active`. Active gauges span
upload through response-body completion/drop, including SSE. Unknown paths use
`endpoint="unmatched"` to bound label cardinality. `/v1/loads` duration is also
observed. These metrics do not replace scheduler metrics, AIgate's gateway
metrics, or every optional Python collector (for example Python startup gauges).

Scrape **one base HTTP port per node**, with all local Python scheduler processes
sharing that node's `PROMETHEUS_MULTIPROC_DIR`. `/metrics` merges those files once
and gathers `/metrics/rust` from same-IP members in the engine directory. It sums
identical native series across ranks while preserving histogram families/buckets;
scraping every rank's full mmap directory would duplicate scheduler metrics.
Other rank ports expose only `/metrics/rust`. Remote nodes need separate scrape
targets. A failed, oversized or identity-mismatched rank is absent from that
scrape and has `sglang:rust_http_metrics_rank_up{dp_rank="..."} 0`; do not treat a
partial scrape as complete engine telemetry. This status is not engine readiness.
Each listener admits at most two concurrent full scrapes, with a shared limit
of 16 peer reads; excess scrapes return 503 instead of accumulating work.

`/server_info` and its compatibility alias `/get_server_info` retain listener
scope and the nonblocking cache discovery contract in direct-rank mode. In
addition to memory/throughput, public state now includes topology, PD decode graph
sizes/memory and Elastic EP progress/error fields. Configuration secrets,
environment dumps and unbounded profiling data remain excluded. Check
`runtime_state_cache.status`, `age_ms`, and `ttl_ms`; HTTP 200 alone does not prove
freshness or readiness.

For on-demand whole-engine diagnostics, call:

```sh
curl http://NODE:BASE_HTTP_PORT/server_info/dp
```

The separate response has `schema_version: 1`, `scope: "engine"`, `partial`, and
an ordered `ranks` array. Every rank carries its expected full instance identity,
URL, status, cache age/TTL, readiness and allowlisted `internal_states`. Status is
`fresh`, `stale`, `warming`, or an explicit failure such as `identity_mismatch`,
`unreachable` or `timeout`. Failed ranks expose no old state. The directory is
trusted launch metadata; each peer GET is fenced and its response identity is
verified. Fanout is bounded to 16 and each operation has a one-second deadline
including queue wait. Network time consumes the sample TTL, never renews it.
These limits are shared across requests: at most two diagnostic queries and
16 peer reads per listener. Excess queries return 503. Peer reads use the compact
`/server_info/rank` cache endpoint, excluding launch metadata and the engine
directory. Aggregate runtime-state data is limited to 8 MiB; ranks beyond that
budget report `aggregate_limit` and make the result partial. All ranks need the
updated compact endpoint for complete diagnostics during a rolling upgrade.
No scheduler control work is submitted. This endpoint requires direct-rank mode
and does not replace AIgate's existing LoadMonitor v2 subscriptions.

Python and Rust must be rebuilt/deployed together for the optional trailing
metrics column in the output ABI. The Rust decoder still accepts old producers;
without the new column it falls back to delta usage and total cached tokens.
Regression fixtures cover both wire variants, full-rank scrapes, partial failure,
instance restart, slow consumers and processor/typed cancellation races.

The Rust listeners do not implement API-key authentication. Python launch
validation and the embedded Rust constructor reject nonempty `api_key` or
`admin_api_key`; these options must never silently appear to protect a Rust
listener. Instance fencing is a routing check, not authentication. The existing
AIgate direct-rank deployment without these options is unchanged.
`/abort_request` uses the bounded short-control lane (32 KiB body, including
chunked uploads, and a 1024-byte public request ID limit).

## Code review principles

1. **Use strongly typed boundaries.** Model every supported protocol shape with structs, enums, and validated newtypes; avoid opaque values such as `serde_json::Value` and `rmpv::Value` in production paths.
2. **Keep one canonical schema.** Rust and Python must derive their wire contracts from one source of truth, aligned with `io_struct.py`, instead of independently duplicating field names, order, defaults, or validation.
3. **Make protocol declarations minimal and declarative.** A reviewer should be able to understand the wire format from its type declarations alone, without tracing fillers, conversion code, macros, or repeated field lists.
4. **Use one representation per semantic stage.** Separate external input, normalized domain data, and wire data, and convert between them once at explicit boundaries; do not keep multiple overlapping representations of the same state.
5. **Design compatibility and safety explicitly.** Version protocols, reject unsupported or malformed inputs clearly, validate lengths and resource bounds before allocation, preserve invariants in types, and test compatibility across the real Rust and Python codecs.

## Internal prepared chat

See [Prepared Chat v2](PREPARED_CHAT_V2.md) for AIgate rollout, model opt-in,
and validation. The gateway relays one signed prompt to compatible engines
and preserves the ordinary Chat response path for JSON and SSE.
The [original protocol notes](PREPARED_CHAT.md) cover v1.
