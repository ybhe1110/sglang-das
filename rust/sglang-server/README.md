# sglang-server

`sglang-server` is SGLang's Rust HTTP frontend and request-processing pipeline. It exchanges typed requests and responses with the Python scheduler while keeping latency-sensitive work outside Python.

## Serving OpenAI traffic through AIgate

The four HTTP endpoints, discovery capabilities, metrics address and a
read-only interface probe are documented in
[AIgate HTTP interface contract](AIGATE_HTTP_INTERFACES.md).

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
preparation pool sized by the tokenizer worker count, eight slots per worker,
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
AIgate must keep sending the selected listener's `X-SGLang-Instance-ID` on both
inference and abort requests and cancel P and D separately with the original
RID and original target identities.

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

## Code review principles

1. **Use strongly typed boundaries.** Model every supported protocol shape with structs, enums, and validated newtypes; avoid opaque values such as `serde_json::Value` and `rmpv::Value` in production paths.
2. **Keep one canonical schema.** Rust and Python must derive their wire contracts from one source of truth, aligned with `io_struct.py`, instead of independently duplicating field names, order, defaults, or validation.
3. **Make protocol declarations minimal and declarative.** A reviewer should be able to understand the wire format from its type declarations alone, without tracing fillers, conversion code, macros, or repeated field lists.
4. **Use one representation per semantic stage.** Separate external input, normalized domain data, and wire data, and convert between them once at explicit boundaries; do not keep multiple overlapping representations of the same state.
5. **Design compatibility and safety explicitly.** Version protocols, reject unsupported or malformed inputs clearly, validate lengths and resource bounds before allocation, preserve invariants in types, and test compatibility across the real Rust and Python codecs.
