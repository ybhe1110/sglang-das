# AIgate HTTP interface contract

This first-pass integration preserves each attention-DP leader's independent
HTTP listener. AIgate selects an engine and a rank and sends generation and
cancellation to that listener. The collector publishes cached state; it does
not forward inference. The directory and reporting implementation is opt-in
through `--dp-state-config`; its schema remains version 1.

## Discovery: `GET /server_info`

`context_length` and `max_context_length` report the effective `ModelConfig`
limit, including when the operator omitted `--context-length`. The Python
launch bridge retains the original resolved override as
`configured_context_length` (possibly null). AIgate's existing top-level
`context_length` reader can therefore discover this frontend.

The additional typed fields are:

```json
{
  "context_length": 32768,
  "max_context_length": 32768,
  "server_info_scope": "listener",
  "routing_capabilities": {
    "schema_version": 1,
    "direct_rank_http": true,
    "dp_state_schema_versions": [1],
    "instance_fencing": true
  },
  "listener_identity": {
    "group_id": "pd-example",
    "engine_id": "decode-engine-a",
    "role": "decode",
    "global_dp_rank": 5,
    "source_instance_id": "process-uuid"
  },
  "observability": {
    "metrics_enabled": true,
    "metrics_address": "10.0.0.20:30000",
    "metrics_port": 30000,
    "metrics_path": "/metrics",
    "metrics_scope": "node",
    "rust_http_metrics_scope": "listener"
  }
}
```

With no directory configuration, `dp_state_schema_versions` is empty,
`instance_fencing` is false and `listener_identity` is absent. Do not fabricate
a process identity from an address. Capabilities describe protocol support,
not current readiness or a fresh load sample.

The metrics port comes from the node's launch base port, not the inference
port or global DP rank. A configured directory supplies a reachable advertised
host. Without it, wildcard bind hosts produce a null `metrics_address`;
clients may combine the discovery connection's host with `metrics_port`, or
use an explicitly configured metrics origin. Disabled metrics has a null
address and port.

`internal_states` retains the typed public subset for this listener only.
Server-info still queries its Python Scheduler; use it for capability
discovery, not high-frequency load balancing. HTTP additions do not change
the native gRPC `api.v1` schema.

## Counting: `POST /v1/tokenize`

The existing `prompt` / `messages`, tools, template kwargs and
`tokens` / `count` / `max_model_len` schema is unchanged. AIgate should submit
the same prepared messages and template options it uses for generation.
Utility requests do not enter the generation Scheduler queue.

CPU preparation is bounded. A 503 utility rejection includes
`Retry-After: 1`; callers should use bounded retries. Oversized inputs remain
413, preparation timeouts 504 and unsupported input 400. These statuses are
not GPU admission receipts.

Contract tests compare the V4/V4.1 Rust tokenize and generation preparation
paths, including V4.1 image placeholders. Placeholder counting is not an
exact prediction of image-expanded KV usage. This does not replace the
processor's full Python/tokenizer parity suite or GPU model validation.

## Load: `GET /v1/loads`

The query parameters and default semantics remain compatible:

- `include=core,disagg,queues` (also memory, spec, lora, all).
- `format=prometheus`, otherwise JSON.
- Absent `dp_rank` or `dp_rank=0` reads this listener; another value returns
  an empty list. `loads[0].dp_rank` remains listener-local zero.
- `global_dp_rank` and `global_dp_size` carry the real deployment identity.

Unknown `include` sections return 400 in both frontends, including when no
load samples exist; Python no longer defers that error to response formatting.

AIgate must bind the returned load to the selected address and global identity,
not merge local rank-zero samples across listeners. Unknown or absent capacity
is not idle capacity. Writer lock contention returns 503 with `Retry-After: 1`,
rather than a successful empty sample; no cached payload or fresh timestamp is
manufactured. Missing files/slots retain the existing empty-list behavior.

In directory mode, poll `/v1/dp_state` as the single source of member loads.
Do not also feed the same members through legacy loads/reporter discovery.
The public loads schema deliberately excludes DPC's internal budget tickets.

## Monitoring: `GET /metrics`

Enable `--enable-metrics` and scrape the advertised node base listener once.
Other rank ports do not mount this route. The node-wide Python multiprocess
directory is merged once; the appended Rust HTTP gauges/counters describe the
scraping listener only. `rust_http_metrics_scope` explicitly reports this
limitation. Full cross-listener Rust HTTP metrics aggregation is deferred.
Here `node` means this SGLang instance on this node, not all engines on the
physical machine or both sides of a disaggregated deployment.

Do not reuse the inference rank's `X-SGLang-Instance-ID` for a different
rank's metrics address. Node-wide metrics is not a rank-selection feed.

## Four-interface probe

The standard-library-only probe sends no generation request:

```bash
python scripts/check_rust_aigate_interfaces.py \
  --url http://10.0.0.20:30005 --expected-rank 5
```

It discovers the metrics endpoint (or accepts `--metrics-url`), carries the
inference instance header for utility/load calls, and checks the effective
context, token count, listener-scoped loads and Prometheus response. A failure
is reported as JSON with a nonzero exit status. Run it after startup warmup
and publication of a positive-capacity load sample.

See `AIGATE_PD_STATE_INTEGRATION.md` for paired P/D fields and directory TTL
rules. AIgate EPP/Frontend adaptation, outcome reporting, exact multi-EPP
budgets, collector HA and GPU/PD stress acceptance remain separate work.
