# AIgate HTTP interface contract

Each attention-DP leader has an independent HTTP listener. AIgate selects an
engine and a rank and sends generation and cancellation to that listener.
The opt-in collector mode uses `--dp-state-config` and schema version 1;
the collector publishes cached state, not inference traffic. Direct-rank v2
uses `--rust-routing-config`, an Engine startup directory, and per-rank gRPC
load subscriptions. Negotiate the advertised capabilities before choosing a mode.

Detailed field references: [server_info](SERVER_INFO_API.md),
[v1/loads](V1_LOADS_API.md), and [metrics](METRICS_API.md).

## Discovery: `GET /server_info`

Read the full document from each node's base HTTP port. With
`routing_capabilities.rank_directory_version == 1`, `dp_listeners[].identity`
supplies each rank's complete startup identity. AIgate performs no peer HTTP
discovery, including no fallback to a full peer read. V2 subscription registration
still verifies each expected identity before accepting load. Deploy the matching
Rust directory contract before upgrading AIgate. See
[the direct-rank contract](AIGATE_DIRECT_RANK_INTEGRATION.md) for standard
`deployment_info.node_listeners`, startup guarantees and legacy compatibility.

`context_length` and `max_context_length` report the effective `ModelConfig`
limit, including when the operator omitted `--context-length`. The Python
launch bridge retains the original resolved override as
`configured_context_length` (possibly null). AIgate's existing top-level
`context_length` reader can therefore discover this frontend.

For example, collector-v1 typed fields include the following subset (v2
advertises schema version 2, load-monitor version 2, complete rank identity discovery,
and node-level Rust metrics aggregation):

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

With neither collector nor v2 routing configuration, `dp_state_schema_versions` is empty,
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
In v2 it reads a nonblocking published cache; inspect `runtime_state_cache`
for freshness. The legacy path still queries its Python Scheduler. Use
server-info for discovery, not high-frequency load balancing. A base-port
read contains all Engine DP addresses and startup UUIDs, but not all ranks' runtime states.
`/server_info/dp` provides bounded aggregate diagnostics. The standard
`deployment_info.node_listeners` is also in native gRPC `api.v1`; the local
HTTP `rust_server_endpoints` extension is not in that protobuf contract.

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

This read-only endpoint does not require `X-SGLang-Instance-ID`. A supplied
instance header is still checked, and an Engine that has not completed startup
still returns 503. HTTP generation, tokenize and abort also accept no instance
header. PD body identity/rank validation and v2 load subscription identity checks
remain enforced; the loads response does not add an instance ID field.

The query parameters and default semantics remain compatible:

- `include=core,disagg,queues` (also memory, spec, lora, all).
- `format=prometheus`, otherwise JSON.
- Absent `dp_rank` or `dp_rank=0` reads this listener; another value returns
  an empty list. `loads[0].dp_rank` remains listener-local zero.
- `global_dp_rank` and `global_dp_size` carry the real deployment identity.

Unknown `include` sections normally return 400, including when a configured
SHM source has no samples. A missing SHM source is checked first and returns
503; `all` currently short-circuits include selection. Do not depend on that
shortcut to validate additional section names.

AIgate must bind the returned load to the selected address and global identity,
not merge local rank-zero samples across listeners. Unknown or absent capacity
is not idle capacity. Writer lock contention returns 503 with `Retry-After: 1`,
rather than a successful empty sample; no cached payload or fresh timestamp is
manufactured. Missing files/slots retain the existing empty-list behavior.

In collector-v1 mode, poll `/v1/dp_state` as the single source of member loads.
In direct-rank v2, use the identity-bound gRPC load subscriptions. Do not
feed the same members through multiple discovery/load modes. The public loads
schema deliberately excludes DPC's internal budget tickets. Deployments without
a `ShmLoadSnapshotWriter` path return 503 from `/v1/loads`; this does not imply
that their separate v2 subscriptions are unavailable.

## Monitoring: `GET /metrics`

Enable `--enable-metrics` and scrape the advertised node base listener once.
Other rank ports do not mount this route. The node-wide Python multiprocess
directory is merged once. In v2, the base listener also fetches `/metrics/rust`
from same-node directory members with instance checks, then merges their Rust
metrics. `rust_http_metrics_scope` is `node`; non-v2 remains `listener`.
Partial peer failures can still return 200: check
`sglang:rust_http_metrics_rank_up{dp_rank}`. Scrape every node's base port for
a multi-node Engine; Python coverage still depends on enabled producers.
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
