# OTLP request logs and traces

This integration uses the TokenFlow `observability` EventLog schema directly
in SGLang. It does not require the TokenFlow plugin or runtime monkey patches.
It is disabled unless `OTLP_LOG_HOST` is set, and does not require
`--log-requests` or `--enable-metrics`.

Install the existing optional dependency group:

```bash
pip install -e 'python[tracing]'
```

The `tracing` extra requires OpenTelemetry 1.44.0 or newer, matching the
LogRecord API used here and the TokenFlow reference baseline.

Start a Collector with [collector.yaml](collector.yaml), then launch SGLang:

```bash
export OTLP_LOG_HOST=127.0.0.1
export OTLP_LOG_PORT=4317
export OTLP_LOG_SERVICE_NAME=sglang-prefill
export OTLP_LOG_INSECURE=true

python -m sglang.launch_server --model-path /path/to/model \
  --enable-trace --otlp-traces-endpoint 127.0.0.1:4317 \
  --otlp-service-name sglang-prefill
```

Keep the normal disaggregation arguments when launching prefill/decode nodes.
The `role` attribute is taken from SGLang's effective disaggregation mode:
`prefill`, `decode`, or `null` for an integrated server. No separate
`SGLANG_ROLE` variable is needed. The role is initialized before the
disaggregation service starts. All tokenizer workers initialize their own
provider and batch queue; no SDK provider is installed globally.

`OTLP_LOG_HOST` is a hostname or IP without a scheme or port. IPv6 literals
are accepted with or without brackets. `OTLP_LOG_PORT` defaults to `4317`;
`OTLP_LOG_SERVICE_NAME` is required when enabled. `OTLP_LOG_INSECURE` defaults
to `true`; set it to `false` for TLS and use the SDK's
`OTEL_EXPORTER_OTLP_LOGS_CERTIFICATE` setting for a custom CA.

## Exported records

Every scheduler completion emits a `request.finished` LogRecord, including
aborted requests and requests whose clients have disconnected. Failures during
tokenization, LoRA validation or dispatch before scheduler ownership emit
`request.failed` instead. Errors before request normalization/state creation
(including HTTP validation and OpenAI chat-template rendering) are outside
this integration. Health-check IDs starting with `HEALTH_CHECK` are excluded.

The body is UTF-8 JSON **bytes** with the TokenFlow envelope:

```json
{
  "type": 1,
  "sid": "request-id",
  "name": "sglang-prefill",
  "timestamp": 1796364000000,
  "endpoint": "hostname",
  "tags": {
    "event": "request.finished",
    "sid": "request-id",
    "rid": "request-id",
    "role": "prefill",
    "serviceName": "sglang-prefill"
  }
}
```

The same flat fields are retained as OTLP attributes. Lists and dictionaries
are JSON strings. Records include input text/IDs, sampling parameters, full
generated text/IDs (including incremental streams), finish reason, token counts,
cache hit ratio and measured request timings. The original response is not
modified. Missing timings are omitted, rather than represented as zero.
The current native scheduler IPC supplies queue duration and forward/prefill
stamps; this change does not instrument additional HiCache or KV-transfer stages.
SDK emission failures do not replace inference results or request exceptions.
Normal records use INFO severity and failed/aborted records use ERROR severity.

Resource attributes are `service.name`, `service.instance.id` (hostname:PID)
and `service.role`. Native request traces also carry `sid == rid`, so they
can be joined to logs. Tracing remains controlled by the existing trace flags
and `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL` (`grpc` or `http/protobuf`). The logs
sink exports over gRPC. It does not export the Prometheus metrics signal;
existing `/metrics` scraping is unchanged.

Pending records are flushed during HTTP/Engine shutdown and normal process
exit. The queue is bounded to 2048 records and the export batch to 256 records.
Forced process termination can lose queued records.

## Verification

```bash
PYTHONPATH=python python -m unittest discover \
  -s test/registered/unit/observability -p 'test_otlp_logging.py' -v
```

The protocol test starts a real local gRPC LogsService and decodes the
exported protobuf, checking EventLog bytes, severity, scalar attributes,
stream accumulation, failure records, health filtering and flush. It needs
the `tracing` extra and no model or accelerator. SDK-dependent cases are
skipped if that extra is absent.

The SDK/exporter arrangement follows the
[OpenTelemetry Python exporter documentation](https://opentelemetry.io/docs/languages/python/exporters/).
