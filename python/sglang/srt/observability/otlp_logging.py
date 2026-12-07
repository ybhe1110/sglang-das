"""Optional, process-owned OTLP/gRPC request logs (TokenFlow EventLog format).

The SDK is imported only when OTLP_LOG_HOST enables the integration. This
provider is independent of Python logging and of the native trace provider.
"""

from __future__ import annotations

import atexit
import json
import logging
import math
import os
import socket
import time
import traceback
from dataclasses import dataclass
from typing import Any, Mapping

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OtlpLogConfig:
    endpoint: str
    service_name: str
    role: str
    insecure: bool

    @classmethod
    def from_env(
        cls, role: str, environ: Mapping[str, str] | None = None
    ) -> OtlpLogConfig | None:
        values = os.environ if environ is None else environ
        host = values.get("OTLP_LOG_HOST", "").strip()
        if not host:
            return None
        if "/" in host or any(char.isspace() for char in host):
            raise ValueError(
                "OTLP_LOG_HOST must be a hostname or IP, without a URL scheme"
            )
        service_name = values.get("OTLP_LOG_SERVICE_NAME", "").strip()
        if not service_name:
            raise ValueError("OTLP_LOG_SERVICE_NAME is required with OTLP_LOG_HOST")
        try:
            port = int(values.get("OTLP_LOG_PORT", "4317"))
        except ValueError as exc:
            raise ValueError("OTLP_LOG_PORT must be an integer") from exc
        if not 1 <= port <= 65535:
            raise ValueError("OTLP_LOG_PORT must be between 1 and 65535")
        insecure_text = values.get("OTLP_LOG_INSECURE", "true").strip().lower()
        if insecure_text not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
            raise ValueError("OTLP_LOG_INSECURE must be a boolean")
        insecure = insecure_text in {"true", "1", "yes", "on"}
        # Accept an IPv6 literal without duplicating its brackets.
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        scheme = "http" if insecure else "https"
        return cls(f"{scheme}://{host}:{port}", service_name, role, insecure)


def normalize_flat_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    """Keep nested values JSON encoded, matching TokenFlow's search schema."""
    normalized = {}
    for key, value in fields.items():
        if value is None:
            continue
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(
                value, ensure_ascii=False, separators=(",", ":"), default=str
            )
        elif isinstance(value, float) and not math.isfinite(value):
            continue
        elif not isinstance(value, (str, bool, int, float)):
            value = str(value)
        normalized[key] = value
    return normalized


def _duration(start: Any, end: Any) -> float | None:
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in (start, end)
    ):
        return None
    return end - start if end >= start else None


def request_performance_fields(
    api_stats: Any, scheduler_stats: Any, *, api_first_token_is_exact: bool = False
) -> dict[str, float]:
    """Subtract monotonic stamps only; never invent missing measurements."""
    fields = {}
    for name, stats, start, end in (
        ("tokenize_latency_seconds", api_stats, "created_time", "tokenize_finish_time"),
        (
            "api_dispatch_latency_seconds",
            api_stats,
            "api_server_dispatch_time",
            "api_server_dispatch_finish_time",
        ),
        (
            "inference_latency_seconds",
            api_stats,
            "api_server_dispatch_finish_time",
            "finished_time",
        ),
        (
            "prefill_forward_latency_seconds",
            scheduler_stats,
            "forward_entry_time",
            "prefill_finished_time",
        ),
    ):
        value = _duration(getattr(stats, start, None), getattr(stats, end, None))
        if value is not None:
            fields[name] = value
    # Non-streaming responses can arrive only at completion; that arrival is
    # not the model's first-token time. Prefer the scheduler measurement.
    first_token = getattr(scheduler_stats, "prefill_finished_time", None)
    if _duration(getattr(api_stats, "created_time", None), first_token) is None:
        first_token = (
            getattr(api_stats, "first_token_time", None)
            if api_first_token_is_exact
            else None
        )
    for name, start, end in (
        (
            "time_to_first_token_seconds",
            getattr(api_stats, "created_time", None),
            first_token,
        ),
        (
            "decode_latency_seconds",
            first_token,
            getattr(api_stats, "finished_time", None),
        ),
    ):
        if (value := _duration(start, end)) is not None:
            fields[name] = value
    queue_time = getattr(scheduler_stats, "queue_duration_s", None)
    if (
        isinstance(queue_time, (int, float))
        and not isinstance(queue_time, bool)
        and math.isfinite(queue_time)
        and queue_time >= 0
    ):
        fields["queue_time_seconds"] = queue_time
    return fields


def build_finished_request_attributes(
    obj: Any,
    out: Mapping[str, Any],
    role: str,
    *,
    tokenizer: Any = None,
    state: Any = None,
    scheduler_stats: Any = None,
    api_first_token_is_exact: bool = False,
) -> dict[str, Any]:
    meta = out.get("meta_info", {})
    rid = getattr(obj, "rid", None) or meta.get("id")
    if not isinstance(rid, str) or not rid:
        raise ValueError("OTLP request.finished requires a nonempty rid")
    text = getattr(obj, "text", None)
    input_ids = getattr(obj, "input_ids", None)
    if text is None and input_ids is not None and tokenizer is not None:
        text = tokenizer.decode(input_ids, skip_special_tokens=False)
    # Incremental HTTP responses contain only the last delta. Read the native
    # request accumulator before it is released; do not alter the response.
    raw_output = out.get("text")
    output_ids = out.get("output_ids")
    if state is not None:
        if "text" in out:
            raw_output = state.text + "".join(state.text_chunks)
        if "output_ids" in out:
            output_ids = state.output_ids
    fields = {
        "event": "request.finished",
        "sid": rid,
        "rid": rid,
        "role": role,
        "text": text,
        "input_ids": input_ids,
        "sampling_params": getattr(obj, "sampling_params", None),
        "stream": getattr(obj, "stream", False),
        "raw_output": raw_output,
        "output_ids": output_ids,
    }
    for key in (
        "return_logprob",
        "logprob_start_len",
        "top_logprobs_num",
        "token_ids_logprob",
        "session_id",
        "conversation_id",
        "routing_key",
        "priority",
        "lora_path",
    ):
        fields[key] = getattr(obj, key, None)
    for key in (
        "finish_reason",
        "matched_stop",
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "reasoning_tokens",
        "num_retractions",
        "e2e_latency",
        "weight_version",
        "dp_rank",
        "image_tokens",
        "audio_tokens",
        "video_tokens",
        "push_kv_total_time_ms",
        "pull_kv_total_time_ms",
        "request_received_ts",
        "request_finished_ts",
        "api_server_dispatch_finish_ts",
        "spec_accept_rate",
        "spec_accept_length",
        "spec_num_correct_drafts",
        "spec_num_proposed_drafts",
        "input_token_logprobs",
        "output_token_logprobs",
        "input_top_logprobs",
        "output_top_logprobs",
        "output_token_sampling_mask",
        "output_token_sampling_logprobs",
        "output_token_sampling_mask_length",
    ):
        fields[key] = meta.get(key)
    prompt, completion, cached = (
        meta.get(key) for key in ("prompt_tokens", "completion_tokens", "cached_tokens")
    )
    if all(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0
        for value in (prompt, completion)
    ):
        fields["total_tokens"] = prompt + completion
    if (
        isinstance(prompt, int)
        and not isinstance(prompt, bool)
        and prompt > 0
        and isinstance(cached, int)
        and not isinstance(cached, bool)
        and 0 <= cached <= prompt
    ):
        fields["cache_hit_ratio"] = cached / prompt
    fields.update(
        request_performance_fields(
            getattr(state, "time_stats", None),
            scheduler_stats,
            api_first_token_is_exact=api_first_token_is_exact,
        )
    )
    decode_duration = fields.get("decode_latency_seconds", 0)
    if isinstance(completion, int) and completion > 1 and decode_duration > 0:
        fields["time_per_output_token_seconds"] = decode_duration / (completion - 1)
        fields["decode_throughput_tokens_per_second"] = (
            completion - 1
        ) / decode_duration
    api_stats = getattr(state, "time_stats", None)
    if api_stats is not None and callable(
        converter := getattr(api_stats, "convert_to_output_meta_info", None)
    ):
        for key, value in converter(scheduler_stats, completion or 0).items():
            if key.endswith("_ts"):
                fields[key] = value
    reason = meta.get("finish_reason")
    fields["request.status"] = "ok"
    if isinstance(reason, Mapping):
        status_code = reason.get("status_code")
        if reason.get("type") in {"abort", "error"} or (
            isinstance(status_code, int) and status_code >= 400
        ):
            fields.update(
                {
                    "request.status": "error",
                    "error.stage": "inference",
                    "error.type": reason.get("type", "error"),
                    "error.status_code": status_code,
                }
            )
            if reason.get("message") is not None:
                fields["error.message"] = str(reason["message"])[:4096]
    return normalize_flat_fields(fields)


class OtlpRequestLogger:
    """Own an SDK provider and bounded batch queue in a tokenizer process."""

    def __init__(self, config: OtlpLogConfig):
        try:
            from opentelemetry._logs import LogRecord, SeverityNumber
            from opentelemetry.exporter.otlp.proto.grpc._log_exporter import (
                OTLPLogExporter,
            )
            from opentelemetry.sdk._logs import LoggerProvider
            from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
            from opentelemetry.sdk.resources import Resource
        except ImportError as exc:
            raise RuntimeError(
                "OTLP request logs require the sglang[tracing] extra"
            ) from exc
        self.config = config
        self.pid = os.getpid()
        self.closed = False
        self._log_record_class = LogRecord
        self._severity = SeverityNumber
        self.provider = LoggerProvider(
            resource=Resource.create(
                {
                    "service.name": config.service_name,
                    "service.instance.id": f"{socket.gethostname()}:{self.pid}",
                    "service.role": config.role,
                }
            ),
            shutdown_on_exit=False,
        )
        self.provider.add_log_record_processor(
            BatchLogRecordProcessor(
                OTLPLogExporter(
                    endpoint=config.endpoint, insecure=config.insecure, timeout=10
                ),
                max_queue_size=2048,
                schedule_delay_millis=1000,
                max_export_batch_size=256,
                export_timeout_millis=10_000,
            )
        )
        self.sdk_logger = self.provider.get_logger("sglang.request")
        atexit.register(self.shutdown)

    @classmethod
    def from_env(cls, role: str) -> OtlpRequestLogger | None:
        config = OtlpLogConfig.from_env(role)
        return cls(config) if config is not None else None

    def _emit(self, attributes: dict[str, Any]) -> None:
        if self.closed or self.pid != os.getpid():
            return
        finished_ts = attributes.get("request_finished_ts")
        timestamp = (
            int(finished_ts * 1_000_000_000)
            if isinstance(finished_ts, (int, float))
            and math.isfinite(finished_ts)
            and finished_ts > 0
            else time.time_ns()
        )
        body = json.dumps(
            {
                "type": 1,
                "sid": attributes["sid"],
                "name": self.config.service_name,
                "timestamp": timestamp // 1_000_000,
                "endpoint": socket.gethostname(),
                "tags": {**attributes, "serviceName": self.config.service_name},
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        is_error = attributes.get("request.status") == "error"
        self.sdk_logger.emit(
            self._log_record_class(
                timestamp=timestamp,
                body=body,
                attributes=attributes,
                severity_number=self._severity.ERROR
                if is_error
                else self._severity.INFO,
                severity_text="ERROR" if is_error else "INFO",
            )
        )

    def log_finished_request(self, obj: Any, out: Any, **kwargs: Any) -> None:
        if str(getattr(obj, "rid", "")).startswith("HEALTH_CHECK"):
            return
        try:
            self._emit(
                build_finished_request_attributes(obj, out, self.config.role, **kwargs)
            )
        except Exception:
            # A malformed log or unavailable exporter must not fail inference.
            logger.exception("Failed to emit OTLP request.finished log")

    def log_failed_request(
        self, request_states: Mapping[str, Any], error: Exception
    ) -> None:
        for rid, state in request_states.items():
            # Dispatched requests finish through the scheduler path, including
            # aborts. Avoid reporting the same inference failure twice.
            if state.dispatched or rid.startswith("HEALTH_CHECK"):
                continue
            try:
                status = getattr(
                    error, "status_code", 400 if isinstance(error, ValueError) else 500
                )
                stack = "".join(
                    traceback.format_exception(type(error), error, error.__traceback__)
                )
                self._emit(
                    normalize_flat_fields(
                        {
                            "event": "request.failed",
                            "sid": rid,
                            "rid": rid,
                            "role": self.config.role,
                            "request.status": "error",
                            "error.stage": "pre_dispatch",
                            "error.type": type(error).__name__,
                            "error.message": str(error)[:4096],
                            "error.status_code": status,
                            "exception.stacktrace": stack[:16384],
                        }
                    )
                )
            except Exception:
                logger.exception("Failed to emit OTLP request.failed log")

    def shutdown(self, timeout_millis: int = 10_000) -> bool:
        if self.closed or self.pid != os.getpid():
            return True
        self.closed = True
        atexit.unregister(self.shutdown)
        try:
            return self.provider.force_flush(timeout_millis=timeout_millis)
        except Exception:
            logger.exception("Failed to flush OTLP request logs")
            return False
        finally:
            try:
                self.provider.shutdown()
            except Exception:
                logger.exception("Failed to shut down OTLP request logs")
