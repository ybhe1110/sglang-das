"""OTLP wire compatibility and request lifecycle, without a model or GPU.

The receiver decodes real protobufs so bytes bodies, attribute types and
stream accumulation cannot silently diverge from the TokenFlow log schema.
"""

import copy
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.observability.otlp_logging import (
    OtlpLogConfig,
    OtlpRequestLogger,
    request_performance_fields,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

try:
    import grpc
    from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
        ExportLogsServiceResponse,
    )
    from opentelemetry.proto.collector.logs.v1.logs_service_pb2_grpc import (
        LogsServiceServicer,
        add_LogsServiceServicer_to_server,
    )

    _has_otlp = True
except ImportError:
    _has_otlp = False


class TestOtlpLogConfiguration(CustomTestCase):
    def test_disabled_feature_does_not_load_the_sdk(self):
        with (
            patch.dict("os.environ", {"OTLP_LOG_HOST": ""}),
            patch(
                "builtins.__import__",
                side_effect=AssertionError("SDK import when disabled"),
            ),
        ):
            self.assertIsNone(OtlpRequestLogger.from_env("prefill"))

    def test_invalid_configuration_is_rejected_before_starting_export_threads(self):
        base = {"OTLP_LOG_HOST": "collector", "OTLP_LOG_SERVICE_NAME": "test"}
        for override in (
            {"OTLP_LOG_SERVICE_NAME": ""},
            {"OTLP_LOG_PORT": "65536"},
            {"OTLP_LOG_PORT": "abc"},
            {"OTLP_LOG_INSECURE": "perhaps"},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                OtlpLogConfig.from_env("decode", {**base, **override})

    def test_missing_and_invalid_timestamps_do_not_become_zero_durations(self):
        stats = SimpleNamespace(
            created_time=10,
            tokenize_finish_time=12,
            first_token_time=0,
            finished_time=float("nan"),
            api_server_dispatch_time=15,
            api_server_dispatch_finish_time=14,
        )
        fields = request_performance_fields(stats, None)
        self.assertEqual(fields, {"tokenize_latency_seconds": 2})

    def test_non_streaming_arrival_does_not_become_first_token_time(self):
        stats = SimpleNamespace(
            created_time=10, first_token_time=100, finished_time=100
        )
        self.assertNotIn(
            "time_to_first_token_seconds", request_performance_fields(stats, None)
        )
        measured = request_performance_fields(
            stats, SimpleNamespace(prefill_finished_time=30)
        )
        self.assertEqual(measured["time_to_first_token_seconds"], 20)
        self.assertEqual(measured["decode_latency_seconds"], 70)


@unittest.skipUnless(_has_otlp, "requires the optional sglang[tracing] dependencies")
class TestOtlpLogWireContract(CustomTestCase):
    def setUp(self):
        self.received = []
        received = self.received

        class Receiver(LogsServiceServicer):
            def Export(self, request, context):
                received.extend(request.resource_logs)
                return ExportLogsServiceResponse()

        self.executor = ThreadPoolExecutor(max_workers=1)
        self.server = grpc.server(self.executor)
        add_LogsServiceServicer_to_server(Receiver(), self.server)
        port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()
        self.addCleanup(self.executor.shutdown, wait=True)
        self.addCleanup(lambda: self.server.stop(0).wait())
        self.sink = OtlpRequestLogger(
            OtlpLogConfig(
                f"http://127.0.0.1:{port}", "sglang-wire-test", "decode", True
            )
        )
        self.addCleanup(self.sink.shutdown)

    def records(self):
        self.assertTrue(self.sink.provider.force_flush(timeout_millis=5000))
        return [
            (resource, record)
            for resource in self.received
            for scope in resource.scope_logs
            for record in scope.log_records
        ]

    def test_stream_completion_failure_and_health_filter_over_real_grpc(self):
        obj = SimpleNamespace(
            rid="stream-1", text="你好", stream=True, sampling_params={"temperature": 0}
        )
        state = SimpleNamespace(
            text="first", text_chunks=[" second"], output_ids=[1, 2], time_stats=None
        )
        out = {
            "text": " second",
            "output_ids": [2],
            "meta_info": {
                "finish_reason": {"type": "length"},
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "cached_tokens": 5,
            },
        }
        original = copy.deepcopy(out)
        self.sink.log_finished_request(obj, out, state=state)
        self.sink.log_finished_request(SimpleNamespace(rid="HEALTH_CHECK_1"), out)
        self.sink.log_failed_request(
            {
                "invalid-1": SimpleNamespace(dispatched=False),
                "inference-1": SimpleNamespace(dispatched=True),
                "HEALTH_CHECK_2": SimpleNamespace(dispatched=False),
            },
            ValueError("invalid input"),
        )
        records = self.records()
        self.assertEqual(len(records), 2)
        resource, completion = records[0]
        attrs = {a.key: a.value for a in completion.attributes}
        body = json.loads(completion.body.bytes_value)
        self.assertEqual(body["type"], 1)
        self.assertEqual(body["sid"], attrs["rid"].string_value)
        self.assertEqual(body["tags"]["raw_output"], "first second")
        self.assertEqual(json.loads(attrs["output_ids"].string_value), [1, 2])
        self.assertEqual(attrs["total_tokens"].int_value, 12)
        self.assertEqual(attrs["cache_hit_ratio"].double_value, 0.5)
        self.assertEqual(completion.severity_number, 9)  # OTel INFO
        self.assertEqual(body["timestamp"], completion.time_unix_nano // 1_000_000)
        self.assertEqual(
            {a.key: a.value.string_value for a in resource.resource.attributes}[
                "service.role"
            ],
            "decode",
        )
        failed = records[1][1]
        self.assertEqual(failed.severity_number, 17)  # OTel ERROR
        failure_body = json.loads(failed.body.bytes_value)
        self.assertEqual(failure_body["tags"]["event"], "request.failed")
        self.assertEqual(failure_body["tags"]["error.stage"], "pre_dispatch")
        self.assertEqual(failure_body["tags"]["error.status_code"], 400)
        self.assertEqual(out, original)
        self.assertEqual(state.text_chunks, [" second"])

    def test_aborted_request_and_export_failure_preserve_application_state(self):
        obj = SimpleNamespace(rid="aborted-1", text="input")
        out = {
            "meta_info": {
                "finish_reason": {
                    "type": "abort",
                    "status_code": 503,
                    "message": "load failed",
                }
            }
        }
        self.sink.log_finished_request(obj, out)
        record = self.records()[0][1]
        tags = json.loads(record.body.bytes_value)["tags"]
        self.assertEqual(tags["error.stage"], "inference")
        self.assertEqual(tags["error.status_code"], 503)
        self.assertEqual(record.severity_number, 17)
        with (
            patch.object(
                self.sink.sdk_logger, "emit", side_effect=RuntimeError("export broken")
            ),
            self.assertLogs("sglang.srt.observability.otlp_logging", level="ERROR"),
        ):
            self.sink.log_finished_request(obj, out)
        self.assertEqual(out["meta_info"]["finish_reason"]["message"], "load failed")
        self.assertTrue(self.sink.shutdown())
        self.assertTrue(self.sink.shutdown())


if __name__ == "__main__":
    unittest.main(verbosity=2)
