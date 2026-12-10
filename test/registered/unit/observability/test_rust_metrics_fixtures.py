"""Fixtures pinning the Rust frontend's ``/metrics`` to Python's.

The Rust server (``rust/sglang-server``) reads prometheus_client's multiprocess
files and renders them itself (``src/utils/prometheus.rs``). These tests fail if
prometheus_client's file format, merge or text rendering drifts from what the
committed fixtures record; regenerate them as each builder's docstring says,
then update the Rust side.
"""

import __future__

import ast
import functools
import json
import math
import os
import pickle
import struct
import sys
import tempfile
import unittest
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from prometheus_client import Counter, Gauge, Histogram, Summary, values
from prometheus_client.exposition import generate_latest
from prometheus_client.multiprocess import MultiProcessCollector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

TESTDATA = os.path.join(
    os.path.dirname(__file__), *[os.pardir] * 4, "rust/sglang-server/testdata"
)
MULTIPROCESS_FIXTURE = os.path.join(TESTDATA, "prometheus_multiprocess.json")
FRONTEND_FIXTURE = os.path.join(TESTDATA, "prometheus_frontend_contract.json")
OUTPUT_FIXTURE = os.path.join(TESTDATA, "prometheus_output_wire.json")


def build_output_metrics_fixture(*, output_emit_time=12.5, use_pickle_ipc=True):
    """Actual Python producer bytes, including the no-logprob fast path."""
    import msgspec

    root = Path(TESTDATA).resolve().parents[2]
    source = ast.parse(
        (root / "python/sglang/srt/rust_server/server.py").read_text(encoding="utf-8")
    )
    cls = next(
        node
        for node in source.body
        if isinstance(node, ast.ClassDef) and node.name == "RustServer"
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "push_generation"
    )
    io_source = ast.parse(
        (root / "python/sglang/srt/managers/io_struct.py").read_text(encoding="utf-8")
    )
    ipc = {"msgspec": msgspec, "pickle": pickle, "_USE_PICKLE_IPC": use_pickle_ipc}
    exec(
        compile(
            ast.Module(
                body=[
                    node
                    for node in io_source.body
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                    and node.name
                    in ("PickleWrapper", "wrap_as_pickle", "unwrap_from_pickle")
                ],
                type_ignores=[],
            ),
            "output_metrics_ipc",
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        ipc,
    )
    frames = []
    payload = SimpleNamespace(
        rids=["one", "two"],
        finished_reasons=[None, {"type": "length", "length": 7}],
        output_ids=[array("q", [1, 2]), array("q", [3])],
        prompt_tokens=[10, 11],
        cached_tokens=[4, 5],
        reasoning_tokens=[0, 0],
        completion_tokens=[2, 7],
        cached_tokens_details=[
            None,
            {"device": 2, "host": 1, "storage": 2, "storage_backend": "mooncake"},
        ],
        spec_verify_ct=[0, 3],
        time_stats=ipc["wrap_as_pickle"](
            [SimpleNamespace(output_emit_time=output_emit_time)] * 2
        ),
        **{
            key: []
            for key in (
                "output_token_logprobs_val",
                "input_token_logprobs_val",
                "output_top_logprobs_val",
                "input_top_logprobs_val",
                "output_token_ids_logprobs_val",
                "input_token_ids_logprobs_val",
                "output_hidden_states",
            )
        },
    )
    for enabled in (False, True):

        def capture(header, columns):
            frames.append(
                {
                    "metrics_enabled": enabled,
                    "header": header.hex(),
                    "data": b"".join(columns).hex(),
                }
            )
            return True

        namespace = {
            "array": array,
            "msgspec": msgspec,
            "time": SimpleNamespace(perf_counter=lambda: 12.5),
            "get_observability": lambda: SimpleNamespace(enable_metrics=enabled),
        }
        exec(
            compile(
                ast.Module(body=[method], type_ignores=[]),
                "python_output_wire",
                "exec",
                flags=__future__.annotations.compiler_flag,
            ),
            namespace,
        )
        # Run the real IPC wrapper functions too: pickle mode deliberately has
        # no serialization hop to initialize output_emit_time for Rust.
        with mock.patch.dict(
            sys.modules,
            {
                "sglang.srt.managers.io_struct": SimpleNamespace(
                    unwrap_from_pickle=ipc["unwrap_from_pickle"]
                )
            },
        ):
            namespace["push_generation"](
                SimpleNamespace(
                    server=SimpleNamespace(push_decode_result_batch=capture)
                ),
                payload,
            )
    return frames


def build_frontend_contract():
    """Execute the real collector with an isolated Prometheus registry.

    Only imports and the GPU-dependent base logger are excluded. This pins
    Python's actual names, labels and bucket formatting, not a second copy of
    their definitions. Regenerate with json.dump(build_frontend_contract(), f).
    """
    from prometheus_client import CollectorRegistry
    from prometheus_client.utils import floatToGoString

    root = Path(TESTDATA).resolve().parents[2]
    source = root / "python/sglang/srt/observability"
    registry = CollectorRegistry()
    backend = type(
        "Backend",
        (),
        {
            "_counter_cls": staticmethod(functools.partial(Counter, registry=registry)),
            "_gauge_cls": staticmethod(functools.partial(Gauge, registry=registry)),
            "_histogram_cls": staticmethod(
                functools.partial(Histogram, registry=registry)
            ),
        },
    )
    namespace = {
        "_StatLoggerDIMixin": backend,
        "math": math,
        "get_observability": lambda: SimpleNamespace(
            prompt_tokens_buckets=None, generation_tokens_buckets=None
        ),
    }
    utils = ast.parse((source / "utils.py").read_text(encoding="utf-8"))
    collector = ast.parse((source / "metrics_collector.py").read_text(encoding="utf-8"))
    nodes = [node for node in utils.body if isinstance(node, ast.FunctionDef)]
    nodes += [
        node
        for node in collector.body
        if isinstance(node, ast.ClassDef) and node.name == "TokenizerMetricsCollector"
    ]
    exec(
        compile(
            ast.Module(body=nodes, type_ignores=[]),
            "python_metric_contract",
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    instance = namespace["TokenizerMetricsCollector"](
        labels={"model_name": "model", "engine_type": "decode"}
    )
    contract = {}
    for metric in vars(instance).values():
        if not hasattr(metric, "_name"):
            continue
        name = metric._name + ("_total" if metric._type == "counter" else "")
        contract[name.removeprefix("sglang:")] = {
            "labels": sorted(metric._labelnames),
            "buckets": [
                floatToGoString(v) for v in getattr(metric, "_upper_bounds", [])
            ],
        }
    return contract


def _write_process(directory: str, pid: int, now: float, observe) -> None:
    """Run ``observe`` as process ``pid`` writing into ``directory`` at
    time ``now`` (the timestamp ``mostrecent`` gauges record)."""
    previous = values.ValueClass
    values.ValueClass = values.MultiProcessValue(lambda: pid)
    try:
        with (
            mock.patch.dict(os.environ, {"PROMETHEUS_MULTIPROC_DIR": directory}),
            mock.patch("time.time", return_value=now),
        ):
            observe()
    finally:
        values.ValueClass = previous


def _metrics():
    help_text = 'Help with "quotes", a back\\slash and a\nnewline.'
    return {
        "counter": Counter(
            "sglang:requests_total",
            help_text,
            ["model_name", "path"],
            registry=None,
        ),
        "bare_counter": Counter("bare_events", "Unlabelled counter.", registry=None),
        "histogram": Histogram(
            "sglang:latency_seconds",
            "Latency.",
            ["model_name"],
            buckets=(0.0001, 0.5, 1, 1000000, 1100000, 1e16),
            registry=None,
        ),
        "summary": Summary("sglang:size_bytes", "Sizes.", ["kind"], registry=None),
        **{
            f"gauge_{mode}": Gauge(
                f"sglang:gauge_{mode}",
                f"A {mode} gauge.",
                ["tp_rank"],
                multiprocess_mode=mode,
                registry=None,
            )
            for mode in ("all", "liveall", "min", "max", "sum", "livesum", "mostrecent")
        },
    }


def build_rust_multiprocess_fixture() -> dict:
    """prometheus_client files from two processes, and the text Python's
    ``/metrics`` renders from them. Regenerate the fixture with
    ``json.dump(build_rust_multiprocess_fixture(), f, indent=2)``."""
    with tempfile.TemporaryDirectory() as directory:

        def first():
            m = _metrics()
            m["counter"].labels("mé", 'a"b\\c\nd').inc(3)
            m["counter"].labels("m2", "/generate").inc(0.5)
            m["bare_counter"].inc()
            for value in (0.00005, 0.3, 2, 1050000, 5e20):
                m["histogram"].labels("m1").observe(value)
            m["summary"].labels("x").observe(10)
            for mode in ("all", "liveall", "min", "max", "sum", "livesum"):
                m[f"gauge_{mode}"].labels("0").set(4)
            m["gauge_mostrecent"].labels("0").set(1)

        def second():
            m = _metrics()
            m["counter"].labels("m2", "/generate").inc(2)
            for value in (0.5, 7):
                m["histogram"].labels("m1").observe(value)
            m["histogram"].labels("m2").observe(1e-9)
            m["summary"].labels("x").observe(2.5)
            for mode in ("all", "liveall", "min", "max", "sum", "livesum"):
                m[f"gauge_{mode}"].labels("0").set(-1.5)
                m[f"gauge_{mode}"].labels("1").set(1e-7)
            m["gauge_mostrecent"].labels("0").set(2)

        _write_process(directory, 101, 1000.0, first)
        _write_process(directory, 202, 2000.0, second)
        files = []
        for name in sorted(os.listdir(directory)):
            with open(os.path.join(directory, name), "rb") as f:
                data = f.read()
            # Drop the zero-filled preallocation past the used length.
            (used,) = struct.unpack_from("i", data)
            files.append({"name": name, "hex": data[:used].hex()})
    return {"files": files, "text": _render_python(files)}


def _render_python(files: list) -> str:
    """Python's ``/metrics`` text for ``files``, merged in the listed order."""
    with tempfile.TemporaryDirectory() as directory:
        paths = []
        for file in files:
            path = os.path.join(directory, file["name"])
            with open(path, "wb") as f:
                f.write(bytes.fromhex(file["hex"]))
            paths.append(path)

        class _Files:
            def collect(self):
                return MultiProcessCollector.merge(paths, accumulate=True)

        return generate_latest(_Files()).decode()


class TestRustMetricsFixtures(CustomTestCase):
    def test_in_process_output_stamps_both_ipc_modes(self):
        import msgspec

        for use_pickle in (False, True):
            for original in (0.0, 10.0):
                with self.subTest(pickle=use_pickle, original=original):
                    frames = build_output_metrics_fixture(
                        output_emit_time=original, use_pickle_ipc=use_pickle
                    )
                    columns = msgspec.msgpack.decode(bytes.fromhex(frames[1]["header"]))
                    self.assertEqual(
                        [item["output_emit_time"] for item in columns[18]],
                        [original or 12.5] * 2,
                    )

    def test_output_wire_matches_python(self):
        with open(OUTPUT_FIXTURE) as f:
            self.assertEqual(json.load(f), build_output_metrics_fixture())

    def test_frontend_contract_matches_python(self):
        with open(FRONTEND_FIXTURE) as f:
            self.assertEqual(json.load(f), build_frontend_contract())

    def test_multiprocess_fixture_matches_python(self):
        with open(MULTIPROCESS_FIXTURE) as f:
            fixture = json.load(f)
        self.assertEqual(fixture, build_rust_multiprocess_fixture())


if __name__ == "__main__":
    unittest.main()
