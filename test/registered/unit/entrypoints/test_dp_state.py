"""CPU contract tests for scheduler-owned P/D publication and deployment identity."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.managers.scheduler_components.load_publication import (
    publish_load_snapshot,
)
from sglang.srt.rust_server.dp_state import bootstrap_address, build_config, read_config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDPState(CustomTestCase):
    def test_runtime_cache_publication_survives_failed_load_sink(self):
        class Sink:
            state = None

            def dp_load_due(self):
                return True

            def publish_dp_load(self, load, *, sampled_at):
                raise RuntimeError("load sink unavailable")

            def publish_runtime_state(self, state, *, sampled_at):
                self.state = state

        sink = Sink()
        state = {
            "last_gen_throughput": 42,
            "rust_server_startup_time": {"tokenizer_e2e": 3},
        }
        publish_load_snapshot(
            writer=None,
            collector=sink,
            sample=lambda: object(),
            attach_budget=lambda load: None,
            runtime_state=lambda: state,
        )
        self.assertEqual(sink.state, state)

    def test_publication_without_shm_and_independent_sink_failure(self):
        load = object()
        collector = SimpleNamespace(
            dp_load_due=Mock(return_value=True), publish_dp_load=Mock()
        )
        sample, budget = Mock(return_value=load), Mock()
        self.assertIs(
            publish_load_snapshot(
                writer=None, collector=collector, sample=sample, attach_budget=budget
            ),
            load,
        )
        collector.publish_dp_load.assert_called_once()
        budget.assert_called_once_with(load)
        writer = SimpleNamespace(
            publish_counter=0,
            publish_interval=2,
            write=Mock(side_effect=OSError("SHM unavailable")),
        )
        publish_load_snapshot(
            writer=writer,
            collector=collector,
            sample=sample,
            attach_budget=budget,
            force=True,
        )
        self.assertEqual(collector.publish_dp_load.call_count, 2)
        sample.side_effect = ValueError("scheduler sample failed")
        self.assertIsNone(
            publish_load_snapshot(
                writer=writer,
                collector=collector,
                sample=sample,
                attach_budget=budget,
                force=True,
            )
        )
        self.assertEqual(collector.publish_dp_load.call_count, 2)

    def test_interval_and_sample_age_origin(self):
        sample = Mock(return_value=object())
        collector = SimpleNamespace(
            dp_load_due=Mock(return_value=False), publish_dp_load=Mock()
        )
        writer = SimpleNamespace(publish_counter=0, publish_interval=3, write=Mock())
        for _ in range(2):
            self.assertIsNone(
                publish_load_snapshot(
                    writer=writer,
                    collector=collector,
                    sample=sample,
                    attach_budget=Mock(),
                )
            )
        sample.assert_not_called()
        collector.dp_load_due.return_value = True
        with patch(
            "sglang.srt.managers.scheduler_components.load_publication.time.monotonic",
            return_value=12.5,
        ):
            publish_load_snapshot(
                writer=writer, collector=collector, sample=sample, attach_budget=Mock()
            )
        self.assertEqual(sample.call_count, 1)
        self.assertEqual(collector.publish_dp_load.call_args.kwargs["sampled_at"], 12.5)
        writer.write.assert_called_once()

    def test_global_rank_is_not_local_listener_port_and_process_ids_change(self):
        members = [
            dict(
                engine_id="p",
                role="prefill",
                global_dp_rank=3,
                http_address="10.0.0.1:30000",
                bootstrap_address="10.0.0.1:30000",
                context_length=32768,
            ),
            dict(
                engine_id="d",
                role="decode",
                global_dp_rank=5,
                http_address="10.0.0.3:30001",
                context_length=32768,
            ),
        ]
        config = dict(
            group_id="pd-test",
            engine_id="d",
            advertise_host="10.0.0.3",
            collector_url="http://10.0.0.1:30000",
            collector_key=dict(engine_id="p", role="prefill", global_dp_rank=3),
            topology=dict(deployment_revision=1, members=members),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dp.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            kwargs = dict(role="decode", rank=5, port=30001, context_length=32768)
            first, second = (
                build_config(str(path), **kwargs),
                build_config(str(path), **kwargs),
            )
            self.assertFalse(first["collector"])
            self.assertEqual(first["member"]["global_dp_rank"], 5)
            self.assertNotEqual(
                first["source_instance_id"], second["source_instance_id"]
            )
            with self.assertRaises(ValueError):
                build_config(str(path), **(kwargs | {"port": 30005}))
            config["engine_id"] = "p"
            path.write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(bootstrap_address(str(path), 3), "10.0.0.1:30000")
            config["topology"]["members"][1]["http_address"] = "0.0.0.0:30001"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_config(str(path))


if __name__ == "__main__":
    unittest.main()
