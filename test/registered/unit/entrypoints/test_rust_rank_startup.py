"""Direct-rank startup: exclusive ports, generation fencing and bounded failure.

These CPU tests use real TCP listeners and the production startup protocol;
they do not claim GPU collective or model-inference coverage.
"""

import json
import socket
import tempfile
import threading
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from sglang.srt.rust_server.routing import Reservation, member, port_plan, read_config
from sglang.srt.rust_server.startup import (
    RankStartup,
    StartupClient,
    StartupServer,
    StartupState,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def config():
    return dict(
        schema_version=2,
        group_id="pool",
        engine_id="d0",
        engine_generation="launch-1",
        advertise_host="127.0.0.1",
        startup_address="127.0.0.1:32000",
        startup_token="x" * 32,
        bind_timeout_s=3,
        startup_timeout_s=6,
        sample_interval_ms=200,
        sample_ttl_ms=5000,
        max_subscribers=8,
    )


def ports(count):
    sockets = [socket.socket() for _ in range(count)]
    try:
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


class TestRustRankStartup(CustomTestCase):
    def plan(self, **overrides):
        args = dict(
            host="127.0.0.1",
            http_base=30000,
            grpc_base=31000,
            tp_size=8,
            pp_size=1,
            nnodes=1,
            node_rank=0,
            attn_tp_size=1,
            attn_cp_size=1,
            prefill=False,
            bootstrap_port=8998,
        )
        return port_plan(**(args | overrides))

    def test_node_local_ports_and_cp_leader_ownership(self):
        second = self.plan(nnodes=2, node_rank=1)
        self.assertEqual(list(second), [4, 5, 6, 7])
        self.assertEqual(second[4], dict(http=30000, grpc=31000))
        self.assertEqual(second[7], dict(http=30003, grpc=31003))
        self.assertEqual(
            self.plan(attn_cp_size=8, prefill=True),
            {0: dict(http=30000, grpc=31000, bootstrap=8998)},
        )
        self.assertEqual(self.plan(nnodes=2, node_rank=1, attn_cp_size=8), {})

    def test_whole_range_collisions_overflow_and_reserved_ports(self):
        for args in (
            dict(grpc_base=30004),
            dict(http_base=65530),
            dict(reserved={30006: "ZMQ"}),
            dict(prefill=True, bootstrap_port=31004),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.plan(**args)

    def test_reservation_rolls_back_http_when_grpc_is_busy(self):
        http, grpc = ports(2)
        busy = Reservation.bind("127.0.0.1", {"grpc": grpc})
        self.addCleanup(busy.close)
        with self.assertRaisesRegex(OSError, "grpc"):
            Reservation.bind("127.0.0.1", dict(http=http, grpc=grpc))
        released = Reservation.bind("127.0.0.1", {"http": http})
        self.addCleanup(released.close)
        with self.assertRaises(OSError):
            Reservation.bind("127.0.0.1", {"http": http})

    def test_directory_requires_every_rank_and_rejects_reused_identity(self):
        cfg = config()
        state = StartupState(cfg, 2, 2)
        first = member(cfg, rank=0, role="decode", ports=dict(http=30000, grpc=31000))
        second = member(cfg, rank=1, role="decode", ports=dict(http=30001, grpc=31001))

        def update(rank, phase, **fields):
            return state.update(
                dict(
                    engine_generation="launch-1", world_rank=rank, phase=phase, **fields
                )
            )

        self.assertEqual(update(0, "bound", member=first)["phase"], "binding")
        with self.assertRaises(ValueError):
            update(0, "initialized")
        self.assertEqual(update(1, "bound", member=second)["phase"], "bound")
        self.assertEqual(update(0, "initialized")["phase"], "bound")
        self.assertEqual(update(1, "initialized")["phase"], "ready")
        replacement = first | {"source_instance_id": "replacement"}
        self.assertEqual(update(0, "bound", member=replacement)["phase"], "failed")
        self.assertEqual(update(0, "bound", member=first)["phase"], "failed")

    def test_duplicate_rank_and_timeout_never_publish_ready(self):
        cfg = config()
        state = StartupState(cfg, 2, 2)
        entry = member(cfg, rank=0, role="decode", ports=dict(http=30000, grpc=31000))
        for rank in (0, 1):
            result = state.update(
                dict(
                    engine_generation="launch-1",
                    world_rank=rank,
                    phase="bound",
                    member=entry,
                )
            )
        self.assertEqual(result["phase"], "failed")
        waiting = StartupState(cfg, 2, 2)
        with patch(
            "sglang.srt.rust_server.startup.time.monotonic",
            return_value=waiting.started + 4,
        ):
            self.assertIn("binding deadline", waiting.view()["error"])

    def test_failed_bind_releases_peer_without_gpu_collective(self):
        control, http0, grpc0, http1, grpc1 = ports(5)
        cfg = config() | {"startup_address": f"127.0.0.1:{control}"}
        server = StartupServer(cfg, 2, 2)
        self.addCleanup(server.shutdown)
        busy = Reservation.bind("127.0.0.1", {"http": http1})
        self.addCleanup(busy.close)
        with ThreadPoolExecutor(max_workers=2) as executor:
            peer = executor.submit(
                RankStartup,
                cfg,
                0,
                dict(http=http0, grpc=grpc0),
                "decode",
                0,
                "127.0.0.1",
            )
            failed = executor.submit(
                RankStartup,
                cfg,
                1,
                dict(http=http1, grpc=grpc1),
                "decode",
                1,
                "127.0.0.1",
            )
            with self.assertRaises(OSError):
                failed.result(timeout=4)
            with self.assertRaisesRegex(RuntimeError, "rank 1"):
                peer.result(timeout=4)
        released = Reservation.bind("127.0.0.1", dict(http=http0, grpc=grpc0))
        released.close()

    def test_followers_participate_in_successful_startup_without_listeners(self):
        control, http, grpc = ports(3)
        cfg = config() | {"startup_address": f"127.0.0.1:{control}"}
        server = StartupServer(cfg, 2, 1)
        self.addCleanup(server.shutdown)
        with ThreadPoolExecutor(max_workers=2) as executor:
            owner = executor.submit(
                RankStartup,
                cfg,
                0,
                dict(http=http, grpc=grpc),
                "prefill",
                0,
                "127.0.0.1",
            )
            follower = executor.submit(
                RankStartup, cfg, 1, None, "prefill", 0, "127.0.0.1"
            )
            first, second = owner.result(timeout=4), follower.result(timeout=4)
            self.addCleanup(first.close)
            self.addCleanup(second.close)
            self.assertIsNone(second.reservation)
            self.assertEqual(first.directory, second.directory)
            self.assertEqual(
                first.directory[0]["bootstrap_address"], f"127.0.0.1:{http}"
            )
            done = [executor.submit(rank.initialized) for rank in (first, second)]
            for future in done:
                future.result(timeout=4)
            self.assertEqual(server.state.view()["phase"], "ready")

    def test_late_registration_cannot_resurrect_expired_engine(self):
        cfg = config()
        state = StartupState(cfg, 1, 1)
        entry = member(cfg, rank=0, role="decode", ports=dict(http=30000, grpc=31000))
        with patch(
            "sglang.srt.rust_server.startup.time.monotonic",
            return_value=state.started + 4,
        ):
            result = state.update(
                dict(
                    engine_generation="launch-1",
                    world_rank=0,
                    phase="bound",
                    member=entry,
                )
            )
        self.assertEqual(result["phase"], "failed")
        self.assertEqual(state.bound, {})

    def test_control_handshake_and_model_init_failure_watch(self):
        control, http, grpc = ports(3)
        cfg = config() | {"startup_address": f"127.0.0.1:{control}"}
        server = StartupServer(cfg, 1, 1)
        self.addCleanup(server.shutdown)
        startup = RankStartup(
            cfg, 0, dict(http=http, grpc=grpc), "decode", 0, "127.0.0.1"
        )
        self.addCleanup(startup.close)
        fatal = threading.Event()
        startup.arm(lambda reason: fatal.set())
        try:
            StartupClient(cfg, 0).request("failed", error="model initialization failed")
        except RuntimeError:
            pass
        self.assertTrue(fatal.wait(3))
        wrong = StartupClient(cfg | {"engine_generation": "old"}, 0)
        with self.assertRaises(urllib.error.HTTPError):
            wrong.wait("bound", member=startup.member)

    def test_config_rejects_unknown_fields_bool_and_unreachable_host(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "routing.json"
            for change in (
                {"sample_interval_ms": True},
                {"startup_token": "秘" * 32},
                {"advertise_host": "0.0.0.0"},
                {"schema_version": 1},
                {"unexpected": 1},
            ):
                path.write_text(json.dumps(config() | change), encoding="utf-8")
                with self.subTest(change=change), self.assertRaises(ValueError):
                    read_config(str(path))


if __name__ == "__main__":
    unittest.main()
