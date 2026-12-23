"""Production ownership/collective bodies tested without Torch or native RDMA.

These model transport outcomes, not native DMA completion. Actual wheel fault
injection is still required: a returned failure must never be treated as a fence.
"""

import ast
import asyncio
import dataclasses
import json
import sys
import threading
import time
import unittest
import zlib
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock

from prometheus_client import CollectorRegistry, Counter, Histogram
from test_collective_timeout import load_collective_helpers
from test_external_kv_abort_drain import (
    CONN,
    ROOT,
    KVPoll,
    SourceDrainTracker,
    load_methods,
    register_cpu_ci,
)
from test_source_drain_retirement import extract_class

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
COMMON = ROOT / "python/sglang/srt/disaggregation/common/conn.py"
DECODE = ROOT / "python/sglang/srt/disaggregation/decode.py"
METRICS = ROOT / "python/sglang/srt/observability/metrics_collector.py"

# Keep CustomTestCase's real setup/teardown safety without importing GPU test
# dependencies. CPU regressions run once, without the CI GPU-idle/retry policy.
CustomTestCase = extract_class(
    ROOT / "python/sglang/test/test_utils.py",
    "CustomTestCase",
    {"__init_subclass__", "setUp"},
    ["TestCase"],
    {
        "TestCase": unittest.TestCase,
        "_wait_for_gpu_idle_in_ci": lambda: None,
        "is_in_ci": lambda: False,
    },
)


def manager_class():
    return load_methods(
        COMMON,
        [
            "register_deferred_abort_room",
            "note_abort_ack",
            "is_abort_release_safe",
            "clear_deferred_abort_state",
            "_collect_drained_abort_targets",
            "_maybe_ack_drained_abort",
            "_send_abort_acks",
            "register_deferred_ack_target",
            "poison_deferred_ack_room",
        ],
        {"DeferredAbortAckState": SimpleNamespace},
    )


def manager():
    m = manager_class()()
    m.supports_abort_peer_identity = False
    m.deferred_abort_retry_timeout = 30.0
    m._deferred_abort_generation = 0
    m._deferred_abort_ack_tracker = {}
    m._abort_ack_lock = threading.RLock()
    m._deferred_ack_targets = {}
    m._deferred_ack_poisoned_rooms = set()
    m._staging_outstanding = defaultdict(int)
    m._send_abort_ack = Mock(return_value=True)
    return m


def mooncake_manager():
    override = load_methods(CONN, ["_collect_drained_abort_targets"], {})
    m = type("MooncakeUnderTest", (override, manager_class()), {})()
    m.__dict__.update(manager().__dict__)
    m._source_drain = SourceDrainTracker()
    return m


def wire_managers():
    """Keep production dispatch, inheritance and wire codecs, stub only IO.

    Include any Mooncake override of the shared methods, so a stale subclass
    signature cannot be hidden by binding the common methods directly.
    msgspec's data containers are replaced by stdlib dataclasses for this test.
    """
    env = dict(
        InvalidBootstrapPairKey=ValueError,
        time=time,
        logger=Mock(),
        ABORT_TAG=b"ABORT",
        ABORT_ACK_TAG=b"ABORT_ACK",
        KVPoll=KVPoll,
        NamedTuple=NamedTuple,
        dataclasses=dataclasses,
        NetworkAddress=lambda ip, port: SimpleNamespace(
            to_tcp=lambda: f"tcp://{ip}:{port}",
            to_host_port_str=lambda: f"{ip}:{port}",
            is_ipv6=False,
        ),
        zmq=SimpleNamespace(DONTWAIT=1),
    )
    tree = ast.parse(COMMON.read_text(encoding="utf-8"))
    names = {"AckTarget", "AbortNotification", "AbortAck", "DeferredAbortAckState"}
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
    for n in nodes:
        if n.name != "AckTarget":
            n.bases, n.keywords = [], []
            n.decorator_list = [
                ast.Attribute(
                    ast.Name("dataclasses", ast.Load()), "dataclass", ast.Load()
                )
            ]
    module = ast.Module(
        body=[ast.ImportFrom("__future__", [ast.alias("annotations")], 0)] + nodes,
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(COMMON), "exec"), env)
    shared = {
        "register_deferred_abort_room",
        "note_abort_ack",
        "handle_abort_ack_message",
        "is_abort_release_safe",
        "clear_deferred_abort_state",
        "_collect_drained_abort_targets",
        "_prefill_unique_rank",
        "_send_abort_ack",
        "_send_abort_acks",
        "_maybe_ack_drained_abort",
        "register_deferred_ack_target",
        "poison_deferred_ack_room",
        "update_status",
        "check_status",
    }
    base = extract_class(COMMON, "CommonKVManager", shared, [], env)
    cls = extract_class(
        CONN,
        "MooncakeKVManager",
        shared
        | {
            "_open_source_room",
            "_bind_abort_metadata",
            "_expire_prefill_kv_locked",
            "_retire_abort_binding",
            "_handle_abort_notification",
            "_handle_deferred_abort_notification",
            "_cancel_paired_source",
            "_handle_legacy_abort_notification",
            "_notify_transfer_waiters",
            "wait_for_transfer_rooms",
        },
        ["CommonKVManager"],
        env,
    )

    def init(m):
        m.__dict__.update(manager().__dict__)
        del m._send_abort_ack  # Exercise actual dynamic dispatch, not a mock.
        m.enable_deferred_decode_kv_release = True
        m.request_status = {}
        m.deferred_bootstrap = None
        m.attn_tp_rank = m.pp_rank = m.attn_cp_rank = 0
        m.pp_size = m.attn_cp_size = 1
        return m

    p, d = init(cls()), init(base())
    p._source_drain = SourceDrainTracker()
    p._wake_pd_hidden_ack_waiters = Mock()
    p._abort_room_bindings = {}
    p._source_room_pair_keys = {}
    p._prefill_kv_deadlines = {}
    p._pending_abort_metadata = {}
    p._pending_abort_metadata_count = 0
    p._pending_abort_metadata_times = OrderedDict()
    p._retired_abort_rooms = OrderedDict()
    p._cancelled_source_pairs = set()
    p._cancelled_source_pair_limit = 65536
    p._source_admission_fenced = False
    sent = []

    def deliver(endpoint, frames, **kwargs):
        sent.append((endpoint, frames))
        d.handle_abort_ack_message(frames)

    p._send_multipart_locked = deliver
    return p, d, sent, env


class TestGenerationAndNativeDrain(CustomTestCase):
    def test_terminal_status_wakes_waiter_without_releasing_active_source(self):
        """Cancellation/completion must wake final-poll waiters before timeout."""
        for status_name in ("Failed", "Success"):
            for tracked in (False, True):
                with self.subTest(status=status_name, tracked=tracked):
                    p, _, _, env = wire_managers()
                    waiting = threading.Event()

                    class Condition(threading.Condition):
                        def wait(self, timeout=None):
                            waiting.set()
                            return super().wait(timeout)

                    condition = p._transfer_completion_condition = Condition()
                    p.defer_decode_allocation = False
                    p.request_status[7] = env["KVPoll"].WaitingForInput
                    chunk = SimpleNamespace(room=7)
                    if tracked:
                        p._source_drain.publish(chunk, Mock(), lambda: True)
                        p._source_drain.begin(chunk)
                    else:
                        del p._source_drain
                    with ThreadPoolExecutor(1) as pool:
                        result = pool.submit(p.wait_for_transfer_rooms, {7}, 5.0)
                        try:
                            self.assertTrue(waiting.wait(1))
                            # Acquiring the condition proves the waiter has released
                            # it inside wait(), so the notification cannot race ahead.
                            with condition:
                                pass
                            p.update_status(7, getattr(env["KVPoll"], status_name))
                            self.assertTrue(result.result(timeout=1))
                            if tracked:
                                self.assertFalse(p._source_drain.terminal(7))
                                self.assertFalse(
                                    p._source_drain.publish(
                                        SimpleNamespace(room=7), Mock(), lambda: True
                                    )
                                )
                                p._source_drain.complete(chunk)
                                self.assertTrue(p._source_drain.terminal(7))
                        finally:
                            with condition:
                                condition.notify_all()

    def test_legacy_abort_is_upgraded_once_after_partial_metadata_publish(self):
        class Notification(SimpleNamespace):
            def to_zmq(self):
                return [self.generation]

        cls = load_methods(
            COMMON,
            ["ensure_abort_notified", "_send_abort_notification"],
            {
                "AbortNotification": Notification,
                "logger": Mock(),
                "time": time,
                "zmq": SimpleNamespace(DONTWAIT=1),
            },
            class_name="CommonKVReceiver",
        )
        r = cls()
        r.kv_mgr = m = manager()
        m.enable_deferred_decode_kv_release = True
        m.local_ip, m.rank_port = "peer", 1234
        r.bootstrap_room, r.init_time = 7, None
        r.bootstrap_infos = [{"rank_ip": "p", "rank_port": 1}]
        r.abort_notified, r._abort_generation = False, None
        sent = []

        def send(msg, **kwargs):
            sent.append(msg)
            if msg[0] is not None:
                # Synchronous ACK during send proves accounting was armed first.
                m.note_abort_ack(7, 0, msg[0])

        socket = SimpleNamespace(send_multipart=send)
        r._connect_to_bootstrap_server = lambda info, **kwargs: (
            socket,
            threading.Lock(),
        )
        r.ensure_abort_notified()
        self.assertEqual(sent, [[None]])
        r.ensure_abort_notified(force_arm=True)
        self.assertTrue(m.is_abort_release_safe(7, r._abort_generation, {0}))
        r.ensure_abort_notified(force_arm=True)
        self.assertEqual(len(sent), 2)
        self.assertTrue(m.is_abort_release_safe(7, r._abort_generation, {0}))

    def test_stale_and_duplicate_acks_cannot_release_reused_room(self):
        m = manager()
        old = m.register_deferred_abort_room(7)
        m.note_abort_ack(7, 0, old)
        m.note_abort_ack(7, 0, old)
        self.assertFalse(m.is_abort_release_safe(7, old, {0, 1}))
        m.clear_deferred_abort_state(7)
        new = m.register_deferred_abort_room(7)
        m.note_abort_ack(7, 1, old)
        self.assertFalse(m.is_abort_release_safe(7, new, {0}))
        for rank in (0, 1):
            m.note_abort_ack(7, rank, new)
        self.assertTrue(m.is_abort_release_safe(7, new, {0, 1}))
        self.assertFalse(m.is_abort_release_safe(7, old, {0, 1}))
        # Two ACKs are insufficient if neither covers the missing CP/PP shard.
        self.assertFalse(m.is_abort_release_safe(7, new, {0, 7}))

    def test_receiver_expects_the_unique_rank_from_source_topology(self):
        session = Mock()
        session.get.return_value.status_code = 200
        session.get.return_value.json.return_value = {"rank_ip": "peer"}
        cls = load_methods(
            COMMON,
            ["_get_bootstrap_info_from_server"],
            {"_get_bootstrap_session": lambda addr: session, "logger": Mock()},
            class_name="CommonKVReceiver",
        )
        receiver = cls()
        receiver.bootstrap_addr = "bootstrap"
        receiver.prefill_info = SimpleNamespace(pp_size=3, attn_cp_size=4)
        info = receiver._get_bootstrap_info_from_server(0, 3, 2, 1)
        self.assertEqual(info["prefill_ack_rank"], 31)

    def test_ack_fanout_waits_for_source_tracker_not_just_chunk_counter(self):
        m = mooncake_manager()
        chunk = SimpleNamespace(room=7)
        m._source_drain.publish(chunk, Mock(), lambda: True)
        m._source_drain.begin(chunk)
        for port in (6000, 6001):
            m.register_deferred_ack_target(
                7, SimpleNamespace(ip="peer", port=port, generation=1)
            )
        m._maybe_ack_drained_abort(7)
        m._send_abort_ack.assert_not_called()
        m._source_drain.complete(chunk)
        m._source_drain.close(7)
        m._maybe_ack_drained_abort(7)
        self.assertEqual(m._send_abort_ack.call_count, 2)
        m._maybe_ack_drained_abort(7)
        self.assertEqual(m._send_abort_ack.call_count, 2)

    def test_failed_native_return_never_turns_into_drained_ack(self):
        m = mooncake_manager()
        chunk = SimpleNamespace(room=7)
        m._source_drain.publish(chunk, Mock(), lambda: True)
        m._source_drain.begin(chunk)
        with self.assertRaises(RuntimeError):
            m._source_drain.run(lambda: -1, success=lambda rc: rc == 0)
        m._source_drain.complete(chunk)
        m.register_deferred_ack_target(
            7, SimpleNamespace(ip="peer", port=1, generation=1)
        )
        m._maybe_ack_drained_abort(7)
        m._send_abort_ack.assert_not_called()
        self.assertFalse(m._source_drain.forget(7))

    def test_poison_suppresses_late_abort_and_zero_counter_ack(self):
        m = manager()
        m.poison_deferred_ack_room(7)
        m.register_deferred_ack_target(
            7, SimpleNamespace(ip="peer", port=1, generation=1)
        )
        m._maybe_ack_drained_abort(7)
        m._send_abort_ack.assert_not_called()

    def test_mooncake_abort_wire_dispatch_after_clear_and_room_reuse(self):
        """The deployed old override lost every ACK and killed decode after 30s."""
        for cleared in (False, True):
            with self.subTest(cleared=cleared):
                p, d, sent, env = wire_managers()
                generation = d.register_deferred_abort_room(7)
                source_generation = p._source_drain.open(7)
                p._abort_room_bindings[7] = (
                    source_generation,
                    {("decode", 6000): generation},
                )
                p.request_status[7] = env["KVPoll"].Bootstrapping
                if cleared:
                    p._source_drain.poison(7)
                    self.assertTrue(p._source_drain.forget(7, source_generation))
                    p.request_status.pop(7)
                notification = env["AbortNotification"](7, "decode", 6000, generation)
                for _ in range(2):
                    p._handle_abort_notification(notification.to_zmq())
                self.assertTrue(d.is_abort_release_safe(7, generation, {0}))
                self.assertFalse(d.is_abort_release_safe(7, generation, {0, 1}))
                self.assertEqual(
                    sent[-1][1], [b"ABORT_ACK", b"7", b"0", str(generation).encode()]
                )
                self.assertNotIn(7, p._deferred_ack_targets)
                p._source_drain.poison(7)
                p._source_drain.forget(7, source_generation)
                d.clear_deferred_abort_state(7)
                d.register_deferred_abort_room(7)
                d.handle_abort_ack_message(sent[-1][1])
                self.assertFalse(d.is_abort_release_safe(7, generation, {0}))

    def test_wire_ack_waits_until_active_source_has_completed(self):
        p, d, sent, env = wire_managers()
        generation = d.register_deferred_abort_room(7)
        chunk = SimpleNamespace(room=7)
        p._source_drain.publish(chunk, Mock(), lambda: True)
        p._source_drain.begin(chunk)
        p._abort_room_bindings[7] = (
            p._source_drain._generations[7],
            {("decode", 6000): generation},
        )
        p.request_status[7] = env["KVPoll"].WaitingForInput
        p._handle_abort_notification(
            env["AbortNotification"](7, "decode", 6000, generation).to_zmq()
        )
        self.assertFalse(d.is_abort_release_safe(7, generation, {0}))
        self.assertEqual(sent, [])
        p._source_drain.complete(chunk)
        p._maybe_ack_drained_abort(7)
        self.assertTrue(d.is_abort_release_safe(7, generation, {0}))
        self.assertEqual(len(sent), 1)

    def test_failed_ack_retained_and_fanout_continues(self):
        p, d, sent, env = wire_managers()
        generation = d.register_deferred_abort_room(7)
        deliver = p._send_multipart_locked

        def fail_one(endpoint, frames, **kwargs):
            if endpoint.endswith(":6000"):
                raise OSError("control queue unavailable")
            deliver(endpoint, frames, **kwargs)

        p._send_multipart_locked = fail_one
        for port in (6000, 6001):
            p.register_deferred_ack_target(
                7, env["AckTarget"]("decode", port, generation)
            )
        p._maybe_ack_drained_abort(7)
        self.assertEqual(set(p._deferred_ack_targets[7]), {("decode", 6000)})
        self.assertEqual(len(sent), 1)
        p._send_multipart_locked = deliver
        p._maybe_ack_drained_abort(7)
        p._maybe_ack_drained_abort(7)
        self.assertNotIn(7, p._deferred_ack_targets)
        self.assertEqual(len(sent), 2)

    def test_ack_send_cannot_overwrite_concurrent_generation_or_poison(self):
        for action in ("replace", "poison"):
            with self.subTest(action=action):
                p, d, sent, env = wire_managers()
                p.register_deferred_ack_target(7, env["AckTarget"]("decode", 6000, 1))

                def send(endpoint, frames, **kwargs):
                    if action == "replace":
                        p.register_deferred_ack_target(
                            7, env["AckTarget"]("decode", 6000, 2)
                        )
                    else:
                        p.poison_deferred_ack_room(7)
                    raise OSError("send failed after concurrent state change")

                p._send_multipart_locked = send
                p._maybe_ack_drained_abort(7)
                if action == "replace":
                    self.assertEqual(
                        p._deferred_ack_targets[7][("decode", 6000)].generation, 2
                    )
                else:
                    self.assertNotIn(7, p._deferred_ack_targets)

    def test_receiver_retry_recovers_lost_ack_without_rearming(self):
        p, d, sent, env = wire_managers()
        clock = [100.0]
        env["time"] = SimpleNamespace(monotonic=lambda: clock[0])
        cls = load_methods(
            COMMON,
            [
                "ensure_abort_notified",
                "_send_abort_notification",
                "retry_abort_notification",
            ],
            env,
            class_name="CommonKVReceiver",
        )
        r = cls()
        r.kv_mgr = d
        d.local_ip, d.rank_port = "decode", 6000
        r._transfer_generation = 12345
        source_generation = p._open_source_room(7, "pair-7")
        p.request_status[7] = env["KVPoll"].Bootstrapping
        p._abort_room_bindings[7] = (
            source_generation,
            {("decode", 6000): r._transfer_generation},
        )
        r.bootstrap_room, r.init_time = 7, 1.0
        r.abort_notified, r._abort_generation = False, None
        r._last_abort_notification_time = None
        r.bootstrap_infos = [{"rank_ip": "prefill", "rank_port": 1}]
        notifications = []

        def send(frames, **kwargs):
            notifications.append(frames)
            self.assertEqual(kwargs["flags"], env["zmq"].DONTWAIT)
            if len(notifications) == 1:
                raise OSError("initial ABORT send failed")
            p._handle_abort_notification(frames)

        r._connect_to_bootstrap_server = lambda info, **kwargs: (
            SimpleNamespace(send_multipart=send),
            threading.Lock(),
        )
        deliver = p._send_multipart_locked
        p._send_multipart_locked = lambda *a, **kw: None  # Wire accepted, ACK lost.
        r.ensure_abort_notified()
        generation = r._abort_generation
        d.note_abort_ack(7, 1, generation)  # Preserve another rank's earlier ACK.
        self.assertFalse(d.is_abort_release_safe(7, generation, {0, 1}))
        r.retry_abort_notification()
        self.assertEqual(len(notifications), 1)
        clock[0] += 1.0
        r.retry_abort_notification()
        self.assertEqual(notifications[0], notifications[1])
        self.assertFalse(d.is_abort_release_safe(7, generation, {0, 1}))
        p._send_multipart_locked = deliver
        clock[0] += 1.0
        r.retry_abort_notification()
        self.assertEqual(notifications[0], notifications[2])
        self.assertEqual(r._abort_generation, generation)
        self.assertTrue(d.is_abort_release_safe(7, generation, {0, 1}))

    def test_old_abort_cannot_cancel_reused_room_before_or_after_metadata(self):
        p, d, sent, env = wire_managers()
        old = 123456
        p._open_source_room(7, "pair-7")
        info = SimpleNamespace(
            bootstrap_pair_key="pair-7",
            endpoint="decode",
            dst_port=6000,
            abort_generation=old,
        )
        self.assertTrue(p._bind_abort_metadata(7, info))
        p._source_drain.poison(7)
        self.assertTrue(p._source_drain.forget(7))
        p._retire_abort_binding(7)
        msg = env["AbortNotification"](7, "decode", 6000, old).to_zmq()
        p._handle_abort_notification(msg)  # Retired generation may still ACK.
        self.assertEqual(len(sent), 1)
        p._open_source_room(7, "pair-new")
        p.request_status[7] = env["KVPoll"].Bootstrapping
        for metadata_bound in (False, True):
            with self.subTest(metadata_bound=metadata_bound):
                if metadata_bound:
                    info.abort_generation = 789012
                    info.bootstrap_pair_key = "pair-new"
                    self.assertTrue(p._bind_abort_metadata(7, info))
                p._handle_abort_notification(msg)
                self.assertEqual(p.request_status[7], env["KVPoll"].Bootstrapping)
                self.assertEqual(len(sent), 1)
                self.assertNotIn(7, p._deferred_ack_targets)
        self.assertTrue(
            p._source_drain.publish(SimpleNamespace(room=7), Mock(), lambda: True)
        )

    def test_metadata_wire_carries_the_same_generation_as_abort(self):
        p, d, sent, env = wire_managers()
        env.update(
            time=time,
            json=json,
            dataclasses=dataclasses,
            np=SimpleNamespace(array=lambda *a, **kw: [], int32=int),
        )
        node = next(
            n
            for n in ast.parse(CONN.read_text(encoding="utf-8")).body
            if isinstance(n, ast.ClassDef) and n.name == "TransferInfo"
        )
        module = ast.Module(
            body=[ast.ImportFrom("__future__", [ast.alias("annotations")], 0), node],
            type_ignores=[],
        )
        exec(compile(ast.fix_missing_locations(module), str(CONN), "exec"), env)
        wire = env["TransferInfo"]
        cls = load_methods(
            CONN, ["send_metadata"], env, class_name="MooncakeKVReceiver"
        )
        r = cls()
        r._transfer_generation = 2**100 + 12345
        r._bootstrap_pair_key = "pair-7"
        r.session_id, r.bootstrap_room, r.required_dst_info_num = "native", 7, 1
        r.bootstrap_infos = [{"is_dummy": True}]
        r.kv_mgr = SimpleNamespace(
            enable_staging=False, local_ip="decode", rank_port=6000
        )
        frames = []
        r._connect_to_bootstrap_server = lambda info: (
            SimpleNamespace(send_multipart=lambda msg: frames.append(msg)),
            threading.Lock(),
        )
        r.send_metadata(None)
        info = wire.from_zmq(frames[0])
        self.assertEqual(info.abort_generation, r._transfer_generation)
        self.assertEqual(info.bootstrap_pair_key, r._bootstrap_pair_key)
        p._open_source_room(7, "pair-7")
        self.prepare_destinations(p)
        self.assertTrue(p._bind_abort_metadata(7, info, "native"))
        p.request_status[7] = env["KVPoll"].Bootstrapping
        gen = d.register_deferred_abort_room(7, generation=r._transfer_generation)
        p._handle_abort_notification(
            env["AbortNotification"](7, "decode", 6000, gen).to_zmq()
        )
        self.assertTrue(d.is_abort_release_safe(7, gen, {0}))
        self.assertEqual(p.request_status[7], env["KVPoll"].Failed)

    def test_new_metadata_before_sender_does_not_inherit_retired_binding(self):
        p, d, sent, env = wire_managers()
        old = self.metadata("old", 11)
        p._open_source_room(7, "old")
        self.assertTrue(p._bind_abort_metadata(7, old))
        p._source_drain.poison(7)
        self.assertTrue(p._source_drain.forget(7))
        p._retire_abort_binding(7)
        self.assertFalse(p._bind_abort_metadata(7, old, "session"))
        new = self.metadata("new", 22)
        self.prepare_destinations(p)
        self.assertFalse(p._bind_abort_metadata(7, new, "session"))
        self.assertNotIn(7, p.transfer_infos)
        p._open_source_room(7, "new")
        self.assertIs(p.transfer_infos[7]["session"], new)
        p.request_status[7] = env["KVPoll"].Bootstrapping
        p._handle_abort_notification(
            env["AbortNotification"](7, "decode", 6000, 11).to_zmq()
        )
        self.assertEqual(p.request_status[7], env["KVPoll"].Bootstrapping)
        self.assertEqual(sent, [])
        p._handle_abort_notification(
            env["AbortNotification"](7, "decode", 6000, 22).to_zmq()
        )
        self.assertEqual(len(sent), 1)

    @staticmethod
    def metadata(pair_key, generation):
        return SimpleNamespace(
            bootstrap_pair_key=pair_key,
            endpoint="decode",
            dst_port=6000,
            abort_generation=generation,
            required_dst_info_num=1,
            decode_prefix_len=0,
            spec_metadata=None,
        )

    @staticmethod
    def prepare_destinations(p):
        p.transfer_infos = {}
        p.req_to_decode_prefix_len = {}
        p.req_to_pd_hidden_meta = {}
        p.resolve_kv_replica_factor = Mock()

    def test_old_metadata_cannot_rebind_reused_room_even_after_tombstone_eviction(self):
        p, d, sent, env = wire_managers()
        self.prepare_destinations(p)
        old = self.metadata("old-pair", 11)
        p._open_source_room(7, "old-pair")
        self.assertTrue(p._bind_abort_metadata(7, old))
        p._source_drain.poison(7)
        self.assertTrue(p._source_drain.forget(7))
        p._retire_abort_binding(7)
        # Retention of retired identities is not the security boundary.
        p._retired_abort_rooms.clear()
        p._abort_room_bindings.clear()
        p._source_room_pair_keys.clear()
        p._open_source_room(7, "new-pair")
        p.request_status[7] = env["KVPoll"].Bootstrapping
        self.assertFalse(p._bind_abort_metadata(7, old, "session"))
        self.assertNotIn(7, p.transfer_infos)
        p._handle_abort_notification(
            env["AbortNotification"](7, "decode", 6000, 11).to_zmq()
        )
        self.assertEqual(p.request_status[7], env["KVPoll"].Bootstrapping)
        self.assertEqual(sent, [])
        new = self.metadata("new-pair", 22)
        self.assertTrue(p._bind_abort_metadata(7, new, "session"))
        self.assertIs(p.transfer_infos[7]["session"], new)

    def test_unseen_stale_metadata_before_sender_cannot_choose_source_owner(self):
        p, d, sent, env = wire_managers()
        self.prepare_destinations(p)
        old = self.metadata("unseen-old", 11)
        new = self.metadata("new", 22)
        self.assertFalse(p._bind_abort_metadata(7, old, "old-session"))
        self.assertFalse(p._bind_abort_metadata(7, new, "new-session"))
        self.assertNotIn(7, p.transfer_infos)
        p._open_source_room(7, "new")
        self.assertEqual(set(p.transfer_infos[7]), {"new-session"})
        self.assertEqual(p._abort_room_bindings[7][1], {("decode", 6000): 22})
        self.assertNotIn(7, p._pending_abort_metadata)

    def test_missing_shared_pair_key_is_fail_closed(self):
        p, d, sent, env = wire_managers()
        with self.assertRaisesRegex(ValueError, "bootstrap_pair_key"):
            p._open_source_room(7)
        self.assertNotIn(7, p._source_drain._generations)
        self.assertFalse(p._bind_abort_metadata(7, self.metadata(None, 11), "session"))
        self.assertEqual(p._pending_abort_metadata, {})

    def test_retired_pair_key_cannot_be_reused_for_new_source(self):
        p, d, sent, env = wire_managers()
        p._open_source_room(7, "old")
        p._source_drain.poison(7)
        self.assertTrue(p._source_drain.forget(7))
        p._retire_abort_binding(7)
        with self.assertRaisesRegex(ValueError, "fresh bootstrap_pair_key"):
            p._open_source_room(7, "old")
        self.assertNotIn(7, p._source_drain._generations)

    def test_unpublished_metadata_expiry_does_not_clear_active_ownership(self):
        p, d, sent, env = wire_managers()
        info = self.metadata("pending", 11)
        self.assertFalse(p._bind_abort_metadata(7, info, "session"))
        p._pending_abort_metadata_times[(7, "pending", "session")] -= 301
        p._open_source_room(8, "active")
        self.assertTrue(p._bind_abort_metadata(8, self.metadata("active", 22)))
        self.assertNotIn(7, p._pending_abort_metadata)
        self.assertEqual(p._pending_abort_metadata_count, 0)
        self.assertEqual(p._source_room_pair_keys[8], "active")
        self.assertEqual(p._abort_room_bindings[8][1], {("decode", 6000): 22})

    def test_unowned_metadata_budget_and_claim_are_bounded(self):
        p, d, sent, env = wire_managers()
        info = self.metadata("new", 22)
        self.prepare_destinations(p)
        self.assertFalse(p._bind_abort_metadata(7, info, "session"))
        self.assertEqual(p._pending_abort_metadata_count, 1)
        self.assertFalse(p._bind_abort_metadata(7, info, "session"))
        self.assertEqual(p._pending_abort_metadata_count, 1)
        p._pending_abort_metadata_count = 4096
        self.assertFalse(p._bind_abort_metadata(8, info, "other-session"))
        self.assertNotIn(8, p._pending_abort_metadata)
        p._pending_abort_metadata_count = 1
        p._open_source_room(7, "new")
        self.assertEqual(p._pending_abort_metadata_count, 0)
        self.assertEqual(p._pending_abort_metadata, {})

    def test_unknown_or_legacy_abort_never_authorizes_free(self):
        p, d, sent, env = wire_managers()
        p._open_source_room(7, "pair-7")
        p.request_status[7] = env["KVPoll"].Bootstrapping
        # A stale identified abort is ignored; legacy abort cancels the room
        # but neither path authorizes freeing an unacknowledged destination.
        for generation in (111, None):
            p._handle_abort_notification(
                env["AbortNotification"](7, "decode", 6000, generation).to_zmq()
            )
            expected = "Bootstrapping" if generation is not None else "Failed"
            self.assertEqual(p.request_status[7], getattr(env["KVPoll"], expected))
        self.assertEqual(sent, [])
        self.assertFalse(
            p._bind_abort_metadata(
                7,
                SimpleNamespace(
                    endpoint="decode",
                    dst_port=6000,
                    abort_generation=None,
                    bootstrap_pair_key="pair-7",
                ),
            )
        )

    def test_metadata_before_sender_cannot_ack_before_source_owner_is_terminal(self):
        p, d, sent, env = wire_managers()
        info = self.metadata("pair-7", 19)
        self.prepare_destinations(p)
        self.assertFalse(p._bind_abort_metadata(7, info, "session"))
        self.assertNotIn(7, p.transfer_infos)
        msg = env["AbortNotification"](7, "decode", 6000, 19).to_zmq()
        p._handle_abort_notification(msg)
        self.assertEqual(sent, [])
        p.request_status[7] = env["KVPoll"].Bootstrapping
        p._open_source_room(7, "pair-7")
        p._handle_abort_notification(msg)
        self.assertEqual(p.request_status[7], env["KVPoll"].Failed)
        self.assertEqual(len(sent), 1)
        self.assertFalse(
            p._source_drain.publish(SimpleNamespace(room=7), Mock(), lambda: True)
        )

    def test_ack_send_releases_source_lock_before_network_io(self):
        p, d, sent, env = wire_managers()
        p.register_deferred_ack_target(7, env["AckTarget"]("decode", 6000, 1))
        sending, finish, acquired = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )

        def send(*args, **kwargs):
            sending.set()
            self.assertTrue(finish.wait(3))

        def acquire_source():
            with p._source_drain.lock:
                acquired.set()

        p._send_multipart_locked = send
        with ThreadPoolExecutor(2) as pool:
            pending = pool.submit(p._maybe_ack_drained_abort, 7)
            try:
                self.assertTrue(sending.wait(3))
                probe = pool.submit(acquire_source)
                self.assertTrue(
                    acquired.wait(1), "network send holds source drain lock"
                )
            finally:
                finish.set()
            pending.result(3)
            probe.result(3)

    def test_registration_at_final_pop_is_atomic(self):
        m = manager()
        m.register_deferred_ack_target(
            7, SimpleNamespace(ip="decode", port=1, generation=1)
        )
        replacement = SimpleNamespace(ip="decode", port=1, generation=2)
        attempted, finished = threading.Event(), threading.Event()
        threads = []
        lines = COMMON.read_text(encoding="utf-8").splitlines()

        def register():
            attempted.set()
            m.register_deferred_ack_target(7, replacement)
            finished.set()

        def trace(frame, event, arg):
            if (
                event == "line"
                and frame.f_code.co_name == "_maybe_ack_drained_abort"
                and "self._deferred_ack_targets.pop(room, None)"
                in lines[frame.f_lineno - 1]
                and not threads
            ):
                worker = threading.Thread(target=register)
                threads.append(worker)
                worker.start()
                self.assertTrue(attempted.wait(2))
                # Old code lets registration finish here, then deletes it.
                # With the state lock, registration waits until pop completes.
                finished.wait(0.2)
            return trace

        sys.settrace(trace)
        try:
            m._maybe_ack_drained_abort(7)
        finally:
            sys.settrace(None)
            for worker in threads:
                worker.join(3)
        self.assertTrue(threads)
        self.assertTrue(finished.is_set())
        self.assertIs(m._deferred_ack_targets[7][("decode", 1)], replacement)

    def test_control_send_does_not_wait_for_cache_or_send_lock(self):
        env = {"zmq": SimpleNamespace(DONTWAIT=1)}
        cls = load_methods(
            COMMON,
            ["_connect", "_send_multipart_locked"],
            env,
            class_name="CommonKVManager",
        )
        m = cls()
        m._socket_lock = threading.Lock()
        m._socket_send_locks = {"peer": threading.Lock()}
        sock = Mock()
        m._socket_cache, m._monitor_cache = {"peer": sock}, {}
        for lock in (m._socket_lock, m._socket_send_locks["peer"]):
            lock.acquire()
            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(
                    m._send_multipart_locked, "peer", [b"ACK"], flags=1
                )
                try:
                    with self.assertRaises(BlockingIOError):
                        pending.result(timeout=1)
                finally:
                    lock.release()
        sock.send_multipart.assert_not_called()

    def test_receiver_retry_does_not_wait_for_bootstrap_send_lock(self):
        p, d, sent, env = wire_managers()
        env["time"] = time
        cls = load_methods(
            COMMON,
            ["_send_abort_notification", "retry_abort_notification"],
            env,
            class_name="CommonKVReceiver",
        )
        r = cls()
        r._abort_generation, r._last_abort_notification_time = 123, None
        r.kv_mgr, r.bootstrap_room, r.bootstrap_infos = d, 7, [{}]
        d.local_ip, d.rank_port = "decode", 6000
        lock, sock = threading.Lock(), Mock()
        r._connect_to_bootstrap_server = lambda info, **kwargs: (sock, lock)
        lock.acquire()
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(r.retry_abort_notification)
            try:
                pending.result(timeout=1)
            finally:
                lock.release()
        sock.send_multipart.assert_not_called()
        self.assertEqual(r._abort_generation, 123)

    def test_receiver_cache_lock_is_nonblocking_for_control_messages(self):
        cls = load_methods(COMMON, ["_connect"], {}, class_name="CommonKVReceiver")
        r = cls()
        r._global_lock = threading.Lock()
        r._global_lock.acquire()
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(r._connect, "peer", nonblocking=True)
            try:
                with self.assertRaises(BlockingIOError):
                    pending.result(timeout=1)
            finally:
                r._global_lock.release()


FakeKVReceiver = load_methods(
    DECODE.parent / "fake/conn.py",
    ["__init__", "poll", "abort", "ensure_abort_notified", "failure_exception"],
    {"KVPoll": KVPoll, "logger": Mock()},
    class_name="FakeKVReceiver",
)
decode_abort = load_methods(
    DECODE,
    ["_matches_abort_rid", "_abort_decode_receivers"],
    {
        "KVPoll": KVPoll,
        "FakeKVReceiver": FakeKVReceiver,
        "is_health_check_req": load_methods(
            DECODE.parent / "checksum.py",
            ["is_health_check_req"],
            {"HEALTH_CHECK_RID_PREFIX": "HEALTH_CHECK"},
        ).is_health_check_req,
        "logger": Mock(),
    },
)


def queue(env, mgr, rid="r", ready=False):
    env.update(
        _matches_abort_rid=decode_abort._matches_abort_rid,
        _abort_decode_receivers=decode_abort._abort_decode_receivers,
        FakeKVReceiver=FakeKVReceiver,
    )
    cls = load_methods(
        DECODE,
        [
            "abort_matching",
            "pop_transferred",
            "_abort_failed_transfer",
            "_record_transfer_failure",
            "_defer_failed_transfer",
            "_drop_uncommitted",
            "drop_by_rids",
            "_defer_release",
            "_reduce_deferred_flags",
            "_deferred_entry_drained",
            "_is_host_staged_entry",
            "_observe_deferred_kv_release",
            "_release_request",
            "resolve_deferred_releases",
            "_do_release",
            "has_pending_deferred_releases",
            "num_pending_deferred_releases",
            "release_memory_occupation",
        ],
        env,
        class_name="DecodeTransferQueue",
    )
    q = cls()
    q.gloo_group = object()
    q.queue = []
    q.enable_staging = False
    q.enable_host_receive = False
    q.tree_cache = object()
    q._release_pd_hidden_rows = Mock()
    q.req_to_metadata_buffer_idx_allocator = Mock()
    q.metadata_buffers = SimpleNamespace(bootstrap_room={3: 7})
    # Run the production outcome validator and real Prometheus collectors.
    # The old no-op Mock hid a ValueError after peer_failed had freed KV, which
    # then killed the serving Scheduler despite successful allocator cleanup.
    metrics = load_methods(
        METRICS,
        [
            "observe_decode_deferred_kv_release",
            "_log_histogram",
            "increment_decode_health_probe_cancelled",
            "increment_bootstrap_failed_reqs",
            "increment_transfer_failed_reqs",
        ],
        {},
        class_name="SchedulerMetricsCollector",
    )()
    q._test_registry = CollectorRegistry()
    metrics.labels = {"dp_rank": "0"}
    for name, extra_labels in (
        ("num_decode_health_probe_cancelled", ["queue"]),
        ("num_bootstrap_failed_reqs", []),
        ("num_transfer_failed_reqs", []),
    ):
        setattr(
            metrics,
            name,
            Counter(
                "sglang:" + name + "_total",
                name,
                ["dp_rank"] + extra_labels,
                registry=q._test_registry,
            ),
        )
    metrics.decode_deferred_kv_release_total = Counter(
        "sglang:decode_deferred_kv_release_total",
        "Releases",
        ["dp_rank", "outcome"],
        registry=q._test_registry,
    )
    metrics.decode_deferred_kv_release_seconds = Histogram(
        "sglang:decode_deferred_kv_release_seconds",
        "Hold time",
        ["dp_rank"],
        registry=q._test_registry,
    )
    q.scheduler = SimpleNamespace(
        metrics_reporter=SimpleNamespace(enable_metrics=True), metrics_collector=metrics
    )
    q._observe_deferred_kv_release = Mock(wraps=q._observe_deferred_kv_release)
    q._deferred_release_quarantine = {}
    generation = mgr.register_deferred_abort_room(7)
    if ready:
        mgr.note_abort_ack(7, 0, generation)
    receiver = SimpleNamespace(
        kv_mgr=mgr,
        _abort_generation=generation,
        clear=Mock(),
        retry_abort_notification=Mock(),
    )
    req = SimpleNamespace(
        req=SimpleNamespace(rid=rid, bootstrap_room=7), kv_receiver=receiver
    )
    q._deferred_releases = [(req, 90.0, 110.0, 3, frozenset({0}))]
    return q, req


class PairMin:
    """Bounded two-rank MIN simulator using real preflight tensor payloads."""

    def __init__(self):
        self.pending = []
        self.lengths = []
        self.lock = threading.Lock()
        self.barrier = threading.Barrier(2, action=self.reduce)

    def reduce(self):
        a, b = self.pending
        if len(a.values) != len(b.values):
            raise AssertionError("variable collective reached with mismatched shape")
        self.lengths.append(len(a.values))
        result = [min(x, y) for x, y in zip(a.values, b.values)]
        a.values[:] = b.values[:] = result
        self.pending.clear()

    def __call__(self, tensor, **kw):
        with self.lock:
            self.pending.append(tensor)
        self.barrier.wait(timeout=5)


class TestDecodeReleaseConsensus(CustomTestCase):
    def setUp(self):
        self.env = load_collective_helpers()

        class Tensor(list):
            @property
            def values(self):
                return self

            def tolist(self):
                return list(self)

        self.env["torch"].tensor = lambda values, **kwargs: Tensor(values)
        self.env["torch"].int64 = object()
        self.env["torch"].uint8 = object()
        self.env["dist"].get_world_size = lambda group: 2
        self.env["dist"].ReduceOp = SimpleNamespace(MIN="min")
        self.env["zlib"] = zlib
        path = ROOT / "python/sglang/srt/disaggregation/utils.py"
        nodes = [
            node
            for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.FunctionDef)
            and node.name in {"_all_reduce_flags_preflight", "_all_reduce_polls"}
        ]
        exec(
            compile(
                ast.fix_missing_locations(
                    ast.Module(
                        body=[
                            ast.ImportFrom("__future__", [ast.alias("annotations")], 0)
                        ]
                        + nodes,
                        type_ignores=[],
                    )
                ),
                str(path),
                "exec",
            ),
            self.env,
        )
        self.env.update(
            time=SimpleNamespace(monotonic=lambda: 100.0),
            release_kv_cache=Mock(),
            logger=Mock(),
        )
        self.env["all_reduce_with_timeout"] = lambda *a, **kw: None

    def _probe_queue(self, rid="HEALTH_CHECK_test"):
        mgr = manager()
        mgr.enable_deferred_decode_kv_release = True
        q, dr = queue(self.env, mgr, rid)
        self.env.update(
            KVPoll=KVPoll,
            HTTPStatus=HTTPStatus,
            HiCacheRestoreResult=SimpleNamespace(FAILED="failed"),
            prepare_abort=Mock(),
            poll_and_all_reduce=lambda receivers, group: [r.poll() for r in receivers],
        )
        dr.req.bootstrap_room = 0
        dr.req.return_logprob = False
        dr.kv_receiver = FakeKVReceiver(mgr, "fake", 0)
        dr.kv_receiver.clear = Mock()
        dr.metadata_buffer_index = 3
        dr.hicache_restore_status = None
        dr.health_probe_cancelled = False
        q.scheduler.output_streamer = Mock()
        q.scheduler.enable_decode_hicache = q.scheduler.enable_hisparse = False
        q.tp_rank = 0
        q.locally_aborted_rids = set()
        q.queue = [dr]
        q._deferred_releases = []
        q.enable_deferred_kv_release = True
        q.deferred_kv_release_timeout = 30
        q._poll_with_metadata_gate = lambda: [dr.kv_receiver.poll()]
        q._consume_pd_hidden_acked_chunks = Mock()
        q._drain_pd_hidden_ready_chunks = Mock()
        q._clean_hicache_prefetch_resources = Mock()
        return q, dr

    def _prealloc(self, q):
        pre = load_methods(
            DECODE,
            ["abort_matching", "_update_handshake_waiters"],
            self.env,
            class_name="DecodePreallocQueue",
        )()
        pre.scheduler = q.scheduler
        pre.queue = q.queue
        pre.pending_reqs = []
        pre.locally_aborted_rids = set()
        pre.pp_size = 1
        pre.tp_rank = 0
        pre.gloo_group = q.gloo_group
        return pre

    def test_prealloc_cancelled_probe_is_not_a_bootstrap_failure(self):
        q, dr = self._probe_queue()
        pre = self._prealloc(q)
        for _ in range(2):
            self.assertEqual(pre.abort_matching(dr.req), [dr.req.rid])
        pre._update_handshake_waiters()
        self.assertFalse(pre.locally_aborted_rids)
        self.env["prepare_abort"].assert_called_once_with(
            dr.req, "Health probe cancelled"
        )
        self.env["logger"].error.assert_not_called()
        self.assertEqual(
            q._test_registry.get_sample_value(
                "sglang:num_decode_health_probe_cancelled_total",
                {"dp_rank": "0", "queue": "prealloc"},
            ),
            1,
        )
        self.assertIsNone(
            q._test_registry.get_sample_value(
                "sglang:num_bootstrap_failed_reqs_total", {"dp_rank": "0"}
            )
        )

    def test_real_receiver_or_prior_failure_cannot_be_masked_by_probe_cancel(self):
        for case in ("real_receiver", "already_failed", "other_fake"):
            with self.subTest(case=case):
                rid = "ordinary" if case == "other_fake" else "HEALTH_CHECK_test"
                q, dr = self._probe_queue(rid)
                if case == "real_receiver":
                    dr.kv_receiver = Mock()
                    dr.kv_receiver.poll.return_value = KVPoll.Failed
                elif case == "already_failed":
                    dr.kv_receiver.conclude_state = KVPoll.Failed
                pre = self._prealloc(q)
                pre.abort_matching(dr.req)
                pre._update_handshake_waiters()
                self.assertFalse(dr.health_probe_cancelled)
                self.assertEqual(
                    q._test_registry.get_sample_value(
                        "sglang:num_bootstrap_failed_reqs_total", {"dp_rank": "0"}
                    ),
                    1,
                )

    def test_transfer_cancelled_probe_releases_after_vote_once(self):
        q, dr = self._probe_queue()
        receiver = dr.kv_receiver
        mgr = receiver.kv_mgr
        generation = mgr.register_deferred_abort_room(0)
        mgr.note_abort_ack(0, 1, generation)
        for _ in range(2):
            q.abort_matching(dr.req)
        self.assertEqual(q.pop_transferred(), [])
        self.assertFalse(q.locally_aborted_rids)
        self.env["release_kv_cache"].assert_not_called()
        self.assertEqual(len(q._deferred_releases), 1)
        q.resolve_deferred_releases()
        q.resolve_deferred_releases()
        self.assertFalse(q.has_pending_deferred_releases())
        self.assertTrue(mgr.is_abort_release_safe(0, generation, {1}))
        self.env["release_kv_cache"].assert_called_once_with(
            dr.req, q.tree_cache, checkpoint=False
        )
        q.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(3)
        receiver.clear.assert_called_once()
        q.scheduler.output_streamer.stream_output.assert_called_once()
        self.env["logger"].error.assert_not_called()
        self.assertEqual(
            q._test_registry.get_sample_value(
                "sglang:num_decode_health_probe_cancelled_total",
                {"dp_rank": "0", "queue": "transfer"},
            ),
            1,
        )
        self.assertIsNone(
            q._test_registry.get_sample_value(
                "sglang:num_transfer_failed_reqs_total", {"dp_rank": "0"}
            )
        )

    def test_failed_fake_transfer_without_local_cancel_still_counts(self):
        q, dr = self._probe_queue()
        dr.kv_receiver.conclude_state = KVPoll.Failed
        self.assertEqual(q.pop_transferred(), [])
        self.env["logger"].error.assert_called_once()
        self.assertEqual(
            q._test_registry.get_sample_value(
                "sglang:num_transfer_failed_reqs_total", {"dp_rank": "0"}
            ),
            1,
        )
        q.resolve_deferred_releases()
        self.env["release_kv_cache"].assert_called_once()

    def test_probe_cancel_does_not_mask_local_restore_failure(self):
        q, dr = self._probe_queue()
        q.abort_matching(dr.req)
        dr.hicache_restore_status = self.env["HiCacheRestoreResult"].FAILED
        self.assertEqual(q.pop_transferred(), [])
        self.assertFalse(q.locally_aborted_rids)
        self.assertIn(
            "HiCache local restore failed", self.env["logger"].error.call_args.args[0]
        )
        self.assertEqual(
            q._test_registry.get_sample_value(
                "sglang:num_transfer_failed_reqs_total", {"dp_rank": "0"}
            ),
            1,
        )

    def test_transfer_cancel_preserves_generation_until_source_drains(self):
        """Cancelling twice must not discard early ACKs or reject later ACKs."""
        self.env["_matches_abort_rid"] = load_methods(
            DECODE, ["_matches_abort_rid"], {}
        )._matches_abort_rid
        for delayed_ack in (False, True):
            with self.subTest(delayed_ack=delayed_ack):
                p, d, _, env = wire_managers()
                clock = [100.0]
                env["time"] = self.env["time"] = SimpleNamespace(
                    monotonic=lambda: clock[0]
                )
                cls = extract_class(
                    COMMON,
                    "CommonKVReceiver",
                    {
                        "abort",
                        "ensure_abort_notified",
                        "_send_abort_notification",
                        "retry_abort_notification",
                        "clear",
                        "_clear",
                    },
                    [],
                    env,
                )
                r = cls()
                r.kv_mgr = d
                r.bootstrap_room, r.bootstrap_addr, r.init_time = 7, "prefill", 1.0
                r._owns_bootstrap_room = True
                r._lifecycle_lock = threading.RLock()
                r._transfer_generation = (1 << 96) + 123
                r._bootstrap_pair_key = "pair-7"
                r.abort_notified, r._abort_generation = False, None
                r._last_abort_notification_time = None
                r.bootstrap_infos = [
                    {"rank_ip": "prefill", "rank_port": 7000, "prefill_ack_rank": 0}
                ]
                r._connect_to_bootstrap_server = lambda info, **kwargs: (
                    SimpleNamespace(
                        send_multipart=lambda frames, **kwargs: (
                            p._handle_abort_notification(frames)
                        )
                    ),
                    threading.Lock(),
                )
                d.local_ip, d.rank_port = "decode", 6000
                d.record_failure = Mock()
                d.defer_decode_allocation = False
                d.required_prefill_response_num_table = {}
                d.prefill_response_tracker = defaultdict(set)
                d.addr_to_rooms_tracker = defaultdict(set)
                generation = p._open_source_room(7, "pair-7")
                p._abort_room_bindings[7] = (
                    generation,
                    {("decode", 6000): r._transfer_generation},
                )
                chunk = SimpleNamespace(room=7)
                if delayed_ack:
                    p._source_drain.publish(chunk, Mock(), lambda: True)
                    p._source_drain.begin(chunk)

                q, dr = queue(self.env, d)
                d.clear_deferred_abort_state(7)
                dr.kv_receiver, dr.metadata_buffer_index = r, 3
                q.queue, q._deferred_releases = [dr], []
                q.tp_rank, q.locally_aborted_rids = 0, set()
                q.deferred_kv_release_timeout = 30.0
                self.env["release_kv_cache"].reset_mock()
                cancel = SimpleNamespace(rid=dr.req.rid, abort_all=False)
                q.abort_matching(cancel)
                q.abort_matching(cancel)
                q._defer_release(dr)
                q.queue = []
                if delayed_ack:
                    # Default policy stops Decode with the active source still
                    # holding the destination. A stale ACK cannot bypass it.
                    d.handle_abort_ack_message(
                        env["AbortAck"](7, 0, r._transfer_generation - 1).to_zmq()
                    )
                    clock[0] += 30.0
                    with self.assertRaisesRegex(
                        self.env["DisaggregationCollectiveError"], "stopping Decode"
                    ):
                        q.resolve_deferred_releases()
                    self.assertEqual(q.num_pending_deferred_releases(), 1)
                    self.assertEqual(q.metadata_buffers.bootstrap_room[3], 7)
                    self.env["release_kv_cache"].assert_not_called()
                    p._source_drain.complete(chunk)
                    p._maybe_ack_drained_abort(7)
                q.resolve_deferred_releases()
                q.resolve_deferred_releases()
                self.assertEqual(q.num_pending_deferred_releases(), 0)
                self.assertEqual(q.metadata_buffers.bootstrap_room[3], 0)
                self.assertNotIn(7, d._deferred_abort_ack_tracker)
                self.assertIsNone(dr.kv_receiver)
                self.env["release_kv_cache"].assert_called_once_with(
                    dr.req, q.tree_cache, checkpoint=False
                )
                q.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(3)

    def test_timeout_preserves_all_destination_owners(self):
        q, dr = queue(self.env, manager())
        q._deferred_releases[0] = (dr, 50.0, 99.0, 3, frozenset({0}))
        with self.assertRaisesRegex(
            self.env["DisaggregationCollectiveError"], "stopping Decode"
        ):
            q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_not_called()
        q._release_pd_hidden_rows.assert_not_called()
        q.req_to_metadata_buffer_idx_allocator.free.assert_not_called()
        dr.kv_receiver.clear.assert_not_called()
        with self.assertRaises(RuntimeError):
            q.release_memory_occupation()
        q._observe_deferred_kv_release.assert_called_once_with(50.0, "timeout")

    def test_complete_acks_release_all_owners_once(self):
        q, dr = queue(self.env, manager(), ready=True)
        receiver = dr.kv_receiver
        q.resolve_deferred_releases()
        q.resolve_deferred_releases()
        self.env["release_kv_cache"].assert_called_once_with(
            dr.req, q.tree_cache, checkpoint=False
        )
        q._release_pd_hidden_rows.assert_called_once_with(dr)
        q.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(3)
        receiver.clear.assert_called_once_with()
        self.assertFalse(q.has_pending_deferred_releases())

    def test_expiry_stops_before_releasing_other_rooms(self):
        mgr = manager()
        q, held = queue(self.env, mgr)
        _, ready = queue(self.env, manager(), rid="ready")
        ready.req.bootstrap_room = 8
        ready.kv_receiver.kv_mgr = mgr
        ready.kv_receiver._abort_generation = mgr.register_deferred_abort_room(8)
        mgr.note_abort_ack(8, 0, ready.kv_receiver._abort_generation)
        q._deferred_releases = [
            (held, 50.0, 99.0, 3, frozenset({0})),
            (ready, 90.0, 110.0, 4, frozenset({0})),
        ]
        q.metadata_buffers.bootstrap_room[4] = 8
        with self.assertRaises(self.env["DisaggregationCollectiveError"]):
            q.resolve_deferred_releases()
        self.assertEqual(q.metadata_buffers.bootstrap_room, {3: 7, 4: 8})
        self.assertEqual(q.num_pending_deferred_releases(), 2)
        self.env["release_kv_cache"].assert_not_called()

    def test_partial_free_exception_is_quarantined_without_retry(self):
        q, dr = queue(self.env, manager(), ready=True)
        q._release_pd_hidden_rows.side_effect = RuntimeError("partially freed")
        with self.assertRaises(self.env["DisaggregationCollectiveError"]):
            q.resolve_deferred_releases()
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_called_once()
        q._release_pd_hidden_rows.assert_called_once()
        q.req_to_metadata_buffer_idx_allocator.free.assert_not_called()

    def test_waiting_queue_drives_retry_and_releases_only_after_ack(self):
        q, dr = queue(self.env, manager())
        receiver = dr.kv_receiver
        generation = receiver.kv_mgr._deferred_abort_ack_tracker[7].generation
        receiver.retry_abort_notification.side_effect = lambda: (
            receiver.kv_mgr.note_abort_ack(7, 0, generation)
        )
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_not_called()
        q.resolve_deferred_releases()
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 0)
        self.env["release_kv_cache"].assert_called_once()
        receiver.retry_abort_notification.assert_called_once()

    def _run_pair(self, queues):
        pair = PairMin()
        self.env["all_reduce_with_timeout"] = pair
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(q.resolve_deferred_releases) for q in queues]
            errors = []
            for job in jobs:
                try:
                    job.result(timeout=10)
                except Exception as exc:
                    errors.append(exc)
        return pair, errors

    def test_rank_local_ack_readiness_cannot_release_one_rank_early(self):
        a, _ = queue(self.env, manager(), ready=True)
        b, _ = queue(self.env, manager(), ready=False)
        _, errors = self._run_pair([a, b])
        self.assertEqual(errors, [])
        self.assertEqual(
            [a.num_pending_deferred_releases(), b.num_pending_deferred_releases()],
            [1, 1],
        )
        self.env["release_kv_cache"].assert_not_called()

    def test_one_rank_expiry_stops_all_ranks_without_freeing(self):
        for expired_deadline in (99.0, None):
            with self.subTest(deadline=expired_deadline):
                a, dr_a = queue(self.env, manager(), ready=True)
                b, dr_b = queue(self.env, manager(), ready=False)
                b._deferred_releases[0] = (
                    dr_b,
                    50.0,
                    expired_deadline,
                    3,
                    frozenset({0}),
                )
                _, errors = self._run_pair([a, b])
                self.assertEqual(len(errors), 2)
                self.assertTrue(
                    all(
                        isinstance(e, self.env["DisaggregationCollectiveError"])
                        and "stopping Decode" in str(e)
                        for e in errors
                    )
                )
                self.env["release_kv_cache"].assert_not_called()
                for q, dr in ((a, dr_a), (b, dr_b)):
                    self.assertEqual(q.num_pending_deferred_releases(), 1)
                    self.assertEqual(q.metadata_buffers.bootstrap_room[3], 7)
                    dr.kv_receiver.clear.assert_not_called()
                    q.req_to_metadata_buffer_idx_allocator.free.assert_not_called()

    def test_count_and_identity_drift_fail_before_variable_reduce(self):
        for mismatch in ("empty", "rid"):
            with self.subTest(mismatch=mismatch):
                a, _ = queue(self.env, manager(), ready=True)
                b, _ = queue(self.env, manager(), rid="other", ready=True)
                if mismatch == "empty":
                    b._deferred_releases = []
                pair, errors = self._run_pair([a, b])
                self.assertEqual(len(errors), 2)
                self.assertTrue(
                    all(
                        isinstance(e, self.env["DisaggregationCollectiveError"])
                        for e in errors
                    )
                )
                self.assertEqual(pair.lengths, [8])
                self.env["release_kv_cache"].assert_not_called()

    def test_default_timeout_preserves_slots_until_all_eight_writers_ack(self):
        mgr = manager()
        q, dr = queue(self.env, mgr)
        dr.kv_receiver.prefill_info = SimpleNamespace(heartbeat_failed=True)
        gen = dr.kv_receiver._abort_generation
        q._deferred_releases[0] = (dr, 0.0, 30.0, 3, frozenset(range(8)))
        for rank in range(7):
            mgr.note_abort_ack(7, rank, gen)
        mgr.note_abort_ack(7, 7, gen + 1)
        self.env["time"].monotonic = lambda: 3600.0
        with self.assertRaisesRegex(
            self.env["DisaggregationCollectiveError"], "stopping Decode"
        ):
            q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.assertEqual(q.metadata_buffers.bootstrap_room[3], 7)
        self.assertIsNotNone(dr.kv_receiver)
        self.env["release_kv_cache"].assert_not_called()
        q.req_to_metadata_buffer_idx_allocator.free.assert_not_called()
        q._release_pd_hidden_rows.assert_not_called()
        q._observe_deferred_kv_release.assert_called_once_with(3600.0, "timeout")
        # Simulate the last ACK after catching the stop signal.
        mgr.note_abort_ack(7, 7, gen)
        q.resolve_deferred_releases()
        q.resolve_deferred_releases()
        self.assertFalse(q.has_pending_deferred_releases())
        self.assertIsNone(dr.kv_receiver)
        self.assertEqual(q.metadata_buffers.bootstrap_room[3], 0)
        self.env["release_kv_cache"].assert_called_once_with(
            dr.req, q.tree_cache, checkpoint=False
        )
        q.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(3)
        self.assertEqual(
            q._test_registry.get_sample_value(
                "sglang:decode_deferred_kv_release_total",
                {"dp_rank": "0", "outcome": "drained"},
            ),
            1,
        )
        self.assertEqual(
            q._test_registry.get_sample_value(
                "sglang:decode_deferred_kv_release_seconds_sum", {"dp_rank": "0"}
            ),
            3600.0 + 3600.0,  # Timeout and simulated late drain.
        )

    def test_pp_drop_preserves_receiver_and_order_despite_local_poll_skew(self):
        """PP failure consensus must retain even a locally transferring destination."""
        scheduler = load_methods(
            ROOT / "python/sglang/srt/managers/scheduler_pp_mixin.py",
            ["process_decode_transfer_queue"],
            dict(_is_hcu=True, KVPoll=KVPoll),
        )
        self.env.update(
            HTTPStatus=SimpleNamespace(INTERNAL_SERVER_ERROR=500),
            prepare_abort=Mock(),
        )
        queues = []
        for failed_rid in ("a", "b"):
            mgr = manager()
            mgr.enable_deferred_decode_kv_release = True
            q, first = queue(self.env, mgr, rid="a")
            q.tp_rank = len(queues)
            q._deferred_releases.clear()
            q.enable_deferred_kv_release = True
            q.deferred_kv_release_timeout = 30
            q.deferred_kv_force_release_timeout = 60
            q.scheduler.enable_hisparse = False
            q.scheduler.metrics_reporter.enable_metrics = False
            q.scheduler.output_streamer = Mock()
            q.scheduler.waiting_queue = []
            q.scheduler.disagg_decode_transfer_queue = q
            q.locally_aborted_rids = {failed_rid}
            q.pop_transferred = Mock(return_value=[])
            q._clean_hicache_prefetch_resources = Mock()
            q.metadata_buffers.bootstrap_room[4] = 8
            q.queue = [
                first,
                SimpleNamespace(
                    req=SimpleNamespace(rid="b", bootstrap_room=8),
                    kv_receiver=SimpleNamespace(
                        kv_mgr=mgr,
                        _abort_generation=mgr.register_deferred_abort_room(8),
                        retry_abort_notification=Mock(),
                        clear=Mock(),
                    ),
                ),
            ]
            for idx, item in enumerate(q.queue, 3):
                item.metadata_buffer_index = idx
                item.req.return_logprob = False
                rx = item.kv_receiver
                rx.poll = Mock(
                    return_value=(
                        KVPoll.Failed
                        if item.req.rid == failed_rid
                        else KVPoll.Transferring
                    )
                )
                rx.abort_notified = item.req.rid == failed_rid
                rx.abort = Mock()
                rx.failure_exception = Mock()
                rx.ensure_abort_notified = Mock()
                rx.bootstrap_infos = [{"prefill_ack_rank": 0}]
            receivers = [item.kv_receiver for item in q.queue]
            scheduler.process_decode_transfer_queue(q.scheduler, [[], ["b", "a"]])
            self.assertFalse(q.locally_aborted_rids)
            self.assertEqual(q.queue, [])
            self.assertEqual([e[0].req.rid for e in q._deferred_releases], ["a", "b"])
            self.assertEqual(
                [e[0].kv_receiver for e in q._deferred_releases], receivers
            )
            for rx in receivers:
                rx.ensure_abort_notified.assert_called_once_with(force_arm=True)
                rx.clear.assert_not_called()
            stream = q.scheduler.output_streamer.stream_output
            self.assertEqual(stream.call_count, 1)
            self.assertEqual(stream.call_args.args[0][0].rid, failed_rid)
            queues.append(q)
        self.env["time"].monotonic = lambda: 159.0
        _, errors = self._run_pair(queues)
        self.assertEqual(errors, [])
        self.env["release_kv_cache"].assert_not_called()
        for q in queues:
            for item, *_ in q._deferred_releases:
                rx = item.kv_receiver
                rx.kv_mgr.note_abort_ack(
                    item.req.bootstrap_room, 0, rx._abort_generation
                )
        _, errors = self._run_pair(queues)
        self.assertEqual(errors, [])
        self.assertEqual(self.env["release_kv_cache"].call_count, 4)
        self.assertTrue(all(not q.has_pending_deferred_releases() for q in queues))

    def test_missing_peer_does_not_block_an_independent_drained_room(self):
        mgr = manager()
        q, held = queue(self.env, mgr, rid="missing")
        q.deferred_kv_force_release_timeout = 120.0
        q._deferred_releases[0] = (held, 0.0, 30.0, 3, frozenset({0}))
        gen = mgr.register_deferred_abort_room(8)
        mgr.note_abort_ack(8, 0, gen)
        other = SimpleNamespace(
            req=SimpleNamespace(rid="complete", bootstrap_room=8),
            kv_receiver=SimpleNamespace(
                kv_mgr=mgr, _abort_generation=gen, clear=Mock()
            ),
        )
        q.metadata_buffers.bootstrap_room[4] = 8
        q._deferred_releases.append((other, 0.0, 30.0, 4, frozenset({0})))
        q.resolve_deferred_releases()
        q.resolve_deferred_releases()
        self.assertIsNotNone(held.kv_receiver)
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.assertEqual(q.metadata_buffers.bootstrap_room, {3: 7, 4: 0})
        self.env["release_kv_cache"].assert_called_once_with(
            other.req, q.tree_cache, checkpoint=False
        )
        q.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(4)
        with self.assertRaisesRegex(RuntimeError, "live or quarantined"):
            q.release_memory_occupation()

    def test_heartbeat_policy_holds_live_peer_then_reclaims_failed_peer(self):
        q, dr = queue(self.env, manager())
        q.release_kv_on_prefill_failure = True
        peer = SimpleNamespace(heartbeat_failed=False)
        dr.kv_receiver.prefill_info = peer
        q._deferred_releases[0] = (dr, 50.0, 99.0, 3, frozenset({0}))
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_not_called()
        dr.kv_receiver.retry_abort_notification.assert_called_once()

        peer.heartbeat_failed = True
        q.resolve_deferred_releases()
        q.resolve_deferred_releases()
        self.env["release_kv_cache"].assert_called_once_with(
            dr.req, q.tree_cache, checkpoint=False
        )
        self.assertEqual(q.num_pending_deferred_releases(), 0)
        self.assertEqual(q.metadata_buffers.bootstrap_room[3], 0)
        q._observe_deferred_kv_release.assert_called_once_with(50.0, "peer_failed")

    def test_peer_failure_waits_for_deadline_and_all_rank_votes(self):
        a, dr_a = queue(self.env, manager())
        b, dr_b = queue(self.env, manager())
        for q, dr in ((a, dr_a), (b, dr_b)):
            q.release_kv_on_prefill_failure = True
            dr.kv_receiver.prefill_info = SimpleNamespace(heartbeat_failed=True)
        _, errors = self._run_pair([a, b])
        self.assertEqual(errors, [])
        self.env["release_kv_cache"].assert_not_called()
        for q, dr in ((a, dr_a), (b, dr_b)):
            q._deferred_releases[0] = (dr, 50.0, 99.0, 3, frozenset({0}))
        dr_b.kv_receiver.prefill_info.heartbeat_failed = False
        _, errors = self._run_pair([a, b])
        self.assertEqual(errors, [])
        self.env["release_kv_cache"].assert_not_called()
        dr_b.kv_receiver.prefill_info.heartbeat_failed = True
        _, errors = self._run_pair([a, b])
        self.assertEqual(errors, [])
        self.assertEqual(self.env["release_kv_cache"].call_count, 2)
        self.assertFalse(a.has_pending_deferred_releases())
        self.assertFalse(b.has_pending_deferred_releases())

    def test_real_metrics_peer_failure_frees_once_without_scheduler_exception(self):
        q, dr = queue(self.env, manager())
        q.release_kv_on_prefill_failure = True
        q.deferred_kv_force_release_timeout = 120.0
        dr.kv_receiver.prefill_info = SimpleNamespace(heartbeat_failed=True)
        q._deferred_releases[0] = (dr, 50.0, 80.0, 3, frozenset({0}))
        q.resolve_deferred_releases()
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 0)
        self.assertIsNone(dr.kv_receiver)
        self.env["release_kv_cache"].assert_called_once()
        self.assertEqual(
            q._test_registry.get_sample_value(
                "sglang:decode_deferred_kv_release_total",
                {"dp_rank": "0", "outcome": "peer_failed"},
            ),
            1,
        )

    def test_live_peer_forced_limit_runs_real_metrics_and_does_not_reset_timer(self):
        q, dr = queue(self.env, manager())
        q.deferred_kv_force_release_timeout = 300.0
        dr.kv_receiver.prefill_info = SimpleNamespace(heartbeat_failed=False)
        q._deferred_releases[0] = (dr, 0.0, 30.0, 3, frozenset({0}))
        self.env["time"].monotonic = lambda: 299.0
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_not_called()
        self.env["time"].monotonic = lambda: 300.0
        q.resolve_deferred_releases()
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 0)
        self.env["release_kv_cache"].assert_called_once()
        self.assertEqual(
            q._test_registry.get_sample_value(
                "sglang:decode_deferred_kv_release_total",
                {"dp_rank": "0", "outcome": "forced"},
            ),
            1,
        )
        self.assertEqual(
            q._test_registry.get_sample_value(
                "sglang:decode_deferred_kv_release_seconds_sum", {"dp_rank": "0"}
            ),
            300.0,
        )

    def test_forced_limit_waits_for_every_rank(self):
        a, dr_a = queue(self.env, manager())
        b, dr_b = queue(self.env, manager())
        for q, dr, start in ((a, dr_a, 0.0), (b, dr_b, 1.0)):
            q.deferred_kv_force_release_timeout = 300.0
            dr.kv_receiver.prefill_info = SimpleNamespace(heartbeat_failed=False)
            q._deferred_releases[0] = (dr, start, start + 30.0, 3, frozenset({0}))
        self.env["time"].monotonic = lambda: 300.0
        _, errors = self._run_pair([a, b])
        self.assertEqual(errors, [])
        self.env["release_kv_cache"].assert_not_called()
        self.env["time"].monotonic = lambda: 301.0
        _, errors = self._run_pair([a, b])
        self.assertEqual(errors, [])
        self.assertEqual(self.env["release_kv_cache"].call_count, 2)
        for q in (a, b):
            self.assertEqual(q.num_pending_deferred_releases(), 0)
            self.assertEqual(
                q._test_registry.get_sample_value(
                    "sglang:decode_deferred_kv_release_total",
                    {"dp_rank": "0", "outcome": "forced"},
                ),
                1,
            )

    def test_healthy_peer_ack_wins_even_after_force_deadline(self):
        q, dr = queue(self.env, manager(), ready=True)
        q.deferred_kv_force_release_timeout = 120.0
        dr.kv_receiver.prefill_info = SimpleNamespace(heartbeat_failed=False)
        q._deferred_releases[0] = (dr, 0.0, 30.0, 3, frozenset({0}))
        self.env["time"].monotonic = lambda: 121.0
        q.resolve_deferred_releases()
        self.assertEqual(
            q._test_registry.get_sample_value(
                "sglang:decode_deferred_kv_release_total",
                {"dp_rank": "0", "outcome": "drained"},
            ),
            1,
        )
        self.assertIsNone(
            q._test_registry.get_sample_value(
                "sglang:decode_deferred_kv_release_total",
                {"dp_rank": "0", "outcome": "forced"},
            )
        )

    def test_zero_force_timeout_keeps_live_peer_held_in_availability_mode(self):
        q, dr = queue(self.env, manager())
        q.release_kv_on_prefill_failure = True
        q.deferred_kv_force_release_timeout = 0.0
        dr.kv_receiver.prefill_info = SimpleNamespace(heartbeat_failed=False)
        self.env["time"].monotonic = lambda: 1_000_000.0
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_not_called()

    def test_force_policy_never_bypasses_host_receiver_drain(self):
        q, dr = queue(self.env, manager())
        q.enable_host_receive = True
        q.release_kv_on_prefill_failure = True
        q.deferred_kv_force_release_timeout = 120.0
        dr.host_staged = True
        dr.kv_receiver.is_abort_release_safe = lambda: False
        dr.kv_receiver.prefill_info = SimpleNamespace(heartbeat_failed=True)
        self.env["time"].monotonic = lambda: 1_000_000.0
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_not_called()


class TestPrefillHeartbeatRegistration(CustomTestCase):
    def _manager(self, peer):
        cls = load_methods(
            COMMON,
            ["_handle_node_failure", "_start_heartbeat_checker_thread"],
            {"logger": Mock(), "threading": threading},
            class_name="CommonKVManager",
        )
        mgr = cls()
        mgr.connection_lock = threading.Lock()
        mgr.connection_pool = {}
        mgr.prefill_info_table = {"p:8998": peer}
        mgr.addr_to_rooms_tracker = {}
        return mgr

    def test_pd_liveness_does_not_wait_for_generation_and_only_404_falls_back(self):
        """Long prefill output stalls must not invalidate an alive PD peer."""
        for live_status in (200, 404, 503):
            with self.subTest(live_status=live_status):
                peer = SimpleNamespace(heartbeat_failed=False)
                mgr = self._manager(peer)
                mgr.heartbeat_interval, mgr.max_failures = 0.001, 1
                mgr.heartbeat_failures = {}
                mgr._heartbeat_shutdown = threading.Event()
                mgr.session_pool_lock = threading.Lock()
                mgr._on_heartbeat_success = Mock()
                paths = []

                def probe(url, **kwargs):
                    paths.append(url.rsplit("/", 1)[-1])
                    mgr._heartbeat_shutdown.set()
                    # An old standalone bootstrap's /health is liveness too;
                    # a new API's /health may be a stalled generation probe.
                    status = (
                        live_status
                        if url.endswith("/health_live")
                        else (200 if live_status == 404 else 503)
                    )
                    return SimpleNamespace(status_code=status)

                mgr.session_pool = {"p:8998": SimpleNamespace(get=probe)}
                thread = mgr._start_heartbeat_checker_thread()
                try:
                    thread.join(timeout=2)
                    self.assertFalse(thread.is_alive())
                    self.assertEqual(peer.heartbeat_failed, live_status == 503)
                    self.assertEqual(
                        paths,
                        ["health_live", "health"]
                        if live_status == 404
                        else ["health_live"],
                    )
                finally:
                    mgr._heartbeat_shutdown.set()
                    thread.join(timeout=2)

    def test_failure_marks_only_original_registration(self):
        old = SimpleNamespace(heartbeat_failed=False)
        mgr = self._manager(old)
        mgr._handle_node_failure("p:8998", old)
        self.assertTrue(old.heartbeat_failed)
        self.assertEqual(mgr.prefill_info_table, {})
        new = SimpleNamespace(heartbeat_failed=False)
        mgr.prefill_info_table["p:8998"] = new
        mgr._handle_node_failure("p:8998", old)
        self.assertFalse(new.heartbeat_failed)
        self.assertIs(mgr.prefill_info_table["p:8998"], new)

    def test_heartbeat_requires_consecutive_failures(self):
        peer = SimpleNamespace(heartbeat_failed=False)
        mgr = self._manager(peer)
        mgr.heartbeat_interval = 0.001
        mgr.max_failures = 2
        mgr.heartbeat_failures = {}
        mgr._heartbeat_shutdown = threading.Event()
        mgr.session_pool_lock = threading.Lock()
        # A successful probe resets the first failure; only the final two
        # failures may invalidate the registration held by old receivers.
        session = SimpleNamespace(
            get=Mock(
                side_effect=[
                    SimpleNamespace(status_code=503),
                    SimpleNamespace(status_code=200),
                    OSError("peer unreachable"),
                    OSError("peer unreachable"),
                ]
            )
        )
        mgr.session_pool = {"p:8998": session}
        mgr._on_heartbeat_success = Mock()
        handle_failure = mgr._handle_node_failure

        def stop_after_failure(addr, info):
            handle_failure(addr, info)
            mgr._heartbeat_shutdown.set()

        mgr._handle_node_failure = stop_after_failure
        thread = mgr._start_heartbeat_checker_thread()
        try:
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            self.assertTrue(peer.heartbeat_failed)
            self.assertEqual(mgr.prefill_info_table, {})
            self.assertEqual(session.get.call_count, 4)
        finally:
            mgr._heartbeat_shutdown.set()
            thread.join(timeout=2)

    def test_stale_probe_cannot_fail_replacement_registration(self):
        old = SimpleNamespace(heartbeat_failed=False)
        new = SimpleNamespace(heartbeat_failed=False)
        mgr = self._manager(old)
        mgr.heartbeat_interval = 0.001
        mgr.max_failures = 1
        mgr.heartbeat_failures = {}
        mgr._heartbeat_shutdown = threading.Event()
        mgr.session_pool_lock = threading.Lock()

        def replace_during_probe(*args, **kwargs):
            mgr.prefill_info_table["p:8998"] = new
            mgr._heartbeat_shutdown.set()
            return SimpleNamespace(status_code=503)

        mgr.session_pool = {"p:8998": SimpleNamespace(get=replace_during_probe)}
        thread = mgr._start_heartbeat_checker_thread()
        try:
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            self.assertIs(mgr.prefill_info_table["p:8998"], new)
            self.assertFalse(new.heartbeat_failed)
            self.assertFalse(old.heartbeat_failed)
            self.assertEqual(mgr.heartbeat_failures, {})
        finally:
            mgr._heartbeat_shutdown.set()
            thread.join(timeout=2)


class TestPDHiddenOwnership(CustomTestCase):
    def setUp(self):
        path = ROOT / "python/sglang/srt/disaggregation/hidden_events.py"
        cls = load_methods(
            path,
            [
                "_assert_chunk_source_quiesced",
                "free_chunk_rows",
                "release_or_mark_done",
            ],
            {},
        )
        self.h = cls()
        self.tracker = SourceDrainTracker()
        self.h.owner = SimpleNamespace(_source_drain=self.tracker)
        self.h.release_state_indices = lambda chunk: [[1, 2]]
        self.h.free_state_indices = Mock()
        self.h.mark_request_done = Mock()
        self.chunk = SimpleNamespace(room=7, pd_hidden_start=0)
        self.tracker.publish(self.chunk, Mock(), lambda: True)
        self.tracker.begin(self.chunk)

    def test_failed_native_access_keeps_streaming_and_full_hidden_rows(self):
        with self.assertRaises(RuntimeError):
            self.tracker.run(lambda: -1, success=lambda rc: rc == 0)
        for start in (0, None):
            self.chunk.pd_hidden_start = start
            with self.assertRaisesRegex(RuntimeError, "unresolved DMA"):
                self.h.release_or_mark_done(self.chunk)
        self.h.free_state_indices.assert_not_called()
        self.h.mark_request_done.assert_not_called()

    def test_hidden_rows_released_once_on_success(self):
        self.h.free_chunk_rows(self.chunk)
        self.h.free_chunk_rows(self.chunk)
        self.h.free_state_indices.assert_called_once()

    def test_partial_hidden_release_is_never_retried(self):
        self.h.free_state_indices.side_effect = RuntimeError("partial free")
        with self.assertRaisesRegex(RuntimeError, "partial free"):
            self.h.free_chunk_rows(self.chunk)
        with self.assertRaisesRegex(RuntimeError, "quarantined"):
            self.h.free_chunk_rows(self.chunk)
        self.h.free_state_indices.assert_called_once()

    def test_decode_hidden_ack_timeout_does_not_drop_receive_owner(self):
        cls = load_methods(DECODE, ["_release_pd_hidden_rows"], {"logger": Mock()})
        q = cls()
        q.kv_manager = SimpleNamespace(
            wait_pd_hidden_ack_completions=lambda room: False
        )
        q.metadata_buffers = SimpleNamespace(pd_hidden_pool=Mock())
        req = SimpleNamespace(
            req=SimpleNamespace(rid="r", bootstrap_room=7), pd_hidden_dst_indices=[1, 2]
        )
        with self.assertRaisesRegex(RuntimeError, "ACK completion unknown"):
            q._release_pd_hidden_rows(req)
        self.assertEqual(req.pd_hidden_dst_indices, [1, 2])
        q.metadata_buffers.pd_hidden_pool.free.assert_not_called()


class TestRestoreAndOffload(CustomTestCase):
    def test_restore_failure_and_pending_are_part_of_reduced_poll(self):
        restore = SimpleNamespace(FAILED="failed", PENDING="pending", READY="ready")
        path = ROOT / "python/sglang/srt/disaggregation/decode_hicache_mixin.py"
        cls = load_methods(
            path,
            ["poll"],
            {"KVPoll": KVPoll, "HiCacheRestoreResult": restore},
            class_name="HiCacheRestoreGatedKVReceiver",
        )
        for local, state, expected in (
            (KVPoll.Success, "failed", KVPoll.Failed),
            (KVPoll.Success, "pending", KVPoll.Transferring),
            (KVPoll.Success, "ready", KVPoll.Success),
            (KVPoll.Transferring, "failed", KVPoll.Transferring),
            (KVPoll.Failed, "pending", KVPoll.Failed),
        ):
            with self.subTest(local=local, state=state):
                gate = cls()
                gate.decode_req = SimpleNamespace(
                    kv_receiver=SimpleNamespace(poll=lambda: local),
                    hicache_restore_status=state,
                )
                self.assertEqual(gate.poll(), expected)

    def test_offload_retraction_refuses_local_or_peer_pending_copy(self):
        class Tensor:
            def __init__(self, values):
                self.value = values[0]

            def item(self):
                return self.value

        torch = SimpleNamespace(
            tensor=lambda values, **kw: Tensor(values),
            int=int,
            distributed=SimpleNamespace(ReduceOp=SimpleNamespace(MAX="max")),
        )
        env = {"torch": torch, "all_reduce_with_timeout": Mock()}
        path = (
            ROOT / "python/sglang/srt/disaggregation/decode_kvcache_offload_manager.py"
        )
        cls = load_methods(path, ["drain_before_retraction"], env)
        for local, peer in ((False, False), (True, False), (False, True)):
            with self.subTest(local=local, peer=peer):
                m = cls()
                m.check_offload_progress = Mock()
                m.cache_controller = SimpleNamespace(
                    ack_write_queue=[1] if local else []
                )
                m.ongoing_offload, m.offload_inflight = {}, {}
                m.tp_world_size, m.tp_group = 2, object()

                def reduce(tensor, **kw):
                    m.check_offload_progress.assert_called_once()
                    tensor.value = tensor.value or peer

                env["all_reduce_with_timeout"].side_effect = reduce
                if local or peer:
                    with self.assertRaisesRegex(RuntimeError, "refusing to retract"):
                        m.drain_before_retraction()
                else:
                    m.drain_before_retraction()


class TestPrefillProcessIdentity(CustomTestCase):
    """An address rebound to another service must not cancel or ACK an old owner."""

    OLD = "a" * 32
    NEW = "b" * 32

    def test_process_bound_tracker_cannot_be_armed_without_writer_identities(self):
        d = manager()
        d.supports_abort_peer_identity = True
        with self.assertRaisesRegex(ValueError, "writer incarnations"):
            d.register_deferred_abort_room(7)
        self.assertNotIn(7, d._deferred_abort_ack_tracker)

    def receiver(self):
        p, d, sent, env = wire_managers()
        self.clock = [100.0]
        env["time"] = SimpleNamespace(monotonic=lambda: self.clock[0])
        cls = load_methods(
            COMMON,
            [
                "ensure_abort_notified",
                "_send_abort_notification",
                "retry_abort_notification",
            ],
            env,
            class_name="CommonKVReceiver",
        )
        r = cls()
        r.kv_mgr = d
        r.prefill_info = SimpleNamespace(heartbeat_failed=False)
        d.supports_abort_peer_identity = True
        d.local_ip, d.rank_port = "decode", 6000
        r.bootstrap_room, r.init_time = 7, 1.0
        r._transfer_generation, r._bootstrap_pair_key = 12345, "same-room-pair"
        r.abort_notified, r._abort_generation = False, None
        r._last_abort_notification_time = None
        r.bootstrap_infos = [
            dict(
                rank_ip="reused-ip",
                rank_port=17000,
                prefill_ack_rank=0,
                control_instance_id=self.OLD,
            )
        ]
        self.notifications = []

        def deliver(frames, **kwargs):
            self.notifications.append(frames)
            p._handle_abort_notification(frames)

        r._connect_to_bootstrap_server = lambda info, **kwargs: (
            SimpleNamespace(send_multipart=deliver),
            threading.Lock(),
        )
        return r, p, d, sent, env

    def test_reused_ip_and_port_cannot_cancel_replacement_service(self):
        p, d, sent, env = wire_managers()
        p.control_instance_id = self.NEW
        epoch = p._open_source_room(7, "same-room-pair")
        p.request_status[7] = env["KVPoll"].Bootstrapping
        p._abort_room_bindings[7] = (epoch, {("decode", 6000): 12345})
        # Same IP, port, room and D generation, but a different P process.
        p._handle_abort_notification(
            [
                b"ABORT",
                b"7",
                b"decode",
                b"6000",
                b"12345",
                b"same-room-pair",
                self.OLD.encode(),
            ]
        )
        self.assertEqual(p.request_status[7], env["KVPoll"].Bootstrapping)
        self.assertFalse(p._cancelled_source_pairs)
        self.assertEqual(sent, [])

    def test_new_owner_cannot_ack_old_writer_even_with_matching_generation(self):
        r, p, d, sent, env = self.receiver()
        p.control_instance_id = self.NEW
        r.ensure_abort_notified()
        generation = r._abort_generation
        for frames in (
            [b"ABORT_ACK", b"7"],
            [b"ABORT_ACK", b"7", b"0", str(generation).encode()],
            [b"ABORT_ACK", b"7", b"0", str(generation).encode(), self.NEW.encode()],
        ):
            d.handle_abort_ack_message(frames)
            self.assertFalse(d.is_abort_release_safe(7, generation, {0}))
        d.handle_abort_ack_message(
            [b"ABORT_ACK", b"7", b"0", str(generation).encode(), self.OLD.encode()]
        )
        self.assertTrue(d.is_abort_release_safe(7, generation, {0}))

    def test_deadline_stops_historical_retries_without_forgetting_kv_owner(self):
        r, p, d, sent, env = self.receiver()
        p.control_instance_id = self.NEW
        p._send_multipart_locked = lambda *args, **kwargs: None  # Lost ACK.
        r.ensure_abort_notified()
        generation = r._abort_generation
        for now in (101.0, 129.0):
            self.clock[0] = now
            r.retry_abort_notification()
        before = len(self.notifications)
        for now in (130.0, 131.0, 10000.0):
            self.clock[0] = now
            r.retry_abort_notification()
        self.assertEqual(len(self.notifications), before)
        self.assertEqual(r._abort_generation, generation)
        self.assertIn(7, d._deferred_abort_ack_tracker)
        self.assertFalse(d.is_abort_release_safe(7, generation, {0}))
        # Stopping control retries is not a terminal/free decision. A genuine
        # late receipt may still resolve a host-staged/quarantined destination.
        d.handle_abort_ack_message(
            [b"ABORT_ACK", b"7", b"0", str(generation).encode(), self.OLD.encode()]
        )
        self.assertTrue(d.is_abort_release_safe(7, generation, {0}))

    def test_failed_registration_is_not_revived_by_healthy_address_replacement(self):
        r, p, d, sent, env = self.receiver()
        p.control_instance_id = self.NEW
        r.ensure_abort_notified()
        r.prefill_info.heartbeat_failed = True
        d.prefill_info_table = {
            "reused-ip:8998": SimpleNamespace(heartbeat_failed=False)
        }
        self.clock[0] += 1
        r.retry_abort_notification()
        self.assertEqual(len(self.notifications), 2)
        self.assertEqual(self.notifications[0], self.notifications[1])
        self.assertFalse(p._cancelled_source_pairs)
        self.assertFalse(d.is_abort_release_safe(7, r._abort_generation, {0}))

    def test_failed_heartbeat_repairs_lost_ack_without_rearming_or_force_free(self):
        """An HTTP false failure used to suppress the only retry of a lost ACK."""
        r, p, d, sent, env = self.receiver()
        p.control_instance_id = self.OLD
        deliver_ack = p._send_multipart_locked
        p._send_multipart_locked = lambda *args, **kwargs: None
        r.ensure_abort_notified()
        generation = r._abort_generation
        self.assertFalse(d.is_abort_release_safe(7, generation, {0}))
        r.prefill_info.heartbeat_failed = True
        p._send_multipart_locked = deliver_ack
        self.clock[0] += 1
        r.retry_abort_notification()
        self.assertTrue(d.is_abort_release_safe(7, generation, {0}))
        self.assertEqual(r._abort_generation, generation)
        self.assertEqual(self.notifications[0], self.notifications[1])
        # Rejected P requests can arrive late after D cancelled: never reopen
        # the same pair and write into pages whose drain was acknowledged.
        self.assertIsNone(p._open_source_room(7, r._bootstrap_pair_key))

    def test_failed_legacy_peer_still_cannot_receive_cancel_at_reused_address(self):
        r, p, d, sent, env = self.receiver()
        r.ensure_abort_notified()
        d.supports_abort_peer_identity = False
        r.prefill_info.heartbeat_failed = True
        self.clock[0] += 1
        r.retry_abort_notification()
        self.assertEqual(len(self.notifications), 1)

    def test_cp8_cancellation_needs_all_writers_and_retries_only_original_identity(
        self,
    ):
        """Seven ACKs cannot release a destination; a retried eighth can."""
        r, _, d, _, env = self.receiver()
        writers = []
        r.bootstrap_infos = []
        dropped = [True]
        for rank in range(8):
            p, _, _, _ = wire_managers()
            p.control_instance_id = f"{rank + 1:032x}"
            p.attn_cp_size, p.attn_cp_rank = 8, rank
            writers.append(p)
            r.bootstrap_infos.append(
                dict(
                    rank_ip="prefill",
                    rank_port=17000 + rank,
                    prefill_ack_rank=rank,
                    control_instance_id=p.control_instance_id,
                )
            )

            def ack(endpoint, frames, *, rank=rank, **kwargs):
                if rank != 7 or not dropped[0]:
                    d.handle_abort_ack_message(frames)

            p._send_multipart_locked = ack

        def connect(info, **kwargs):
            p = writers[info["prefill_ack_rank"]]
            return SimpleNamespace(
                send_multipart=lambda frames, **kw: p._handle_abort_notification(frames)
            ), threading.Lock()

        r._connect_to_bootstrap_server = connect
        r.ensure_abort_notified()
        generation = r._abort_generation
        state = d._deferred_abort_ack_tracker[7]
        self.assertEqual(state.prefill_ranks, set(range(7)))
        self.assertFalse(d.is_abort_release_safe(7, generation, set(range(8))))
        r.prefill_info.heartbeat_failed = True
        dropped[0] = False
        self.clock[0] += 1
        r.retry_abort_notification()
        self.assertIs(d._deferred_abort_ack_tracker[7], state)
        self.assertTrue(d.is_abort_release_safe(7, generation, set(range(8))))
        for p in writers:
            self.assertIsNone(p._open_source_room(7, r._bootstrap_pair_key))

    def test_cancel_without_generation_still_targets_exact_prefill_process(self):
        p, d, sent, env = wire_managers()
        p.control_instance_id = self.OLD
        p.request_status[7] = env["KVPoll"].Bootstrapping
        notification = env["AbortNotification"](
            room=7,
            decode_ip="decode",
            decode_port=6000,
            target_instance_id=self.OLD,
        )
        frames = notification.to_zmq()
        self.assertEqual(env["AbortNotification"].from_zmq(frames), notification)
        p._handle_abort_notification(frames)
        self.assertEqual(p.request_status[7], env["KVPoll"].Failed)
        self.assertEqual(sent, [])

    def test_missing_or_malformed_target_never_downgrades_to_room_cancel(self):
        p, _, sent, env = wire_managers()
        p.control_instance_id = self.OLD
        p.request_status[7] = env["KVPoll"].Bootstrapping
        prefix = [b"ABORT", b"7", b"decode", b"6000", b"12345", b"pair"]
        for frames in (prefix, prefix + [b""], prefix + [b"not-an-incarnation"]):
            p._handle_abort_notification(frames)
        self.assertEqual(p.request_status[7], env["KVPoll"].Bootstrapping)
        self.assertEqual(sent, [])

    def test_same_process_retry_preserves_identity_generation_and_ack_progress(self):
        r, p, d, sent, env = self.receiver()
        p.control_instance_id = self.OLD
        # Unknown source pair is fenced once by the production cancellation path.
        r.ensure_abort_notified()
        self.assertTrue(d.is_abort_release_safe(7, r._abort_generation, {0}))
        generation = r._abort_generation
        self.clock[0] += 1
        r.retry_abort_notification()
        self.assertEqual(self.notifications[0], self.notifications[1])
        self.assertEqual(r._abort_generation, generation)
        self.assertTrue(d.is_abort_release_safe(7, generation, {0}))

    def test_legacy_bootstrap_is_rejected_before_destination_registration(self):
        cls = load_methods(
            COMMON,
            ["_validate_bootstrap_instances"],
            {"KVPoll": KVPoll},
            class_name="CommonKVReceiver",
        )
        r = cls()
        r.kv_mgr = d = manager()
        d.supports_abort_peer_identity = d.enable_deferred_decode_kv_release = True
        d.request_status = {}
        d.record_failure = lambda room, reason: d.request_status.update({room: reason})
        d.update_status = lambda room, status: d.request_status.update({room: status})
        r.bootstrap_room = 7
        r.bootstrap_infos = [dict(rank_ip="reused-ip", rank_port=17000)]
        r.invalidate_cached_bootstrap_infos = lambda: None
        self.assertFalse(r._validate_bootstrap_instances())
        self.assertEqual(r.conclude_state, KVPoll.Failed)
        self.assertIsNone(r.bootstrap_infos)
        self.assertEqual(d.request_status[7], KVPoll.Failed)

    def test_cached_endpoint_snapshot_cannot_be_rebound_by_replacement(self):
        _, d, _, env = wire_managers()
        cls = load_methods(
            COMMON,
            [
                "_setup_bootstrap_infos",
                "_validate_bootstrap_instances",
                "invalidate_cached_bootstrap_infos",
            ],
            env,
            class_name="CommonKVReceiver",
        )
        r = cls()
        r.kv_mgr, r.bootstrap_room, r.bootstrap_addr = d, 7, "reused-ip:8998"
        r.prefill_dp_rank = r.target_tp_rank = 0
        r.target_cp_ranks = r.target_tp_ranks = r.target_pp_ranks = [0]
        r._connection_pool_entries = {}
        d.supports_abort_peer_identity = d.enable_deferred_decode_kv_release = True
        d.connection_lock = threading.Lock()
        row = dict(
            rank_ip="reused-ip",
            rank_port=17000,
            prefill_ack_rank=0,
            control_instance_id=self.OLD,
        )
        d.connection_pool = {"reused-ip:8998_0_0_0": [row]}
        r._setup_bootstrap_infos()
        row["control_instance_id"] = self.NEW
        self.assertEqual(r.bootstrap_infos[0]["control_instance_id"], self.OLD)

    def test_python_bootstrap_preserves_process_id_across_address_reuse(self):
        env = dict(dataclasses=dataclasses, logger=Mock())
        # Stub only HTTP responses. Execute both production route handlers.
        env["web"] = SimpleNamespace(
            Response=lambda text, status, **kw: SimpleNamespace(
                status=status, text=text
            ),
            json_response=lambda payload, status: SimpleNamespace(
                status=status, payload=payload
            ),
        )
        tree = ast.parse(COMMON.read_text(encoding="utf-8"))
        classes = [
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef)
            and n.name in {"PrefillRankInfo", "PrefillServerInfo"}
        ]
        original = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "CommonKVBootstrapServer"
        )
        original.bases = []
        original.body = [
            n
            for n in original.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name in {"_handle_route_put", "_handle_route_get", "_is_ready"}
        ]
        module = ast.Module(
            body=[ast.ImportFrom("__future__", [ast.alias("annotations")], 0)]
            + classes
            + [original],
            type_ignores=[],
        )
        exec(compile(ast.fix_missing_locations(module), str(COMMON), "exec"), env)
        registry = env["CommonKVBootstrapServer"]()
        registry.lock = asyncio.Lock()
        registry._registered_count, registry.prefill_port_table = 0, {}
        for name in (
            "attn_tp_size",
            "attn_cp_size",
            "dp_size",
            "pp_size",
            "page_size",
            "kv_cache_dtype",
            "kv_cache_layout",
            "kv_layout",
            "prefill_http_port",
            "dsv41_spec_layout",
            "follow_bootstrap_room",
            "enable_dsa_cache_layer_split",
            "cp_cache_layer_split",
        ):
            setattr(registry, name, None)
        registry.decode_allocation_policy = "early"
        payload = dict(
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_cp_size=1,
            attn_cp_rank=0,
            attn_dp_size=1,
            attn_dp_rank=0,
            pp_size=1,
            pp_rank=0,
            system_dp_size=1,
            system_dp_rank=0,
            rank_ip="reused-ip",
            rank_port=17000,
            page_size=64,
            kv_cache_dtype="auto",
        )

        async def exercise():
            previous = None
            for incarnation in (self.OLD, self.NEW):
                payload["control_instance_id"] = incarnation

                async def body():
                    return payload

                self.assertEqual(
                    (
                        await registry._handle_route_put(SimpleNamespace(json=body))
                    ).status,
                    200,
                )
                req = SimpleNamespace(
                    query=dict(
                        prefill_dp_rank="0",
                        prefill_cp_rank="0",
                        target_tp_rank="0",
                        target_pp_rank="0",
                    )
                )
                reply = await registry._handle_route_get(req)
                self.assertEqual(
                    reply.payload,
                    dict(
                        rank_ip="reused-ip",
                        rank_port=17000,
                        control_instance_id=incarnation,
                    ),
                )
                if previous is not None:
                    self.assertEqual(previous["control_instance_id"], self.OLD)
                previous = reply.payload

        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
