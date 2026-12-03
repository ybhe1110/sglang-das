"""Production ownership/collective bodies tested without Torch or native RDMA.

These model transport outcomes, not native DMA completion. Actual wheel fault
injection is still required: a returned failure must never be treated as a fence.
"""

import ast
import dataclasses
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import unittest
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock, call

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
ENVIRON = ROOT / "python/sglang/srt/environ.py"

# Keep CustomTestCase's real setup/teardown safety without importing GPU test
# dependencies. CPU regressions run once, without the CI GPU-idle/retry policy.
CustomTestCase = extract_class(
    ROOT / "python/sglang/test/test_utils.py",
    "CustomTestCase",
    {"__init_subclass__", "setUp"},
    ["TestCase"],
    {"TestCase": unittest.TestCase, "_wait_for_gpu_idle_in_ci": lambda: None},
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
            to_tcp=lambda: f"tcp://{ip}:{port}", is_ipv6=False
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
            "_retire_abort_binding",
            "_handle_abort_notification",
            "_handle_deferred_abort_notification",
            "_cancel_paired_source",
            "_handle_legacy_abort_notification",
        },
        ["CommonKVManager"],
        env,
    )

    def init(m):
        m.__dict__.update(manager().__dict__)
        del m._send_abort_ack  # Exercise actual dynamic dispatch, not a mock.
        m.enable_deferred_decode_kv_release = True
        m.request_status = {}
        m.attn_tp_rank = m.pp_rank = m.attn_cp_rank = 0
        m.pp_size = m.attn_cp_size = 1
        return m

    p, d = init(cls()), init(base())
    p._source_drain = SourceDrainTracker()
    p._abort_room_bindings = {}
    p._source_room_pair_keys = {}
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
        for generation in (None, 111):
            p._handle_abort_notification(
                env["AbortNotification"](7, "decode", 6000, generation).to_zmq()
            )
        self.assertEqual(sent, [])
        self.assertEqual(p.request_status[7], env["KVPoll"].Bootstrapping)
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


def queue(env, mgr, rid="r", ready=False):
    cls = load_methods(
        DECODE,
        [
            "abort_matching",
            "_defer_release",
            "_reduce_deferred_flags",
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
    q.tree_cache = object()
    q._release_pd_hidden_rows = Mock()
    q.req_to_metadata_buffer_idx_allocator = Mock()
    q.metadata_buffers = SimpleNamespace(bootstrap_room={3: 7})
    q._observe_deferred_kv_release = Mock()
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
        self.env["torch"].uint8 = object()
        self.env.update(
            time=SimpleNamespace(monotonic=lambda: 100.0),
            release_kv_cache=Mock(),
            logger=Mock(),
        )
        self.env["all_reduce_with_timeout"] = lambda *a, **kw: None

    def test_timeout_preserves_all_destination_owners(self):
        q, dr = queue(self.env, manager())
        q._deferred_releases[0] = (dr, 50.0, 99.0, 3, frozenset({0}))
        q.resolve_deferred_releases()
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_not_called()
        q._release_pd_hidden_rows.assert_not_called()
        q.req_to_metadata_buffer_idx_allocator.free.assert_not_called()
        dr.kv_receiver.clear.assert_not_called()
        with self.assertRaises(RuntimeError):
            q.release_memory_occupation()
        q._observe_deferred_kv_release.assert_called_once_with(50.0, "timeout")
        mgr = dr.kv_receiver.kv_mgr
        mgr.note_abort_ack(7, 0, mgr._deferred_abort_ack_tracker[7].generation)
        q.resolve_deferred_releases()
        q.resolve_deferred_releases()
        self.assertFalse(q.has_pending_deferred_releases())
        self.env["release_kv_cache"].assert_called_once()

    def test_complete_acks_release_all_owners_once(self):
        q, dr = queue(self.env, manager(), ready=True)
        receiver = dr.kv_receiver
        q.resolve_deferred_releases()
        q.resolve_deferred_releases()
        self.env["release_kv_cache"].assert_called_once_with(
            dr.req, q.tree_cache, is_insert=False
        )
        q._release_pd_hidden_rows.assert_called_once_with(dr)
        q.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(3)
        receiver.clear.assert_called_once_with()
        self.assertFalse(q.has_pending_deferred_releases())

    def test_overdue_hold_does_not_block_other_rooms(self):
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
        q.resolve_deferred_releases()
        self.assertEqual(q.metadata_buffers.bootstrap_room, {3: 7, 4: 0})
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_called_once_with(
            ready.req, q.tree_cache, is_insert=False
        )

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


def metrics_collector():
    """The production outcome validator with Prometheus objects stubbed."""
    cls = load_methods(
        METRICS,
        ["observe_decode_deferred_kv_release"],
        {},
        class_name="SchedulerMetricsCollector",
    )
    m = cls()
    m.labels = {"tp_rank": "0"}
    m._log_histogram = Mock()
    m.decode_deferred_kv_release_seconds = object()
    m.decode_deferred_kv_release_total = Mock()
    return m


def reclaim_settings():
    """Run the real queue initializer with stdlib-only environment fields."""
    spec = importlib.util.spec_from_file_location("reclaim_environ", ENVIRON)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = load_methods(
        DECODE,
        ["__init__"],
        {"envs": module.envs},
        class_name="DecodeTransferQueue",
    )
    return module.envs, cls


def configured_queue(cls):
    return cls(
        gloo_group=object(),
        req_to_metadata_buffer_idx_allocator=Mock(),
        tp_rank=0,
        metadata_buffers=SimpleNamespace(),
        scheduler=SimpleNamespace(spec_algorithm=None),
        tree_cache=object(),
    )


class TestDecodeReclaimEnvAliases(CustomTestCase):
    def test_deployment_timeout_name_and_legacy_alias_reach_queue(self):
        """An explicit cap enables force reclaim; absent caps stay disabled."""
        canonical = "SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_FORCE_TIMEOUT"
        legacy = "SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_FORCE_RELEASE_TIMEOUT"
        script = (
            "import json,sys;"
            f"sys.path.insert(0, {str(pathlib.Path(__file__).parent)!r});"
            "from test_pd_failure_protocol_cpu import reclaim_settings,configured_queue;"
            "envs,cls=reclaim_settings();q=configured_queue(cls);"
            "print(json.dumps(q.deferred_kv_force_release_timeout))"
        )
        for values, expected in [
            ({}, 0.0),
            ({canonical: "300"}, 300.0),
            ({legacy: "300"}, 300.0),
            ({canonical: "300", legacy: "30"}, 300.0),
        ]:
            with self.subTest(values=values):
                # Legacy aliases have no descriptor. Seed an isolated process
                # environment to exercise the external configuration boundary.
                child_env = os.environ.copy()
                child_env.pop(canonical, None)
                child_env.pop(legacy, None)
                child_env.update(values)
                result = subprocess.run(
                    [sys.executable, "-W", "always::DeprecationWarning", "-c", script],
                    env=child_env,
                    check=True,
                    text=True,
                    capture_output=True,
                    timeout=10,
                )
                self.assertEqual(json.loads(result.stdout), expected)
                if legacy in values and canonical not in values:
                    self.assertIn("deprecated", result.stderr)


class TestDecodeInPlaceReclaim(CustomTestCase):
    """Opt-in reclaim of expired holds keeps Decode serving after a P fault."""

    def setUp(self):
        self.env = load_collective_helpers()
        self.env["torch"].uint8 = object()
        self.clock = [100.0]
        self.env.update(
            time=SimpleNamespace(monotonic=lambda: self.clock[0]),
            release_kv_cache=Mock(),
            logger=Mock(),
        )
        self.env["all_reduce_with_timeout"] = lambda *a, **kw: None

    def held(self, failed=False, cap=120.0, enabled=True, entry=(50.0, 80.0)):
        # Default: queued at t=50, drain deadline t=80, now t=100.
        q, dr = queue(self.env, manager())
        q.release_kv_on_prefill_failure = enabled
        q.deferred_kv_force_release_timeout = cap
        dr.kv_receiver.prefill_info = SimpleNamespace(heartbeat_failed=failed)
        q._deferred_releases[0] = (dr, *entry, 3, frozenset({0}))
        return q, dr

    def assert_reclaimed(self, q, dr, mgr, outcome):
        self.assertFalse(q.has_pending_deferred_releases())
        self.env["release_kv_cache"].assert_called_once_with(
            dr.req, q.tree_cache, is_insert=False
        )
        q._release_pd_hidden_rows.assert_called_once_with(dr)
        q.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(3)
        self.assertEqual(q.metadata_buffers.bootstrap_room[3], 0)
        self.assertNotIn(7, mgr._deferred_abort_ack_tracker)
        self.assertEqual(q._observe_deferred_kv_release.call_args.args[1], outcome)

    def test_default_keeps_expired_hold_even_after_peer_failure(self):
        q, dr = self.held(failed=True, enabled=False, cap=0.0)
        q.resolve_deferred_releases()
        self.clock[0] = 10000.0
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_not_called()
        self.assertEqual(dr.kv_receiver.retry_abort_notification.call_count, 2)

    def test_force_cap_does_not_expire_normal_queued_transfer(self):
        """A transfer awaiting queued prefill is not a failed deferred hold."""
        q, dr = self.held(cap=30.0)
        q._deferred_releases.clear()
        q.queue = [dr]
        self.clock[0] = 10000.0
        q.resolve_deferred_releases()
        self.assertEqual(q.queue, [dr])
        self.assertIsNotNone(dr.kv_receiver)
        self.assertEqual(q.metadata_buffers.bootstrap_room[3], 7)
        self.env["release_kv_cache"].assert_not_called()
        q.req_to_metadata_buffer_idx_allocator.free.assert_not_called()

    def test_force_only_reclaim_does_not_consult_heartbeat(self):
        """A force-only hold must release without consulting peer liveness."""
        envs, cls = reclaim_settings()
        with (
            envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE.override(True),
            envs.SGLANG_DISAGGREGATION_RELEASE_KV_ON_PREFILL_FAILURE.override(False),
            envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_FORCE_TIMEOUT.override(
                300
            ),
        ):
            config = configured_queue(cls)
        q, dr = self.held(
            failed=True,
            enabled=config.release_kv_on_prefill_failure,
            cap=config.deferred_kv_force_release_timeout,
        )

        class UnavailableHeartbeat:
            @property
            def heartbeat_failed(self):
                raise AssertionError("force-only reclaim consulted heartbeat")

        dr.kv_receiver.prefill_info = UnavailableHeartbeat()
        mgr = dr.kv_receiver.kv_mgr
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_not_called()
        self.clock[0] = 350.0  # The hold began at t=50.
        q.resolve_deferred_releases()
        self.assert_reclaimed(q, dr, mgr, "forced")

    def test_deployment_cap_controls_reclaim_deadline(self):
        """The supplied 300s cap must hold at 299s and reclaim at 300s."""
        envs, cls = reclaim_settings()
        with (
            envs.SGLANG_DISAGGREGATION_RELEASE_KV_ON_PREFILL_FAILURE.override(False),
            envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_FORCE_TIMEOUT.override(
                300
            ),
        ):
            config = configured_queue(cls)
        q, dr = self.held(
            failed=True,  # Ignored when only the force-release cap is enabled.
            enabled=config.release_kv_on_prefill_failure,
            cap=config.deferred_kv_force_release_timeout,
        )
        mgr = dr.kv_receiver.kv_mgr
        self.clock[0] = 349.0  # The hold began at t=50.
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_not_called()
        self.clock[0] = 350.0
        q.resolve_deferred_releases()
        self.assert_reclaimed(q, dr, mgr, "forced")

    def test_failed_peer_is_reclaimed_after_drain_deadline(self):
        q, dr = self.held(failed=True, cap=0.0)
        mgr = dr.kv_receiver.kv_mgr
        q.resolve_deferred_releases()
        self.assert_reclaimed(q, dr, mgr, "peer_failed")
        q._observe_deferred_kv_release.assert_has_calls(
            [call(50.0, "timeout"), call(50.0, "peer_failed")]
        )

    def test_failed_peer_still_waits_for_drain_deadline(self):
        q, dr = self.held(failed=True, entry=(90.0, 110.0))
        mgr = dr.kv_receiver.kv_mgr
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_not_called()
        self.clock[0] = 111.0
        q.resolve_deferred_releases()
        self.assert_reclaimed(q, dr, mgr, "peer_failed")

    def test_live_peer_is_held_until_force_release_cap(self):
        q, dr = self.held(failed=False, cap=120.0)
        mgr = dr.kv_receiver.kv_mgr
        q.resolve_deferred_releases()
        self.clock[0] = 169.0
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_not_called()
        self.clock[0] = 170.0
        q.resolve_deferred_releases()
        self.assert_reclaimed(q, dr, mgr, "forced")
        q._observe_deferred_kv_release.assert_has_calls(
            [call(50.0, "timeout"), call(120.0, "forced")]
        )

    def test_zero_cap_keeps_live_peer_held_without_stopping(self):
        q, dr = self.held(failed=False, cap=0.0)
        q.resolve_deferred_releases()
        self.clock[0] = 10000.0
        q.resolve_deferred_releases()
        self.assertEqual(q.num_pending_deferred_releases(), 1)
        self.env["release_kv_cache"].assert_not_called()

    def test_complete_ack_wins_over_reclaim(self):
        q, dr = queue(self.env, manager(), ready=True)
        q.release_kv_on_prefill_failure = True
        q.deferred_kv_force_release_timeout = 1.0
        dr.kv_receiver.prefill_info = SimpleNamespace(heartbeat_failed=True)
        q._deferred_releases[0] = (dr, 50.0, 80.0, 3, frozenset({0}))
        mgr = dr.kv_receiver.kv_mgr
        q.resolve_deferred_releases()
        self.assert_reclaimed(q, dr, mgr, "drained")
        q._observe_deferred_kv_release.assert_called_once_with(50.0, "drained")

    def test_reclaim_outcomes_pass_the_real_metric_validator(self):
        for failed, outcome in ((True, "peer_failed"), (False, "forced")):
            with self.subTest(outcome=outcome):
                self.env["release_kv_cache"].reset_mock()
                q, dr = self.held(failed=failed, cap=10.0)
                collector = metrics_collector()
                q._observe_deferred_kv_release = (
                    lambda duration, out: collector.observe_decode_deferred_kv_release(
                        duration_seconds=duration, outcome=out
                    )
                )
                q.resolve_deferred_releases()
                self.assertFalse(q.has_pending_deferred_releases())
                labels = [
                    c.kwargs["outcome"]
                    for c in collector.decode_deferred_kv_release_total.labels.call_args_list
                ]
                self.assertEqual(labels, ["timeout", outcome])
        with self.assertRaises(ValueError):
            metrics_collector().observe_decode_deferred_kv_release(1.0, "bogus")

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

    def test_one_rank_peer_failure_waits_for_all_ranks(self):
        a, dr_a = self.held(failed=True, cap=0.0)
        b, dr_b = self.held(failed=False, cap=0.0)
        _, errors = self._run_pair([a, b])
        self.assertEqual(errors, [])
        self.env["release_kv_cache"].assert_not_called()
        self.assertEqual(
            [a.num_pending_deferred_releases(), b.num_pending_deferred_releases()],
            [1, 1],
        )
        dr_b.kv_receiver.prefill_info.heartbeat_failed = True
        _, errors = self._run_pair([a, b])
        self.assertEqual(errors, [])
        self.assertEqual(self.env["release_kv_cache"].call_count, 2)
        self.assertFalse(a.has_pending_deferred_releases())
        self.assertFalse(b.has_pending_deferred_releases())

    def test_force_only_waits_for_every_rank_to_reach_300_seconds(self):
        a, _ = self.held(failed=True, enabled=False, cap=300.0)
        b, _ = self.held(failed=True, enabled=False, cap=300.0, entry=(51.0, 81.0))
        self.clock[0] = 350.0
        _, errors = self._run_pair([a, b])
        self.assertEqual(errors, [])
        self.assertEqual(
            [a.num_pending_deferred_releases(), b.num_pending_deferred_releases()],
            [1, 1],
        )
        self.env["release_kv_cache"].assert_not_called()
        self.clock[0] = 351.0
        _, errors = self._run_pair([a, b])
        self.assertEqual(errors, [])
        self.assertEqual(self.env["release_kv_cache"].call_count, 2)
        for q in (a, b):
            self.assertFalse(q.has_pending_deferred_releases())
            self.assertEqual(q._observe_deferred_kv_release.call_args.args[1], "forced")

    def test_mixed_votes_reclaim_together_as_forced(self):
        # One rank saw the peer fail, the other only reached the cap: MIN = 1.
        a, _ = self.held(failed=True, cap=10.0)
        b, _ = self.held(failed=False, cap=10.0)
        _, errors = self._run_pair([a, b])
        self.assertEqual(errors, [])
        self.assertEqual(self.env["release_kv_cache"].call_count, 2)
        for q in (a, b):
            self.assertEqual(q._observe_deferred_kv_release.call_args.args[1], "forced")

    def test_option_mismatch_fails_preflight_on_both_ranks_without_freeing(self):
        a, _ = self.held(failed=True, enabled=True, cap=0.0)
        b, _ = self.held(failed=True, enabled=False, cap=0.0)
        _, errors = self._run_pair([a, b])
        self.assertEqual(len(errors), 2)
        self.assertTrue(
            all(
                isinstance(e, self.env["DisaggregationCollectiveError"]) for e in errors
            )
        )
        self.env["release_kv_cache"].assert_not_called()


class TestPrefillHeartbeatRegistration(CustomTestCase):
    def _manager(self, peer):
        cls = load_methods(
            COMMON,
            ["_handle_node_failure", "_run_one_heartbeat_pass"],
            {
                "logger": Mock(),
                "KVPoll": KVPoll,
                "PrefillServerInfo": SimpleNamespace,
                "CommonKVReceiver": SimpleNamespace(disconnect_endpoint=Mock()),
            },
            class_name="CommonKVManager",
        )
        mgr = cls()
        mgr.connection_lock = threading.Lock()
        mgr.session_pool_lock = threading.Lock()
        mgr.connection_pool = {}
        mgr.session_pool = {}
        mgr.prefill_info_table = {"p:8998": peer}
        mgr.addr_to_rooms_tracker = {}
        mgr.request_status = {}
        mgr.heartbeat_failures = {}
        mgr.max_failures = 2
        return mgr

    def test_failure_marks_only_original_registration(self):
        old = SimpleNamespace(heartbeat_failed=False)
        mgr = self._manager(old)
        self.assertTrue(mgr._handle_node_failure("p:8998", old))
        self.assertTrue(old.heartbeat_failed)
        self.assertEqual(mgr.prefill_info_table, {})
        new = SimpleNamespace(heartbeat_failed=False)
        mgr.prefill_info_table["p:8998"] = new
        self.assertFalse(mgr._handle_node_failure("p:8998", old))
        self.assertFalse(new.heartbeat_failed)
        self.assertIs(mgr.prefill_info_table["p:8998"], new)

    def test_heartbeat_requires_consecutive_failures_then_resets_count(self):
        peer = SimpleNamespace(heartbeat_failed=False)
        mgr = self._manager(peer)
        results = iter([False, True, False, False])

        def probe(addr):
            if next(results):
                mgr.heartbeat_failures[addr] = 0
            else:
                mgr.heartbeat_failures[addr] = mgr.heartbeat_failures.get(addr, 0) + 1

        mgr._probe_bootstrap_addr = probe
        for _ in range(3):
            mgr._run_one_heartbeat_pass()
        self.assertFalse(peer.heartbeat_failed)
        mgr._run_one_heartbeat_pass()
        self.assertTrue(peer.heartbeat_failed)
        self.assertEqual(mgr.prefill_info_table, {})
        self.assertNotIn("p:8998", mgr.heartbeat_failures)

    def test_stale_probe_cannot_fail_replacement_registration(self):
        old = SimpleNamespace(heartbeat_failed=False)
        new = SimpleNamespace(heartbeat_failed=False)
        mgr = self._manager(old)
        mgr.max_failures = 1

        def probe(addr):
            mgr.prefill_info_table[addr] = new
            mgr.heartbeat_failures[addr] = 1

        mgr._probe_bootstrap_addr = probe
        mgr._run_one_heartbeat_pass()
        self.assertIs(mgr.prefill_info_table["p:8998"], new)
        self.assertFalse(new.heartbeat_failed)
        self.assertFalse(old.heartbeat_failed)

    def test_route_payload_does_not_carry_the_decode_local_latch(self):
        import dataclasses as dc

        tree = ast.parse(COMMON.read_text(encoding="utf-8"))
        node = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "PrefillServerInfo"
        )
        env = {
            "dataclasses": dc,
            "Optional": __import__("typing").Optional,
            "List": list,
        }
        module = ast.Module(
            body=[ast.ImportFrom("__future__", [ast.alias("annotations")], 0), node],
            type_ignores=[],
        )
        exec(compile(ast.fix_missing_locations(module), str(COMMON), "exec"), env)
        info = env["PrefillServerInfo"](
            attn_tp_size=1,
            attn_cp_size=1,
            dp_size=1,
            pp_size=1,
            page_size=64,
            kv_cache_dtype=None,
            follow_bootstrap_room=True,
        )
        info.heartbeat_failed = True
        payload = dc.asdict(info)
        self.assertNotIn("heartbeat_failed", payload)
        self.assertFalse(env["PrefillServerInfo"](**payload).heartbeat_failed)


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


if __name__ == "__main__":
    unittest.main()
