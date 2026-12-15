"""Exercise scheduler and Mooncake production methods without GPU imports."""

import ast
import asyncio
import importlib.util
import sys
from http import HTTPStatus
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from test_external_kv_abort_drain import (
    CONN,
    PREFILL,
    ROOT,
    KVPoll,
    load_methods,
    register_cpu_ci,
)
from test_pd_failure_protocol_cpu import CustomTestCase, wire_managers

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SRT = ROOT / "python/sglang/srt"


def functions(path, env):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    exec(compile(tree, str(path), "exec"), env)
    return NS(**{node.name: env[node.name] for node in tree.body})


class TestReady(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.parallel = NS(pp_rank=0, attn_tp_rank=0, attn_cp_rank=0)
        self.memory = NS(
            hicache_write_policy="write_back", hicache_storage_backend=None
        )
        self.pd = functions(
            SRT / "disaggregation/optimistic_pd.py",
            dict(
                FAKE_BOOTSTRAP_HOST="2.2.2.2",
                get_parallel=lambda: self.parallel,
                get_memory=lambda: self.memory,
                is_aborted=lambda req: req.aborted,
            ),
        )
        self.push = Mock()
        self.manager = NS(
            attn_dp_rank=2, system_dp_size=1, system_dp_rank=0, bootstrap_port=19198
        )
        self.req = NS(
            rid="internal",
            bootstrap_room=13,
            bootstrap_host="10.0.0.2",
            bootstrap_port=None,
            disagg_kv_sender=NS(kv_mgr=self.manager),
            stream=True,
            prefill_ready_sent=False,
            pending_bootstrap=True,
            full_untruncated_fill_ids=range(10),
            extend_end=5,
            aborted=False,
            is_retracted=False,
            prefill_attempt_count=0,
            metadata_buffer_index=-1,
        )
        self.batch = NS(
            reqs=[self.req], forward_mode=NS(is_extend_without_speculative=lambda: True)
        )
        self.scheduler = NS(
            rust_server=NS(server=NS(push_prefill_ready=self.push)),
            enable_hierarchical_cache=False,
            attn_cp_cpu_group=None,
            attn_tp_cpu_group=None,
        )

    def test_direct_listener_overrides_room_hash_without_overriding_forced_lookup(self):
        sender = Mock()
        force = Mock(return_value=False)
        self.parallel.load_balance_method = "follow_bootstrap_room"
        queue = load_methods(
            PREFILL,
            ["create_sender"],
            dict(
                FAKE_BOOTSTRAP_HOST="2.2.2.2",
                TransferBackend=NS(FAKE="fake", MOONCAKE="mooncake"),
                KVClassType=NS(SENDER="sender"),
                get_kv_class=lambda *args: sender,
                envs=NS(
                    SGLANG_RUST_SERVER=NS(get=lambda: True),
                    SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK=NS(get=force),
                ),
                get_parallel=lambda: self.parallel,
                optimistic_pd=self.pd,
                NetworkAddress=lambda h, p: NS(to_host_port_str=lambda: f"{h}:{p}"),
                prepare_abort=Mock(),
                HTTPStatus=HTTPStatus,
            ),
        )()
        queue._check_if_req_exceed_kv_capacity = lambda req: False
        queue.transfer_backend = "mooncake"
        queue.bootstrap_port = 19198
        queue._process_req = Mock()
        queue.kv_manager = self.manager
        queue.scheduler = Mock()
        self.req.return_logprob = False
        self.req.bootstrap_pair_key = "a" * 32
        self.req.disagg_prefill_dp_rank = None
        self.assertNotEqual(self.req.bootstrap_room % 8, self.manager.attn_dp_rank)
        self.assertTrue(queue.create_sender(self.req, 8))
        self.assertEqual(self.req.disagg_prefill_dp_rank, 2)
        self.assertTrue(sender.call_args.kwargs["req_has_disagg_prefill_dp_rank"])
        self.req.disagg_prefill_dp_rank = 1
        self.assertFalse(queue.create_sender(self.req, 8))
        self.req.disagg_prefill_dp_rank = None
        force.return_value = True
        self.assertTrue(queue.create_sender(self.req, 8))
        self.assertFalse(sender.call_args.kwargs["req_has_disagg_prefill_dp_rank"])

    def test_start_first_chunk_end_last_chunk_and_no_duplicates(self):
        for mode in ("start", "end"):
            self.req.prefill_ready_sent = False
            self.req.extend_end = 5
            self.push.reset_mock()
            self.pd.before_forward(self.scheduler, self.batch, mode)
            self.assertEqual(self.push.call_count, int(mode == "start"))
            self.req.extend_end = 10
            self.pd.before_forward(self.scheduler, self.batch, mode)
            self.pd.before_forward(self.scheduler, self.batch, mode)
            self.push.assert_called_once_with("internal", 13, "10.0.0.2", 19198, 2)

    def test_real_owner_only_and_v2_port(self):
        for obj, key, value in [
            (self.parallel, "attn_tp_rank", 1),
            (self.parallel, "attn_cp_rank", 1),
            (self.parallel, "pp_rank", 1),
            (self.req, "aborted", True),
            (self.req, "bootstrap_host", "2.2.2.2"),
            (self.req, "stream", False),
        ]:
            with patch.object(obj, key, value):
                self.pd.before_forward(self.scheduler, self.batch, "start")
        self.push.assert_not_called()
        self.manager.system_dp_size = 8
        self.manager.system_dp_rank = 3
        self.req.bootstrap_port = 30003
        self.pd.notify_once(self.scheduler, self.req)
        self.push.assert_called_once_with("internal", 13, "10.0.0.2", 30003, 3)

    def test_capacity_consensus_and_queue_ready_for_hidden_and_cache(self):
        cfg = NS(optimistic_pd="end", optimistic_prefill_attempts=0)
        env = dict(
            optimistic_pd=self.pd,
            KVPoll=KVPoll,
            get_disagg=lambda: cfg,
            torch=NS(
                tensor=lambda data, **kw: NS(tolist=lambda: data),
                uint8=1,
                int64=2,
                distributed=NS(ReduceOp=NS(MIN=0, MAX=1)),
            ),
            all_reduce_with_timeout=Mock(),
        )
        queue = load_methods(
            PREFILL,
            ["_get_consensus_bootstrap_resource_ready", "can_prefill_before_bootstrap"],
            env,
        )()
        queue.scheduler = self.scheduler
        queue.kv_manager = NS(req_to_decode_prefix_len={})
        queue.req_to_metadata_buffer_idx_allocator = NS(available_size=lambda: 1)
        queue._requires_pd_hidden_transfer = lambda req: False

        def vote():
            return queue._get_consensus_bootstrap_resource_ready(
                [self.req], [KVPoll.Bootstrapping]
            )

        self.assertEqual(vote(), [True])
        self.assertTrue(queue.can_prefill_before_bootstrap(self.req))
        queue.req_to_metadata_buffer_idx_allocator.available_size = lambda: 0
        self.assertEqual(vote(), [False])
        self.push.assert_not_called()
        self.scheduler.enable_hierarchical_cache = True
        self.memory.hicache_storage_backend = "storage"
        self.assertEqual(vote(), [False])
        self.push.assert_called_once()
        self.scheduler.enable_hierarchical_cache = False
        self.req.prefill_ready_sent = False
        queue._requires_pd_hidden_transfer = lambda req: True
        self.assertEqual(vote(), [False])
        self.assertEqual(self.push.call_count, 2)
        cfg.optimistic_pd = None
        queue._requires_pd_hidden_transfer = lambda req: False
        self.assertEqual(vote(), [False])
        self.assertEqual(self.push.call_count, 2)

    def test_python_ipc_room_and_wakeup(self):
        cls = load_methods(
            SRT / "managers/tokenizer_manager.py", ["_handle_prefill_ready"], {}
        )
        tokenizer = cls()
        state = NS(
            obj=self.req,
            finished=False,
            abort_sent=False,
            prefill_ready=None,
            event=asyncio.Event(),
        )
        tokenizer.rid_to_state = {"internal": state}
        tokenizer._handle_prefill_ready(NS(rid="internal", bootstrap_room=99))
        self.assertFalse(state.event.is_set())
        first = NS(rid="internal", bootstrap_room=13)
        tokenizer._handle_prefill_ready(first)
        self.assertTrue(state.event.is_set())
        tokenizer._handle_prefill_ready(NS(rid="internal", bootstrap_room=13))
        self.assertIs(state.prefill_ready, first)


class TestKVDeadline(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.manager, _, _, env = wire_managers()
        self.now = 10.0
        env["time"] = NS(monotonic=lambda: self.now)
        self.manager.record_failure = Mock()
        self.manager.transfer_infos = {}
        self.manager.req_to_decode_prefix_len = {}
        self.manager.resolve_kv_replica_factor = Mock()
        self.sender = load_methods(
            CONN,
            ["arm_kv_ttl", "_poll_with_status"],
            env,
            class_name="MooncakeKVSender",
        )()
        self.sender.bootstrap_room = 7
        self.sender.kv_mgr = self.manager
        self.sender._source_generation = self.manager._open_source_room(7, "pair")
        self.sender.conclude_state = None
        self.sender.trace_ctx = Mock()
        self.sender._check_bootstrap_timeout = lambda: None
        self.info = NS(
            bootstrap_pair_key="pair",
            endpoint="d",
            dst_port=6000,
            abort_generation=11,
            required_dst_info_num=1,
            decode_prefix_len=0,
            spec_metadata=None,
        )

    def register(self):
        return self.manager._bind_abort_metadata(7, self.info, "session")

    def test_no_timer_until_completed_then_timeout_follows_normal_failure(self):
        self.now += 100
        self.sender.arm_kv_ttl(0)
        self.assertFalse(self.manager._prefill_kv_deadlines)
        self.sender.arm_kv_ttl(5000)
        self.now += 4
        self.sender.arm_kv_ttl(5000)
        self.assertEqual(
            self.sender._poll_with_status(self.manager.check_status),
            KVPoll.Bootstrapping,
        )
        self.now += 1
        self.assertEqual(
            self.sender._poll_with_status(self.manager.check_status), KVPoll.Failed
        )
        self.manager.record_failure.assert_called_once()
        self.assertFalse(self.register())
        self.assertNotIn(7, self.manager.transfer_infos)

    def test_late_registration_cannot_win_before_next_poll(self):
        self.sender.arm_kv_ttl(1)
        self.now += 1
        self.assertFalse(self.register())
        self.assertEqual(self.manager.check_status(7), KVPoll.Failed)

    def test_registered_destination_cancels_deadline(self):
        self.sender.arm_kv_ttl(1000)
        self.assertTrue(self.register())
        self.now += 5
        self.assertEqual(
            self.sender._poll_with_status(self.manager.check_status),
            KVPoll.WaitingForInput,
        )
        self.assertFalse(self.manager._prefill_kv_deadlines)

    def test_previous_owner_cannot_arm_reused_room(self):
        mgr = self.manager
        self.sender.arm_kv_ttl(1000)
        mgr._source_drain.close(7)
        self.assertTrue(mgr._source_drain.forget(7))
        mgr._retire_abort_binding(7)
        mgr._open_source_room(7, "fresh")
        self.sender.arm_kv_ttl(1000)
        self.assertFalse(mgr._prefill_kv_deadlines)


class TestListenerDirectory(CustomTestCase):
    def test_global_ranks_node_local_offsets_and_duplicate_address(self):
        spec = importlib.util.spec_from_file_location(
            "listeners", SRT / "rust_server/pd_listeners.py"
        )
        listeners = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(listeners)
        info = dict(
            dp_size=4,
            dp_rank=2,
            node_listeners=[
                dict(dp_rank=2, http_port=30000),
                dict(dp_rank=3, http_port=30001),
            ],
        )
        parallel = NS(nnodes=2, dp_size=1, attn_dp_size=4)
        rows = [
            dict(dp_rank=i, endpoint=f"http://10.0.0.{i // 2 + 1}:{30000 + i % 2}")
            for i in range(4)
        ]
        with patch.object(listeners, "_exchange", return_value=rows) as exchange:
            self.assertEqual(
                listeners.listener_directory(info, parallel, "10.0.0.2"), rows
            )
            exchange.assert_called_once_with(2, 4, rows[2])
            rows[2]["endpoint"] = rows[0]["endpoint"]
            with self.assertRaises(ValueError):
                listeners.listener_directory(info, parallel, "10.0.0.2")


class TestGatewayProbe(CustomTestCase):
    def setUp(self):
        super().setUp()
        spec = importlib.util.spec_from_file_location(
            "probe_chat", ROOT / "rust/probe_pd_chat.py"
        )
        self.chat = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(ROOT / "rust"), *sys.path]):
            spec.loader.exec_module(self.chat)
        self.body = dict(
            rid="r",
            stream=True,
            bootstrap_host="10.0.0.1",
            bootstrap_port=19098,
            bootstrap_room=1834135000467572237,
            bootstrap_pair_key="c" * 32,
            disagg_prefill_dp_rank=2,
        )
        self.ready = dict(self.body, event="READY", meta_info={"id": "r"})

    def test_decode_selected_only_after_ready_and_preserves_pair(self):
        for stream in (True, False):
            steps = []
            finish = {
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]
            }

            def p_events():
                steps.append("ready")
                yield "READY", self.ready
                yield "", finish

            def submit(stack, address, body, *args, **kwargs):
                steps.append(address)
                self.assertNotIn("routed_dp_rank", body)
                if address == "p:30002":
                    self.assertTrue(body["stream"])
                    return p_events()
                self.assertEqual(body, dict(self.body, stream=stream))
                return iter([("", finish)]) if stream else finish

            def choose():
                steps.append("choose")
                return "d:30001"

            output = []
            with patch.object(self.chat, "submit", submit):
                self.chat.run_pair(
                    "p:30002",
                    self.body,
                    choose,
                    stream=stream,
                    decouple=False,
                    timeout=2,
                    emit=output.append,
                )
            self.assertEqual(steps, ["p:30002", "ready", "choose", "d:30001"])
            self.assertEqual(output, [finish, "[DONE]"] if stream else [finish])

    def test_invalid_ready_does_not_send_decode(self):
        choose = Mock()
        frames = iter([("READY", dict(self.ready, disagg_prefill_dp_rank=1))])
        with (
            patch.object(self.chat, "submit", return_value=frames),
            patch.object(self.chat, "abort") as abort,
        ):
            with self.assertRaises(ValueError):
                self.chat.run_pair(
                    "p:30002", self.body, choose, stream=True, decouple=True, timeout=2
                )
            choose.assert_not_called()
            abort.assert_called_once_with("p:30002", "r", 2)
