"""Exercise scheduler and Mooncake production methods without GPU imports."""

import ast
import asyncio
import importlib.util
import sys
import threading
import zlib
from array import array
from concurrent.futures import ThreadPoolExecutor
from copy import copy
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
                logger=Mock(),
                get_parallel=lambda: self.parallel,
                get_memory=lambda: self.memory,
                is_aborted=lambda req: req.aborted,
            ),
        )
        self.push = Mock(return_value=True)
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
            prefill_ready_failed=False,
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
        cfg = NS(optimistic_pd="start", rust_routing_config=None)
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
                get_disagg=lambda: cfg,
                get_serving=lambda: cfg,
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

        # DEFAULT without a source rank must keep the sender's room-hash check.
        cfg.optimistic_pd = None
        force.return_value = False
        self.assertTrue(queue.create_sender(self.req, 8))
        self.assertIsNone(self.req.disagg_prefill_dp_rank)
        self.assertFalse(sender.call_args.kwargs["req_has_disagg_prefill_dp_rank"])
        self.req.disagg_prefill_dp_rank = 2
        self.assertTrue(queue.create_sender(self.req, 8))
        self.assertTrue(sender.call_args.kwargs["req_has_disagg_prefill_dp_rank"])

        # Direct V2 requires a P rank at D even without optimistic admission.
        cfg.rust_routing_config = "v2"
        self.req.disagg_prefill_dp_rank = None
        self.assertTrue(queue.create_sender(self.req, 8))
        self.assertEqual(self.req.disagg_prefill_dp_rank, 2)

    def test_rejected_ready_fails_sender_once_without_local_queue_removal(self):
        self.push.return_value = False
        sender = self.req.disagg_kv_sender
        sender.abort = Mock()
        for _ in range(2):
            self.pd.before_forward(self.scheduler, self.batch, "start")
        self.push.assert_called_once()
        sender.abort.assert_called_once()
        self.assertFalse(self.req.prefill_ready_sent)
        self.assertTrue(self.req.prefill_ready_failed)
        self.assertTrue(self.req.pending_bootstrap)
        self.assertEqual(self.batch.reqs, [self.req])

    def test_ready_transport_exception_keeps_source_for_ordered_abort(self):
        self.push.side_effect = RuntimeError("listener stopped")
        self.req.disagg_kv_sender.abort = Mock(
            side_effect=[RuntimeError("sender busy"), None]
        )
        self.pd.before_forward(self.scheduler, self.batch, "start")
        self.assertTrue(self.req.prefill_ready_failed)
        self.assertTrue(self.req.skip_radix_cache_insert)
        self.assertFalse(getattr(self.req, "external_kv_sender_abort_requested", False))
        self.assertEqual(self.batch.reqs, [self.req])
        self.pd.notify_once(self.scheduler, self.req)
        self.assertTrue(self.req.external_kv_sender_abort_requested)
        self.push.assert_called_once()

    def _cp8_env(self):
        # Exercise the production RID preflight and MIN vote on eight replicas.
        pending = []
        lock = threading.Lock()

        class Tensor(list):
            def tolist(self):
                return list(self)

        def reduce():
            result = list(map(min, zip(*pending, strict=True)))
            for tensor in pending:
                tensor[:] = result
            pending.clear()

        barrier = threading.Barrier(8, action=reduce)

        def join(tensor, *, group, op):
            if group == "cp":
                with lock:
                    pending.append(tensor)
                barrier.wait(timeout=10)

        env = dict(
            zlib=zlib,
            logger=Mock(),
            DisaggregationCollectiveError=RuntimeError,
            torch=NS(tensor=lambda values, **kw: Tensor(values), int64=int, uint8=int),
            dist=NS(
                get_world_size=lambda g: 8 if g == "cp" else 1, ReduceOp=NS(MIN=min)
            ),
            all_reduce_with_timeout=join,
        )
        path = SRT / "disaggregation/utils.py"
        nodes = [
            n
            for n in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(n, ast.FunctionDef)
            and n.name
            in {
                "_all_reduce_flags_preflight",
                "_all_reduce_polls",
                "all_reduce_min_flags",
            }
        ]
        module = ast.Module(
            body=[ast.ImportFrom("__future__", [ast.alias("annotations")], 0), *nodes],
            type_ignores=[],
        )
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), env)
        return env

    def test_cp8_ready_rejection_fences_only_the_rejected_prefix(self):
        # In start mode the next chunk can checkpoint before result processing.
        env = self._cp8_env()
        self.push.side_effect = lambda rid, *args: rid == "live"

        def run(rank):
            parallel = NS(pp_rank=0, attn_tp_rank=0, attn_cp_rank=rank)
            pd = functions(
                SRT / "disaggregation/optimistic_pd.py",
                dict(
                    env,
                    FAKE_BOOTSTRAP_HOST="2.2.2.2",
                    get_parallel=lambda: parallel,
                    is_aborted=lambda req: False,
                ),
            )
            scheduler = NS(
                rust_server=self.scheduler.rust_server if rank == 0 else None,
                attn_cp_cpu_group="cp",
                attn_tp_cpu_group="tp",
            )
            batch = copy(self.batch)
            batch.reqs = []
            for index, rid in enumerate(("rejected", "live")):
                req = copy(self.req)
                req.rid = rid
                req.bootstrap_room += index
                req.extend_end = len(req.full_untruncated_fill_ids)
                req.disagg_kv_sender = NS(kv_mgr=self.manager, abort=Mock())
                req.allow_radix_cache_insert_once = True
                req.skip_radix_cache_insert = False
                batch.reqs.append(req)
            pd.before_forward(scheduler, batch, "start")
            pd.before_forward(scheduler, batch, "start")
            return batch.reqs

        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(run, range(8)))
        self.assertEqual(self.push.call_count, 2)
        self.assertEqual(sum(req.prefill_ready_failed for req, _ in results), 8)
        for failed, live in results:
            self.assertTrue(failed.skip_radix_cache_insert)
            self.assertFalse(failed.allow_radix_cache_insert_once)
            self.assertTrue(failed.pending_bootstrap)
            failed.disagg_kv_sender.abort.assert_called_once()
            self.assertFalse(live.prefill_ready_failed)
            self.assertFalse(live.skip_radix_cache_insert)
            live.disagg_kv_sender.abort.assert_not_called()

    def test_cp8_confirmed_ready_skips_later_chunk_collectives(self):
        env = self._cp8_env()
        orig_join = env["all_reduce_with_timeout"]
        reduce_calls = []

        def counting_join(tensor, *, group, op):
            if group == "cp":
                reduce_calls.append(len(tensor))
            return orig_join(tensor, group=group, op=op)

        env["all_reduce_with_timeout"] = counting_join
        self.push.return_value = True

        def run(rank):
            parallel = NS(pp_rank=0, attn_tp_rank=0, attn_cp_rank=rank)
            pd = functions(
                SRT / "disaggregation/optimistic_pd.py",
                dict(
                    env,
                    FAKE_BOOTSTRAP_HOST="2.2.2.2",
                    get_parallel=lambda: parallel,
                    is_aborted=lambda req: False,
                ),
            )
            scheduler = NS(
                rust_server=self.scheduler.rust_server if rank == 0 else None,
                attn_cp_cpu_group="cp",
                attn_tp_cpu_group="tp",
            )
            batch = copy(self.batch)
            req = copy(self.req)
            req.rid = "chunked-live"
            req.disagg_kv_sender = NS(kv_mgr=self.manager, abort=Mock())
            batch.reqs = [req]
            for _ in range(4):
                pd.before_forward(scheduler, batch, "start")
            return req

        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(run, range(8)))
        self.push.assert_called_once()
        # Only chunk 0 participates in the CP8 collective (preflight + flags = 2 calls/rank = 16);
        # chunks 1..3 run zero collectives once confirmed.
        self.assertEqual(len(reduce_calls), 16)
        self.assertTrue(all(getattr(r, "prefill_ready_synced", False) for r in results))

    def test_cp8_owner_failure_cannot_publish_on_seven_healthy_senders(self):
        # CommonKVSender.abort() sets only the owner's conclude_state. The
        # pre-fix result loop let the other seven ranks reach checkpoint.
        env = self._cp8_env()
        env.update(
            KVPoll=KVPoll,
            is_aborted=lambda req: False,
            is_external_kv_load_failure=lambda req: False,
            should_force_retry=lambda req: False,
            get_disagg=lambda: NS(
                disaggregation_decode_allocation_policy="prefill_complete"
            ),
        )
        methods = load_methods(
            PREFILL,
            ["process_batch_result_disagg_prefill", "is_pd_hidden_transfer_failed"],
            env,
        )
        env["is_pd_hidden_transfer_failed"] = methods.is_pd_hidden_transfer_failed
        sender_cls = load_methods(
            SRT / "disaggregation/common/conn.py",
            ["abort"],
            env,
            class_name="CommonKVSender",
        )
        self.push.side_effect = lambda rid, *args: rid != "closed"

        def run(rank):
            pd = functions(
                SRT / "disaggregation/optimistic_pd.py",
                dict(
                    env,
                    FAKE_BOOTSTRAP_HOST="2.2.2.2",
                    get_parallel=lambda: NS(
                        pp_rank=0, attn_tp_rank=0, attn_cp_rank=rank
                    ),
                ),
            )
            scheduler = methods()
            scheduler.rust_server = self.scheduler.rust_server if rank == 0 else None
            scheduler.optimistic_pd = "end"
            scheduler.attn_cp_cpu_group = "cp"
            scheduler.attn_tp_cpu_group = "tp"
            scheduler.spec_algorithm = NS(is_eagle=lambda: False)
            scheduler.batch_result_processor = Mock()
            scheduler.disagg_prefill_inflight_queue = []
            scheduler.metrics_reporter = Mock()
            scheduler.maybe_send_health_check_signal = Mock()
            scheduler.handle_bootstrap_failure = Mock()
            scheduler._write_pd_hidden_rows_for_batch = Mock()
            scheduler.checkpoint_disagg_prefill = Mock()
            reqs = []
            for rid in ("closed", "late_failure", "live"):
                req = copy(self.req)
                req.rid = rid
                req.extend_end = len(req.full_untruncated_fill_ids)
                req.bootstrap_room += len(reqs)
                sender = req.disagg_kv_sender = sender_cls()
                sender.bootstrap_room = req.bootstrap_room
                sender.kv_mgr = NS(
                    **vars(self.manager),
                    deferred_bootstrap=None,
                    record_failure=Mock(),
                    update_status=Mock(),
                )
                sender.conclude_state = None
                sender.mark_prefill_complete = Mock()
                req.inflight_middle_chunks = 0
                req.time_stats = Mock()
                req.external_kv_abort_requested = req.external_kv_cleanup_done = False
                req.discard_output_reason = req.grammar = None
                req.return_logprob = req.return_sampling_mask = False
                req.output_ids = []
                reqs.append(req)
            batch = NS(
                reqs=reqs,
                spec_info=None,
                prefill_stats=None,
                dp_cooperation_info=None,
                forward_mode=self.batch.forward_mode,
            )
            pd.before_forward(scheduler, batch, "end")
            if rank == 6:
                reqs[1].disagg_kv_sender.conclude_state = KVPoll.Failed
            result = NS(
                copy_done=None,
                auxiliary_host_output=None,
                routed_experts_output=None,
                indexer_topk_output=None,
                next_draft_input=None,
                logits_output=None,
                next_token_ids=NS(tolist=lambda: [1, 2, 3]),
                extend_input_len_per_req=None,
                extend_logprob_start_len_per_req=None,
                can_run_cuda_graph=False,
            )
            scheduler.process_batch_result_disagg_prefill(batch, result)
            return [
                c.args[0].rid
                for c in scheduler.checkpoint_disagg_prefill.call_args_list
            ]

        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(list(pool.map(run, range(8))), [["live"]] * 8)
        self.assertEqual(self.push.call_count, 3)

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

    def test_ready_is_not_the_final_ack_and_metrics_are_optional(self):
        env = dict(
            KVPoll=KVPoll,
            get_disagg=lambda: NS(
                optimistic_pd="end", disaggregation_decode_allocation_policy="early"
            ),
            optimistic_pd=self.pd,
            all_reduce_min_flags=lambda flags, *args, **kw: flags,
            maybe_release_pd_hidden_rows_on_hidden_done=Mock(),
            maybe_release_metadata_buffer=Mock(),
            release_kv_cache=Mock(),
            CacheRequestOutcome=NS(SUCCESS="success"),
            FINISH_ABORT=RuntimeError,
            FINISH_LENGTH=NS,
            FAKE_BOOTSTRAP_HOST="2.2.2.2",
        )
        s = load_methods(
            PREFILL,
            ["process_disagg_prefill_inflight_queue", "handle_pending_bootstrap"],
            env,
        )()
        s.process_external_kv_cleanup_quarantine = Mock()
        s.sync_external_kv_cleanup_watchdog = Mock()
        s._external_kv_cleanup_watchdog = NS(blocked=False)
        s._external_kv_abort_rids = set()
        s.attn_tp_cpu_group = s.attn_cp_cpu_group = None
        s.output_streamer = Mock()
        s.tree_cache = Mock()
        s.req_to_metadata_buffer_idx_allocator = Mock()
        s._yield_parked_prefill = Mock()
        s.send_kv_chunk = Mock()
        s.checkpoint_disagg_prefill = Mock()
        s._poll_inflight_transfers = Mock(
            side_effect=[
                [KVPoll.Bootstrapping],
                [KVPoll.WaitingForInput],
                [KVPoll.Success],
            ]
        )
        env["should_force_retry"] = lambda req: False

        def finalize(req):
            req.pending_bootstrap = False
            return True

        s.disagg_prefill_bootstrap_queue = NS(finalize_bootstrap=finalize)
        req = self.req
        req.external_kv_abort_requested = req.external_kv_response_sent = False
        req.external_kv_metadata_released = req.return_logprob = False
        req.return_routed_experts = False
        req.finished_reason = None
        req.time_stats = Mock()
        req.time_stats.compute_and_observe_kv_transfer_metrics.return_value = None
        req.cache_request_handle = object()
        req.disagg_kv_sender = Mock(kv_mgr=self.manager)
        s.disagg_prefill_inflight_queue = [req]
        self.pd.notify_once(self.scheduler, req)
        self.assertTrue(req.prefill_ready_sent)
        self.assertEqual(s.process_disagg_prefill_inflight_queue(), [])
        s.send_kv_chunk.assert_not_called()
        self.assertEqual(s.process_disagg_prefill_inflight_queue(), [])
        s.send_kv_chunk.assert_called_once_with(req, last_chunk=True)
        s.output_streamer.stream_output.assert_not_called()
        self.assertEqual(s.process_disagg_prefill_inflight_queue(), [req])
        s.output_streamer.stream_output.assert_called_once_with([req], False, None)
        self.assertFalse(s.disagg_prefill_inflight_queue)

    def test_parked_release_preserves_ready_and_waits_for_the_original_sender(self):
        release = Mock()
        release_meta = Mock()
        env = dict(
            get_disagg=lambda: NS(optimistic_pd="end", optimistic_prefill_attempts=4),
            _uses_write_through_cache=lambda cache: False,
            checkpoint_kv_cache=Mock(),
            release_kv_cache=release,
            maybe_release_metadata_buffer=release_meta,
            CacheRequestOutcome=NS(ABORT=1),
            array=array,
            logger=Mock(),
        )
        scheduler = load_methods(PREFILL, ["optimistic_release_and_requeue"], env)()
        scheduler.tree_cache = Mock()
        scheduler._release_aborted_request = Mock()
        scheduler.clear_pending_chunk_send = Mock()
        scheduler.req_to_metadata_buffer_idx_allocator = Mock()
        scheduler.disagg_prefill_bootstrap_queue = NS(queue=[])
        req = self.req
        req.prefill_attempt_count = 1
        req.skip_radix_cache_insert = True
        req.cache_request_handle = object()
        req.output_ids = [9]
        req.grammar = Mock()
        req.time_stats = Mock()
        req.reset_for_retract = lambda: setattr(req, "is_retracted", True)
        req.advance_cache_request_handle = Mock()
        sender = req.disagg_kv_sender
        self.pd.notify_once(self.scheduler, req)
        scheduler.optimistic_release_and_requeue(req, wait_for_decode=True)
        release.assert_called_once()
        release_meta.assert_called_once()
        self.assertEqual(scheduler.disagg_prefill_bootstrap_queue.queue, [req])
        self.assertTrue(req.is_retracted)
        self.assertTrue(req.pending_bootstrap)
        self.assertFalse(req.output_ids)
        self.assertIs(req.disagg_kv_sender, sender)
        req.grammar.rollback.assert_called_once_with(1)
        self.pd.notify_once(self.scheduler, req)
        self.push.assert_called_once()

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
    def test_recompute_posts_to_original_rank_on_its_registered_endpoint(self):
        spec = importlib.util.spec_from_file_location(
            "network", SRT / "utils/network.py"
        )
        network = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"network": network}):
            spec.loader.exec_module(network)
        manager = load_methods(
            SRT / "disaggregation/common/conn.py",
            [
                "_resolve_rebootstrap_prefill_url",
                "submit_prefill_recompute",
                "_run_prefill_recompute",
            ],
            dict(NetworkAddress=network.NetworkAddress, logger=Mock()),
            class_name="CommonKVManager",
        )()
        manager.pp_rank = manager.attn_tp_rank = manager.attn_cp_rank = 0
        manager.waiting_timeout = 5
        session = Mock()
        session.post.return_value.status_code = 200
        manager._get_prefill_recompute_session = lambda: session
        manager._ensure_prefill_recompute_executor = lambda: NS(
            submit=lambda f, *args: f(*args)
        )
        manager._fail_prefill_recompute = Mock()
        info = NS(
            prefill_http_port=30000,
            prefill_http_endpoints={"0": "10.0.0.1:30000", "2": "[2001:db8::2]:30000"},
        )
        receiver = NS(
            bootstrap_addr="10.0.0.1:8998",
            prefill_info=info,
            prefill_dp_rank=2,
        )
        manager.prefill_info_table = {receiver.bootstrap_addr: info}
        body = dict(
            rid="private",
            disagg_prefill_dp_rank=2,
        )
        manager.submit_prefill_recompute(receiver, body)
        session.post.assert_called_once_with(
            "http://[2001:db8::2]:30000/generate",
            json=body,
            allow_redirects=False,
            timeout=5,
        )
        info.prefill_http_endpoints["2"] = "10.0.0.1:30002"
        resolve = manager._resolve_rebootstrap_prefill_url
        self.assertEqual(resolve(receiver), "http://10.0.0.1:30002")
        receiver.prefill_info = NS()
        self.assertIsNone(resolve(receiver))
        receiver.prefill_info = info
        del info.prefill_http_endpoints["2"]
        manager.submit_prefill_recompute(receiver, body)
        manager._fail_prefill_recompute.assert_called_once()
        self.assertEqual(session.post.call_count, 1)
        info.prefill_http_endpoints = None
        self.assertEqual(resolve(receiver), "http://10.0.0.1:30000")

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

    def test_nonstream_rejects_missing_or_failed_finish_before_delivery(self):
        for reason in (None, "", "abort", "error"):
            with self.subTest(reason=reason):
                p = iter(
                    [
                        ("READY", self.ready),
                        ("", {"choices": [{"finish_reason": "stop"}]}),
                    ]
                )
                result = {
                    "choices": [
                        {"message": {"role": "assistant"}, "finish_reason": reason}
                    ]
                }
                emit = Mock()
                with (
                    patch.object(self.chat, "submit", side_effect=[p, result]),
                    patch.object(self.chat, "abort") as abort,
                    self.assertRaises(ValueError),
                ):
                    self.chat.run_pair(
                        "p",
                        self.body,
                        lambda: "d",
                        stream=False,
                        decouple=False,
                        timeout=2,
                        emit=emit,
                    )
                emit.assert_not_called()
                abort.assert_any_call("d", "r", 2)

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
