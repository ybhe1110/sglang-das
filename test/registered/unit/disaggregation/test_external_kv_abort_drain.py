"""CPU-only regression tests using production method bodies extracted by AST.

These avoid importing CUDA/Mooncake on Windows. They supplement, not replace,
the ordinary prefill/PP tests and real-device transport stress tests on Linux.
"""

import ast
import concurrent.futures
import importlib.util
import pathlib
import subprocess
import sys
import threading
import time
import unittest
from collections import defaultdict
from contextlib import contextmanager
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = pathlib.Path(__file__).resolve().parents[4]
# CI registration is parsed statically. Load its stdlib-only implementation
# directly to keep these CPU tests runnable without importing sglang/GPU modules.
ci_spec = importlib.util.spec_from_file_location(
    "abort_cleanup_ci_register", ROOT / "python/sglang/test/ci/ci_register.py"
)
ci_module = importlib.util.module_from_spec(ci_spec)
sys.modules[ci_spec.name] = ci_module
ci_spec.loader.exec_module(ci_module)
register_cpu_ci = ci_module.register_cpu_ci
register_cpu_ci(est_time=3, suite="base-a-test-cpu")

PREFILL = ROOT / "python/sglang/srt/disaggregation/prefill.py"
SCHED = ROOT / "python/sglang/srt/managers/scheduler.py"
CONN = ROOT / "python/sglang/srt/disaggregation/mooncake/conn.py"
TRACKER = ROOT / "python/sglang/srt/disaggregation/mooncake/source_drain.py"
spec = importlib.util.spec_from_file_location("source_drain_under_test", TRACKER)
tracker_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tracker_module)
SourceDrainTracker = tracker_module.SourceDrainTracker
SourceTransferTimeout = tracker_module.SourceTransferTimeout
watchdog_spec = importlib.util.spec_from_file_location(
    "cleanup_watchdog_under_test",
    ROOT / "python/sglang/srt/disaggregation/cleanup_watchdog.py",
)
watchdog_module = importlib.util.module_from_spec(watchdog_spec)
watchdog_spec.loader.exec_module(watchdog_module)
CleanupWatchdog = watchdog_module.CleanupWatchdog
PrefillCleanupTimeoutError = watchdog_module.PrefillCleanupTimeoutError


def _load_kv_poll():
    # Use the production states without importing the GPU-dependent module.
    # These values are ordered: cross-rank polls reduce them with MIN.
    path = ROOT / "python/sglang/srt/disaggregation/base/conn.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KVPoll"
    )
    namespace = {}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["KVPoll"]


KVPoll = _load_kv_poll()


class Reason:
    def __init__(self, message="failure", status_code=500, err_type="external"):
        self.message = message
        self.status_code = status_code
        self.err_type = err_type

    def to_json(self):
        return vars(self).copy()


def load_methods(path, names, env, class_name=None):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    if class_name is not None:
        tree = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
        )
    methods = []
    for name in names:
        matches = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == name
        ]
        if len(matches) != 1:
            raise AssertionError((name, len(matches)))
        node = matches[0]
        node.decorator_list = []
        methods.append(node)
    cls = ast.ClassDef(
        name="UnderTest", bases=[], keywords=[], body=methods, decorator_list=[]
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            cls,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), env)
    return env["UnderTest"]


# Keep the production CI test base without importing the GPU-dependent helpers.
def _load_test_case():
    path = ROOT / "python/sglang/test/test_utils.py"
    cls = next(
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.ClassDef) and n.name == "CustomTestCase"
    )
    namespace = dict(
        unittest=unittest,
        subprocess=subprocess,
        _wait_for_gpu_idle_in_ci=lambda: None,
        retry=lambda func, **kwargs: func(),
        envs=SimpleNamespace(SGLANG_TEST_MAX_RETRY=SimpleNamespace(get=lambda: 0)),
        is_in_ci=lambda: False,
    )
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["CustomTestCase"]


CustomTestCase = _load_test_case()


class TestAbortDrain(CustomTestCase):
    def setUp(self):
        self.env = dict(
            KVPoll=KVPoll,
            CleanupWatchdog=CleanupWatchdog,
            all_reduce_min_flags=lambda values, *args, **kwargs: values,
            HTTPStatus=HTTPStatus,
            FINISH_ABORT=Reason,
            EXTERNAL_KV_LOAD_ERR_TYPE="external",
            logger=Mock(),
            time=time,
            envs=SimpleNamespace(
                SGLANG_DISAGGREGATION_PREFILL_ABORT_UNKNOWN_TIMEOUT=SimpleNamespace(
                    get=lambda: 10.0
                ),
                SGLANG_DISAGGREGATION_PREFILL_ABORT_CLEANUP_TIMEOUT=SimpleNamespace(
                    get=lambda: 1.0
                )
            ),
            CleanupOutcomeUnknown=type("CleanupOutcomeUnknown", (RuntimeError,), {}),
            maybe_release_metadata_buffer=Mock(),
            release_kv_cache=Mock(),
            prepare_abort=Mock(),
            AbortReq=SimpleNamespace,
            get_parallel=lambda: SimpleNamespace(tp_rank=0, pp_size=1),
        )
        prefill_cls = load_methods(
            PREFILL,
            [
                "init_external_kv_cleanup_watchdog",
                "_record_external_kv_unknown",
                "sync_external_kv_cleanup_watchdog",
                "prefill_abort_sender_terminal",
                "prefill_abort_forward_drained",
                "_external_kv_cleanup_timeout_s",
                "_mark_external_kv_cleanup_started",
                "_external_kv_cleanup_expired",
                "_finish_external_kv_abort",
                "_quarantine_external_kv_request",
                "process_external_kv_cleanup_quarantine",
                "cancel_inflight_prefill",
                "_queue_prefill_abort",
                "handle_bootstrap_failure",
                "process_batch_result_disagg_prefill",
                "process_disagg_prefill_inflight_queue",
                "handle_inflight_transfer_failure",
                "_poll_inflight_transfers",
                "abort_external_kv_request",
            ],
            self.env,
        )
        sched_cls = load_methods(
            SCHED,
            [
                "process_pending_chunked_abort",
                "_process_external_kv_chunked_abort",
                "_send_abort_output",
            ],
            self.env,
        )
        cls = type("Combined", (prefill_cls, sched_cls), {})
        self.s = cls()
        self.s.rust_server = None
        self.s.init_external_kv_cleanup_watchdog()
        self.s.attn_cp_cpu_group = "cp"
        self.s.attn_tp_cpu_group = "tp"
        self.req = SimpleNamespace(
            rid="r",
            bootstrap_room=7,
            to_finish=Reason("original Mooncake failure"),
            finished_reason=None,
            skip_radix_cache_insert=False,
            return_logprob=False,
            req_pool_idx=1,
            kv=SimpleNamespace(holds_kv=True, holds_mamba=False),
            mamba_pool_idx=None,
            inflight_middle_chunks=0,
            time_stats=Mock(),
            disagg_kv_sender=Mock(),
            external_kv_abort_response_via_chunked=False,
        )
        for flag in (
            "abort_requested",
            "pending_chunk_cleared",
            "linker_released",
            "sender_abort_requested",
            "metadata_released",
            "cache_released",
            "finish_state_applied",
            "response_sent",
            "cleanup_done",
        ):
            setattr(self.req, "external_kv_" + flag, False)
        self.req.external_kv_cleanup_started_at = None
        self.req.external_kv_cleanup_quarantined = False
        self.req.external_kv_cleanup_ready = False
        self.req.external_kv_cleanup_timeout_logged = False

        def apply_finish():
            self.req.finished_reason = self.req.to_finish
            self.req.to_finish = None

        self.req.update_finish_state = Mock(side_effect=apply_finish)
        self.req.disagg_kv_sender.poll.return_value = KVPoll.Failed
        self.req.disagg_kv_sender.is_transfer_drained.return_value = True
        s = self.s
        s._external_kv_abort_rids = {"r"}
        s._external_kv_cleanup_rids = {"r"}
        s._external_kv_cleanup_quarantine = {}
        s._pending_chunked_abort_req = self.req
        s.chunked_req = self.req
        s.result_queue = []
        s.clear_pending_chunk_send = Mock()
        s._release_aborted_request = Mock()
        s.req_to_metadata_buffer_idx_allocator = object()
        s.disagg_metadata_buffers = SimpleNamespace(pd_hidden_pool=object())
        s.tree_cache = object()
        s.output_streamer = Mock()
        s.ipc_channels = SimpleNamespace(send_to_tokenizer=Mock())

    def finalize(self, **kwargs):
        facts = dict(forward_drained=True, sender_terminal=True, emit_response=True)
        facts.update(kwargs)
        return self.s.abort_external_kv_request(self.req, **facts)

    def test_rejected_ready_never_checkpoints_and_waits_for_collective_drain(self):
        s, req = self.s, self.req
        s.optimistic_pd = "end"
        req.prefill_ready_failed = True
        req.pending_bootstrap = True
        req.external_kv_sender_abort_requested = True
        req.external_kv_load_pending = True
        req.discard_output_reason = None
        original = req.to_finish
        s._external_kv_abort_rids.clear()
        s._pending_chunked_abort_req = s.chunked_req = None
        s.disagg_prefill_inflight_queue = []
        s._poll_inflight_transfers = lambda: [KVPoll.Failed]
        s.spec_algorithm = SimpleNamespace(is_eagle=lambda: False)
        s.batch_result_processor = Mock()
        s._write_pd_hidden_rows_for_batch = Mock()
        s.metrics_reporter = Mock(enable_metrics=False)
        s.maybe_send_health_check_signal = Mock()
        s.checkpoint_disagg_prefill = Mock()
        batch = SimpleNamespace(
            reqs=[req], spec_info=None, prefill_stats=None, dp_cooperation_info=None
        )
        result = SimpleNamespace(
            copy_done=None,
            auxiliary_host_output=None,
            routed_experts_output=None,
            indexer_topk_output=None,
            next_draft_input=None,
            logits_output=None,
            next_token_ids=SimpleNamespace(tolist=lambda: [42]),
            extend_input_len_per_req=None,
            extend_logprob_start_len_per_req=None,
            can_run_cuda_graph=False,
        )
        s.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(s.disagg_prefill_inflight_queue, [req])
        self.assertIs(req.finished_reason, original)
        self.assertTrue(req.skip_radix_cache_insert)
        self.assertFalse(req.pending_bootstrap)
        self.assertTrue(req.external_kv_abort_requested)
        s.checkpoint_disagg_prefill.assert_not_called()
        s.process_disagg_prefill_inflight_queue()
        self.env["release_kv_cache"].assert_not_called()
        req.external_kv_load_pending = False
        s.process_disagg_prefill_inflight_queue()
        self.assertTrue(req.external_kv_source_drained)
        self.env["release_kv_cache"].assert_not_called()
        s.process_disagg_prefill_inflight_queue()
        self.assertTrue(req.external_kv_cleanup_done)
        self.assertEqual(s.process_disagg_prefill_inflight_queue(), [req])
        self.assertEqual(s.disagg_prefill_inflight_queue, [])
        self.env["release_kv_cache"].assert_called_once_with(
            req, s.tree_cache, checkpoint=False
        )
        s.output_streamer.stream_output.assert_called_once()

    def test_chunked_result_queue_blocks_release_even_with_zero_counter(self):
        self.s.result_queue = [(SimpleNamespace(reqs=[self.req]), object())]
        self.s.process_pending_chunked_abort()
        self.env["release_kv_cache"].assert_not_called()
        self.env["maybe_release_metadata_buffer"].assert_not_called()
        self.assertIs(self.s._pending_chunked_abort_req, self.req)
        self.s.result_queue.clear()
        self.s.process_pending_chunked_abort()
        self.env["release_kv_cache"].assert_called_once()
        self.assertTrue(self.req.external_kv_response_sent)

    def test_inflight_cancel_preserves_first_reason_and_retry_owner(self):
        self.s.chunked_req = self.s._pending_chunked_abort_req = None
        self.s.disagg_prefill_inflight_queue = [self.req]
        self.s._external_kv_abort_rids.clear()
        self.req.to_finish = None
        self.s.cancel_inflight_prefill(self.req, "request deadline")
        self.s.cancel_inflight_prefill(self.req, None)
        self.assertEqual(self.req.to_finish.message, "request deadline")
        self.assertEqual(self.req.to_finish.status_code, HTTPStatus.SERVICE_UNAVAILABLE)
        self.assertEqual(self.s.disagg_prefill_inflight_queue, [self.req])
        self.req.disagg_kv_sender.abort.assert_not_called()
        self.assertFalse(self.finalize(sender_terminal=False))
        self.req.disagg_kv_sender.abort.assert_called_once()
        self.s.output_streamer.stream_output.assert_called_once()
        self.env["release_kv_cache"].assert_not_called()
        self.env["maybe_release_metadata_buffer"].assert_not_called()

    def test_pipeline_chunked_abort_keeps_existing_response_timing(self):
        self.env["get_parallel"] = lambda: SimpleNamespace(pp_size=2)
        self.s.result_queue = [(SimpleNamespace(reqs=[self.req]), object())]
        self.s.process_pending_chunked_abort()
        self.s.ipc_channels.send_to_tokenizer.send_output.assert_not_called()
        self.s.result_queue.clear()
        self.s.process_pending_chunked_abort()
        self.s.ipc_channels.send_to_tokenizer.send_output.assert_called_once()

    def test_chunked_send_failure_retains_retry_owner(self):
        send = self.s.ipc_channels.send_to_tokenizer.send_output
        send.side_effect = [RuntimeError("before delivery"), None]
        self.s.process_pending_chunked_abort()
        self.assertTrue(self.req.external_kv_cleanup_done)
        self.assertFalse(self.req.external_kv_response_sent)
        self.assertIs(self.s._pending_chunked_abort_req, self.req)
        # A resource-only completion observed from another queue cannot change
        # the response transport or send through output_streamer.
        self.assertTrue(self.finalize())
        self.s.output_streamer.stream_output.assert_not_called()
        self.s.process_pending_chunked_abort()
        self.s.process_pending_chunked_abort()
        self.assertEqual(send.call_count, 2)
        self.env["release_kv_cache"].assert_called_once()
        self.env["maybe_release_metadata_buffer"].assert_called_once()
        self.assertTrue(self.req.external_kv_response_sent)
        self.assertIsNone(self.s._pending_chunked_abort_req)

    def test_later_chunked_abort_does_not_overwrite_earlier_response_retry(self):
        send = self.s.ipc_channels.send_to_tokenizer.send_output
        send.side_effect = [RuntimeError("before delivery"), None, None]
        self.s.process_pending_chunked_abort()
        first = self.req
        second = SimpleNamespace(**vars(first))
        second.rid = "another-request"
        self.s._pending_chunked_abort_req = second
        self.s.chunked_req = second
        self.s.process_pending_chunked_abort()
        self.assertTrue(first.external_kv_response_sent)
        self.assertTrue(second.external_kv_response_sent)
        self.assertEqual(self.s._external_kv_chunked_abort_reqs, {})
        self.assertIsNone(self.s._pending_chunked_abort_req)
        self.assertEqual(
            [call.args[0].rid for call in send.call_args_list],
            [first.rid, first.rid, second.rid],
        )

    def test_unknown_kv_outcome_is_not_skipped_when_owner_fields_are_cleared(self):
        self.req.external_kv_cleanup_steps = {}

        def unknown(*args, **kwargs):
            self.req.kv.holds_kv = False
            self.req.external_kv_cleanup_steps["kv.cache_finished"] = ("unknown", None)
            raise RuntimeError("cache cleared owner fields then failed")

        self.env["release_kv_cache"].side_effect = unknown
        self.assertFalse(self.finalize())
        self.assertFalse(self.finalize())
        self.assertEqual(self.env["release_kv_cache"].call_count, 1)
        self.assertFalse(self.req.external_kv_cache_released)
        self.assertFalse(self.req.external_kv_cleanup_done)
        self.s.ipc_channels.send_to_tokenizer.send_output.assert_not_called()

    def test_logical_failed_is_not_a_source_drain(self):
        self.req.disagg_kv_sender.is_transfer_drained.return_value = False
        self.s.process_pending_chunked_abort()
        self.req.disagg_kv_sender.abort.assert_called_once()
        self.env["release_kv_cache"].assert_not_called()
        self.req.disagg_kv_sender.is_transfer_drained.return_value = True
        self.s.process_pending_chunked_abort()
        self.env["release_kv_cache"].assert_called_once()

    def test_finalizer_rechecks_sender_after_abort(self):
        self.req.disagg_kv_sender.abort.side_effect = lambda: setattr(
            self.req.disagg_kv_sender.is_transfer_drained, "return_value", False
        )
        self.assertFalse(self.finalize(sender_terminal=True))
        self.env["release_kv_cache"].assert_not_called()

    def test_bootstrap_handoff_retains_the_rid_after_local_drain(self):
        self.req.pending_bootstrap = True
        self.s.disagg_prefill_inflight_queue = []
        self.s.ps = SimpleNamespace(tp_rank=0)
        self.s.metrics_reporter = SimpleNamespace(enable_metrics=False)
        self.s._pending_chunked_abort_req = self.s.chunked_req = None
        self.s.handle_bootstrap_failure(self.req)
        self.assertTrue(self.req.external_kv_source_drained)
        self.assertFalse(self.req.external_kv_cleanup_done)
        self.assertEqual(self.s.disagg_prefill_inflight_queue, [self.req])
        self.env["release_kv_cache"].assert_not_called()

    def test_expired_abort_is_quarantined_without_releasing_kv(self):
        self.s._pending_chunked_abort_req = None
        self.req.external_kv_cleanup_started_at = time.monotonic() - 2.0
        self.assertFalse(self.finalize(forward_drained=False, sender_terminal=False))
        self.assertIn(self.req.rid, self.s._external_kv_cleanup_quarantine)
        self.assertTrue(self.req.external_kv_cleanup_quarantined)
        self.env["release_kv_cache"].assert_not_called()
        self.env["maybe_release_metadata_buffer"].assert_not_called()

    def test_expired_sender_abort_exception_is_quarantined(self):
        self.s._pending_chunked_abort_req = None
        self.req.external_kv_cleanup_started_at = time.monotonic() - 2.0
        sender = self.req.disagg_kv_sender
        sender.poll.return_value = KVPoll.Transferring

        def recover():
            sender.poll.return_value = KVPoll.Failed

        sender.abort.side_effect = RuntimeError("transport")
        self.assertFalse(self.finalize())
        self.assertIn(self.req.rid, self.s._external_kv_cleanup_quarantine)
        self.env["release_kv_cache"].assert_not_called()
        sender.abort.side_effect = recover
        self.s.process_external_kv_cleanup_quarantine()
        self.assertEqual(sender.abort.call_count, 2)
        self.s.process_external_kv_cleanup_quarantine()
        self.assertTrue(self.req.external_kv_cleanup_done)
        self.env["release_kv_cache"].assert_called_once()

    def test_quarantine_retries_cleanup_without_collective_poll(self):
        self.s._pending_chunked_abort_req = None
        self.req.external_kv_cleanup_started_at = time.monotonic() - 2.0
        self.assertFalse(self.finalize(forward_drained=False, sender_terminal=False))
        self.req.disagg_kv_sender.is_transfer_drained.return_value = True
        self.s.process_external_kv_cleanup_quarantine()
        self.assertTrue(self.req.external_kv_cleanup_done)
        self.assertIs(self.s._external_kv_cleanup_quarantine[self.req.rid], self.req)
        self.assertTrue(self.req.external_kv_cleanup_ready)
        self.env["release_kv_cache"].assert_called_once()

    def test_forget_source_transfers_precedes_buffer_release(self):
        class Sender:
            def __init__(self):
                self.forget_results = iter((False, True))

            def poll(self):
                return KVPoll.Failed

            def is_transfer_drained(self):
                return True

            def abort(self):
                pass

            def forget_source_transfers(self):
                return next(self.forget_results)

        self.req.disagg_kv_sender = Sender()
        self.s._pending_chunked_abort_req = None
        self.assertFalse(self.finalize())
        self.env["release_kv_cache"].assert_not_called()
        self.env["maybe_release_metadata_buffer"].assert_not_called()
        self.assertTrue(self.finalize())
        self.env["release_kv_cache"].assert_called_once()
        self.env["maybe_release_metadata_buffer"].assert_called_once()

    def test_poll_exception_retains_resources(self):
        self.req.disagg_kv_sender.poll.side_effect = RuntimeError("poll")
        self.s.process_pending_chunked_abort()
        self.env["release_kv_cache"].assert_not_called()
        self.assertIs(self.s._pending_chunked_abort_req, self.req)

    def test_each_stage_retries_without_repeating_completed_stages(self):
        for index in range(7):
            with self.subTest(stage=index):
                case = type(self)()
                case.setUp()
                case.s._pending_chunked_abort_req = None
                actions = [
                    case.s.clear_pending_chunk_send,
                    case.s._release_aborted_request,
                    case.req.disagg_kv_sender.abort,
                    case.req.update_finish_state,
                    case.env["maybe_release_metadata_buffer"],
                    case.env["release_kv_cache"],
                    case.s.output_streamer.stream_output,
                ]
                action = actions[index]
                prior = action.side_effect
                attempts = 0

                def fail_once(*args, **kwargs):
                    nonlocal attempts
                    attempts += 1
                    if attempts == 1:
                        raise RuntimeError("before side effect")
                    if callable(prior):
                        return prior(*args, **kwargs)

                action.side_effect = fail_once
                self.assertFalse(case.finalize())
                self.assertTrue(case.finalize())
                self.assertTrue(case.finalize())
                for i, completed in enumerate(actions):
                    self.assertEqual(completed.call_count, 2 if i == index else 1)

    def test_inflight_failure_delegates_and_never_directly_frees(self):
        tree = ast.parse(PREFILL.read_text(encoding="utf-8"))
        node = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef)
            and n.name == "handle_inflight_transfer_failure"
        )
        calls = [n.func for n in ast.walk(node) if isinstance(n, ast.Call)]
        self.assertFalse(
            any(isinstance(n, ast.Name) and n.id == "release_kv_cache" for n in calls)
        )
        self.assertTrue(
            any(
                isinstance(n, ast.Attribute) and n.attr == "abort_external_kv_request"
                for n in calls
            )
        )


class TestSourceDrain(CustomTestCase):
    def setUp(self):
        self.tracker = SourceDrainTracker()
        self.chunk = SimpleNamespace(room=7)

    def test_registration_precedes_publication_and_tracks_all_chunks(self):
        queue = Mock()
        queue.put.side_effect = lambda chunk: self.assertFalse(self.tracker.drained(7))
        self.tracker.publish(self.chunk, queue, lambda: True)
        another = SimpleNamespace(room=7)
        self.tracker.publish(another, queue, lambda: True)
        self.tracker.begin(self.chunk)
        self.tracker.begin(another)
        self.tracker.complete(self.chunk)
        self.tracker.complete(self.chunk)
        self.assertFalse(self.tracker.drained(7))
        self.tracker.complete(another)
        self.tracker.close(7)
        self.assertTrue(self.tracker.drained(7))

    def test_deferred_requeue_keeps_original_ownership(self):
        queue = Mock()
        self.tracker.publish(self.chunk, queue, lambda: True)
        queue.put(self.chunk)  # Worker defer / hidden ACK wake, same object.
        self.assertFalse(self.tracker.drained(7))
        self.tracker.begin(self.chunk)
        self.tracker.complete(self.chunk)
        self.tracker.close(7)
        self.assertTrue(self.tracker.drained(7))

    def test_aborted_room_rejects_late_enqueue(self):
        queue = Mock()
        self.tracker.publish(self.chunk, queue, lambda: False)
        queue.put.assert_not_called()
        self.tracker.close(7, poisoned=True)
        self.assertTrue(self.tracker.terminal(7))
        self.assertFalse(self.tracker.drained(7))

    def test_ambiguous_publication_stays_quarantined(self):
        queue = Mock()
        queue.put.side_effect = RuntimeError("after publication unknown")
        with self.assertRaises(RuntimeError):
            self.tracker.publish(self.chunk, queue, lambda: True)
        self.tracker.begin(self.chunk)
        self.tracker.complete(self.chunk)
        self.assertFalse(self.tracker.drained(7))

    def test_worker_exception_never_claims_drain(self):
        self.tracker.poison(7)
        self.assertFalse(self.tracker.drained(7))

    def test_sync_exception_retains_native_hazard_after_call_returns(self):
        queue = Mock()
        self.tracker.publish(self.chunk, queue, lambda: True)
        self.tracker.begin(self.chunk)
        with self.assertRaises(RuntimeError):
            self.tracker.run(
                lambda: (_ for _ in ()).throw(RuntimeError("sync failure"))
            )
        self.tracker.mark_unresolved(self.chunk)
        self.assertFalse(self.tracker.finish_quiesced(self.chunk))
        self.tracker.poison(7)
        self.assertFalse(self.tracker.terminal(7))
        self.assertFalse(self.tracker.forget(7))

    def test_watchdog_detaches_native_call_and_retains_hazard_until_return(self):
        queue = Mock()
        self.tracker.publish(self.chunk, queue, lambda: True)
        self.tracker.begin(self.chunk)
        started = threading.Event()
        finished = threading.Event()
        release = threading.Event()

        def blocked_native_call():
            started.set()
            release.wait(2)
            finished.set()
            return 0

        self.assertRaises(
            SourceTransferTimeout,
            self.tracker.run_with_deadline,
            blocked_native_call,
            timeout_s=0.02,
            success=lambda ret: ret == 0,
        )
        self.assertTrue(started.wait(1))
        # The caller returned, but the source is not safe to release while the
        # detached native operation still owns its RDMA buffer.
        self.tracker.mark_unresolved(self.chunk)
        self.tracker.poison(7)
        self.assertFalse(self.tracker.terminal(7))

        release.set()
        self.assertTrue(finished.wait(1))
        self.assertTrue(self.tracker.terminal(7))
        self.assertTrue(self.tracker.forget(7))

    def make_capture_transfer_manager(self, native_copy, timeout_s=0.02):
        common = ROOT / "python/sglang/srt/utils/common.py"
        gate_node = next(
            node
            for node in ast.parse(common.read_text(encoding="utf-8")).body
            if isinstance(node, ast.ClassDef)
            and node.name == "_GraphCaptureTransferGate"
        )
        namespace = dict(threading=threading, contextmanager=contextmanager)
        exec(
            compile(ast.Module(body=[gate_node], type_ignores=[]), str(common), "exec"),
            namespace,
        )
        gate = namespace["_GraphCaptureTransferGate"]()
        manager_type = load_methods(
            CONN,
            [
                "_run_source_with_watchdog",
                "_run_mooncake_batch_transfer",
                "_transfer_data",
            ],
            dict(
                hcu_graph_transfer_guard=gate.transfer,
                _mooncake_source_transfer_watchdog_timeout_s=lambda: timeout_s,
                SourceTransferTimeout=SourceTransferTimeout,
                logger=Mock(),
            ),
        )
        manager = manager_type()
        manager.engine = SimpleNamespace(batch_transfer_sync=native_copy)
        manager._source_drain = self.tracker
        self.tracker.publish(self.chunk, Mock(), lambda: True)
        self.tracker.begin(self.chunk)
        return manager, gate

    def test_failed_native_return_keeps_capture_disabled(self):
        """Native -1/exception is not a drain proof even after Python exits."""
        for result in (-1, RuntimeError("native failure")):
            with self.subTest(result=result):
                self.tracker = SourceDrainTracker()
                self.chunk = SimpleNamespace(room=7)

                def native_copy(*args):
                    if isinstance(result, Exception):
                        raise result
                    return result

                manager, gate = self.make_capture_transfer_manager(native_copy, 1)
                with self.assertRaises(RuntimeError):
                    manager._transfer_data("session", [(100, 200, 16)])
                self.assertFalse(self.tracker.chunk_accesses_quiesced(self.chunk))
                with self.assertRaisesRegex(RuntimeError, "unresolved"):
                    with gate.capture():
                        self.fail("native failure must not allow capture")

    def test_capture_waits_for_native_copy_after_watchdog_timeout(self):
        """A timed-out caller must not let capture overlap its still-running copy."""
        started = threading.Event()
        release = threading.Event()
        captured = threading.Event()

        def native_copy(*args):
            started.set()
            if not release.wait(2):
                raise TimeoutError("test did not release native copy")
            return 0

        def capture():
            with gate.capture():
                captured.set()

        manager, gate = self.make_capture_transfer_manager(native_copy)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            try:
                with self.assertRaises(SourceTransferTimeout):
                    manager._transfer_data("session", [(100, 200, 16)])
                self.assertTrue(started.wait(1))
                with gate.capture(blocking=False) as acquired:
                    self.assertFalse(acquired)
                future = pool.submit(capture)
                self.assertFalse(captured.wait(0.05))
            finally:
                release.set()
            future.result(timeout=1)
        self.assertTrue(captured.is_set())

    def test_watchdog_timeout_cannot_hide_late_native_failure(self):
        """A detached call returning -1 still disables future graph capture."""
        started = threading.Event()
        release = threading.Event()

        def native_copy(*args):
            started.set()
            if not release.wait(2):
                raise TimeoutError("test did not release native copy")
            return -1

        manager, gate = self.make_capture_transfer_manager(native_copy)
        try:
            with self.assertRaises(SourceTransferTimeout):
                manager._transfer_data("session", [(100, 200, 16)])
            self.assertTrue(started.wait(1))
        finally:
            release.set()
        with self.assertRaisesRegex(RuntimeError, "unresolved"):
            with gate.capture():
                self.fail("late failure must not allow capture")
        self.assertFalse(self.tracker.chunk_accesses_quiesced(self.chunk))

    def test_shutdown_quarantines_timed_out_native_call_then_forgets(self):
        """Manager shutdown must not release a buffer before native return."""
        queue = Mock()
        self.tracker.publish(self.chunk, queue, lambda: True)
        self.tracker.begin(self.chunk)
        started = threading.Event()
        release = threading.Event()

        def blocked_native_call():
            started.set()
            release.wait(2)
            return 0

        with self.assertRaises(SourceTransferTimeout):
            self.tracker.run_with_deadline(
                blocked_native_call, timeout_s=0.02, success=lambda ret: ret == 0
            )
        self.assertTrue(started.wait(1))

        # The first shutdown call times out and leaves the room quarantined.
        self.assertTrue(self.tracker.shutdown(timeout_s=0.01))
        self.assertFalse(self.tracker.terminal(7))

        release.set()
        self.assertTrue(self.tracker.shutdown(timeout_s=1.0) == [])
        self.assertFalse(self.tracker._generations)

    def test_failed_future_completion_does_not_prove_native_drain(self):
        queue = Mock()
        self.tracker.publish(self.chunk, queue, lambda: True)
        self.tracker.begin(self.chunk)
        with concurrent.futures.ThreadPoolExecutor(1) as executor:
            future = self.tracker.submit(
                executor,
                lambda: (_ for _ in ()).throw(RuntimeError("future failure")),
            )
            with self.assertRaises(RuntimeError):
                future.result()
        self.tracker.mark_unresolved(self.chunk)
        self.assertFalse(self.tracker.finish_quiesced(self.chunk))

    def test_rejected_submit_does_not_leave_submission_hazard(self):
        class RejectingExecutor:
            def submit(self, fn):
                raise RuntimeError("executor stopped")

        queue = Mock()
        self.tracker.publish(self.chunk, queue, lambda: True)
        self.tracker.begin(self.chunk)
        with self.assertRaises(RuntimeError):
            self.tracker.submit(RejectingExecutor(), lambda: None)
        self.tracker.mark_unresolved(self.chunk)
        self.assertTrue(self.tracker.finish_quiesced(self.chunk))

    def test_sender_probe_wakes_parked_chunks_but_does_not_invent_drain(self):
        env = dict(KVPoll=KVPoll)
        cls = load_methods(CONN, ["source_transfers_drained"], env)
        mgr = cls()
        mgr._source_drain = self.tracker
        mgr.request_status = {7: KVPoll.Failed}
        mgr._wake_pd_hidden_ack_waiters = Mock()
        self.tracker.publish(self.chunk, Mock(), lambda: True)
        self.assertFalse(mgr.source_transfers_drained(7))
        mgr._wake_pd_hidden_ack_waiters.assert_called_once_with(7)
        self.tracker.begin(self.chunk)
        self.tracker.complete(self.chunk)
        self.tracker.poison(7)
        self.assertTrue(mgr._source_drain.terminal(7))
        mgr.request_status.clear()  # failure_exception() clears the room.
        self.assertFalse(mgr.source_transfers_drained(7))

    def test_real_worker_skip_completes_only_its_own_token(self):
        class StopWorker(BaseException):
            pass

        cls = load_methods(
            CONN,
            ["transfer_worker", "_complete_source_chunk", "_notify_transfer_waiters"],
            dict(KVPoll=KVPoll, logger=Mock(), concurrent=concurrent),
        )
        mgr = cls()
        mgr.enable_trace = False
        mgr.enable_deferred_decode_kv_release = False
        mgr._source_drain = self.tracker
        mgr._staging_outstanding = defaultdict(int)
        mgr.request_status = {7: KVPoll.Failed}
        mgr.check_status = Mock(return_value=KVPoll.Failed)
        mgr._wake_pd_hidden_ack_waiters = Mock()
        mgr._has_pd_hidden_state = Mock(return_value=False)
        chunk = SimpleNamespace(
            room=7,
            staging_counted=False,
            source_event=None,
            wait_event=None,
            pd_hidden_start=None,
            pd_hidden_sent=False,
            state_indices=None,
        )
        queue = Mock()
        self.tracker.publish(chunk, queue, lambda: True)
        self.tracker.publish(self.chunk, queue, lambda: True)
        queue.get.side_effect = [chunk, StopWorker()]
        with self.assertRaises(StopWorker):
            mgr.transfer_worker(queue, Mock())
        self.assertFalse(self.tracker.drained(7))
        self.tracker.begin(self.chunk)
        self.tracker.complete(self.chunk)
        self.tracker.close(7)
        self.assertTrue(self.tracker.drained(7))

    def test_worker_exit_publishes_failure_to_active_decode_rooms(self):
        class StopWorker(BaseException):
            pass

        cls = load_methods(
            CONN,
            ["_run_transfer_worker"],
            dict(KVPoll=KVPoll, logger=Mock()),
        )
        mgr = cls()
        mgr.transfer_worker = Mock(side_effect=StopWorker())
        mgr._source_drain = Mock()
        mgr._source_drain.worker_failed.return_value = {(7, 1), (8, 2)}
        mgr.request_status = {7: KVPoll.Transferring, 8: KVPoll.Failed}
        mgr.poison_deferred_ack_room = Mock()
        mgr.conclude_failure = Mock()
        with self.assertRaises(StopWorker):
            mgr._run_transfer_worker(Mock(), Mock())
        mgr.conclude_failure.assert_called_once_with(
            bootstrap_room=7,
            failure_reason=(
                "Mooncake transfer worker exited while the KV transfer for room "
                "7 was active"
            ),
        )

    def test_all_running_futures_drain_after_status_failure_or_exception(self):
        cls = load_methods(
            CONN, ["_await_transfer_futures"], dict(concurrent=concurrent)
        )
        for error in (False, True):
            for deferred in (False, True):
                with self.subTest(exception=error, deferred=deferred):
                    mgr = cls()
                    mgr.enable_deferred_decode_kv_release = deferred
                    first = concurrent.futures.Future()
                    running = concurrent.futures.Future()
                    running.set_running_or_notify_cancel()
                    failure_observed = threading.Event()
                    real_cancel = running.cancel

                    def cancel():
                        failure_observed.set()
                        return real_cancel()

                    running.cancel = cancel
                    if error:
                        first.set_exception(RuntimeError("transfer failed"))
                    else:
                        first.set_result(-1)
                    outcome = []

                    def wait():
                        try:
                            outcome.append(
                                mgr._await_transfer_futures([first, running])
                            )
                        except Exception as exc:
                            outcome.append(exc)

                    worker = threading.Thread(target=wait, daemon=True)
                    worker.start()
                    try:
                        self.assertTrue(failure_observed.wait(2))
                        self.assertTrue(worker.is_alive())
                        self.assertEqual(outcome, [])
                    finally:
                        running.set_result(0)
                        worker.join(2)
                    self.assertFalse(worker.is_alive())
                    if error:
                        self.assertIsInstance(outcome[0], RuntimeError)
                    else:
                        self.assertEqual(outcome, [-1])


class TestTransferWorkerFailure(unittest.TestCase):
    def test_source_forget_is_idempotent_after_terminal_clear(self):
        cls = load_methods(
            CONN,
            ["forget_source_transfers"],
            dict(),
        )
        sender = cls()
        sender._source_generation = None
        sender._source_transfers_forgotten = True
        sender.kv_mgr = SimpleNamespace(_source_drain=Mock(lock=threading.RLock()))
        self.assertTrue(cls.forget_source_transfers(sender))
        sender.kv_mgr._source_drain.forget.assert_not_called()

    def test_worker_failure_broadcasts_terminal_status_and_releases_bookkeeping(self):
        cls = load_methods(
            CONN,
            ["_conclude_transfer_worker_failure"],
            dict(KVPoll=KVPoll, logger=Mock()),
        )
        mgr = cls()
        mgr._source_drain = Mock()
        mgr._staging_outstanding = defaultdict(int, {7: 1})
        mgr.enable_deferred_decode_kv_release = False
        mgr._wake_pd_hidden_ack_waiters = Mock()
        mgr._has_pd_hidden_state = Mock(return_value=False)
        mgr.poison_deferred_ack_room = Mock()
        mgr.record_failure = Mock()
        mgr.poison_deferred_ack_room = Mock()
        mgr.conclude_failure = Mock()
        mgr.update_status = Mock()
        chunk = SimpleNamespace(
            room=7,
            pd_hidden_start=None,
            pd_hidden_sent=False,
            state_indices=None,
            staging_counted=True,
        )

        cls._conclude_transfer_worker_failure(
            mgr, chunk, RuntimeError("synchronous transfer failed")
        )

        mgr._source_drain.mark_unresolved.assert_called_once_with(chunk)
        mgr._source_drain.finish_quiesced.assert_called_once_with(chunk)
        mgr._source_drain.poison.assert_called_once_with(7)
        mgr.record_failure.assert_called_once_with(7, "synchronous transfer failed")
        mgr.conclude_failure.assert_called_once_with(
            bootstrap_room=7,
            failure_reason="synchronous transfer failed",
        )
        mgr._wake_pd_hidden_ack_waiters.assert_called_once_with(7)
        self.assertNotIn(7, mgr._staging_outstanding)


if __name__ == "__main__":
    unittest.main()
