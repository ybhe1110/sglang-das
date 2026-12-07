"""CPU regression for pending L3 pages published by overlap chunk scheduling.

The old order leaves the same 35 pages in the radix tree and free list after a
failed load. Execute production method bodies against a page-ownership ledger;
only tensor, allocator and tree-storage boundaries are modeled. This is not
native transfer/GPU validation. Success and direct-entry controls prevent a
blanket cache-disable workaround from satisfying the regression.
"""

from __future__ import annotations

import ast
import enum
import importlib.util
import logging
import sys
import time
import unittest
from array import array
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace as NS
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[4]
SRT = ROOT / "python/sglang/srt"
ci_spec = importlib.util.spec_from_file_location(
    "publication_ci_register", ROOT / "python/sglang/test/ci/ci_register.py"
)
ci_module = importlib.util.module_from_spec(ci_spec)
sys.modules[ci_spec.name] = ci_module
ci_spec.loader.exec_module(ci_module)
register_cpu_ci = ci_module.register_cpu_ci
register_cpu_ci(est_time=3, suite="base-a-test-cpu")

cleanup_spec = importlib.util.spec_from_file_location(
    "publication_cleanup", SRT / "mem_cache/cleanup.py"
)
cleanup = importlib.util.module_from_spec(cleanup_spec)
cleanup_spec.loader.exec_module(cleanup)
watchdog_spec = importlib.util.spec_from_file_location(
    "publication_watchdog", SRT / "disaggregation/cleanup_watchdog.py"
)
watchdog_module = importlib.util.module_from_spec(watchdog_spec)
watchdog_spec.loader.exec_module(watchdog_module)


class Indices(list):
    def __getitem__(self, index):
        value = super().__getitem__(index)
        return Indices(value) if isinstance(index, slice) else value

    def to(self, *args, **kwargs):
        return Indices(self)


class Key:
    def __init__(self, values, *args, **kwargs):
        self.values = list(values)

    def __len__(self):
        return len(self.values)

    def page_aligned(self, size):
        return Key(self.values[: len(self) // size * size])


class Phase(enum.Enum):
    PREPARE = 1
    ABORT = 2
    COMMIT = 3


class Req(NS):
    __hash__ = object.__hash__


scope = dict(
    NamedTuple=NamedTuple,
    CleanupWatchdog=watchdog_module.CleanupWatchdog,
    RetryableCleanupError=cleanup.RetryableCleanupError,
    logger=logging.getLogger("diagnostic"),
    torch=NS(int64="int64", cat=lambda xs: Indices(x for a in xs for x in a)),
    RadixKey=Key,
    InsertParams=NS,
    MatchPrefixParams=NS,
    ExternalLinkerLoadPhase=Phase,
    PoolName=NS(KV="full"),
    envs=NS(
        SGLANG_DISAGGREGATION_PREFILL_ABORT_UNKNOWN_TIMEOUT=NS(get=lambda: 10.0),
        SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=NS(get=lambda: False),
        SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=NS(get=lambda: False),
    ),
)


def extract(rel, klass, names):
    path = SRT / rel
    tree = ast.parse(path.read_text(encoding="utf-8"))
    parent = (
        next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == klass)
        if klass
        else tree
    )
    nodes = [n for n in parent.body if getattr(n, "name", None) in names]
    assert len(nodes) == len(names), (klass, names)
    if klass:
        parent.body = nodes
        parent.bases = []
        nodes = [parent]
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *nodes,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    return scope[klass] if klass else None


common = "mem_cache/common.py"
extract(
    common,
    None,
    ["maybe_cache_unfinished_req", "_request_kv_segments_excluding_released_private"],
)
Cache = extract(
    "mem_cache/unified_radix_cache.py",
    "UnifiedRadixCache",
    ["cache_unfinished_req", "cache_finished_req"],
)
linker = "mem_cache/unified_cache/unified_cache_linker.py"
extract(linker, None, ["_PrivateLoad", "ExternalLinkerCleanupError"])
Wrapper = extract(
    linker,
    "UnifiedCacheLinkerWrapper",
    [
        "commit_completed_loads",
        "_abort_private_load",
        "_remember_private_slot_range",
        "_mark_private_slots_released",
        "_handoff_private_slots",
        "_raise_if_cleanup_quarantined",
        "_update_load",
        "_abort_transfers_with_quarantine",
    ],
)
Full = extract(
    "mem_cache/unified_cache/components/full_component.py",
    "FullComponent",
    ["update_external_linker_load"],
)
Prefill = extract(
    "disaggregation/prefill.py",
    "SchedulerDisaggregationPrefillMixin",
    ["process_prefill_chunk"],
)
Lifecycle = extract(
    "disaggregation/prefill.py",
    "SchedulerDisaggregationPrefillMixin",
    [
        "init_external_kv_cleanup_watchdog",
        "_record_external_kv_unknown",
        "sync_external_kv_cleanup_watchdog",
        "abort_external_kv_request",
        "prefill_abort_sender_terminal",
        "prefill_abort_forward_drained",
        "_mark_external_kv_cleanup_started",
        "_external_kv_cleanup_expired",
        "_external_kv_cleanup_timeout_s",
        "process_external_kv_cleanup_quarantine",
        "_finish_external_kv_abort",
        "_queue_prefill_abort",
        "process_disagg_prefill_inflight_queue",
        "optimistic_release_and_requeue",
        "clear_pending_chunk_send",
        "_poll_inflight_transfers",
        "handle_inflight_transfer_failure",
    ],
)
ReqLifecycle = extract("managers/schedule_batch.py", "Req", ["reset_for_retract"])
extract("disaggregation/base/conn.py", None, ["KVPoll"])


class AbortReason(NS):
    def __init__(self, message="failed", **kwargs):
        super().__init__(message=message, **kwargs)


class Sender:
    def __init__(self):
        self.drained = True
        self.cleared = False
        self.status = scope["KVPoll"].Success

    def poll(self):
        return self.status

    def abort(self):
        pass

    def failure_exception(self):
        raise RuntimeError("injected sender failure")

    def is_transfer_drained(self):
        return self.drained

    def clear(self):
        self.cleared = True


def release_row(req, cache, is_insert=True):
    # The row allocator boundary exposes the ownership result of the real
    # cache cleanup. A second release fails in the page ledger.
    cache.cache_finished_req(req, is_insert=is_insert, kv_len_to_handle=req.row_end)
    req.kv = None
    req.req_pool_idx = None


scope.update(
    time=time,
    array=array,
    HTTPStatus=HTTPStatus,
    FINISH_ABORT=AbortReason,
    FINISH_LENGTH=NS,
    EXTERNAL_KV_LOAD_ERR_TYPE="external",
    CleanupOutcomeUnknown=type("CleanupOutcomeUnknown", (RuntimeError,), {}),
    release_kv_cache=release_row,
    maybe_release_metadata_buffer=lambda *args: None,
    maybe_release_pd_hidden_rows_on_hidden_done=lambda *args: None,
    all_reduce_min_flags=lambda flags, *args, **kwargs: flags,
    poll_and_all_reduce_attn_cp_tp_group=lambda senders, *args: [
        s.poll() for s in senders
    ],
    _QuarantinedKVSender=Sender,
    FAKE_BOOTSTRAP_HOST="fake",
    get_disagg=lambda: NS(optimistic_prefill_attempts=2),
)
scope["torch"].empty = lambda *args, **kwargs: Indices()


def lifecycle(req, cache, end):
    scheduler = Lifecycle()
    scheduler.init_external_kv_cleanup_watchdog()
    scheduler.tree_cache = cache
    scheduler.chunked_req = None
    scheduler.disagg_prefill_inflight_queue = [req]
    scheduler.disagg_prefill_pending_chunk_rids = set()
    scheduler._external_kv_abort_rids = set()
    scheduler._external_kv_cleanup_rids = set()
    scheduler._external_kv_cleanup_quarantine = {}
    scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = None
    scheduler.req_to_metadata_buffer_idx_allocator = None
    scheduler.waiting_queue = []
    scheduler.metrics_reporter = NS(enable_metrics=False)
    scheduler.ps = NS(tp_rank=0)
    scheduler.output = []
    scheduler.output_streamer = NS(
        stream_output=lambda reqs, *args: scheduler.output.extend(reqs)
    )
    # Canceling an already started storage operation has no immediate effect.
    scheduler._release_aborted_request = lambda rid: None
    req.disagg_kv_sender = Sender()
    req.return_logprob = False
    req.to_finish = req.finished_reason = None
    req.inflight_middle_chunks = 0
    req.row_end = end
    req.kv = object()
    req.mamba_pool_idx = None
    req.pending_bootstrap = False
    req.bootstrap_host = "fake"
    req.bootstrap_room = 1
    req.external_kv_cleanup_started_at = None
    req.external_kv_cleanup_quarantined = False
    req.external_kv_requeue_pending = False
    req.prefill_attempt_count = req.retraction_count = 0
    req.input_embeds = None
    req.time_stats = NS(
        trace_ctx=NS(abort=lambda **kwargs: None),
        set_completion_time=lambda: None,
        set_prefill_kv_transfer_finish_time=lambda: None,
        reset_prefill_retry_time=lambda: None,
        set_wait_queue_entry_time=lambda: None,
    )
    for name in (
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
        setattr(req, "external_kv_" + name, False)

    def finish():
        req.finished_reason, req.to_finish = req.to_finish, None

    req.update_finish_state = finish
    req.reset_for_retract = lambda: ReqLifecycle.reset_for_retract(req)
    return scheduler


class Ledger:
    page = 256
    total = 1342464

    def __init__(self):
        # Background occupancy is constructed to match the observed final
        # counters. The actual defect is independently checked by page-set
        # intersection; this does not reconstruct historical page identities.
        self.existing = set(range(1, 5123))
        self.free_pages = set(range(5123, self.total // 256 + 1))
        self.tree_pages = set(self.existing)
        self.protected = set()
        self.row = Indices()

    def allocate(self, count):
        pages = sorted(self.free_pages)[: count // 256]
        assert len(pages) == count // 256
        self.free_pages.difference_update(pages)
        return Indices(p * 256 + i for p in pages for i in range(256))

    def free(self, indices):
        pages = {x // 256 for x in indices}
        assert not pages.intersection(self.free_pages), "double allocator free"
        self.free_pages.update(pages)

    def free_segments(self, segments):
        for indices, _ in segments:
            self.free(indices)

    def summary(self):
        available = len(self.free_pages) * 256
        evictable = len(self.tree_pages - self.protected) * 256
        protected = len(self.protected) * 256
        return dict(
            total=self.total,
            available=available,
            evictable=evictable,
            protected=protected,
            accounted=available + evictable + protected,
            delta=available + evictable + protected - self.total,
            tree_and_free_overlap_tokens=len(self.tree_pages & self.free_pages) * 256,
        )


class Rows:
    def __init__(self, ledger):
        self.ledger = ledger

    def __getitem__(self, key):
        return self.ledger.row[key[1]]

    def write(self, key, value):
        self.ledger.row[key[1]] = value


def setup():
    ledger = Ledger()
    private = ledger.allocate(35 * 256)
    ledger.row = private + ledger.allocate(16384)
    ledger.row = Indices(ledger.row)
    end = len(ledger.row)
    req = Req(
        rid="failed-private-load",
        req_pool_idx=0,
        origin_input_ids=list(range(65536)),
        output_ids=[],
        cache_protected_len=0,
        last_node="root",
        extra_key=None,
        cache_salt=None,
        prefix_indices=private,
        skip_radix_cache_insert=False,
        allow_radix_cache_insert_once=False,
        external_kv_private_slots_released=False,
        external_kv_private_swa_slots_released=False,
        external_kv_private_slots_start=0,
        external_kv_private_slots_end=len(private),
        swa_prefix_lock_released=False,
        extend_range=NS(end=end),
    )
    req.get_fill_ids = lambda: req.origin_input_ids[:end]
    cache = Cache()
    cache.page_size = 256
    cache.disable = False
    cache.enable_session_radix_cache = False
    cache.session = NS(
        try_cache_unfinished_req=lambda *a, **kw: False,
        try_cache_finished_req=lambda *a, **kw: False,
    )
    cache.req_to_token_pool = Rows(ledger)
    cache.req_to_token_pool.req_to_token = cache.req_to_token_pool
    cache.token_to_kv_pool_allocator = ledger
    cache.tree_core = NS(is_eagle=False)
    cache._components_tuple = ()

    def insert(params):
        ledger.tree_pages.update(x // 256 for x in params.value)
        return NS(prefix_len=0, last_device_node="leaf")

    cache.insert = insert
    cache.match_prefix = lambda p: NS(
        device_indices=(
            Indices(ledger.row)
            if set(ledger.row[::256])
            and all(x // 256 in ledger.tree_pages for x in ledger.row[::256])
            else Indices()
        ),
        last_device_node="leaf",
    )

    def unlock(*a, **kw):
        ledger.protected.clear()

    cache._dec_req_lock = unlock

    def lock(node, **kw):
        ledger.protected = {x // 256 for x in ledger.row}
        return NS(swa_uuid_for_lock=None, skip_lock_node_ids={})

    cache.inc_lock_ref = lock
    cache._reclaim_failed_linker_chain = lambda rid: None
    full = Full()
    full._full_allocator = lambda: ledger
    wrapper = Wrapper()
    cache.linker = wrapper
    wrapper.cleanup_quarantine = {}
    wrapper.pending_loads = {}
    xfer = NS(name="full", device_indices=private)
    wrapper.private_loads = {
        req.rid: scope["_PrivateLoad"](
            req=req,
            transfers=[(full, xfer)],
            prev_prefix_len=0,
            prefix_len=len(private),
            device_indices=private,
            bound=True,
        )
    }
    wrapper._remember_private_slot_range(req, 0, len(private))
    wrapper.taken_loads = [([req.rid], False)]
    scheduler = Prefill()
    scheduler.tree_cache = cache
    scheduler.chunked_req = req
    scheduler.enable_overlap = True
    scheduler.check_bootstrap = lambda r: True
    return ledger, req, cache, wrapper, scheduler, end


# Load the production test base without importing its GPU-heavy module.
# The wait/retry dependencies are test-runner boundaries, not serving behavior.
scope.update(
    unittest=unittest,
    _wait_for_gpu_idle_in_ci=lambda: None,
    retry=lambda func, **kwargs: func(),
    is_in_ci=lambda: False,
)
scope["envs"].SGLANG_TEST_MAX_RETRY = NS(get=lambda: 0)
extract("../test/test_utils.py", None, ["CustomTestCase"])
CustomTestCase = scope["CustomTestCase"]


class TestExternalLoadPublication(CustomTestCase):
    def assert_consistent(self, ledger):
        self.assertEqual(ledger.summary()["delta"], 0)
        self.assertFalse(ledger.tree_pages & ledger.free_pages)

    def test_pending_chunk_then_failure_keeps_tree_and_free_disjoint(self):
        ledger, req, cache, wrapper, scheduler, end = setup()
        scheduler.process_prefill_chunk(None, NS(batch_is_full=False))
        wrapper.commit_completed_loads([False])
        cache.cache_finished_req(req, is_insert=False, kv_len_to_handle=end)
        self.assert_consistent(ledger)
        self.assertEqual(ledger.tree_pages, ledger.existing)

    def test_pending_chunk_reuses_own_row_without_publishing_to_other_requests(self):
        ledger, req, cache, wrapper, scheduler, end = setup()
        scheduler.process_prefill_chunk(None, NS(batch_is_full=False))
        self.assertEqual(req.prefix_indices, ledger.row)
        self.assertEqual(req.cache_protected_len, 0)
        self.assertEqual(req.last_node, "root")
        self.assertFalse(cache.match_prefix(NS()).device_indices)
        self.assertIn(req.rid, wrapper.private_loads)

    def test_direct_unfinished_entry_cannot_bypass_pending_guard(self):
        ledger, req, cache, wrapper, scheduler, end = setup()
        cache.cache_unfinished_req(req, chunked=True)
        self.assertEqual(req.prefix_indices, ledger.row)
        self.assertEqual(ledger.tree_pages, ledger.existing)
        self.assertEqual(req.cache_protected_len, 0)

    def test_bound_failed_load_waits_for_request_cleanup_before_free(self):
        ledger, req, cache, wrapper, scheduler, end = setup()
        before = set(ledger.free_pages)
        wrapper.commit_completed_loads([False])
        self.assertEqual(ledger.free_pages, before)
        cache.cache_unfinished_req(req)
        self.assertEqual(ledger.tree_pages, ledger.existing)
        cache.cache_finished_req(req, kv_len_to_handle=end)
        self.assert_consistent(ledger)
        self.assertEqual(ledger.tree_pages, ledger.existing)

    def test_success_before_publication_still_caches_and_reuses_prefix(self):
        ledger, req, cache, wrapper, scheduler, end = setup()
        wrapper.commit_completed_loads([True])
        scheduler.process_prefill_chunk(None, NS(batch_is_full=False))
        self.assertEqual(cache.match_prefix(NS()).device_indices, ledger.row)
        cache.cache_finished_req(req, is_insert=False, kv_len_to_handle=end)
        self.assert_consistent(ledger)

    def test_finished_request_cannot_free_or_publish_pending_load(self):
        for insert in (False, True):
            with self.subTest(insert=insert):
                ledger, req, cache, wrapper, scheduler, end = setup()
                before = set(ledger.free_pages)
                with self.assertRaisesRegex(RuntimeError, "pending external"):
                    cache.cache_finished_req(
                        req, is_insert=insert, kv_len_to_handle=end
                    )
                self.assertEqual(ledger.free_pages, before)
                self.assertEqual(ledger.tree_pages, ledger.existing)

    def test_pending_finish_remains_retryable_after_load_failure(self):
        ledger, req, cache, wrapper, _, end = setup()
        req.external_kv_abort_requested = True
        req.external_kv_cleanup_steps = {}

        def release():
            return cleanup.run_cleanup_step(
                req,
                "kv.cache",
                lambda: cache.cache_finished_req(req, kv_len_to_handle=end),
            )

        with self.assertRaises(cleanup.RetryableCleanupError):
            release()
        self.assertEqual(req.external_kv_cleanup_steps, {})
        wrapper.commit_completed_loads([False])
        release()
        release()
        self.assertEqual(req.external_kv_cleanup_steps["kv.cache"][0], "done")
        self.assert_consistent(ledger)

    def test_one_rank_failure_retains_request_ownership_on_every_rank(self):
        # Deterministic reduced verdict; actual collective identity/ordering is
        # covered separately by test_unified_cache_linker_collectives.py.
        ranks = [setup() for _ in range(4)]
        for ledger, req, cache, wrapper, scheduler, end in ranks:
            scheduler.process_prefill_chunk(None, NS(batch_is_full=False))
        verdict = all([True, True, False, True])
        for ledger, req, cache, wrapper, scheduler, end in ranks:
            before = set(ledger.free_pages)
            self.assertEqual(wrapper.commit_completed_loads([verdict]), [req.rid])
            self.assertEqual(ledger.free_pages, before)
            cache.cache_finished_req(req, is_insert=False, kv_len_to_handle=end)
            self.assert_consistent(ledger)

    def test_abort_waits_for_storage_forward_and_sender_before_row_release(self):
        ledger, req, cache, wrapper, _, end = setup()
        scheduler = lifecycle(req, cache, end)
        before = set(ledger.free_pages)

        def abort(forward=True, agreed=False):
            return scheduler.abort_external_kv_request(
                req,
                forward_drained=forward,
                sender_terminal=True,
                inflight_drain_agreed=agreed,
            )

        self.assertFalse(abort())  # storage worker has not completed
        self.assertEqual(ledger.free_pages, before)
        wrapper.commit_completed_loads([False])
        self.assertFalse(abort(forward=False))
        self.assertEqual(ledger.free_pages, before)
        req.disagg_kv_sender.drained = False
        self.assertFalse(abort())
        self.assertEqual(ledger.free_pages, before)
        req.disagg_kv_sender.drained = True
        self.assertFalse(abort())  # local drain alone cannot release the row
        self.assertEqual(ledger.free_pages, before)
        self.assertTrue(abort(agreed=True))
        self.assertTrue(abort(agreed=True))  # idempotent retry
        self.assertIsNone(req.req_pool_idx)
        self.assert_consistent(ledger)

    def test_terminal_sender_waits_for_late_storage_success(self):
        ledger, req, cache, wrapper, _, end = setup()
        scheduler = lifecycle(req, cache, end)
        before = set(ledger.free_pages)
        self.assertEqual(scheduler.process_disagg_prefill_inflight_queue(), [])
        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])
        self.assertFalse(scheduler.output)
        self.assertEqual(ledger.free_pages, before)
        wrapper.commit_completed_loads([True])
        self.assertEqual(scheduler.process_disagg_prefill_inflight_queue(), [req])
        self.assertEqual(scheduler.output, [req])
        self.assertTrue(req.disagg_kv_sender.cleared)
        self.assert_consistent(ledger)

    def test_transfer_failure_starts_abort_while_storage_is_pending(self):
        ledger, req, cache, wrapper, _, end = setup()
        scheduler = lifecycle(req, cache, end)
        req.disagg_kv_sender.status = scope["KVPoll"].Failed
        before = set(ledger.free_pages)
        scheduler.process_disagg_prefill_inflight_queue()
        self.assertTrue(req.external_kv_abort_requested)
        self.assertFalse(req.external_kv_cleanup_done)
        self.assertEqual(ledger.free_pages, before)
        wrapper.commit_completed_loads([False])
        scheduler.process_disagg_prefill_inflight_queue()
        self.assertFalse(req.external_kv_cleanup_done)
        scheduler.process_disagg_prefill_inflight_queue()
        self.assertTrue(req.external_kv_cleanup_done)
        self.assertIsInstance(req.finished_reason, AbortReason)
        self.assert_consistent(ledger)

    def test_late_storage_failure_aborts_without_another_forward_result(self):
        ledger, req, cache, wrapper, _, end = setup()
        scheduler = lifecycle(req, cache, end)
        scheduler.process_disagg_prefill_inflight_queue()
        wrapper.commit_completed_loads([False])
        scheduler.process_disagg_prefill_inflight_queue()
        self.assertFalse(req.external_kv_cleanup_done)
        scheduler.process_disagg_prefill_inflight_queue()
        self.assertIsInstance(req.finished_reason, AbortReason)
        self.assertTrue(req.external_kv_cleanup_done)
        self.assertEqual(scheduler.output, [req])
        self.assertEqual(ledger.tree_pages, ledger.existing)
        self.assert_consistent(ledger)
        scheduler.process_disagg_prefill_inflight_queue()
        self.assertFalse(scheduler.disagg_prefill_inflight_queue)
        self.assertEqual(scheduler.output, [req])

    def test_retract_clears_previous_drain_ownership(self):
        _, req, cache, _, _, end = setup()
        lifecycle(req, cache, end)
        req.kv = None
        req.prefill_transfer_may_be_active = True
        req.external_kv_source_drained = True
        ReqLifecycle.reset_for_retract(req)
        self.assertFalse(req.prefill_transfer_may_be_active)
        self.assertFalse(req.external_kv_source_drained)

    def test_optimistic_yield_defers_requeue_until_storage_verdict(self):
        for success in (False, True):
            with self.subTest(success=success):
                ledger, req, cache, wrapper, _, end = setup()
                scheduler = lifecycle(req, cache, end)
                scheduler.chunked_req = req
                scheduler.disagg_prefill_inflight_queue = []
                before = set(ledger.free_pages)
                scheduler.optimistic_release_and_requeue(req)
                scheduler.optimistic_release_and_requeue(req)
                self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])
                self.assertFalse(scheduler.waiting_queue)
                self.assertIsNone(scheduler.chunked_req)
                self.assertEqual(ledger.free_pages, before)
                wrapper.commit_completed_loads([success])
                scheduler.process_disagg_prefill_inflight_queue()
                if not success:
                    scheduler.process_disagg_prefill_inflight_queue()
                    scheduler.process_disagg_prefill_inflight_queue()
                self.assertEqual(scheduler.waiting_queue, [req] if success else [])
                if success:
                    self.assertFalse(req.external_kv_requeue_pending)
                    self.assertFalse(scheduler.output)
                else:
                    self.assertIsInstance(req.finished_reason, AbortReason)
                self.assert_consistent(ledger)


if __name__ == "__main__":
    unittest.main()
