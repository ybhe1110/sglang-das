"""L3 publication/release invariants for the refactored request-row lifecycle.

Run production method bodies with a page ledger and a controllable storage
completion. The 0.5.22 scheduler already waits before returning run_batch;
these regressions also protect direct/checkpoint/cancellation entry points.
Only tensor, native storage, allocator and tree storage boundaries are modeled.
They do not establish native DMA or real distributed-collective guarantees.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
import subprocess
import sys
import unittest
import zlib
from array import array
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, Lock
from types import SimpleNamespace as NS
from typing import NamedTuple
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[4]
SRT = ROOT / "python/sglang/srt"


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


register_cpu_ci = module_from_file(
    "publication_ci", ROOT / "python/sglang/test/ci/ci_register.py"
).register_cpu_ci
register_cpu_ci(est_time=3, suite="base-a-test-cpu")
cleanup = module_from_file("publication_cleanup", SRT / "mem_cache/cleanup.py")
abort_helpers = module_from_file(
    "publication_abort_helpers",
    ROOT / "test/registered/unit/disaggregation/test_external_kv_abort_drain.py",
)


class Indices(list):
    def __getitem__(self, index):
        value = super().__getitem__(index)
        return Indices(value) if isinstance(index, slice) else value

    def to(self, *args, **kwargs):
        return Indices(self)

    def tolist(self):
        return list(self)

    def item(self):
        assert len(self) == 1
        return self[0]


class Key:
    def __init__(self, values, *args, **kwargs):
        self.values = list(values)

    def __len__(self):
        return len(self.values)

    def page_aligned(self, page):
        return Key(self.values[: len(self) // page * page])


scope = dict(
    NamedTuple=NamedTuple,
    logger=logging.getLogger(__name__),
    zlib=zlib,
    _LOAD_PHASE=0x4C4F4144,
    _collective_error=RuntimeError,
    RetryableCleanupError=cleanup.RetryableCleanupError,
    run_cleanup_step=cleanup.run_cleanup_step,
    torch=NS(
        int="int",
        int64="int64",
        tensor=lambda x, **kw: Indices(x),
        distributed=NS(ReduceOp=NS(MIN="min")),
    ),
    RadixKey=Key,
    InsertParams=NS,
    envs=NS(
        SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=NS(get=lambda: False),
        SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=NS(get=lambda: False),
        SGLANG_TEST_MAX_RETRY=NS(get=lambda: 0),
    ),
    get_spec=lambda: NS(speculative_algorithm=None),
    get_serving=lambda: NS(strip_thinking_cache=False),
    ceil_align=lambda x, page: (x + page - 1) // page * page,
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
    assert len(nodes) == len(names), (rel, klass, names)
    for node in nodes:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = [
                d
                for d in node.decorator_list
                if isinstance(d, ast.Name) and d.id in ("staticmethod", "classmethod")
            ]
    if klass:
        parent.body, parent.bases = nodes, []
        nodes = [parent]
    body = [
        ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        ),
        *nodes,
    ]
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
            str(path),
            "exec",
        ),
        scope,
    )
    return scope[klass] if klass else None


extract(
    "mem_cache/common.py",
    None,
    [
        "checkpoint_kv_cache",
        "release_kv_cache",
        "_release_aborted_kv_cache",
        "_release_overallocated_kv_indices",
        "_release_donated_swa_slots",
    ],
)
Cache = extract(
    "mem_cache/unified_radix_cache.py",
    "UnifiedRadixCache",
    [
        "checkpoint",
        "checkpoint_into_tree",
        "claim_kv_row",
        "on_release",
    ],
)
linker_path = "mem_cache/unified_cache/unified_cache_linker.py"
extract(linker_path, None, ["_PrivateLoad", "ExternalLinkerCleanupError"])
Wrapper = extract(
    linker_path,
    "UnifiedCacheLinkerWrapper",
    [
        "_cp_load_eviction_agrees",
        "_build_load_transfers",
        "finish_loads",
        "_preflight_inflight_loads",
        "release_request",
        "_raise_if_cleanup_quarantined",
        "_abort_private_load",
        "_update_load",
        "_abort_transfers_with_quarantine",
    ],
)
Prefill = extract(
    "disaggregation/prefill.py",
    "SchedulerDisaggregationPrefillMixin",
    [
        "optimistic_release_and_requeue",
    ],
)
extract("disaggregation/prefill.py", None, ["_uses_write_through_cache"])
Req = extract("managers/schedule_batch.py", "Req", ["reset_for_retract"])
scope.update(
    unittest=unittest,
    subprocess=subprocess,
    _wait_for_gpu_idle_in_ci=lambda: None,
    retry=lambda func, **kwargs: func(),
    is_in_ci=lambda: False,
)
extract("../test/test_utils.py", None, ["CustomTestCase"])
CustomTestCase = scope["CustomTestCase"]


class Ledger:
    page_size = 256
    total_pages = 1342464 // 256

    def __init__(self):
        self.existing = set(range(1, 5123))
        self.tree = set(self.existing)
        self.free = set(range(5123, self.total_pages + 1))
        self.protected = set()

    def alloc(self, pages):
        selected = sorted(self.free)[:pages]
        self.free.difference_update(selected)
        return Indices(page * 256 + i for page in selected for i in range(256))

    def release(self, indices):
        pages = {i // 256 for i in indices}
        assert not pages & self.free, "duplicate free"
        self.free.update(pages)

    def delta(self):
        return (len(self.tree) + len(self.free) - self.total_pages) * 256


class Rows:
    def __init__(self, row):
        self.row = row
        self.req_to_token = self

    def __getitem__(self, key):
        return self.row[key[1]]

    def write(self, key, value):
        self.row[key[1]] = value

    def free(self, req):
        req.kv.req_pool_idx = None


def setup(local_success=False, reduced_success=None):
    ledger = Ledger()
    private = ledger.alloc(35)
    row = Indices(private + ledger.alloc(64))
    end = len(row)
    kv = NS(
        cache_protected_len=0,
        cache_inserted_len=0,
        req_pool_idx=0,
        kv_allocated_len=end,
        holds_kv=True,
        holds_mamba=False,
        is_kv_released=False,
    )

    def mark_released():
        kv.holds_kv = False
        kv.is_kv_released = True

    kv.mark_kv_released = mark_released
    req = NS(
        rid="private",
        kv=kv,
        prefix_len=len(private),
        extend_end=end,
        full_untruncated_fill_ids=list(range(end)),
        origin_input_ids=list(range(end)),
        skip_radix_cache_insert=False,
        allow_radix_cache_insert_once=False,
        external_kv_load_pending=True,
        external_kv_load_failed=False,
        external_kv_requeue_pending=False,
        external_kv_abort_requested=False,
        external_kv_cleanup_steps={},
        lock="root",
        priority=0,
        session_id=None,
        kv_rotation_base=None,
        extra_key=None,
        cache_salt=None,
        finished=lambda: False,
        owned_kv_len=lambda: end,
        refresh_fill_ids=lambda: None,
    )
    cache = Cache()
    cache.disable = False
    cache.enable_session_radix_cache = False
    cache.cache_controller = None
    cache._components_tuple = ()
    cache.page_size = 256
    cache.supports_mamba = lambda: False
    cache.tree_core = NS(is_eagle=False)
    cache.req_to_token_pool = Rows(row)
    cache.token_to_kv_pool_allocator = ledger
    cache.session = NS(
        try_checkpoint=lambda *a, **kw: False, try_cache_finished_req=lambda *a: False
    )
    cache.free_kv_row = lambda kv, ranges: [
        ledger.release(row[lo:hi]) for lo, hi in ranges
    ]

    def insert(params):
        ledger.tree.update(i // 256 for i in params.value)
        return NS(prefix_len=0, last_device_node="leaf", rotation_tail_declined=False)

    cache.insert = insert
    cache.path_device_indices = lambda node: Indices(row)
    cache.unlock = lambda lock: ledger.protected.clear()

    def lock(node, **kwargs):
        ledger.protected.update(i // 256 for i in row)
        return node

    cache.lock = lock
    wrapper = Wrapper()
    wrapper.cache = cache
    wrapper.inflight_load_rids = [req.rid]
    wrapper.inflight_load_index = 1
    wrapper.private_load_indices = {req.rid: private}
    wrapper.private_loads = {
        req.rid: scope["_PrivateLoad"](req, 0, len(private), [], bound=True)
    }
    wrapper.cleanup_quarantine = {}
    wrapper.cancel_waiting_queue_prefetch = lambda rid: None
    wrapper.cache_linker = NS(
        finish_layer_wise_loading=lambda index: local_success,
        cancel_queued_load=lambda rid: True,
    )

    def reduce(tensor, op):
        if len(tensor) == 1 and reduced_success is not None:
            tensor[0] = int(reduced_success)

    cache._all_reduce_attn_groups = reduce
    return ledger, req, cache, wrapper


class TestExternalLoadPublication(CustomTestCase):
    def assert_consistent(self, ledger):
        self.assertEqual(ledger.delta(), 0)
        self.assertFalse(ledger.tree & ledger.free)

    def test_cp8_skew_must_not_evict_a_prefix_on_only_seven_ranks(self):
        # A 302-page private L3 load can evict a different, reusable 302-page
        # prefix. The old post-construction vote could not undo that eviction.
        full = extract(
            "mem_cache/unified_cache/components/full.py",
            "FullComponent",
            ["_full_allocator", "build_external_linker_transfer"],
        )
        pending = []
        lock = Lock()

        def reduce():
            result = list(map(min, zip(*pending, strict=True)))
            for tensor in pending:
                tensor[:] = result
            pending.clear()

        barrier = Barrier(8, action=reduce)

        def vote(tensor, op):
            with lock:
                pending.append(tensor)
            barrier.wait(timeout=10)

        page = 256
        total = 302 * page

        def run(rank, case):
            free = total if case == "full" and rank == 7 else 0
            if case == "spare":
                free = total + rank * page
            hit = 78336

            def evict(params):
                nonlocal free, hit
                free += params.num_tokens
                hit -= params.num_tokens

            allocator = NS(
                available_size=lambda: free,
                alloc=lambda n: Indices([n]) if n <= free else None,
            )
            cache = NS(
                page_size=page,
                is_swa_enabled=False,
                token_to_kv_pool_allocator=allocator,
                attn_cp_group=NS(size=lambda: 8, rank=lambda: rank),
                evict=evict,
                full_evictable_size=lambda: total,
                _all_reduce_attn_groups=vote,
            )
            if case in ("swa", "skip_swa"):
                cache.is_swa_enabled = True
                cache.components = {"swa": NS(sliding_window_size=page + 1)}
                cache.swa_evictable_size = lambda: 2 * page
                cache.token_to_kv_pool_allocator = NS(
                    full_attn_allocator=allocator,
                    swa_attn_allocator=NS(
                        available_size=lambda: 2 * page if rank == 7 else page
                    ),
                )
            if case == "error" and rank == 7:
                allocator.available_size = Mock(
                    side_effect=ValueError("cannot read pool")
                )
            component = full()
            component.cache = cache
            linker = Wrapper()
            linker.cache = cache
            linker._components = (component,)
            linker._skip_swa = case == "skip_swa"
            _, built, error = linker._build_load_transfers(NS(rid="load"), range(302))
            if case == "error":
                self.assertRegex(str(error), "budget check failed")
            elif error is not None:
                raise error
            return hit, built

        with patch.dict(
            scope,
            ComponentType=NS(SWA="swa"),
            EvictParams=NS,
            PoolTransfer=NS,
            PoolName=NS(KV="kv"),
            LinkerTransferPhase=NS(LOAD=1, LOOKUP=2, OFFLOAD=3),
        ):
            with ThreadPoolExecutor(8) as pool:
                for case, expected in (
                    ("full", (78336, False)),
                    ("swa", (78336, False)),
                    ("error", (78336, False)),
                    ("aligned", (1024, True)),
                    ("skip_swa", (1024, True)),
                    ("spare", (78336, True)),
                ):
                    with self.subTest(case=case):
                        results = list(pool.map(lambda i: run(i, case), range(8)))
                        self.assertEqual(results, [expected] * 8)

    def test_pending_chunk_advances_own_prefix_without_sharing(self):
        ledger, req, cache, _ = setup()
        req.allow_radix_cache_insert_once = True
        scope["checkpoint_kv_cache"](req, cache)
        self.assertEqual(req.prefix_len, req.extend_end)
        self.assertEqual(req.kv.cache_protected_len, 0)
        self.assertEqual(ledger.tree, ledger.existing)

    def test_direct_checkpoint_entries_cannot_publish_pending_or_failed_pages(self):
        for failed in (False, True):
            for method in ("checkpoint", "checkpoint_into_tree"):
                with self.subTest(failed=failed, method=method):
                    ledger, req, cache, _ = setup()
                    req.external_kv_load_pending = not failed
                    req.external_kv_load_failed = failed
                    getattr(cache, method)(req, up_to=req.extend_end)
                    self.assertEqual(ledger.tree, ledger.existing)
                    self.assertEqual(req.kv.cache_protected_len, 0)

    def test_waiting_native_completion_cannot_publish_then_failed_row_is_freed(self):
        ledger, req, cache, wrapper = setup()
        completion, entered = Future(), Event()

        def finish(index):
            entered.set()
            return completion.result(timeout=5)

        wrapper.cache_linker.finish_layer_wise_loading = finish
        with ThreadPoolExecutor(1) as executor:
            result = executor.submit(wrapper.finish_loads)
            try:
                self.assertTrue(entered.wait(timeout=5))
                self.assertFalse(result.done())
                scope["checkpoint_kv_cache"](req, cache)
                self.assertEqual(ledger.tree, ledger.existing)
            finally:
                completion.set_result(False)
            self.assertEqual(result.result(timeout=5), [req.rid])
        self.assertFalse(req.external_kv_load_pending)
        self.assertTrue(req.external_kv_load_failed)
        scope["release_kv_cache"](req, cache, checkpoint=True)
        self.assertFalse(req.kv.holds_kv)
        self.assert_consistent(ledger)
        self.assertEqual(ledger.tree, ledger.existing)

    def test_pending_release_and_session_claim_have_no_ownership_side_effects(self):
        for aborted in (False, True):
            ledger, req, cache, _ = setup()
            req.external_kv_abort_requested = aborted
            before = set(ledger.free)
            with self.assertRaises(cleanup.RetryableCleanupError):
                scope["release_kv_cache"](req, cache, checkpoint=True)
            with self.assertRaises(cleanup.RetryableCleanupError):
                cache.claim_kv_row(req)
            self.assertEqual(ledger.free, before)
            self.assertTrue(req.kv.holds_kv)
            self.assertEqual(req.external_kv_cleanup_steps, {})

    def test_success_still_publishes_reusable_prefix(self):
        ledger, req, cache, wrapper = setup(True)
        self.assertEqual(wrapper.finish_loads(), [])
        self.assertFalse(req.external_kv_load_pending)
        scope["checkpoint_kv_cache"](req, cache)
        self.assertEqual(req.kv.cache_protected_len, req.extend_end)
        self.assertGreater(len(ledger.tree), len(ledger.existing))
        scope["release_kv_cache"](req, cache, checkpoint=False)
        self.assert_consistent(ledger)

    def test_abort_release_retries_after_verdict_without_duplicate_free(self):
        ledger, req, cache, wrapper = setup()
        req.external_kv_abort_requested = True
        with self.assertRaises(cleanup.RetryableCleanupError):
            scope["_release_aborted_kv_cache"](req, cache, checkpoint=True)
        self.assertEqual(req.external_kv_cleanup_steps, {})
        wrapper.finish_loads()
        scope["release_kv_cache"](req, cache, checkpoint=True)
        scope["release_kv_cache"](req, cache, checkpoint=True)
        self.assertFalse(req.kv.holds_kv)
        self.assert_consistent(ledger)

    def test_failed_load_cannot_use_allow_once_or_session_adoption(self):
        ledger, req, cache, wrapper = setup()
        wrapper.finish_loads()
        req.allow_radix_cache_insert_once = True
        scope["checkpoint_kv_cache"](req, cache)
        cache.session.try_cache_finished_req = lambda req: True
        scope["release_kv_cache"](req, cache, checkpoint=True)
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(ledger.tree, ledger.existing)
        self.assert_consistent(ledger)

    def test_bound_cancel_retains_pages_for_request_cleanup(self):
        ledger, req, cache, wrapper = setup()
        before = set(ledger.free)
        wrapper.release_request(req.rid)
        wrapper.release_request(req.rid)
        self.assertFalse(req.external_kv_load_pending)
        self.assertTrue(req.external_kv_load_failed)
        self.assertEqual(ledger.free, before)
        scope["release_kv_cache"](req, cache, checkpoint=True)
        self.assert_consistent(ledger)

    def test_unbound_completion_keeps_descriptor_when_no_row_owner_exists(self):
        ledger, req, _, wrapper = setup(True)
        wrapper.private_loads[req.rid] = wrapper.private_loads[req.rid]._replace(
            bound=False
        )
        before = set(ledger.free)
        with self.assertRaisesRegex(RuntimeError, "no request-row owner"):
            wrapper.finish_loads()
        self.assertIn(req.rid, wrapper.private_loads)
        self.assertIn(req.rid, wrapper.private_load_indices)
        self.assertEqual(ledger.free, before)

    def test_one_rank_failure_prevents_publication_on_all_ranks(self):
        # Deterministic MIN verdict, not a native distributed runtime test.
        for local_success in (True, True, False, True):
            ledger, req, cache, wrapper = setup(local_success, reduced_success=False)
            wrapper.finish_loads()
            self.assertTrue(req.external_kv_load_failed)
            scope["checkpoint_kv_cache"](req, cache)
            scope["release_kv_cache"](req, cache, checkpoint=True)
            self.assertEqual(ledger.tree, ledger.existing)
            self.assert_consistent(ledger)

    def test_pending_optimistic_yield_keeps_exactly_one_retry_owner(self):
        ledger, req, cache, _ = setup()
        scheduler = Prefill()
        scheduler.chunked_req = req
        scheduler.tree_cache = cache
        scheduler.disagg_prefill_inflight_queue = []
        before = set(ledger.free)
        scheduler.optimistic_release_and_requeue(req)
        scheduler.optimistic_release_and_requeue(req)
        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])
        self.assertIsNone(scheduler.chunked_req)
        self.assertTrue(req.external_kv_requeue_pending)
        self.assertTrue(req.kv.holds_kv)
        self.assertEqual(ledger.free, before)

    def test_partial_release_defers_direct_optimistic_yield(self):
        """Chunk/result callers retain the row while a peer retries cleanup."""
        ledger, req, cache, wrapper = setup(local_success=True)
        wrapper.finish_loads()
        req.skip_radix_cache_insert = True
        req.retraction_count = req.prefill_attempt_count = 0
        req.input_embeds = None
        req.reset_for_retract = lambda: Req.reset_for_retract(req)
        req.advance_cache_request_handle = lambda: None
        req.time_stats = NS(
            reset_prefill_retry_time=lambda: None,
            set_wait_queue_entry_time=lambda: None,
        )
        scheduler = Prefill()
        scheduler.chunked_req = req
        scheduler.tree_cache = cache
        scheduler.disagg_prefill_inflight_queue = []
        scheduler.waiting_queue = []
        scheduler.processed_tokens_counter = 0
        scheduler.metrics_reporter = NS(enable_metrics=False)
        scheduler.clear_pending_chunk_send = lambda req: None
        scheduler._release_aborted_request = lambda req: wrapper.release_request(
            req.rid
        )
        scheduler._prefill_release_pending = True
        before = set(ledger.free)
        with patch.dict(
            scope,
            array=array,
            get_disagg=lambda: NS(
                optimistic_prefill_attempts=3,
                disaggregation_decode_allocation_policy="prefill_complete",
            ),
        ):
            scheduler.optimistic_release_and_requeue(req)
            self.assertTrue(req.kv.holds_kv)
            scheduler.optimistic_release_and_requeue(req)
            self.assertTrue(req.kv.holds_kv)
            self.assertEqual(ledger.free, before)
            self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])
            self.assertFalse(scheduler.waiting_queue)
            self.assertTrue(req.external_kv_requeue_pending)
            scheduler._prefill_release_pending = False
            scheduler.optimistic_release_and_requeue(req)
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(scheduler.waiting_queue, [req])
        self.assertFalse(req.external_kv_requeue_pending)
        self.assert_consistent(ledger)

    def test_retract_requires_fresh_drain_for_the_next_row(self):
        """A reused request must not inherit its previous sender's drain verdict."""
        helper = self.abort_fixture()
        req = helper.req
        req.retraction_count = 0
        req.input_embeds = None
        req.kv.holds_kv = False
        req.external_kv_source_drained = True
        req.prefill_transfer_may_be_active = True
        Req.reset_for_retract(req)
        self.assertFalse(req.prefill_transfer_may_be_active)
        self.assertFalse(req.external_kv_source_drained)
        req.kv.holds_kv = True
        self.assertFalse(helper.finalize(forward_drained=False, sender_terminal=False))
        self.assertFalse(req.external_kv_cleanup_done)
        self.assertTrue(req.kv.holds_kv)

    def abort_fixture(self, inflight=False):
        # Reuse the existing production-method loader and native sender boundary.
        # This suite adds storage ownership to its forward/source drain cases.
        helper = abort_helpers.TestAbortDrain()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        if inflight:
            cls = abort_helpers.load_methods(
                abort_helpers.PREFILL,
                ["process_disagg_prefill_inflight_queue"],
                helper.env,
            )
            helper.s.process_disagg_prefill_inflight_queue = (
                cls.process_disagg_prefill_inflight_queue.__get__(helper.s)
            )
            helper.env["all_reduce_min_flags"] = lambda flags, *args, **kw: flags
            helper.env["poll_and_all_reduce_attn_cp_tp_group"] = (
                lambda senders, *args: [s.poll() for s in senders]
            )
            helper.env["_QuarantinedKVSender"] = lambda: NS(
                poll=lambda: abort_helpers.KVPoll.Failed
            )
            helper.s.attn_cp_cpu_group = helper.s.attn_tp_cpu_group = None
            helper.s.disagg_prefill_inflight_queue = [helper.req]
            helper.s._external_kv_abort_rids.clear()
            helper.s._pending_chunked_abort_req = None
            helper.s.chunked_req = None
            helper.req.disagg_kv_sender.poll.return_value = abort_helpers.KVPoll.Success
        return helper

    def test_abort_does_not_vote_source_drained_while_storage_is_pending(self):
        helper = self.abort_fixture()
        helper.req.external_kv_load_pending = True
        self.assertFalse(helper.finalize())
        self.assertFalse(getattr(helper.req, "external_kv_source_drained", False))
        self.assertFalse(helper.req.external_kv_cleanup_done)
        self.assertFalse(helper.req.external_kv_cache_released)
        helper.req.external_kv_load_pending = False
        self.assertTrue(helper.finalize())
        self.assertTrue(helper.req.external_kv_cache_released)

    def test_sender_success_cannot_retire_pending_load(self):
        helper = self.abort_fixture(inflight=True)
        helper.req.external_kv_load_pending = True
        done = helper.s.process_disagg_prefill_inflight_queue()
        self.assertEqual(done, [])
        self.assertEqual(helper.s.disagg_prefill_inflight_queue, [helper.req])
        self.assertTrue(helper.req.kv.holds_kv)
        self.assertFalse(helper.req.external_kv_cache_released)

    def test_failed_load_in_queue_uses_existing_rank_agreed_abort_phases(self):
        helper = self.abort_fixture(inflight=True)
        helper.req.external_kv_load_pending = False
        helper.req.external_kv_load_failed = True
        helper.s.process_disagg_prefill_inflight_queue()
        self.assertTrue(helper.req.external_kv_abort_requested)
        self.assertTrue(helper.req.external_kv_source_drained)
        self.assertFalse(helper.req.external_kv_cache_released)
        helper.s.process_disagg_prefill_inflight_queue()
        self.assertTrue(helper.req.external_kv_cache_released)
        self.assertTrue(helper.req.external_kv_cleanup_done)
        # Retirement is a later MIN vote, separate from the release vote.
        helper.s.process_disagg_prefill_inflight_queue()
        self.assertFalse(helper.s.disagg_prefill_inflight_queue)


if __name__ == "__main__":
    unittest.main()
