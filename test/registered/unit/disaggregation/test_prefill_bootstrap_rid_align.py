"""Regression for #37909 with real CPU/Gloo and the release bootstrap queue."""

import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from test_collective_timeout import UTILS, load_collective_helpers
from test_external_kv_abort_drain import PREFILL, KVPoll, load_methods, register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def run_rank(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    try:
        groups = {}
        for ranks in ([0, 1], [2, 3], [0, 2], [1, 3], [0], [1], [2], [3]):
            group = dist.new_group(ranks, timeout=timedelta(seconds=15))
            if rank in ranks:
                groups[tuple(ranks)] = group
        tp = groups[(0, 1) if rank < 2 else (2, 3)]
        cp = groups[(0, 2) if rank % 2 == 0 else (1, 3)]
        single = groups[(rank,)]
        # Run the real poll, timeout, resource vote and queue methods without
        # importing model kernels. Stub only request creation and allocation.
        env = load_collective_helpers()
        poll = KVPoll
        env.update(
            _is_hcu=True,
            torch=torch,
            dist=dist,
            KVPoll=poll,
            json=json,
            should_force_retry=lambda req: req.rid == "force",
            get_disagg=lambda: SimpleNamespace(
                optimistic_prefill_attempts=1, optimistic_pd=None
            ),
        )
        env["envs"].SGLANG_TEST_DISAGG_FAILURE_PROB = SimpleNamespace(get=lambda: 0)
        names = [
            "poll_and_all_reduce_pp",
            "poll_and_all_reduce",
            "poll_and_all_reduce_attn_cp_tp_group",
            "_poll_with_failure_injection",
            "_all_reduce_polls",
        ]
        functions = load_methods(UTILS, names, env)
        env.update({name: getattr(functions, name) for name in names})
        methods = [
            "pop_bootstrapped",
            "_pop_bootstrapped_hcu_pp",
            "can_prefill_before_bootstrap",
            "_aligned_bootstrap_requests",
            "_get_consensus_bootstrap_resource_ready",
            "_probe_bootstrap_ready",
        ]
        cls = load_methods(PREFILL, methods, env, class_name="PrefillBootstrapQueue")

        def queue(rids, tp_group=tp, cp_group=cp, credits=32):
            q = cls()
            q.pp_size = 1
            q.scheduler = SimpleNamespace(
                attn_tp_cpu_group=tp_group,
                attn_cp_cpu_group=cp_group,
                handle_bootstrap_failure=Mock(),
                processed_tokens_counter=0,
            )
            q.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
                available_size=lambda: credits
            )
            q.kv_manager = SimpleNamespace(
                req_to_pd_hidden_meta={}, req_to_decode_prefix_len={}
            )
            q.ensure_metadata_buffer = Mock(return_value=True)
            q.finalize_bootstrap = Mock(return_value=True)
            q._requires_pd_hidden_transfer = lambda req: False
            q.queue = []
            for rid in rids:
                state = poll.Bootstrapping if rid == "opt" else poll.WaitingForInput
                if rid == "fail" and rank == 3:
                    state = poll.Failed
                q.queue.append(
                    SimpleNamespace(
                        rid=rid,
                        bootstrap_room=rid,
                        metadata_buffer_index=-1,
                        pending_bootstrap=True,
                        prefill_attempt_count=0,
                        is_retracted=False,
                        time_stats=SimpleNamespace(set_wait_queue_entry_time=Mock()),
                        disagg_kv_sender=SimpleNamespace(poll=Mock(return_value=state)),
                    )
                )
            return q

        check = unittest.TestCase()

        def pop(q):
            good, failed = q.pop_bootstrapped(return_failed_reqs=True)
            return [r.rid for r in good], [r.rid for r in failed]

        for local in ([], [] if rank == 2 else ["only"], [str(rank)]):
            q = queue(local)
            check.assertEqual(pop(q), ([], []))
            check.assertEqual([r.rid for r in q.queue], local)
            for req in q.queue:
                req.disagg_kv_sender.poll.assert_not_called()

        # 8 vs 1; exercise each axis independently as well as the 2x2 mesh.
        for tp_group, cp_group, wide in (
            (tp, single, rank % 2 == 0),
            (single, cp, rank < 2),
            (tp, cp, rank == 0),
        ):
            extra = [f"local-{i}" for i in range(7)] if wide else []
            q = queue(extra + ["shared"], tp_group, cp_group)
            check.assertEqual(pop(q), (["shared"], []))
            check.assertEqual([r.rid for r in q.queue], extra)
            # The lagging ranks subsequently receive the remaining RIDs.
            if not wide:
                q.queue.extend(queue([f"local-{i}" for i in range(7)]).queue)
            check.assertEqual(pop(q), ([f"local-{i}" for i in range(7)], []))

        # Same length, different order and membership. The first rank's FIFO
        # order drives the next model batch as well as the resource collectives.
        local = (
            ["z", str(rank), "fail", "a"]
            if rank == 0
            else ["a", "fail", str(rank), "z"]
        )
        q = queue(local)
        if rank == 3:
            q.kv_manager.req_to_decode_prefix_len = {"z": 256, "a": 512}
        check.assertEqual(pop(q), (["z", "a"], ["fail"]))
        check.assertEqual([r.rid for r in q.queue], [str(rank)])
        check.assertEqual(q.kv_manager.req_to_decode_prefix_len, {"z": 256, "a": 512})

        for rid in ("normal", "opt", "force"):
            q = queue([rid], credits=0 if rank == 1 else 1)
            check.assertEqual(pop(q), ([], []))
            q.ensure_metadata_buffer.assert_not_called()
            q.finalize_bootstrap.assert_not_called()
            check.assertEqual(len(q.queue), 1)

        # All four processes must agree on admission even with zero legacy
        # attempts, including a single remote rank short of metadata credits.
        env["get_disagg"] = lambda: SimpleNamespace(
            optimistic_prefill_attempts=0, optimistic_pd="end"
        )
        env["optimistic_pd"] = SimpleNamespace(
            real_request=lambda req: True, can_start_locally=lambda queue, req: True
        )
        q = queue(["opt"], credits=0 if rank == 3 else 1)
        check.assertEqual(pop(q), ([], []))
        q.req_to_metadata_buffer_idx_allocator.available_size = lambda: 1
        check.assertEqual(pop(q), (["opt"], []))

        # A registered peer gets the last metadata row, even behind a new P.
        q = queue(["opt", "registered"], credits=1)
        q.scheduler.optimistic_pd = "end"
        check.assertEqual(pop(q), (["registered"], []))
        check.assertEqual([req.rid for req in q.queue], ["opt"])
        q.queue[0].is_retracted = True
        check.assertEqual(pop(q), ([], []))
        q.queue[0].disagg_kv_sender.poll.return_value = poll.WaitingForInput
        check.assertEqual(pop(q), (["opt"], []))

        # Only one rank is out of rows. One different rank still has a writer
        # for A, so all four ranks must skip A and yield B exactly once.
        env["is_aborted"] = lambda req: False
        scheduler = load_methods(PREFILL, ["_yield_parked_prefill"], env)()
        scheduler.attn_tp_cpu_group, scheduler.attn_cp_cpu_group = tp, cp
        scheduler.req_to_token_pool = SimpleNamespace(
            available_size=lambda: int(rank != 1)
        )
        scheduler.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=lambda: 1
        )
        scheduler.disagg_prefill_bootstrap_queue = q
        scheduler._prefill_release_pending = False
        scheduler.optimistic_release_and_requeue = Mock()
        parked = [
            SimpleNamespace(
                rid=rid,
                pending_bootstrap=True,
                output_ids=[7],
                prefill_transfer_may_be_active=False,
                external_kv_abort_requested=False,
                external_kv_load_pending=(rank == 2 and rid == "A"),
                external_kv_requeue_pending=False,
            )
            for rid in ("A", "B", "C")
        ]
        scheduler.disagg_prefill_inflight_queue = parked

        def yield_once():
            live = parked.copy()
            scheduler._yield_parked_prefill([poll.Bootstrapping] * 3, live)
            return [req.rid for req in live]

        scheduler.waiting_queue = [SimpleNamespace(pending_bootstrap=True)]
        check.assertEqual(yield_once(), ["A", "B", "C"])
        scheduler.waiting_queue[0].pending_bootstrap = False
        scheduler._prefill_release_pending = rank == 3
        check.assertEqual(yield_once(), ["A", "B", "C"])
        scheduler._prefill_release_pending = False
        check.assertEqual(yield_once(), ["A", "C"])
        scheduler.optimistic_release_and_requeue.assert_called_once_with(
            parked[1], wait_for_decode=True
        )
        scheduler.waiting_queue.clear()
        q = queue(["registered"], credits=int(rank != 2))
        q.scheduler.optimistic_pd = "end"
        check.assertEqual(pop(q), ([], []))
        check.assertTrue(q.registered_waiter_blocked)
        scheduler.disagg_prefill_bootstrap_queue = q
        scheduler.req_to_metadata_buffer_idx_allocator = (
            q.req_to_metadata_buffer_idx_allocator
        )
        check.assertEqual(yield_once(), ["A", "C"])

        q = queue(["dup", "dup"] if rank == 1 else ["dup"])
        with check.assertRaisesRegex(
            env["DisaggregationCollectiveError"], "Duplicate RID"
        ):
            pop(q)
        q = queue(["b", "a"], single, single)
        check.assertIs(q._aligned_bootstrap_requests(), q.queue)
        check.assertEqual(pop(q), (["b", "a"], []))
        q = queue(["b", "a"])
        q.pp_size = 2
        q._aligned_bootstrap_requests = Mock(
            side_effect=AssertionError("PP uses its own consensus")
        )
        good, failed = q.pop_bootstrapped(True, pp_good_rids=["b"], pp_bad_rids=["a"])
        check.assertEqual([req.rid for req in good], ["b"])
        check.assertEqual([req.rid for req in failed], ["a"])
    finally:
        dist.destroy_process_group()


class TestPrefillBootstrapRIDAlign(unittest.TestCase):
    def test_attention_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = (Path(tmp) / "store").as_uri()
            mp.spawn(run_rank, args=(rendezvous,), nprocs=4, join=True)


if __name__ == "__main__":
    unittest.main()
