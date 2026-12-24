"""CPU tests for the scheduler side of the direct-rank prefill ledger."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.rust_server.prefill_progress import PrefillProgress
from sglang.srt.rust_server.server import RustServer
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def request(rid, size=128):
    return Req(
        rid,
        "",
        [1] * size,
        SamplingParams(),
        bootstrap_host="127.0.0.1",
        bootstrap_room=1,
    )


def batch(step, *rows):
    return ScheduleBatch(
        reqs=[r for r, _, _ in rows],
        prefix_lens=[p for _, p, _ in rows],
        extend_lens=[n for _, _, n in rows],
        forward_mode=ForwardMode.EXTEND,
        forward_iter=step,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )


class TestPrefillProgress(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology(role="scheduler"))
        self.updates = []
        self.progress = PrefillProgress(self.updates.append)

    def test_scheduler_only_commits_after_prefill_result_processing(self):
        scheduler = Mock(
            disaggregation_mode=DisaggregationMode.PREFILL,
            scheduler_stage_metrics=None,
            optimistic_pd=None,
            pd_handoff_metrics=None,
            forward_ct=0,
            processed_tokens_counter=0,
            forward_sleep_time=None,
            scripted_scheduler_hook=None,
            rust_prefill_progress=self.progress,
            enable_fpm=False,
        )
        step = batch(0, (request("p"), 32, 64))
        # Stop immediately before the accelerator-specific transfer and forward.
        scheduler.prepare_disagg_prefill_transfer.side_effect = StopIteration
        with self.assertRaises(StopIteration):
            Scheduler.run_batch(scheduler, step)
        self.assertEqual(self.updates, [[("p", 0, 2, 96)]])
        pending = step.copy()
        scheduler.process_batch_result_disagg_prefill.side_effect = RuntimeError("copy")
        with self.assertRaisesRegex(RuntimeError, "copy"):
            Scheduler.process_batch_result(scheduler, pending, Mock())
        self.assertEqual(len(self.updates), 1)
        scheduler.process_batch_result_disagg_prefill.side_effect = None
        Scheduler.process_batch_result(scheduler, pending, Mock())
        self.assertEqual(self.updates[1:], [[("p", 0, 3, 32)]])

    def test_overlap_uses_launched_lengths_and_batches_every_rid(self):
        a, b = request("a"), request("b")
        first = batch(1, (a, 40, 32), (b, 0, 128))
        self.progress.begin(first)
        pending = first.copy()
        # CP's local view and a later overlap launch must not change the
        # completed chunk's global end. READY alone does not complete b.
        a.extend_end = 128
        b.prefill_ready_sent = True
        first.extend_lens[0] = 88
        final = batch(2, (a, 72, 56))
        self.progress.begin(final)
        self.assertEqual(self.updates, [[("a", 0, 2, 88), ("b", 0, 2, 128)]])
        self.progress.complete(pending)
        self.progress.complete(pending)
        self.assertEqual(self.updates[1:], [[("a", 0, 3, 56), ("b", 0, 3, 0)]])
        self.progress.complete(final)
        self.assertEqual(self.updates[2:], [[("a", 0, 4, 0)]])

    def test_retraction_invalidates_inflight_chunk_and_rematches(self):
        req = request("retry")
        old = batch(5, (req, 96, 32))
        self.progress.begin(old)
        scheduler = Mock(
            rust_prefill_progress=self.progress, _prefill_release_pending=False
        )
        scheduler.disagg_prefill_bootstrap_queue.queue = []
        req.skip_radix_cache_insert = True
        req.prefill_ready_sent = True
        mod = "sglang.srt.disaggregation.prefill"
        with (
            patch(f"{mod}._uses_write_through_cache", return_value=True),
            patch(f"{mod}.release_kv_cache"),
            patch(f"{mod}.maybe_release_metadata_buffer"),
        ):
            Scheduler.optimistic_release_and_requeue(
                scheduler, req, wait_for_decode=True
            )
        self.assertTrue(req.prefill_ready_sent)
        self.assertEqual(scheduler.disagg_prefill_bootstrap_queue.queue, [req])
        self.progress.complete(old)
        self.assertEqual(self.updates[-1], [("retry", 1, 0, 0)])
        scheduler.waiting_queue = []
        scheduler.disagg_prefill_bootstrap_queue.pop_bootstrapped.side_effect = [
            [],
            [req],
        ]
        Scheduler._admit_prefill_bootstrapped_reqs(scheduler)
        self.assertEqual(self.updates[-1], [("retry", 1, 0, 0)])
        Scheduler._admit_prefill_bootstrapped_reqs(scheduler)
        self.assertEqual(scheduler.waiting_queue, [req])
        new = batch(6, (req, 8, 32))
        self.progress.begin(new)
        self.progress.complete(new)
        self.assertEqual(
            self.updates,
            [
                [("retry", 0, 2, 32)],
                [("retry", 1, 0, 0)],
                [("retry", 1, 1, 128)],
                [("retry", 1, 2, 120)],
                [("retry", 1, 8, 88)],
            ],
        )

    def test_only_real_non_aborted_rows_advance(self):
        fake = request("fake")
        fake.bootstrap_host = FAKE_BOOTSTRAP_HOST
        health = request(HEALTH_CHECK_RID_PREFIX + "_1")
        aborted, failed, ok = request("abort"), request("failed"), request("ok")
        step = batch(
            2,
            (fake, 0, 32),
            (health, 0, 32),
            (request("idle"), 0, 0),
            (aborted, 0, 32),
            (failed, 0, 32),
            (ok, 0, 32),
        )
        self.progress.begin(step)
        aborted.to_finish = FINISH_ABORT()
        failed.external_kv_abort_requested = True
        self.progress.complete(step)
        self.assertEqual(
            self.updates,
            [
                [("abort", 0, 2, 128), ("failed", 0, 2, 128), ("ok", 0, 2, 128)],
                [("ok", 0, 4, 96)],
            ],
        )

    def test_missing_lengths_or_telemetry_failure_cannot_stop_inference(self):
        req = request("a")
        incomplete = batch(1, (req, 0, 32))
        incomplete.prefix_lens = []
        self.progress.begin(incomplete)
        self.progress.complete(incomplete)
        self.assertEqual(self.updates, [])
        update = Mock(side_effect=[RuntimeError("unavailable"), None])
        progress = PrefillProgress(update)
        step = batch(2, (req, 0, 32))
        with self.assertLogs(PrefillProgress.__module__, level="ERROR"):
            progress.begin(step)
        progress.complete(step)
        update.assert_called_with([("a", 0, 4, 96)])
        self.assertEqual(progress.pending_count, 0)

    def test_lost_final_chunk_recovers_without_a_new_forward(self):
        """A lost zero must be retried while waiting for D, even if P is idle."""
        req = request("last")
        step = batch(1, (req, 96, 32))
        update = Mock(side_effect=[None, RuntimeError("lost"), None])
        progress = PrefillProgress(update)
        progress.begin(step)
        with self.assertLogs(PrefillProgress.__module__, level="ERROR"):
            progress.complete(step)
        scheduler = SimpleNamespace(
            rust_prefill_progress=progress,
            disagg_prefill_bootstrap_queue=Mock(pop_bootstrapped=lambda: []),
            waiting_queue=[],
        )
        Scheduler._admit_prefill_bootstrapped_reqs(scheduler)
        self.assertEqual(update.call_args.args[0], [("last", 0, 3, 0)])
        self.assertEqual(update.call_count, 3)
        self.assertEqual(progress.pending_count, 0)
        self.assertEqual(progress.publish_failures, 1)

    def test_retry_retains_latest_epoch_and_preserves_overlap_match(self):
        """A failed match must not count a still-running first chunk as cached."""
        req = request("r")
        first = batch(1, (req, 32, 32))
        second = batch(2, (req, 64, 32))
        delivered = []
        offline = True

        def update(rows):
            if offline:
                raise RuntimeError("offline")
            delivered.extend(rows)

        progress = PrefillProgress(update)
        with self.assertLogs(PrefillProgress.__module__, level="ERROR"):
            progress.begin(first)
        progress.begin(second)
        offline = False
        progress.poll([])
        self.assertEqual(delivered, [("r", 0, 2, 96)])
        offline = True
        progress.complete(first)
        req.reset_for_retract()
        progress.requeued(req)
        progress.complete(second)
        self.assertEqual(progress.pending_count, 1)
        offline = False
        progress.poll([])
        self.assertEqual(delivered[1:], [("r", 1, 0, 128)])
        self.assertEqual(progress.pending_count, 0)

    def test_terminal_and_abort_retire_failed_updates_and_bound_outage(self):
        """Even persistent egress faults must not retain completed requests."""
        a, b, c = request("a"), request("b"), request("c")
        progress = PrefillProgress(Mock(side_effect=RuntimeError("unavailable")))
        server = RustServer(Mock(), 0)
        server.prefill_progress = progress
        with patch.object(progress, "_MAX_PENDING", 2):
            with self.assertLogs(PrefillProgress.__module__, level="ERROR"):
                progress.begin(batch(1, (a, 0, 16), (b, 0, 32), (c, 0, 64)))
            self.assertEqual(progress.pending_count, 2)
            self.assertEqual(progress.dropped_updates, 1)
            server.push_abort(b, {"type": "abort"})
            self.assertEqual(progress.pending_count, 1)
            c.to_finish = FINISH_ABORT()
            progress.poll([])
            self.assertEqual(progress.pending_count, 0)

    def test_terminal_frame_retires_only_finished_rids(self):
        """Partial output must not retire a peer's failed update."""
        a, b = request("a"), request("b")
        update = Mock(side_effect=[RuntimeError("offline"), None])
        progress = PrefillProgress(update)
        server = RustServer(Mock(), 0)
        server.prefill_progress = progress
        with self.assertLogs(PrefillProgress.__module__, level="ERROR"):
            progress.begin(batch(1, (a, 0, 32), (b, 64, 32)))
        server.push_generation(
            SimpleNamespace(
                rids=["a", "b"],
                finished_reasons=[{"type": "length", "length": 0}, None],
                output_ids=[array("q"), array("q")],
                prompt_tokens=[128, 128],
                cached_tokens=[0, 64],
                reasoning_tokens=[0, 0],
                input_token_logprobs_val=None,
                output_token_logprobs_val=None,
                input_top_logprobs_val=None,
                output_top_logprobs_val=None,
                input_token_ids_logprobs_val=None,
                output_token_ids_logprobs_val=None,
                output_hidden_states=None,
            )
        )
        self.assertEqual(progress.pending_count, 1)
        progress.poll([])
        self.assertEqual(update.call_args.args[0], [("b", 0, 2, 64)])
        self.assertEqual(progress.pending_count, 0)

    def test_idle_retry_is_bounded_and_fair(self):
        """A persistent failure cannot spin in the idle loop or starve a peer."""
        a, b = request("a"), request("b")
        update = Mock(
            side_effect=[RuntimeError("down"), RuntimeError("down"), None, None]
        )
        progress = PrefillProgress(update)
        with (
            patch.object(progress, "_RETRY_BATCH", 1),
            patch(PrefillProgress.__module__ + ".time") as clock,
            self.assertLogs(PrefillProgress.__module__, level="ERROR"),
        ):
            clock.monotonic.return_value = 10.0
            progress.begin(batch(1, (a, 0, 32), (b, 64, 32)))
            progress.poll([])
            progress.poll([])
            self.assertEqual(progress.pending_count, 2)
            self.assertEqual(update.call_count, 2)
            clock.monotonic.return_value = 11.0
            progress.poll([])
            self.assertEqual(update.call_args.args[0], [("b", 0, 2, 64)])
            clock.monotonic.return_value = 12.0
            progress.poll([])
            self.assertEqual(update.call_args.args[0], [("a", 0, 2, 128)])
            self.assertEqual(progress.pending_count, 0)

    def test_bad_row_does_not_break_another_request_or_forward(self):
        """Invalid metadata used to raise before the telemetry exception guard."""
        bad = request("bad")
        good = request("good")
        step = batch(
            2,
            (bad, 0, None),
            (request("overrun"), 127, 32),
            (request("negative"), -1, 32),
            (request("float"), 0, 7.5),
            (request("bool"), True, 1),
            (good, 64, 64),
        )
        self.progress.begin(step)
        self.progress.complete(step)
        self.assertEqual(self.updates, [[("good", 0, 2, 64)], [("good", 0, 4, 0)]])
        self.progress.begin(SimpleNamespace())
        self.progress.complete(SimpleNamespace())
        self.progress.requeued(SimpleNamespace())
        step = batch(3, (bad, 0, 32), (request("peer"), 0, 32))
        self.progress.begin(step)
        del bad.external_kv_abort_requested
        self.progress.complete(step)
        self.assertEqual(self.updates[-1], [("peer", 0, 5, 96)])


if __name__ == "__main__":
    unittest.main()
