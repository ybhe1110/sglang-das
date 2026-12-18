"""Adaptive DPC regressions with a deterministic clock and real ticket cuts."""

import argparse
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from sglang.srt.arg_groups.arg_utils import add_cli_args_from_dataclass
from sglang.srt.arg_groups.fields.parallel import Parallel
from sglang.srt.managers import adaptive_dp
from sglang.srt.managers.adaptive_dp import (
    AdaptiveDispatcher,
    AdaptiveFeedback,
    AdaptiveSource,
    Admission,
)
from sglang.srt.managers.dp_budget import DPBudget, DPBudgetSnapshot, LoadBalanceMethod
from sglang.srt.managers.load_snapshot import (
    LoadSnapshot,
    snapshot_decoder,
    snapshot_encoder,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()
register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def request(tokens=8, rank=None, output=32):
    return NS(
        input_ids=range(tokens),
        routed_dp_rank=rank,
        sampling_params=NS(max_new_tokens=output),
        dp_budget_ticket=None,
    )


class TestAdaptiveDP(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.now = 100.0
        clock = patch.object(adaptive_dp, "time")
        mocked = clock.start()
        self.addCleanup(clock.stop)
        mocked.time.side_effect = mocked.monotonic.side_effect = lambda: self.now
        self.reset(2)

    def reset(self, ranks, wait=20, limit=64):
        self.sent = []
        self.rejected = []
        self.budget = DPBudget(ranks)
        self.active = list(range(ranks))
        self.loads = {}
        self.router = AdaptiveDispatcher(
            self.budget,
            NS(read_all=lambda: list(self.loads.values())),
            lambda: self.active,
            lambda rank, req: self.sent.append((rank, req.dp_budget_ticket)),
            wait_ms=wait,
            reject=lambda req, message, status: self.rejected.append((req, status)),
            queue_size=limit,
            stale_ms=2000,
        )

    def publish(
        self,
        rank,
        running=0,
        *,
        cap=None,
        ack=None,
        ready=0,
        transfer=0,
        work=0,
        age=0,
        publication=None,
    ):
        previous = self.loads.get(rank)
        if publication is None:
            publication = 1 if not previous else previous.dp_budget.publication + 1
        epoch, _, count, tokens = ack or (None, rank, 0, 0)
        self.loads[rank] = LoadSnapshot(
            timestamp=self.now - age,
            dp_rank=rank,
            dp_budget=DPBudgetSnapshot(
                epoch,
                "generation",
                publication,
                count,
                tokens,
                running + ready + transfer,
                0,
            ),
            adaptive=AdaptiveFeedback(
                cap or Admission(16, 1000000),
                running,
                ready,
                0,
                transfer,
                0,
                work,
                16000,
                10,
                1,
                1,
            ),
        )

    def test_adaptive_cli_is_opt_in_and_can_disable_wait(self):
        parser = argparse.ArgumentParser()
        add_cli_args_from_dataclass(
            parser,
            Parallel,
            fields=[
                "load_balance_method",
                "adaptive_dp_wait_ms",
                "adaptive_dp_queue_size",
                "adaptive_dp_stale_ms",
            ],
        )
        defaults = parser.parse_args([])
        self.assertEqual(defaults.load_balance_method, "auto")
        self.assertEqual(
            (
                defaults.adaptive_dp_wait_ms,
                defaults.adaptive_dp_queue_size,
                defaults.adaptive_dp_stale_ms,
            ),
            (20, 64, 2000),
        )
        args = parser.parse_args(
            ["--load-balance-method", "adaptive", "--adaptive-dp-wait-ms", "0"]
        )
        self.assertEqual(args.load_balance_method, "adaptive")
        self.reset(2, wait=args.adaptive_dp_wait_ms)
        self.router.submit(request())
        self.assertFalse(self.router.queue)
        self.assertEqual(len(self.sent), 1)

    def test_unbound_prefill_cancellation_over_http_and_zmq(self):
        import asyncio
        import zmq.asyncio
        from aiohttp import web
        from aiohttp.test_utils import TestServer
        from sglang.srt.managers import adaptive_pd as pd

        async def exercise():
            ctx = zmq.asyncio.Context()
            receiver = ctx.socket(zmq.REP)
            self.addCleanup(ctx.destroy, linger=0)
            port = receiver.bind_to_random_port("tcp://127.0.0.1")
            peer = NS(
                rank_ip="127.0.0.1",
                cancel_port=port,
                control_instance_id="prefill",
                supports_unbound_cancel=True,
            )
            server = NS(
                prefill_port_table={0: {0: {0: {0: peer}}}},
                cancel_inflight=0,
                _is_ready=lambda: True,
            )
            app = web.Application()

            async def relay(request):
                return await pd.cancel_unbound(server, request)

            app.router.add_post(pd.CANCEL_PATH, relay)
            async with TestServer(app) as http:
                sender = pd.PrefillCancelSender(http.port)
                notify = asyncio.create_task(
                    asyncio.to_thread(
                        sender._deliver,
                        pd.time.monotonic(),
                        ("127.0.0.1", http.port, 7, "pair"),
                    )
                )
                # NACK first, then accept the idempotent retry.
                for result in (b"NOT_RECORDED", pd.RECORDED):
                    frames = await asyncio.wait_for(receiver.recv_multipart(), 2)
                    self.assertEqual(frames, [pd.CANCEL_TAG, b"7", b"pair", b"prefill"])
                    self.assertFalse(notify.done())
                    await receiver.send(result)
                await notify
                stats = sender.take_stats()
                self.assertEqual(stats["prefill_cancel_confirmed"], 1)
                self.assertGreater(stats["prefill_cancel_latency_us"], 0)
                self.assertFalse(sender.take_stats())
                self.assertEqual(server.cancel_inflight, 0)
            receiver.close(linger=0)

        # zmq needs add_reader even on Windows.
        loop = asyncio.SelectorEventLoop()
        try:
            loop.run_until_complete(exercise())
        finally:
            loop.close()

    def test_cancel_requires_every_worker_and_rejects_transport_only_202(self):
        """A missing worker confirmation must not be counted as P cleanup."""
        import asyncio
        from aiohttp import web
        from aiohttp.test_utils import TestServer
        from sglang.srt.managers import adaptive_pd as pd

        async def exercise():
            peer = NS(
                control_instance_id="worker",
                supports_unbound_cancel=True,
                cancel_port=1,
            )
            server = NS(
                prefill_port_table={0: {0: {0: {0: peer, 1: peer}}}},
                cancel_inflight=0,
                _is_ready=lambda: True,
            )
            request = NS(content_length=10)

            async def body():
                return {"room": 7, "pair": "pair"}

            request.json = body
            with patch.object(pd, "_forward", side_effect=[True, False]):
                reply = await pd.cancel_unbound(server, request)
            self.assertEqual(reply.status, 503)
            self.assertNotIn(pd.CONFIRM_HEADER, reply.headers)
            self.assertEqual(server.cancel_inflight, 0)

            async def legacy(request):
                return web.Response(status=202)

            app = web.Application()
            app.router.add_post(pd.CANCEL_PATH, legacy)
            async with TestServer(app) as http:
                with self.assertLogs(pd.logger, level="WARNING"):
                    sender = pd.PrefillCancelSender(http.port)
                    await asyncio.to_thread(
                        sender._deliver,
                        pd.time.monotonic(),
                        ("127.0.0.1", http.port, 7, "pair"),
                    )
                self.assertEqual(sender.take_stats(), {"prefill_cancel_dropped": 1})

        asyncio.run(exercise())

    def test_blocked_decode_rank_stays_blocked_even_when_stale(self):
        for flag in ("paused", "retracted", "quarantine"):
            with self.subTest(flag=flag):
                self.reset(1)
                self.publish(0, age=3)
                setattr(self.loads[0].adaptive, flag, 1)
                self.router.submit(request())
                self.router.drain(force=True)
                self.assertEqual(len(self.rejected), 1)
                self.assertFalse(self.sent)

    def test_shared_byte_envelope_and_unconfirmed_swa(self):
        self.reset(1)
        cap = Admission(
            8,
            128,
            swa=128,
            page=16,
            window=16,
            shared=adaptive_dp.SharedPages(95, 32, 16, 0, 0),
        )
        self.publish(0, cap=cap)
        self.router.submit(request(16))
        self.router.submit(request(16))
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(len(self.router.queue), 1)
        self.publish(0, cap=cap, ack=self.sent[0][1])
        self.now += 0.003
        self.router.drain()
        self.assertEqual(len(self.sent), 2)

    def test_pending_release_is_not_idle_and_quarantine_disables_admission(self):
        transfer = NS(
            queue=[], _deferred_releases=[object()], _deferred_release_quarantine={}
        )
        pre = NS(
            queue=[],
            retracted_queue=[],
            adaptive_admission=lambda slots: Admission(slots, 1024),
        )
        scheduler = NS(
            running_batch=NS(reqs=[]),
            waiting_queue=[],
            disagg_decode_prealloc_queue=pre,
            disagg_decode_transfer_queue=transfer,
            decode_offload_manager=None,
            is_fully_idle=lambda: True,
            _engine_paused=False,
        )
        self.publish(0)
        self.publish(1, running=1)
        load = self.loads[0]
        load.max_running_requests = 4
        source = AdaptiveSource()
        source.attach(scheduler, load)
        self.assertFalse(load.adaptive.fully_idle)
        self.assertEqual(load.adaptive.deferred, 1)
        self.router.submit(request())
        self.assertEqual(self.sent[0][0], 1)
        transfer._deferred_releases.clear()
        transfer._deferred_release_quarantine["bad"] = object()
        source.attach(scheduler, load)
        self.assertEqual(load.adaptive.admission.slots, 0)
        transfer._deferred_release_quarantine.clear()
        source.attach(scheduler, load)
        self.assertTrue(load.adaptive.fully_idle)

    def test_unbound_rejection_notifies_prefill_and_correct_tokenizer(self):
        from sglang.srt.managers import data_parallel_controller as controller

        ctl = controller.DataParallelController.__new__(
            controller.DataParallelController
        )
        ctl.adaptive = self.router
        ctl.adaptive_replies = Mock()
        ctl.prefill_cancel = Mock()
        ctl.prefill_cancel.submit.return_value = True
        self.router.reject = ctl._reject_adaptive
        self.router.pd_mode = self.router.paired_cancel = True
        req = request()
        req.bootstrap_room, req.bootstrap_pair_key = 17, "pair"
        req.bootstrap_host = "127.0.0.1"
        req.rid, req.http_worker_ipc, req.time_stats = "rid", "return-2", Mock()
        self.router.submit(req)
        with patch.object(controller, "sock_send") as send:
            self.router.cancel(NS(abort_all=True, rid="", abort_message=None))
        ctl.prefill_cancel.submit.assert_called_once_with(req)
        send.assert_called_once()
        socket, message = send.call_args.args
        self.assertIs(socket, ctl.adaptive_replies)
        self.assertEqual((message.rid, message.http_worker_ipc), ("rid", "return-2"))
        self.assertFalse(self.sent)
        self.assertIsNone(req.dp_budget_ticket)
        req.time_stats.set_dp_dispatch_finish_time.assert_called_once()

    def test_pd_without_pair_does_not_enter_unbound_queue(self):
        self.router.pd_mode = True
        self.router.paired_cancel = True
        self.router.submit(request())
        self.assertEqual(len(self.sent), 1)
        paired = request()
        paired.bootstrap_room, paired.bootstrap_pair_key, paired.rid = 7, "pair", "r"
        self.router.submit(paired)
        self.assertEqual(len(self.router.queue), 1)
        self.router.cancel(NS(abort_all=False, rid="r", abort_message=None))
        self.assertEqual(self.rejected, [(paired, None)])
        self.assertIsNone(paired.dp_budget_ticket)

    def test_dp8_count_precedes_finish_estimate_in_burst(self):
        for favored in (0, 6):
            self.reset(8)
            for i in range(8):
                self.publish(i, running=1, work=400 + int(i != favored))
            for _ in range(8):
                self.router.submit(request())
            self.assertEqual(self.budget.total_requests, [2] * 8)
            self.assertEqual(self.sent[0][0], favored)

    def test_dp8_partial_feedback_cannot_funnel_the_burst(self):
        for fresh in (0, 3):
            self.reset(8)
            for i in range(8):
                self.publish(i, age=0 if i == fresh else 3)
            for _ in range(8):
                self.router.submit(request())
            self.assertEqual(len(self.sent), 1)
            self.now += 0.021
            self.router.drain()
            self.assertEqual(self.budget.total_requests, [1] * 8)
            self.assertEqual(self.router.stats["fallback"], 7)
            self.assertEqual(self.router.stats["fallback_with_fresh_capacity"], 7)

    def test_dp8_all_feedback_masks_with_immediate_and_delayed_ack(self):
        for ack_interval in (1, 2, 0):
            for mask in range(256):
                self.reset(8)
                for i in range(8):
                    self.publish(i, age=0 if mask & (1 << i) else 3)
                for n in range(1, 9):
                    self.router.submit(request())
                    if ack_interval and n % ack_interval == 0:
                        for i in range(8):
                            if mask & (1 << i):
                                self.publish(
                                    i,
                                    running=self.budget.sent_requests[i],
                                    ack=self.budget.ticket(i),
                                )
                        self.now += 0.003
                self.now += 0.021
                self.router.drain()
                self.assertEqual(
                    self.budget.total_requests, [1] * 8, (mask, ack_interval)
                )

    def test_dp8_skewed_clock_ack_keeps_confirmed_load(self):
        self.reset(8, wait=0)
        for _ in range(16):
            for rank in range(8):
                self.publish(
                    rank,
                    running=self.budget.sent_requests[rank],
                    age=3 if rank == 6 else 0,
                    ack=self.budget.ticket(rank),
                )
            self.now += 0.003
            self.router.submit(request())
        self.assertEqual(self.budget.total_requests, [2] * 8)

    def test_wrong_partial_ack_isolated_before_reservations_are_released(self):
        self.reset(2)
        self.publish(0)
        self.publish(1)
        self.router.submit(request(32, rank=0))
        self.router.submit(request(64, rank=0))
        self.publish(0, ack=(self.budget.epoch, 0, 1, 48))
        self.now += 0.003
        with self.assertLogs(adaptive_dp.logger, level="ERROR"):
            self.router.submit(request())
        self.assertEqual(self.router.isolated, {0})
        self.assertEqual(len(self.router.ledgers[0].entries), 2)
        self.assertEqual(self.budget.confirmed_requests[0], 0)
        self.assertEqual(self.sent[-1][0], 1)

    def test_dp8_ack_without_capacity_cannot_reuse_slot_or_metadata(self):
        """ACK advances independently of admission, including pinned sends."""
        self.reset(8)
        credit = Admission(1, 512, metadata=1)
        self.publish(0, cap=credit)
        for i in range(1, 8):
            self.publish(i, cap=Admission(0, 0))
        self.router.submit(request(512))
        ticket = self.sent[0][1]
        for _ in range(3):
            self.publish(0, running=1, ack=ticket)
            self.loads[0].adaptive = None
            self.now += 0.003
            self.router.submit(request(512, rank=0))
            self.router.submit(request(512))
            self.now += 0.021
            self.router.drain()
        self.assertEqual(self.budget.confirmed_requests[0], 1)
        self.assertEqual(len(self.sent), 1)
        self.assertEqual([status for _, status in self.rejected], [503] * 6)
        self.assertEqual(self.router.stats["capacity_probe_failures"], 3)
        self.publish(0, ack=ticket, cap=credit)
        self.now += 0.003
        self.router.submit(request(512))
        self.assertEqual(self.sent[-1][1][2:], (2, 1024))

    def test_dp8_stopped_publications_cannot_erase_busy_rank_load(self):
        """An ACKed busy worker used to look empty after two seconds."""
        self.reset(8)
        for i in range(8):
            self.publish(i)
        for rank in [0] * 8 + list(range(1, 8)):
            self.router.submit(request(rank=rank))
        for i in range(8):
            self.publish(i, running=8 if i == 0 else 1, ack=self.budget.ticket(i))
        self.now += 0.003
        self.router.drain()
        self.now += 2.1
        for i in range(1, 8):
            self.publish(i, running=1, ack=self.budget.ticket(i))
        self.router.submit(request())
        self.assertEqual(len(self.sent), 16)
        self.assertNotEqual(self.sent[-1][0], 0)
        self.assertFalse(self.router.queue)
        self.assertEqual(self.router.stats["fallback_with_fresh_capacity"], 0)

    def test_dp8_missing_worker_gets_only_one_probe_including_pins(self):
        """The sole unknown rank must not absorb the entire blocked burst."""
        self.reset(8)
        for i in range(1, 8):
            self.publish(i, cap=Admission(0, 0))
        for _ in range(8):
            self.router.submit(request())
        self.now += 0.021
        self.router.drain()
        self.router.submit(request(rank=0))
        self.assertEqual(self.budget.total_requests, [1] + [0] * 7)
        self.assertEqual(len(self.rejected), 8)
        self.assertEqual(self.router.stats["dispatch_without_capacity"], 1)
        self.assertEqual(self.router.stats["stale_dispatch_rank_0"], 1)
        self.publish(0, ack=self.sent[0][1])
        self.now += 0.003
        self.router.submit(request())
        self.assertEqual(len(self.sent), 2)

    def test_dp8_no_credit_cannot_be_overridden_by_deadline_or_pin(self):
        self.reset(8)
        for i in range(8):
            self.publish(i, cap=Admission(0, 0))
        self.router.submit(request(rank=0))
        for _ in range(8):
            self.router.submit(request())
        self.now += 0.021
        self.router.drain()
        self.assertEqual([s for _, s in self.rejected], [503] * 9)
        self.assertFalse(self.sent)
        self.assertEqual(self.budget.sent_requests, [0] * 8)

    def test_aligned_pages_and_partial_ack(self):
        self.reset(1)
        cap = Admission(3, 1024, page=64, swa=512, window=256)
        self.publish(0, cap=cap)
        for _ in range(3):
            self.router.submit(request(512))
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(len(self.router.queue), 1)
        self.publish(0, cap=cap, ack=self.sent[0][1])
        self.now += 0.003
        self.router.drain()
        self.assertEqual(len(self.sent), 3)
        self.assertEqual(self.budget.total_requests, [2])

    def test_future_headroom_preserved_until_ack(self):
        self.reset(1)
        self.publish(0, cap=Admission(3, 1024, reserve=16, clip=1024))
        self.router.submit(request(16, rank=0, output=1008))
        self.router.submit(request(16, output=1))
        self.assertEqual(len(self.sent), 1)
        self.publish(0, ack=self.sent[0][1])
        self.now += 0.003
        self.router.drain()
        self.assertEqual(len(self.sent), 2)

    def test_restarted_rank_isolated_without_replay(self):
        self.publish(0)
        self.publish(1)
        self.router.submit(request(rank=0))
        self.publish(0)
        self.loads[0].dp_budget.generation = "replacement"
        self.now += 0.003
        with self.assertLogs(adaptive_dp.logger, level="ERROR"):
            self.router.submit(request())
        self.router.submit(request(rank=0))
        self.assertEqual([r for r, _ in self.sent], [0, 1])
        self.assertEqual(self.budget.confirmed_requests, [0, 0])
        self.assertEqual(self.rejected[-1][1], 503)

    def test_dp16_delayed_ack_and_idle_refill_without_new_request(self):
        """Repeated empty publications must not erase in-flight work."""
        self.assertEqual(
            LoadBalanceMethod.from_str("adaptive"), LoadBalanceMethod.ADAPTIVE
        )
        self.reset(16)
        for _ in range(16):
            for i in range(16):
                self.publish(i, cap=Admission(1, 100))
            self.router.submit(request())
            self.now += 0.003
        self.assertEqual([r for r, _ in self.sent], list(range(16)))
        self.router.submit(request())
        self.assertEqual(len(self.router.queue), 1)
        self.publish(11, ack=self.sent[11][1], cap=Admission(1, 100))
        self.now += 0.003
        self.router.drain()
        self.assertEqual(self.sent[-1][0], 11)
        self.assertEqual(self.sent[-1][1][2:], (2, 16))
        self.assertEqual(self.budget.total_requests, [1] * 16)
        self.assertEqual(self.router.buffered, 0)

    def test_pinned_reservation_survives_old_and_foreign_observations(self):
        self.publish(0)
        self.publish(1, running=2)
        self.router.submit(request(rank=0))
        self.publish(0, running=1, ack=self.sent[0][1])
        self.now += 0.003
        self.router.refresh(self.now)
        self.publish(0, publication=1)
        self.now += 0.003
        self.router.refresh(self.now)
        self.publish(0, publication=10, ack=("other", 0, 0, 0))
        self.now += 0.003
        self.router.refresh(self.now)
        self.assertEqual(self.budget.total_requests, [1, 2])
        self.assertEqual(self.router.loads[0].dp_budget.publication, 2)
        self.active = [1]
        self.router.submit(request())
        self.assertEqual(self.sent[-1][0], 1)
        invalid = request(rank=0)
        self.router.submit(invalid)
        self.assertEqual(self.rejected, [(invalid, 503)])

    def test_cancel_prefix_and_abort_all_never_create_ghost_tickets(self):
        for rid in ("group-1", "keep", "group-2"):
            req = request()
            req.rid = rid
            self.router.submit(req)
        self.router.cancel(NS(abort_all=False, rid="group-", abort_message=None))
        self.assertEqual([r.rid for r, _ in self.rejected], ["group-1", "group-2"])
        self.assertEqual(self.router.buffered, 8)
        self.router.cancel(NS(abort_all=True, rid="", abort_message=None))
        self.assertEqual(self.rejected[-1][0].rid, "keep")
        self.router.drain(force=True)
        self.assertEqual(self.router.buffered, 0)
        self.assertEqual(self.budget.sent_requests, [0, 0])

    def test_no_active_worker_rejects_at_deadline_without_killing_dpc(self):
        self.active.clear()
        req = request()
        self.router.submit(req)
        self.now += 0.03
        self.router.drain()
        self.assertEqual(self.rejected, [(req, 503)])
        self.assertFalse(self.router.queue)
        self.active.append(0)
        self.publish(0)
        self.router.submit(request())
        self.now += 0.003
        self.router.drain()
        self.assertEqual(self.sent[0][0], 0)

    def test_credits_include_page_rounding_swa_metadata_and_pending_dispatch(self):
        for cap in (
            Admission(0, 100),
            Admission(2, 100, metadata=0),
            Admission(2, 15, page=8),
            Admission(2, 100, swa=7, page=8, window=4),
            Admission(2, 100, swa=16, page=8, reserve=8),
        ):
            with self.subTest(cap=cap):
                self.reset(2)
                self.publish(0, cap=cap)
                self.publish(1, running=1)
                self.router.submit(request(9))
                self.assertEqual(self.sent[0][0], 1)
        self.reset(2)
        self.publish(0, cap=Admission(2, 100, metadata=1))
        self.publish(1, running=2)
        self.router.submit(request(rank=0))
        self.router.submit(request())
        self.assertEqual([r for r, _ in self.sent], [0, 1])

    def test_stale_idle_is_not_credit_and_queue_has_a_deadline(self):
        self.publish(0, age=3)
        self.publish(1, running=2)
        self.router.submit(request())
        self.assertEqual(self.sent[0][0], 1)
        self.reset(2)
        self.router.submit(request())
        self.now += 0.019
        self.router.drain()
        self.assertFalse(self.sent)
        self.now += 0.002
        self.router.drain()
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.router.stats["fallback"], 1)

    def test_control_barrier_and_bounded_backlog(self):
        self.reset(2, limit=1)
        self.router.submit(request(3))
        self.router.submit(request(4))
        self.assertEqual(self.sent[0][1][-1], 3)
        self.assertEqual(self.router.buffered, 4)
        self.router.drain(force=True)
        self.assertFalse(self.router.queue)
        self.assertEqual(self.sent[1][1][-1], 4)
        # Both startup probes are still in flight. Even an immediate
        # over-size request cannot bypass that limit.
        oversized = request(1 << 21)
        self.router.submit(oversized)
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(self.rejected, [(oversized, 503)])
        self.assertFalse(self.router.queue)

    def test_send_failure_does_not_create_a_ticket_gap(self):
        """A known unsent message is rejected while the next request proceeds."""
        import zmq
        from sglang.srt.managers import data_parallel_controller as controller

        ctl = controller.DataParallelController.__new__(
            controller.DataParallelController
        )
        ctl.workers = [Mock(), Mock()]
        self.router.send = ctl._send_adaptive
        self.publish(0)
        self.publish(1, cap=Admission(0, 0))
        ctl.workers[0].send.side_effect = [zmq.Again(), None]
        with patch.object(
            controller,
            "encode_ipc_message",
            side_effect=[TypeError("bad frame"), b"x", b"y"],
        ), patch.object(controller, "wrap_as_pickle", return_value=None):
            with self.assertLogs(controller.logger, level="ERROR"):
                for _ in range(3):
                    req = request()
                    req.time_stats = Mock()
                    self.router.submit(req)
        self.assertEqual([status for _, status in self.rejected], [503, 503])
        self.assertTrue(all(r.dp_budget_ticket is None for r, _ in self.rejected))
        self.assertEqual(req.dp_budget_ticket[2:], (1, 8))
        self.assertEqual(self.router.stats["send_rejected"], 2)

    def test_uncertain_send_isolated_without_replay(self):
        self.publish(0)
        self.publish(1)
        req = request()
        with patch.object(self.router, "send", side_effect=OSError), self.assertLogs(
            adaptive_dp.logger, level="ERROR"
        ):
            self.router.submit(req)
        self.assertEqual(self.router.isolated, {0})
        self.assertEqual(self.rejected, [(req, 503)])
        self.assertEqual(len(self.router.ledgers[0].entries), 1)
        self.router.submit(request())
        self.assertEqual([rank for rank, _ in self.sent], [1])
        self.assertEqual(self.budget.sent_requests, [1, 1])

    def test_pd_direct_send_does_not_evict_900k_head(self):
        """A 160k request that fits immediately needs no FIFO space."""
        self.reset(8)
        self.router.pd_mode = self.router.paired_cancel = True
        for i in range(8):
            self.publish(i, cap=Admission(1, 200000))
        for i, n in enumerate((900000, 160000)):
            req = request(n)
            req.bootstrap_room, req.bootstrap_pair_key = i, str(i)
            self.router.submit(req)
            self.now += 0.001
        self.assertEqual(self.router.buffered, 900000)
        self.assertFalse(self.rejected)
        self.publish(1, cap=Admission(1, 1000000))
        self.now += 0.003
        self.router.drain()
        self.assertEqual([ticket[-1] for _, ticket in self.sent], [160000, 900000])
        self.assertEqual(self.router.buffered, 0)
        self.assertEqual(self.router.stats["early_queue_reject"], 0)

    def test_only_real_queue_pressure_counts_as_early_rejection(self):
        self.reset(1, limit=1)
        self.publish(0, cap=Admission(0, 0))
        self.router.submit(request())
        self.router.submit(request())
        self.assertEqual(len(self.rejected), 1)
        self.now += 0.021
        self.router.drain()
        self.assertEqual(len(self.rejected), 2)
        self.assertEqual(self.router.stats["early_queue_reject"], 1)

    def test_smaller_new_request_uses_credit_without_extending_head_deadline(self):
        self.publish(0, cap=Admission(2, 16))
        self.router.submit(request(64))
        self.now += 0.015
        self.router.submit(request(8))
        self.assertEqual(self.sent[0][1][-1], 8)
        self.now += 0.006
        self.router.drain()
        self.assertFalse(self.router.queue)
        self.assertEqual(self.router.stats["fallback"], 1)

    def test_feedback_unblocks_small_queued_request_behind_large_head(self):
        self.router.submit(request(64))
        self.router.submit(request(8))
        self.publish(0, cap=Admission(2, 16))
        self.now += 0.003
        self.router.drain()
        self.assertEqual(self.sent[0][1][-1], 8)
        self.assertEqual(self.router.buffered, 64)
        self.now += 0.018
        self.router.drain()
        self.assertFalse(self.router.queue)
        self.assertEqual(self.router.stats["fallback"], 1)

    def test_capacity_probe_failure_keeps_ack_and_public_snapshot(self):
        source = AdaptiveSource()
        cut = DPBudgetSnapshot("e", "g", 2, 1, 8, 1, 8)
        load = LoadSnapshot(num_running_reqs=1, dp_budget=cut)
        scheduler = Mock()
        scheduler.running_batch.reqs = [NS(finished=lambda: True)]
        scheduler.disagg_decode_prealloc_queue.adaptive_admission.side_effect = (
            RuntimeError("capacity")
        )
        with self.assertLogs(adaptive_dp.logger, level="ERROR") as logs:
            source.attach(scheduler, load)
            source.attach(scheduler, load)
        self.assertEqual(len(logs.records), 1)
        self.assertIsNone(load.adaptive)
        self.assertEqual(load.dp_budget.total_requests, 1)
        self.assertEqual(load.dp_budget.confirmed_requests, 1)

    def test_decode_credits_deduct_queued_pages_and_pending_restore_once(self):
        from sglang.srt.disaggregation import decode

        pre = Mock()
        pre.scheduler.running_batch.reqs = []
        pre.scheduler.sliding_window_size = 256
        pre._uses_swa_reservation.return_value = True
        pre._uses_swa_tail_prealloc.return_value = True
        pre._swa_aware_allocatable_token_budgets.return_value = (4096, 1024)
        pre._hicache_pending_restore_tokens.return_value = 512
        pre.queue = [NS(req=NS(sampling_params=NS(max_new_tokens=128)))]
        pre._prealloc_kv_lens.return_value = (1008, 240)
        pre._prealloc_required_tokens.return_value = (1024, 256)
        pre.req_to_token_pool.available_size.return_value = 6
        pre.req_to_metadata_buffer_idx_allocator.available_size.return_value = 3
        pre.num_reserved_decode_tokens = 16
        pre.token_to_kv_pool_allocator.page_size = 64
        with (
            patch.object(
                decode,
                "get_disagg",
                return_value=NS(disaggregation_decode_enable_radix_cache=True),
            ),
            patch.object(
                decode, "get_memory", return_value=NS(disable_radix_cache=False)
            ),
        ):
            cap = decode.DecodePreallocQueue.adaptive_admission(pre, 8)
        self.assertEqual(
            (cap.slots, cap.metadata, cap.full, cap.swa), (5, 2, 2560, 768)
        )
        self.assertEqual(cap.charge(1024, 1), (1040, 336))
        self.assertEqual((cap.queued_growth, cap.queued_swa_growth), (112, 112))

    def test_queued_work_wakes_on_feedback_even_without_tokenizer_traffic(self):
        from sglang.srt.managers.data_parallel_controller import DataParallelController

        self.router.submit(request())
        ctl = DataParallelController.__new__(DataParallelController)
        ctl.adaptive = self.router
        ctl.soft_watchdog = Mock()
        ctl.recv_from_tokenizer = Mock()

        def poll(timeout, flags):
            if ctl.recv_from_tokenizer.poll.call_count > 1:
                raise StopIteration
            self.assertEqual(timeout, 1)
            self.publish(1)
            self.now += 0.003
            return False

        ctl.recv_from_tokenizer.poll.side_effect = poll
        with self.assertRaises(StopIteration):
            ctl.event_loop()
        self.assertEqual([r for r, _ in self.sent], [1])

    def test_tie_rotation_after_confirmed_terminal_snapshots(self):
        for i in range(6):
            for rank in range(2):
                self.publish(rank, ack=self.budget.ticket(rank))
            self.now += 0.003
            self.router.submit(request())
        self.assertEqual([r for r, _ in self.sent], [0, 1] * 3)

    def test_ready_penalty_and_shorter_remaining_work(self):
        for a, b in (
            (dict(ready=1), dict(running=1)),
            (dict(running=1, work=500), dict(running=1, work=20)),
            (dict(transfer=3), dict(running=1)),
        ):
            with self.subTest(a=a, b=b):
                self.reset(2)
                self.publish(0, **a)
                self.publish(1, **b)
                self.router.submit(request())
                self.assertEqual(self.sent[0][0], 1)

    def test_completion_cut_and_conditional_length_history_round_trip(self):
        source = AdaptiveSource()

        def sequence(n):
            return NS(
                origin_input_ids=range(100),
                output_ids=range(n),
                finished=lambda: True,
                finished_reason=object(),
                sampling_params=NS(max_new_tokens=512),
            )

        finished = [sequence(10), sequence(80)]
        self.assertTrue(source.observe(finished, ValueError))
        self.assertFalse(source.observe(finished, ValueError))
        self.assertEqual(source.remaining(sequence(30)), 50)
        load = LoadSnapshot(
            dp_rank=0,
            num_running_reqs=1,
            max_running_requests=2,
            max_total_num_tokens=100,
            dp_budget=DPBudgetSnapshot(None, "g", 1, 0, 0, 1, 0),
            decode_moments=[2, 3, 33000, 5, 50000, 3],
        )
        scheduler = NS(
            running_batch=NS(reqs=[sequence(10)]),
            waiting_queue=[],
            disagg_decode_prealloc_queue=None,
            is_fully_idle=lambda: True,
            _engine_paused=False,
        )
        source.attach(scheduler, load)
        wire = snapshot_decoder.decode(snapshot_encoder.encode(load))
        self.assertEqual(wire.dp_budget.total_requests, 0)
        self.assertEqual(wire.num_running_reqs, 1)
        self.assertEqual(wire.adaptive.marginal_us, 1000)
        self.assertNotIn("adaptive", wire.to_dict())
        self.assertEqual(wire.adaptive.admission.slots, 2)


if __name__ == "__main__":
    unittest.main()
