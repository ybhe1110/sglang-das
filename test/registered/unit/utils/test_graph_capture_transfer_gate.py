import concurrent.futures
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.utils import common
from sglang.srt.utils.common import _GraphCaptureTransferGate, hcu_graph_capture_guard
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")


class TestGraphCaptureTransferGate(CustomTestCase):
    def test_parallel_transfers_exclude_capture(self):
        gate = _GraphCaptureTransferGate()
        entered = [threading.Event(), threading.Event()]
        release = threading.Event()
        captured = threading.Event()

        def transfer(index):
            with gate.transfer():
                entered[index].set()
                self.assertTrue(release.wait(3))

        def capture():
            with gate.capture():
                captured.set()

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            copies = [pool.submit(transfer, i) for i in range(2)]
            try:
                self.assertTrue(all(event.wait(2) for event in entered))
                writer = pool.submit(capture)
                self.assertFalse(captured.wait(0.03))
            finally:
                release.set()
            for future in copies:
                future.result(timeout=3)
            writer.result(timeout=3)
        self.assertTrue(captured.is_set())

    def test_capture_failure_releases_but_transfer_failure_disables_capture(self):
        gate = _GraphCaptureTransferGate()
        copied = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            try:
                with gate.capture():
                    future = pool.submit(self._copy, gate, copied)
                    self.assertFalse(copied.wait(0.03))
                    raise ValueError("capture failed")
            except ValueError:
                pass
            future.result(timeout=3)
        self.assertTrue(copied.is_set())
        with self.assertRaises(ValueError):
            with gate.transfer():
                raise ValueError("transfer failed")
        with self.assertRaisesRegex(RuntimeError, "unresolved"):
            with gate.capture():
                self.fail("failed transfer must not permit capture")

    def test_busy_rank_defers_capture_and_unresolved_rank_stays_disabled(self):
        """One unsafe rank must make all eight ranks fall back without waiting."""
        gates = [_GraphCaptureTransferGate() for _ in range(8)]
        local = threading.local()
        proxy = SimpleNamespace(
            capture=lambda **kwargs: gates[local.rank].capture(**kwargs)
        )

        def vote_once():
            barrier = threading.Barrier(8, timeout=3)
            readiness = [None] * 8
            group = object()

            def reduce(ready, *, op, group):
                readiness[local.rank] = ready.item()
                if readiness[local.rank]:
                    with self.assertRaisesRegex(RuntimeError, "capture region"):
                        with gates[local.rank].transfer():
                            self.fail("reservation must cover the readiness vote")
                barrier.wait()
                ready.fill_(min(readiness))

            def rank_capture(rank):
                local.rank = rank
                with hcu_graph_capture_guard(group) as acquired:
                    return acquired

            with (
                patch.object(common, "_hcu_graph_transfer_gate", proxy),
                patch.object(common.torch.distributed, "all_reduce", reduce),
                concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool,
            ):
                return list(pool.map(rank_capture, range(8)))

        with gates[7].transfer():
            self.assertEqual(vote_once(), [False] * 8)
        self.assertEqual(vote_once(), [True] * 8)
        with gates[7].transfer() as guard:
            guard.mark_unresolved()
        self.assertEqual(vote_once(), [False] * 8)
        # Later successful transfers cannot clear an earlier unknown DMA.
        with gates[7].transfer():
            pass
        self.assertEqual(vote_once(), [False] * 8)
        for gate in gates[:7]:
            with gate.capture(blocking=False) as acquired:
                self.assertTrue(acquired)

    def test_vote_failure_releases_local_reservation(self):
        """A CPU collective exception must not leave future transfers parked."""
        gate = _GraphCaptureTransferGate()
        with (
            patch.object(common, "_hcu_graph_transfer_gate", gate),
            patch.object(
                common.torch.distributed,
                "all_reduce",
                side_effect=RuntimeError("vote failed"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "vote failed"):
                with hcu_graph_capture_guard(object()):
                    self.fail("failed vote must not enter capture")
        # Same-thread transfer raises if the writer reservation leaked.
        with gate.transfer():
            pass

    @staticmethod
    def _copy(gate, copied):
        with gate.transfer():
            copied.set()

    def test_nested_regions_and_invalid_upgrades(self):
        gate = _GraphCaptureTransferGate()
        with gate.capture(), gate.capture():
            with self.assertRaisesRegex(RuntimeError, "transfer KV"):
                with gate.transfer():
                    pass
        with gate.transfer(), gate.transfer():
            with self.assertRaisesRegex(RuntimeError, "capture a graph"):
                with gate.capture():
                    pass
        with gate.capture():
            pass


if __name__ == "__main__":
    unittest.main()
