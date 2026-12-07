import concurrent.futures
import threading
import unittest

from sglang.srt.utils.common import _GraphCaptureTransferGate
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")


class TestGraphCaptureTransferGate(unittest.TestCase):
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

    def test_capture_excludes_new_transfers_and_recovers_after_exception(self):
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
        with gate.capture():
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
