import unittest
from unittest.mock import patch

from sglang.srt.disaggregation import compact_capture_metadata as metadata
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestCaptureMetadata(unittest.TestCase):
    def gather(self, ids, remote_count=0):
        def gather(received, send, group):
            received[0][:] = send
            received[1][0] = remote_count

        def fallback(result, value, group):
            result[:] = [value, list(range(65))]

        with (
            patch.object(metadata.dist, "get_world_size", return_value=2),
            patch.object(metadata.dist, "all_gather", side_effect=gather),
            patch.object(metadata.dist, "all_gather_object", side_effect=fallback) as slow,
        ):
            result = metadata.gather_pd_capture_layers(ids, object())
            return result, slow.call_count

    def test_reuse_and_boundary(self):
        ids = list(range(64))
        self.assertEqual(self.gather(ids), ([ids, []], 0))
        self.assertEqual(self.gather(None), ([[], []], 0))
        self.assertEqual(self.gather([5, 3]), ([[5, 3], []], 0))

    def test_every_rank_falls_back_on_unsupported_input(self):
        for ids in (list(range(65)), [2**63], [True], ["3"]):
            self.assertEqual(self.gather(ids), ([ids, list(range(65))], 1))
        self.assertEqual(self.gather([2], -1), ([[2], list(range(65))], 1))


if __name__ == "__main__":
    unittest.main()
