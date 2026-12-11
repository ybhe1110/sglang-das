import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.mqa_logits_utils import dsv41_dense_mqa_chunk_rows

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestDSV41DenseMQAChunkRows(CustomTestCase):
    def test_32k_workspace_matches_attention_output_size(self):
        rows = dsv41_dense_mqa_chunk_rows(4096, 2976)
        self.assertEqual(rows, 2048)
        self.assertEqual(rows * 32768 * 4, 256 * 1024**2)

    def test_partial_cp_and_small_budgets(self):
        self.assertEqual(dsv41_dense_mqa_chunk_rows(3744, 2976), 1888)
        self.assertEqual(dsv41_dense_mqa_chunk_rows(4096, 31), 31)
        self.assertEqual(dsv41_dense_mqa_chunk_rows(0, 64), 64)

    def test_never_exceeds_budget_or_adds_score_calls(self):
        for total in [1, 31, 32, 33, 127, 129, 3744, 4096, 32368, 32768]:
            for budget in [32, 33, 63, 64, 65, 128, 2784, 2976, 4095, 4096]:
                with self.subTest(total=total, budget=budget):
                    rows = dsv41_dense_mqa_chunk_rows(total, budget)
                    original = budget // 32 * 32
                    self.assertLessEqual(rows, budget)
                    self.assertEqual(rows % 32, 0)
                    self.assertGreater(rows, 0)
                    self.assertEqual((total + rows - 1) // rows, (total + original - 1) // original)


if __name__ == "__main__":
    unittest.main()
