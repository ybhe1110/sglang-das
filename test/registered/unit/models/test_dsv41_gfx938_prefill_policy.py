import unittest
from unittest.mock import patch

from sglang.srt.layers import hcu_dsv41_prefill_policy as policy
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestGfx938Prefill(unittest.TestCase):
    def test_72cu_requires_same_opt_ins_as_64cu(self):
        for cu in (64, 72):
            for enabled in (False, True):
                arch = "gfx938:sramecc+:xnack-"
                self.assertEqual(policy.dense_device_supported(arch, cu, enabled), enabled)
                self.assertEqual(
                    policy.auxiliary_prefill_supported(arch, cu, 4096, enabled), enabled
                )
                self.assertFalse(
                    policy.auxiliary_prefill_supported(arch, cu, 4095, enabled)
                )

    def test_dense(self):
        self.assertTrue(policy.dense_device_supported("gfx938:xnack-", 64, True))
        self.assertFalse(policy.dense_device_supported("gfx938", 64, False))
        self.assertFalse(policy.dense_device_supported("gfx938", 80, True))
        self.assertTrue(policy.dense_device_supported("gfx936", 80, False))
        self.assertFalse(policy.dense_shape_supported("gfx936", 3584))
        self.assertFalse(policy.dense_shape_supported("gfx938", 4095))


class TestDenseRows(unittest.TestCase):
    def test_dense_rows(self):
        for n in range(0, 4609):
            self.assertEqual(
                policy.dense_shape_supported("gfx938", n), n in range(512, 4097, 512)
            )


class TestAuxiliary(unittest.TestCase):
    def test_auxiliary_rows(self):
        for rows in range(512, 4097, 512):
            self.assertEqual(
                policy.auxiliary_prefill_supported("gfx938", 64, rows, True),
                rows in (512, 3584, 4096),
            )
            self.assertEqual(
                policy.auxiliary_prefill_supported("gfx936", 80, rows, True),
                rows == 4096,
            )


class TestGfx938Isolation(unittest.TestCase):
    def test_engram_requires_full_chunk_and_explicit_opt_in(self):
        with patch.object(policy, "is_gfx938_device", return_value=True) as check:
            for rows in (128, 512, 3584, 4095, 4097):
                self.assertFalse(policy.gfx938_engram_supported(rows, True, 0))
            self.assertFalse(policy.gfx938_engram_supported(4096, False, 0))
            check.assert_not_called()
            self.assertTrue(policy.gfx938_engram_supported(4096, True, 0))
            check.return_value = False
            self.assertFalse(policy.gfx938_engram_supported(4096, True, 0))


if __name__ == "__main__":
    unittest.main()
