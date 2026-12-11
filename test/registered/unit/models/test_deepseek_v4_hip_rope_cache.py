"""Regression coverage for the shared HIP RoPE table storage."""

import unittest

import torch

from sglang.kernels.ops.attention.deepseek_v4_rope import (
    get_hip_rope_cos_sin,
    precompute_freqs_cis,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _freqs(compressed=False):
    return precompute_freqs_cis(
        dim=64,
        seqlen=128,
        original_seq_len=65_536 if compressed else 0,
        base=160_000 if compressed else 10_000,
        factor=16.0,
        beta_fast=32,
        beta_slow=1,
    )


class TestDeepSeekV4HIPRoPECache(unittest.TestCase):
    def test_table_matches_the_per_layer_conversion(self):
        for compressed in (False, True):
            with self.subTest(compressed=compressed):
                freqs = _freqs(compressed)
                tables = get_hip_rope_cos_sin(freqs)
                for actual, part in zip(tables, (freqs.real, freqs.imag)):
                    expected = part.to(torch.bfloat16).unsqueeze(-2).unsqueeze(-2)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertEqual(actual.shape, (128, 1, 1, 32))
                    self.assertEqual(actual.stride(), expected.stride())

    def test_storage_is_shared_only_for_the_same_frequencies(self):
        swa_tables = get_hip_rope_cos_sin(_freqs())
        compressed_tables = get_hip_rope_cos_sin(_freqs(compressed=True))
        # Match the number of SWA and compressed layers in the V4.1 Flash model.
        layers = [get_hip_rope_cos_sin(_freqs()) for _ in range(2)]
        layers += [get_hip_rope_cos_sin(_freqs(compressed=True)) for _ in range(38)]
        for index, tables in enumerate(layers):
            expected = swa_tables if index < 2 else compressed_tables
            for table, ref in zip(tables, expected):
                self.assertIsNot(table, ref)
                self.assertEqual(table.data_ptr(), ref.data_ptr())

        storage_ptrs = {table.data_ptr() for pair in layers for table in pair}
        self.assertEqual(len(storage_ptrs), 4)

    def test_meta_placeholders_are_independent(self):
        with torch.device("meta"):
            freqs = _freqs()
            first = get_hip_rope_cos_sin(freqs)
            second = get_hip_rope_cos_sin(freqs)

        for a, b in zip(first, second):
            self.assertIsNot(a, b)
            self.assertTrue(a.is_meta)
            self.assertEqual(a.shape, (128, 1, 1, 32))
            self.assertEqual(a.dtype, torch.bfloat16)

        for table in get_hip_rope_cos_sin(_freqs()):
            self.assertEqual(table.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
