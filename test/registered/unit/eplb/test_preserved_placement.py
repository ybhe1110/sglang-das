import unittest

import torch

from sglang.srt.eplb.preserved_placement import preserve_base_experts
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


class TestPreservedPlacement(CustomTestCase):
    def test_reference_owners_and_replica_counts(self):
        generator = torch.Generator().manual_seed(37)
        base = torch.stack([torch.randperm(384, generator=generator) for _ in range(3)])
        counts = torch.rand((2, 3, 384), generator=generator)
        for extra in (16, 32):
            # Different copies of a hot expert may occupy several GPU slots.
            copies = torch.tensor([7, 7, 7, 19, 19, 42, 113, 300] * (extra // 8))
            replicated = torch.cat((base, copies.expand(3, -1)), dim=1)
            physical, reference = preserve_base_experts(base, replicated, counts, 8)
            for layer in range(3):
                self.assertTrue(
                    torch.equal(
                        physical[layer].reshape(8, -1)[:, :48],
                        base[layer].reshape(8, 48),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        torch.bincount(physical[layer], minlength=384),
                        torch.bincount(replicated[layer], minlength=384),
                    )
                )
                for logical in range(384):
                    original_rank = int((base[layer] == logical).nonzero()[0, 0]) // 48
                    self.assertEqual(int(reference[layer, logical]), original_rank)

    def test_reference_must_be_a_permutation(self):
        base = torch.arange(384).unsqueeze(0)
        base[0, 1] = 0
        with self.assertRaisesRegex(ValueError, "each logical expert once"):
            preserve_base_experts(
                base, torch.cat((base, base[:, :16]), 1), torch.ones(1, 384), 8
            )

    def test_replicas_must_cover_every_logical_expert(self):
        base = torch.arange(384).unsqueeze(0)
        replicated = torch.cat((base, base[:, :16]), 1)
        replicated[replicated == 383] = 0
        with self.assertRaisesRegex(ValueError, "cover all logical experts"):
            preserve_base_experts(base, replicated, torch.ones(1, 384), 8)


if __name__ == "__main__":
    unittest.main()
