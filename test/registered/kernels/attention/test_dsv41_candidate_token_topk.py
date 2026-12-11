import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import hcu_candidate_publish as publish
from sglang.kernels.ops.attention import hcu_candidate_token_topk as reuse
from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.utils import is_hcu
from sglang.test.ci.ci_register import register_hcu_ci
from sglang.test.test_utils import CustomTestCase

register_hcu_ci(est_time=60, suite="stage-b-test-1-hcu-small")


@unittest.skipUnless(torch.cuda.is_available() and is_hcu(), "HCU required")
class TestCandidateTokenTopK(CustomTestCase):
    def test_budget_and_launch_count(self):
        for rows in (384, 960, 4096):
            for width in (98304, 131072):
                for capacity in (256, 517, 640, 1024):
                    old = capacity // 32 * 32
                    step, limit = reuse.tile_limits(rows, width, capacity, old)
                    self.assertEqual((rows - 1) // step, (rows - 1) // old)
                    self.assertLessEqual(step, old)
                    self.assertLessEqual(limit * (width + 16384 + 1027) + (width + 1023) // 1024,
                                         width * capacity)

    def test_equal_scores_offsets_and_unsafe_rows(self):
        from lightop import topk_transform_ragged_v2

        rows, width = 16, 98304
        device = "cuda"
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            q = torch.zeros((rows, 32, 128), device=device, dtype=torch.bfloat16)
            w = torch.ones((rows, 32), device=device)
            scales = torch.full((width,), 0x77777777, dtype=torch.int32, device=device)
            lens = torch.tensor([0, 1, 7, 511, 512, 513, 16385, width - 3] * 2,
                                dtype=torch.int32, device=device)
            offsets = torch.arange(rows, dtype=torch.int32, device=device) * 47
            scores = torch.zeros(rows, width, device=device)
            scores[:, ::7] = -0.0
            scores[:, 31::509] = 2.0
            scores[-1, 5789] = float("nan")
            q[-1, 0, 0] = float("nan")
            for unsafe_keys in (False, True):
                if unsafe_keys:
                    scales[-1] = -1
                ids = publish.select_ids(scores, lens)
                dense = ids.new_empty((rows, 512))
                topk_transform_ragged_v2(scores, lens, out_offsets=offsets, out_indices=dense)
                actual = reuse.select_tokens(scores, ids, lens, offsets, q, w, scales)
                self.assertTrue(torch.equal(actual.sort().values, dense.sort().values))
        stream.synchronize()

    def test_packed_fp4_scoring_and_final_indices(self):
        rows, width = 960, 131072
        torch.manual_seed(45296)
        q = torch.randn(rows, 32, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randint(-128, 128, (width, 64), dtype=torch.int8, device="cuda")
        sf = torch.full((width,), 0x77777777, device="cuda", dtype=torch.int32)
        w = torch.randn(rows, 32, device="cuda")
        slots = torch.randperm(width, device="cuda", dtype=torch.int32)
        lens = width - torch.arange(rows, device="cuda", dtype=torch.int32)
        ks = torch.zeros_like(lens)
        indexer = SimpleNamespace(index_topk=512, is_candidate_source=True,
                                  uses_candidates=False, candidate_topk_blocks=2048,
                                  candidate_block_size=8)

        def run(enabled):
            backend = SimpleNamespace(forward_metadata=SimpleNamespace())
            page = slots.new_empty((rows, 512))
            raw = torch.empty_like(page)
            with patch.object(reuse, "ENABLED", enabled), patch.object(publish, "ENABLED", True):
                DeepseekV4AttnBackend._low_ratio_index_topk_chunked(
                    backend, indexer, q, (k, sf), w, ks, lens, lens, slots,
                    [width], [rows], page, raw, None, 640,
                )
            return page, raw, backend.forward_metadata.candidate_metadata.request_block_ids[0]

        expected = run(False)
        with patch.object(reuse, "select_tokens", wraps=reuse.select_tokens) as select:
            actual = run(True)
        self.assertEqual(select.call_count, 2)
        for got, ref in zip(actual, expected):
            self.assertTrue(torch.equal(got, ref))


if __name__ == "__main__":
    unittest.main()
