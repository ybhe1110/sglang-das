import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import hcu_mqa_bf16 as prepared
from sglang.srt.utils import is_hcu
from sglang.test.ci.ci_register import register_hcu_ci
from sglang.test.test_utils import CustomTestCase

register_hcu_ci(est_time=90, suite="stage-b-test-1-hcu-small")


@unittest.skipUnless(torch.cuda.is_available() and is_hcu(), "HCU required")
class TestPreparedMqaHcu(CustomTestCase):
    def test_fp4_grid_matches_packed_reference(self):
        if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx936"):
            self.skipTest("Validated on gfx936")
        from lightop.attention import fp8_fp4_mqa_logits

        torch.manual_seed(20261121)
        stream = torch.cuda.Stream()
        with (
            patch.object(prepared, "ENABLED", True),
            patch.dict("os.environ", {"LIGHTOP_MQA_LOGITS_BETA": "1"}),
            torch.cuda.stream(stream),
        ):
            for length, offset, width in (
                (32768, 0, 32768),
                (65536, 37, 65540),
                (131072, 0, 131072),
            ):
                with self.subTest(length=length, offset=offset):
                    self.check_case(fp8_fp4_mqa_logits, length, offset, width)
        stream.synchronize()

    def check_case(self, reference, length, offset, width):
        device = "cuda"
        rows = 768
        q = torch.randn(rows, 32, 128, device=device).round().clamp(-4, 4)
        q = (q * torch.rand_like(q).mul_(4).floor_().exp2_()).bfloat16()
        kv_len = length + offset + 3
        k = torch.randint(-128, 128, (kv_len, 64), dtype=torch.int8, device=device)
        scale = torch.zeros(kv_len, dtype=torch.int32, device=device)
        for i in range(4):
            scale |= torch.randint(121, 125, (kv_len,), dtype=torch.int32, device=device) << (i * 8)
        # Equal pairs exercise the TopK tie rule across the selection boundary.
        k[offset + 1:offset + length:2].copy_(k[offset:offset + length:2])
        scale[offset + 1:offset + length:2].copy_(scale[offset:offset + length:2])
        weights = torch.randn(rows, 32, dtype=torch.float32, device=device)
        ks = torch.full((rows,), offset, dtype=torch.int32, device=device)
        ke = ks + torch.randint(512, length + 1, (rows,), dtype=torch.int32, device=device)
        kv = (k, scale)
        state = prepared.prepare_request(q, kv, weights, ks, ke, width, length, offset, 384)
        self.assertIsNotNone(state)
        cap = prepared.budgeted_rows(512, width, length, rows)
        self.assertLessEqual(cap * width * 4 + length * 256 + rows * 8 + 32, 512 * width * 4)
        for start in (0, 384):
            stop = start + 384
            sl = slice(start, stop)
            a = reference((q[sl], None), kv, weights[sl], ks[sl], ke[sl], False, width)
            b = prepared.score_prepared(state, start, stop)
            self.assertIsNotNone(b)
            self.assertTrue(torch.equal(a.view(torch.int32), b.view(torch.int32)))
            self.assertTrue(torch.equal(a.topk(512).indices, b.topk(512).indices))
            del a, b
        for invalid_query in (True, False):
            if invalid_query:
                q[0, 0, 0] = 1.125
            else:
                q[0, 0, 0] = 0
                scale[offset] = -1
            state = prepared.prepare_request(
                q, kv, weights, ks, ke, width, length, offset, 384
            )
            self.assertIsNotNone(state)
            # Eligibility is decided on device; invalid values keep FP4 live.
            self.assertEqual(state.bounds[7].item(), 0)
            self.assertTrue(torch.equal(state.ends, torch.zeros_like(ke)))
            self.assertTrue(torch.equal(state.fp4_ends, ke))
            expected = reference(
                (q[:384], None), kv, weights[:384], ks[:384], ke[:384], False, width
            )
            actual = prepared.score_prepared(state, 0, 384)
            self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))


if __name__ == "__main__":
    unittest.main()
