import unittest

import torch

from sglang.srt.layers.moe import hcu_prefill_normal_graph as normal
from sglang.srt.utils import is_hcu
from sglang.test.ci.ci_register import register_hcu_ci
from sglang.test.test_utils import CustomTestCase

register_hcu_ci(est_time=45, suite="stage-b-test-1-hcu-small")


@unittest.skipUnless(torch.cuda.is_available() and is_hcu(), "HCU required")
class TestNormalGraphExpertLayoutHcu(CustomTestCase):
    def test_live_rows_are_written_on_nondefault_stream_and_graph(self):
        from deepgemm import m_grouped_w4a8_gemm_nt_contiguous_hipc as gemm

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            torch.manual_seed(20261120)
            for k, n, alignment, kwargs in (
                (5120, 4608, 128, {}),
                (2304, 5120, 128, {}),
                (5120, 4608, 64, {"config": {"MODE": 1002}}),
                (2304, 5120, 64, {"config": {"MODE": 1002}}),
            ):
                with self.subTest(k=k, n=n, alignment=alignment):
                    weight = torch.randint(-128, 128, (48, n // 32, k * 16),
                                           dtype=torch.int8, device="cuda")
                    scale = torch.full((48, n, 1), 0.0001, device="cuda")
                    x = torch.randint(-7, 8, (512, k), dtype=torch.int8, device="cuda")
                    x_scale = torch.full((512, 1), 0.01, device="cuda")
                    mi = torch.full((512,), -1, dtype=torch.int32, device="cuda")
                    mi[:64] = 0
                    mi[alignment:alignment + 130] = 1
                    live = mi >= 0
                    a = torch.full((512, n), 777, dtype=torch.bfloat16, device="cuda")
                    b = torch.full_like(a, -777)
                    gemm((x, x_scale), (weight, scale), a, mi, **kwargs)
                    gemm((x, x_scale), (weight, scale), b, mi, **kwargs)
                    torch.testing.assert_close(a[live], b[live], rtol=0, atol=0)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        gemm((x, x_scale), (weight, scale), b, mi, **kwargs)
                    for _ in range(2):
                        x.random_(-7, 8)
                        gemm((x, x_scale), (weight, scale), a, mi, **kwargs)
                        graph.replay()
                        torch.testing.assert_close(a[live], b[live], rtol=0, atol=0)
                    del graph, weight, scale, x, x_scale, a, b
        stream.synchronize()

    def test_live_bound_handles_empty_padding_bands(self):
        mi = torch.full((512,), -1, dtype=torch.int32, device="cuda")
        mi[:32] = 0
        mi[256:276] = 1
        count = torch.empty((1,), dtype=torch.int32, device="cuda")
        normal._compact_live_rows[(1,)](mi, count, 8, 8, num_warps=1)
        self.assertEqual(count.item(), 320)
        mi.fill_(-1)
        normal._compact_live_rows[(1,)](mi, count, 8, 8, num_warps=1)
        self.assertEqual(count.item(), 0)


if __name__ == "__main__":
    unittest.main()
