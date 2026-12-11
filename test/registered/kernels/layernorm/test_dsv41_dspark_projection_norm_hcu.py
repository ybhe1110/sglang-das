import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.models import deepseek_v4_dspark as dspark
from sglang.srt.utils import is_hcu
from sglang.test.ci.ci_register import register_hcu_ci
from sglang.test.test_utils import CustomTestCase

register_hcu_ci(est_time=60, suite="stage-b-test-1-hcu-small")


class PrivateProjection:
    def __call__(self, x):
        output = x.clone()
        self.output_pointer = output.data_ptr()
        return output, None


@unittest.skipUnless(torch.cuda.is_available() and is_hcu(), "HCU required")
class TestDSparkProjectionNormHcu(CustomTestCase):
    def model(self, force_native=False):
        norm = RMSNorm(5120, force_native=force_native).to(device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            norm.weight.uniform_(0.1, 1.5)
        stage = SimpleNamespace(main_proj=PrivateProjection(), main_norm=norm)
        return SimpleNamespace(stages=[stage])

    @staticmethod
    def forward(model, x):
        return dspark.DeepseekV4ForCausalLMDSpark.project_target_hidden(model, x)

    def check_case(self, rows):
        model = self.model()
        torch.manual_seed(rows + 20261120)
        x = torch.randn((rows, 5120), device="cuda", dtype=torch.bfloat16)
        x[0].zero_()
        expected = model.stages[0].main_norm(x)
        actual = self.forward(model, x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(actual.data_ptr(), model.stages[0].main_proj.output_pointer)
        self.assertFalse(torch.equal(actual, x))
        self.assertTrue(torch.all(x[0] == 0).item())

    def test_real_hidden_width_and_large_prefill(self):
        with torch.inference_mode():
            for rows in (1, 16, 128, 4096, 32768):
                with self.subTest(rows=rows):
                    model = self.model()
                    x = torch.randn((rows, 5120), device="cuda", dtype=torch.bfloat16)
                    expected = model.stages[0].main_norm(x)
                    original = x.clone()
                    actual = self.forward(model, x)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(x, original, rtol=0, atol=0)
                    self.assertEqual(actual.data_ptr(), model.stages[0].main_proj.output_pointer)

    def test_nondefault_stream_and_graph(self):
        stream = torch.cuda.Stream()
        with torch.inference_mode(), torch.cuda.stream(stream):
            self.check_case(4096)
            model = self.model()
            x = torch.randn((128, 5120), device="cuda", dtype=torch.bfloat16)
            self.forward(model, x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self.forward(model, x)
            for _ in range(3):
                x.normal_()
                expected = model.stages[0].main_norm(x)
                graph.replay()
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
        stream.synchronize()

    def test_native_override_and_platform_fallback(self):
        with torch.inference_mode():
            for native, hcu in ((True, True), (False, False)):
                model = self.model(force_native=native)
                x = torch.randn((16, 5120), device="cuda", dtype=torch.bfloat16)
                expected = model.stages[0].main_norm(x)
                with patch.object(dspark, '_is_hcu', hcu):
                    actual = self.forward(model, x)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertNotEqual(actual.data_ptr(), model.stages[0].main_proj.output_pointer)

    def test_batch_invariant_dispatch_is_preserved(self):
        with torch.inference_mode():
            model = self.model()
            norm = model.stages[0].main_norm
            x = torch.randn((16, 5120), device="cuda", dtype=torch.bfloat16)
            expected = torch.ones_like(x)
            with patch('sglang.srt.layers.layernorm.is_batch_invariant_mode_enabled',
                       return_value=True), patch.object(norm, 'forward',
                                                       return_value=expected) as original:
                actual = self.forward(model, x)
            self.assertIs(actual, expected)
            original.assert_called_once()

    def test_projection_chain_peak_omits_second_full_output(self):
        with torch.inference_mode():
            model = self.model()
            x = torch.randn((32768, 5120), device="cuda", dtype=torch.bfloat16)
            peaks = []
            for optimized in (False, True):
                torch.cuda.synchronize()
                baseline = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                if optimized:
                    result = self.forward(model, x)
                else:
                    result = model.stages[0].main_norm(model.stages[0].main_proj(x)[0])
                torch.cuda.synchronize()
                peaks.append(torch.cuda.max_memory_allocated() - baseline)
                del result
            self.assertGreaterEqual(peaks[0] - peaks[1], x.numel()*x.element_size())
            print(f"DSPARK projection+norm extra peak bytes: {peaks[0]} -> {peaks[1]}")


if __name__ == "__main__":
    unittest.main()
