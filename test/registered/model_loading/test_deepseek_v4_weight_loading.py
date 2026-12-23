"""Exercise the full V4 loader, whose model imports require the HCU stack."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.models import deepseek_v4
from sglang.test.ci.ci_register import register_hcu_ci
from sglang.test.test_utils import CustomTestCase

register_hcu_ci(est_time=12, suite="stage-a-test-1-hcu-small")


class TestDeepseekV4WeightLoading(CustomTestCase):
    def setUp(self):
        self.weight = torch.tensor(
            [[2.0, 4.0, 6.0, 8.0], [4.0, 8.0, 12.0, 16.0]],
            dtype=torch.float32,
        ).to(torch.float8_e4m3fn)
        self.scale = torch.tensor([[0.25], [0.5]], dtype=torch.float32)
        self.expected = (self.weight.float() * self.scale).to(torch.bfloat16)

    def _load(self, params, weights, *, model_type="deepseek_v41", enabled=True):
        model = SimpleNamespace(
            config=SimpleNamespace(
                model_type=model_type, n_routed_experts=0, num_hidden_layers=2
            ),
            named_parameters=lambda: params.items(),
            encoder_only=False,
            vision=None,
            language_only=True,
            wo_a_fp8=False,
            quant_config=None,
            num_fused_shared_experts=0,
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
            remap_weight_name_to_dpsk_hf_format=deepseek_v4.DeepseekV4ForCausalLM.remap_weight_name_to_dpsk_hf_format,
            post_load_weights=lambda **kwargs: None,
            model=SimpleNamespace(layers=[], start_layer=1, end_layer=2),
            _prewarm_mhc_kernels=lambda: None,
        )
        with (
            envs.SGLANG_ENABLE_DSV41_LOAD_MEMORY_OPTIMIZATION.override(enabled),
            patch.object(
                deepseek_v4.FusedMoE, "make_expert_params_mapping", return_value=[]
            ),
            patch("sglang.kernels.ops.gemm.bf16_fp32.prewarm_auto_bf16_fp32"),
        ):
            deepseek_v4.DeepseekV4ForCausalLM.load_weights(model, weights)

    def test_local_bf16_reaches_loader_without_staging(self):
        """Do not clone stable CPU layers or wait for scales that do not exist."""
        param = torch.nn.Parameter(
            torch.zeros(4, 4, dtype=torch.bfloat16), requires_grad=False
        )
        source = torch.ones_like(param)
        seen = []

        def load(p, value):
            seen.append(value.data_ptr())
            p.data.copy_(value)

        def weights():
            yield "layers.0.attn.wo_a.weight", self.weight
            yield "layers.1.attn.wo_a.weight", source
            self.assertEqual(seen, [source.data_ptr()])
            yield "layers.0.attn.wo_a.scale", self.scale

        param.weight_loader = load
        self._load({"model.layers.1.self_attn.wo_a.weight": param}, weights())
        torch.testing.assert_close(param, source)

    def test_loader_consumes_cpu_weights_before_advancing_only_for_main_v41(self):
        main_thread = threading.get_ident()
        for model_type, enabled, inline in (
            ("deepseek_v41", True, True),
            ("deepseek_v41", False, False),
            ("deepseek_v4", True, False),
        ):
            with self.subTest(model=model_type, enabled=enabled):
                loaded = []
                param = torch.nn.Parameter(torch.zeros(4), requires_grad=False)

                def load(p, value):
                    loaded.append(threading.get_ident())
                    p.data.copy_(value)

                param.weight_loader = load
                self._load(
                    {"model.norm.weight": param},
                    [("norm.weight", torch.arange(4.0))],
                    model_type=model_type,
                    enabled=enabled,
                )
                self.assertEqual(len(loaded), 1)
                self.assertEqual(loaded[0] == main_thread, inline)
                torch.testing.assert_close(param, torch.arange(4.0))

    def test_load_weights_dequantizes_only_a_bf16_head(self):
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                weight = torch.nn.Parameter(
                    torch.empty_like(self.weight, dtype=dtype), requires_grad=False
                )
                weight.weight_loader = lambda param, value: param.data.copy_(value)
                params = {"lm_head.weight": weight}
                if dtype == torch.float8_e4m3fn:
                    scale = torch.nn.Parameter(
                        torch.empty_like(self.scale), requires_grad=False
                    )
                    scale.weight_loader = lambda param, value: param.data.copy_(value)
                    params["lm_head.weight_scale_inv"] = scale
                self._load(
                    params,
                    [
                        ("head.weight", self.weight),
                        ("head.weight_scale_inv", self.scale),
                    ],
                )
                expected = self.expected if dtype == torch.bfloat16 else self.weight
                torch.testing.assert_close(
                    weight.float(), expected.float(), rtol=0, atol=0
                )
                if dtype == torch.float8_e4m3fn:
                    torch.testing.assert_close(scale, self.scale, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
