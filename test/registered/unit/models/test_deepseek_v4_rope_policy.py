"""Unit tests for DeepSeek-V4 layer-level RoPE selection."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import sglang.srt.models.deepseek_v4 as deepseek_v4
from sglang.kernels.ops.attention.deepseek_v4_rope import precompute_freqs_cis
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _ModuleStub(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


class _RMSNormStub(_ModuleStub):
    def __init__(self, hidden_size, *args, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))


class _RoPEConsumerStub(_ModuleStub):
    def __init__(self, *args, freqs_cis, rotary_emb=None, **kwargs):
        super().__init__()
        self.freqs_cis = freqs_cis
        self.rotary_emb = rotary_emb


class _RotaryEmbeddingStub(_ModuleStub):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.rope_scaling = kwargs["rope_scaling"]


class TestDeepseekV4RoPEPolicy(CustomTestCase):
    @staticmethod
    def _config(compress_ratio):
        return SimpleNamespace(
            model_type="deepseek_v4",
            kv_source_layer_ids=[],
            index_source_layer_ids=[],
            hidden_size=16,
            qk_rope_head_dim=64,
            qk_nope_head_dim=64,
            head_dim=128,
            num_attention_heads=2,
            num_key_value_heads=1,
            o_groups=2,
            q_lora_rank=8,
            o_lora_rank=8,
            rms_norm_eps=1e-6,
            compress_ratios=[compress_ratio],
            q_head_norm=True,
            rope_theta=10_000,
            compress_rope_theta=160_000,
            max_position_embeddings=128,
            rope_scaling={
                "original_max_position_embeddings": 65_536,
                "factor": 16.0,
                "beta_fast": 32,
                "beta_slow": 1,
                "type": "yarn",
            },
        )

    def _make_layer(
        self,
        compress_ratio,
        *,
        num_draft_tokens=None,
        hip=False,
        dsv41=False,
        speculative_algorithm=None,
    ):
        config = self._config(compress_ratio)
        if dsv41:
            config.model_type = "deepseek_v41"
        with (
            get_context().override_server_args(
                device="cpu",
                speculative_num_draft_tokens=num_draft_tokens,
                speculative_algorithm=speculative_algorithm,
                speculative_adaptive=False,
            ),
            get_parallel().override(attn_tp_rank=0, attn_tp_size=1, tp_size=1),
            envs.SGLANG_OPT_FUSE_WQA_WKV.override(False),
            envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(False),
            patch.object(deepseek_v4, "_FP8_WO_A_GEMM", False),
            patch.object(deepseek_v4, "_is_hip", hip),
            patch.object(deepseek_v4, "_is_hcu", hip),
            patch.object(deepseek_v4, "_is_cuda", False),
            patch.object(deepseek_v4, "_is_npu", False),
            patch.object(deepseek_v4, "_fused_wo_a_arch_supported", return_value=False),
            # Device-specific weight preparation is unrelated to table bounds.
            patch.object(
                deepseek_v4, "_hip", SimpleNamespace(init_mqa_layer=lambda *args: None)
            ),
            patch.object(deepseek_v4, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(deepseek_v4, "ReplicatedLinear", _ModuleStub),
            patch.object(deepseek_v4, "ColumnParallelLinear", _ModuleStub),
            patch.object(deepseek_v4, "RowParallelLinear", _ModuleStub),
            patch.object(deepseek_v4, "RMSNorm", _RMSNormStub),
            patch.object(
                deepseek_v4,
                "get_rope_wrapper",
                side_effect=lambda *args, **kwargs: _RotaryEmbeddingStub(
                    *args, **kwargs
                ),
            ),
            patch.object(deepseek_v4, "Compressor", _RoPEConsumerStub),
            patch.object(deepseek_v4, "C4Indexer", _RoPEConsumerStub),
            patch.object(deepseek_v4, "RadixAttention", _ModuleStub),
        ):
            return deepseek_v4.MQALayer(
                config=config,
                layer_id=0,
            )

    def test_pure_swa_layer_uses_unscaled_main_rope(self):
        layer = self._make_layer(0)
        expected = precompute_freqs_cis(
            dim=64,
            seqlen=128,
            original_seq_len=0,
            base=10_000,
            factor=16.0,
            beta_fast=32,
            beta_slow=1,
        )

        torch.testing.assert_close(layer.freqs_cis, expected)
        self.assertIsNone(layer.rotary_emb.rope_scaling)
        self.assertIsNone(layer.compressor)
        self.assertIsNone(layer.indexer)

    def test_c4_and_c128_layers_share_yarn_compress_rope(self):
        for compress_ratio in (4, 128):
            with self.subTest(compress_ratio=compress_ratio):
                layer = self._make_layer(compress_ratio)
                expected_compressed = precompute_freqs_cis(
                    dim=64,
                    seqlen=128,
                    original_seq_len=65_536,
                    base=160_000,
                    factor=16.0,
                    beta_fast=32,
                    beta_slow=1,
                )

                torch.testing.assert_close(layer.freqs_cis, expected_compressed)
                self.assertIs(layer.compressor.freqs_cis, layer.freqs_cis)
                self.assertIs(layer.compressor.rotary_emb, layer.rotary_emb)
                self.assertEqual(
                    layer.rotary_emb.rope_scaling["rope_type"], "deepseek_yarn"
                )
                if compress_ratio == 4:
                    self.assertIs(layer.indexer.freqs_cis, layer.compressor.freqs_cis)
                    self.assertIs(layer.indexer.rotary_emb, layer.compressor.rotary_emb)

    def test_speculative_lookahead_past_context_has_rope_rows(self):
        """The last live request must evaluate its entire verify window safely.

        The 1M incident indexed beyond the original RoPE allocation before
        completion clipping discarded the extra candidates. Exercise that same
        boundary with a small context, including the HIP-derived cos/sin tables.
        """
        positions = torch.arange(126, 132)
        for compress_ratio in (0, 1, 2, 4, 128):
            with self.subTest(compress_ratio=compress_ratio):
                baseline = self._make_layer(compress_ratio, dsv41=True)
                layer = self._make_layer(
                    compress_ratio, num_draft_tokens=6, hip=True, dsv41=True
                )
                self.assertTrue(
                    torch.isfinite(layer.freqs_cis.index_select(0, positions)).all()
                )
                self.assertTrue(torch.equal(layer.freqs_cis[:128], baseline.freqs_cis))
                self.assertEqual(layer.freqs_cis.shape[0], 134)
                for table, expected in (
                    (layer.cos_cache, layer.freqs_cis.real),
                    (layer.sin_cache, layer.freqs_cis.imag),
                ):
                    actual = table.index_select(0, positions).flatten(1)
                    torch.testing.assert_close(
                        actual, expected[positions].to(torch.bfloat16), rtol=0, atol=0
                    )
                if compress_ratio in (4, 128):
                    self.assertIs(layer.compressor.freqs_cis, layer.freqs_cis)
                if compress_ratio == 4:
                    self.assertIs(layer.indexer.freqs_cis, layer.freqs_cis)

    def test_dspark_reserves_two_overlapping_draft_windows(self):
        layer = self._make_layer(
            0,
            num_draft_tokens=6,
            hip=True,
            dsv41=True,
            speculative_algorithm="DSPARK",
        )
        self.assertEqual(layer.freqs_cis.shape[0], 140)
        self.assertTrue(torch.isfinite(layer.freqs_cis[139]).all())
        self.assertEqual(layer.cos_cache.shape[0], 140)
        self.assertEqual(layer.sin_cache.shape[0], 140)


if __name__ == "__main__":
    unittest.main()
