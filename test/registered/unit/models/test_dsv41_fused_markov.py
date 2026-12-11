"""HCU Markov cache lifecycle and the model's FP8 greedy graph dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.distributed.device_communicators.vocab_gather import LocalVocabGather
from sglang.srt.environ import envs
from sglang.srt.layers.quantization import dsv41_channelwise_fp8
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.models.deepseek_v4_dspark import (
    DeepseekV4ForCausalLMDSpark,
    DSparkV4MarkovHead,
)
from sglang.srt.models.dspark import VocabShard
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftNoise,
    draft_markov_block,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync
from sglang.srt.utils import is_hcu
from sglang.test.ci.ci_register import register_hcu_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: validates LightOp FP8 cache rows and gfx938 graph dispatch.
register_hcu_ci(est_time=60, suite="stage-b-test-1-hcu-small")


def make_head(vocab=512):
    # Real tensors/quant methods, with only the distributed geometry supplied
    # locally: no process group or full DeepSeek checkpoint is needed.
    head = DSparkV4MarkovHead.__new__(DSparkV4MarkovHead)
    torch.nn.Module.__init__(head)
    head.vocab_size, head.markov_rank = vocab, 256
    head._is_dsv41 = True
    head._opt_markov_w2_bf16 = True
    head._tp_shard = SimpleNamespace(tp_size=1, org_vocab_start=0, org_vocab_end=vocab)
    head._shard_group = SimpleNamespace(world_size=1)
    head.vocab_shard = VocabShard(start=0, gather=LocalVocabGather())
    head.markov_w1 = torch.nn.Embedding(vocab, 256, dtype=torch.bfloat16, device="cuda")
    head.markov_w1.quant_method = UnquantizedEmbeddingMethod()
    head.markov_w1.output_dtype = None
    head.markov_w2 = torch.nn.Linear(
        256, vocab, bias=False, dtype=torch.bfloat16, device="cuda"
    )
    dsv41_channelwise_fp8.install(head.markov_w2)
    head.markov_w1.weight.zero_()
    weight = torch.zeros(vocab, 256, device="cuda")
    for token in range(3):
        head.markov_w1.weight[token, token] = 1
        weight[(token + 1) % 3, token] = 4
    head.markov_w2.weight.copy_(weight.to(torch.float8_e4m3fn))
    head.markov_w2.weight_scale_inv.fill_(1)
    head.register_buffer("_markov_embedding_fp8", None, persistent=False)
    head.register_buffer("_markov_embedding_scale", None, persistent=False)
    head._fused_markov_dispatches = set()
    return head


def sample_block(head, base, anchor, *, tp_sync=None):
    tokens, _ = draft_markov_block(
        markov_head=head,
        base_logits=base,
        anchor_tokens=anchor,
        draft_hidden=None,
        step_temperatures=torch.zeros(base.shape[0], device=base.device),
        noise=DraftNoise(
            key=0, offset=torch.zeros(1, dtype=torch.int64, device=base.device)
        ),
        tp_sync=(
            tp_sync
            if tp_sync is not None
            else SpecTpSync(SimpleNamespace(world_size=1))
        ),
        greedy_draft=True,
    )
    return tokens


def reference(head, base, anchor):
    prev = anchor.long()
    tokens = []
    for step in range(base.shape[1]):
        latent = head.markov_w1(prev)
        bias = dsv41_channelwise_fp8.linear(
            latent, head.markov_w2.weight, head.markov_w2.weight_scale_inv
        )
        prev = (base[:, step, : head.vocab_size].float() + bias.float()).argmax(-1)
        tokens.append(prev)
    return torch.stack(tokens, dim=1)


@unittest.skipUnless(is_hcu() and torch.cuda.is_available(), "HCU required")
class TestDsv41FusedMarkov(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938":
            raise unittest.SkipTest("gfx938 MFMA required")

    @torch.inference_mode()
    def test_cache_matches_per_step_quantization_and_refreshes_in_place(self):
        from lightop.quant import per_token_quant_fp8

        head = make_head()
        torch.manual_seed(41)
        head.markov_w1.weight[4:].normal_()
        # Zero and very small rows exercise the vendor quantizer's scale floor.
        head.markov_w1.weight[4].zero_()
        head.markov_w1.weight[5].fill_(1e-12)
        indices = torch.tensor([4, 1, 5, 1, 511, 0, 256], device="cuda")
        model = DeepseekV4ForCausalLMDSpark.__new__(DeepseekV4ForCausalLMDSpark)
        torch.nn.Module.__init__(model)
        model.markov_head = head
        with envs.SGLANG_DSPARK_OPT_DSV41_FUSED_MARKOV.override(True):
            model.post_load_weights()
            pointers = (
                head._markov_embedding_fp8.data_ptr(),
                head._markov_embedding_scale.data_ptr(),
            )
            for refresh in (False, True):
                if refresh:
                    head.markov_w1.weight[1].fill_(0.125)
                    model.post_load_weights()
                quantized, scale = per_token_quant_fp8(head.markov_w1(indices))
                actual = head._markov_embedding_fp8.view(torch.uint8)[indices]
                torch.testing.assert_close(
                    actual, quantized.view(torch.uint8), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    head._markov_embedding_scale[indices], scale, rtol=0, atol=0
                )
                self.assertEqual(
                    pointers,
                    (
                        head._markov_embedding_fp8.data_ptr(),
                        head._markov_embedding_scale.data_ptr(),
                    ),
                )
            self.assertNotIn("_markov_embedding_fp8", head.state_dict())

    @torch.inference_mode()
    def test_staged_model_graph_and_old_wheel_fallback(self):
        from sglang.kernels.ops.speculative.dspark import dsv41_markov_lightop

        if not dsv41_markov_lightop.has_dsv41_lightop_markov(
            tile_rows=64, packed_argmax=True, packed_merge=True, k_stage=64
        ):
            self.skipTest("LightOp K64 and packed reduction arguments are not installed")
        head = make_head(vocab=129280)
        anchor = torch.arange(7, device="cuda") % 3
        base = torch.zeros(7, 5, head.vocab_size, device="cuda", dtype=torch.bfloat16)
        capability = dsv41_markov_lightop.has_dsv41_lightop_markov
        with envs.SGLANG_DSPARK_OPT_DSV41_FUSED_MARKOV.override(True):
            head.prepare_fused_markov_fp8()
            for wheel_mode in ("current", "tile_only", "old"):
                def available(**options):
                    if wheel_mode == "old":
                        return options.get("tile_rows", 128) == 128
                    if wheel_mode == "tile_only" and options.get("k_stage", 256) != 256:
                        return False
                    return capability(**options)

                with self.subTest(wheel_mode=wheel_mode), patch.object(
                    dsv41_markov_lightop,
                    "has_dsv41_lightop_markov",
                    side_effect=available,
                ):
                    with self.assertLogs(
                        "sglang.srt.models.deepseek_v4_dspark", level="INFO"
                    ) as dispatch_log:
                        for _ in range(3):
                            head._sample_block_greedy_dsv41(
                                base, first_prev_tokens=anchor
                            )
                    self.assertEqual(len(dispatch_log.output), 1)
                    self.assertIn(
                        f"tile_rows={128 if wheel_mode == 'old' else 64}",
                        dispatch_log.output[0],
                    )
                    self.assertIn(
                        f"k_stage={64 if wheel_mode == 'current' else 256}",
                        dispatch_log.output[0],
                    )
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        actual = sample_block(head, base, anchor)
                    self.assertIsNotNone(actual)
                    for shift in (1, 2):
                        anchor.copy_((torch.arange(7, device="cuda") + shift) % 3)
                        base.zero_()
                        base[:, 2, shift] = 8
                        graph.replay()
                        torch.testing.assert_close(
                            actual, reference(head, base, anchor), rtol=0, atol=0
                        )

    @torch.inference_mode()
    def test_staged_model_second_request_grid(self):
        from sglang.kernels.ops.speculative.dspark.dsv41_markov_lightop import (
            has_dsv41_lightop_markov,
        )

        if not has_dsv41_lightop_markov(
            tile_rows=64, packed_argmax=True, packed_merge=True, k_stage=64
        ):
            self.skipTest("LightOp staged Markov extension is not installed")
        head = make_head(vocab=129280)
        base = torch.zeros(17, 2, head.vocab_size, device="cuda", dtype=torch.bfloat16)
        anchor = torch.arange(17, device="cuda") % 3
        with envs.SGLANG_DSPARK_OPT_DSV41_FUSED_MARKOV.override(True):
            head.prepare_fused_markov_fp8()
            actual = head._sample_block_greedy_dsv41(base, first_prev_tokens=anchor)
            self.assertIsNotNone(actual)
            torch.testing.assert_close(actual, reference(head, base, anchor), rtol=0, atol=0)

    @torch.inference_mode()
    def test_model_graph_replay_sees_refreshed_cache_and_new_anchor(self):
        from sglang.kernels.ops.speculative.dspark.dsv41_markov_lightop import (
            has_dsv41_lightop_markov,
        )

        if not has_dsv41_lightop_markov():
            self.skipTest("LightOp native FP8 Markov extension is not installed")
        head = make_head()
        anchor = torch.arange(7, device="cuda") % 3
        base = torch.zeros(7, 5, 512, device="cuda")
        with envs.SGLANG_DSPARK_OPT_DSV41_FUSED_MARKOV.override(True):
            head.prepare_fused_markov_fp8()
            self.assertIsNotNone(
                head._sample_block_greedy_dsv41(base, first_prev_tokens=anchor)
            )
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    sample_block(head, base, anchor)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = sample_block(head, base, anchor)
            for shift in (1, 2):
                anchor.copy_((torch.arange(7, device="cuda") + shift) % 3)
                head.markov_w1.weight[0].zero_()
                head.markov_w1.weight[0, shift] = 1
                head.prepare_fused_markov_fp8()
                base.zero_()
                base[:, 2, shift] = 8
                graph.replay()
                expected = reference(head, base, anchor)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_missing_native_extension_keeps_vendor_fp8_path(self):
        head = make_head()
        base = torch.zeros(7, 5, 512, device="cuda")
        anchor = torch.arange(7, device="cuda") % 3
        with envs.SGLANG_DSPARK_OPT_DSV41_FUSED_MARKOV.override(True):
            head.prepare_fused_markov_fp8()
            with patch(
                "sglang.kernels.ops.speculative.dspark.dsv41_markov_lightop.has_dsv41_lightop_markov",
                return_value=False,
            ):
                self.assertIsNone(
                    head._sample_block_greedy_dsv41(base, first_prev_tokens=anchor)
                )
                actual = sample_block(head, base, anchor)
                torch.testing.assert_close(
                    actual, reference(head, base, anchor), rtol=0, atol=0
                )

    @torch.inference_mode()
    def test_tp_sync_uses_contiguous_tokens_before_next_step(self):
        """A strided token column corrupts NCCL's linear-memory broadcast."""
        from sglang.kernels.ops.speculative.dspark.dsv41_markov_lightop import (
            has_dsv41_lightop_markov,
        )

        if not has_dsv41_lightop_markov():
            self.skipTest("LightOp native FP8 Markov extension is not installed")
        head = make_head()
        anchor = torch.arange(7, device="cuda") % 3
        base = torch.zeros(7, 5, 512, device="cuda")

        def sync(site, tokens):
            self.assertTrue(tokens.is_contiguous())
            # Model rank 0 overriding the local winner; the next step must
            # consume the synchronized token, rather than the original one.
            tokens.add_(1).remainder_(3)
            return tokens

        tp_sync = SimpleNamespace(enabled=lambda site: True, sync=sync)
        with envs.SGLANG_DSPARK_OPT_DSV41_FUSED_MARKOV.override(True):
            head.prepare_fused_markov_fp8()
            actual = sample_block(head, base, anchor, tp_sync=tp_sync)
        expected = (anchor[:, None] + 2 * torch.arange(1, 6, device="cuda")) % 3
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_unprepared_or_unsupported_fp8_uses_existing_path(self):
        head = make_head()
        anchor = torch.zeros(7, dtype=torch.int64, device="cuda")
        base = torch.zeros(7, 5, 512, device="cuda")
        with envs.SGLANG_DSPARK_OPT_DSV41_FUSED_MARKOV.override(True):
            self.assertIsNone(
                head._sample_block_greedy_dsv41(base, first_prev_tokens=anchor)
            )
            head.prepare_fused_markov_fp8()
            too_many_rows = torch.zeros(33, 5, 512, device="cuda")
            self.assertIsNone(
                head._sample_block_greedy_dsv41(
                    too_many_rows,
                    first_prev_tokens=torch.zeros(33, device="cuda", dtype=torch.int64),
                )
            )
            head.markov_w2.quant_method = object()
            self.assertIsNone(
                head._sample_block_greedy_dsv41(base, first_prev_tokens=anchor)
            )
        with envs.SGLANG_DSPARK_OPT_DSV41_FUSED_MARKOV.override(False):
            self.assertIsNone(
                head._sample_block_greedy_dsv41(base, first_prev_tokens=anchor)
            )


if __name__ == "__main__":
    unittest.main()
