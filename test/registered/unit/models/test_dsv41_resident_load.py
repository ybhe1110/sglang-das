"""CPU regressions for DeepSeek V4.1 checkpoint and Engram residency."""

import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from sglang.srt.environ import envs
from sglang.srt.layers.engram import EngramEmbedding
from sglang.srt.layers.utils import engram_load
from sglang.srt.model_loader.weight_utils import RUNAI_STREAMER_TENSOR_ATTR
from sglang.srt.models import deepseek_v4 as v4
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _embedding(shared, enabled=True):
    # Rank 1 of 3 owns [3:7] of an 11-row shared table. A TP-local table
    # instead uses the actual column-aligned interval [5:9].
    embed = EngramEmbedding.__new__(EngramEmbedding)
    torch.nn.Module.__init__(embed)
    embed.host_table = SimpleNamespace(
        layout="shared" if shared else "per_rank",
        group=SimpleNamespace(rank_in_group=1, world_size=3),
        dirty=False,
    )
    embed.row_start, embed.rows = 5, 4
    embed._limit_load_memory = enabled
    return embed


class TestDSV41ResidentLoad(CustomTestCase):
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
                model = SimpleNamespace(
                    config=SimpleNamespace(
                        model_type=model_type, n_routed_experts=0, num_hidden_layers=1
                    ),
                    named_parameters=lambda: [("model.norm.weight", param)],
                    encoder_only=False,
                    vision=None,
                    language_only=True,
                    wo_a_fp8=False,
                    quant_config=None,
                    num_fused_shared_experts=0,
                    pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
                    remap_weight_name_to_dpsk_hf_format=v4.DeepseekV4ForCausalLM.remap_weight_name_to_dpsk_hf_format,
                    post_load_weights=lambda **kwargs: None,
                    model=SimpleNamespace(layers=[]),
                    _prewarm_mhc_kernels=lambda: None,
                )
                with (
                    envs.SGLANG_ENABLE_DSV41_LOAD_MEMORY_OPTIMIZATION.override(enabled),
                    patch.object(
                        v4.FusedMoE, "make_expert_params_mapping", return_value=[]
                    ),
                    patch("sglang.kernels.ops.gemm.bf16_fp32.prewarm_auto_bf16_fp32"),
                ):
                    v4.DeepseekV4ForCausalLM.load_weights(
                        model, [("norm.weight", torch.arange(4.0))]
                    )
                self.assertEqual(len(loaded), 1)
                self.assertEqual(loaded[0] == main_thread, inline)
                torch.testing.assert_close(param, torch.arange(4.0))

    def test_borrowed_weight_preserves_source_and_deferred_operand(self):
        weight = torch.arange(24.0).view(6, 4).to(torch.float8_e4m3fn)
        scale = torch.arange(1.0, 7.0).view(-1, 1)
        expected = (weight.float() * scale).bfloat16()
        views = dict(
            v4._borrow_dsv41_weights(
                [
                    ("norm.weight", weight),
                    ("mtp.0.head.weight", weight),
                    ("layers.0.engram.embed.weight", weight),
                ]
            )
        )
        self.assertEqual(views["norm.weight"].data_ptr(), weight.data_ptr())
        self.assertIs(views["mtp.0.head.weight"], weight)
        self.assertIs(views["layers.0.engram.embed.weight"], weight)
        self.assertFalse(hasattr(weight, RUNAI_STREAMER_TENSOR_ATTR))
        self.assertFalse(hasattr(weight.untyped_storage(), RUNAI_STREAMER_TENSOR_ATTR))

        for scale_first in (False, True):

            def stream():
                pair = [
                    ("head.weight", weight.clone()),
                    ("head.weight_scale_inv", scale.clone()),
                ]
                if scale_first:
                    pair.reverse()
                yield pair[0]
                pair[0][1].view(torch.uint8).zero_()
                yield pair[1]

            # Four FP32 rows per block, then a short final block.
            with patch.object(v4, "_DSV41_HEAD_CHUNK_BYTES", 64):
                loaded = dict(
                    v4._dequant_fp8_lm_head_streaming(
                        v4._borrow_dsv41_weights(stream()), limit_load_memory=True
                    )
                )
            torch.testing.assert_close(loaded["head.weight"], expected, rtol=0, atol=0)

    @unittest.skipUnless(os.path.isfile("/proc/self/smaps"), "Linux private mappings")
    def test_native_mapped_rows_and_private_changes(self):
        raw = torch.arange(176, dtype=torch.uint8).view(11, 16)
        # Container overlay mounts can report a different st_dev than smaps.
        temp_root = "/dev/shm" if os.access("/dev/shm", os.W_OK) else None
        with tempfile.TemporaryDirectory(dir=temp_root) as tmp, patch.object(
            engram_load, "_READ_BYTES", 7
        ):
            path = Path(tmp) / "a shard.safetensors"
            save_file({"table": raw}, str(path))
            for shared in (False, True):
                with safe_open(path, framework="pt", device="cpu") as f:
                    src = f.get_tensor("table")
                    for dtype in (
                        torch.uint8,
                        torch.bfloat16,
                        torch.float8_e4m3fn,
                        torch.float8_e8m0fnu,
                    ):
                        embed = _embedding(shared)
                        dst = torch.zeros_like(raw if shared else raw[:4])

                        def direct_only(dst, src):
                            self.assertTrue(engram_load.read_resident_rows(dst, src))
                            return True

                        with patch(
                            "sglang.srt.layers.engram.read_resident_rows",
                            side_effect=direct_only,
                        ) as read:
                            embed._load_rows(dst.view(dtype), src.view(dtype))
                        read.assert_called_once()
                        self.assertTrue(embed.host_table.dirty)
                        if shared:
                            self.assertTrue(torch.equal(dst[3:7], raw[3:7]))
                            self.assertFalse(dst[:3].any() or dst[7:].any())
                        else:
                            self.assertTrue(torch.equal(dst, raw[5:9]))
                    dst = torch.zeros_like(raw[5:9])
                    self.assertTrue(engram_load.read_resident_rows(dst, src[5:9]))
                    self.assertTrue(torch.equal(dst, raw[5:9]))
                    src[5, 0] = 255
                    self.assertFalse(engram_load.read_resident_rows(dst, src[5:9]))
                    _embedding(False)._load_rows(dst, src)
                    self.assertEqual(dst[0, 0].item(), 255)

    def test_partial_direct_read_is_fully_overwritten_and_neighbors_survive(self):
        src = torch.arange(44).view(11, 4)

        def short_read(dst, _):
            dst[0].fill_(-1)
            return False

        for enabled in (True, False):
            embed = _embedding(True, enabled)
            dst = torch.zeros_like(src)
            with patch(
                "sglang.srt.layers.engram.read_resident_rows", side_effect=short_read
            ) as read:
                embed._load_rows(dst, src)
            self.assertEqual(read.call_count, int(enabled))
            self.assertTrue(torch.equal(dst[3:7], src[3:7]))
            self.assertFalse(dst[:3].any() or dst[7:].any())
            self.assertTrue(embed.host_table.dirty)

    def test_incompatible_or_replaced_file_does_not_write(self):
        src = torch.zeros((4, 4), dtype=torch.uint8)
        dst = torch.full_like(src, 9)
        with patch.object(engram_load, "_file_region", side_effect=AssertionError):
            for other in (src.float(), src[:2], src.t()):
                self.assertFalse(engram_load.read_resident_rows(dst, other))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "table.safetensors"
            path.write_bytes(bytes(16))
            info = path.stat()
            for inode, offset in ((info.st_ino + 1, 0), (info.st_ino, 1)):
                region = (path, info.st_dev, inode, offset)
                with patch.object(engram_load, "_file_region", return_value=region):
                    self.assertFalse(engram_load.read_resident_rows(dst, src))
        self.assertTrue((dst == 9).all())


if __name__ == "__main__":
    unittest.main()
