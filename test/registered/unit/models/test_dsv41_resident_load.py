"""CPU regressions for DeepSeek V4.1 checkpoint and Engram residency."""

import io
import os
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from sglang.srt.layers.utils import deepseek_v4_load as v4
from sglang.srt.layers.utils import engram_load
from sglang.srt.utils.runai_utils import RUNAI_STREAMER_TENSOR_ATTR
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _load_rows(dst, src, shared, enabled=True):
    # Rank 1 of 3 owns [3:7] of an 11-row shared table. A TP-local table
    # instead uses the actual column-aligned interval [5:9].
    table = SimpleNamespace(
        layout="shared" if shared else "per_rank",
        group=SimpleNamespace(rank_in_group=1, world_size=3),
        dirty=False,
    )
    engram_load.load_engram_rows(
        dst, src, host_table=table, row_start=5, row_count=4, limit_load_memory=enabled
    )
    return table


class TestDSV41ResidentLoad(CustomTestCase):
    def test_wo_a_mapped_bf16_is_consumed_before_next_layer(self):
        """A BF16 projection has no scale to wait for, even on a PP rank."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layer.safetensors"
            save_file({"w": torch.ones(8, 8, dtype=torch.bfloat16)}, str(path))
            with safe_open(path, framework="pt", device="cpu") as f:
                weight = f.get_tensor("w")
                name = "layers.1.attn.wo_a.weight"

                def source():
                    yield "model.layers.0.attn.wo_a.weight", weight
                    yield name, weight
                    self.fail("Advanced beyond the local layer before loading it")

                stream = v4._dequant_fp8_wo_a_streaming(
                    v4.local_layer_weights(source(), 1, 2), limit_load_memory=True
                )
                key, result = next(stream)
                self.assertEqual(key, name)
                self.assertIs(result, weight)
                stream.close()

    def test_delayed_scales_only_copy_reused_streamer_buffers(self):
        """Only a streamer can overwrite its first operand before the scale arrives."""
        weight = torch.arange(24.0).view(6, 4).to(torch.float8_e4m3fn)
        scale = torch.arange(1.0, 7.0).view(-1, 1)
        expected = (weight.float() * scale).bfloat16()
        for prefix, convert in (
            ("head", v4._dequant_fp8_lm_head_streaming),
            ("layers.0.attn.wo_a", v4._dequant_fp8_wo_a_streaming),
        ):
            for scale_first in (False, True):
                for reused in (False, True):
                    with self.subTest(
                        prefix=prefix, scale_first=scale_first, reused=reused
                    ):
                        pair = [
                            (prefix + ".weight", weight.clone()),
                            (prefix + ".weight_scale_inv", scale.clone()),
                        ]
                        if scale_first:
                            pair.reverse()
                        first = weakref.ref(pair[0][1])
                        if reused:
                            setattr(pair[0][1], RUNAI_STREAMER_TENSOR_ATTR, True)

                        def stream():
                            yield pair[0]
                            if reused:
                                pair[0][1].view(torch.uint8).zero_()
                            del pair[0]
                            # Advance past the first operand. Only the pending
                            # pair should still own an ordinary checkpoint tensor.
                            yield "norm.weight", torch.ones(1)
                            if not reused:
                                self.assertIsNotNone(first())
                            yield pair[0]

                        # Four FP32 rows per block, then a short final block.
                        with patch.object(v4, "_DSV41_DEQUANT_CHUNK_BYTES", 64):
                            loaded = dict(convert(stream(), limit_load_memory=True))
                        torch.testing.assert_close(
                            loaded[prefix + ".weight"], expected, rtol=0, atol=0
                        )

    def test_block_scaled_wo_a_short_last_tile(self):
        """Tiling must not split a 32x32 or 128x128 scale group."""
        for block in (32, 128):
            for dtype in (torch.float32, torch.float8_e8m0fnu):
                with self.subTest(block=block, dtype=dtype):
                    shape = (3 * block, 2 * block)
                    weight = (
                        (torch.arange(shape[0] * shape[1]) % 29 - 14)
                        .view(shape)
                        .float()
                        .to(torch.float8_e4m3fn)
                    )
                    scale = torch.tensor([[0.5, 2.0], [0.25, 4.0], [8.0, 1.0]]).to(
                        dtype
                    )
                    expected = (
                        weight.float()
                        * scale.float()
                        .repeat_interleave(block, 0)
                        .repeat_interleave(block, 1)
                    ).bfloat16()
                    with patch.object(
                        v4, "_DSV41_DEQUANT_CHUNK_BYTES", (2 * block + 1) * shape[1] * 4
                    ):
                        actual = v4._dequant_fp8(weight, scale, limit_load_memory=True)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            v4._dequant_fp8(weight, torch.ones(5, 2), limit_load_memory=True)

    def test_pp_filter_precedes_fp8_pairing(self):
        """Remote unpaired tensors must not enter a local FP8 conversion."""
        weight = torch.ones(4, 4, dtype=torch.float8_e4m3fn)
        scale = torch.full((1, 1), 3.0)
        local = "model.layers.1.attn.wo_a"
        stream = [
            ("layers.0.attn.wo_a.weight", weight),
            (local + ".weight", weight),
            ("norm.weight", scale),
            (local + ".scale", scale),
            ("layers.2.attn.wo_a.scale", scale),
        ]
        result = dict(
            v4._dequant_fp8_wo_a_streaming(
                v4.local_layer_weights(stream, 1, 2), limit_load_memory=True
            )
        )
        self.assertEqual(set(result), {local + ".weight", "norm.weight"})
        torch.testing.assert_close(
            result[local + ".weight"], torch.full((4, 4), 3.0, dtype=torch.bfloat16)
        )

    @unittest.skipUnless(hasattr(os, "makedev"), "Linux device IDs")
    def test_direct_read_requires_both_counters_in_the_same_mapping(self):
        """A private edit may have left RAM but still override the file in swap."""
        header = "1000-3000 rw-p 00000010 08:01 123 /tmp/shard.safetensors\n"
        anon, swap = "Anonymous: 0 kB\n", "Swap: 0 kB\n"
        other = "3000-5000 rw-p 00000000 08:01 456 /tmp/other.safetensors\n"
        for fields in (
            anon + "Swap: 4 kB\n",
            swap + "Anonymous: 4 kB\n",
            anon + "Swap: bad kB\n",
            anon + "SwapPss: 0 kB\n",
            swap,
            anon,
            anon + other + anon + swap,
            swap + other + anon + swap,
        ):
            with self.subTest(fields=fields), patch(
                "builtins.open", return_value=io.StringIO(header + fields)
            ):
                self.assertIsNone(engram_load._file_region(0x1100, 4096))
        with patch("builtins.open", return_value=io.StringIO(header + swap + anon)):
            self.assertEqual(
                engram_load._file_region(0x1100, 4096),
                ("/tmp/shard.safetensors", os.makedev(8, 1), 123, 0x110),
            )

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
                        dst = torch.zeros_like(raw if shared else raw[:4])

                        original_read = engram_load.read_resident_rows

                        def direct_only(dst, src):
                            self.assertTrue(original_read(dst, src))
                            return True

                        with patch(
                            "sglang.srt.layers.utils.engram_load.read_resident_rows",
                            side_effect=direct_only,
                        ) as read:
                            table = _load_rows(dst.view(dtype), src.view(dtype), shared)
                        read.assert_called_once()
                        self.assertTrue(table.dirty)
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
                    _load_rows(dst, src, False)
                    self.assertEqual(dst[0, 0].item(), 255)

    def test_partial_direct_read_is_fully_overwritten_and_neighbors_survive(self):
        src = torch.arange(44).view(11, 4)

        def short_read(dst, _):
            dst[0].fill_(-1)
            return False

        for enabled in (True, False):
            dst = torch.zeros_like(src)
            with patch(
                "sglang.srt.layers.utils.engram_load.read_resident_rows",
                side_effect=short_read,
            ) as read:
                table = _load_rows(dst, src, True, enabled)
            self.assertEqual(read.call_count, int(enabled))
            self.assertTrue(torch.equal(dst[3:7], src[3:7]))
            self.assertFalse(dst[:3].any() or dst[7:].any())
            self.assertTrue(table.dirty)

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
