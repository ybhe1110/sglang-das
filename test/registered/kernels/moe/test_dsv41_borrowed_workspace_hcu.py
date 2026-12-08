import os
import json
import datetime
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.layers.moe import hcu_prefill_normal_graph as normal
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a8_int8_moe import (
    HCUCompressedTensorsW4A8Int8DynamicMoE,
)
from sglang.srt.layers.quantization.w4a8_utils import w4a8_weight_repack_impl
from sglang.srt.utils import is_hcu
from sglang.test.ci.ci_register import register_hcu_ci
from sglang.test.test_utils import CustomTestCase

register_hcu_ci(est_time=180, suite="stage-b-test-1-hcu-small")


@unittest.skipUnless(torch.cuda.is_available() and is_hcu(), "HCU required")
class TestBorrowedMaskedWorkspaceHcu(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        # The serving model imports this module to register the native operators.
        import sglang.srt.layers.moe.ep_moe.layer  # noqa: F401

        cls.owns_group = int(os.environ.get("WORLD_SIZE", "1")) == 8
        if cls.owns_group:
            dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=180))
        cls.scheme = HCUCompressedTensorsW4A8Int8DynamicMoE.__new__(
            HCUCompressedTensorsW4A8Int8DynamicMoE
        )
        cls.scheme.moe_runner_config = SimpleNamespace(activation="silu", swiglu_limit=3.5)
        cls.layer = SimpleNamespace(w4a8_padded_intermediate_size=2304)
        for prefix, n, k in (("w13", 4608, 5120), ("w2", 5120, 2304)):
            raw = torch.randint(-128, 128, (48, n, k // 2), dtype=torch.int8, device="cuda")
            packed = w4a8_weight_repack_impl(raw, use_deepep=True)
            setattr(cls.layer, prefix + "_weight_packed", packed)
            scale = torch.full((48, n, 1), 1 / 4096, device="cuda")
            setattr(cls.layer, prefix + "_weight_scale", cls.scheme._guard_deep_gemm_scale_storage(scale))
            del raw
        torch.cuda.synchronize()

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "owns_group", False) and dist.is_initialized():
            dist.destroy_process_group()
        for name in ("layer", "scheme"):
            if hasattr(cls, name):
                delattr(cls, name)
        super().tearDownClass()

    def case(self, rows, skew=False):
        x = torch.randn((rows, 5120), device="cuda", dtype=torch.bfloat16) * 0.25
        route = torch.arange(6, device="cuda", dtype=torch.int64)[None, :]
        offsets = torch.zeros((rows, 1), device="cuda", dtype=torch.int64) if skew else (
            torch.arange(rows, device="cuda", dtype=torch.int64)[:, None] * 6
        )
        ids = (offsets + route).remainder(48)
        weights = torch.rand((rows, 6), device="cuda")
        weights /= weights.sum(dim=-1, keepdim=True)
        counts = torch.bincount(ids.flatten(), minlength=48).tolist()
        padded = ((max(counts) + 255) // 256) * 256
        dispatch = SimpleNamespace(hidden_states=x, hidden_states_scale=None,
                                   topk_ids=ids, topk_weights=weights,
                                   num_recv_tokens_per_expert=counts)
        arena = SimpleNamespace(active=False, down=torch.empty(
            (48 * padded, 5120), device="cuda", dtype=torch.bfloat16
        ))
        return dispatch, arena

    def run_case(self, dispatch, arena, enabled):
        with patch.dict(normal._workspaces, {torch.cuda.current_device(): arena}, clear=True), patch.object(
            normal, "REUSE_FALLBACK", enabled
        ), patch.object(normal, "REUSE_CP", False), patch.object(normal, "AUDIT", None):
            return self.scheme._apply_deepep_normal_deep_gemm(self.layer, dispatch).hidden_states

    def test_native_quantization_does_not_alias_bf16_input(self):
        from lightop import fuse_silu_mul_clamp_quant_ep
        from lightop.quant import per_token_quant_int8

        x = torch.randn((48, 256, 4608), device="cuda", dtype=torch.bfloat16)
        q1, scale1 = per_token_quant_int8(x)
        self.assertNotEqual(q1.untyped_storage().data_ptr(), x.untyped_storage().data_ptr())
        counts = torch.full((48,), 64, device="cuda", dtype=torch.int32)
        q2, scale2 = fuse_silu_mul_clamp_quant_ep(input=x, limit=3.5, mask_m=counts, expect_m=64)
        self.assertNotEqual(q2.untyped_storage().data_ptr(), x.untyped_storage().data_ptr())
        self.assertEqual(q1.dtype, torch.int8)
        self.assertEqual(q2.dtype, torch.int8)
        torch.cuda.synchronize()

    def test_cp_projection_keeps_global_rows_and_private_result(self):
        import torch.nn.functional as F

        x = torch.randn((16, 5120), dtype=torch.bfloat16, device="cuda")
        gathered = x.repeat(8, 1)
        weight = torch.randn((128, 5120), dtype=torch.bfloat16, device="cuda")
        expected = F.linear(gathered, weight)
        arena = SimpleNamespace(active=False, down=torch.empty_like(gathered))
        with patch.dict(normal._workspaces, {torch.cuda.current_device(): arena}, clear=True), patch.object(
            normal, "REUSE_CP", True
        ), patch.object(normal, "REUSE_FALLBACK", False), patch.object(normal, "AUDIT", None):
            with normal.reusable_cp_gather_workspace(x, 8) as workspace:
                self.assertEqual(workspace.data_ptr(), arena.down.data_ptr())
                workspace.copy_(gathered)
                actual = F.linear(workspace, weight)
            arena.down.fill_(777)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertNotEqual(actual.untyped_storage().data_ptr(), arena.down.untyped_storage().data_ptr())

    @unittest.skipUnless(int(os.environ.get("WORLD_SIZE", "1")) == 8, "CP8 required")
    def test_real_cp_gather_destination_and_projection(self):
        import torch.nn.functional as F
        from sglang.srt.layers.utils import hcu_cp_utils as cp

        batch = SimpleNamespace(attn_cp_metadata=SimpleNamespace(gather_index=None))
        parallel = SimpleNamespace(attn_cp_group=dist.group.WORLD)
        weight = torch.randn((128, 5120), device="cuda", dtype=torch.bfloat16) * 0.01
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with patch("sglang.srt.layers.attention.dsa.utils.is_dsa_prefill_cp_round_robin_split", return_value=True), patch.object(
            cp, "attn_cp_all_gather_into_tensor",
            side_effect=lambda out, src: dist.all_gather_into_tensor(out, src),
        ), patch.object(cp, "get_parallel", return_value=parallel), patch.object(
            cp, "use_symmetric_memory", side_effect=lambda *a, **kw: nullcontext()
        ), patch.object(cp, "is_allocation_symmetric", return_value=False), patch.object(
            normal, "REUSE_CP", True
        ), patch.object(normal, "REUSE_FALLBACK", False), patch.object(normal, "AUDIT", None):
            for rows in (16, 2048, 4046):
                with self.subTest(rows=rows), torch.cuda.stream(stream):
                    x = torch.randn((rows, 5120), device="cuda", dtype=torch.bfloat16)
                    arena = SimpleNamespace(active=False, down=torch.empty(
                        (rows * 8, 5120), device="cuda", dtype=torch.bfloat16
                    ))
                    reference = cp.cp_all_gather_rerange_output(x, 8, batch, stream)
                    expected = F.linear(reference, weight)
                    with patch.dict(normal._workspaces, {torch.cuda.current_device(): arena}, clear=True):
                        with normal.reusable_cp_gather_workspace(x, 8) as workspace:
                            gathered = cp.cp_all_gather_rerange_output(
                                x, 8, batch, stream, output_buffer=workspace
                            )
                            torch.testing.assert_close(gathered, reference, rtol=0, atol=0)
                            actual = F.linear(gathered, weight)
                        arena.down.fill_(777)
                    stream.synchronize()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertNotEqual(actual.untyped_storage().data_ptr(), arena.down.untyped_storage().data_ptr())
        print("BORROWED_CP8_EXACT", json.dumps(dict(
            rank=dist.get_rank(), rows=[16, 2048, 4046], nondefault_stream=True,
            global_gemm_rows_unchanged=True, private_projection=True,
        )), flush=True)

    def test_native_outputs_match_and_do_not_escape_arena(self):
        for rows, skew in ((64, False), (64, True), (8192, False)):
            with self.subTest(rows=rows, skew=skew):
                dispatch, arena = self.case(rows, skew)
                original_input = dispatch.hidden_states.clone()
                expected = self.run_case(dispatch, arena, False)
                actual = self.run_case(dispatch, arena, True)
                torch.cuda.synchronize()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertTrue(torch.isfinite(actual).all().item())
                self.assertTrue((actual != 0).any().item())
                self.assertTrue(torch.equal(dispatch.hidden_states, original_input))
                self.assertNotEqual(actual.untyped_storage().data_ptr(), arena.down.untyped_storage().data_ptr())
                self.assertTrue(arena.masked_borrow_audited)
                arena.down.fill_(777)
                torch.cuda.synchronize()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_peak_allocation_and_changed_inputs_across_two_streams(self):
        dispatch, arena = self.case(8192)
        for enabled in (False, True):
            warm = self.run_case(dispatch, arena, enabled)
            torch.cuda.synchronize()
            del warm

        def measured(enabled):
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            result = self.run_case(dispatch, arena, enabled)
            torch.cuda.synchronize()
            return result, torch.cuda.max_memory_allocated() - before

        expected, baseline_peak = measured(False)
        actual, reused_peak = measured(True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertLess(reused_peak, baseline_peak)
        changed = SimpleNamespace(**vars(dispatch))
        changed.hidden_states = dispatch.hidden_states + 0.03125
        changed_expected = self.run_case(changed, arena, False)
        torch.cuda.synchronize()
        stream_a, stream_b = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(stream_a):
            first = self.run_case(dispatch, arena, True)
        with torch.cuda.stream(stream_b):
            second = self.run_case(changed, arena, True)
        torch.cuda.synchronize()
        torch.testing.assert_close(first, expected, rtol=0, atol=0)
        torch.testing.assert_close(second, changed_expected, rtol=0, atol=0)
        self.assertEqual(arena._borrow_stream, stream_b.cuda_stream)
        print("BORROWED_MASKED_MEMORY", json.dumps(dict(
            rank=int(os.environ.get("LOCAL_RANK", "0")), rows=8192,
            baseline_peak_bytes=baseline_peak, borrowed_peak_bytes=reused_peak,
            exact=True, nondefault_stream_exact=True,
        )), flush=True)

    def test_capacity_fallback_keeps_native_result(self):
        dispatch, arena = self.case(64)
        expected = self.run_case(dispatch, arena, False)
        arena.down = arena.down[:1]
        actual = self.run_case(dispatch, arena, True)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertFalse(hasattr(arena, "masked_borrow_audited"))


if __name__ == "__main__":
    unittest.main()
