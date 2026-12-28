import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.layers.moe import hcu_prefill_normal_graph as normal
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestNormalMoeWorkspaceLayout(CustomTestCase):
    def test_gate_and_dispatch_then_down_and_quantized_input_are_disjoint(self):
        import torch

        with patch.object(normal, "RESERVE_MAX_M", 1), patch.object(normal, "E", 2):
            arena = normal._Workspace(torch.device("cpu"))
        a, down, q = arena.a, arena.down, arena.q
        rows = a.size(0)
        gate_end = down.data_ptr() + rows * 2 * normal.I * down.element_size()
        down_end = down.data_ptr() + down.numel() * down.element_size()
        self.assertEqual(gate_end, a.data_ptr())
        self.assertEqual(down_end, q.data_ptr())
        self.assertLessEqual(
            q.data_ptr() + q.numel(), a.data_ptr() + a.numel()
        )
        self.assertEqual(a.untyped_storage().data_ptr(), down.data_ptr())


class TestNormalMoeGraphLifetime(CustomTestCase):
    def test_native_graph_requires_single_rdma_rank_and_fused_apis(self):
        buffer = Mock()
        buffer.runtime.get_num_rdma_ranks.return_value = 2
        self.assertFalse(normal._native_graph_supported(buffer))
        buffer.runtime.get_num_rdma_ranks.return_value = 1
        self.assertTrue(normal._native_graph_supported(buffer))
        buffer.combine_gather = None
        self.assertFalse(normal._native_graph_supported(buffer))

    def test_missing_native_topology_keeps_eager_dispatch(self):
        buffer = SimpleNamespace(dispatch_scatter=Mock(), combine_gather=Mock())
        self.assertFalse(normal._native_graph_supported(buffer))
        buffer.runtime = SimpleNamespace()
        self.assertFalse(normal._native_graph_supported(buffer))
        buffer.runtime.get_num_rdma_ranks = None
        self.assertFalse(normal._native_graph_supported(buffer))

    def test_capacity_covers_padding_for_every_physical_slot(self):
        for slots in (48, 56, 64):
            for alignment in (64, 128):
                for rows in (512, 3584, 4096):
                    worst = rows * 8 * 6 + slots * (alignment - 1)
                    capacity = normal._capacity(rows, alignment, slots)
                    self.assertLessEqual(worst, capacity)
                    self.assertLess(capacity - worst, alignment)
                    self.assertEqual(capacity % alignment, 0)

    def test_fallback_waits_once_for_fixed_counter_writer(self):
        event = Mock()
        buffer = SimpleNamespace(_hcu_fixed_dispatch_pending=True,
                                 _hcu_fixed_dispatch_event=event)
        normal.synchronize_normal_fallback(buffer)
        event.synchronize.assert_called_once_with()
        self.assertFalse(buffer._hcu_fixed_dispatch_pending)
        normal.synchronize_normal_fallback(buffer)
        event.synchronize.assert_called_once_with()
        normal.synchronize_normal_fallback(SimpleNamespace())

    def test_context_is_removed_after_exception(self):
        buffer = SimpleNamespace(runtime=SimpleNamespace(get_num_rdma_ranks=lambda: 1))
        dispatcher = SimpleNamespace(_get_buffer=lambda: buffer)
        module = SimpleNamespace(experts=SimpleNamespace())
        arena = SimpleNamespace(active=False)
        state = SimpleNamespace(recv_ids=object(), recv_weights=object())
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            with normal._active(module, dispatcher, arena, state):
                self.assertTrue(arena.active)
                self.assertIs(dispatcher._hcu_normal_graph_context, state)
                self.assertIs(module.experts._hcu_normal_graph_context, state)
                raise RuntimeError("test failure")
        self.assertFalse(arena.active)
        self.assertFalse(module._hcu_normal_graph_active)
        self.assertIsNone(dispatcher._hcu_normal_graph_context)
        self.assertIsNone(module.experts._hcu_normal_graph_context)
        self.assertIsNone(state.recv_ids)
        self.assertIsNone(state.recv_weights)

    def test_reentrant_arena_use_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Concurrent"):
            with normal._active(SimpleNamespace(), SimpleNamespace(),
                                SimpleNamespace(active=True), SimpleNamespace()):
                self.fail("concurrent context entered")

    def test_off_and_recursive_calls_do_not_read_forward_batch(self):
        with patch.object(normal, "MODE", "off"):
            self.assertIsNone(normal.maybe_forward(object(), None, None))
        with patch.object(normal, "MODE", "graph"):
            for guard in ("_hcu_normal_graph_active", "_tail_graph_active"):
                module = SimpleNamespace(**{guard: True})
                self.assertIsNone(normal.maybe_forward(module, None, None))

    def test_bucket_limits_never_exceed_reserved_capacity(self):
        with patch.object(normal, "BUCKETED", True), patch.object(
            normal, "EXTENDED_BATCHES", True
        ):
            for rows in (0, 1, 63, 64, 80, 864, 992, 1024, 4046, 4096, 4097):
                result = normal.bucket_size(rows)
                if result is not None:
                    self.assertGreaterEqual(result, rows)
                    self.assertLessEqual(result, normal.RESERVE_MAX_M)
                    self.assertLessEqual(result * 8, rows * 9)


class _GraphAdmitted(Exception):
    pass


class TestNormalMoeGraphPrefillShapes(CustomTestCase):
    def setUp(self):
        from contextlib import ExitStack

        import torch

        from sglang.srt.eplb.expert_distribution import _ExpertDistributionRecorderNoop

        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for name, value in dict(
            MODE="graph", FIRST_LAYERS=True, MULTI_REQUEST=True,
            BUCKETED=True, EXTENDED_BATCHES=True, MAX_M=4096,
            SIZES=(64, 992, 2048, 4096), TAIL_MULTI=True,
        ).items():
            self.stack.enter_context(patch.object(normal, name, value))
        parallel = SimpleNamespace(
            attn_cp_size=8,
            moe_ep_size=8,
            tp_group=SimpleNamespace(cpu_group=object()),
        )
        self.stack.enter_context(patch(
            "sglang.srt.runtime_context.get_parallel", return_value=parallel
        ))
        self.stack.enter_context(patch(
            "sglang.srt.runtime_context.get_exec",
            return_value=SimpleNamespace(moe=SimpleNamespace(enable_eplb=False)),
        ))
        self.stack.enter_context(patch(
            "sglang.srt.eplb.expert_distribution.get_global_expert_distribution_recorder",
            return_value=Mock(spec=_ExpertDistributionRecorderNoop),
        ))
        self.stack.enter_context(patch.object(normal, "_supported_device", return_value=True))
        self.stack.enter_context(patch.object(normal, "_audit"))
        self.stack.enter_context(patch.object(torch.cuda, "is_current_stream_capturing", return_value=False))
        self.device = torch.device("cuda:0")
        dispatcher = SimpleNamespace(router_topk=6, quant_config={"hcu_w4a8_int8_dispatch": True})
        inner = SimpleNamespace(_normal_dispatcher=dispatcher, _get_impl=lambda: dispatcher)
        expert = SimpleNamespace(
            use_hcu_w4a8_reference=True,
            w13_weight_scale=SimpleNamespace(shape=(48, 4608, 1)),
            w2_weight_scale=SimpleNamespace(shape=(48, 5120, 1)),
            w4a8_padded_intermediate_size=2304,
            moe_runner_config=SimpleNamespace(activation="silu", swiglu_limit=10.0),
            dispatcher=SimpleNamespace(_inners=[inner]),
        )
        self.module = SimpleNamespace(
            layer_id=0, gate=SimpleNamespace(is_deepseek_v4=True, e_score_correction_bias_vl=None),
            num_experts=384, experts=expert,
        )
        self.arena = SimpleNamespace(
            active=False, local_experts=48, state=Mock(side_effect=_GraphAdmitted)
        )
        self.stack.enter_context(patch.dict(normal._workspaces, {0: self.arena}, clear=True))

    def inputs(self, rows, batch_size=1):
        import torch

        hidden = SimpleNamespace(
            shape=(rows, 5120), ndim=2, dtype=torch.bfloat16,
            is_cuda=True, is_contiguous=lambda: True, device=self.device,
        )
        count = SimpleNamespace(device=self.device, numel=lambda: 1)
        batch = SimpleNamespace(
            batch_size=batch_size, extend_seq_lens_cpu=[rows * 8 // batch_size] * batch_size,
            attn_cp_metadata=SimpleNamespace(
                per_rank_actual_token=[rows] * 8, per_rank_logical_token=[rows] * 8
            ),
            forward_mode=SimpleNamespace(is_context_parallel_extend=lambda: True),
            moe_num_token_non_padded=lambda: count,
        )
        return hidden, batch, count

    def test_rejected_capture_restores_eager_state_before_warmup(self):
        """Busy transfer fallback must not issue fixed-workspace collectives."""
        from contextlib import nullcontext

        hidden, batch, count = self.inputs(64)
        state = SimpleNamespace(
            m=64, count=count, fixed=Mock(), recv_ids=None, recv_weights=None
        )
        self.arena.state = lambda *args: state
        self.arena.shared_variant_pools = {"fixed": object()}
        dispatcher = self.module.experts.dispatcher._inners[0]._normal_dispatcher
        dispatcher._get_buffer = lambda: SimpleNamespace(
            runtime=SimpleNamespace(get_num_rdma_ranks=lambda: 1)
        )
        self.module.forward_deepep = Mock(side_effect=AssertionError("unsafe warmup"))
        with (
            patch.object(normal, "REUSE_FALLBACK", False),
            patch.object(normal, "REUSE_CP", False),
            patch.object(
                normal,
                "hcu_graph_capture_guard",
                side_effect=lambda group: nullcontext(False),
            ),
        ):
            self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))
        self.assertFalse(self.arena.active)
        self.assertFalse(self.module._hcu_normal_graph_active)
        self.assertIsNone(dispatcher._hcu_normal_graph_context)
        self.assertEqual(self.module._hcu_normal_graph_entries, {})
    def test_gfx938_uses_only_reserved_matching_replica_width(self):
        self.module.num_experts = 512
        self.module.experts.w13_weight_scale.shape = (64, 4608, 1)
        self.module.experts.w2_weight_scale.shape = (64, 5120, 1)
        hidden, batch, _ = self.inputs(4096)
        with (
            patch.object(normal, "normal_graph_enabled", return_value=True),
            patch.object(normal, "prefill_graph_width", return_value=64),
        ):
            self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))
            self.arena.local_experts = 64
            with self.assertRaises(_GraphAdmitted):
                normal.maybe_forward(self.module, hidden, batch)
            with patch.dict(normal._workspaces, {}, clear=True):
                self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))

    def test_gfx938_front_uses_shared_buckets_with_live_counts(self):
        self.module.num_experts = 512
        self.module.experts.w13_weight_scale.shape = (64, 4608, 1)
        self.module.experts.w2_weight_scale.shape = (64, 5120, 1)
        self.arena.local_experts = 64
        with (
            patch.object(normal, "normal_graph_enabled", return_value=True),
            patch.object(normal, "prefill_graph_width", return_value=64),
        ):
            for layer in range(21):
                self.module.layer_id = layer
                for rows, size, bucket in (
                    (160, 1, 160),
                    (832, 1, 896),
                    (2048, 2, 2048),
                    (2400, 15, 2560),
                    (2624, 2, 2688),
                    (3936, 3, 4096),
                    (4000, 25, 4096),
                    (4096, 4, 4096),
                ):
                    hidden, batch, count = self.inputs(rows, size)
                    self.arena.state.reset_mock()
                    with self.assertRaises(_GraphAdmitted):
                        normal.maybe_forward(self.module, hidden, batch)
                    self.arena.state.assert_called_once_with(bucket, count)

            hidden, batch, _ = self.inputs(3936, 3)
            with patch.object(normal, "BUCKETED", False):
                self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))
            batch.moe_num_token_non_padded = lambda: None
            self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))
            for rows in (1312, 4097):
                hidden, batch, _ = self.inputs(rows)
                self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))

    def test_gfx938_multi_request_tail_uses_normal_dispatch_only(self):
        self.module.num_experts = 512
        self.module.experts.w13_weight_scale.shape = (64, 4608, 1)
        self.module.experts.w2_weight_scale.shape = (64, 5120, 1)
        self.arena.local_experts = 64
        inner = self.module.experts.dispatcher._inners[0]
        with (
            patch.object(normal, "normal_graph_enabled", return_value=True),
            patch.object(normal, "prefill_graph_width", return_value=64),
        ):
            for layer in (21, 39):
                self.module.layer_id = layer
                for size in range(2, 33):
                    rows = 16 * size
                    hidden, batch, count = self.inputs(rows, size)
                    self.arena.state.reset_mock()
                    with self.assertRaises(_GraphAdmitted):
                        normal.maybe_forward(self.module, hidden, batch)
                    self.arena.state.assert_called_once_with(rows, count)

            hidden, batch, _ = self.inputs(64, 4)
            for flag in ("TAIL_MULTI", "MULTI_REQUEST"):
                with patch.object(normal, flag, False):
                    self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))
            with patch.object(inner, "_get_impl", return_value=object()):
                self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))
            batch.batch_size = 3
            self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))
            batch.batch_size = 4
            batch.attn_cp_metadata.per_rank_logical_token[-1] -= 1
            self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))

    def test_pc0_chunks_reach_graph_in_all_front_layers(self):
        # 46K: 32768 + 13312; 112540: 3 * 32768 + 14236.
        for layer in (0, 1, 2, 3, 20):
            for rows, bucket in ((128, 128), (256, 256), (512, 512), (1024, 1024),
                                 (1664, 1792), (1780, 1792), (2048, 2048), (4096, 4096)):
                with self.subTest(layer=layer, rows=rows):
                    self.module.layer_id = layer
                    hidden, batch, count = self.inputs(rows)
                    self.arena.state.reset_mock()
                    with self.assertRaises(_GraphAdmitted):
                        normal.maybe_forward(self.module, hidden, batch)
                    self.arena.state.assert_called_once_with(bucket, count)

    def test_packed_pc0_requests_use_common_multi_request_guard(self):
        for batch_size in (2, 4, 8, 16, 32):
            for layer in (0, 1, 2):
                with self.subTest(batch=batch_size, layer=layer):
                    self.module.layer_id = layer
                    hidden, batch, _ = self.inputs(4096, batch_size)
                    with self.assertRaises(_GraphAdmitted):
                        normal.maybe_forward(self.module, hidden, batch)
                    with patch.object(normal, "MULTI_REQUEST", False):
                        self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))

    def test_all_short_input_packing_sizes_are_covered(self):
        for batch_size in range(1, 33):
            rows = 128 * batch_size
            bucket = normal.bucket_size(rows)
            self.assertIsNotNone(bucket, rows)
            self.assertGreaterEqual(bucket, rows)
            self.assertLessEqual(bucket * 8, rows * 9)
            for layer in (0, 1, 2, 3, 20):
                with self.subTest(batch=batch_size, rows=rows, layer=layer):
                    self.module.layer_id = layer
                    hidden, batch, count = self.inputs(rows, batch_size)
                    self.arena.state.reset_mock()
                    with self.assertRaises(_GraphAdmitted):
                        normal.maybe_forward(self.module, hidden, batch)
                    self.arena.state.assert_called_once_with(bucket, count)

    def test_unsupported_and_disabled_inputs_still_fall_back(self):
        for layer in (0, 1, 2):
            self.module.layer_id = layer
            hidden, batch, _ = self.inputs(1664)
            with patch.object(normal, "FIRST_LAYERS", False):
                self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))
            batch.moe_num_token_non_padded = lambda: None
            self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))
            hidden, batch, _ = self.inputs(4096)
            with patch.object(self.module, "is_hash", True, create=True):
                self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))
            batch.hcu_moe_valid_token_mask = object()
            self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))
            self.assertIsNone(normal.maybe_forward(self.module, hidden, None))
            for rows in (0, 1, 4097):
                hidden, batch, _ = self.inputs(rows)
                self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))

    def test_single_request_ll_tail_is_not_intercepted(self):
        for layer in (21, 39):
            self.module.layer_id = layer
            hidden, batch, _ = self.inputs(16)
            self.assertIsNone(normal.maybe_forward(self.module, hidden, batch))


if __name__ == "__main__":
    unittest.main()
