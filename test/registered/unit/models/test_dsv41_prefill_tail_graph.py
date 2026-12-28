# SPDX-License-Identifier: Apache-2.0
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.layers.attention import hcu_tail_qkv_graph as qkv
from sglang.srt.layers.moe import hcu_prefill_tail_block as block
from sglang.srt.layers.moe import hcu_prefill_tail_graph as tail
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestPrefillTailGraph(CustomTestCase):
    def test_uneven_or_missing_tail_lengths_skip_capture_on_every_rank(self):
        cp = SimpleNamespace(per_rank_actual_token=[16] * 8, per_rank_logical_token=None)
        self.assertFalse(qkv.uniform_ll16_tail(cp))
        cp.per_rank_logical_token = [16] * 7 + [15]
        self.assertFalse(qkv.uniform_ll16_tail(cp))
        cp.per_rank_logical_token[-1] = 16
        self.assertTrue(qkv.uniform_ll16_tail(cp))
        cp.per_rank_actual_token[0] = 32
        self.assertFalse(qkv.uniform_ll16_tail(cp))

    def test_busy_transfer_skips_query_warmup_and_finishes_live_block_once(self):
        group = object()
        parallel = SimpleNamespace(tp_group=SimpleNamespace(cpu_group=group))

        def reject(cpu_group):
            self.assertIs(cpu_group, group)
            return nullcontext(False)

        with (
            patch.object(qkv, "get_parallel", return_value=parallel),
            patch.object(qkv, "hcu_graph_capture_guard", reject),
            patch.object(block, "get_parallel", return_value=parallel),
            patch.object(block, "hcu_graph_capture_guard", reject),
        ):
            def unexpected():
                self.fail("query warmup must not run during a transfer")

            self.assertIsNone(qkv._capture(None, unexpected, 0))
            layer = Mock(_next_layer=None)
            layer.self_attn._project_attention_output.return_value = 2
            layer.mlp.forward_deepep.side_effect = iter([3])
            final = SimpleNamespace(residual=5, pre=7)
            with (
                patch.object(block, "get_forward") as forward,
                patch.object(block.mhc, "run_attn_post") as mid,
                patch.object(block.mhc, "combine", return_value=2),
                patch.object(block.mhc, "run_moe_post") as post,
            ):
                forward.return_value.scoped.return_value = nullcontext()
                mid.return_value = SimpleNamespace(residual=2, stats=None)
                post.return_value.materialized.return_value = final
                entry = block._capture(layer, 0, (Mock(), Mock(), Mock(), None), Mock())
            self.assertIsNone(entry.graph)
            self.assertEqual(entry.outputs, (5, 7, None))
            layer.mlp.forward_deepep.assert_called_once()

    def test_low_latency_scope_restores_dispatcher_after_error(self):
        layer = SimpleNamespace(experts=SimpleNamespace())
        dispatcher = Mock(num_max_dispatch_tokens_per_rank=128)
        with self.assertRaisesRegex(RuntimeError, "capture"):
            with tail._low_latency(layer, dispatcher):
                dispatcher._get_buffer.assert_called_once_with()
                self.assertEqual(dispatcher.num_max_dispatch_tokens_per_rank, 16)
                self.assertTrue(layer._tail_graph_active)
                self.assertTrue(layer.experts._hcu_unified_tail_graph_active)
                raise RuntimeError("capture")
        self.assertEqual(dispatcher.num_max_dispatch_tokens_per_rank, 128)
        self.assertFalse(layer._tail_graph_active)
        self.assertFalse(layer.experts._hcu_unified_tail_graph_active)

    def test_replay_refreshes_live_inputs_and_rejects_layout_changes(self):
        target = Mock(shape=(16,), device="cpu", dtype="int64")
        source = SimpleNamespace(shape=(16,), device="cpu", dtype="int64")
        block._refresh((target, None), (source, None))
        target.copy_.assert_called_once_with(source)
        for changed in (None, SimpleNamespace(shape=(15,))):
            with self.assertRaisesRegex(RuntimeError, "layout"):
                block._refresh((target,), (changed,))
        with self.assertRaisesRegex(RuntimeError, "layout"):
            block._refresh((None,), (source,))

    def test_profiler_reset_releases_block_and_both_query_graphs(self):
        class Owner:
            pass

        layer = Owner()
        graphs = [Mock() for _ in range(3)]
        names = ("_hcu_tail_query_a", "_hcu_tail_query_b", "_hcu_ll16_block")
        for name, graph in zip(names, graphs):
            setattr(layer, name, SimpleNamespace(graph=graph))
        with (
            patch.object(qkv, "_owners", {layer}),
            patch.object(block, "_owners", {layer}),
            patch.object(qkv, "_pools", {0: object()}),
            patch.object(block, "_pools", {0: object()}),
            patch.object(qkv.torch.cuda, "synchronize"),
        ):
            for _ in range(2):
                block.invalidate_after_profiler()
                qkv.invalidate_after_profiler()
            self.assertFalse(qkv._pools or block._pools)
            for name, graph in zip(names, graphs):
                self.assertFalse(hasattr(layer, name))
                graph.reset.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
