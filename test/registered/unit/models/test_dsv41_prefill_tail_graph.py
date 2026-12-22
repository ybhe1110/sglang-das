# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.layers.attention import hcu_tail_qkv_graph as qkv
from sglang.srt.layers.moe import hcu_prefill_tail_block as block
from sglang.srt.layers.moe import hcu_prefill_tail_graph as tail
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestPrefillTailGraph(unittest.TestCase):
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
