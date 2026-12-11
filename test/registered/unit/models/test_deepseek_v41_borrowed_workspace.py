import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.moe import hcu_prefill_normal_graph as normal
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, stage="base-a", runner_config="cpu")


class TestBorrowedWorkspace(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.arena = SimpleNamespace(
            active=False,
            down=torch.empty((48 * 256, 5120), dtype=torch.bfloat16),
        )
        self.layer = SimpleNamespace(
            w13_weight_scale=SimpleNamespace(shape=(48, 4608, 1)),
            w2_weight_scale=SimpleNamespace(shape=(48, 5120, 1)),
            w4a8_padded_intermediate_size=2304,
        )
        self.x = torch.randn((2, 5120), dtype=torch.bfloat16)
        self.stream_a = SimpleNamespace(cuda_stream=11, wait_event=Mock())
        self.stream_b = SimpleNamespace(cuda_stream=22, wait_event=Mock())
        self.event = Mock()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for name, value in (("REUSE_CP", True), ("REUSE_FALLBACK", True), ("AUDIT", None)):
            self.stack.enter_context(patch.object(normal, name, value))
        self.stack.enter_context(patch.dict(normal._workspaces, {None: self.arena}, clear=True))
        self.capturing = self.stack.enter_context(
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)
        )
        self.current = self.stack.enter_context(
            patch.object(torch.cuda, "current_stream", return_value=self.stream_a)
        )
        self.stack.enter_context(patch.object(torch.cuda, "Event", return_value=self.event))

    def test_views_are_exclusive_and_gather_projection_owns_output(self):
        weight = torch.randn((7, 5120), dtype=torch.bfloat16)
        expected = F.linear(self.x.repeat(8, 1), weight)
        with normal.reusable_cp_gather_workspace(self.x, 8) as workspace:
            self.assertIsNotNone(workspace)
            self.assertTrue(self.arena.active)
            self.assertEqual(workspace.untyped_storage().data_ptr(), self.arena.down.untyped_storage().data_ptr())
            workspace.copy_(self.x.repeat(8, 1))
            actual = F.linear(workspace, weight)
            with normal.reusable_masked_workspace(self.layer, self.x, 256) as nested:
                self.assertIsNone(nested)
            self.assertTrue(self.arena.active)
        self.assertFalse(self.arena.active)
        self.arena.down[:16].fill_(777)
        self.assertTrue(torch.equal(actual, expected))
        self.assertNotEqual(actual.untyped_storage().data_ptr(), self.arena.down.untyped_storage().data_ptr())
        with normal.reusable_masked_workspace(self.layer, self.x, 256) as workspace:
            self.assertEqual(workspace.shape, (48, 256, 5120))
            self.assertEqual(workspace.data_ptr(), self.arena.down.data_ptr())

    def test_stream_transition_waits_on_gpu_event_without_host_sync(self):
        with normal.reusable_cp_gather_workspace(self.x, 8):
            pass
        self.event.record.assert_called_once_with(self.stream_a)
        self.current.return_value = self.stream_b
        with normal.reusable_masked_workspace(self.layer, self.x, 256):
            self.stream_b.wait_event.assert_called_once_with(self.event)
        with normal.reusable_cp_gather_workspace(self.x, 8):
            pass
        self.stream_b.wait_event.assert_called_once_with(self.event)
        self.event.synchronize.assert_not_called()
        self.assertEqual(self.event.record.call_count, 3)

    def test_exception_and_capture_guards_preserve_arena_lifetime(self):
        with self.assertRaisesRegex(RuntimeError, "probe failed"):
            with normal.reusable_cp_gather_workspace(self.x, 8):
                raise RuntimeError("probe failed")
        self.assertFalse(self.arena.active)
        self.event.record.assert_not_called()
        self.capturing.return_value = True
        with normal.reusable_cp_gather_workspace(self.x, 8) as workspace:
            self.assertIsNone(workspace)
        with normal.reusable_masked_workspace(self.layer, self.x, 256) as workspace:
            self.assertIsNone(workspace)
        self.assertFalse(self.arena.active)

    def test_invalid_shapes_capacity_and_input_alias_keep_original_path(self):
        cases = [self.x.float(), torch.empty((2, 5119), dtype=torch.bfloat16),
                 torch.empty((2, 10240), dtype=torch.bfloat16)[:, ::2],
                 self.arena.down[:2]]
        for x in cases:
            with self.subTest(shape=tuple(x.shape), dtype=x.dtype):
                with normal.reusable_cp_gather_workspace(x, 8) as workspace:
                    self.assertIsNone(workspace)
        with normal.reusable_cp_gather_workspace(self.x, 4) as workspace:
            self.assertIsNone(workspace)
        with normal.reusable_masked_workspace(self.layer, self.x, 512) as workspace:
            self.assertIsNone(workspace)
        self.layer.w4a8_padded_intermediate_size = 2432
        with normal.reusable_masked_workspace(self.layer, self.x, 256) as workspace:
            self.assertIsNone(workspace)

    def test_disabled_borrow_does_not_inspect_inputs(self):
        with patch.object(normal, "REUSE_CP", False), patch.object(normal, "REUSE_FALLBACK", False):
            with normal.reusable_cp_gather_workspace(None, 8) as workspace:
                self.assertIsNone(workspace)
            with normal.reusable_masked_workspace(None, None, None) as workspace:
                self.assertIsNone(workspace)


    def test_cp_aux_reuses_three_feature_capacity_until_consumer_finishes(self):
        from sglang.srt.layers.utils import hcu_cp_utils as cp

        aux = self.x.repeat(1, 3)
        with patch.object(cp, "_use_inplace_cp_output", return_value=True):
            with normal.reusable_cp_aux_workspace(aux, 8) as workspace:
                self.assertEqual(workspace.shape, (16, 15360))
                self.assertEqual(workspace.data_ptr(), self.arena.down.data_ptr())
                self.assertTrue(self.arena.active)
                workspace.copy_(aux.repeat(8, 1))
                expected = workspace.clone()
                with normal.reusable_cp_gather_workspace(self.x, 8) as other:
                    self.assertIsNone(other)
                actual = workspace + 1
            self.assertFalse(self.arena.active)
            self.arena.down.fill_(777)
            torch.testing.assert_close(actual, expected + 1, rtol=0, atol=0)
        self.event.record.assert_called_once_with(self.stream_a)

    def test_cp_aux_capacity_dtype_alias_and_disabled_fallbacks(self):
        from sglang.srt.layers.utils import hcu_cp_utils as cp

        aux = self.x.repeat(1, 3)
        cases = [aux.float(), self.x, aux[:, ::2],
                 self.arena.down[:6].view(2, 15360),
                 torch.empty((600, 15360), dtype=torch.bfloat16)]
        with patch.object(cp, "_use_inplace_cp_output", return_value=True):
            for value in cases:
                with self.subTest(shape=value.shape, dtype=value.dtype):
                    with normal.reusable_cp_aux_workspace(value, 8) as output:
                        self.assertIsNone(output)
            with normal.reusable_cp_aux_workspace(aux, 4) as output:
                self.assertIsNone(output)
            with patch.object(normal, "REUSE_CP", False):
                with normal.reusable_cp_aux_workspace(None, 8) as output:
                    self.assertIsNone(output)
        with patch.object(cp, "_use_inplace_cp_output", return_value=False), patch.object(
            cp, "_use_segmented_cp_output", return_value=False
        ):
            with normal.reusable_cp_aux_workspace(aux, 8) as output:
                self.assertIsNone(output)

    def test_cp_aux_cross_stream_wait_and_exception_release(self):
        from sglang.srt.layers.utils import hcu_cp_utils as cp

        aux = self.x.repeat(1, 3)
        with patch.object(cp, "_use_inplace_cp_output", return_value=True):
            with normal.reusable_cp_aux_workspace(aux, 8):
                pass
            self.current.return_value = self.stream_b
            with normal.reusable_cp_aux_workspace(aux, 8):
                self.stream_b.wait_event.assert_called_once_with(self.event)
            with self.assertRaisesRegex(RuntimeError, "consumer failed"):
                with normal.reusable_cp_aux_workspace(aux, 8):
                    raise RuntimeError("consumer failed")
        self.assertFalse(self.arena.active)
        self.event.synchronize.assert_not_called()

    def test_cp_aux_release_records_the_last_consumer_stream(self):
        from sglang.srt.layers.utils import hcu_cp_utils as cp

        aux = self.x.repeat(1, 3)
        with patch.object(cp, "_use_inplace_cp_output", return_value=True):
            with normal.reusable_cp_aux_workspace(aux, 8):
                self.current.return_value = self.stream_b
            self.event.record.assert_called_once_with(self.stream_b)
            self.assertEqual(self.arena._borrow_stream, self.stream_b.cuda_stream)
            self.current.return_value = self.stream_a
            with normal.reusable_cp_aux_workspace(aux, 8):
                self.stream_a.wait_event.assert_called_once_with(self.event)


if __name__ == "__main__":
    unittest.main()
