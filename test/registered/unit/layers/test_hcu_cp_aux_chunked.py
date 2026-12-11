import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.cp import interleave
from sglang.srt.layers.utils import hcu_cp_utils as cp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestChunkedCpAuxOutput(CustomTestCase):
    def check_case(self, shape, strided=False, gather_index=None):
        world = 8
        count = torch.tensor(shape).prod().item()
        if strided:
            local = torch.arange(count * 2).view(*shape, 2)[..., 0]
        else:
            local = torch.arange(count).view(shape)
        shards = [local + rank * 10000 for rank in range(world)]
        source = local if strided else shards[0]
        expected = torch.stack(shards, dim=1).flatten(0, 1)
        if gather_index is not None:
            expected = torch.cat(shards)[gather_index]
        cursor, calls = 0, []

        def gather(out, x):
            nonlocal cursor
            rows = x.shape[0]
            chunk = torch.cat([rank[cursor:cursor + rows].reshape(x.shape)
                               for rank in shards])
            out.copy_(chunk)
            cursor += rows
            calls.append(rows)

        parallel = SimpleNamespace(attn_cp_group=None)
        batch = SimpleNamespace(attn_cp_metadata=SimpleNamespace(gather_index=gather_index))
        with ExitStack() as stack:
            stack.enter_context(patch(
                'sglang.srt.layers.attention.dsa.utils.is_dsa_prefill_cp_round_robin_split',
                return_value=True,
            ))
            for module in (cp, interleave):
                stack.enter_context(patch.object(module, 'get_parallel', return_value=parallel))
                stack.enter_context(patch.object(module, 'is_allocation_symmetric', return_value=False))
                stack.enter_context(patch.object(module, 'use_symmetric_memory',
                                                  side_effect=lambda *a, **kw: nullcontext()))
                stack.enter_context(patch.object(module, 'attn_cp_all_gather_into_tensor',
                                                  side_effect=gather))
            stack.enter_context(patch.object(cp, '_use_inplace_cp_output', return_value=False))
            stack.enter_context(patch.object(interleave, '_HCU_GATHER_CHUNK_THRESHOLD_BYTES', 1))
            stack.enter_context(patch.object(interleave, '_HCU_GATHER_CHUNK_BYTES', 2048))
            actual = cp.cp_all_gather_rerange_output(
                source, world, batch, None, chunk_large_output=True
            )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(tuple(actual.shape), tuple(expected.shape))
        self.assertEqual(cursor, shape[0])
        self.assertNotEqual(actual.untyped_storage().data_ptr(), source.untyped_storage().data_ptr())
        if gather_index is None:
            self.assertGreater(len(calls), 1)
        else:
            self.assertEqual(calls, [shape[0]])

    def test_trailing_dimensions_and_noncontiguous_features(self):
        for shape in ((16, 32), (16, 3, 32), (16, 2, 3, 16)):
            for strided in (False, True):
                with self.subTest(shape=shape, strided=strided):
                    self.check_case(shape, strided)

    def test_tail_gather_index_preserves_existing_mapping(self):
        self.check_case((16, 3, 32), gather_index=torch.tensor([7, 1, 21, 5]))


if __name__ == '__main__':
    unittest.main()
