import unittest

import torch

from sglang.srt.mem_cache.cp_cache_layer_split.staging import (
    StagingBufferManager,
    contiguous_request_page_capacity,
    remap_indices_to_staging,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


class TestCpCacheLayerSplitStaticPages(CustomTestCase):
    def test_lazy_shared_staging_grows_and_keeps_page_strides(self):
        manager = StagingBufferManager()
        manager.allocate_shared(
            {
                "c1": (16, lambda n: torch.zeros((n, 256), dtype=torch.uint8)),
                "c2": (32, lambda n: torch.zeros((n, 128), dtype=torch.uint8)),
            },
            lazy=True,
        )
        self.assertEqual(manager.get_existing("c1").shape, (0, 256))
        c2 = manager.ensure_shared_pages("c2", 3)
        self.assertEqual(c2.shape, (3, 128))
        self.assertEqual(c2.untyped_storage().nbytes(), 3 * 128)
        c1 = manager.ensure_shared_pages("c1", 4)
        same_storage = manager.ensure_shared_pages("c2", 8)
        self.assertEqual(c1.data_ptr(), same_storage.data_ptr())
        self.assertEqual(same_storage.stride(), (128, 1))
        self.assertEqual(manager.ensure_shared_pages("c1", None).shape, (16, 256))
        with self.assertRaises(ValueError):
            manager.ensure_shared_pages("c2", 33)

    def test_contiguous_request_page_capacity(self):
        self.assertEqual(
            contiguous_request_page_capacity(32768 + 127, 1, 256, 1000), 131
        )
        self.assertEqual(contiguous_request_page_capacity(0, 4, 256, 1000), 1)
        self.assertEqual(contiguous_request_page_capacity(1000, 8, 64, 3), 3)

    def test_static_selection_padding_remap(self):
        active_mask = torch.tensor([1, 0, 1, 1, 0], dtype=torch.int32)
        selected_pages = torch.nonzero_static(
            active_mask, size=4, fill_value=-1
        ).flatten()
        indices = torch.tensor([1, 10, 13, -1], dtype=torch.int32)
        remap_fn = getattr(
            remap_indices_to_staging, "__wrapped__", remap_indices_to_staging
        )
        remapped = remap_fn(
            indices,
            selected_pages,
            page_size=4,
            max_pages=5,
            static_selected_pages=True,
        )
        self.assertTrue(torch.equal(remapped, torch.tensor([1, 6, 9, -1])))


if __name__ == "__main__":
    unittest.main()
