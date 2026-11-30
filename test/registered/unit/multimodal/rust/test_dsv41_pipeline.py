"""V4.1 native image features/token spans against the Python/PIL reference."""

import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import msgspec
import numpy as np
import torch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()
from sglang.srt.multimodal.deepseek_v41_image_processing import (  # noqa: E402
    num_image_tokens,
    patchify_image,
)
from sglang.srt.rust_server.multimodal import (  # noqa: E402
    RustDsv41Spec,
    RustMmProcessor,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _mm_rust_utils import load_core, make_image  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
CORE = load_core()
DRIVER = getattr(getattr(CORE, "dsv41", None), "process_mm", None)


@unittest.skipUnless(DRIVER, "native V4.1 pipeline not built")
class TestDsv41Pipeline(CustomTestCase):
    def test_bf16_shared_memory_transport(self):
        from multiprocessing import shared_memory

        spec = RustDsv41Spec(
            feature_shm=True,
            image_token_id=129264,
            patch_size=14,
            downsample_ratio=3,
            min_pixels=295936,
            max_image_tokens=1024,
            max_wh_ratio=None,
        )
        bits = np.arange(6 * 3 * 14 * 14, dtype=np.uint16).reshape(6, 3, 14, 14)
        shm = shared_memory.SharedMemory(create=True, size=bits.nbytes)
        try:
            shm.buf[:] = bits.tobytes()
            meta = dict(
                items=[
                    dict(
                        modality="image",
                        hash=123,
                        offsets=[(1, 5)],
                        model_specific_data=dict(n_vit_h=2, n_vit_w=3),
                    )
                ],
                token_ids=None,
                mrope_delta=None,
            )
            output = RustMmProcessor.wrap_encoded(
                spec,
                {
                    "mm.feature.0": SimpleNamespace(
                        name=shm.name, shape=bits.shape, dtype="uint16"
                    ),
                    "mm.meta": np.frombuffer(
                        msgspec.msgpack.encode(meta), dtype=np.uint8
                    ),
                },
            )
            tensor = output.mm_items[0].feature.materialize()
            self.assertEqual(tensor.dtype, torch.bfloat16)
            np.testing.assert_array_equal(tensor.view(torch.uint16).numpy(), bits)
        finally:
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass

    def test_pixels_and_expansion_match_python(self):
        for ratio in (None, 4):
            args = SimpleNamespace(
                vision_patch_size=14,
                vision_downsample_ratio=3,
                vision_min_pixels=295936,
                vision_max_n_token=1024,
                vision_max_wh_ratio=ratio,
            )
            spec = RustDsv41Spec(
                feature_shm=False,
                image_token_id=129264,
                patch_size=14,
                downsample_ratio=3,
                min_pixels=295936,
                max_image_tokens=1024,
                max_wh_ratio=ratio,
            )
            sources, expected, expected_ids, expected_offsets = [], [], [7], []
            for index, (width, height, mode) in enumerate(
                (
                    (32, 32, "RGB"),
                    (777, 401, "RGBA"),
                    (25, 2000, "L"),
                    (2300, 91, "RGB"),
                    (1800, 1400, "RGB"),
                )
            ):
                image = make_image(width, height, index).convert(mode)
                stream = io.BytesIO()
                image.save(stream, format="PNG")
                sources.append(stream.getvalue())
                feature, h, w, lh, lw = patchify_image(image, args)
                expected.append((feature, h, w))
                start = len(expected_ids)
                expected_ids.extend([129264] * num_image_tokens(lh, lw))
                expected_offsets.append((start, len(expected_ids) - 1))
                expected_ids.append(8 + index)
            ids = [7]
            for index in range(len(sources)):
                ids.extend((129264, 8 + index))
            actual_ids, features, grids, offsets = DRIVER(
                ids, sources, spec.rust_json()
            )
            self.assertEqual(actual_ids, expected_ids)
            self.assertEqual(offsets, expected_offsets)
            for bits, grid, (feature, h, w) in zip(features, grids, expected):
                self.assertEqual(grid, (h, w))
                actual = (
                    torch.from_numpy(bits).view(torch.bfloat16).reshape(feature.shape)
                )
                torch.testing.assert_close(actual, feature, rtol=0, atol=0)

    def test_bf16_drain_preserves_shape_metadata_and_storage(self):
        spec = RustDsv41Spec(
            feature_shm=False,
            image_token_id=129264,
            patch_size=14,
            downsample_ratio=3,
            min_pixels=295936,
            max_image_tokens=1024,
            max_wh_ratio=None,
        )
        bits = np.arange(6 * 3 * 14 * 14, dtype=np.uint16).reshape(6, 3, 14, 14)
        meta = dict(
            items=[
                dict(
                    modality="image",
                    hash=123,
                    offsets=[(1, 5)],
                    model_specific_data=dict(n_vit_h=2, n_vit_w=3),
                )
            ],
            token_ids=None,
            mrope_delta=None,
        )
        output = RustMmProcessor.wrap_encoded(
            spec,
            {
                "mm.feature.0": bits,
                "mm.meta": np.frombuffer(msgspec.msgpack.encode(meta), dtype=np.uint8),
            },
        )
        item = output.mm_items[0]
        self.assertEqual(item.feature.dtype, torch.bfloat16)
        self.assertEqual(item.feature.data_ptr(), bits.ctypes.data)
        self.assertEqual(tuple(item.feature.shape), (6, 3, 14, 14))
        self.assertEqual(item.n_vit_h, 2)
        self.assertEqual(item.n_vit_w, 3)
        self.assertIsNone(output.mrope_positions)


if __name__ == "__main__":
    unittest.main()
