"""CPU feature transport must preserve media without allocating a GPU context.

Regression for upstream #40072/#40073: nvJPEG, video decode and pin_memory must
not implicitly initialize a tokenizer GPU. GPU transports and the independent
encoder retain their explicit GPU decode paths.
"""

import asyncio
import io
import subprocess
import sys
import unittest
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.schedule_batch import Modality
from sglang.srt.multimodal.processors import base_processor
from sglang.srt.runtime_context import get_context, reset_context
from sglang.srt.utils import common, video_decoder

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


FRAMES = (
    torch.arange(8 * 56 * 56 * 3, dtype=torch.int64)
    .to(torch.uint8)
    .reshape(8, 56, 56, 3)
)


class FakeVideoDecoder:
    """Codec boundary with deterministic pixels, also usable by parallel decode."""

    def __init__(self, source, **kwargs):
        self.metadata = SimpleNamespace(average_fps=2, height=56, width=56)

    def __len__(self):
        return len(FRAMES)

    def get_frames_at(self, indices):
        return SimpleNamespace(data=FRAMES[indices].clone())


class TestFeatureTransportDecodeGating(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # Processors only use these GPU model classes as registration identities.
        # Keep all media processing real without importing unrelated HCU model
        # implementations on CPU CI. The fresh HTTP subprocess below has none
        # of these model stubs and checks the actual entrypoint import graph.
        class RegistrationModule(ModuleType):
            def __getattr__(self, name):
                if not name[0].isupper():
                    raise AttributeError(name)

                def no_inference(self, *args, **kwargs):
                    raise AssertionError("Media test constructed an inference model")

                model = type(name, (), {"__init__": no_inference})
                setattr(self, name, model)
                return model

        names = (
            "cosmos3",
            "interns2_mobius",
            "interns2preview",
            "qwen2_5_vl",
            "qwen2_vl",
            "qwen3_5",
            "qwen3_5_mtp",
            "qwen3_omni_moe",
            "qwen3_vl",
            "qwen3_vl_moe",
            "qwen4_exp",
            "ernie45_vl",
            "glm4v",
            "glm4v_moe",
        )
        modules = {
            f"sglang.srt.models.{name}": RegistrationModule(name) for name in names
        }
        scope = patch.dict(sys.modules, modules)
        scope.start()
        cls.addClassCleanup(scope.stop)
        from sglang.srt.multimodal.processors import ernie45_vl, qwen_vl

        cls.ernie45_vl = ernie45_vl
        cls.qwen_vl = qwen_vl

    def tearDown(self):
        reset_context()

    def test_http_and_tokenizer_import_without_gpu_initialization(self):
        # Fresh process: imports cached by this test file must not mask an eager
        # initialization in an HTTP/tokenizer dependency.
        code = """
from unittest.mock import patch
import torch
with patch.object(torch.cuda, '_lazy_init', side_effect=AssertionError('GPU init')):
    from sglang.test.test_utils import maybe_stub_sgl_kernel
    maybe_stub_sgl_kernel()
    import sglang.srt.entrypoints.http_server
    import sglang.srt.managers.tokenizer_manager
    import sglang.srt.managers.multi_tokenizer_mixin
    import sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe
    import sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe
    assert not torch.cuda.is_initialized()
"""
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        self.assertEqual(result.returncode, 0, result.stderr[-5000:])

    def test_cpu_and_unpublished_image_decode_preserve_pixels_without_cuda(self):
        data = io.BytesIO()
        Image.new("RGB", (16, 12), (80, 120, 160)).save(data, format="JPEG")
        payload = data.getvalue()
        expected = np.asarray(Image.open(io.BytesIO(payload)).convert("RGB"))
        for mode in (None, "cpu"):
            reset_context()
            scope = (
                nullcontext()
                if mode is None
                else get_context().override_server_args(mm_feature_transport=mode)
            )
            with (
                self.subTest(mode=mode),
                scope,
                patch.object(common, "is_cuda", return_value=True),
                patch.object(
                    torch.cuda, "_lazy_init", side_effect=AssertionError("GPU init")
                ),
                patch(
                    "torchvision.io.decode_jpeg",
                    side_effect=AssertionError("nvJPEG init"),
                ) as gpu_decode,
            ):
                result = base_processor.BaseMultimodalProcessor._load_single_item(
                    payload, Modality.IMAGE
                )
                np.testing.assert_array_equal(np.asarray(result), expected)
                self.assertEqual(gpu_decode.call_count, 0)

    def test_gpu_image_transport_preserves_decode_mode_and_cpu_override(self):
        expected = torch.ones(3, 12, 16, dtype=torch.uint8)

        def decode(data, mode):
            return (
                expected if mode == "nvjpeg_fancy" else Image.new("RGB", (16, 12))
            ), None

        for transport in ("cuda_ipc", "cuda_vmm"):
            with (
                self.subTest(transport=transport),
                get_context().override_server_args(mm_feature_transport=transport),
            ):
                with patch.object(base_processor, "load_image", side_effect=decode):
                    with patch.object(
                        base_processor.BaseMultimodalProcessor,
                        "gpu_image_decode",
                        "nvjpeg_fancy",
                    ):
                        result = (
                            base_processor.BaseMultimodalProcessor._load_single_item(
                                b"jpeg", Modality.IMAGE
                            )
                        )
                        self.assertIs(result, expected)
                    with patch.object(
                        base_processor.BaseMultimodalProcessor,
                        "gpu_image_decode",
                        False,
                    ):
                        result = (
                            base_processor.BaseMultimodalProcessor._load_single_item(
                                b"jpeg", Modality.IMAGE
                            )
                        )
                        self.assertIsInstance(result, Image.Image)

    def test_fast_processor_respects_transport_and_gpu_placement(self):
        class Processor(base_processor.BaseMultimodalProcessor):
            async def process_mm_data_async(self, *args, **kwargs):
                raise NotImplementedError

        processor = Processor.__new__(Processor)
        processor.server_args = SimpleNamespace(base_gpu_id=3)
        platform = SimpleNamespace(is_cuda_alike=lambda: True, device_type="cuda")
        for transport in ("cpu", "cuda_ipc", "cuda_vmm"):
            processor.mm_feature_transport = transport
            with (
                self.subTest(transport=transport),
                get_context().override_server_args(mm_feature_transport=transport),
                patch.object(base_processor, "_is_cpu", False),
                patch.object(base_processor, "_is_xpu", False),
                patch.object(base_processor, "_is_npu", False),
                patch.object(base_processor.platforms, "current_platform", platform),
            ):
                self.assertEqual(
                    processor._fast_image_processor_device(object()),
                    "cpu" if transport == "cpu" else "cuda:3",
                )

    def test_video_decode_policy_and_parallel_cpu_pixels(self):
        for transport in ("cpu", "cuda_ipc", "cuda_vmm"):
            for threads in (1, 2):
                with (
                    self.subTest(transport=transport, threads=threads),
                    get_context().override_server_args(mm_feature_transport=transport),
                    patch.object(video_decoder, "_BACKEND", "torchcodec"),
                    patch.object(
                        video_decoder, "VideoDecoder", FakeVideoDecoder, create=True
                    ),
                    patch.object(common, "is_cuda", return_value=True),
                    patch.object(video_decoder, "_try_cuda_backend", return_value=True),
                ):
                    # CPU model-level override must remain effective even with GPU transport.
                    with patch.object(
                        base_processor.BaseMultimodalProcessor,
                        "video_preprocessing_device",
                        "cpu",
                    ):
                        decoder = (
                            base_processor.BaseMultimodalProcessor._load_single_item(
                                b"video", Modality.VIDEO
                            )
                        )
                    self.assertEqual(decoder.device, "cpu")
                    decoder._num_decode_threads = threads
                    pins = []

                    def pin(tensor, *args, **kwargs):
                        if transport == "cpu":
                            raise AssertionError("CPU transport pinned memory")
                        pins.append(tensor.shape)
                        return tensor.clone()

                    with (
                        patch.object(
                            video_decoder, "_is_cpu_engine", return_value=False
                        ),
                        patch.object(torch.Tensor, "pin_memory", pin),
                    ):
                        output = decoder.get_frames_as_tensor([3, 1, 5, 0])
                    torch.testing.assert_close(output, FRAMES[[3, 1, 5, 0]])
                    self.assertEqual(bool(pins), transport != "cpu")
                    decoder.close()
                    decoder = base_processor.BaseMultimodalProcessor._load_single_item(
                        b"video", Modality.VIDEO
                    )
                    self.assertEqual(
                        decoder.device, "cpu" if transport == "cpu" else "cuda"
                    )
                    decoder.close()

    def test_decord_cpu_fallback_never_pins(self):
        with (
            patch.object(video_decoder, "_BACKEND", "torchcodec"),
            patch.object(video_decoder, "VideoDecoder", FakeVideoDecoder, create=True),
        ):
            decoder = video_decoder.VideoDecoderWrapper(b"video", pin=False)
        decoder._decoder = SimpleNamespace(
            get_batch=lambda indices: SimpleNamespace(
                asnumpy=lambda: FRAMES[indices].numpy()
            )
        )
        with (
            patch.object(video_decoder, "_BACKEND", "decord"),
            patch.object(torch.Tensor, "pin_memory", side_effect=AssertionError("pin")),
        ):
            torch.testing.assert_close(
                decoder.get_frames_as_tensor([2, 0]), FRAMES[[2, 0]]
            )
        decoder.close()

    def test_encoder_video_decode_remains_gpu_enabled_with_cpu_transport(self):
        from sglang.srt.disaggregation.encoder import preprocessor
        from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessor

        encoder = EncoderPreprocessor.__new__(EncoderPreprocessor)
        encoder.model_type = "qwen3_vl"
        with (
            get_context().override_server_args(mm_feature_transport="cpu"),
            patch.object(preprocessor, "is_cuda", return_value=True),
            patch.object(common, "is_cuda", return_value=True),
            patch.object(video_decoder, "_BACKEND", "torchcodec"),
            patch.object(video_decoder, "VideoDecoder", FakeVideoDecoder, create=True),
            patch.object(video_decoder, "_try_cuda_backend", return_value=True),
        ):
            decoder = encoder._load_single_item(b"video", Modality.VIDEO)
            self.assertEqual(decoder.device, "cuda")
            self.assertTrue(decoder._pin)
            decoder.close()

    def test_audio_and_precomputed_inputs_are_unchanged(self):
        import soundfile

        samples = np.linspace(-0.5, 0.5, 160, dtype=np.float32)
        data = io.BytesIO()
        soundfile.write(data, samples, 16000, format="WAV", subtype="FLOAT")
        with (
            get_context().override_server_args(mm_feature_transport="cpu"),
            patch.object(
                torch.cuda, "_lazy_init", side_effect=AssertionError("GPU init")
            ),
        ):
            result = base_processor.BaseMultimodalProcessor._load_single_item(
                data.getvalue(), Modality.AUDIO, audio_sample_rate=16000
            )
            np.testing.assert_allclose(result, samples, atol=1e-6)
            for modality in (Modality.IMAGE, Modality.VIDEO, Modality.AUDIO):
                payload = {"format": "precomputed_embedding", "data": [1, 2, 3]}
                self.assertIs(
                    base_processor.BaseMultimodalProcessor._load_single_item(
                        payload, modality
                    ),
                    payload,
                )

    def test_qwen_and_ernie_cpu_preprocessing_matches_gpu_transport_pixels(self):
        qwen_vl, ernie45_vl = self.qwen_vl, self.ernie45_vl
        for processor in (qwen_vl, ernie45_vl):
            results = []
            for transport in ("cpu", "cuda_ipc"):
                with (
                    self.subTest(processor=processor.__name__, transport=transport),
                    get_context().override_server_args(mm_feature_transport=transport),
                    patch.object(video_decoder, "_BACKEND", "torchcodec"),
                    patch.object(
                        video_decoder, "VideoDecoder", FakeVideoDecoder, create=True
                    ),
                ):
                    decoder = video_decoder.VideoDecoderWrapper(
                        b"video", num_decode_threads=1, pin=False
                    )
                    if processor is ernie45_vl:
                        decoder.close()

                        class ErnieReader:
                            def __len__(self):
                                return len(FRAMES)

                            def get_avg_fps(self):
                                return 2

                            def get_batch(self, idx):
                                return SimpleNamespace(
                                    asnumpy=lambda: FRAMES[idx].numpy()
                                )

                        decoder = ErnieReader()
                    pins = []

                    def pin(tensor, *args, **kwargs):
                        if transport == "cpu":
                            raise AssertionError("CPU pin")
                        pins.append(tensor.shape)
                        return tensor.clone()

                    with (
                        patch.object(torch.Tensor, "pin_memory", pin),
                        patch.object(qwen_vl, "is_cpu", return_value=False),
                    ):
                        result, metadata = asyncio.run(
                            processor.preprocess_video(decoder)
                        )
                    self.assertEqual(bool(pins), transport != "cpu")
                    results.append((result, metadata))
            torch.testing.assert_close(results[0][0], results[1][0])
            np.testing.assert_array_equal(
                results[0][1]["frames_indices"], results[1][1]["frames_indices"]
            )


if __name__ == "__main__":
    unittest.main()
