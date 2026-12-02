"""Architecture detection must not initialize HIP in HTTP/tokenizer processes.

The fake driver lives in a real child interpreter: querying it mutates only the
child's state, and device visibility still selects the same architecture. This
regresses the import-time get_device_properties(0) incident on HCU.
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.utils import common
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestHipProbeIsolation(CustomTestCase):
    def setUp(self):
        self._clear_caches()
        self.addCleanup(self._clear_caches)

    @staticmethod
    def _clear_caches():
        for name in (
            "_get_hip_device_arch",
            "is_hip",
            "is_hcu",
            "is_gfx938_supported",
            "is_gfx942_supported",
            "is_gfx95_supported",
            "is_gfx1250_supported",
        ):
            predicate = getattr(common, name, None)
            if predicate is not None:
                predicate.cache_clear()

    def test_architecture_probe_preserves_visibility_without_parent_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Only the child imports this fake driver; production query code is real.
            Path(tmp, "torch.py").write_text(
                "import os\n"
                "from types import SimpleNamespace\n"
                "def properties(index):\n"
                "    assert index == 0\n"
                "    arch = os.environ['HIP_VISIBLE_DEVICES']\n"
                "    return SimpleNamespace(gcnArchName=arch + ':sramecc+:xnack-')\n"
                "cuda = SimpleNamespace(get_device_properties=properties)\n"
            )
            for arch, hcu in (
                ("gfx936", True),
                ("gfx938", True),
                ("gfx928", True),
                ("gfx942", False),
                ("gfx950", False),
                ("gfx1250", False),
            ):
                with self.subTest(arch=arch):
                    self._clear_caches()
                    with (
                        patch.object(torch.version, "hip", "test"),
                        patch.object(torch.cuda, "is_initialized", return_value=False),
                        patch.object(
                            torch.cuda,
                            "get_device_properties",
                            side_effect=AssertionError("parent initialized GPU"),
                        ),
                        patch.dict(
                            os.environ, {"PYTHONPATH": tmp, "HIP_VISIBLE_DEVICES": arch}
                        ),
                    ):
                        self.assertEqual(common.is_hcu(), hcu)
                        self.assertEqual(common.is_gfx938_supported(), arch == "gfx938")
                        self.assertEqual(common.is_gfx942_supported(), arch == "gfx942")
                        self.assertEqual(common.is_gfx95_supported(), arch == "gfx950")
                        self.assertEqual(
                            common.is_gfx1250_supported(), arch == "gfx1250"
                        )
                        # Cached probing cannot start another process during inference.
                        with patch.object(
                            common.subprocess,
                            "run",
                            side_effect=AssertionError("reprobe"),
                        ):
                            self.assertEqual(common.is_hcu(), hcu)
                            self.assertEqual(
                                common._get_hip_device_arch().split(":")[0], arch
                            )

    def test_initialized_engine_keeps_direct_device_query(self):
        with (
            patch.object(torch.version, "hip", "test"),
            patch.object(torch.cuda, "is_initialized", return_value=True),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx938:xnack-"),
            ),
            patch.object(
                common.subprocess, "run", side_effect=AssertionError("unexpected child")
            ),
        ):
            self.assertTrue(common.is_hcu())
            self.assertTrue(common.is_gfx938_supported())

    def test_quantization_cache_defers_device_query_until_engine_use(self):
        with patch.object(common.W8a8GetCacheJSON, "_instance", None):
            with patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=AssertionError("import initialized GPU"),
            ):
                cache = common.W8a8GetCacheJSON()
                self.assertEqual(cache.weight_shapes, [])
                self.assertIs(common.W8a8GetCacheJSON(), cache)

            def properties(index):
                self.assertEqual(index, 5)
                return SimpleNamespace(
                    gcnArchName="gfx936:xnack-", multi_processor_count=80
                )

            with (
                patch.object(torch.cuda, "current_device", return_value=5),
                patch.object(
                    torch.cuda, "get_device_properties", side_effect=properties
                ),
            ):
                self.assertTrue(
                    cache.get_w8a8json_name(64, 128).endswith(
                        "W8A8_64_128_gfx936_80cu.json"
                    )
                )
            with patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=AssertionError("reprobe"),
            ):
                self.assertEqual(cache.device_name, "gfx936_80cu")

    def test_non_hip_and_failed_probe_do_not_fall_back_to_parent_init(self):
        with patch.object(torch.version, "hip", None):
            self.assertFalse(common.is_hcu())
        self._clear_caches()
        with (
            patch.object(torch.version, "hip", "test"),
            patch.object(torch.cuda, "is_initialized", return_value=False),
            patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=AssertionError("parent init"),
            ),
            patch.object(
                common.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired("probe", 30),
            ),
        ):
            self.assertFalse(common.is_hcu())


if __name__ == "__main__":
    unittest.main()
