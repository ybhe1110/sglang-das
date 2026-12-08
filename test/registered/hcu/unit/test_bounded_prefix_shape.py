import types
import unittest
from contextlib import nullcontext
from unittest.mock import patch

from sglang.srt.model_executor.runner import hcu_bounded_prefix_graph as bounded
from sglang.srt.model_executor.runner.hcu_bounded_prefix_graph import (
    _PRE_TAIL_BUCKETS,
    _PRE_TAIL_MIN_ROWS,
    _TAIL_BUCKETS,
    _TAIL_MIN_ROWS,
    _admit_prefix_bucket,
    _layers_topk_specs_ready,
    _pick_row_bucket,
)
from sglang.test.ci.ci_register import register_hcu_ci
from sglang.test.test_utils import CustomTestCase

register_hcu_ci(est_time=8, suite="stage-b-test-1-hcu-small")


class TestBoundedPrefixShape(unittest.TestCase):
    def test_pre_tail_exact_buckets_across_input_lengths(self):
        # 4K (32/req), 32K (64/req), 64K (96/req), 128K (192/req)
        for live_rows, expected in [
            (32, 32),
            (64, 64),
            (96, 96),
            (192, 192),
            (256, 256),
            (384, 384),
            (512, 512),
        ]:
            self.assertEqual(
                _admit_prefix_bucket(
                    live_rows,
                    [32256],
                    _PRE_TAIL_BUCKETS,
                    min_rows=_PRE_TAIL_MIN_ROWS,
                    max_rows=512,
                ),
                expected,
            )

    def test_tail_buckets_and_rounding(self):
        self.assertEqual(
            _admit_prefix_bucket(
                16, [32256], _TAIL_BUCKETS, min_rows=_TAIL_MIN_ROWS, max_rows=192
            ),
            16,
        )
        self.assertEqual(
            _admit_prefix_bucket(
                176, [32256] * 11, _TAIL_BUCKETS, min_rows=_TAIL_MIN_ROWS, max_rows=192
            ),
            192,
        )
        self.assertIsNone(
            _admit_prefix_bucket(
                240, [32256] * 15, _TAIL_BUCKETS, min_rows=_TAIL_MIN_ROWS, max_rows=192
            )
        )

    def test_cold_and_tiny_warmup_batches_stay_eager(self):
        self.assertIsNone(
            _admit_prefix_bucket(
                64, [0], _PRE_TAIL_BUCKETS, min_rows=_PRE_TAIL_MIN_ROWS, max_rows=512
            )
        )
        self.assertIsNone(
            _admit_prefix_bucket(
                64, [], _PRE_TAIL_BUCKETS, min_rows=_PRE_TAIL_MIN_ROWS, max_rows=512
            )
        )
        self.assertIsNone(
            _admit_prefix_bucket(
                2, [16], _PRE_TAIL_BUCKETS, min_rows=_PRE_TAIL_MIN_ROWS, max_rows=512
            )
        )
        self.assertIsNone(
            _admit_prefix_bucket(
                2, [16], _TAIL_BUCKETS, min_rows=_TAIL_MIN_ROWS, max_rows=192
            )
        )

    def test_compute_saturated_batches_and_custom_cap(self):
        self.assertIsNone(
            _pick_row_bucket(960, _PRE_TAIL_BUCKETS, max_rows=512, min_rows=32)
        )
        self.assertIsNone(
            _pick_row_bucket(384, _PRE_TAIL_BUCKETS, max_rows=256, min_rows=32)
        )
        self.assertEqual(
            _pick_row_bucket(240, _PRE_TAIL_BUCKETS, max_rows=512, min_rows=32), 256
        )

    def test_topk_specs_ready_gate(self):
        dense = types.SimpleNamespace(mlp=types.SimpleNamespace())
        moe_unwarmed = types.SimpleNamespace(mlp=types.SimpleNamespace(experts=object()))
        moe_warmed = types.SimpleNamespace(
            mlp=types.SimpleNamespace(experts=object(), _prefix_topk_spec=((8,), int))
        )
        self.assertFalse(_layers_topk_specs_ready([dense, moe_unwarmed]))
        self.assertTrue(_layers_topk_specs_ready([dense, moe_warmed]))


class TestBoundedCaptureFallback(CustomTestCase):
    def test_rejected_capture_leaves_prefix_and_tail_on_eager_path(self):
        """A rejected vote must not read a missing graph or retain batch state."""
        ns = types.SimpleNamespace
        batch = ns(extend_prefix_lens_cpu=[32256])
        prefix = object.__new__(bounded.HcuBoundedPrefixGraph)
        tail = object.__new__(bounded.HcuBoundedTailMegaGraph)
        state = ns(
            streams=bounded.torch.empty(0),
            input=None,
            residual=ns(shape=(16, 8)),
            pre=None,
        )
        cases = (
            (
                prefix,
                32,
                (ns(shape=(32, 8)), ns(shape=(32,)), None, None, None, batch),
                (32, 32, ns(shape=(32, 8)), ns(shape=(32,)), None, None, None, batch),
            ),
            (
                tail,
                (16, False),
                (
                    state,
                    ns(shape=(16,)),
                    None,
                    None,
                    None,
                    batch,
                    ns(cp_metadata=ns(per_rank_actual_token=[16] * 8)),
                ),
                (
                    16,
                    False,
                    16,
                    state.residual,
                    None,
                    ns(shape=(16,)),
                    None,
                    None,
                    None,
                    batch,
                ),
            ),
        )
        with (
            patch.object(
                bounded,
                "get_parallel",
                return_value=ns(tp_group=ns(cpu_group=object())),
            ),
            patch.object(
                bounded,
                "get_forward",
                return_value=ns(scoped=lambda **kw: nullcontext()),
            ),
            patch.object(
                bounded.torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            patch.object(bounded, "_layers_topk_specs_ready", return_value=True),
            patch.object(
                bounded,
                "hcu_graph_capture_guard",
                side_effect=lambda group: nullcontext(False),
            ),
        ):
            for runner, key, run_args, pending in cases:
                with self.subTest(runner=type(runner).__name__):
                    runner.supported = True
                    runner.entries = {}
                    runner.warmed = {key}
                    runner.model = ns(
                        start_layer=0,
                        late_layer_start=1,
                        end_layer=2,
                        layers=[None, None],
                    )
                    with patch.object(
                        runner,
                        "_capture_bucket",
                        side_effect=AssertionError("unsafe capture"),
                    ):
                        self.assertIsNone(runner.run(*run_args))
                        runner.pending_capture = pending
                        runner.capture_pending()
                    self.assertEqual(runner.entries, {})
                    self.assertIsNone(runner.pending_capture)
                    self.assertIsNone(runner.forward_batch)
                    self.assertIsNone(runner.live_rows)


if __name__ == "__main__":
    unittest.main()
