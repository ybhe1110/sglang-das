import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers import hcu_dsv41_prefill_policy as policy
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestGfx938Prefill(unittest.TestCase):
    def test_72cu_requires_same_opt_ins_as_64cu(self):
        for cu in (64, 72):
            for enabled in (False, True):
                arch = "gfx938:sramecc+:xnack-"
                self.assertEqual(policy.dense_device_supported(arch, cu, enabled), enabled)
                self.assertEqual(
                    policy.auxiliary_prefill_supported(arch, cu, 4096, enabled), enabled
                )
                self.assertFalse(
                    policy.auxiliary_prefill_supported(arch, cu, 4095, enabled)
                )

    def test_static_prefill_replica_width(self):
        def width(total, extra, static=True, gfx938=True):
            return policy.graph_local_experts(
                total, redundant=extra, static=static, gfx938=gfx938
            )

        self.assertEqual(width(384, 0, False, False), 48)
        self.assertEqual(width(448, 64), 56)
        self.assertEqual(width(512, 128), 64)
        self.assertEqual(width(512, 128, static=False), 0)
        self.assertEqual(width(512, 128, gfx938=False), 0)
        self.assertEqual(width(512, 64), 0)
        self.assertEqual(width(448, 128), 0)
        self.assertEqual(width(480, 96), 0)
        self.assertEqual(width(448, 64, static=False), 0)
        self.assertEqual(width(448, 64, gfx938=False), 0)
        self.assertEqual(width(448, 0), 0)
        self.assertEqual(width(384, 64), 0)
        self.assertEqual(width(440, 56), 0)

    def test_dense(self):
        self.assertTrue(policy.dense_device_supported("gfx938:xnack-", 64, True))
        self.assertFalse(policy.dense_device_supported("gfx938", 64, False))
        self.assertFalse(policy.dense_device_supported("gfx938", 80, True))
        self.assertTrue(policy.dense_device_supported("gfx936", 80, False))
        self.assertFalse(policy.dense_shape_supported("gfx936", 3584))
        self.assertFalse(policy.dense_shape_supported("gfx938", 4095))


class TestDenseRows(unittest.TestCase):
    def test_dense_rows(self):
        for n in range(0, 4609):
            self.assertEqual(
                policy.dense_shape_supported("gfx938", n), n in range(512, 4097, 512)
            )


class TestAuxiliary(unittest.TestCase):
    def test_auxiliary_rows(self):
        for rows in range(512, 4097, 512):
            self.assertEqual(
                policy.auxiliary_prefill_supported("gfx938", 64, rows, True),
                rows in (512, 3584, 4096),
            )
            self.assertEqual(
                policy.auxiliary_prefill_supported("gfx936", 80, rows, True),
                rows == 4096,
            )


class TestGfx938Isolation(unittest.TestCase):
    def test_engram_requires_full_chunk_and_explicit_opt_in(self):
        with patch.object(policy, "is_gfx938_device", return_value=True) as check:
            for rows in (128, 512, 3584, 4095, 4097):
                self.assertFalse(policy.gfx938_engram_supported(rows, True, 0))
            self.assertFalse(policy.gfx938_engram_supported(4096, False, 0))
            check.assert_not_called()
            self.assertTrue(policy.gfx938_engram_supported(4096, True, 0))
            check.return_value = False
            self.assertFalse(policy.gfx938_engram_supported(4096, True, 0))


class TestNormal(unittest.TestCase):
    def test_normal(self):
        self.assertFalse(policy.normal_device_supported("gfx938", 64, True, False))
        self.assertTrue(policy.normal_device_supported("gfx938", 64, True, True))
        self.assertTrue(policy.normal_shape_supported("gfx938", 20, 4096))
        self.assertFalse(policy.normal_shape_supported("gfx938", 21, 4096))
        for layer in (0, 2, 3, 20):
            for rows in (128, 2048, 2400, 2624, 3936, 4000):
                self.assertTrue(policy.normal_shape_supported("gfx938", layer, rows))
            for rows in (0, 4097):
                self.assertFalse(policy.normal_shape_supported("gfx938", layer, rows))

    def test_normal_tail_requires_uniform_cp8(self):
        for rows in (16, 32, 48, 64, 80, 96, 240, 400, 511, 512, 528):
            cp = SimpleNamespace(
                per_rank_actual_token=[rows] * 8, per_rank_logical_token=[rows] * 8
            )
            for layer in (21, 39, 40):
                self.assertEqual(
                    policy.normal_shape_supported("gfx938:xnack-", layer, rows, cp=cp),
                    layer < 40 and rows in range(32, 513, 16),
                )
        self.assertFalse(policy.normal_shape_supported("gfx938", 21, 64))
        for key in ("per_rank_actual_token", "per_rank_logical_token"):
            cp = SimpleNamespace(
                per_rank_actual_token=[64] * 8, per_rank_logical_token=[64] * 8
            )
            setattr(cp, key, None)
            self.assertFalse(policy.normal_shape_supported("gfx938", 21, 64, cp=cp))
            setattr(cp, key, [64] * 7 + [63])
            self.assertFalse(policy.normal_shape_supported("gfx938", 21, 64, cp=cp))

    def test_gfx936_graph_paths_do_not_depend_on_gfx938_switches(self):
        for enabled in (True, False):
            self.assertTrue(
                policy.normal_device_supported("gfx936", 80, enabled, False)
            )
            self.assertTrue(policy.normal_shape_supported("gfx936", 22, 32))
            self.assertTrue(
                policy.tail_graph_device_supported("gfx936", 80, enabled, False, False)
            )

    def test_tail_graph_requires_all_prerequisites_on_gfx938(self):
        for cu, graph, ll, unified in (
            (80, True, True, True),
            (64, False, True, True),
            (64, True, False, True),
            (64, True, True, False),
        ):
            self.assertFalse(
                policy.tail_graph_device_supported("gfx938", cu, graph, ll, unified)
            )
        self.assertTrue(
            policy.tail_graph_device_supported("gfx938:xnack-", 64, True, True, True)
        )

    def test_graph_gemm_requires_explicit_keyword(self):
        accepts = policy.accepts_gemm_keyword
        self.assertTrue(accepts(lambda *, outputs: None, "outputs"))
        self.assertTrue(accepts(lambda config=None: None, "config"))
        self.assertFalse(accepts(lambda **kwargs: None, "outputs"))
        self.assertFalse(accepts(lambda outputs, /: None, "outputs"))
        self.assertFalse(accepts(None, "outputs"))
        with patch("inspect.signature", side_effect=ValueError):
            self.assertFalse(accepts(lambda: None, "config"))

    def test_indexer_tail_requires_uniform_cp8_and_static_experts(self):
        ranks = SimpleNamespace(ranks=list(range(8)))
        parallel = SimpleNamespace(tp_group=ranks, attn_cp_group=ranks, moe_ep_group=ranks)
        batch = SimpleNamespace(
            batch_size=1, extend_seq_lens_cpu=[32768],
            hcu_moe_valid_token_mask=None, pd_hidden_capture_layer_ids=None,
        )
        execution = SimpleNamespace(
            features=SimpleNamespace(enable_return_hidden_states=False),
            moe=SimpleNamespace(enable_eplb=False, ep_dispatch_algorithm="static"),
        )
        cp = SimpleNamespace(per_rank_logical_token=[16] * 8, per_rank_actual_token=[16] * 8)
        tail = SimpleNamespace(
            positions=SimpleNamespace(device=0), cp_metadata=cp, local_lens_cpu=[16]
        )
        with (
            patch.object(policy, "is_gfx938_device", return_value=True),
            patch("torch.cuda.get_device_properties", create=True) as props,
        ):
            def supported():
                return policy.gfx938_indexer_tail_supported(batch, tail, parallel, execution)

            props.return_value.multi_processor_count = 72
            self.assertTrue(supported())
            props.return_value.multi_processor_count = 64
            self.assertFalse(supported())
            props.return_value.multi_processor_count = 72
            execution.moe.enable_eplb = True
            self.assertFalse(supported())
            execution.moe.enable_eplb = False
            cp.per_rank_actual_token[-1] = 15
            self.assertFalse(supported())


if __name__ == "__main__":
    unittest.main()
