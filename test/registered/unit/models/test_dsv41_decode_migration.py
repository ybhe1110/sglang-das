"""CPU contracts for migrating the DSV4.1 decode changes onto current main."""

import ast
import functools
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")

ROOT = Path(__file__).resolve().parents[4] / "python/sglang"


def load(relative, name, **scope):
    path = ROOT / relative
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in ast.walk(tree) if getattr(n, "name", None) == name)
    node.decorator_list = []
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    tree = ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[]))
    scope.update(torch=torch, functools=functools)
    exec(compile(tree, str(path), "exec"), scope)
    return scope[name]


def flag(value):
    return SimpleNamespace(get=lambda: value)


class TestIndexerCompatibility(unittest.TestCase):
    def test_fp4_candidate_consumer_keeps_the_existing_lightop_abi(self):
        # An accepted FP4 build need not export the new INT8 public entry point.
        legacy = Mock(return_value=torch.zeros(1, 8))
        select = load(
            "srt/layers/attention/dsv4/candidate_indexer_lightop.py",
            "select_decode",
            LightopBlockTable=SimpleNamespace,
            lightop_indexer=SimpleNamespace(paged_mqa_logits_fp4=legacy),
            topk_transform_paged=Mock(),
        )
        inputs = SimpleNamespace(
            native_int8=False,
            q_fp4=object(),
            q_sf=object(),
            k_cache=object(),
            weights=object(),
        )
        table = SimpleNamespace(
            valid_lens=object(), phys_blocks=object(), schedule=object()
        )
        with patch.dict(
            sys.modules, {"lightop.attention": ModuleType("lightop.attention")}
        ):
            select(
                SimpleNamespace(topk_blocks=1, block_size=8), table, inputs, object()
            )
        self.assertIs(legacy.call_args.args[0][0], inputs.q_fp4)
        self.assertIs(legacy.call_args.args[0][1], inputs.q_sf)
        self.assertIs(legacy.call_args.args[5], table.schedule)

    def test_int8_candidate_consumer_uses_native_query(self):
        native = Mock(return_value=torch.zeros(1, 8))
        attention = ModuleType("lightop.attention")
        attention.sparse_paged_mqa_logits = native
        legacy = Mock(side_effect=AssertionError("INT8 must not use FP4"))
        select = load(
            "srt/layers/attention/dsv4/candidate_indexer_lightop.py",
            "select_decode",
            LightopBlockTable=SimpleNamespace,
            lightop_indexer=SimpleNamespace(paged_mqa_logits_fp4=legacy),
            topk_transform_paged=Mock(),
        )
        inputs = SimpleNamespace(
            native_int8=True,
            q_fp4=object(),
            q_sf=object(),
            k_cache=object(),
            weights=object(),
        )
        table = SimpleNamespace(
            valid_lens=object(), phys_blocks=object(), schedule=None
        )
        with patch.dict(sys.modules, {"lightop.attention": attention}):
            select(
                SimpleNamespace(topk_blocks=1, block_size=8), table, inputs, object()
            )
        self.assertIs(native.call_args.args[0], inputs.q_fp4)
        self.assertFalse(native.call_args.kwargs["is_prefill"])
        legacy.assert_not_called()

    def test_int8_does_not_require_fp4_paired_rows_abi(self):
        paired = load(
            "kernels/ops/attention/dsv4/lightop_indexer.py",
            "lightop_paired_rows_available",
            envs=SimpleNamespace(SGLANG_DSV41_HCU_INT8_INDEXER=flag(True)),
            lightop_paged_indexer_available=lambda: True,
            _lightop_modules=lambda: (SimpleNamespace(), SimpleNamespace()),
            _PAIRED_ROWS_ABI=2,
        )
        self.assertFalse(paired())

    def test_native_prefill_admission_is_independent_of_fp4_kernels(self):
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            seq_lens_cpu=[1],
            extend_seq_lens_cpu=[1],
        )
        for native, fp4, forced_torch, expected in (
            (True, False, False, True),
            (False, False, False, False),
            (False, True, False, True),
            (True, False, True, False),
        ):
            with self.subTest(native=native, fp4=fp4, forced_torch=forced_torch):
                admit = load(
                    "srt/layers/attention/deepseek_v4_backend.py",
                    "_use_dense_fp4_prefill_indexer",
                    envs=SimpleNamespace(
                        SGLANG_DSV41_HCU_INT8_INDEXER=flag(native),
                        SGLANG_DSV41_TORCH_PREFILL_INDEXER=flag(forced_torch),
                    ),
                    _has_dense_fp4_indexer=lambda: fp4,
                )
                self.assertEqual(admit(batch), expected)


class TestQueryOperandReuse(unittest.TestCase):
    def setUp(self):
        self.operand_type = load(
            "srt/layers/fused_rms_quant.py", "Int8PerTokenInput", msgspec=msgspec
        )
        self.int8_method = type("W8A8Int8LinearMethod", (), {})
        self.compressed_method = type("CompressedTensorsW8A8Int8", (), {})
        methods = ModuleType("sglang.srt.layers.quantization.w8a8_int8")
        methods.W8A8Int8LinearMethod = self.int8_method
        compressed = ModuleType(
            "sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8"
        )
        compressed.CompressedTensorsW8A8Int8 = self.compressed_method
        modules = patch.dict(
            sys.modules, {methods.__name__: methods, compressed.__name__: compressed}
        )
        modules.start()
        self.addCleanup(modules.stop)
        self.opt_in = Mock(return_value=True)
        self.reuse = load(
            "srt/models/deepseek_common/amd/deepseek_v4_hip.py",
            "indexer_q_operand",
            Int8PerTokenInput=self.operand_type,
            _is_hcu=True,
            _indexer_q_reuse=True,
            opt_into_int8_operand=self.opt_in,
        )
        self.layer = SimpleNamespace(
            wq_b=SimpleNamespace(quant_method=self.int8_method()),
            indexer=SimpleNamespace(
                wq_b=SimpleNamespace(quant_method=self.int8_method())
            ),
        )
        self.x = torch.ones(2, 4, dtype=torch.bfloat16)
        self.q = torch.ones(2, 4, dtype=torch.int8)
        self.scale = torch.ones(2, 1, dtype=torch.float32)

    def batch(self, mode):
        return SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_decode=lambda: mode == "decode",
                is_target_verify=lambda: mode == "verify",
            )
        )

    def test_decode_and_verify_reuse_only_the_current_producer(self):
        for mode in ("decode", "verify"):
            operand = self.operand_type(self.x, self.q, self.scale)
            self.assertIs(
                self.reuse(self.layer, self.x, operand, self.batch(mode)), operand
            )
            previous = self.operand_type(self.x.clone(), self.q, self.scale)
            self.assertIs(
                self.reuse(self.layer, self.x, previous, self.batch(mode)), self.x
            )

    def test_prefill_and_incompatible_quantization_keep_bf16(self):
        operand = self.operand_type(self.x, self.q, self.scale)
        self.assertIs(
            self.reuse(self.layer, self.x, operand, self.batch("extend")), self.x
        )
        self.layer.indexer.wq_b.quant_method = SimpleNamespace(
            supports_prequantized_input=True
        )
        self.assertIs(
            self.reuse(self.layer, self.x, operand, self.batch("decode")), self.x
        )
        self.opt_in.assert_not_called()

    def test_invalid_payload_or_scale_falls_back(self):
        for q, scale in (
            (self.q.float(), self.scale),
            (self.q, self.scale.bfloat16()),
            (self.q, self.scale[:, 0]),
            (self.q[:, :2], self.scale),
            (torch.ones(4, 2, dtype=torch.int8).t(), self.scale),
        ):
            operand = self.operand_type(self.x, q, scale)
            self.assertIs(
                self.reuse(self.layer, self.x, operand, self.batch("decode")), self.x
            )


class TestRoPEHeadroom(unittest.TestCase):
    def run_rope(self, algorithm, width):
        path = ROOT / "srt/models/deepseek_v4.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cls = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "MqaAttentionBase"
        )
        init = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "__init__"
        )
        start = next(
            i
            for i, n in enumerate(init.body)
            if isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "rope_cache_len" for t in n.targets
            )
        )
        end = next(
            i
            for i in range(start, len(init.body))
            if isinstance(init.body[i], ast.Expr)
            and isinstance(init.body[i].value, ast.Call)
            and isinstance(init.body[i].value.func, ast.Attribute)
            and init.body[i].value.func.attr == "register_buffer"
        )
        layer = SimpleNamespace(
            qk_rope_head_dim=64, rope_base=160000, register_buffer=Mock()
        )
        config = SimpleNamespace(max_position_embeddings=128)
        precompute = Mock(side_effect=lambda **kwargs: torch.arange(kwargs["seqlen"]))
        scope = dict(
            self=layer,
            config=config,
            original_seq_len=65536,
            scaling=dict(factor=16.0, beta_fast=32, beta_slow=1),
            get_spec=lambda: SimpleNamespace(speculative_algorithm=algorithm),
            max_speculative_num_draft_tokens=lambda: width,
            precompute_freqs_cis=precompute,
        )
        exec(
            compile(
                ast.Module(body=init.body[start : end + 1], type_ignores=[]),
                str(path),
                "exec",
            ),
            scope,
        )
        self.assertEqual(config.max_position_embeddings, 128)
        self.assertEqual(layer.rope_kwargs, precompute.call_args.kwargs)
        self.assertEqual(layer.rope_kwargs["original_seq_len"], 65536)
        self.assertEqual(layer.rope_kwargs["base"], 160000)
        return layer

    def test_main_shared_rope_kwargs_include_two_draft_blocks(self):
        layer = self.run_rope("DSPARK", 6)
        self.assertEqual(layer.rope_kwargs["seqlen"], 140)
        self.assertEqual(layer.register_buffer.call_args.args[1].numel(), 140)

    def test_other_algorithms_keep_existing_context_length(self):
        for algorithm in (None, "EAGLE"):
            self.assertEqual(self.run_rope(algorithm, None).rope_kwargs["seqlen"], 128)

    def test_dspark_rejects_unresolved_or_invalid_draft_width(self):
        for width in (None, 0, -1):
            with (
                self.subTest(width=width),
                self.assertRaisesRegex(ValueError, "draft width"),
            ):
                self.run_rope("DSPARK", width)


class TestReplicatedIndexerTransfer(unittest.TestCase):
    def test_only_cp_owner_sends_replicated_indexer_keys(self):
        owns = load(
            "srt/disaggregation/mooncake/conn.py",
            "_owns_v4_replicated_indexer_transfer",
            DisaggregationMode=SimpleNamespace(PREFILL="prefill"),
        )
        manager = SimpleNamespace(
            cp_cache_layer_split=True,
            disaggregation_mode="prefill",
            attn_cp_size=8,
            attn_cp_rank=1,
            attn_tp_size=1,
            pp_size=1,
        )
        for family in (
            "c1_indexer",
            "c2_indexer",
            "c1_indexer_scale",
            "c2_indexer_scale",
        ):
            self.assertFalse(owns(manager, (family, 0)))
        for family in ("c1", "c2", "swa", "state"):
            self.assertTrue(owns(manager, (family, 0)))
        for changes in (
            dict(attn_cp_rank=0),
            dict(attn_tp_size=2),
            dict(pp_size=2),
            dict(disaggregation_mode="decode"),
            dict(cp_cache_layer_split=False),
        ):
            with self.subTest(changes=changes):
                altered = SimpleNamespace(**(vars(manager) | changes))
                self.assertTrue(owns(altered, ("c1_indexer", 0)))


if __name__ == "__main__":
    unittest.main()
