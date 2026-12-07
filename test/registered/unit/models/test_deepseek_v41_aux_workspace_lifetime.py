"""A target aux arena lease must extend through the draft KV consumer."""

import ast
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def load_method(file, class_name, method):
    import sglang

    path = Path(sglang.__file__).parent / "srt" / file
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = next(n for n in cls.body
                if isinstance(n, ast.FunctionDef) and n.name == method)
    scope = dict(ExitStack=ExitStack, contextmanager=contextmanager,
                 nullcontext=nullcontext, _is_hcu=True,
                 ScheduleBatch=object, GenerationBatchResult=object)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[method]


class TestDsparkAuxWorkspaceLifetime(CustomTestCase):
    def test_noninterleaved_cp_keeps_original_gather_api(self):
        import sglang

        path = Path(sglang.__file__).parent / "srt/models/deepseek_v4.py"
        model = next(n for n in ast.parse(path.read_text()).body
                     if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4Model")
        forward = next(n for n in model.body
                       if isinstance(n, ast.FunctionDef) and n.name == "_forward_impl")
        block = next(n for n in ast.walk(forward)
                     if isinstance(n, ast.If) and isinstance(n.test, ast.Name)
                     and n.test.id == "capture_dspark"
                     and any(isinstance(c, ast.ImportFrom)
                             and c.module.endswith("hcu_prefill_normal_graph")
                             for c in ast.walk(n)))
        raw = torch.ones(2, 15360, dtype=torch.bfloat16)
        result = torch.ones(16, 15360, dtype=torch.bfloat16)
        gather = Mock(return_value=result)
        scope = SimpleNamespace(enter_context=Mock(side_effect=AssertionError(
            "noninterleaved CP must not borrow an external destination")))
        values = dict(capture_dspark=True, pd_aux_hidden=raw, _is_hcu=True,
                      self=SimpleNamespace(_dspark_aux_workspace_scope=scope, cp_size=8),
                      is_dsa_prefill_cp_round_robin_split=lambda: False,
                      hcu_cp_tail=False, full_cp_metadata=SimpleNamespace(gather_index=None),
                      gather_output=gather, forward_batch=object(), stream=None)
        with patch.dict("sys.modules", {
            "sglang.srt.layers.moe.hcu_prefill_normal_graph": SimpleNamespace(
                reusable_cp_aux_workspace=Mock())
        }):
            exec(compile(ast.Module(body=[block], type_ignores=[]), str(path), "exec"), values)
        self.assertIs(values['pd_aux_hidden'], result)
        self.assertEqual(gather.call_args.kwargs, {})
        scope.enter_context.assert_not_called()

    def test_consumer_and_error_both_release_scope_after_last_use(self):
        borrow = load_method("models/deepseek_v4.py", "DeepseekV4ForCausalLM",
                             "borrow_dspark_aux_workspace")
        model = SimpleNamespace(model=SimpleNamespace())
        events = []

        @contextmanager
        def lease():
            events.append("acquire")
            try:
                yield
            finally:
                events.append("release")

        for fails in [False, True]:
            events.clear()
            try:
                with borrow(model):
                    model.model._dspark_aux_workspace_scope.enter_context(lease())
                    events.append("target_return")
                    self.assertEqual(events, ["acquire", "target_return"])
                    events.append("draft_kv_write")
                    if fails:
                        raise RuntimeError("consumer failed")
            except RuntimeError:
                self.assertTrue(fails)
            self.assertEqual(events,
                             ["acquire", "target_return", "draft_kv_write", "release"])
            self.assertIsNone(model.model._dspark_aux_workspace_scope)

    def test_worker_scopes_only_hcu_pd_moe_prefill(self):
        forward = load_method("speculative/dspark_components/dspark_worker_v2.py",
                              "DSparkWorkerV2", "_forward_prefill")
        for pd, moe, supports in [(True, True, True), (False, True, True),
                                   (True, False, True), (True, True, False)]:
            events = []

            @contextmanager
            def borrow():
                events.append("acquire")
                try:
                    yield
                finally:
                    events.append("release")

            def consume(*args):
                events.append("target_and_draft")
                return "done"

            model = SimpleNamespace(borrow_dspark_aux_workspace=borrow) if supports else SimpleNamespace()
            worker = SimpleNamespace(_is_pd_prefill=pd, _draft_is_moe=moe,
                target_worker=SimpleNamespace(model_runner=SimpleNamespace(model=model)),
                _forward_prefill_impl=consume)
            self.assertEqual(forward(worker, object(), None), "done")
            expected = (["acquire", "target_and_draft", "release"]
                        if pd and moe and supports else ["target_and_draft"])
            self.assertEqual(events, expected)


if __name__ == "__main__":
    unittest.main()
