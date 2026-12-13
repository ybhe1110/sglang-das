import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.entrypoints import engine
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDetokenizerSpawn(unittest.TestCase):
    def _launch(self, workers, *, hcu=True, method="spawn", custom=False, fail=False):
        target = Mock() if custom else engine.run_detokenizer_process
        ports = SimpleNamespace(detokenizer_ipc_name="ipc://router")
        main = SimpleNamespace(__file__="server.py", __spec__=object())
        original = (main.__file__, main.__spec__)
        starts = []

        def process(*, target, args, **kwargs):
            def start():
                starts.append((target, main.__file__, main.__spec__))
                if fail:
                    raise RuntimeError("spawn failed")

            return SimpleNamespace(start=start)

        with (
            patch.dict(sys.modules, {"__main__": main}),
            patch.object(engine, "mp") as mp,
            patch.object(engine, "tempfile"),
            patch.object(engine, "get_serving") as serving,
            patch.object(engine, "get_observability"),
            patch.object(engine, "get_platform") as platform,
        ):
            mp.get_start_method.return_value = method
            mp.Process.side_effect = process
            platform.return_value.is_hcu = hcu
            serving.return_value.detokenizer_worker_num = workers
            try:
                processes, names = engine.Engine._launch_detokenizer_subprocesses(
                    SimpleNamespace(), ports, target
                )
            finally:
                self.assertEqual((main.__file__, main.__spec__), original)
                self.assertEqual(ports.detokenizer_ipc_name, "ipc://router")

        expected = [target] * workers
        if workers > 1:
            expected.append(engine.run_multi_detokenizer_router_process)
        self.assertEqual([entry[0] for entry in starts], expected)
        self.assertEqual(len(processes), len(expected))
        return names, [(Path(path).name, spec) for _, path, spec in starts], original

    def test_builtin_hcu_workers_and_router(self):
        for workers, expected in [
            (1, ["detokenizer"]),
            (2, ["detokenizer_0", "detokenizer_1", "detokenizer_router"]),
        ]:
            with self.subTest(workers=workers):
                names, launches, _ = self._launch(workers)
                self.assertEqual(names, expected)
                self.assertEqual(
                    launches, [("cpu_tokenizer_bootstrap.py", None)] * len(expected)
                )

    def test_other_launches_keep_the_application_entrypoint(self):
        for opts in ({"custom": True}, {"hcu": False}, {"method": "forkserver"}):
            with self.subTest(**opts):
                _, launches, original = self._launch(2, **opts)
                self.assertEqual(launches, [original] * 3)

    def test_failed_spawn_restores_parent_and_router(self):
        with self.assertRaisesRegex(RuntimeError, "spawn failed"):
            self._launch(2, fail=True)


if __name__ == "__main__":
    unittest.main()
