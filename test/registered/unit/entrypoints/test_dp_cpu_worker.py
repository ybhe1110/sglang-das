import multiprocessing
import sys
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.entrypoints import engine
from sglang.srt.entrypoints.multiprocessing_spawn import (
    use_multiprocessing_spawn_bootstrap,
)
from sglang.srt.environ import envs
from sglang.srt.managers import data_parallel_controller as dp
from sglang.srt.rust_server import routing
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDPControllerSpawn(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.parallel = SimpleNamespace(
            num_dp_ranks=2,
            attn_dp_enabled=True,
            attn_dp_size=2,
            attn_cp_size=1,
            tp_size=2,
            pp_size=1,
            ep_size=2,
            moe_dp_size=1,
            ep_join_rank_offset=0,
            nnodes=1,
            node_rank=0,
        )
        self.moe = SimpleNamespace(
            elastic_ep_backend=None, is_ep_joiner=False, is_ep_scale_joiner=False
        )

    def _launch(self, *, custom=False, hcu=True, method="spawn"):
        main = SimpleNamespace(__file__="server.py", __spec__=object())
        original = (main.__file__, main.__spec__)
        target = Mock() if custom else engine.run_scheduler_process
        starts = []

        def process(**options):
            return SimpleNamespace(
                pid=len(starts) + 1,
                start=lambda: starts.append((main.__file__, main.__spec__, options)),
            )

        with (
            patch.dict(sys.modules, {"__main__": main}),
            patch.object(engine, "mp") as mp,
            patch.object(engine, "get_parallel", return_value=self.parallel),
            patch.object(engine, "get_exec") as execution,
            patch.object(engine, "get_device") as device,
            patch.object(engine, "get_platform") as platform,
            patch.object(engine, "TorchMemorySaverAdapter"),
            patch.object(engine, "numa_utils"),
            patch.object(engine, "maybe_reindex_device_id") as reindex,
        ):
            mp.Process.side_effect = process
            mp.Pipe.side_effect = lambda **kw: (Mock(), Mock())
            mp.get_start_method.return_value = method
            platform.return_value.is_hcu = hcu
            execution.return_value.moe = self.moe
            device.return_value = SimpleNamespace(base_gpu_id=3, gpu_id_step=2)
            reindex.side_effect = lambda gpu: nullcontext(0)
            self.init, _ = engine.Engine._launch_scheduler_processes(
                Mock(), Mock(), target
            )
        self.assertEqual((main.__file__, main.__spec__), original)
        for path, spec, worker in starts[:-1]:
            self.assertEqual((path, spec), original)
            self.assertIs(worker["target"], dp.run_scheduler_process_with_init_pipe)
            self.assertIs(worker["args"][0], target)
            self.assertEqual(worker["args"][2], 0)
        self.assertIs(starts[-1][2]["target"], dp.run_data_parallel_controller_process)
        return starts, target, original

    def test_isolate_only_the_prelaunched_controller(self):
        """Only the routing child should lose visibility of the HCU devices."""
        starts, _, _ = self._launch()
        self.assertEqual(len(starts), 3)
        path, spec, options = starts[-1]
        self.assertEqual(Path(path).name, "cpu_tokenizer_bootstrap.py")
        self.assertIsNone(spec)
        self.assertIsNone(options["kwargs"]["run_scheduler_process_func"])

    def test_rust_routing_timeout_still_reaps_controller_and_schedulers(self):
        """A failed AIgate startup must terminate all locally owned processes."""
        with (
            envs.SGLANG_RUST_SERVER.override(True),
            patch.object(engine, "get_serving") as serving,
            patch.object(
                routing, "read_config", return_value={"startup_timeout_s": 17}
            ),
            patch.object(
                engine, "_wait_for_scheduler_ready", side_effect=TimeoutError
            ) as wait,
            patch.object(engine, "kill_process_tree") as kill,
        ):
            serving.return_value.rust_routing_config = "decode.json"
            starts, _, _ = self._launch()
            self.assertIsNone(starts[-1][2]["kwargs"]["run_scheduler_process_func"])
            with self.assertRaises(TimeoutError):
                self.init.wait_for_ready()
            self.assertEqual(wait.call_args.kwargs["timeout_s"], 17)
            self.assertCountEqual(self.init.all_child_pids, [1, 2, 3])
            self.assertCountEqual([c.args[0] for c in kill.call_args_list], [1, 2, 3])

    def test_other_controllers_keep_scheduler_and_entrypoint(self):
        for opts in ({"custom": True}, {"hcu": False}, {"method": "forkserver"}):
            with self.subTest(**opts):
                starts, target, original = self._launch(**opts)
                self.assertEqual(starts[-1][:2], original)
                self.assertIs(
                    starts[-1][2]["kwargs"]["run_scheduler_process_func"], target
                )
        self.parallel.attn_dp_enabled = False
        starts, target, original = self._launch()
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0][:2], original)
        self.assertIs(starts[0][2]["kwargs"]["run_scheduler_process_func"], target)

    def test_failed_cpu_spawn_restores_application_entrypoint(self):
        """A failed controller launch must not change the next GPU child's entrypoint."""
        main = SimpleNamespace(__file__="server.py", __spec__=object())
        original = (main.__file__, main.__spec__)
        with patch.dict(sys.modules, {"__main__": main}):
            with self.assertRaisesRegex(RuntimeError, "spawn failed"):
                with use_multiprocessing_spawn_bootstrap(cpu_only=True):
                    raise RuntimeError("spawn failed")
            self.assertEqual((main.__file__, main.__spec__), original)
            with use_multiprocessing_spawn_bootstrap():
                self.assertEqual(Path(main.__file__).name, "multiprocessing_spawn.py")
            self.assertEqual((main.__file__, main.__spec__), original)

    def test_controller_import_does_not_pull_in_scheduler(self):
        """Exercise spawn itself, before the first SGLang import in the child."""
        check = """
import os, sys
assert os.environ["SGLANG_CPU_TOKENIZER_WORKER"] == "1"
assert os.environ["HIP_VISIBLE_DEVICES"] == "-1"
assert os.environ["ROCR_VISIBLE_DEVICES"] == ""
assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
assert os.environ["TVM_FFI_DISABLE_TORCH_C_DLPACK"] == "1"
from sglang.srt.managers.data_parallel_controller import run_data_parallel_controller_process
from sglang.srt.platforms import current_platform
from sglang.srt.utils import common
import torch
from unittest.mock import patch
assert "sglang.srt.managers.scheduler" not in sys.modules
assert current_platform.device_name == "cpu"
with patch.object(torch.version, "hip", "6.0"), patch.object(
    torch.cuda, "get_device_properties", side_effect=AssertionError("unexpected GPU probe")
) as probe:
    common.is_hip.cache_clear()
    common.is_hcu.cache_clear()
    common.is_gfx938_supported.cache_clear()
    assert not common.is_hip() and not common.is_cuda()
    assert not common.is_hcu() and not common.is_gfx938_supported()
    probe.assert_not_called()
assert not torch.cuda.is_initialized()
"""
        child = multiprocessing.get_context("spawn").Process(target=exec, args=(check,))
        with use_multiprocessing_spawn_bootstrap(cpu_only=True):
            child.start()
        try:
            child.join(timeout=90)
            self.assertEqual(child.exitcode, 0)
        finally:
            if child.is_alive():
                child.kill()
                child.join(timeout=5)
            child.close()

    def test_controller_handoff_preserves_launcher_device_and_ranks(self):
        controller = dp.DataParallelController.__new__(dp.DataParallelController)
        controller.attn_replica_size = 1
        controller.local_kv_event_sources = []
        controller.env_lock = threading.Lock()
        pipes = [Mock(), Mock()]
        controller.prelaunched_schedulers = {
            (0, i): (i + 1, p) for i, p in enumerate(pipes)
        }
        for pipe in pipes:
            pipe.recv.return_value = {
                "max_total_num_tokens": 64,
                "max_req_input_len": 32,
            }
        server = Mock()
        ports = [Mock(), Mock()]
        with (
            patch.object(dp, "get_parallel", return_value=self.parallel),
            patch.object(dp, "get_exec") as execution,
            patch.object(dp.PortArgs, "init_new", side_effect=ports),
            patch.object(dp, "maybe_reindex_device_id") as reindex,
            patch.object(dp.TorchMemorySaverAdapter, "create") as create,
            patch.object(dp, "kill_itself_when_parent_died"),
        ):
            execution.return_value.moe = self.moe
            controller.launch_tensor_parallel_group(server, Mock(), 0, None)
            reindex.assert_not_called()
            create.assert_not_called()
            for i, pipe in enumerate(pipes):
                pipe.recv.return_value = pipe.send.call_args.args[0]
                worker = Mock()
                gpu_id = (0, 5)[i]
                dp.run_scheduler_process_with_init_pipe(worker, pipe, gpu_id)
                worker.assert_called_once_with(
                    server, ports[i], gpu_id, i, 0, i, pipe, i, i, i
                )
                pipe.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
