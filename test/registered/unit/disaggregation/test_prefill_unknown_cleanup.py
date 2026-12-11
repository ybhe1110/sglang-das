"""CPU acceptance of unknown cleanup containment and replica-wide fatal exit.

Execute production cleanup/scheduler methods; only devices and collectives use
boundary doubles. Subprocess tests exercise the real parent fatal handler with
eight child workers. They do not constitute an accelerator/transport replay.
"""

import ast
import concurrent.futures
import importlib.util
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_external_kv_abort_drain as fixtures
import test_external_kv_cleanup_resources as resources

CustomTestCase = fixtures.CustomTestCase
ROOT = fixtures.ROOT
fixtures.register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def make_case():
    case = fixtures.TestAbortDrain()
    case.setUp()
    case.now = 0.0
    case.s._external_kv_cleanup_watchdog.clock = lambda: case.now
    case.req.external_kv_cleanup_steps = {}
    return case


class TestUnknownCleanup(CustomTestCase):
    def test_deadline_is_independent_finite_and_not_refreshed(self):
        for value in (0, -1, float("nan"), float("inf")):
            with self.subTest(timeout=value), self.assertRaises(ValueError):
                fixtures.CleanupWatchdog(value)
        case = make_case()
        case.req.external_kv_cleanup_started_at = -1000.0

        def partial(*args, **kwargs):
            resources.cleanup.run_cleanup_step(
                case.req,
                "kv.row",
                lambda: (_ for _ in ()).throw(RuntimeError("partial")),
            )

        case.env["release_kv_cache"].side_effect = partial
        self.assertFalse(case.finalize())
        guard = case.s._external_kv_cleanup_watchdog
        self.assertEqual(guard.records[id(case.req)].started_at, 0.0)
        case.now = 9.99
        self.assertFalse(case.finalize())
        case.s.sync_external_kv_cleanup_watchdog()
        self.assertTrue(case.s._prefill_release_pending)
        case.now = 10.0
        with self.assertRaisesRegex(fixtures.PrefillCleanupTimeoutError, "kv.row"):
            case.s.sync_external_kv_cleanup_watchdog()
        case.env["release_kv_cache"].assert_called_once()
        self.assertFalse(case.req.external_kv_cleanup_done)

    def test_retryable_step_and_pending_writer_do_not_start_unknown_deadline(self):
        case = make_case()
        attempts = []

        def retryable(*args, **kwargs):
            def action():
                attempts.append(1)
                if len(attempts) == 1:
                    raise resources.cleanup.RetryableCleanupError("before mutation")

            resources.cleanup.run_cleanup_step(case.req, "kv.row", action)

        case.env["release_kv_cache"].side_effect = retryable
        self.assertFalse(case.finalize())
        case.now = 1000
        case.s.sync_external_kv_cleanup_watchdog()
        self.assertFalse(case.s._external_kv_cleanup_watchdog.blocked)
        self.assertTrue(case.finalize())
        self.assertEqual(len(attempts), 2)
        case = make_case()
        case.req.external_kv_load_pending = True
        self.assertFalse(case.finalize())
        case.now = 1000
        case.s.sync_external_kv_cleanup_watchdog()
        self.assertFalse(case.s._external_kv_cleanup_watchdog.blocked)
        case.env["release_kv_cache"].assert_not_called()

    def test_partial_free_or_unlock_is_never_replayed(self):
        for stage in ("free", "unlock"):
            with self.subTest(stage=stage):
                case = make_case()
                resource = resources.TestResourceCleanup()
                resource.setUp()
                release = resource.setup_kv()
                # Reuse the real release dispatcher and cleanup journal. Device
                # page mutation and tree refcounts are observable boundaries.
                for key, value in vars(resource.req).items():
                    setattr(case.req, key, value)
                case.req.disagg_kv_sender = None
                case.s.tree_cache = resource.cache
                case.env["release_kv_cache"] = release
                returned = []
                refs = [1, 1]

                def free(indices):
                    returned.extend(indices[:1] if stage == "free" else indices)
                    if stage == "free":
                        raise RuntimeError("after first page free")

                def unlock(*args):
                    refs[0] -= 1
                    raise RuntimeError("after first component unlock")

                resource.token_allocator.free.side_effect = free
                if hasattr(resource.cache, "unlock"):
                    resource.cache.unlock.side_effect = unlock
                    unknown_step = "kv.row" if stage == "free" else "kv.unlock"
                else:
                    finished = resource.cache.cache_finished_req

                    def cache_finished(*args, **kwargs):
                        finished(*args, **kwargs)
                        unlock()

                    resource.cache.cache_finished_req = cache_finished
                    unknown_step = "kv.cache_finished"
                self.assertFalse(case.finalize())
                self.assertEqual(
                    case.req.external_kv_cleanup_steps[unknown_step][0], "unknown"
                )
                for now in (1.0, 9.99, 10.0):
                    case.now = now
                    self.assertFalse(case.finalize())
                with self.assertRaises(fixtures.PrefillCleanupTimeoutError):
                    case.s.sync_external_kv_cleanup_watchdog()
                self.assertEqual(returned, [10] if stage == "free" else [10, 11])
                self.assertEqual(refs, [1, 1] if stage == "free" else [0, 1])
                self.assertEqual(resource.cache.req_to_token_pool.free_slots, [])
                self.assertFalse(case.req.external_kv_cleanup_done)

    def test_rank7_unknown_freezes_all_eight_ranks_then_all_raise(self):
        cases = [make_case() for _ in range(8)]
        barrier = threading.Barrier(8, timeout=10)
        inputs = [None] * 8
        for rank, case in enumerate(cases):

            def reduce(values, *args, rank=rank, **kwargs):
                inputs[rank] = (tuple(kwargs["request_ids"]), values)
                barrier.wait()
                self.assertEqual(len({item[0] for item in inputs}), 1)
                result = [min(column) for column in zip(*(item[1] for item in inputs))]
                barrier.wait()
                return result

            case.env["all_reduce_min_flags"] = reduce
            methods = fixtures.load_methods(
                fixtures.PREFILL, ["process_disagg_prefill_inflight_queue"], case.env
            )
            case.s.process_disagg_prefill_inflight_queue = (
                methods.process_disagg_prefill_inflight_queue.__get__(case.s)
            )
            case.s.disagg_prefill_inflight_queue = []
            case.s.prefill_delayer = None
            case.s._get_new_batch_prefill_raw = Mock(return_value=(None, None))
            case.gate = fixtures.load_methods(
                fixtures.SCHED,
                ["get_new_batch_prefill"],
                {"NextBatchPlan": SimpleNamespace},
            ).get_new_batch_prefill
        failed = cases[7]

        def partial(*args, **kwargs):
            def action():
                raise RuntimeError("rank7 unknown")

            resources.cleanup.run_cleanup_step(failed.req, "kv.unlock", action)

        failed.env["release_kv_cache"].side_effect = partial
        self.assertFalse(failed.finalize())
        # Peers already completed their release; the failed RID remains live.
        for case in cases[:7]:
            self.assertTrue(case.finalize())
        for case in cases:
            case.s.disagg_prefill_inflight_queue = [case.req]
            case.s._poll_inflight_transfers = lambda: [fixtures.KVPoll.Failed]

        def tick(case):
            try:
                case.s.process_disagg_prefill_inflight_queue()
                case.gate(case.s, None)
                return None
            except fixtures.PrefillCleanupTimeoutError as exc:
                return exc

        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            for now in (0.0, 9.99):
                for case in cases:
                    case.now = now
                self.assertEqual(list(pool.map(tick, cases)), [None] * 8)
                for case in cases:
                    self.assertTrue(case.s._prefill_release_pending)
                    case.s._get_new_batch_prefill_raw.assert_not_called()
            # Empty queues and an already-sent response cannot clear the latch.
            for case in cases:
                case.s.disagg_prefill_inflight_queue.clear()
                case.req.external_kv_response_sent = True
            self.assertEqual(list(pool.map(tick, cases)), [None] * 8)
            for case in cases:
                self.assertTrue(case.s._prefill_release_pending)
                case.now = 10.0
            errors = list(pool.map(tick, cases))
        self.assertTrue(
            all(isinstance(e, fixtures.PrefillCleanupTimeoutError) for e in errors)
        )
        for case in cases:
            case.env["release_kv_cache"].assert_called_once()
            self.assertTrue(case.s._prefill_release_pending)
            case.s._get_new_batch_prefill_raw.assert_not_called()
        self.assertFalse(failed.req.external_kv_cleanup_done)

    def test_control_collective_error_escapes_abort_retry(self):
        case = make_case()
        case.env["all_reduce_min_flags"] = Mock(
            side_effect=RuntimeError("collective timeout")
        )
        with self.assertRaisesRegex(RuntimeError, "collective timeout"):
            case.s.sync_external_kv_cleanup_watchdog()

    def test_paused_normal_and_overlap_loops_still_enforce_deadline(self):
        for name in (
            "event_loop_normal_disagg_prefill",
            "event_loop_overlap_disagg_prefill",
        ):
            with self.subTest(loop=name):
                case = make_case()
                case.req.external_kv_cleanup_steps["kv.unlock"] = ("unknown", None)
                case.s._record_external_kv_unknown(case.req, RuntimeError("partial"))
                case.s._engine_paused = True
                case.s.gracefully_exit = False
                case.s._process_deferred_reqs = lambda: None
                case.s._record_scheduler_state_for_paused_engine = lambda: None
                case.s.enable_continuous_input_polling = False
                case.s._is_continuous_input_polling_enabled = lambda: False
                case.s._yield_gil_if_needed = lambda: None
                case.s._admit_prefill_bootstrapped_reqs = Mock()
                case.s.get_next_disagg_prefill_batch_to_run = Mock()

                def receive(**kwargs):
                    self.assertTrue(case.s._prefill_release_pending)
                    case.now = 10.0
                    return []

                case.s.ingest_requests = receive
                case.s.request_receiver = SimpleNamespace(recv_requests=receive)
                case.s.process_input_requests = lambda reqs: None
                cls = fixtures.load_methods(
                    fixtures.PREFILL,
                    [name],
                    {
                        "deque": deque,
                        "torch": SimpleNamespace(
                            empty=lambda *args, **kwargs: None, int32=None
                        ),
                    },
                )
                with self.assertRaises(fixtures.PrefillCleanupTimeoutError):
                    getattr(cls, name)(case.s)
                case.s.get_next_disagg_prefill_batch_to_run.assert_not_called()
                case.env["release_kv_cache"].assert_not_called()

    def test_scheduler_notifies_parent_before_fatal_logging(self):
        # Execute the real scheduler try/except/finally, with initialization and
        # IPC at the boundary. This catches accidental swallowing/reordering.
        tree = ast.parse(fixtures.SCHED.read_text(encoding="utf-8"))
        block = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Try)
            and any(
                isinstance(handler.type, ast.Name)
                and handler.type.id == "PrefillCleanupTimeoutError"
                for handler in node.handlers
            )
        )
        events = []
        case = make_case()
        case.req.external_kv_cleanup_steps["kv.row"] = ("unknown", None)
        case.s._record_external_kv_unknown(case.req, RuntimeError("partial"))
        case.now = 10.0
        scheduler = SimpleNamespace(
            get_init_info=lambda: {},
            run_event_loop=case.s.sync_external_kv_cleanup_watchdog,
            rust_server=None,
            metrics_reporter=SimpleNamespace(_shutdown_fpm=lambda: None),
            async_d2h_worker=None,
            gracefully_exit=False,
            shutdown_disaggregation_resources=lambda: events.append(
                "transport shutdown"
            ),
        )
        env = {
            name: None
            for name in (
                "server_args",
                "port_args",
                "gpu_id",
                "tp_rank",
                "moe_ep_rank",
                "pp_rank",
                "attn_cp_rank",
                "moe_dp_rank",
                "dp_rank",
            )
        }
        env.update(
            routing_startup=None,
            Scheduler=lambda *args: scheduler,
            pipe_writer=Mock(),
            PrefillCleanupTimeoutError=fixtures.PrefillCleanupTimeoutError,
            signal=SimpleNamespace(SIGQUIT="SIGQUIT"),
            parent_process=SimpleNamespace(
                send_signal=lambda value: events.append(value)
            ),
            logger=SimpleNamespace(error=lambda *args: events.append("log")),
            get_exception_traceback=lambda: "unknown expired",
        )
        # Startup coordination is a boundary of this fatal-handler test. Keep
        # the production try/except/finally intact without opening listeners or
        # depending on a process-global serving configuration.
        startup = SimpleNamespace(
            initialized=lambda: None,
            close=lambda: events.append("routing shutdown"),
        )
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.rust_server.startup": SimpleNamespace(
                    prepare_rank=lambda _: startup
                )
            },
        ):
            exec(
                compile(
                    ast.Module(body=[block], type_ignores=[]),
                    str(fixtures.SCHED),
                    "exec",
                ),
                env,
            )
        self.assertEqual(
            events, ["SIGQUIT", "log", "routing shutdown", "transport shutdown"]
        )
        case.env["release_kv_cache"].assert_not_called()


def run_fatal_parent(pid_file, mode):
    """Run in an isolated process; never signal the test runner's parent."""
    import psutil

    legacy = ROOT / "python/sglang/srt/utils/bounded_fatal_shutdown.py"
    path = (
        legacy
        if legacy.exists()
        else ROOT / "python/sglang/srt/utils/cudacore_pyspy_dump_utils.py"
    )
    spec = importlib.util.spec_from_file_location("fatal_under_test", path)
    fatal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fatal)
    fatal.CRASH_DIAGNOSTICS_SECONDS = 0.1
    fatal.FATAL_EXIT_SECONDS = 0.8
    children = [
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        for _ in range(8)
    ]
    Path(pid_file).write_text(
        json.dumps([child.pid for child in children]), encoding="utf-8"
    )
    env = dict(
        os=os,
        sys=sys,
        signal=signal,
        time=time,
        psutil=psutil,
        logger=logging.getLogger("fatal-test"),
    )
    resources.load_functions(
        ROOT / "python/sglang/srt/utils/common.py",
        ["kill_process_tree", "_wait_for_reap_or_raise", "_still_holding_resources"],
        env,
    )
    hang = lambda *args, **kwargs: time.sleep(60)
    env.update(
        run_fatal_exit=fatal.run_fatal_exit,
        CHILD_CLEANUP_SECONDS=0.3,
        ServerStatus=SimpleNamespace(UnHealthy="unhealthy"),
    )
    manager = SimpleNamespace(
        _fatal_exit_started=False,
        _subprocess_watchdog=None,
        dump_requests_before_crash=hang,
    )
    tokenizer = ROOT / "python/sglang/srt/managers/tokenizer_manager.py"
    if not legacy.exists():
        env["FatalExitBudget"] = fatal.FatalExitBudget
        cls = fixtures.load_methods(tokenizer, ["_fatal_shutdown"], env)
        manager._fatal_shutdown = cls._fatal_shutdown.__get__(manager)
    if mode == "blocked_cleanup":
        env["kill_process_tree"] = hang
    handler = fixtures.load_methods(tokenizer, ["running_phase_sigquit_handler"], env)
    instance = handler()
    instance.tokenizer_manager = manager
    if mode == "signal":
        signal.signal(signal.SIGQUIT, instance.running_phase_sigquit_handler)
        os.kill(os.getpid(), signal.SIGQUIT)
    else:
        instance.running_phase_sigquit_handler()
    raise AssertionError("fatal handler returned")


class TestReplicaExit(CustomTestCase):
    def check_exit(self, mode):
        import psutil

        with tempfile.TemporaryDirectory() as directory:
            pid_file = Path(directory) / "children.json"
            proc = subprocess.Popen(
                [sys.executable, __file__, "fatal-parent", str(pid_file), mode],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                stdout, stderr = proc.communicate(timeout=15)
                self.assertNotEqual(proc.returncode, 0, (stdout, stderr))
                self.assertTrue(pid_file.exists(), (stdout, stderr))
                pids = json.loads(pid_file.read_text(encoding="utf-8"))
                self.assertEqual(len(pids), 8)
                alive = []
                for pid in pids:
                    try:
                        process = psutil.Process(pid)
                        if (
                            process.is_running()
                            and process.status() != psutil.STATUS_ZOMBIE
                        ):
                            alive.append(pid)
                    except psutil.NoSuchProcess:
                        pass
                self.assertEqual(alive, [], (stdout, stderr))
            finally:
                if proc.poll() is None:
                    for child in psutil.Process(proc.pid).children(recursive=True):
                        child.kill()
                    proc.kill()
                proc.communicate(timeout=5)
                if pid_file.exists():
                    for pid in json.loads(pid_file.read_text(encoding="utf-8")):
                        try:
                            psutil.Process(pid).kill()
                        except psutil.NoSuchProcess:
                            pass

    def test_blocked_diagnostics_still_kills_all_eight_workers(self):
        self.check_exit("direct")

    def test_blocked_child_cleanup_timer_still_kills_all_eight_workers(self):
        self.check_exit("blocked_cleanup")

    @unittest.skipUnless(
        hasattr(signal, "SIGQUIT"),
        "SIGQUIT requires POSIX; direct handler tested on Windows",
    )
    def test_sigquit_kills_all_eight_workers(self):
        self.check_exit("signal")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fatal-parent":
        run_fatal_parent(sys.argv[2], sys.argv[3])
    else:
        unittest.main()
