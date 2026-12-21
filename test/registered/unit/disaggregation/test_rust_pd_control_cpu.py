"""PD recovery and independent-rank controls, without a GPU or RDMA backend.

Use the existing source-method harness to avoid importing model backends. The
HTTP transport and Gloo collectives are real. Abort tests intercept the
outgoing frames and KV releases without starting a server.
"""

import ast
import datetime
import importlib.util
import json
import logging
import multiprocessing
import re
import tempfile
import threading
import traceback
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import requests
from test_pd_failure_protocol_cpu import (
    ROOT,
    CustomTestCase,
    load_methods,
    register_cpu_ci,
)

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

COMMON = ROOT / "python/sglang/srt/disaggregation/common/conn.py"
MANAGERS = ROOT / "python/sglang/srt/managers"


class TestRustOutputChannels(CustomTestCase):
    def test_rust_never_opens_python_output_sockets(self):
        """Even a deferred send must not enqueue on an unconsumed PUSH socket."""
        channels = load_methods(
            MANAGERS / "scheduler_components/ipc_channels.py",
            ["create"],
            dict(
                zmq=Mock(),
                get_zmq_socket=lambda ctx, kind, address, bind: address,
                SenderWrapper=lambda socket: SimpleNamespace(socket=socket),
            ),
        )
        ports = SimpleNamespace(
            scheduler_input_ipc_name="ingress",
            rpc_ipc_name="rpc",
            tokenizer_ipc_name="tokenizer",
            detokenizer_ipc_name="detokenizer",
        )
        for rust in (True, False):
            for skip in (True, False):
                ipc = channels.create(
                    SimpleNamespace,
                    port_args=ports,
                    is_rank_zero=True,
                    rust_server_mode=rust,
                    skip_tokenizer_init=skip,
                    metrics_enabled=False,
                    enable_scripted_runtime=False,
                )
                expected = "tokenizer" if skip else "detokenizer"
                self.assertEqual(
                    ipc.send_to_tokenizer.socket, None if rust else "tokenizer"
                )
                self.assertEqual(
                    ipc.send_to_detokenizer.socket, None if rust else expected
                )


class TestDecodeAbort(CustomTestCase):
    """An unconsumed tokenizer PUSH used to stall the DP leader before KV release."""

    def setUp(self):
        self.released = []
        self.frames = []
        self.python_outputs = []
        self.req = SimpleNamespace(
            rid="cancel-me",
            kv=SimpleNamespace(holds_mamba=False),
            finished_reason=None,
            origin_input_ids=[1, 2, 3],
            cached_tokens=2,
            reasoning_tokens=0,
        )
        mode = SimpleNamespace(DECODE="decode", PREFILL="prefill")
        scheduler = load_methods(
            MANAGERS / "scheduler.py",
            ["abort_request", "_send_abort_output"],
            dict(
                DisaggregationMode=mode,
                is_hcu=lambda: True,
                get_disagg=lambda: SimpleNamespace(
                    disaggregation_decode_host_receive_threshold=1
                ),
                FINISH_ABORT=SimpleNamespace,
                _make_abort_req=lambda req, **kw: SimpleNamespace(rid=req.rid, **kw),
                release_kv_cache=lambda req, cache, checkpoint: self.released.append(
                    (req.rid, checkpoint)
                ),
                logger=logging.getLogger(__name__),
            ),
        )()
        scheduler.chunked_req = scheduler.mm_receiver = scheduler.dllm_config = None
        scheduler.disaggregation_mode = mode.DECODE
        scheduler.waiting_queue = [self.req, SimpleNamespace(rid="unrelated")]
        scheduler.tree_cache = None
        scheduler.enable_hisparse = False
        scheduler.grammar_manager = Mock()
        scheduler.beam_coordinator = Mock()
        scheduler._release_aborted_request = Mock()
        scheduler.disagg_decode_prealloc_queue = Mock(retracted_queue=[])
        scheduler.disagg_decode_transfer_queue = Mock()
        scheduler.collect_inflight_reqs = lambda: []
        scheduler.ipc_channels = SimpleNamespace(
            send_to_tokenizer=SimpleNamespace(
                send_output=lambda output, req: self.python_outputs.append(output)
            )
        )
        scheduler.rust_server = load_methods(
            MANAGERS.parent / "rust_server/server.py",
            ["push_abort"],
            dict(msgspec=msgspec),
        )()

        def push(header, data):
            self.frames.append((msgspec.msgpack.decode(header), data))
            return True

        scheduler.rust_server.server = SimpleNamespace(push_decode_result_batch=push)
        self.scheduler = scheduler

    def abort(self, reason=None):
        self.scheduler.abort_request(
            SimpleNamespace(rid=self.req.rid, abort_all=False, finished_reason=reason)
        )
        self.assertEqual(self.released, [(self.req.rid, True)])
        self.assertEqual([r.rid for r in self.scheduler.waiting_queue], ["unrelated"])

    def test_rust_client_cancel_releases_once_without_reply(self):
        self.abort()
        self.abort()
        self.assertEqual(self.python_outputs, [])
        self.assertEqual(self.frames, [])

    def test_waiting_timeout_returns_terminal_status_to_rust(self):
        reason = {"type": "abort", "status_code": 503, "message": "waiting timeout"}
        self.abort(reason)
        self.assertEqual(self.python_outputs, [])
        self.assertEqual(
            self.frames, [([[self.req.rid], [reason], [3], [0], [2], [0]], [b""])]
        )

    def test_python_cancel_still_cleans_up_tokenizer_state(self):
        self.scheduler.rust_server = None
        self.abort()
        self.assertEqual([out.rid for out in self.python_outputs], [self.req.rid])


class TestDecodePoolDiagnostics(CustomTestCase):
    def test_decode_without_prefill_queue_reports_full_and_swa_balances(self):
        """A pool imbalance triggered len(None) and lost both diagnostic lines."""
        make_checker = load_methods(
            MANAGERS / "scheduler.py",
            ["init_invariant_checker"],
            dict(SchedulerInvariantChecker=SimpleNamespace),
        )
        scheduler = Mock(
            disagg_prefill_inflight_queue=None,
            max_total_num_tokens=128,
            kv_shard_widening=1,
            is_hybrid_swa=True,
            is_hybrid_ssm=False,
        )
        make_checker.init_invariant_checker(scheduler)
        checker = scheduler.invariant_checker
        methods = load_methods(
            MANAGERS / "scheduler_components/invariant_checker.py",
            ["_check_all_pools", "_pool_owner_diagnostics"],
            dict(logger=logging.getLogger(__name__)),
        )
        checker._pool_owner_diagnostics = methods._pool_owner_diagnostics.__get__(
            checker
        )
        checker._check_full_pool = lambda ps, uncached: (True, "full mismatch")
        checker._check_swa_pool = lambda ps: (True, "swa mismatch")
        checker.tree_cache.linker = None
        leak, messages = methods._check_all_pools(checker, None)
        self.assertTrue(leak)
        self.assertEqual(messages[:2], ["full mismatch", "swa mismatch"])
        self.assertIn("inflight_reqs=0", messages[2])
        scheduler.disagg_prefill_inflight_queue = [object()]
        self.assertEqual(checker.get_inflight_req_count(), 1)

    def test_failed_diagnostics_do_not_disable_the_watchdog(self):
        """A broken pool or stack dump must not suppress hard timeout handling."""
        for soft in (True, False):
            events = []

            def fail_dump():
                events.append("pool")
                raise TypeError("missing queue")

            def fail_pyspy():
                events.append("stack")
                raise RuntimeError("py-spy failed")

            watchdog = load_methods(
                MANAGERS.parent / "utils/watchdog.py",
                ["_watchdog_once"],
                dict(
                    time=SimpleNamespace(
                        perf_counter=iter([0, 2]).__next__, sleep=lambda _: None
                    ),
                    signal=SimpleNamespace(SIGQUIT="quit"),
                    pyspy_dump_schedulers=fail_pyspy,
                    logger=Mock(),
                ),
            )()
            watchdog.debug_name = "Scheduler"
            watchdog.watchdog_timeout = 1
            watchdog.soft = soft
            watchdog.is_active = lambda: True
            watchdog.get_counter = lambda: 0
            watchdog.dump_info = fail_dump
            watchdog.parent_process = SimpleNamespace(send_signal=events.append)
            watchdog._watchdog_once()
            self.assertEqual(events, ["pool", "stack"] + ([] if soft else ["quit"]))


class TestOriginalPrefillIdentity(CustomTestCase):
    def test_explicit_prefill_rank_overrides_room_modulo(self):
        """EPP selects P before Frontend generates room; rank must remain fixed."""
        manager_type = load_methods(
            ROOT / "python/sglang/srt/disaggregation/decode.py",
            ["_resolve_prefill_dp_rank"],
            {"_bootstrap_addr": lambda req: "p:30003"},
        )
        manager = manager_type()
        manager.kv_manager = SimpleNamespace(
            prefill_info_table={
                "p:30003": SimpleNamespace(dp_size=8, follow_bootstrap_room=True)
            }
        )
        req = SimpleNamespace(disagg_prefill_dp_rank=3, bootstrap_room=8)
        self.assertNotEqual(req.bootstrap_room % 8, req.disagg_prefill_dp_rank)
        self.assertEqual(manager._resolve_prefill_dp_rank(req), 3)

    def test_recompute_keeps_original_identity_and_rejects_restarted_prefill(self):
        """A successful retract must reuse P's UUID; a reused port cannot revive it."""
        received = []
        active = ["p-original"]

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.headers.get("X-SGLang-Instance-ID"), body))
                self.send_response(200 if received[-1][0] == active[0] else 409)
                self.end_headers()

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        session = requests.Session()
        session.trust_env = False
        manager_type = load_methods(
            COMMON,
            ["_run_prefill_recompute", "_fail_prefill_recompute"],
            {"logger": logging.getLogger(__name__)},
        )
        manager = manager_type()
        manager._get_prefill_recompute_session = lambda: session
        manager.waiting_timeout = 2
        manager.defer_decode_allocation = False
        failures = {}
        manager.record_failure = lambda room, reason: failures.update({room: reason})
        receiver = SimpleNamespace(
            _lifecycle_lock=threading.Lock(), bootstrap_room=7, aborted=False
        )
        receiver.abort = lambda: setattr(receiver, "aborted", True)
        req_type = load_methods(
            MANAGERS / "schedule_batch.py", ["build_rebootstrap_payload"], {}
        )
        req = req_type()
        req.origin_input_ids, req.output_ids, req.rid = [1, 2], [3], "retract-rid"
        req.bootstrap_host, req.bootstrap_port, req.bootstrap_room = (
            "127.0.0.1",
            server.server_port,
            7,
        )
        req.bootstrap_pair_key, req.disagg_prefill_dp_rank = "retract-pair", 3
        req.disagg_prefill_instance_id = "p-original"
        req.priority = req.extra_key = req.cache_salt = req.routing_key = None
        req.sampling_params = SimpleNamespace(
            **{
                k: 1
                for k in (
                    "temperature",
                    "top_p",
                    "top_k",
                    "min_p",
                    "frequency_penalty",
                    "presence_penalty",
                    "repetition_penalty",
                    "ignore_eos",
                    "skip_special_tokens",
                    "spaces_between_special_tokens",
                    "no_stop_trim",
                )
            }
        )
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            manager._run_prefill_recompute(
                receiver, url, req.build_rebootstrap_payload()
            )
            self.assertFalse(receiver.aborted)
            self.assertEqual(failures, {})
            self.assertEqual(received[0][0], "p-original")
            self.assertEqual(received[0][1]["routed_dp_rank"], 3)
            active[0] = "p-replacement"
            manager._run_prefill_recompute(
                receiver, url, req.build_rebootstrap_payload()
            )
            self.assertTrue(receiver.aborted)
            self.assertIn("status=409", failures[7])
            self.assertEqual(received[1][0], "p-original")
            # Legacy deployments have no instance contract and remain usable.
            active[0] = req.disagg_prefill_instance_id = None
            receiver.aborted = False
            failures.clear()
            manager._run_prefill_recompute(
                receiver, url, req.build_rebootstrap_payload()
            )
            self.assertFalse(receiver.aborted)
            self.assertEqual(failures, {})
            self.assertIsNone(received[2][0])
            self.assertIsNone(received[2][1]["disagg_prefill_instance_id"])
            self.assertEqual(received[2][1]["rid"], "retract-rid")
            self.assertEqual(received[2][1]["routed_dp_rank"], 3)
            self.assertEqual(received[2][1]["disagg_prefill_dp_rank"], 3)
            self.assertEqual(received[2][1]["bootstrap_room"], 7)
            self.assertEqual(received[2][1]["bootstrap_pair_key"], "retract-pair")
        finally:
            session.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_positional_rust_header_tracks_python_fields_through_identity(self):
        """Missing even a nil filler shifts cache_salt, kv_hints and the P UUID."""
        tree = ast.parse((MANAGERS / "io_struct.py").read_text(encoding="utf-8"))
        cls = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "TokenizedGenerateReqInput"
        )
        python_fields = [n.target.id for n in cls.body if isinstance(n, ast.AnnAssign)]
        rust = (ROOT / "rust/sglang-server/src/message/io_struct.rs").read_text(
            encoding="utf-8"
        )
        block = rust.split("pub(super) TokenizedGenerateReqInput<'a> {", 1)[1].split(
            "\n    }", 1
        )[0]
        rust_fields = re.findall(r"^        ([a-z_]+):", block, re.MULTILINE)
        self.assertEqual(rust_fields, python_fields)


def _weight_worker(rank, width, rendezvous, stop, output):
    import torch
    import torch.distributed as dist

    try:
        dist.init_process_group(
            "gloo",
            init_method="file://" + rendezvous,
            rank=rank,
            world_size=2 * width,
            timeout=datetime.timedelta(seconds=4),
        )
        singleton = [dist.new_group([i]) for i in range(2 * width)][rank]
        groups = [
            dist.new_group(list(range(start, start + width))) for start in (0, width)
        ]
        own_group = groups[rank // width]
        parallel = SimpleNamespace(
            attn_dp_enabled=True,
            attn_cp_group=SimpleNamespace(cpu_group=own_group),
            attn_tp_group=SimpleNamespace(cpu_group=singleton),
        )
        spec = importlib.util.spec_from_file_location(
            "weight_check_gather",
            MANAGERS / "scheduler_components/weight_check_gather.py",
        )
        gather = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gather)
        # Extraction executes the production check_weights method, including
        # its Rust-vs-Python group selection. Model hashing is the boundary.
        manager_type = load_methods(
            MANAGERS / "scheduler_components/weight_updater.py",
            ["check_weights"],
            {
                "torch": torch,
                "get_parallel": lambda: parallel,
                "envs": SimpleNamespace(
                    SGLANG_RUST_SERVER=SimpleNamespace(get=lambda: True)
                ),
                "gather_weight_checksums": gather.gather_weight_checksums,
                "_merge_checksum_payloads": lambda pairs: pairs[0][1],
                "msgspec": SimpleNamespace(convert=lambda value, _type: value),
                "ChecksumInfo": dict,
                "CheckWeightsReqOutput": SimpleNamespace,
                "logger": logging.getLogger(__name__),
                "traceback": traceback,
            },
        )
        if rank < width:
            manager = manager_type()
            manager.tp_cpu_group = dist.group.WORLD
            manager._select_runners = lambda _: [
                (
                    "target",
                    SimpleNamespace(
                        check_weights=lambda **_: {
                            "per_gpu_checksum": f"sum-{rank}",
                            "parallelism_info": [{"rank": rank}],
                        }
                    ),
                )
            ]
            result = manager.check_weights(
                SimpleNamespace(
                    action="checksum",
                    selector="all",
                    allow_quant_error=False,
                    skip_tensor_list=None,
                )
            )
            output.put(
                (
                    rank,
                    result.success,
                    [
                        p["parallelism_info"][0]["rank"]
                        for p in (getattr(result, "payload", None) or [])
                    ],
                )
            )
        else:
            output.put((rank, True, []))  # This DP group receives no control at all.
        stop.wait(20)
    except Exception:
        output.put((rank, False, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class TestIndependentRankWeightChecks(CustomTestCase):
    def test_single_contacted_dp_group_completes_without_other_dp_groups(self):
        """DP-only and CP+DP checks must finish while the other DP group is idle."""
        ctx = multiprocessing.get_context("spawn")
        for width in (1, 2):
            with (
                self.subTest(attention_group_size=width),
                tempfile.TemporaryDirectory() as tmp,
            ):
                output, stop = ctx.Queue(), ctx.Event()
                workers = [
                    ctx.Process(
                        target=_weight_worker,
                        args=(rank, width, str(Path(tmp) / "gloo"), stop, output),
                    )
                    for rank in range(2 * width)
                ]
                try:
                    for worker in workers:
                        worker.start()
                    rows = [output.get(timeout=45) for _ in workers]
                    for rank, success, records in rows:
                        self.assertTrue(success, (rank, records))
                        self.assertEqual(
                            records, list(range(width)) if rank < width else []
                        )
                finally:
                    stop.set()
                    for worker in workers:
                        worker.join(timeout=10)
                        if worker.is_alive():
                            worker.terminate()
                            worker.join(timeout=5)
                    output.close()


if __name__ == "__main__":
    unittest.main()
