import asyncio
import gc
import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
from sglang.srt.entrypoints import http_server, warmup
from sglang.srt.entrypoints.http_server import (
    _send_disaggregation_warmup_requests,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


class TestDisaggregationServerWarmup(unittest.IsolatedAsyncioTestCase):
    async def test_sends_concurrent_scalar_request_to_each_dp_rank(self):
        from sglang.srt.runtime_context import get_context

        # The warmup fan-out width comes from the published topology.
        override = get_context().override_server_args(dp_size=4)
        override.install()
        self.addCleanup(override.restore)
        server_args = SimpleNamespace(dp_size=4)
        all_started = asyncio.Event()
        calls = []
        sessions = []

        class Response:
            status = 200

            async def __aenter__(self):
                if len(calls) == server_args.dp_size:
                    all_started.set()
                await asyncio.wait_for(all_started.wait(), timeout=5)
                return self

            async def __aexit__(self, *args):
                pass

            async def read(self):
                return b'{"meta_info":{"finish_reason":{"type":"length"},"prompt_tokens":4}}'

        class Session:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                sessions.append(self)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            def post(self, *args, **kwargs):
                calls.append((args, kwargs))
                return Response()

        with patch("sglang.srt.entrypoints.http_server.aiohttp.ClientSession", Session):
            status_codes = await _send_disaggregation_warmup_requests(
                url="http://localhost:30000",
                headers={"Authorization": "Bearer token"},
                ssl_verify=False,
                timeout=123,
            )

        self.assertEqual(status_codes, [200] * server_args.dp_size)
        self.assertEqual(len(calls), server_args.dp_size)
        self.assertEqual(len(sessions), 1)
        self.assertEqual(
            sessions[0].kwargs["headers"], {"Authorization": "Bearer token"}
        )
        self.assertEqual(sessions[0].kwargs["timeout"].total, 123)

        calls_by_rank = {
            kwargs["json"]["routed_dp_rank"]: (args, kwargs) for args, kwargs in calls
        }
        self.assertEqual(set(calls_by_rank), set(range(server_args.dp_size)))

        for dp_rank, (args, kwargs) in calls_by_rank.items():
            self.assertEqual(args, ("http://localhost:30000/generate",))
            self.assertEqual(kwargs["json"]["input_ids"], [10, 11, 12, 13])
            self.assertEqual(kwargs["json"]["bootstrap_host"], FAKE_BOOTSTRAP_HOST)
            self.assertEqual(kwargs["json"]["bootstrap_room"], dp_rank)
            self.assertFalse(kwargs["ssl"])

    async def test_long_prefill_runs_after_success_and_propagates_failure(self):
        for statuses in ((200, 200), (503,), (200, 503)):
            with self.subTest(statuses=statuses):
                responses = []
                for status, tokens in zip(statuses, (4, 65536)):
                    response = MagicMock()
                    response.status = status
                    response.read = AsyncMock(
                        return_value=json.dumps(
                            {
                                "meta_info": {
                                    "finish_reason": {"type": "length"},
                                    "prompt_tokens": tokens,
                                }
                            }
                        ).encode()
                    )
                    response.__aenter__.return_value = response
                    responses.append(response)
                session = MagicMock()
                session.__aenter__.return_value = session
                session.post.side_effect = responses
                with (
                    patch.object(
                        http_server.aiohttp, "ClientSession", return_value=session
                    ),
                    patch.object(
                        http_server,
                        "get_parallel",
                        return_value=SimpleNamespace(num_dp_ranks=1),
                    ),
                ):
                    result = await _send_disaggregation_warmup_requests(
                        "http://localhost:30000",
                        {},
                        False,
                        30,
                        prefill_tokens=65536,
                        vocab_size=128000,
                    )
                self.assertEqual(result, [statuses[-1]])
                self.assertEqual(session.post.call_count, len(statuses))
                self.assertEqual(
                    session.post.call_args_list[0].kwargs["json"]["input_ids"],
                    [10, 11, 12, 13],
                )
                if len(statuses) == 2:
                    req = session.post.call_args.kwargs["json"]
                    self.assertEqual(len(req["input_ids"]), 65536)
                    self.assertGreater(len(set(req["input_ids"])), 1000)
                    self.assertEqual(req["bootstrap_host"], FAKE_BOOTSTRAP_HOST)
                    self.assertEqual(req["routed_dp_rank"], 0)
                    self.assertTrue(
                        req["rid"].startswith(warmup.HCU_PREFILL_WARMUP_PREFIX)
                    )
                    self.assertEqual(req["sampling_params"]["max_new_tokens"], 1)

    async def test_rejects_abort_truncation_and_invalid_success_bodies(self):
        for short, long in [
            ("abort", "length"),
            ("stop", "abort"),
            ("stop", "truncated"),
            ("stop", "invalid"),
        ]:
            with self.subTest(short=short, long=long):
                session = MagicMock()
                session.__aenter__.return_value = session
                responses = []
                for kind, tokens in ((short, 4), (long, 65536)):
                    response = MagicMock(status=200)
                    response.__aenter__.return_value = response
                    meta = {
                        "finish_reason": {
                            "type": "length" if kind == "truncated" else kind,
                            "status_code": None,
                        },
                        "prompt_tokens": tokens - int(kind == "truncated"),
                    }
                    response.read = AsyncMock(
                        return_value=b"{}"
                        if kind == "invalid"
                        else json.dumps({"meta_info": meta}).encode()
                    )
                    responses.append(response)
                session.post.side_effect = responses
                with (
                    patch.object(
                        http_server.aiohttp, "ClientSession", return_value=session
                    ),
                    patch.object(
                        http_server,
                        "get_parallel",
                        return_value=SimpleNamespace(num_dp_ranks=1),
                    ),
                    self.assertRaisesRegex(RuntimeError, "warmup"),
                ):
                    await _send_disaggregation_warmup_requests(
                        "http://localhost:30000", {}, False, 30, 65536, 128000
                    )
                self.assertEqual(session.post.call_count, 1 if short == "abort" else 2)

    async def test_long_warmup_cancellation_closes_http_session(self):
        session = MagicMock()
        session.__aenter__.return_value = session
        short = MagicMock(status=200)
        short.__aenter__.return_value = short
        short.read = AsyncMock(
            return_value=b'{"meta_info":{"finish_reason":{"type":"stop"},"prompt_tokens":4}}'
        )
        long = MagicMock(status=200)
        long.__aenter__.return_value = long
        pending = asyncio.Event()
        long.read = pending.wait
        session.post.side_effect = [short, long]
        with (
            patch.object(http_server.aiohttp, "ClientSession", return_value=session),
            patch.object(
                http_server,
                "get_parallel",
                return_value=SimpleNamespace(num_dp_ranks=1),
            ),
            self.assertRaises(asyncio.TimeoutError),
        ):
            await _send_disaggregation_warmup_requests(
                "http://localhost:30000", {}, False, 0.1, 512, 128000
            )
        self.assertEqual(session.post.call_count, 2)
        long.__aexit__.assert_awaited_once()
        session.__aexit__.assert_awaited_once()

    async def test_public_generation_gate_preserves_only_internal_generate(self):
        state = SimpleNamespace(
            warmup_key="internal",
            tokenizer_manager=SimpleNamespace(is_ready=lambda: True),
        )
        with patch.object(http_server, "_global_state", state):
            self.assertEqual((await http_server.ready()).status_code, 503)
            routes = {
                route.path: route
                for route in http_server.app.routes
                if isinstance(route, http_server.ORJSONRoute)
            }
            for path in http_server._WARMUP_INFERENCE_PATHS:
                with self.subTest(path=path):
                    # Simulate a mounted deployment. No body or model is needed
                    # because the handler must reject before parsing.
                    req = http_server.Request(
                        {
                            "type": "http",
                            "method": "POST",
                            "headers": [],
                            "root_path": "/service",
                            "path": "/service" + path,
                        }
                    )
                    response = await routes[path].get_route_handler()(req)
                    self.assertEqual(response.status_code, 503)
                    internal = SimpleNamespace(
                        headers={"x-sglang-warmup-key": "internal"}
                    )
                    self.assertEqual(
                        http_server._warmup_blocks_generation(path, internal),
                        path != "/generate",
                    )
            for path in ("/model_info", "/abort_request", "/v1/tokenize"):
                self.assertFalse(http_server._warmup_blocks_generation(path, req))
            state.warmup_key = None
            self.assertFalse(http_server._warmup_blocks_generation("/generate", req))
            self.assertEqual((await http_server.ready()).status_code, 200)


class TestHcuPrefillWarmup(CustomTestCase):
    def tokens(
        self,
        value=-1,
        *,
        mode="prefill",
        model_type="deepseek_v41",
        hcu=True,
        cp=8,
        nodes=1,
        skip=False,
        chunk=32768,
        max_input=1048570,
    ):
        owner = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type=model_type),
                context_len=1048576,
                vocab_size=128000,
            ),
            max_req_input_len=max_input,
            max_req_len=max_input + 5,
            spec_context_reserve=8,
            max_total_num_tokens=1048576,
        )
        with (
            patch.object(
                warmup,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode=mode),
            ),
            patch.object(
                warmup,
                "get_parallel",
                return_value=SimpleNamespace(nnodes=nodes, attn_cp_size=cp),
            ),
            patch.object(
                warmup, "get_platform", return_value=SimpleNamespace(is_hcu=hcu)
            ),
            patch.object(
                warmup,
                "get_serving",
                return_value=SimpleNamespace(skip_server_warmup=skip),
            ),
            patch.object(
                warmup,
                "get_schedule",
                return_value=SimpleNamespace(
                    chunked_prefill_size=chunk, max_prefill_tokens=32768, page_size=256
                ),
            ),
            patch.object(
                envs.SGLANG_HCU_PREFILL_WARMUP_TOKENS, "get", return_value=value
            ),
        ):
            return warmup.hcu_prefill_warmup_tokens(owner)

    def test_disabled_skips_device_queries(self):
        self.assertEqual(envs.SGLANG_HCU_PREFILL_WARMUP_TOKENS.default, 0)
        with (
            patch.object(warmup, "hcu_prefill_warmup_tokens", return_value=0),
            patch.object(warmup.torch.cuda, "mem_get_info") as query,
            patch.object(warmup.dist, "all_gather_object") as gather,
        ):
            self.assertEqual(warmup.plan_hcu_prefill_warmup(SimpleNamespace()), 0)
            query.assert_not_called()
            gather.assert_not_called()

    def test_rank_headroom_auto_skip_explicit_reject_and_second_check(self):
        group = SimpleNamespace(world_size=8, cpu_group=object(), device="cuda:0")
        owner = SimpleNamespace(
            attn_cp_group=group,
            prefill_warmup_tokens=65536,
            _prefill_warmup_pending=True,
        )
        req = SimpleNamespace(
            bootstrap_host=FAKE_BOOTSTRAP_HOST,
            rid=warmup.HCU_PREFILL_WARMUP_PREFIX + "abc",
            input_ids=range(65536),
        )
        peer_free = 6143

        def gather(samples, value, *, group):
            self.assertIs(group, owner.attn_cp_group.cpu_group)
            samples[:] = [value] * 8
            samples[5] = (*value[:3], peer_free)

        with (
            patch.object(warmup, "hcu_prefill_warmup_tokens", return_value=65536),
            patch.object(
                warmup.torch.cuda,
                "mem_get_info",
                return_value=(8192 << 20, 65520 << 20),
            ) as query,
            patch.object(warmup.dist, "all_gather_object", gather),
            envs.SGLANG_HCU_PREFILL_WARMUP_MIN_FREE_MIB.override(6144),
        ):
            with envs.SGLANG_HCU_PREFILL_WARMUP_TOKENS.override(-1):
                self.assertEqual(warmup.plan_hcu_prefill_warmup(owner), 0)
            with envs.SGLANG_HCU_PREFILL_WARMUP_TOKENS.override(65536):
                with self.assertRaisesRegex(RuntimeError, "rank 5"):
                    warmup.plan_hcu_prefill_warmup(owner)
            peer_free = 6144
            self.assertEqual(warmup.plan_hcu_prefill_warmup(owner), 65536)
            peer_free = 1024
            with self.assertRaisesRegex(RuntimeError, "rank 5"):
                warmup.check_hcu_prefill_warmup(owner, req)
            self.assertTrue(owner._prefill_warmup_pending)
            peer_free = 8000
            warmup.check_hcu_prefill_warmup(owner, req)
            self.assertFalse(owner._prefill_warmup_pending)
            query.side_effect = RuntimeError("HIP failure")
            with self.assertRaisesRegex(RuntimeError, "Unable to measure"):
                warmup.plan_hcu_prefill_warmup(owner)

    def test_cp_rejects_conflicting_long_warmup_plans_even_with_free_memory(self):
        cp = SimpleNamespace(world_size=8, cpu_group=object(), device="cuda:0")
        owner = SimpleNamespace(attn_cp_group=cp)

        def gather(samples, value, *, group):
            self.assertIs(group, cp.cpu_group)
            self.assertEqual(value, (65536, 6144, True, 8192))
            samples[:] = [value] * len(samples)
            samples[6] = (*peer, value[-1])

        with (
            patch.object(warmup, "hcu_prefill_warmup_tokens", return_value=65536),
            envs.SGLANG_HCU_PREFILL_WARMUP_TOKENS.override(-1),
            envs.SGLANG_HCU_PREFILL_WARMUP_MIN_FREE_MIB.override(6144),
            patch.object(
                warmup.torch.cuda,
                "mem_get_info",
                return_value=(8192 << 20, 65520 << 20),
            ),
            patch.object(warmup.dist, "all_gather_object", gather),
        ):
            for peer in (
                (32768, 6144, True),
                (65536, 4096, True),
                (65536, 6144, False),
            ):
                with (
                    self.subTest(peer=peer),
                    self.assertRaisesRegex(RuntimeError, "inconsistent CP warmup"),
                ):
                    warmup.plan_hcu_prefill_warmup(owner)

    def test_only_long_startup_rid_rechecks_memory(self):
        owner = SimpleNamespace(
            prefill_warmup_tokens=65536,
            attn_cp_group=object(),
            _prefill_warmup_pending=True,
        )
        req = SimpleNamespace(bootstrap_host=FAKE_BOOTSTRAP_HOST, rid="short")
        with patch.object(warmup, "_warmup_headroom") as check:
            warmup.check_hcu_prefill_warmup(owner, req)
            req.rid = warmup.HCU_PREFILL_WARMUP_PREFIX + "long"
            req.bootstrap_host = "real"
            warmup.check_hcu_prefill_warmup(owner, req)
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
            req.input_ids = range(256)
            with self.assertRaisesRegex(RuntimeError, "length changed"):
                warmup.check_hcu_prefill_warmup(owner, req)
            check.assert_not_called()
            self.assertTrue(owner._prefill_warmup_pending)

    def test_auto_chunked_input_and_bounds(self):
        self.assertEqual(self.tokens(), 65536)
        self.assertEqual(
            self.tokens(chunk=16384, model_type="deepseek_v41_text"), 32768
        )
        self.assertEqual(self.tokens(chunk=None), 32768)
        self.assertEqual(self.tokens(max_input=16000), 15995)
        self.assertEqual(self.tokens(131072), 131072)
        for value in (-2, 1048576):
            with self.assertRaisesRegex(ValueError, "SGLANG_HCU_PREFILL_WARMUP_TOKENS"):
                self.tokens(value)

    def test_skip_and_role_isolation(self):
        self.assertEqual(self.tokens(0), 0)
        for kwargs in (
            dict(mode="decode"),
            dict(mode="null"),
            dict(skip=True),
            dict(cp=4),
            dict(model_type="deepseek_v4"),
            dict(nodes=2),
            dict(hcu=False),
        ):
            with self.subTest(**kwargs):
                self.assertEqual(self.tokens(65536, **kwargs), 0)


class TestHealthProbeCleanup(CustomTestCase):
    """Health responses must not leave probe waiters or unobserved cancellations.

    Busy DP serving used to cancel probe children and return 200 without draining
    their aggregate, logging an unhandled CancelledError during normal inference.
    """

    def run_case(
        self, scenario, *, dp_size=2, is_generation=True, cancel_during_cleanup=False
    ):
        async def run():
            started = asyncio.Event()
            release = asyncio.Event()
            cleanup_started = asyncio.Event()
            finish_cleanup = asyncio.Event()
            closed = []
            requests = []
            errors = []
            business_state = object()
            manager = SimpleNamespace(
                gracefully_exit=False,
                server_status=http_server.ServerStatus.Up,
                elastic_worker_count=dp_size,
                is_generation=is_generation,
                last_receive_tstamp=0.0,
                rid_to_state={"business-request": business_state},
            )

            async def generate_request(gri, request):
                rids = gri.rid if isinstance(gri.rid, list) else [gri.rid]
                requests.append(gri)
                manager.rid_to_state.update({rid: object() for rid in rids})
                started.set()
                try:
                    if scenario == "complete":
                        yield {}
                        return
                    if scenario == "failure" and len(requests) == 1:
                        # Let every peer enter before one probe fails.
                        await asyncio.sleep(0)
                        raise RuntimeError("probe failed")
                    if scenario == "probe_cancel":
                        raise asyncio.CancelledError()
                    if scenario == "busy":
                        manager.last_receive_tstamp = time.time() + 1
                    await release.wait()
                    yield {}
                finally:
                    if cancel_during_cleanup:
                        cleanup_started.set()
                        await finish_cleanup.wait()
                    # Make cleanup asynchronous so cancel-without-await fails.
                    await asyncio.sleep(0)
                    closed.extend(rids)

            manager.generate_request = generate_request
            loop = asyncio.get_running_loop()
            previous_handler = loop.get_exception_handler()
            loop.set_exception_handler(lambda loop, context: errors.append(context))
            endpoint = None
            try:
                with (
                    get_context().override_server_args(
                        tp_size=dp_size,
                        attn_dp_size=dp_size,
                        disaggregation_mode="decode",
                    ),
                    patch.object(
                        http_server,
                        "_global_state",
                        SimpleNamespace(tokenizer_manager=manager),
                    ),
                    patch.object(http_server, "HEALTH_CHECK_TIMEOUT", 0.01),
                ):
                    request = http_server.Request(
                        {"type": "http", "path": "/health_generate"}
                    )
                    endpoint = asyncio.create_task(http_server.health_generate(request))
                    if scenario == "cancel":
                        await asyncio.wait_for(started.wait(), timeout=5)
                        endpoint.cancel()
                    if cancel_during_cleanup:
                        # The endpoint has already cancelled its probe. A later
                        # HTTP cancellation must not cancel the probe a second time.
                        await asyncio.wait_for(cleanup_started.wait(), timeout=5)
                        for _ in range(2):
                            endpoint.cancel()
                            await asyncio.sleep(0)
                            await asyncio.sleep(0)
                            self.assertFalse(endpoint.done())
                            self.assertEqual(closed, [])
                            self.assertGreater(len(manager.rid_to_state), 1)
                        finish_cleanup.set()
                    if scenario == "cancel" or cancel_during_cleanup:
                        with self.assertRaises(asyncio.CancelledError):
                            await asyncio.wait_for(endpoint, timeout=5)
                    else:
                        response = await asyncio.wait_for(endpoint, timeout=5)
                        self.assertEqual(
                            response.status_code,
                            200 if scenario in ("busy", "complete") else 503,
                        )
                    # Check at endpoint completion, before test teardown can mask leaks.
                    expected_rids = [
                        rid
                        for gri in requests
                        for rid in (gri.rid if isinstance(gri.rid, list) else [gri.rid])
                    ]
                    self.assertTrue(expected_rids)
                    self.assertCountEqual(closed, expected_rids)
                    self.assertEqual(
                        manager.rid_to_state, {"business-request": business_state}
                    )
                    if scenario != "cancel":
                        self.assertEqual(
                            manager.server_status,
                            http_server.ServerStatus.Up
                            if scenario in ("busy", "complete")
                            else http_server.ServerStatus.UnHealthy,
                        )
                    endpoint = None
                    await asyncio.sleep(0)
                    gc.collect()
                    await asyncio.sleep(0)
                    self.assertEqual(errors, [])
            finally:
                release.set()
                finish_cleanup.set()
                if endpoint is not None:
                    endpoint.cancel()
                    await asyncio.gather(endpoint, return_exceptions=True)
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                gc.collect()
                loop.set_exception_handler(previous_handler)

        asyncio.run(run())

    def test_busy_dp_probe_is_drained_without_asyncio_error(self):
        self.run_case("busy")

    def test_timed_out_dp_probe_is_drained(self):
        self.run_case("timeout")

    def test_cancelled_http_request_drains_probes_and_propagates(self):
        for dp_size in (1, 2):
            with self.subTest(dp_size=dp_size):
                self.run_case("cancel", dp_size=dp_size)

    def test_http_cancellation_during_cleanup_preserves_probe_lifetime(self):
        """Repeated cancellation cannot interrupt cleanup or retire states early."""
        for dp_size in (1, 2):
            for scenario in ("busy", "timeout", "cancel"):
                with self.subTest(dp_size=dp_size, scenario=scenario):
                    self.run_case(scenario, dp_size=dp_size, cancel_during_cleanup=True)

    def test_failed_probe_drains_other_dp_probe(self):
        self.run_case("failure", is_generation=False)

    def check_cancel_during_aclose(self, dp_size):
        async def run():
            baseline_tasks = asyncio.all_tasks()
            all_closing = asyncio.Event()
            gates = [asyncio.Event() for _ in range(dp_size)]
            closing = []
            closed = []
            business_state = object()
            states = {"business-request": business_state}

            async def response(rid, gate):
                states[rid] = object()
                try:
                    yield {}
                finally:
                    closing.append(rid)
                    if len(closing) == dp_size:
                        all_closing.set()
                    await gate.wait()
                    closed.append(rid)

            async def batch_response(rids):
                yield await http_server.TokenizerManager._collect_batch_responses(
                    manager, [response(rid, gate) for rid, gate in zip(rids, gates)]
                )

            def generate_request(gri, request):
                if dp_size == 1:
                    self.assertIsInstance(gri.rid, str)
                    return response(gri.rid, gates[0])
                self.assertIsInstance(gri.rid, list)
                self.assertEqual(len(gri.rid), dp_size)
                return batch_response(gri.rid)

            manager = SimpleNamespace(
                gracefully_exit=False,
                server_status=http_server.ServerStatus.Up,
                elastic_worker_count=dp_size,
                is_generation=True,
                last_receive_tstamp=0.0,
                rid_to_state=states,
                generate_request=generate_request,
            )
            with (
                get_context().override_server_args(
                    tp_size=dp_size, attn_dp_size=dp_size, disaggregation_mode="decode"
                ),
                patch.object(
                    http_server,
                    "_global_state",
                    SimpleNamespace(tokenizer_manager=manager),
                ),
            ):
                request = http_server.Request(
                    {"type": "http", "path": "/health_generate"}
                )
                endpoint = asyncio.create_task(http_server.health_generate(request))
                try:
                    await asyncio.wait_for(all_closing.wait(), timeout=5)
                    expected_states = states.copy()
                    self.assertEqual(
                        set(expected_states), {"business-request", *closing}
                    )
                    for gate in gates:
                        for _ in range(2):
                            endpoint.cancel()
                            await asyncio.sleep(0)
                            await asyncio.sleep(0)
                            self.assertFalse(endpoint.done())
                            self.assertEqual(states, expected_states)
                        gate.set()
                        await asyncio.sleep(0)
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(endpoint, timeout=5)
                    self.assertCountEqual(closed, closing)
                    self.assertEqual(states, {"business-request": business_state})
                    self.assertEqual(asyncio.all_tasks(), baseline_tasks)
                finally:
                    for gate in gates:
                        gate.set()
                    endpoint.cancel()
                    await asyncio.gather(endpoint, return_exceptions=True)

        asyncio.run(run())

    def test_single_probe_aclose_survives_http_cancellation(self):
        """A probe that yielded must finish closing before its RID is retired."""
        self.check_cancel_during_aclose(1)

    def test_native_batch_aclose_survives_http_cancellation(self):
        """Keep every batch RID until the last rank's response generator closes."""
        self.check_cancel_during_aclose(2)

    def test_cancelled_probe_reports_unhealthy(self):
        self.run_case("probe_cancel")

    def test_success_closes_generator_and_releases_probe_states(self):
        self.run_case("complete")

    def test_single_rank_probe_cleanup_on_busy_and_timeout(self):
        for scenario in ("busy", "timeout"):
            with self.subTest(scenario=scenario):
                self.run_case(scenario, dp_size=1)


if __name__ == "__main__":
    unittest.main()
