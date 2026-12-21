import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from sglang.srt import rust_extensions
from sglang.srt.entrypoints.engine import node_hosts_rust_server
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, get_parallel, override_platform
from sglang.srt.rust_server import config as rust_config
from sglang.srt.rust_server import server as rust_server
from sglang.srt.utils import numa_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestCommunityListenerDiscovery(CustomTestCase):
    def test_dp8_auto_numa_keeps_each_frontend_on_its_full_local_node(self):
        """Eight disjoint 16-CPU masks used to leave one CPU per Rust frontend."""
        nodes = [0, 3, 2, 1, 4, 7, 6, 5]
        scheduler = _scheduler_for_typed_config()
        scheduler.model_config.is_multimodal = True
        affinity = set()

        def set_affinity(pid, cores):
            affinity.clear()
            affinity.update(cores)

        def read_cpulist(path, *args, **kwargs):
            if path.name != "cpulist":
                raise FileNotFoundError(path)
            start = int(path.parent.name.removeprefix("node")) * 16
            return f"{start}-{start + 15}"

        with (
            get_context().override_server_args(
                tp_size=8, attn_dp_size=8, numa_node=None, mm_processor_worker_num=8
            ),
            envs.SGLANG_AUTO_NUMA_BIND.override(True),
            envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.override(False),
            envs.SGLANG_RUST_UTILITY_WORKERS.override(1),
            patch.object(numa_utils, "_is_numa_available", return_value=True),
            patch.object(
                numa_utils, "_query_numa_node_for_gpu", side_effect=lambda i: [nodes[i]]
            ),
            patch("pathlib.Path.read_text", autospec=True, side_effect=read_cpulist),
            patch(
                "os.sched_getaffinity",
                side_effect=lambda _: affinity.copy(),
                create=True,
            ),
            patch("os.sched_setaffinity", side_effect=set_affinity, create=True),
            patch.object(rust_extensions, "load_rust_extension") as extension,
            patch.object(rust_server, "_build_server_args"),
            patch.object(rust_server.RustServer, "_resolve_multimodal"),
            patch.object(rust_server.RustServer, "_start_multimodal"),
        ):
            for rank, node in enumerate(nodes):
                start = node * 16
                affinity = set(range(start, start + 16))
                with get_parallel().override(
                    tp_rank=rank,
                    dp_rank=None,
                    attn_dp_rank=rank,
                    attn_tp_rank=0,
                    attn_cp_rank=0,
                ):
                    rust_server.RustServer.launch(scheduler)
                cores = extension.return_value.Server.call_args.kwargs["cores"]
                self.assertEqual(cores, list(range(start + 2, start + 16)))
                self.assertEqual(affinity, {start, start + 1})

    def test_listener_topology_uses_logical_leaders_and_explicit_overrides(self):
        """Only listeners on the same NUMA node share its CPUs, even with GPU strides."""
        with (
            get_context().override_server_args(
                base_gpu_id=1, gpu_id_step=2, numa_node=None
            ),
            envs.SGLANG_AUTO_NUMA_BIND.override(True),
            envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.override(False),
            patch.object(numa_utils, "_is_numa_available", return_value=True),
            patch.object(
                numa_utils,
                "_query_numa_node_for_gpu",
                side_effect={1: [3], 5: [3], 9: [0], 13: [0]}.__getitem__,
            ),
        ):
            nodes = rust_server._listener_numa_nodes(4, 2)
            self.assertEqual(nodes, [3, 3, 0, 0])
            with patch(
                "pathlib.Path.read_text",
                autospec=True,
                side_effect=lambda path: {"node3": "48-63", "node0": "0-15"}[
                    path.parent.name
                ],
            ):
                pools = [
                    set(rust_config._listener_cores(range(64), rank, 4, nodes))
                    for rank in range(4)
                ]
            self.assertEqual(pools[0] | pools[1], set(range(48, 64)))
            self.assertEqual(pools[2] | pools[3], set(range(16)))
            self.assertEqual([len(pool) for pool in pools], [8] * 4)
            with get_context().override_server_args(
                numa_node=[0, 1, 0, 0, 0, 2], base_gpu_id=1, gpu_id_step=2
            ):
                self.assertEqual(rust_server._listener_numa_nodes(2, 2), [1, 2])

    def test_partial_or_disabled_discovery_keeps_global_cpu_ownership(self):
        """A missing sibling must not give another listener exclusive node ownership."""
        with (
            get_context().override_server_args(numa_node=None),
            envs.SGLANG_AUTO_NUMA_BIND.override(True),
            envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.override(False),
            patch.object(numa_utils, "_is_numa_available", return_value=True),
            patch.object(numa_utils, "_query_numa_node_for_gpu") as query,
        ):
            for missing in ([], RuntimeError("unavailable device")):
                with self.subTest(missing=missing):
                    query.side_effect = [[0], missing]
                    self.assertIsNone(rust_server._listener_numa_nodes(2, 1))
            query.side_effect = AssertionError("unexpected sibling device probe")
            with envs.SGLANG_AUTO_NUMA_BIND.override(False):
                self.assertIsNone(rust_server._listener_numa_nodes(2, 1))
            with envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.override(True):
                self.assertIsNone(rust_server._listener_numa_nodes(2, 1))
            self.assertIsNone(rust_server._listener_numa_nodes(1, 1))

    def test_launch_fences_native_threads_and_uses_local_listener_ownership(self):
        """DP frontends and their schedulers must remain disjoint after launch."""
        for args, ranks in [
            ({"nnodes": 2, "tp_size": 4, "attn_dp_size": 4}, [(2, None), (3, None)]),
            ({"tp_size": 2, "dp_size": 2}, [(0, 0), (0, 1)]),
        ]:
            affinity = set(range(32))
            captured = []
            inherited = []

            def set_affinity(pid, cores):
                affinity.clear()
                affinity.update(cores)

            def native_server(*unused, cores, **kwargs):
                # This is the mask inherited by threads created inside Rust.
                inherited.append(affinity.copy())
                captured.append(set(cores))
                return MagicMock()

            with (
                self.subTest(args=args),
                get_context().override_server_args(numa_node=None, **args),
                patch.object(
                    rust_extensions,
                    "load_rust_extension",
                    return_value=SimpleNamespace(Server=native_server),
                ),
                patch.object(rust_server, "_build_server_args"),
                patch(
                    "os.sched_getaffinity",
                    side_effect=lambda pid: affinity.copy(),
                    create=True,
                ),
                patch("os.sched_setaffinity", side_effect=set_affinity, create=True),
            ):
                used = set()
                for tp, dp in ranks:
                    set_affinity(0, range(32))
                    with get_parallel().override(
                        tp_rank=tp,
                        dp_rank=dp,
                        attn_dp_rank=tp if dp is None else 0,
                        attn_tp_rank=0,
                        attn_cp_rank=0,
                    ):
                        rust_server.RustServer.launch(_scheduler_for_typed_config())
                    self.assertTrue(affinity)
                    self.assertTrue(captured[-1])
                    self.assertFalse(affinity & captured[-1])
                    current = affinity | captured[-1]
                    self.assertFalse(used & current)
                    self.assertTrue(current <= set(range(32)))
                    used.update(current)
                self.assertEqual(inherited, captured)

    def test_failed_native_constructor_restores_creator_affinity(self):
        affinity = set(range(32))

        def set_affinity(pid, cores):
            affinity.clear()
            affinity.update(cores)

        def fail_constructor(*args, cores, **kwargs):
            self.assertEqual(affinity, set(cores))
            raise RuntimeError("native startup failed")

        with (
            get_context().override_server_args(numa_node=None),
            get_parallel().override(
                tp_rank=0, dp_rank=None, attn_dp_rank=0, attn_tp_rank=0, attn_cp_rank=0
            ),
            patch.object(
                rust_extensions,
                "load_rust_extension",
                return_value=SimpleNamespace(Server=fail_constructor),
            ),
            patch.object(rust_server, "_build_server_args"),
            patch(
                "os.sched_getaffinity",
                side_effect=lambda pid: affinity.copy(),
                create=True,
            ),
            patch("os.sched_setaffinity", side_effect=set_affinity, create=True),
            self.assertRaisesRegex(RuntimeError, "native startup failed"),
        ):
            rust_server.RustServer.launch(_scheduler_for_typed_config())
        self.assertEqual(affinity, set(range(32)))

    def test_node_tables_match_bound_ports_across_topologies(self):
        """Local port offsets differ from global DP rank on later nodes."""
        cases = [
            (
                {"nnodes": 2, "node_rank": 1, "tp_size": 4, "attn_dp_size": 4},
                [(2, None, 2), (3, None, 3)],
            ),
            (
                {
                    "nnodes": 4,
                    "node_rank": 1,
                    "tp_size": 4,
                    "pp_size": 2,
                    "attn_dp_size": 2,
                    "attn_cp_size": 2,
                },
                [(2, None, 1)],
            ),
            ({"tp_size": 2, "dp_size": 2}, [(0, 0, 0), (0, 1, 1)]),
        ]
        for args, leaders in cases:
            with (
                self.subTest(args=args),
                get_context().override_server_args(
                    host="0.0.0.0", port=30000, grpc_port=40000, **args
                ),
                patch.object(rust_extensions, "load_rust_extension") as extension,
                patch.object(
                    rust_server, "_partition_cores", return_value=(None, None)
                ),
                patch.object(rust_server, "_build_server_args"),
            ):
                expected = [
                    dict(
                        port_offset=i,
                        dp_rank=rank,
                        http_port=30000 + i,
                        grpc_port=40000 + i,
                    )
                    for i, (_, _, rank) in enumerate(leaders)
                ]
                for offset, (tp, dp, rank) in enumerate(leaders):
                    with get_parallel().override(
                        tp_rank=tp,
                        dp_rank=dp,
                        attn_dp_rank=rank if dp is None else 0,
                        attn_tp_rank=0,
                        attn_cp_rank=0,
                    ):
                        self.assertEqual(
                            rust_config._node_listeners(grpc_port=40000), expected
                        )
                        server = rust_server.RustServer.launch(
                            _scheduler_for_typed_config()
                        )
                        self.assertEqual(
                            server.http_port, expected[offset]["http_port"]
                        )
                        self.assertEqual(
                            extension.return_value.Server.call_args.kwargs[
                                "port_offset"
                            ],
                            offset,
                        )

    def test_v2_discovery_uses_bound_directory_and_excludes_other_nodes(self):
        """Same ports on another node are not local listeners; IPv6 stays valid."""
        members = [
            dict(
                global_dp_rank=rank,
                http_address=f"[{host}]:{port}",
                grpc_address=f"[{host}]:{port + 1000}",
            )
            for rank, host, port in [
                (0, "2001:db8::1", 30000),
                (4, "2001:db8::2", 30000),
                (5, "2001:db8::2", 30001),
            ]
        ]
        with get_context().override_server_args(port=30000):
            tables = [
                rust_config._node_listeners(
                    grpc_port=31000,
                    routing_config=dict(
                        identity=own, dp_listeners=list(reversed(members))
                    ),
                )
                for own in members[1:]
            ]
        expected = [
            dict(port_offset=0, dp_rank=4, http_port=30000, grpc_port=31000),
            dict(port_offset=1, dp_rank=5, http_port=30001, grpc_port=31001),
        ]
        self.assertEqual(tables, [expected, expected])


def _scheduler_for_typed_config():
    return SimpleNamespace(
        server_args=SimpleNamespace(enable_return_hidden_states=False),
        model_config=SimpleNamespace(
            context_len=2048,
            vocab_size=1000,
            is_multimodal=False,
            hf_config=SimpleNamespace(model_type=None),
            get_default_sampling_params=lambda: {},
        ),
        get_init_info=MagicMock(
            side_effect=AssertionError("typed config must not read late init info")
        ),
        kv_events_publisher=SimpleNamespace(
            local_kv_event_sources=MagicMock(
                return_value=[{"endpoint": "tcp://127.0.0.1:5557"}]
            )
        ),
        page_size=16,
        rust_server_tokenizer_path=lambda: "tokenizer",
        tokenizer=None,
        max_total_num_tokens=1024,
        max_req_input_len=2047,
        load_snapshot_writer=None,
    )


def test_warmup_failure_reaches_scheduler_instead_of_dropping_one_request():
    native = MagicMock()
    native.recv_requests.side_effect = RuntimeError("startup warmup timed out")
    frontend = rust_server.RustServer(server=native, http_port=30000)
    with pytest.raises(RuntimeError, match="startup warmup timed out"):
        frontend.drain(1)
    native.push_error.assert_not_called()


def test_cp8_prefill_forwards_exact_warmup_length():
    scheduler = _scheduler_for_typed_config()
    scheduler.model_config.hf_text_config = SimpleNamespace(
        model_type="deepseek_v41_text"
    )
    scheduler.model_config.vocab_size = 128000
    scheduler.model_config.context_len = 1048576
    scheduler.max_total_num_tokens = 1000000
    scheduler.max_req_input_len = 999994
    scheduler.max_req_len = 999999
    scheduler.spec_context_reserve = 8
    scheduler.chunked_prefill_size = 32768
    extension = MagicMock()
    with (
        get_context().override_server_args(
            tp_size=8,
            attn_cp_size=8,
            attn_dp_size=1,
            ep_size=8,
            nnodes=1,
            disaggregation_mode="prefill",
            max_prefill_tokens=32768,
            chunked_prefill_size=32768,
            skip_server_warmup=False,
            page_size=256,
        ),
        get_parallel().override(attn_dp_rank=0, dp_rank=None),
        override_platform(is_hcu=True),
        envs.SGLANG_HCU_PREFILL_WARMUP_TOKENS.override(-1),
        patch.object(rust_config, "compute_num_reserved_tokens", return_value=0),
        patch.object(rust_config, "_launch_server_info", return_value="{}"),
    ):
        from sglang.srt.entrypoints.warmup import hcu_prefill_warmup_tokens

        scheduler.prefill_warmup_tokens = hcu_prefill_warmup_tokens(scheduler)
        rust_config._build_server_args(scheduler, extension=extension)
    info = json.loads(extension.ServerArgs.call_args.kwargs["deployment_info"])
    assert info["prefill_warmup_tokens"] == 65536


@pytest.mark.parametrize("configured", [None, 1024])
def test_server_info_context_uses_effective_model_capacity(configured):
    """Discovery must receive the ModelConfig limit, not an unset or obsolete launch override."""
    scheduler = _scheduler_for_typed_config()
    with patch.object(
        rust_config, "build_server_info", return_value={"context_length": configured}
    ):
        info = json.loads(rust_config._launch_server_info(scheduler))
    assert info["context_length"] == scheduler.model_config.context_len
    assert info["configured_context_length"] == configured
    assert info["enable_http2"] is False


@pytest.mark.parametrize(
    "overrides,kwarg,expected",
    [
        ({"tokenizer_worker_num": 4}, "tokenizer_worker_num", 4),
        ({"rust_chat_prepare_workers": 2}, "rust_chat_prepare_workers", 2),
        ({"rust_tokenizer_workers": 3}, "rust_tokenizer_workers", 3),
        ({"rust_http_workers": 5}, "rust_http_workers", 5),
        ({"rust_prompt_prepare_workers": 8}, "rust_prompt_prepare_workers", 8),
        ({"rust_prompt_prepare_capacity": 64}, "rust_prompt_prepare_capacity", 64),
        ({}, "rust_prompt_prepare_workers", None),
        ({}, "rust_prompt_prepare_capacity", None),
        (
            {"dsv41_prompt_encoder": "fastokens-segmented"},
            "dsv41_prompt_encoder",
            "fastokens-segmented",
        ),
        (
            {"allowed_media_domains": ["images.example"]},
            "allowed_media_domains",
            ["images.example"],
        ),
        ({"media_url_max_file_size_mb": 1}, "media_url_max_file_size_mb", 1),
        ({"media_url_max_file_size_mb": 0}, "media_url_max_file_size_mb", 0),
        ({}, "grpc_port", 50051),
        ({"smg_grpc_mode": True}, "grpc_port", None),
        ({"grpc_mode": True}, "grpc_port", None),
        ({"default_priority_value": 5}, "default_priority_value", None),
        (
            {"enable_priority_scheduling": True, "default_priority_value": 5},
            "default_priority_value",
            5,
        ),
    ],
    ids=[
        "tokenizer-threads",
        "prepare-threads",
        "encoding-threads",
        "http-threads",
        "prompt-threads",
        "prompt-capacity",
        "prompt-threads-default",
        "prompt-capacity-default",
        "dsv41-prompt-encoder",
        "media-domains",
        "media-download-limit",
        "media-download-unlimited",
        "native-grpc",
        "legacy-smg",
        "deprecated-legacy-smg",
        "priority-off",
        "priority-on",
    ],
)
def test_typed_config_forwards_resolved_launch_fields(overrides, kwarg, expected):
    extension = SimpleNamespace(
        DisaggregationMode=SimpleNamespace(
            Null="null", Prefill="prefill", Decode="decode"
        ),
        ModelConfig=MagicMock(return_value="model-config"),
        DefaultSamplingParams=MagicMock(return_value="sampling-defaults"),
        ServerArgs=MagicMock(return_value="server-args"),
    )
    scheduler = _scheduler_for_typed_config()
    with (
        get_context().override_server_args(grpc_port=50051, **overrides),
        get_parallel().override(attn_dp_rank=0, dp_rank=None),
        patch.object(rust_extensions, "load_rust_extension", return_value=extension),
        patch.object(rust_config, "compute_num_reserved_tokens", return_value=0),
        patch.object(rust_config, "_launch_server_info", return_value="{}"),
    ):
        assert rust_config._build_server_args(scheduler) == "server-args"

    assert extension.ServerArgs.call_args.kwargs[kwarg] == expected
    scheduler.get_init_info.assert_not_called()
    scheduler.kv_events_publisher.local_kv_event_sources.assert_called_once_with(16)
    deployment_info = json.loads(
        extension.ServerArgs.call_args.kwargs["deployment_info"]
    )
    assert deployment_info["prefill_warmup_tokens"] == 0
    assert deployment_info["kv_event_sources"] == [{"endpoint": "tcp://127.0.0.1:5557"}]


@pytest.mark.parametrize(
    "server_args,ranks,expected",
    [
        ({"tp_size": 4, "attn_dp_size": 4}, {"attn_dp_rank": 2, "dp_rank": None}, 2),
        ({"dp_size": 2}, {"attn_dp_rank": 0, "dp_rank": 1}, 1),
        ({}, {"attn_dp_rank": 0, "dp_rank": None}, 0),
    ],
    ids=["attention-dp", "replica-dp", "no-dp"],
)
def test_deployment_info_reports_listener_dp_rank(server_args, ranks, expected):
    """Each DP listener must advertise its own rank, matching its KV-event
    source; a per-listener orchestrator cannot otherwise tell listeners apart."""
    extension = SimpleNamespace(
        DisaggregationMode=SimpleNamespace(
            Null="null", Prefill="prefill", Decode="decode"
        ),
        ModelConfig=MagicMock(return_value="model-config"),
        DefaultSamplingParams=MagicMock(return_value="sampling-defaults"),
        ServerArgs=MagicMock(return_value="server-args"),
    )
    with (
        get_context().override_server_args(**server_args),
        get_parallel().override(**ranks),
        patch.object(rust_extensions, "load_rust_extension", return_value=extension),
        patch.object(rust_config, "compute_num_reserved_tokens", return_value=0),
        patch.object(rust_config, "_launch_server_info", return_value="{}"),
    ):
        rust_config._build_server_args(_scheduler_for_typed_config())

    deployment_info = json.loads(
        extension.ServerArgs.call_args.kwargs["deployment_info"]
    )
    assert deployment_info["dp_rank"] == expected


@pytest.mark.parametrize("enable_metrics", [False, True])
def test_typed_config_points_metrics_at_the_multiproc_dir(enable_metrics):
    extension = MagicMock()
    with (
        get_context().override_server_args(enable_metrics=enable_metrics),
        get_parallel().override(attn_dp_rank=0, dp_rank=None),
        patch.dict("os.environ", {"PROMETHEUS_MULTIPROC_DIR": "/tmp/prom"}),
        patch.object(rust_extensions, "load_rust_extension", return_value=extension),
        patch.object(rust_config, "compute_num_reserved_tokens", return_value=0),
        patch.object(rust_config, "_launch_server_info", return_value="{}"),
    ):
        rust_config._build_server_args(_scheduler_for_typed_config())

    metrics = extension.ServerArgs.call_args.kwargs["metrics"]
    if enable_metrics:
        extension.MetricsConfig.assert_called_once_with(multiproc_dir="/tmp/prom")
        assert metrics is extension.MetricsConfig.return_value
    else:
        assert metrics is None


@pytest.mark.parametrize(
    "tokenizer,expected",
    [
        (None, -1),
        (SimpleNamespace(), -1),
        (SimpleNamespace(model_max_length=4096), 4096),
        # HF's unset sentinel, int(1e30), is not a 64-bit integer.
        (SimpleNamespace(model_max_length=int(1e30)), 2048),
    ],
    ids=["no-tokenizer", "no-attribute", "configured", "unset-sentinel"],
)
def test_tokenizer_model_max_length_matches_python_tokenize(tokenizer, expected):
    assert rust_config._tokenizer_model_max_length(tokenizer, 2048) == expected


@pytest.mark.parametrize(
    "nnodes,tp_size,attn_dp_size,ep_join_mode,ranks,expected",
    [
        (2, 4, 4, None, (0, 1, 2, 3), [0, 1, 0, 1]),
        (4, 4, 2, None, (0, 2), [0, 0]),
        (2, 2, 2, "scale", (0, 1), [0, 1]),
    ],
    ids=["multiple-listeners-per-node", "dp-spans-nodes", "scale-joiner"],
)
def test_dp_leaders_reuse_node_local_ports(
    nnodes, tp_size, attn_dp_size, ep_join_mode, ranks, expected
):
    with (
        get_context().override_server_args(
            nnodes=nnodes,
            tp_size=tp_size,
            attn_dp_size=attn_dp_size,
            ep_join_mode=ep_join_mode,
            host="0.0.0.0",
            port=30000,
        ),
        patch.object(rust_extensions, "load_rust_extension") as extension,
        patch.object(rust_server, "_partition_cores", return_value=(None, None)),
        patch.object(rust_server, "_build_server_args"),
    ):
        parallel = get_parallel()
        ports = []
        for dp_rank, tp_rank in enumerate(ranks):
            scheduler = _scheduler_for_typed_config()
            with parallel.override(
                tp_rank=tp_rank,
                dp_rank=None,
                attn_dp_rank=dp_rank,
                attn_tp_rank=tp_rank % parallel.attn_tp_size,
                attn_cp_rank=0,
            ):
                ports.append(rust_server.RustServer.launch(scheduler).http_port)

        calls = extension.return_value.Server.call_args_list
        assert [c.kwargs["port_offset"] for c in calls] == expected
        # P/D bootstrap must register against the same ports Rust binds.
        assert ports == [30000 + offset for offset in expected]


@pytest.mark.parametrize(
    "pp_size,expected",
    [(1, [True, False, True, False]), (2, [True, True, False, False])],
)
@pytest.mark.parametrize("node_rank", range(4))
def test_node_listener_placement(pp_size, expected, node_rank):
    with get_context().override_server_args(
        nnodes=4,
        node_rank=node_rank,
        tp_size=4,
        pp_size=pp_size,
        attn_dp_size=2,
        attn_cp_size=2,
    ):
        assert node_hosts_rust_server() == expected[node_rank]


def test_scale_joiner_hosts_listener():
    with get_context().override_server_args(
        nnodes=2,
        node_rank=1,
        tp_size=1,
        ep_join_mode="scale",
    ):
        assert node_hosts_rust_server()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
