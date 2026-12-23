"""Configuration and CPU placement for the embedded Rust server."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.disaggregation.kv_events import select_kv_publisher_dp_rank
from sglang.srt.entrypoints.v1_loads import (
    _accelerator_name,
    _num_accelerators_per_dp_rank,
)
from sglang.srt.environ import envs
from sglang.srt.managers.load_snapshot import ShmLoadSnapshotWriter
from sglang.srt.managers.utils import compute_num_reserved_tokens
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_lora,
    get_memory,
    get_mm,
    get_model,
    get_observability,
    get_parallel,
    get_schedule,
    get_serving,
    get_spec,
)
from sglang.srt.sampling.watermarking.core import redact_watermark_secrets
from sglang.srt.utils.common import build_server_info
from sglang.srt.utils.msgspec_utils import msgspec_to_builtins
from sglang.version import __version__

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.rust_extensions._server import ServerArgs

logger = logging.getLogger(__name__)


def _build_server_args(
    scheduler: Scheduler,
    *,
    extension: Optional[ModuleType] = None,
    health_generate_headers: Optional[Dict[str, str]] = None,
    dp_state_config: Optional[dict] = None,
    routing_config: Optional[dict] = None,
) -> ServerArgs:
    """The typed launch configuration for the scheduler's embedded Rust server:
    the ``server_args`` fields it reads, the already-resolved
    ``model_config``, and launch-time facts — as the Rust extension's own
    ``ServerArgs`` class. Its constructor takes every field as a required
    keyword (see ``rust/sglang-server/src/message/config.rs``), so a
    missing, extra or mistyped field fails here at boot rather than
    running on a silently-defaulted knob."""
    from sglang.srt.rust_extensions import load_rust_extension

    ext = extension or load_rust_extension("sglang.srt.rust_extensions._server")

    sa = resolving_view(scheduler.server_args)
    mc = scheduler.model_config
    disaggregation_mode = {
        "null": ext.DisaggregationMode.Null,
        "prefill": ext.DisaggregationMode.Prefill,
        "decode": ext.DisaggregationMode.Decode,
    }[get_disagg().disaggregation_mode]
    grpc_port = (
        None
        if get_serving().smg_grpc_mode or get_serving().grpc_mode
        else get_serving().grpc_port
    )
    deployment_info = {
        "disaggregation_bootstrap_port": get_disagg().disaggregation_bootstrap_port,
        "optimistic_pd": get_disagg().optimistic_pd is not None,
        "require_prefill_bootstrap": (
            get_disagg().disaggregation_mode == "prefill"
            and get_disagg().disaggregation_transfer_backend != "fake"
        ),
        "node_rank": get_parallel().node_rank,
        "nnodes": get_parallel().nnodes,
        "dp_size": get_parallel().num_dp_ranks,
        "dp_rank": select_kv_publisher_dp_rank(
            get_parallel().attn_dp_size,
            get_parallel().attn_dp_rank,
            get_parallel().dp_rank,
        ),
        "dist_init_addr": get_parallel().dist_init_addr,
        "base_gpu_id": get_device().base_gpu_id,
        "page_size": get_schedule().page_size,
        "dcp_size": get_parallel().dcp_size,
        "max_running_requests": get_schedule().max_running_requests,
        "max_prefill_tokens": get_schedule().max_prefill_tokens,
        "prefill_warmup_tokens": getattr(scheduler, "prefill_warmup_tokens", 0),
        "enable_dp_attention": get_parallel().attn_dp_size > 1,
        "speculative_algorithm": get_spec().speculative_algorithm,
        "enable_hierarchical_cache": get_memory().enable_hierarchical_cache,
        "hicache_ratio": get_memory().hicache_ratio,
        "hicache_size": get_memory().hicache_size,
        "hicache_write_policy": get_memory().hicache_write_policy,
        # Python's scheduler handshake only computes startup_time after all
        # components have initialized, but the Rust frontend must start earlier
        # to serve the disaggregation bootstrap registry. Read the already-
        # initialized KV publisher directly instead of calling get_init_info()
        # on a partially initialized scheduler.
        "hicache_host_total_tokens": None,
        "kv_event_sources": scheduler.kv_events_publisher.local_kv_event_sources(
            scheduler.page_size * get_parallel().dcp_size
        ),
        "node_listeners": _node_listeners(
            grpc_port=grpc_port, routing_config=routing_config
        ),
        # Reuse the already bound Engine directory; no additional WORLD collective.
        "rust_server_endpoints": [
            {
                "dp_rank": member["global_dp_rank"],
                "endpoint": "http://" + member["http_address"],
            }
            for member in (routing_config or {}).get("dp_listeners", [])
        ],
    }
    if (
        routing_config is None
        and dp_state_config is None
        and get_disagg().disaggregation_mode in ("prefill", "decode")
    ):
        from sglang.srt.rust_server.pd_listeners import listener_directory

        deployment_info["rust_server_endpoints"] = listener_directory(
            deployment_info, get_parallel(), get_serving().host
        )
    # /v1/loads addresses a physical slot in the local file (including ZMQ
    # mirrors). Global DP identity comes from deployment_info above.
    shm_writer = scheduler.load_snapshot_writer
    if not isinstance(shm_writer, ShmLoadSnapshotWriter):
        shm_writer = None
    return ext.ServerArgs(
        routing_config=json.dumps(routing_config)
        if routing_config is not None
        else None,
        dp_state_config=json.dumps(dp_state_config)
        if dp_state_config is not None
        else None,
        model_path=get_model().model_path,
        served_model_name=get_serving().served_model_name,
        tokenizer_path=scheduler.rust_server_tokenizer_path(),
        revision=get_model().revision,
        load_format=get_model().load_format,
        weight_version=get_serving().weight_version,
        host=get_serving().host,
        port=get_serving().port,
        # The shared field is also populated for legacy SMG mode; only forward
        # it when it selects SGLang's native gRPC transport.
        grpc_port=grpc_port,
        log_level=get_observability().log_level,
        log_level_http=get_observability().log_level_http,
        chat_template=get_serving().chat_template,
        tool_call_parser=get_serving().tool_call_parser,
        reasoning_parser=get_serving().reasoning_parser,
        stream_response_default_include_usage=get_serving().stream_response_default_include_usage,
        enable_cache_report=get_serving().enable_cache_report,
        tokenizer_worker_num=get_serving().tokenizer_worker_num,
        dsv41_prompt_encoder=get_serving().dsv41_prompt_encoder,
        rust_chat_prepare_workers=get_serving().rust_chat_prepare_workers,
        rust_tokenizer_workers=get_serving().rust_tokenizer_workers,
        rust_http_workers=get_serving().rust_http_workers,
        rust_prepare_short_capacity=get_serving().rust_prepare_short_capacity,
        rust_prepare_long_capacity=get_serving().rust_prepare_long_capacity,
        rust_prepare_short_bytes=get_serving().rust_prepare_short_bytes,
        rust_prepare_upload_slots=get_serving().rust_prepare_upload_slots,
        rust_prepare_max_bytes=get_serving().rust_prepare_max_bytes,
        rust_prepare_work_bytes=get_serving().rust_prepare_work_bytes,
        rust_prepare_upload_timeout_ms=get_serving().rust_prepare_upload_timeout_ms,
        rust_prepare_queue_timeout_ms=get_serving().rust_prepare_queue_timeout_ms,
        rust_prepare_short_burst=get_serving().rust_prepare_short_burst,
        rust_prepare_long_wait_ms=get_serving().rust_prepare_long_wait_ms,
        detokenizer_worker_num=get_serving().detokenizer_worker_num,
        skip_tokenizer_init=get_serving().skip_tokenizer_init,
        skip_server_warmup=get_serving().skip_server_warmup,
        health_generate_headers=dict(health_generate_headers or {}),
        default_priority_value=(
            get_schedule().default_priority_value
            if get_schedule().enable_priority_scheduling
            else None
        ),
        enable_request_header_overrides=envs.SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES.get(),
        incremental_streaming_output=get_serving().incremental_streaming_output,
        disaggregation_mode=disaggregation_mode,
        model_config=ext.ModelConfig(
            context_len=mc.context_len,
            vocab_size=mc.vocab_size,
            is_multimodal=mc.is_multimodal,
            model_type=getattr(mc.hf_config, "model_type", None),
            # Resolved default sampling params (generation_config.json when
            # `--sampling-defaults model`, {} otherwise). The rust server
            # consumes these for omitted temperature/top_p in chat
            # conversions instead of hard-coding the OpenAI terminal
            # defaults.
            default_sampling_params=ext.DefaultSamplingParams(
                **mc.get_default_sampling_params()
            ),
        ),
        preferred_sampling_params=(
            json.dumps(get_serving().preferred_sampling_params)
            if get_serving().preferred_sampling_params is not None
            else None
        ),
        lora_ids={
            ref.lora_name: ref.lora_id
            for ref in (get_lora().lora_paths or [])
            if ref.lora_name is not None
        },
        enable_strict_thinking=get_serving().enable_strict_thinking,
        limit_mm_data_per_request=get_mm().limit_mm_data_per_request or {},
        allowed_media_domains=list(get_mm().allowed_media_domains),
        media_url_max_file_size_mb=get_mm().media_url_max_file_size_mb,
        allow_auto_truncate=get_serving().allow_auto_truncate,
        enable_return_hidden_states=sa.enable_return_hidden_states,
        # Not a `server_args` field: `TokenizerManager` derives it, and the
        # rust ingress needs the same number for its total-token check.
        num_reserved_tokens=compute_num_reserved_tokens(),
        bos_token_id=getattr(scheduler.tokenizer, "bos_token_id", None),
        default_chat_template_kwargs=json.dumps(
            get_serving().default_chat_template_kwargs or {}
        ),
        utility_workers=envs.SGLANG_RUST_UTILITY_WORKERS.get(),
        utility_capacity=envs.SGLANG_RUST_UTILITY_CAPACITY.get(),
        tokenizer_model_max_length=_tokenizer_model_max_length(
            scheduler.tokenizer, mc.context_len
        ),
        # Launch-time facts Python's /server_info reports from
        # scheduler_info / the package — stamped here so the rust endpoint
        # can serve them statically (no scheduler round-trip).
        version=__version__,
        max_total_num_tokens=scheduler.max_total_num_tokens,
        deployment_info=json.dumps(deployment_info),
        launch_server_info=_launch_server_info(scheduler),
        load_snapshot_path=shm_writer.path if shm_writer else None,
        load_snapshot_dp_size=shm_writer.slot_count if shm_writer else 0,
        load_snapshot_dp_rank=shm_writer.slot_index if shm_writer else 0,
        accelerator=_accelerator_name(),
        num_accelerators=_num_accelerators_per_dp_rank(),
        # Every process writes its prometheus_client samples under this
        # directory (set before the schedulers start); `/metrics` merges them.
        metrics=(
            ext.MetricsConfig(multiproc_dir=os.environ["PROMETHEUS_MULTIPROC_DIR"])
            if get_observability().enable_metrics
            else None
        ),
    )


def _node_listeners(
    *, grpc_port: Optional[int], routing_config: Optional[dict] = None
) -> List[Dict[str, Any]]:
    """Community api.v1 node-local table; v2 uses its bound startup directory."""
    if routing_config is not None:
        own = urlsplit("http://" + routing_config["identity"]["http_address"])
        listeners = []
        for member in routing_config["dp_listeners"]:
            http = urlsplit("http://" + member["http_address"])
            if http.hostname != own.hostname:
                continue
            grpc = urlsplit("http://" + member["grpc_address"])
            listeners.append(
                dict(
                    port_offset=http.port - get_serving().port,
                    dp_rank=member["global_dp_rank"],
                    http_port=http.port,
                    grpc_port=grpc.port,
                )
            )
        return sorted(listeners, key=lambda item: item["port_offset"])

    # #46637: every attention-group leader on this node, including plain DP.
    parallel = get_parallel()
    nnodes_per_tp_group = max(parallel.nnodes // parallel.pp_size, 1)
    tp_size_per_node = parallel.tp_size // nnodes_per_tp_group
    first_tp_rank = tp_size_per_node * (parallel.node_rank % nnodes_per_tp_group)
    dp_group_width = parallel.attn_tp_size * parallel.attn_cp_size
    leaders = [
        tp
        for tp in range(first_tp_rank, first_tp_rank + tp_size_per_node)
        if tp % dp_group_width == 0
    ]
    replicas = (
        range(parallel.dp_size)
        if not parallel.attn_dp_enabled and parallel.dp_size > 1
        else [parallel.dp_rank]
    )
    ranks = [
        select_kv_publisher_dp_rank(
            parallel.attn_dp_size, tp // dp_group_width, replica
        )
        for replica in replicas
        for tp in leaders
    ]
    return [
        dict(
            port_offset=offset,
            dp_rank=rank,
            http_port=get_serving().port + offset,
            grpc_port=None if grpc_port is None else grpc_port + offset,
        )
        for offset, rank in enumerate(ranks)
    ]


def _launch_server_info(scheduler: Scheduler) -> str:
    """The `/server_info` fields Python's HTTP server reports that are fixed
    at launch, as a JSON object: the resolved `server_args`,
    `launch_command`, `kv_events`, and the scheduler's init info less what is
    only known once initialization finishes (`startup_time`, which the Rust
    server reports per request, and the gRPC `kv_event_sources`). Watermark
    secrets are redacted as Python's HTTP and gRPC frontends redact them."""
    scheduler_info = {
        "status": "ready",
        "max_total_num_tokens": scheduler.max_total_num_tokens,
        "max_req_input_len": scheduler.max_req_input_len,
    }
    info = msgspec_to_builtins(
        redact_watermark_secrets(
            build_server_info(scheduler.server_args, scheduler_info)
        )
    )
    # Discovery needs the effective limit even when --context-length was omitted.
    # Keep the launch override separate from the public serving capacity.
    info["configured_context_length"] = info.get("context_length")
    info["context_length"] = scheduler.model_config.context_len
    # The Rust listener speaks HTTP/1 only, whatever `--enable-http2` says; a
    # router reads this key to pick its protocol.
    info["enable_http2"] = False
    return json.dumps(info, default=str)


def _tokenizer_model_max_length(tokenizer: Any, context_len: int) -> int:
    """`/v1/tokenize`'s `max_model_len`, as `OpenAIServingTokenize` reports
    it: the tokenizer's `model_max_length`, or the context length when that is
    not a 64-bit integer (an unset HF value is a 1e30 sentinel). The Rust
    field is signed, so the bound stops at 2**63."""
    max_model_len = getattr(tokenizer, "model_max_length", -1)
    if isinstance(max_model_len, int) and -(2**63) <= max_model_len < 2**63:
        return max_model_len
    return context_len


def _default_server_core_budget(allowed_core_count: int, mm_workers: int) -> int:
    serving = get_serving()
    prepare = serving.rust_chat_prepare_workers or serving.tokenizer_worker_num
    tokenizer = serving.rust_tokenizer_workers or serving.tokenizer_worker_num
    detokenizer = serving.detokenizer_worker_num
    # Match Rust's disjoint API / preparation / tokenizer / detokenizer sets,
    # plus its two TM routers. The caller still reserves scheduler launch cores.
    api = serving.rust_http_workers
    text_pools = api + prepare + tokenizer + detokenizer + 2
    # Give each utility lane its own CPU when this rank's affinity allows it.
    return min(
        allowed_core_count,
        max(8, mm_workers + 4, text_pools) + 2 * envs.SGLANG_RUST_UTILITY_WORKERS.get(),
    )


def _cpu_quota() -> Optional[float]:
    """Best-effort visible cgroup quota, for diagnostics, never CPU placement.

    The quota is shared with sibling processes; it must not be treated as an
    exclusive per-rank CPU grant. Check v2 ancestors when the mount exposes them.
    """
    quotas = []
    roots = [Path("/sys/fs/cgroup")]
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                root = Path("/sys/fs/cgroup")
                path = root / line[3:].lstrip("/")
                if ".." not in path.parts:
                    while path != root and root in path.parents:
                        roots.append(path)
                        path = path.parent
    except OSError:
        pass
    for root in roots:
        try:
            quota, period = (root / "cpu.max").read_text().split()
            if quota != "max" and int(period) > 0:
                quotas.append(int(quota) / int(period))
        except (OSError, ValueError):
            pass
    try:
        root = Path("/sys/fs/cgroup/cpu")
        quota = int((root / "cpu.cfs_quota_us").read_text())
        period = int((root / "cpu.cfs_period_us").read_text())
        if quota > 0 and period > 0:
            quotas.append(quota / period)
    except (OSError, ValueError):
        pass
    return min(quotas) if quotas else None


def _parse_cpu_list(value: str) -> List[int]:
    cores = set()
    for part in value.strip().split(","):
        bounds = part.split("-")
        first, last = int(bounds[0]), int(bounds[-1])
        if first < 0 or last < first or last - first > 1_000_000:
            raise ValueError("invalid host CPU range")
        cores.update(range(first, last + 1))
    return sorted(cores)


def _listener_cores(allowed, rank, size, numa_nodes=None):
    if numa_nodes is not None and len(numa_nodes) == size:
        try:
            owners = {}
            for node in sorted(set(numa_nodes)):
                cpus = _parse_cpu_list(
                    Path(f"/sys/devices/system/node/node{node}/cpulist").read_text()
                )
                peers = [
                    i for i, candidate in enumerate(numa_nodes) if candidate == node
                ]
                for index, cpu in enumerate(cpus):
                    owners[cpu] = peers[index % len(peers)]
            return [cpu for cpu in allowed if owners.get(cpu) == rank]
        except (OSError, ValueError):
            logger.warning(
                "rust CPU placement cannot read NUMA topology; using global CPU ownership"
            )
    # CPU IDs are a process-independent key even for non-identical affinity
    # masks. A sparse mask that gives a rank too few CPUs fails explicitly.
    return [cpu for cpu in allowed if cpu % size == rank]


def _partition_cores(
    mm_workers: int = 0,
    server_core_budget: Optional[Callable[[int, int], int]] = None,
    *,
    local_rank: int = 0,
    local_world_size: int = 1,
    numa_nodes: Optional[List[int]] = None,
) -> Tuple[Optional[List[int]], Optional[List[int]]]:
    """Split this rank's allowed cores into ``(launch_cores, server_cores)``.

    Pure computation — no affinity is changed here. Both sets are a subset
    of this rank's NUMA-local cores (when affinity/NUMA bind is on), so the
    partition stays NUMA-local. Returns ``(None, None)`` (server runs
    unpinned, confined only by the process affinity) when the platform has
    no affinity API or too few cores to split.
    """
    if not hasattr(os, "sched_getaffinity"):
        return None, None
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except OSError as e:
        logger.warning("rust server: cannot read cpu affinity: %s", e)
        return None, None

    if not 0 <= local_rank < local_world_size:
        raise ValueError("invalid local Rust CPU partition rank")
    # Assign ownership from the common host CPU topology, not each process's
    # position in its own affinity list: partially overlapping masks otherwise
    # assign the same physical CPU to different listeners.
    if local_world_size > 1:
        allowed = _listener_cores(allowed, local_rank, local_world_size, numa_nodes)
        if len(allowed) < 2:
            raise ValueError(
                "Rust CPU partition requires at least two allowed CPUs per local "
                "listener; increase the cpuset or reduce listeners sharing it"
            )

    # Need enough cores to reserve launch cores and still pin the pools.
    if len(allowed) < 2:
        logger.info(
            "rust server: only %d cores allowed; running pools unpinned",
            len(allowed),
        )
        return None, None

    # Keep a small slice for the launch loop; cap at 2 (the event loop is
    # effectively serial) and never take more than a quarter of the cores.
    reserve = max(1, min(2, len(allowed) // 4))
    launch_cores = allowed[:reserve]
    # Bound the pool instead of taking the whole remainder: this rank's
    # allowed cores are usually the entire NUMA node, shared with the sibling
    # TP ranks' processes, so an unbounded mask lets MM preprocessing bursts
    # preempt a sibling's CUDA-launch thread and inflate every rank's forward
    # through the TP collectives. Measured on Qwen3.5-35B TP4 at one 720p
    # image per request: ~20 ms of ViT wall time on the worst sibling, gone
    # once bounded. The budget covers the CPU-hot threads (MM workers, plus
    # the I/O-shaped tokenizer/ingress/egress/api ones that are rarely all hot
    # at once) and leaves the rest of the node to the scheduler ranks.
    pool_budget = (
        server_core_budget(len(allowed), mm_workers)
        if server_core_budget is not None
        else _default_server_core_budget(len(allowed), mm_workers)
    )
    server_cores = allowed[reserve : reserve + pool_budget]
    quota = _cpu_quota()
    if quota is not None and len(server_cores) * local_world_size > quota:
        logger.warning(
            "rust CPU sets expose %d frontend CPUs across %d local peers but "
            "the visible shared cgroup quota is %.2f CPUs; worker counts do not "
            "increase the quota",
            len(server_cores) * local_world_size,
            local_world_size,
            quota,
        )
    logger.info(
        "rust server cores=%s, scheduler launch cores=%s",
        server_cores,
        launch_cores,
    )
    return launch_cores, server_cores
