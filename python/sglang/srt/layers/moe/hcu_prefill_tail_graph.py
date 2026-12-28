# SPDX-License-Identifier: Apache-2.0
"""Capture the Unified LL16 MoE path for a single CP8 bounded-tail request."""

import logging
import weakref
from contextlib import contextmanager
from functools import lru_cache
from types import SimpleNamespace

import torch
import torch.distributed as dist
from sglang.srt.environ import envs
from sglang.srt.layers.hcu_dsv41_prefill_policy import (
    accepts_gemm_keyword,
    gfx938_prefill_enabled,
    prefill_graph_width,
    tail_graph_device_supported,
    tail_graph_enabled,
)
from sglang.srt.models.deepseek_common.amd.deepseek_v2_hip_moe import batch_has_images
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel
from sglang.srt.utils.common import hcu_graph_capture_guard

logger = logging.getLogger(__name__)

_TAIL_ROWS = 16
# The routed gate, down and quantized activations alone need about 129 MiB.
# Keep room for warmup and captured scratch, in addition to the model/KV pools.
_CAPTURE_FREE_BYTES = 256 << 20
_pools = {}
_inputs = {}
_graph_owners = weakref.WeakSet()


@lru_cache(None)
def _supported_tail_device(device):
    props = torch.cuda.get_device_properties(device)
    return tail_graph_device_supported(
        props.gcnArchName,
        props.multi_processor_count,
        gfx938_prefill_enabled(),
        envs.SGLANG_HCU_DSV41_GFX938_TAIL_GRAPH.get(),
        envs.SGLANG_HCU_DSV41_UNIFIED_PREFILL.get(),
    )


@lru_cache(maxsize=1)
def _supported_hipc():
    try:
        from deepgemm import m_grouped_w4a8_gemm_nt_masked_hipc
    except ImportError:
        return False
    return accepts_gemm_keyword(m_grouped_w4a8_gemm_nt_masked_hipc, "config")


@contextmanager
def _low_latency(module, dispatcher):
    capacity = dispatcher.num_max_dispatch_tokens_per_rank
    module._tail_graph_active = True
    module.experts._hcu_unified_tail_graph_active = True
    dispatcher.num_max_dispatch_tokens_per_rank = _TAIL_ROWS
    try:
        # Replay bypasses the Python dispatcher. Restore its LL buffer layout
        # after earlier normal-mode traffic and before issuing the graph.
        dispatcher._get_buffer()
        yield
    finally:
        dispatcher.num_max_dispatch_tokens_per_rank = capacity
        module.experts._hcu_unified_tail_graph_active = False
        module._tail_graph_active = False


def _select_low(module, x, forward_batch):
    if (
        getattr(module, "_tail_graph_active", False)
        or getattr(module, "_hcu_normal_graph_active", False)
        or forward_batch is None
        or not forward_batch.forward_mode.is_context_parallel_extend()
        or forward_batch.batch_size != 1
        or get_forward().deepep_tail_max_tokens != _TAIL_ROWS
        or not 21 <= module.layer_id < 40
        or getattr(module, "is_nextn", False)
        or getattr(module, "is_hash", False)
        or not getattr(module.gate, "is_deepseek_v4", False)
        or (
            module.gate.e_score_correction_bias_vl is not None
            and (
                not tail_graph_enabled(x.device)
                or batch_has_images(forward_batch)
            )
        )
        or not prefill_graph_width(module.num_experts, x.device.index)
        or not getattr(module.experts, "use_hcu_w4a8_reference", False)
        or getattr(module, "_shared_expert_input_quant_args", None) is not None
        or forward_batch.hcu_moe_valid_token_mask is not None
        or x.shape != (_TAIL_ROWS, 5120)
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    parallel = get_parallel()
    if (
        parallel.attn_cp_size != 8
        or parallel.moe_ep_size != 8
        or parallel.tp_group.ranks != parallel.attn_cp_group.ranks
        or parallel.tp_group.ranks != parallel.moe_ep_group.ranks
        or get_exec().moe.enable_eplb
    ):
        return None
    inners = getattr(module.experts.dispatcher, "_inners", ())
    if len(inners) != 1 or not inners[0].deepep_mode.is_auto():
        return None
    low = inners[0]._low_latency_dispatcher
    if low.router_topk != 6 or not low.quant_config.get(
        "hcu_w4a8_int8_dispatch", False
    ):
        return None
    return low


def maybe_forward(module, x, forward_batch):
    low = _select_low(module, x, forward_batch)
    if low is None:
        return None
    parallel = get_parallel()
    entry = getattr(module, "_hcu_unified_tail_graph_entry", None)
    if entry is False:
        return None
    count = forward_batch.moe_num_token_non_padded()
    if count is not None and (count.device != x.device or count.numel() != 1):
        raise RuntimeError("Unified tail MoE Graph requires a device scalar live count")

    if entry is None:
        from sglang.srt.layers.moe.ep_moe.layer import _use_w4a8_masked_hipc

        supported = (
            _use_w4a8_masked_hipc
            and _supported_hipc()
            and _supported_tail_device(x.device.index)
            and low.num_max_dispatch_tokens_per_rank >= _TAIL_ROWS
        )
        # A rank must not enter capture while a peer takes the eager collective.
        readiness = torch.tensor(
            (int(supported), torch.cuda.mem_get_info(x.device)[0]),
            dtype=torch.int64,
            device="cpu",
        )
        dist.all_reduce(
            readiness, op=dist.ReduceOp.MIN, group=parallel.tp_group.cpu_group
        )
        all_supported, min_free_bytes = readiness.tolist()
        if not all_supported or min_free_bytes < _CAPTURE_FREE_BYTES:
            module._hcu_unified_tail_graph_entry = False
            logger.warning(
                "Unified Prefill tail layer %s uses eager MoE: "
                "LL16 supported across ranks=%s, minimum free MiB=%s",
                module.layer_id,
                bool(all_supported),
                min_free_bytes >> 20,
            )
            return None

    device = x.device.index
    if device not in _inputs:
        _inputs[device] = torch.empty_like(x)
        _pools[device] = torch.cuda.graph_pool_handle()
    fixed = _inputs[device]
    fixed.copy_(x)
    with _low_latency(module, low):
        if entry is None:
            static_count = count.clone() if count is not None else None
            batch = SimpleNamespace(
                forward_mode=forward_batch.forward_mode,
                hcu_moe_valid_token_mask=None,
                contains_image_inputs=lambda: False,
                moe_num_token_non_padded=lambda: static_count,
            )

            def original():
                return module.forward_deepep(fixed, batch, input_ids_global=None)

            with hcu_graph_capture_guard(parallel.tp_group.cpu_group) as can_capture:
                if not can_capture:
                    return None
                original()
                reference = original().clone()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=_pools[device]):
                    output = original()
            graph.replay()
            matches = torch.tensor(
                int(torch.equal(output, reference)), dtype=torch.int32, device="cpu"
            )
            dist.all_reduce(
                matches, op=dist.ReduceOp.MIN, group=parallel.tp_group.cpu_group
            )
            if not matches.item():
                raise RuntimeError(
                    "Unified LL16 tail MoE Graph differs from LL16 eager"
                )
            entry = module._hcu_unified_tail_graph_entry = SimpleNamespace(
                graph=graph, output=output, count=static_count
            )
            if tail_graph_enabled(x.device):
                _graph_owners.add(module)
            logger.info(
                "Unified Prefill tail MoE Graph captured layer=%s, LL16, mode=1162",
                module.layer_id,
            )
        else:
            if (count is None) != (entry.count is None):
                raise RuntimeError("Unified tail MoE Graph live-count contract changed")
            if count is not None:
                entry.count.copy_(count)
            entry.graph.replay()
    return entry.output


def invalidate_after_profiler():
    """Recapture opt-in gfx938 LL16 graphs after the profiler releases resources."""
    if not envs.SGLANG_HCU_DSV41_GFX938_TAIL_GRAPH.get():
        return
    parallel = get_parallel()
    torch.cuda.synchronize()
    parallel.moe_ep_group.barrier()
    if envs.SGLANG_HCU_DSV41_TAIL_BLOCK_GRAPH.get():
        from sglang.srt.layers.moe import hcu_prefill_tail_block

        hcu_prefill_tail_block.invalidate_after_profiler()
    for module in list(_graph_owners):
        entry = getattr(module, "_hcu_unified_tail_graph_entry", None)
        if entry is not None and entry is not False:
            entry.graph.reset()
            del module._hcu_unified_tail_graph_entry
    _graph_owners.clear()
    _inputs.clear()
    _pools.clear()
