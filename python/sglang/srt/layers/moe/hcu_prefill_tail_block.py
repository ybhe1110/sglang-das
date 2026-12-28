# SPDX-License-Identifier: Apache-2.0
"""Capture the fixed output side of a CP8 bounded-tail decoder layer.

The page table, SWA write, indexer, attention and all KV movement stay live.
Only the post-attention projection, mHC, LL16 MoE and next collapse are static.
"""

import logging
import weakref
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.srt.layers.hcu_dsv41_prefill_policy import tail_graph_enabled
from sglang.srt.layers.moe.hcu_prefill_tail_graph import (
    _CAPTURE_FREE_BYTES,
    _low_latency,
    _select_low,
    _supported_hipc,
    _supported_tail_device,
)
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.runtime_context import get_disagg, get_forward, get_parallel
from sglang.srt.utils.common import hcu_graph_capture_guard

logger = logging.getLogger(__name__)
_owners = weakref.WeakSet()
_pools = {}


def _admit(device, low):
    from sglang.srt.layers.moe.ep_moe.layer import _use_w4a8_masked_hipc

    supported = (
        _use_w4a8_masked_hipc
        and _supported_hipc()
        and _supported_tail_device(device)
        and low.num_max_dispatch_tokens_per_rank >= 16
    )
    vote = torch.tensor(
        [int(supported), torch.cuda.mem_get_info(device)[0]], dtype=torch.int64,
        device="cpu",
    )
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
    return bool(vote[0]) and vote[1].item() >= _CAPTURE_FREE_BYTES + (128 << 20)


def maybe_run(layer, state, positions, batch):
    """On a miss the layer must still be completely unexecuted."""
    module = layer.mlp
    attn = layer.self_attn
    cp = batch.attn_cp_metadata
    if (
        not batch.forward_mode.is_context_parallel_extend()
        or batch.batch_size != 1
        or not 21 <= module.layer_id < 40
        or module.num_experts != 512
        or cp is None
        or tuple(cp.per_rank_actual_token) != (16,) * 8
        or tuple(cp.per_rank_logical_token) != (16,) * 8
        or not isinstance(state.streams, torch.Tensor)
        or state.stats is not None
        or state.residual.shape != (16, 4, 5120)
        or state.residual.dtype != torch.bfloat16
        or positions.shape != (16,)
        or positions.dtype != torch.int64
        or attn.attn_tp_size != 1
        or not attn.is_dsv41
        or attn.use_mega_attention
        or not attn.wo_a_int8
        or attn.accepts_mxfp8_swizzled_input()
        or get_parallel().attn_dp_size != 1
        or get_disagg().disaggregation_mode != "prefill"
        or get_forward().dsv41_tail_graph_runner is not None
        or get_forward().sp_active
        or batch.contains_mm_inputs()
        or batch.encoder_swa_replay
        or not tail_graph_enabled(positions.device)
        or torch.cuda.is_current_stream_capturing()
        or isinstance(state.input, mhc.HcQuantized)
    ):
        return None
    entry = getattr(layer, "_hcu_ll16_block", None)
    if entry is False:
        return None
    x = mhc.combine(layer.attn_hc, state)
    with get_forward().scoped(deepep_tail_max_tokens=16):
        low = _select_low(module, x, batch)
    if low is None:
        return None
    device = x.device.index
    if entry is None and not _admit(device, low):
        layer._hcu_ll16_block = False
        logger.warning("LL16 block disabled on all peers at layer=%s", module.layer_id)
        return None

    # All ranks have chosen the same collective path. Never replay an attention
    # compiled for an earlier request's pages or redo an SWA write on a miss.
    with attn.maybe_use_decode_attn_tp(batch):
        raw = attn(x=x, positions=positions, forward_batch=batch, defer_tail_wo=True)
    count = batch.moe_num_token_non_padded()
    if count is not None and (count.numel() != 1 or count.device != x.device):
        raise RuntimeError("LL16 block requires a scalar live count on the input device")
    sources = (raw, state.residual, positions, count)
    with _low_latency(module, low):
        if entry is None:
            entry = _capture(layer, device, sources, batch.forward_mode)
            if entry.graph is not None:
                layer._hcu_ll16_block = entry
                _owners.add(layer)
        else:
            _refresh(entry.inputs, sources)
            entry.graph.replay()
    # The caller releases its HcState. Never return the captured wrapper itself.
    residual, pre, normed = entry.outputs
    return mhc.HcState(
        residual, pre, mhc.HcNormed(normed) if normed is not None else None
    )


def _refresh(inputs, sources):
    for target, live in zip(inputs, sources):
        if target is None and live is None:
            continue
        if (
            target is None or live is None or target.shape != live.shape
            or target.device != live.device or target.dtype != live.dtype
        ):
            raise RuntimeError("LL16 block input layout changed")
        target.copy_(live)


def _capture(layer, device, sources, mode):
    module = layer.mlp
    attn = layer.self_attn
    static = tuple(x.contiguous().clone() if x is not None else None for x in sources)
    o, residual, pos, live_count = static
    batch = SimpleNamespace(
        forward_mode=mode,
        hcu_moe_valid_token_mask=None,
        contains_image_inputs=lambda: False,
        moe_num_token_non_padded=lambda: live_count,
    )
    next_layer = layer._next_layer

    def body():
        y = attn._project_attention_output(o, pos, batch, None, None, False)
        mid = mhc.run_attn_post(
            layer.attn_hc, y, residual, stats_stream=None,
            next=layer.local_boundary, world_size=1, mode=mode,
        )
        x = mhc.combine(layer.ffn_hc, mid)
        with get_forward().scoped(
            deepep_tail_max_tokens=16, mlp_reduce_scatter=True, defer_moe_finalize=False
        ):
            out = module.forward_deepep(x, batch, input_ids_global=None)
        final = mhc.run_moe_post(
            layer.ffn_hc, out, mid.residual, stats_stream=None,
            next=None, world_size=module.tp_size, precomputed=mid.stats, mode=mode,
        ).materialized(layer.hc_cfg)
        normed = None
        if next_layer is not None and module.layer_id < 39:
            normed = mhc.combine(next_layer.attn_hc, final)
        return final.residual, final.pre, normed

    with hcu_graph_capture_guard(get_parallel().tp_group.cpu_group) as can_capture:
        if not can_capture:
            # Attention has already written live KV. Finish this layer once,
            # without caching the eager result or restarting attention.
            return SimpleNamespace(graph=None, outputs=body())
        # Some unfused inverse-RoPE paths update the input in place.
        reference = tuple(x.clone() if x is not None else None for x in body())
        _refresh(static, sources)
        if device not in _pools:
            _pools[device] = torch.cuda.graph_pool_handle()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=_pools[device]):
            outputs = body()
    _refresh(static, sources)
    graph.replay()
    equal = all(
        (x is None and y is None) or (x is not None and torch.equal(x, y))
        for x, y in zip(outputs, reference)
    )
    matches = torch.tensor(int(equal), device="cpu", dtype=torch.int32)
    dist.all_reduce(matches, op=dist.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
    if not matches.item():
        raise RuntimeError(f"LL16 block failed eager equality at layer {module.layer_id}")
    return SimpleNamespace(inputs=static, graph=graph, outputs=outputs)


def invalidate_after_profiler():
    # The caller has already synchronized the device and EP group.
    for layer in list(_owners):
        entry = getattr(layer, "_hcu_ll16_block", None)
        if entry:
            entry.graph.reset()
            del layer._hcu_ll16_block
    _owners.clear()
    _pools.clear()
