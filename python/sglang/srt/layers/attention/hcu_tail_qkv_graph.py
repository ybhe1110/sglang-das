# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx938 LL16 query graphs, preserving live KV/prefetch ordering."""

import weakref
from types import SimpleNamespace

import torch

from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput
from sglang.srt.layers.hcu_dsv41_prefill_policy import (
    tail_graph_enabled,
    uniform_ll16_tail,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import hcu_graph_capture_guard

_owners = weakref.WeakSet()
_pools = {}


def _capture(layer, body, device):
    with hcu_graph_capture_guard(get_parallel().tp_group.cpu_group) as can_capture:
        if not can_capture:
            return None
        body()
        if device not in _pools:
            _pools[device] = torch.cuda.graph_pool_handle()
        pool = _pools[device]
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            outputs = body()
    graph.replay()
    _owners.add(layer)
    return graph, outputs


def maybe_prepare_a(layer, x, batch):
    if (
        not layer.is_dsv41
        or layer.use_mega_attention
        or not 21 <= layer.layer_id < 40
        or batch.batch_size != 1
        or batch.contains_mm_inputs()
        or batch.encoder_swa_replay
        or not batch.forward_mode.is_context_parallel_extend()
        # deepep_tail_max_tokens is scoped to MoE and is None in attention.
        # This helper qualifies the live attention geometry independently.
        or x.shape != (16, 5120)
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or torch.cuda.is_current_stream_capturing()
        or not tail_graph_enabled(x.device.index)
    ):
        return None
    parallel = get_parallel()
    if (
        parallel.attn_cp_size != 8
        or parallel.moe_ep_size != 8
        or parallel.tp_group.ranks != parallel.attn_cp_group.ranks
        or parallel.tp_group.ranks != parallel.moe_ep_group.ranks
        or not uniform_ll16_tail(batch.attn_cp_metadata)
    ):
        return None
    entry = getattr(layer, "_hcu_tail_query_a", None)
    if entry is None:
        fixed = torch.empty_like(x)
        fixed.copy_(x)

        def body():
            if layer.fuse_wqa_wkv:
                qkv, _ = layer.wqkv_a(fixed)
                qa = qkv[..., : layer.q_lora_rank]
            else:
                qa, _ = layer.wq_a(fixed)
                qkv = None
            qn, operand = layer._normalize_q_lora(qa)
            return qkv, qn, operand

        captured = _capture(layer, body, x.device.index)
        if captured is None:
            return None
        graph, outputs = captured
        entry = layer._hcu_tail_query_a = SimpleNamespace(
            fixed=fixed, graph=graph, outputs=outputs
        )
    else:
        entry.fixed.copy_(x)
        entry.graph.replay()
    return entry.outputs


def _same_storage(a, b):
    if isinstance(a, Int8PerTokenInput):
        return isinstance(b, Int8PerTokenInput) and all(
            _same_storage(getattr(a, field), getattr(b, field))
            for field in ("x", "q", "scale")
        )
    if isinstance(a, torch.Tensor):
        return (
            isinstance(b, torch.Tensor)
            and a.data_ptr() == b.data_ptr()
            and a.shape == b.shape
            and a.stride() == b.stride()
            and a.device == b.device
            and a.dtype == b.dtype
        )
    return (
        isinstance(a, tuple)
        and isinstance(b, tuple)
        and len(a) == len(b)
        and all(_same_storage(x, y) for x, y in zip(a, b))
    )


def maybe_prepare_b(layer, operand, positions, q_out):
    a = getattr(layer, "_hcu_tail_query_a", None)
    if (
        a is None
        or getattr(layer, "_hcu_tail_query_b_active", False)
        or not _same_storage(operand, a.outputs[2])
        or positions.shape != (16,)
        or positions.dtype != torch.int64
        or positions.device != a.fixed.device
        or not positions.is_contiguous()
        or (q_out is not None and q_out.dtype != torch.bfloat16)
        or (layer.use_mega_attention and q_out is not None)
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    entry = getattr(layer, "_hcu_tail_query_b", None)
    if entry is None:
        pos = torch.empty_like(positions)
        pos.copy_(positions)

        def body():
            layer._hcu_tail_query_b_active = True
            try:
                return layer._compute_q_b(operand, pos)
            finally:
                layer._hcu_tail_query_b_active = False

        captured = _capture(layer, body, pos.device.index)
        if captured is None:
            return None
        graph, output = captured
        entry = layer._hcu_tail_query_b = SimpleNamespace(
            positions=pos, graph=graph, output=output
        )
    else:
        entry.positions.copy_(positions)
        entry.graph.replay()
    q = entry.output
    if q_out is not None:
        q_out.copy_(q)
        q = q_out
    return q


def invalidate_after_profiler():
    if not _owners:
        return
    torch.cuda.synchronize()
    for layer in list(_owners):
        for name in ("_hcu_tail_query_b", "_hcu_tail_query_a"):
            entry = getattr(layer, name, None)
            if entry is not None:
                entry.graph.reset()
                delattr(layer, name)
    _owners.clear()
    _pools.clear()
