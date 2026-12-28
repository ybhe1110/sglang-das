"""Humming Native MegaMoE for DeepSeek V4.1 target and DSpark decode."""

import logging
import socket
from functools import lru_cache

import torch
import torch.distributed as dist
from humming.ops.hip_megamoe import HummingMegaMoEPool, MoESpec

from sglang.srt.environ import envs
from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput
from sglang.srt.layers.moe.humming_native import _expert_weights, _swiglu_limit
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _decode_pool(group, control_group, device):
    # The target and draft execute serially and can share the arena and epoch.
    return HummingMegaMoEPool(group, device, control_group=control_group)


@lru_cache(maxsize=None)
def _decode_plan(pool, spec):
    plan = pool.get_decode_plan(spec)
    if plan.rank == 0:
        logger.info("Humming Native MegaMoE Decode active: %s", spec)
    return plan


def _bind_decode(moe, device, routed_scale):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up Humming Native Decode before graph capture")

    ep = get_parallel().moe_ep_group
    spec = MoESpec(
        ep_size=moe.ep_size,
        num_experts=moe.num_experts,
        topk=moe.top_k,
        hidden=moe.config.hidden_size,
        inter=moe.config.moe_intermediate_size,
        capacity=envs.SGLANG_HCU_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK.get(),
    )
    # Check every layer before its first IPC signal. A rank-local exception
    # after peers have entered the barrier would strand their GPU queues.
    placement = getattr(moe, "dspark_logical_to_physical", None)
    error = limit = route_map = None
    try:
        if placement is not None:
            # TopK uses -1 to mark padding. Reserve a final sentinel entry
            # so the graph can remap IDs without changing weights or ties.
            route_map = torch.tensor((*placement, -1), dtype=torch.int64, device=device)
        spec.validate()
        if not getattr(moe.experts, "_hcu_humming_w4a8", False):
            raise ValueError("Expected W4A8 N32 expert weights")
        w13, _, w2, _ = _expert_weights(moe.experts)
        if w13.shape != spec.w13_n32_shape or w2.shape != spec.w2_n32_shape:
            raise ValueError(f"Unexpected panels {w13.shape}, {w2.shape} for {spec}")
        if w13.device != device:
            raise ValueError(f"Expected expert weights on {device}, got {w13.device}")
        limit = _swiglu_limit(moe)
    except (ValueError, RuntimeError, AttributeError) as exc:
        error = str(exc)

    with torch.inference_mode(False):
        signature = (
            socket.gethostname(),
            moe.layer_id,
            moe.is_nextn,
            spec,
            limit,
            routed_scale,
            placement,
        )
        peers = [None] * ep.world_size
        dist.all_gather_object(peers, (signature, error), group=ep.cpu_group)
        if any(peer != (signature, None) for peer in peers):
            raise RuntimeError(f"Incompatible Humming Native Decode ranks: {peers}")
        pool = _decode_pool(ep.device_group, ep.cpu_group, device)
        return _decode_plan(pool, spec), limit, route_map


def _max_rows(forward_batch, rows, plan):
    # Independent DP buckets may have different sizes on replay. They must
    # each advance a single IPC epoch, with no host collective in the graph.
    if get_is_capture_mode() or torch.cuda.is_current_stream_capturing():
        if rows > plan.capacity:
            raise ValueError(
                f"Decode graph needs {rows} token rows per rank, "
                f"but the Humming MegaMoE capacity is {plan.capacity}. "
                f"Set {envs.SGLANG_HCU_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK.name} "
                f"to at least {rows}."
            )
        return rows
    counts = getattr(forward_batch, "global_num_tokens_padded_cpu", None)
    # DP attention with a sharded LM head can publish local-only counts.
    if counts and len(counts) == plan.spec.ep_size:
        return max(counts)
    with torch.inference_mode(False):
        # Only eager batches without a full EP count vector need this MAX.
        # Humming chooses shared memory or the control group for all peers.
        reduce_rows = getattr(plan.arena, "all_reduce_int64", None)
        if reduce_rows is not None:
            return reduce_rows(rows, op_is_max=True)
        # Older Humming arenas expose only the CPU control group.
        bound = torch.tensor(rows, device="cpu", dtype=torch.int64)
        dist.all_reduce(bound, op=dist.ReduceOp.MAX, group=plan.arena.control_group)
        return bound.item()


def run_native_decode(
    moe, hidden_states, topk_output, forward_batch, *, routed_scaling_factor
):
    state = getattr(moe, "_humming_decode_state", None)
    if state is None:
        state = _bind_decode(moe, hidden_states.device, routed_scaling_factor)
        moe._humming_decode_state = state
    plan, limit, route_map = state
    ids = topk_output.topk_ids
    if route_map is not None:
        ids = route_map[ids]
    w13, s13, w2, s2 = _expert_weights(moe.experts)
    rows = hidden_states.shape[0]
    max_rows = _max_rows(forward_batch, rows, plan)
    operand = getattr(hidden_states, "_hip_mxfp8_operand", None)
    prequantized = isinstance(operand, Int8PerTokenInput)
    shared = getattr(moe, "shared_experts", None)
    reuse_input = (
        shared is not None
        and shared.is_replicated
        and getattr(
            shared.gate_up_proj.quant_method, "supports_prequantized_input", False
        )
        and moe._shared_expert_input_quant_args is None
    )
    output = torch.empty_like(hidden_states, memory_format=torch.contiguous_format)

    # A larger verify batch may span multiple slots. Every EP rank advances
    # the same number of epochs, including ranks with no local rows left.
    shared_error = None
    for start in range(0, max(1, max_rows), plan.capacity):
        part = slice(start, start + plan.capacity)
        x = hidden_states[part]
        plan.prepare_split_phase(
            x.shape[0],
            (w13, s13),
            (w2, s2),
            out=output[part],
            routed_scale=routed_scaling_factor,
            activation_limit=limit,
        )
        q, scale = plan.stage_and_signal(
            x,
            ids[part],
            topk_output.topk_weights[part],
            x_q=operand.q[part] if prequantized else None,
            x_scale=operand.scale[part] if prequantized else None,
            want_shared_q=reuse_input,
        )
        shared_out = None
        dispatch_args = {}
        if shared is not None and x.shape[0] and shared_error is None:
            # After signaling, a Python error must not strand peers waiting
            # for the return barrier. Drain the remaining slots before raising.
            try:
                operand_q = Int8PerTokenInput(x, q, scale) if reuse_input else None
                overlap = getattr(plan, "overlap_shared", None)
                if overlap is None:
                    shared_out = moe._forward_shared_experts(
                        x, pre_quant_input=operand_q
                    )
                else:
                    with overlap(x.shape[0]) as ticket:
                        dispatch_args["dispatched"] = ticket
                        shared_out = moe._forward_shared_experts(
                            x, pre_quant_input=operand_q
                        )
            except BaseException as exc:
                shared_error = exc
        plan.dispatch_compute_combine(
            x.shape[0],
            (w13, s13),
            (w2, s2),
            shared_out=shared_out,
            out=output[part],
            routed_scale=routed_scaling_factor,
            activation_limit=limit,
            wait_phase0=True,
            **dispatch_args,
        )
    if shared_error is not None:
        raise shared_error
    return output
