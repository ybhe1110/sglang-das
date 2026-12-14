"""Framework orchestration for the LightOp Prefill EP8 combine."""

import torch


def run_w4a8_moe_with_int8_combine(
    output: torch.Tensor,
    l1,
    l2,
    sym,
    *,
    activation_clamp: float,
    routed_scaling_factor: float = 1.0,
    shared_output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run MegaMoE dispatch, grouped GEMMs and per-token LightOp INT8 combine."""
    from lightop.activation import fuse_silu_mul_clamp_quant_ep
    from lightop.communication import MoeInt8Combine
    from megamoe.dcu_megamoe_opt import w4a8_ext
    from megamoe.dcu_megamoe_opt.K3_fused.k3_fused import rank_barrier
    from megamoe.w4a8 import grouped_gemm

    ranks, rank = sym.group.size(), sym.group.rank()
    cap, topk, hidden = sym.num_max_tokens_per_rank, sym.num_topk, sym.hidden
    intermediate = sym.intermediate_hidden
    local_experts = sym.num_experts // ranks
    args = (ranks, sym.num_experts, cap, topk, hidden, rank)
    rows = (ranks * cap * topk + local_experts * 63 + 63) // 64 * 64
    key = (rows, hidden, intermediate)
    if getattr(sym, "_w4a8_workspace", None) is None or sym._w4a8_workspace[0] != key:
        device = output.device
        routes = torch.empty(rows, device=device, dtype=torch.int32)
        indices = torch.empty_like(routes)
        qs = torch.empty(
            rows * max(hidden, intermediate), device=device, dtype=torch.int8
        )
        ys = torch.empty(
            rows * max(2 * intermediate, hidden), device=device, dtype=torch.bfloat16
        )
        scales = torch.empty(rows, device=device, dtype=torch.float32)
        sym._w4a8_workspace = (
            key,
            routes,
            indices,
            qs[: rows * hidden].view(rows, hidden),
            scales,
            ys[: rows * 2 * intermediate].view(rows, 2 * intermediate),
            qs[: rows * intermediate].view(rows, intermediate),
            scales.view(rows, 1),
            ys[: rows * hidden].view(rows, hidden),
        )
    if not hasattr(sym, "_lightop_moe_int8_combine"):
        sym._lightop_moe_int8_combine = MoeInt8Combine(
            sym.group,
            cap,
            hidden,
            output.device,
            per_token=True,
        )
    if getattr(sym, "_w4a8_inverse", None) is None:
        sym._w4a8_inverse = torch.empty(
            ranks * cap * topk, device=output.device, dtype=torch.int32
        )
        sym._w4a8_route_weights = torch.empty_like(
            sym._w4a8_inverse, dtype=torch.float32
        )
    inverse, weights = sym._w4a8_inverse, sym._w4a8_route_weights
    _, routes, indices, x, scales, gate, act, act_scales, down = sym._w4a8_workspace

    # The start barrier also retires the preceding invocation's reads before
    # any rank can overwrite another rank's combine slots.
    inverse.fill_(-1)
    rank_barrier(sym, rank_idx=rank, num_ranks=ranks, graph_max_tokens=output.shape[0])
    offsets = w4a8_ext.count_routes(sym.buffer, *args, 64)
    sym._w4a8_active_rows = offsets[-1:]
    w4a8_ext.gather_routes(
        sym.buffer, offsets, routes, indices, x, scales, *args, True, inverse, weights
    )
    grouped_gemm((x, scales), l1, gate, indices)
    activation_grid = 8192 if output.shape[0] >= 3072 else 4096
    fuse_silu_mul_clamp_quant_ep(
        gate.unsqueeze(0),
        float(activation_clamp),
        sym._w4a8_active_rows,
        expect_m=min(rows, activation_grid),
        output=act.unsqueeze(0),
        scales=act_scales.unsqueeze(0),
    )
    grouped_gemm((act, act_scales), l2, down, indices)
    return sym._lightop_moe_int8_combine.combine(
        inverse,
        weights,
        down,
        sym.topk_idx,
        output,
        local_experts=local_experts,
        topk=topk,
        routed_scaling_factor=routed_scaling_factor,
        shared_output=shared_output,
    )
