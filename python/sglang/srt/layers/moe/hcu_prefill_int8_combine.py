"""Framework orchestration for the LightOp Prefill EP8 combine."""

import os

import torch
import triton
import triton.language as tl

from sglang.srt.distributed.device_communicators.hcu_prefill_ipc import (
    BufferSpec,
    prepare_buffers,
    require_active_ipc,
)
from sglang.srt.environ import envs
from sglang.srt.utils import hcu_prefill_memory


def _ensure_w4a8_workspace(sym, rows, hidden, intermediate, device, arena=None):
    key = (rows, hidden, intermediate)
    size = rows * max(2 * intermediate, hidden)
    if arena is not None and size * 2 > arena.storage.numel():
        arena = None
    # Keep private/captured workspaces separate from leased eager views.
    owner = arena if arena is not None else sym
    if getattr(owner, "_w4a8_workspace", None) is None or owner._w4a8_workspace[0] != key:
        if hcu_prefill_memory.trace:
            hcu_prefill_memory.trace.record(
                "moe_workspace_before", cap=sym.num_max_tokens_per_rank, rows=rows
            )
        routes = torch.empty(rows, device=device, dtype=torch.int32)
        indices = torch.empty_like(routes)
        x, gate, act, down = _w4a8_scratch(rows, hidden, intermediate, device, arena)
        scales = torch.empty(rows, device=device, dtype=torch.float32)
        if hcu_prefill_memory.trace:
            qsize = max(rows * hidden, rows * intermediate)
            hcu_prefill_memory.trace.record(
                "moe_workspace_after",
                cap=sym.num_max_tokens_per_rank,
                size=sum(t.nbytes for t in (routes, indices, scales))
                + qsize
                + size * 2,
            )
        owner._w4a8_workspace = (
            key, routes, indices, x, scales, gate, act, scales.view(rows, 1), down,
        )
    return owner


def uses_groupwise_combine(use_humming):
    return bool(
        use_humming
        or envs.SGLANG_HCU_PREFILL_W4A8_SWIGLU_LIBRARY.get()
        or envs.SGLANG_DSV41_PREFILL_MOE_COMBINE_SKIP_INVALID.get()
    )


def int8_buffer_spec(cap, hidden, groupwise):
    library = envs.SGLANG_HCU_PREFILL_CP_IPC_BARRIER_LIBRARY.get() if groupwise else ""
    tiles = hidden // 256 if groupwise else 1
    return BufferSpec(
        "moe_groupwise" if groupwise else "moe_per_token",
        8 * cap * (hidden + tiles * 4),
        peer_sync=not groupwise or bool(library),
        fine_grained=True,
        barrier_library=library,
    )


def prepare_combine_transports(group, layouts):
    """Bind each (cap, hidden, groupwise) layout to its group-owned buffer."""
    cache = group.hcu_prefill_moe_transports
    specs = {
        key: int8_buffer_spec(*key)
        for key in dict.fromkeys(layouts)
        if key not in cache
    }
    prepare_buffers(group, specs.values())
    for key, spec in specs.items():
        cap, hidden, groupwise = key
        buffer = group.hcu_prefill_ipc[spec]
        cache[key] = Int8RankPartials(buffer, cap, hidden) if groupwise else buffer


def _combine_transport(sym, *, groupwise):
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    group = parallel.moe_ep_group
    if group.device_group is not sym.group or group.world_size != 8 or sym.hidden != 5120:
        raise ValueError("INT8 combine requires the active EP8 group and hidden=5120")
    key = (sym.num_max_tokens_per_rank, sym.hidden, groupwise)
    transport = group.hcu_prefill_moe_transports.get(key)
    if transport is not None:
        return transport
    require_active_ipc(group)
    if group.hcu_prefill_moe_prepared:
        raise RuntimeError(f"INT8 combine layout {key} was not prepared before KV sizing")
    # Other model configurations have no DSV4.1 CP8 initialization hook.
    prepare_combine_transports(group, [key])
    return group.hcu_prefill_moe_transports[key]


def run_w4a8_moe_with_int8_combine(
    output: torch.Tensor,
    l1,
    l2,
    sym,
    *,
    activation_clamp: float,
    routed_scaling_factor: float = 1.0,
    shared_output: torch.Tensor | None = None,
    shared_overlap=None,
    reference_groups=None,
    use_humming: bool = False,
) -> torch.Tensor:
    """Run grouped expert GEMMs and combine their INT8 partials."""
    if (
        uses_groupwise_combine(use_humming)
        or shared_overlap is not None
        or reference_groups is not None
    ):
        return run_w4a8_int8_combine(
            output,
            l1,
            l2,
            sym,
            activation_clamp=activation_clamp,
            routed_scaling_factor=routed_scaling_factor,
            shared_output=shared_output,
            shared_overlap=shared_overlap,
            reference_groups=reference_groups,
            use_humming=use_humming,
        )

    from lightop.activation import fuse_silu_mul_clamp_quant_ep
    from megamoe.dcu_megamoe_opt import w4a8_ext
    from megamoe.dcu_megamoe_opt.K3_fused.k3_fused import rank_barrier
    from megamoe.w4a8 import grouped_gemm

    ranks, rank = sym.group.size(), sym.group.rank()
    cap, topk, hidden = sym.num_max_tokens_per_rank, sym.num_topk, sym.hidden
    intermediate = sym.intermediate_hidden
    local_experts = sym.num_experts // ranks
    args = (ranks, sym.num_experts, cap, topk, hidden, rank)
    rows = (ranks * cap * topk + local_experts * 63 + 63) // 64 * 64
    _ensure_w4a8_workspace(sym, rows, hidden, intermediate, output.device)
    buffer = _combine_transport(sym, groupwise=False)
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
    # LightOp MoeInt8Combine(per_token=True) with pre-exchanged storage.
    buffer.start()
    buffer.combine_send(
        buffer.peers, inverse, weights, down, cap, hidden, rank, topk, 32, 4, True
    )
    buffer.barrier()
    if output.shape[0]:
        buffer.combine_receive(
            buffer.storage.value, sym.topk_idx, output, shared_output,
            routed_scaling_factor, cap, local_experts, topk, 1024, True,
        )
    buffer.finish()
    return output

@triton.jit
def _send_int8_partials(
    peers, inverse, weights, down,
    cap: tl.constexpr, hidden: tl.constexpr, ranks: tl.constexpr,
    rank: tl.constexpr, topk: tl.constexpr, block: tl.constexpr,
    tile_pad: tl.constexpr, skip_invalid_routes: tl.constexpr = False,
):
    origin = (tl.program_id(0) + rank) % ranks
    token = tl.program_id(1)
    tile = tl.program_id(2) * tile_pad + tl.arange(0, tile_pad)
    h = tile[:, None] * block + tl.arange(0, block)[None, :]
    entry = (origin * cap + token) * topk
    live = False
    for slot in tl.static_range(topk):
        live = live | (tl.load(inverse + entry + slot) >= 0)

    if live:
        partial = tl.full((tile_pad, block), 0, tl.float32)
        for slot in tl.static_range(topk):
            row = tl.load(inverse + entry + slot)
            valid = row >= 0
            if skip_invalid_routes:
                if valid:
                    weight = tl.load(weights + entry + slot)
                    value = tl.load(down + row * hidden + h, h < hidden, 0)
                    partial += value.to(tl.float32) * weight
            else:
                weight = tl.load(weights + entry + slot, valid, 0)
                value = tl.load(down + tl.maximum(row, 0) * hidden + h, valid & (h < hidden), 0)
                partial += value.to(tl.float32) * weight
        partial = partial.to(tl.bfloat16).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(partial), 1) / 127.0, 1.0e-20)
        absolute = tl.minimum(tl.floor(tl.abs(partial / scale[:, None]) + 0.5), 127.0)
        quant = tl.where(partial < 0, -absolute, absolute).to(tl.int8)
        base = tl.load(peers + origin)
        values = base.to(tl.pointer_type(tl.int8))
        scales = (base + ranks * cap * hidden).to(tl.pointer_type(tl.float32))
        dst = rank * cap + token
        tl.store(values + dst * hidden + h, quant, h < hidden)
        tl.store(scales + dst * (hidden // block) + tile, scale, tile < hidden // block)


@triton.jit
def _receive_int8_partials(
    local, ids, output, shared_output, routed_scaling_factor,
    cap: tl.constexpr, hidden: tl.constexpr,
    experts_per_rank: tl.constexpr, ranks: tl.constexpr,
    topk: tl.constexpr, block: tl.constexpr, receive_block: tl.constexpr,
    fuse_epilogue: tl.constexpr,
):
    token = tl.program_id(0)
    tile = tl.program_id(1)
    h = tile * receive_block + tl.arange(0, receive_block)
    base = tl.load(local)
    values = base.to(tl.pointer_type(tl.int8))
    scales = (base + ranks * cap * hidden).to(tl.pointer_type(tl.float32))

    # Each contributing physical rank wrote a full partial at its token slot.
    # Read each rank once. The mask excludes unused slots from previous calls.
    mask = 0
    for slot in tl.static_range(topk):
        expert = tl.load(ids + token * topk + slot)
        rank = tl.maximum(expert, 0) // experts_per_rank
        mask |= tl.where(expert >= 0, 1 << rank, 0).to(tl.int32)
    result = tl.full((receive_block,), 0, tl.float32)
    for rank in tl.static_range(ranks):
        dst = rank * cap + token
        live = (mask & (1 << rank)) != 0
        scale = tl.load(scales + dst * (hidden // block) + h // block, live & (h < hidden), 0)
        q = tl.load(values + dst * hidden + h, live & (h < hidden), 0)
        result += q.to(tl.float32) * scale
    result = result.to(tl.bfloat16)
    if fuse_epilogue:
        # Keep the same rounding as the separate BF16 mul_ and add_ launches.
        result = (result.to(tl.float32) * routed_scaling_factor).to(tl.bfloat16)
        shared = tl.load(shared_output + token * hidden + h, h < hidden, 0)
        result = (result.to(tl.float32) + shared.to(tl.float32)).to(tl.bfloat16)
    tl.store(output + token * hidden + h, result, h < hidden)


@triton.jit
def _receive_reference_partials(
    local,
    ids,
    groups,
    output,
    shared,
    scaling,
    cap: tl.constexpr,
    hidden: tl.constexpr,
    experts: tl.constexpr,
    epilogue: tl.constexpr,
    block: tl.constexpr,
):
    token = tl.program_id(0)
    h = tl.program_id(1) * block + tl.arange(0, block)
    e0 = tl.load(ids + token * 6 + 0)
    o0 = tl.maximum(e0, 0).to(tl.int32) // experts
    e1 = tl.load(ids + token * 6 + 1)
    o1 = tl.maximum(e1, 0).to(tl.int32) // experts
    e2 = tl.load(ids + token * 6 + 2)
    o2 = tl.maximum(e2, 0).to(tl.int32) // experts
    e3 = tl.load(ids + token * 6 + 3)
    o3 = tl.maximum(e3, 0).to(tl.int32) // experts
    e4 = tl.load(ids + token * 6 + 4)
    o4 = tl.maximum(e4, 0).to(tl.int32) // experts
    e5 = tl.load(ids + token * 6 + 5)
    o5 = tl.maximum(e5, 0).to(tl.int32) // experts
    g0 = tl.load(groups + tl.maximum(e0, 0), e0 >= 0, -1)
    g1 = tl.load(groups + tl.maximum(e1, 0), e1 >= 0, -1)
    g2 = tl.load(groups + tl.maximum(e2, 0), e2 >= 0, -1)
    g3 = tl.load(groups + tl.maximum(e3, 0), e3 >= 0, -1)
    g4 = tl.load(groups + tl.maximum(e4, 0), e4 >= 0, -1)
    g5 = tl.load(groups + tl.maximum(e5, 0), e5 >= 0, -1)
    base = tl.load(local)
    values = base.to(tl.pointer_type(tl.int8))
    scales = (base + 8 * cap * hidden).to(tl.pointer_type(tl.float32))
    result = tl.full((block,), 0, tl.float32)
    for group in tl.static_range(8):
        owner = tl.where(
            g0 == group,
            o0,
            tl.where(
                g1 == group,
                o1,
                tl.where(
                    g2 == group,
                    o2,
                    tl.where(
                        g3 == group,
                        o3,
                        tl.where(g4 == group, o4, tl.where(g5 == group, o5, -1)),
                    ),
                ),
            ),
        )
        live = owner >= 0
        dst = tl.maximum(owner, 0) * cap + token
        scale = tl.load(
            scales + dst * (hidden // 256) + h // 256, live & (h < hidden), 0
        )
        q = tl.load(values + dst * hidden + h, live & (h < hidden), 0)
        result = tl.fma(q.to(tl.float32), scale, result)
    result = result.to(tl.bfloat16)
    if epilogue:
        result = (result.to(tl.float32) * scaling).to(tl.bfloat16)
        s = tl.load(shared + token * hidden + h, h < hidden, 0)
        result = (result.to(tl.float32) + s.to(tl.float32)).to(tl.bfloat16)
    tl.store(output + token * hidden + h, result, h < hidden)


class Int8RankPartials:
    BLOCK = 256

    def __init__(self, buffer, cap, hidden):
        self.cap, self.hidden = cap, hidden
        self.ranks, self.rank = buffer.group.size(), buffer.rank
        self.tiles = hidden // self.BLOCK
        self.buffer = buffer

    def send(
        self, inverse, weights, down, topk, *, num_warps=4, groups_per_cta=32,
        skip_invalid_routes=False,
    ):
        self.buffer.start()
        _send_int8_partials[(self.ranks, self.cap, triton.cdiv(self.tiles, groups_per_cta))](
            self.buffer.peers, inverse, weights, down,
            self.cap, self.hidden, self.ranks, self.rank, topk, self.BLOCK,
            groups_per_cta, skip_invalid_routes,
            num_warps=num_warps,
        )

    def receive(
        self, ids, output, local_experts, topk, *, receive_block=1024,
        routed_scaling_factor=1.0, shared_output=None, reference_groups=None,
    ):
        if output.shape[0] and reference_groups is not None:
            _receive_reference_partials[(output.shape[0], triton.cdiv(self.hidden, receive_block))](
                self.buffer.local, ids, reference_groups, output, shared_output,
                routed_scaling_factor, self.cap, self.hidden, local_experts,
                shared_output is not None, receive_block, num_warps=4,
            )
        elif output.shape[0]:
            _receive_int8_partials[(output.shape[0], triton.cdiv(self.hidden, receive_block))](
                self.buffer.local, ids, output, shared_output, routed_scaling_factor,
                self.cap, self.hidden, local_experts, self.ranks, topk, self.BLOCK,
                receive_block, shared_output is not None, num_warps=4,
            )
        self.buffer.finish()


def run_w4a8_int8_combine(output, l1, l2, sym, **kwargs):
    if (
        kwargs.get("use_humming")
        and os.getenv("SGLANG_HCU_PREFILL_HUMMING_MOE_ARENA", "1") == "1"
    ):
        from sglang.srt.layers.moe.hcu_prefill_normal_graph import (
            reusable_humming_workspace,
        )

        with reusable_humming_workspace(output, kwargs.get("shared_output"), sym) as arena:
            return _run_w4a8_int8_combine(output, l1, l2, sym, arena=arena, **kwargs)
    return _run_w4a8_int8_combine(output, l1, l2, sym, arena=None, **kwargs)


def _w4a8_scratch(rows, hidden, intermediate, device, arena):
    # W13 reads X and writes gate. Once activation has consumed gate, W2
    # reads act and writes down. X is dead before down overwrites its tail.
    x_size, act_size = rows * hidden, rows * intermediate
    gate_size, down_size = 2 * act_size, x_size
    qsize, size = max(x_size, act_size), max(gate_size, down_size)
    if (
        arena is not None
        and os.getenv("SGLANG_HCU_PREFILL_HUMMING_MOE_INT8_ARENA", "1") == "1"
        and max(x_size + 2 * gate_size, act_size + 2 * down_size)
        <= arena.storage.numel()
    ):
        # Left-align X/act and right-align gate/down. Both GEMMs keep
        # their own inputs and outputs disjoint, including padded rows.
        qs = arena.storage[:qsize]
        ys = arena.storage[-2 * size :].view(torch.bfloat16)
        gate, down = ys[-gate_size:], ys[-down_size:]
    else:
        qs = torch.empty(qsize, device=device, dtype=torch.int8)
        ys = (
            arena.storage[: 2 * size].view(torch.bfloat16)
            if arena is not None
            else torch.empty(size, device=device, dtype=torch.bfloat16)
        )
        gate, down = ys[:gate_size], ys[:down_size]
    return (
        qs[:x_size].view(rows, hidden),
        gate.view(rows, 2 * intermediate),
        qs[:act_size].view(rows, intermediate),
        down.view(rows, hidden),
    )


def _run_w4a8_int8_combine(
    output, l1, l2, sym, *, arena, activation_clamp, routed_scaling_factor=1.0,
    shared_output=None, shared_overlap=None, reference_groups=None, use_humming=False,
):
    """Reuse the MegaMoE W4A8 dispatcher and experts."""
    from megamoe.dcu_megamoe_opt import w4a8_ext
    from megamoe.dcu_megamoe_opt.K3_fused.k3_fused import rank_barrier
    from megamoe.w4a8 import grouped_gemm

    ranks, rank = sym.group.size(), sym.group.rank()
    cap, topk, hidden = sym.num_max_tokens_per_rank, sym.num_topk, sym.hidden
    intermediate = sym.intermediate_hidden
    local_experts = sym.num_experts // ranks
    args = (ranks, sym.num_experts, cap, topk, hidden, rank)
    rows = triton.cdiv(ranks * cap * topk + local_experts * 63, 64) * 64
    owner = _ensure_w4a8_workspace(
        sym, rows, hidden, intermediate, output.device, arena
    )
    partials = _combine_transport(sym, groupwise=True)
    if getattr(sym, "_w4a8_inverse", None) is None:
        sym._w4a8_inverse = torch.empty(ranks * cap * topk, device=output.device, dtype=torch.int32)
        sym._w4a8_route_weights = torch.empty_like(sym._w4a8_inverse, dtype=torch.float32)
    inverse, weights = sym._w4a8_inverse, sym._w4a8_route_weights
    _, routes, indices, x, scales, gate, act, act_scales, down = owner._w4a8_workspace

    # The start barrier also retires the preceding invocation's reads before
    # any rank can overwrite another rank's combine slots.
    if shared_overlap is not None:
        callback, dispatch_stream = shared_overlap
        current_stream = torch.cuda.current_stream(output.device)
        dispatch_stream.wait_stream(current_stream)
        with torch.cuda.stream(dispatch_stream):
            inverse.fill_(-1)
            rank_barrier(sym, rank_idx=rank, num_ranks=ranks, graph_max_tokens=output.shape[0])
            offsets = w4a8_ext.count_routes(sym.buffer, *args, 64)
            sym._w4a8_active_rows = offsets[-1:]
            w4a8_ext.gather_routes(sym.buffer, offsets, routes, indices, x, scales, *args,
                                   True, inverse, weights)
            offsets.record_stream(current_stream)
        dispatch_ready = dispatch_stream.record_event()
        shared_output = callback()
        current_stream.wait_event(dispatch_ready)
    else:
        inverse.fill_(-1)
        rank_barrier(sym, rank_idx=rank, num_ranks=ranks, graph_max_tokens=output.shape[0])
        offsets = w4a8_ext.count_routes(sym.buffer, *args, 64)
        sym._w4a8_active_rows = offsets[-1:]
        w4a8_ext.gather_routes(sym.buffer, offsets, routes, indices, x, scales, *args,
                               True, inverse, weights)
    long_chunk = output.shape[0] >= 3072
    swiglu_library = envs.SGLANG_HCU_PREFILL_W4A8_SWIGLU_LIBRARY.get()
    use_fused_swiglu = (
        use_humming and long_chunk and hidden == 5120 and intermediate == 2304
        and 1 <= local_experts <= 64 and swiglu_library and activation_clamp is not None
        and envs.SGLANG_HCU_PREFILL_W4A8_HUMMING_SWIGLU_FUSION.get()
    )
    if use_fused_swiglu:
        from humming.jit.hip import device_arch, device_cu_count

        use_fused_swiglu = device_arch(x.device) == "gfx936" and device_cu_count(x.device) == 80
    if use_humming:
        from sglang.srt.layers.moe.hcu_humming_w4a8 import (
            humming_w4a8_gemm,
            humming_w4a8_prefill_swiglu,
        )

        if use_fused_swiglu:
            humming_w4a8_prefill_swiglu(
                x, scales, l1, gate, offsets, act, act_scales, sym,
                swiglu_library=swiglu_library, activation_limit=float(activation_clamp),
            )
        else:
            humming_w4a8_gemm(x, scales, l1, gate, offsets, masked=False)
    else:
        grouped_gemm((x, scales), l1, gate, indices)
    if not use_fused_swiglu:
        _activate_w4a8_prefill(
            gate, act, act_scales, sym._w4a8_active_rows, activation_clamp,
            long_chunk=long_chunk, intermediate=intermediate,
        )
    if use_humming:
        humming_w4a8_gemm(act, act_scales, l2, down, offsets, masked=False)
    else:
        grouped_gemm((act, act_scales), l2, down, indices)
    skip_invalid_routes = (
        output.shape[0] in (3968, 4096)
        and intermediate == 2304
        and envs.SGLANG_DSV41_PREFILL_MOE_COMBINE_SKIP_INVALID.get()
    )
    # Each GPU owns a separate output stripe, so ranks may pick the tile size independently.
    groups_per_cta = 8 if long_chunk else 32
    partials.send(
        inverse, weights, down, topk, groups_per_cta=4 if skip_invalid_routes else groups_per_cta,
        num_warps=2 if skip_invalid_routes else 4, skip_invalid_routes=skip_invalid_routes,
    )
    partials.buffer.barrier()
    partials.receive(
        sym.topk_idx, output, local_experts, topk,
        routed_scaling_factor=routed_scaling_factor, shared_output=shared_output,
        reference_groups=reference_groups,
    )
    return output


def _activate_w4a8_prefill(gate, act, act_scales, active_rows, activation_clamp, *, long_chunk, intermediate):
    swiglu_library = envs.SGLANG_HCU_PREFILL_W4A8_SWIGLU_LIBRARY.get()
    if swiglu_library and long_chunk and intermediate == 2304:
        from sglang.srt.layers.moe.hcu_prefill_swiglu import launch_prefill_swiglu

        launch_prefill_swiglu(swiglu_library, gate, active_rows, act, act_scales, float(activation_clamp))
    else:
        from lightop import fuse_silu_mul_clamp_quant_ep

        activation_grid = (
            envs.SGLANG_HCU_PREFILL_W4A8_ACTIVATION_GRID.get() if long_chunk else 4096
        )
        fuse_silu_mul_clamp_quant_ep(
            gate.unsqueeze(0), float(activation_clamp), active_rows,
            expect_m=min(gate.shape[0], activation_grid),
            output=act.unsqueeze(0), scales=act_scales.unsqueeze(0),
        )
