"""Keep each numerical group intact while routing to redundant expert copies."""

import torch
import triton
import triton.language as tl


def prepare_reference_routes(physical_to_logical, reference_by_logical):
    physical = physical_to_logical.long().cpu()
    reference = reference_by_logical.int().cpu()
    count = reference.numel()
    local = physical.numel() // 8
    table = torch.full((count, 8), -1, dtype=torch.int32)
    for index, logical in enumerate(physical.tolist()):
        gpu = index // local
        if table[logical, gpu] < 0:
            table[logical, gpu] = index
    if not bool(torch.all(table[torch.arange(count), reference.long()] >= 0)):
        raise ValueError(
            "Coherent routing requires each zero-reference base expert on its reference GPU"
        )
    available = (
        ((table >= 0).int() * (1 << torch.arange(8, dtype=torch.int32))).sum(1).int()
    )
    return (
        reference[physical].contiguous(),
        available[physical].contiguous(),
        table[physical].contiguous(),
    )


@triton.jit
def _decode(
    ids,
    groups,
    available,
    token,
    slot: tl.constexpr,
    mask,
    physical_experts: tl.constexpr,
):
    raw = tl.load(ids + token * 6 + slot, mask, -1)
    valid = mask & (raw >= 0) & (raw < physical_experts)
    expert = tl.where(valid, raw, 0).to(tl.int32)
    group = tl.load(groups + expert, valid, -1)
    copies = tl.load(available + expert, valid, 255)
    return expert, group, copies, valid


@triton.jit
def _route_reference_groups(
    ids,
    output,
    groups,
    available,
    physical_at_gpu,
    tokens: tl.constexpr,
    physical_experts: tl.constexpr,
    origin,
    seed,
    rounds: tl.constexpr,
    block: tl.constexpr,
):
    token = tl.program_id(0) * block + tl.arange(0, block)
    mask = token < tokens
    e0, g0, m0, v0 = _decode(ids, groups, available, token, 0, mask, physical_experts)
    e1, g1, m1, v1 = _decode(ids, groups, available, token, 1, mask, physical_experts)
    e2, g2, m2, v2 = _decode(ids, groups, available, token, 2, mask, physical_experts)
    e3, g3, m3, v3 = _decode(ids, groups, available, token, 3, mask, physical_experts)
    e4, g4, m4, v4 = _decode(ids, groups, available, token, 4, mask, physical_experts)
    e5, g5, m5, v5 = _decode(ids, groups, available, token, 5, mask, physical_experts)
    columns = tl.arange(0, 8)[None, :]
    feasible = tl.full((block, 8), 255, tl.int32)
    feasible &= tl.where(columns == g0[:, None], m0[:, None], 255)
    feasible &= tl.where(columns == g1[:, None], m1[:, None], 255)
    feasible &= tl.where(columns == g2[:, None], m2[:, None], 255)
    feasible &= tl.where(columns == g3[:, None], m3[:, None], 255)
    feasible &= tl.where(columns == g4[:, None], m4[:, None], 255)
    feasible &= tl.where(columns == g5[:, None], m5[:, None], 255)
    assigned = tl.broadcast_to(columns, (block, 8))
    state = (
        token.to(tl.uint32) * 747796405
        + origin * 1445668227
        + seed * 277803737
        + 0x9E3779B9
    ).to(tl.uint32)
    # Symmetric random swaps preserve a valid one-group-per-GPU assignment.
    # Inactive groups have no expert constraints and provide spare GPU slots.
    for _ in range(rounds):
        state ^= state << 13
        state ^= state >> 17
        state ^= state << 5
        a = (state & 7).to(tl.int32)[:, None]
        b = ((state >> 16) & 7).to(tl.int32)[:, None]
        gpu_a = tl.gather(assigned, a, axis=1)
        gpu_b = tl.gather(assigned, b, axis=1)
        mask_a = tl.gather(feasible, a, axis=1)
        mask_b = tl.gather(feasible, b, axis=1)
        accepted = ((mask_a & (1 << gpu_b)) != 0) & ((mask_b & (1 << gpu_a)) != 0)
        assigned = tl.where(
            (columns == a) & accepted,
            gpu_b,
            tl.where((columns == b) & accepted, gpu_a, assigned),
        )
    r0 = tl.gather(assigned, tl.maximum(g0, 0)[:, None], axis=1).reshape((block,))
    r1 = tl.gather(assigned, tl.maximum(g1, 0)[:, None], axis=1).reshape((block,))
    r2 = tl.gather(assigned, tl.maximum(g2, 0)[:, None], axis=1).reshape((block,))
    r3 = tl.gather(assigned, tl.maximum(g3, 0)[:, None], axis=1).reshape((block,))
    r4 = tl.gather(assigned, tl.maximum(g4, 0)[:, None], axis=1).reshape((block,))
    r5 = tl.gather(assigned, tl.maximum(g5, 0)[:, None], axis=1).reshape((block,))
    p0 = tl.load(physical_at_gpu + e0 * 8 + r0, v0, -1)
    p1 = tl.load(physical_at_gpu + e1 * 8 + r1, v1, -1)
    p2 = tl.load(physical_at_gpu + e2 * 8 + r2, v2, -1)
    p3 = tl.load(physical_at_gpu + e3 * 8 + r3, v3, -1)
    p4 = tl.load(physical_at_gpu + e4 * 8 + r4, v4, -1)
    p5 = tl.load(physical_at_gpu + e5 * 8 + r5, v5, -1)
    tl.store(output + token * 6 + 0, p0, mask)
    tl.store(output + token * 6 + 1, p1, mask)
    tl.store(output + token * 6 + 2, p2, mask)
    tl.store(output + token * 6 + 3, p3, mask)
    tl.store(output + token * 6 + 4, p4, mask)
    tl.store(output + token * 6 + 5, p5, mask)


def route_reference_groups(ids, tables, sym, layer_id):
    tokens = ids.shape[0]
    if not hasattr(sym, "_reference_route_ids"):
        sym._reference_route_ids = torch.empty(
            (sym.num_max_tokens_per_rank, 6), dtype=ids.dtype, device=ids.device
        )
    output = sym._reference_route_ids[:tokens]
    if tokens:
        _route_reference_groups[(triton.cdiv(tokens, 32),)](
            ids,
            output,
            *tables,
            tokens,
            sym.num_experts,
            sym.group.rank(),
            layer_id,
            32,
            32,
            num_warps=4,
        )
    return output
