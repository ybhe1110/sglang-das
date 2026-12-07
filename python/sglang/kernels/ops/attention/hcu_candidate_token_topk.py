"""Select token Top512 from the block IDs already published by a source layer."""

import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("SGLANG_HCU_DSV41_CANDIDATE_TOPK_REUSE", "0") == "1"


def tile_limits(count, width, budget_rows, step):
    # FP32 logits and compact scores, two int32 Top512 arrays, row metadata,
    # and one flag per 1024 packed scales. Keep the original MQA launch count.
    available = budget_rows * width - triton.cdiv(width, 1024)
    limit = available // (width + 16384 + 2 * 512 + 3)
    aligned = min(step, limit // 32 * 32)
    if aligned >= 256 and triton.cdiv(count, aligned) == triton.cdiv(count, step):
        step = aligned
    return step, limit


@triton.jit
def _check_scales(S, FLAGS, N: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    s = tl.load(S + i, i < N, 0).to(tl.uint32)
    bad = ((s & 255) > 164) | (((s >> 8) & 255) > 164)
    bad |= (((s >> 16) & 255) > 164) | ((s >> 24) > 164)
    tl.store(FLAGS + tl.program_id(0), tl.max(bad.to(tl.int32), 0))


@triton.jit
def _check_rows(Q, W, FLAGS, LENS, BAD, N: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    q = tl.load(Q + r * 4096 + tl.arange(0, 4096)).to(tl.float32)
    w = tl.load(W + r * 32 + tl.arange(0, 32))
    i = tl.arange(0, BLOCK)
    safe = tl.max(tl.load(FLAGS + i, i < N, 0), 0) == 0
    safe &= tl.min((tl.abs(q) <= 1099511627776.0).to(tl.int32), 0) != 0
    safe &= tl.min((tl.abs(w) <= 1048576.0).to(tl.int32), 0) != 0
    tl.store(BAD + r, tl.where(safe, 0, tl.load(LENS + r)))


@triton.jit
def _gather(S, IDS, LENS, COMPACT, LENGTHS, STRIDE: tl.constexpr):
    r, tile = tl.program_id(0), tl.program_id(1)
    c = tile * 1024 + tl.arange(0, 1024)
    block = tl.load(IDS + r * 2048 + c // 8)
    i = block * 8 + c % 8
    n = tl.load(LENS + r)
    v = tl.load(S + r * STRIDE + i, (block >= 0) & (i < n), -float("inf"))
    tl.store(COMPACT + r * 16384 + c, v)
    if tile == 0:
        blocks = tl.minimum(tl.cdiv(n, 8), 2048)
        tl.store(LENGTHS + r, tl.where(n > 0, (blocks - 1) * 8 + (n - 1) % 8 + 1, 0))


@triton.jit
def _remap(IDS, OFFSETS, BAD, DENSE, SELECTED):
    r = tl.program_id(0)
    c = r * 512 + tl.arange(0, 512)
    token = tl.load(SELECTED + c)
    valid = (token >= 0) & (token < 16384)
    block = tl.load(IDS + r * 2048 + token // 8, valid, -1)
    mapped = tl.where(valid & (block >= 0), tl.load(OFFSETS + r) + block * 8 + token % 8, -1)
    bad = tl.load(BAD + r) != 0
    tl.store(SELECTED + c, tl.where(bad, tl.load(DENSE + c, bad, -1), mapped))


def select_tokens(scores, ids, lengths, offsets, query, weights, scales):
    """For finite scores both selectors break ties by lowest logical ID.

    An excluded block has at least 2047 preferred block maxima, even after
    reserving the newest block. Its best token cannot be in Top512. Retained
    IDs are in ascending order, so compaction preserves equal-score priority.
    """
    from lightop import topk_transform_ragged_v2

    rows = scores.shape[0]
    nflags = triton.cdiv(scales.numel(), 1024)
    flags = torch.empty(nflags, dtype=torch.int32, device=scores.device)
    bad = torch.empty_like(lengths)
    # Bound |K| and |Q| by 2**40 and |W| by 2**20. This also excludes NaNs
    # and overflow from the full 128-channel dot and 32-head reduction.
    _check_scales[(nflags,)](scales, flags, scales.numel())
    _check_rows[(rows,)](query, weights, flags, lengths, bad, nflags, triton.next_power_of_2(nflags))
    compact = scores.new_empty((rows, 16384))
    compact_lens = torch.empty_like(lengths)
    _gather[(rows, 16)](scores, ids, lengths, compact, compact_lens, scores.stride(0))
    selected = ids.new_empty((rows, 512))
    zero = torch.zeros_like(lengths)
    topk_transform_ragged_v2(compact, compact_lens, out_offsets=zero, out_indices=selected)
    dense = torch.empty_like(selected)
    topk_transform_ragged_v2(scores, bad, out_offsets=offsets, out_indices=dense)
    _remap[(rows,)](ids, offsets, bad, dense, selected)
    return selected
