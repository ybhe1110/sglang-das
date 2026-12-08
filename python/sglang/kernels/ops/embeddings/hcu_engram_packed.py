# SPDX-License-Identifier: Apache-2.0
"""Lossless FP8/E8M0 transport for uniquely-owned Engram rows.

Only the storage representation crosses the collective. Each complete row has
exactly one owner; all other ranks write zero bytes. INT32 SUM therefore copies
its bits, including FP8 signed zero, without floating-point reduction. The
receiver repeats the original FP32 scale multiplication and BF16 rounding.
Engram weights remain pinned CPU memory."""

import triton
import triton.language as tl


@triton.jit
def _gather_packed(
    w_ptr,
    s_ptr,
    ids,
    out,
    row_lo,
    row_hi,
    nrows,
    ROWS: tl.constexpr,
    SOA: tl.constexpr,
    PER_RANK_ROWS: tl.constexpr,
):
    rows = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    index = tl.load(ids + rows, rows < nrows, other=-1).to(tl.int64)
    owned = (rows < nrows) & (index >= row_lo) & (index < row_hi)
    local = tl.where(owned, index - row_lo, 0)
    w = w_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
    s = s_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
    cols = tl.arange(0, 256)
    data = tl.load(w + local[:, None] * 256 + cols[None, :], owned[:, None], other=0)
    if SOA:
        destination = rows // PER_RANK_ROWS
        local_row = rows - destination * PER_RANK_ROWS
        payload_base = destination * (PER_RANK_ROWS * 264) + local_row * 256
        scale_base = (
            destination * (PER_RANK_ROWS * 264) + PER_RANK_ROWS * 256 + local_row * 8
        )
    else:
        payload_base = rows * 264
        scale_base = rows * 264 + 256
    tl.store(out + payload_base[:, None] + cols[None, :], data, rows[:, None] < nrows)
    blocks = tl.arange(0, 8)
    scales = tl.load(s + local[:, None] * 8 + blocks[None, :], owned[:, None], other=0)
    tl.store(out + scale_base[:, None] + blocks[None, :], scales, rows[:, None] < nrows)


@triton.jit
def _unpack(packed, out, nrows, ROWS: tl.constexpr, SOA: tl.constexpr):
    rows = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    cols = tl.arange(0, 256)
    if SOA:
        payload_base = rows * 256
        scale_base = nrows * 256 + rows * 8
    else:
        payload_base = rows * 264
        scale_base = rows * 264 + 256
    raw = tl.load(
        packed + payload_base[:, None] + cols[None, :], rows[:, None] < nrows, other=0
    )
    value = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    exponent = tl.load(
        packed + scale_base[:, None] + cols[None, :] // 32,
        rows[:, None] < nrows,
        other=0,
    ).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    scale = tl.where(exponent == 0, 2.0**-127, scale)
    result = (value * scale).to(tl.bfloat16)
    tl.store(out + rows[:, None] * 256 + cols[None, :], result, rows[:, None] < nrows)


def gather_packed(w, s, ids, out, lo, hi, rows=4, soa=False, per_rank_rows=0):
    assert out.is_contiguous() and out.element_size() == 1
    assert out.numel() == ids.numel() * 264
    assert not soa or (per_rank_rows > 0 and ids.numel() % per_rank_rows == 0)
    _gather_packed[(triton.cdiv(ids.numel(), rows),)](
        w,
        s,
        ids,
        out,
        lo,
        hi,
        ids.numel(),
        ROWS=rows,
        SOA=soa,
        PER_RANK_ROWS=per_rank_rows,
        num_warps=4,
        num_stages=1,
    )
    return out


def unpack(packed, out, rows=4, soa=False):
    assert packed.is_contiguous() and out.is_contiguous()
    assert out.element_size() == 2 and out.numel() * 264 == packed.numel() * 256
    nrows = out.numel() // 256
    _unpack[(triton.cdiv(nrows, rows),)](
        packed, out, nrows, ROWS=rows, SOA=soa, num_warps=4, num_stages=1
    )
    return out
