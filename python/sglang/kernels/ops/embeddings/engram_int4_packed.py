# SPDX-License-Identifier: Apache-2.0
"""CP Prefill transport for uniquely sharded V4.1 INT4 Engram tables.

One owner contributes a row. All other ranks write zero *bits*, so INT32
SUM transports the 128 bytes of codes and 16 bytes of BF16 scales exactly.
Decode and non-CP lookups keep the direct BF16 gather.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_int4_rows(w_ptr, s_ptr, ids, out, lo, hi, n, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = row < n
    idx = tl.load(ids + row, valid, other=-1).to(tl.int64)
    owned = valid & (idx >= lo) & (idx < hi)
    # Keep host offsets in 64 bits, including at the end of large shards.
    src = tl.where(owned, idx - lo, 0)
    w = w_ptr.to(tl.int64).to(tl.pointer_type(tl.int32))
    s = s_ptr.to(tl.int64).to(tl.pointer_type(tl.int32))
    col = tl.arange(0, 32)
    pair = tl.arange(0, 4)
    words = tl.load(w + src[:, None] * 32 + col[None, :], owned[:, None], other=0)
    scales = tl.load(s + src[:, None] * 4 + pair[None, :], owned[:, None], other=0)
    dst = out + row[:, None] * 36
    tl.store(dst + col[None, :], words, valid[:, None])
    tl.store(dst + 32 + pair[None, :], scales, valid[:, None])


@triton.jit
def _unpack_int4_rows(packed, local_ids, out, n, global_rows, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = row < n
    idx = tl.load(local_ids + row, valid, other=-1)
    col = tl.arange(0, 256)
    src = packed + row[:, None] * 36
    word = tl.load(src + col[None, :] // 8, valid[:, None], other=0)
    scales = (src + 32).to(tl.pointer_type(tl.bfloat16))
    scale = tl.load(scales + col[None, :] // 32, valid[:, None], other=0)
    value = ((word >> (4 * (col[None, :] % 8))) & 15) - 8
    value = value.to(tl.float32) * scale.to(tl.float32)
    # A missing ID has no owner. Its all-zero row would otherwise give -0.
    value = tl.where(((idx >= 0) & (idx < global_rows))[:, None], value, 0.0)
    tl.store(
        out + row[:, None] * 256 + col[None, :],
        value.to(tl.bfloat16),
        valid[:, None],
    )


def packed_int4_reduce_scatter(
    w_ptr, s_ptr, all_ids, local_ids, lo, hi, global_rows, tp_group
):
    """Gather packed rows, exchange them, then decode just the local CP slice."""
    assert all_ids.is_cuda and all_ids.device == local_ids.device
    assert all_ids.is_contiguous() and local_ids.is_contiguous()
    assert all_ids.dtype == local_ids.dtype and all_ids.dtype in (torch.int32, torch.int64)
    n = local_ids.numel()
    assert all_ids.numel() == n * tp_group.world_size
    out = local_ids.new_empty((*local_ids.shape, 256), dtype=torch.bfloat16)
    if n == 0:
        return out
    send = all_ids.new_empty((all_ids.numel(), 36), dtype=torch.int32)
    recv = local_ids.new_empty((n, 36), dtype=torch.int32)
    _pack_int4_rows[(triton.cdiv(all_ids.numel(), 8),)](
        w_ptr, s_ptr, all_ids, send, lo, hi, all_ids.numel(),
        ROWS=8, num_warps=4, num_stages=1,
    )
    tp_group.reduce_scatter_tensor(recv, send)
    _unpack_int4_rows[(triton.cdiv(n, 4),)](
        recv, local_ids, out, n, global_rows,
        ROWS=4, num_warps=4, num_stages=1,
    )
    return out
