"""Keep INT4 Engram rows packed across context-parallel ReduceScatter."""

import logging

import torch
import triton
import triton.language as tl


logger = logging.getLogger(__name__)
PACKED_WORDS = 36
EMBED_DIM = 256


@triton.jit
def _gather_owned(
    weights, scales, ids, packed, num_rows, row_start, row_end, BLOCK_ROWS: tl.constexpr
):
    rows = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)
    col = tl.arange(0, 64)
    index = tl.load(ids + rows, rows < num_rows, other=-1).to(tl.int64)
    owns_row = (rows < num_rows) & (index >= row_start) & (index < row_end)
    local_row = tl.where(owns_row, index - row_start, 0)
    weights = weights.to(tl.int64).to(tl.pointer_type(tl.int32))
    scales = scales.to(tl.int64).to(tl.pointer_type(tl.int32))
    q = tl.load(
        weights + local_row[:, None] * 32 + col[None, :],
        owns_row[:, None] & (col[None, :] < 32),
        other=0,
    )
    s = tl.load(
        scales + local_row[:, None] * 4 + (col[None, :] - 32),
        owns_row[:, None] & (col[None, :] >= 32) & (col[None, :] < 36),
        other=0,
    )
    tl.store(
        packed + rows[:, None] * 36 + col[None, :],
        tl.where(col[None, :] < 32, q, s),
        (rows[:, None] < num_rows) & (col[None, :] < 36),
    )


@triton.jit
def _unpack(packed, ids, out, global_rows):
    row = tl.program_id(0).to(tl.int64)
    index = tl.load(ids + row).to(tl.int64)
    cols = tl.arange(0, 256)
    q = tl.load(packed + row * 36 + cols // 8).to(tl.uint32)
    s = tl.load(packed + row * 36 + 32 + cols // 64).to(tl.uint32)
    values = ((q >> (4 * (cols % 8))) & 15).to(tl.int32) - 8
    scales = ((s >> (16 * (cols // 32 % 2))) & 65535).to(tl.uint16)
    scales = scales.to(tl.bfloat16, bitcast=True).to(tl.float32)
    result = tl.where(
        (index >= 0) & (index < global_rows), values.to(tl.float32) * scales, 0.0
    )
    tl.store(out + row * 256 + cols, result.to(tl.bfloat16))


def gather_owned(weights, scales, ids, packed, row_start, row_end):
    block_rows = 8
    _gather_owned[(triton.cdiv(ids.numel(), block_rows),)](
        weights, scales, ids, packed, ids.numel(), row_start, row_end, block_rows, num_warps=4
    )


def unpack(packed, ids, out, global_rows):
    _unpack[(ids.numel(),)](packed, ids, out, global_rows, num_warps=1)


def maybe_lookup(embedding, indices, all_indices, parallel):
    from sglang.srt.layers.utils.hcu_engram_cp_packed import _supported_device

    if (
        not indices.is_cuda
        or embedding.host_table is None
        or embedding.host_table.layout != "per_rank"
        or embedding.dim != EMBED_DIM
        or indices.ndim != 2
        or indices.shape[1] != 24
        or not 128 <= indices.shape[0] <= 4096
        or embedding.tp_size != 8
        or parallel.attn_cp_size != 8
        or parallel.tp_group.ranks != parallel.attn_cp_group.ranks
        or parallel.tp_group.rank_in_group != parallel.attn_cp_rank
        or not _supported_device(indices.device.index)
    ):
        return None

    packed = all_indices.new_empty((*all_indices.shape, PACKED_WORDS), dtype=torch.int32)
    local_packed = indices.new_empty((*indices.shape, PACKED_WORDS), dtype=torch.int32)
    local = embedding._empty(indices)
    gather_owned(
        *embedding._table_ptrs(),
        all_indices.reshape(-1),
        packed,
        embedding.row_start,
        embedding.row_start + embedding.rows,
    )
    # Each row has one owner. Integer SUM transfers its packed bits exactly.
    parallel.tp_group.reduce_scatter_tensor(local_packed, packed)
    unpack(local_packed, indices.reshape(-1), local, embedding._global_rows)
    if not getattr(embedding, "_int4_cp_packed_logged", False):
        embedding._int4_cp_packed_logged = True
        logger.info("Unified Prefill Engram: INT4/BF16 packed ReduceScatter")
    return local
