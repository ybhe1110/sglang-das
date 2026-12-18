# SPDX-License-Identifier: Apache-2.0
"""Check bitwise CP8 INT4 transport on eight HCUs, without a checkpoint.

Run from the repository root after installing SGLang:
    torchrun --standalone --nproc-per-node=8 test/manual/hcu/test_engram_int4_packed.py

The tiny table is replicated only in the independent reference. The kernel
receives a pointer to the shard for its own rank, in the usual two-plane
layout. Include every possible nibble, negative words, zero scales, repeated
IDs, shard boundaries, invalid rows, and tails of both Triton grids.
"""

import os
from datetime import timedelta

import torch
import torch.distributed as dist


class _TPGroup:
    world_size = 8

    @staticmethod
    def reduce_scatter_tensor(output, input_):
        assert output.dtype == input_.dtype == torch.int32
        assert input_.shape == (8 * output.shape[0], 36)
        dist.reduce_scatter_tensor(output, input_)


def _table(rows):
    # Build the reference from individual codes before packing into words.
    row = torch.arange(rows, dtype=torch.int64)[:, None]
    col = torch.arange(256, dtype=torch.int64)[None, :]
    codes = (5 * row + 7 * col + col // 8) % 16
    shifts = torch.arange(0, 32, 4, dtype=torch.int64)
    words = (codes.reshape(rows, 32, 8) << shifts).sum(-1).to(torch.int32)
    scales = ((1 + row * 8 + torch.arange(8)) / 511).to(torch.bfloat16)
    scales[0, 0] = 0
    reference = (codes.float() - 8) * scales.float().repeat_interleave(32, dim=1)
    return words, scales, reference.to(torch.bfloat16)


def _exercise():
    from sglang.kernels.ops.embeddings.engram_int4_packed import (
        packed_int4_reduce_scatter,
    )

    rank = dist.get_rank()
    group = _TPGroup()
    assert dist.get_world_size() == group.world_size
    shard = 29
    total = group.world_size * shard
    lo = rank * shard
    hi = lo + shard
    weights, scales, reference = _table(total)
    weights = weights[lo:hi].cuda()
    scales = scales[lo:hi].cuda()
    reference = reference.cuda()
    edge = [-1, total, total + 1, 0, 0, total - 1, lo - 1, lo, hi - 1, hi, 2]
    for dtype in (torch.int32, torch.int64):
        ids = torch.tensor(edge, device="cuda", dtype=dtype)
        mixed = (torch.arange(71 * 24, device="cuda", dtype=dtype) + lo) % total
        for local in (ids[:0], ids, mixed.view(71, 24)):
            full = local.new_empty((8 * len(local), *local.shape[1:]))
            if local.numel():
                dist.all_gather_into_tensor(full, local)
            out = packed_int4_reduce_scatter(
                weights.data_ptr(),
                scales.data_ptr(),
                full,
                local,
                lo,
                hi,
                total,
                group,
            )
            valid = (local >= 0) & (local < total)
            want = reference[local.long().clamp(0, total - 1)]
            want.masked_fill_(~valid.unsqueeze(-1), 0)
            assert out.dtype == want.dtype and out.shape == want.shape
            mismatch = (out.view(torch.int16) != want.view(torch.int16)).sum()
            dist.all_reduce(mismatch)
            assert mismatch.item() == 0, (dtype, local.shape, mismatch.item())


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=60))
    try:
        _exercise()
        if dist.get_rank() == 0:
            print("CP8 INT4 packed ReduceScatter: all cases bitwise equal")
    finally:
        dist.destroy_process_group()
