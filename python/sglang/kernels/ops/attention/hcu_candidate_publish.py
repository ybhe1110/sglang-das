"""IDs-only HCU candidate publication; no dense mask, optional final output.

Identity page-table rows share one read-only vector. The table encodes geometry,
never request data. Lengths remain GPU inputs and the native selector handles
causality, newest-block inclusion and tie selection.
"""

import os

import torch
import triton
import triton.language as tl

# At most 2048 geometries under the width guard, <8.01 MiB/device in total.
# Keep strong references: captured kernels may continue reading old vectors.
_tables = {}


@triton.jit
def _pad_ids(IDS, LENS, K: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    n = tl.cdiv(tl.maximum(tl.load(LENS + row), 0), 8)
    tl.store(IDS + row * S + col, -1, (col < K) & (col >= n))


def select_ids(logits, lens, topk=2048, *, out=None):
    from lightop.attention import dsv41_candidate_block_table

    rows, width = logits.shape
    assert 1 <= width <= 131072
    assert logits.dtype == torch.float32 and logits.stride(1) == 1
    assert logits.stride(0) % 4 == 0 and topk == 2048
    lens = lens.reshape(-1)
    assert lens.dtype == torch.int32 and lens.is_contiguous() and lens.numel() == rows
    key = (triton.cdiv(width, 64), logits.device)
    vector = _tables.get(key)
    if vector is None:
        assert (
            not torch.cuda.is_current_stream_capturing()
        ), "Warm table geometry before Graph"
        vector = torch.arange(key[0], device=logits.device, dtype=torch.int32)
        _tables[key] = vector
    table = vector[None, :].expand(rows, -1)
    if out is None:
        out = torch.empty((rows, topk), device=logits.device, dtype=torch.int32)
    assert out.shape == (rows, topk) and out.dtype == torch.int32
    assert out.device == logits.device and out.stride(1) == 1
    valid = torch.empty((rows,), device=logits.device, dtype=torch.int32)
    dsv41_candidate_block_table(logits, lens, table, 64, 8, out, valid)
    _pad_ids[(rows,)](out, lens, topk, out.stride(0), triton.next_power_of_2(topk))
    return out


ENABLED = os.environ.get("SGLANG_DV41_CANDIDATE_IDS_ONLY", "0") == "1"


def supports(logits, lens, topk, block_size):
    return (
        ENABLED
        and block_size == 8
        and topk == 2048
        and logits.ndim == 2
        and logits.is_cuda
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and logits.stride(0) % 4 == 0
        and 256 <= logits.shape[0] <= 4096
        and 16384 <= logits.shape[1] <= 131072
        and logits.numel() >= 32 * 1024 * 1024
        and lens.dtype == torch.int32
        and lens.is_contiguous()
        and lens.numel() == logits.shape[0]
        and lens.device == logits.device
    )
