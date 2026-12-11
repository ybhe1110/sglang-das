# SPDX-License-Identifier: Apache-2.0
"""Exact CP row permutation with bounded boundary scratch.

Each long permutation cycle is split into small CTA-sized segments. Kernel 1
saves the first row of each segment. Kernel 2 never reads those rows from X,
so the previous segment may overwrite them without a cross-CTA data race.
Other rows are exclusively read/written by one CTA, with a load/store barrier.
This is only for a freshly allocated, exclusively owned all-gather output.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=128)
def tables_cpu(n, cp=8, rows=16):
    assert n % cp == 0 and n >= cp and rows in (8, 16, 32)
    m = n // cp
    seen = bytearray(n)
    segments, backups, backup_index = [], [], []
    lengths = []
    for start in range(n):
        if seen[start]:
            continue
        cycle, current = [], start
        while not seen[current]:
            seen[current] = 1
            cycle.append(current)
            current = (current % m) * cp + current // m
        assert current == start
        if len(cycle) == 1:
            continue
        lengths.append(len(cycle))
        for offset in range(0, len(cycle), rows):
            segment = cycle[offset : offset + rows]
            if len(cycle) > rows:
                backup_index.append(len(backups))
                backups.append(segment[0])
            else:
                backup_index.append(-1)
            segments.append(segment + [-1] * (rows - len(segment)))
    assert all(seen)
    return (
        torch.tensor(segments, dtype=torch.int32).reshape(-1, rows),
        torch.tensor(backups, dtype=torch.int32),
        torch.tensor(backup_index, dtype=torch.int32),
        dict(
            max_cycle=max(lengths, default=0),
            cycles=len(lengths),
            segments=len(segments),
            backup_rows=len(backups),
        ),
    )


@triton.jit
def _backup_first(X, FIRST, TMP, H: tl.constexpr, BH: tl.constexpr):
    part = tl.program_id(0)
    col = tl.program_id(1) * BH + tl.arange(0, BH)
    row = tl.load(FIRST + part)
    # Copy storage bits, including negative zero / noncanonical NaN payloads.
    x = X.to(tl.pointer_type(tl.uint16))
    tmp = TMP.to(tl.pointer_type(tl.uint16))
    v = tl.load(x + row * H + col, col < H, 0)
    tl.store(tmp + part * H + col, v, col < H)


@triton.jit(do_not_specialize=["LOCAL_M"])
def _permute_segments(
    X,
    CYCLES,
    BACKUP,
    TMP,
    H: tl.constexpr,
    LOCAL_M,
    CP: tl.constexpr,
    ROWS: tl.constexpr,
    BH: tl.constexpr,
):
    part = tl.program_id(0)
    r = tl.arange(0, ROWS)
    col = tl.program_id(1) * BH + tl.arange(0, BH)
    row = tl.load(CYCLES + part * ROWS + r)
    backup = tl.load(BACKUP + part)
    x = X.to(tl.pointer_type(tl.uint16))
    tmp = TMP.to(tl.pointer_type(tl.uint16))
    active = (row[:, None] >= 0) & (col[None, :] < H)
    # Never read the boundary in X: a different CTA is allowed to overwrite it.
    ordinary = active & ((r[:, None] != 0) | (backup < 0))
    value = tl.load(x + row[:, None] * H + col[None, :], ordinary, 0)
    saved = tl.load(tmp + tl.maximum(backup, 0) * H + col, (backup >= 0) & (col < H), 0)
    value = tl.where((r[:, None] == 0) & (backup >= 0), saved[None, :], value)
    destination = (row % LOCAL_M) * CP + row // LOCAL_M
    tl.debug_barrier()
    tl.store(x + destination[:, None] * H + col[None, :], value, active)


@lru_cache(maxsize=128)
def prepare(n, device, rows=32):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Variable CP cycle metadata must be prepared outside capture"
        )
    a, b, c, info = tables_cpu(n, 8, rows)
    return tuple(t.to(device) for t in (a, b, c)), info


def launch(x, rows=32, block_h=512):
    n, h = x.shape
    (a, b, c), _ = prepare(n, x.device, rows)
    stream = torch.cuda.current_stream(x.device)
    for table in (a, b, c):
        table.record_stream(stream)
    # Per-call scratch has ordinary stream-ordered allocator lifetime; no
    # global mutable buffer or cross-stream alias is introduced.
    scratch = torch.empty((max(1, b.numel()), h), device=x.device, dtype=x.dtype)
    if b.numel():
        _backup_first[(b.numel(), triton.cdiv(h, block_h))](
            x, b, scratch, h, block_h, num_warps=4
        )
    if a.shape[0]:
        _permute_segments[(a.shape[0], triton.cdiv(h, block_h))](
            x, a, c, scratch, h, n // 8, 8, rows, block_h, num_warps=4, num_stages=1
        )
    return x


@lru_cache(maxsize=8)
def supported_device(device):
    props = torch.cuda.get_device_properties(device)
    return (
        props.gcnArchName.split(":")[0] == "gfx936"
        and props.multi_processor_count == 80
    )


def preload(device):
    dummy = torch.empty(1, device=device, dtype=torch.bfloat16)
    ids = torch.empty(1, device=device, dtype=torch.int32)
    for h in (5120, 15360):
        kernel = _backup_first.warmup(
            dummy, ids, dummy, h, 512, grid=(1, h // 512), num_warps=4
        )
        kernel._init_handles()
        kernel = _permute_segments.warmup(
            dummy,
            ids,
            ids,
            dummy,
            h,
            4007,
            8,
            32,
            512,
            grid=(1, h // 512),
            num_warps=4,
            num_stages=1,
        )
        kernel._init_handles()
