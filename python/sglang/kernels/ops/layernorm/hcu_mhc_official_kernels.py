# SPDX-License-Identifier: Apache-2.0
# Extracted without algorithm changes from sgl-project/sglang
# commit 4517a5ff1bbd1f944d6bde1819300ed14af7b698, mhc.py.
# See source_manifest.json for the full source and license provenance.
import triton
import triton.language as tl


@triton.jit
def _hc_mix_stats_bf16x3_kernel(
    X,
    W_HI,
    W_MID,
    W_LO,
    MIX,
    SQ,
    M,
    K: tl.constexpr,
    K_PER_SLICE: tl.constexpr,
    MIX_COLS: tl.constexpr,
    MIX_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # M stays runtime-valued so variable prefill lengths reuse the same binary.
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, MIX_PAD)
    start = tl.program_id(1) * K_PER_SLICE
    ks = start + tl.arange(0, BLOCK_K)
    hi = tl.zeros((BLOCK_M, MIX_PAD), tl.float32)
    mid = tl.zeros((BLOCK_M, MIX_PAD), tl.float32)
    lo = tl.zeros((BLOCK_M, MIX_PAD), tl.float32)
    sq = tl.zeros((BLOCK_M,), tl.float32)
    for block in range(K_PER_SLICE // BLOCK_K):
        k = ks + block * BLOCK_K
        x = tl.load(
            X + rows[:, None].to(tl.int64) * K + k[None, :],
            rows[:, None] < M,
            0,
        )
        offsets = cols[None, :] * K + k[:, None]
        w_hi = tl.load(W_HI + offsets, cols[None, :] < MIX_COLS, 0)
        w_mid = tl.load(W_MID + offsets, cols[None, :] < MIX_COLS, 0)
        w_lo = tl.load(W_LO + offsets, cols[None, :] < MIX_COLS, 0)
        hi = tl.dot(x, w_hi, hi)
        mid = tl.dot(x, w_mid, mid)
        lo = tl.dot(x, w_lo, lo)
        xf = x.to(tl.float32)
        sq += tl.sum(xf * xf, 1)
    offsets = (tl.program_id(1) * M + rows[:, None]) * MIX_COLS + cols[None, :]
    tl.store(
        MIX + offsets, (hi + mid) + lo, (rows[:, None] < M) & (cols[None, :] < MIX_COLS)
    )
    tl.store(SQ + tl.program_id(1) * M + rows, sq, rows < M)
