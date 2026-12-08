"""Opt-in, shape-measured HCU MQA scoring, including score-budget chunks.

FP4 cache storage is unchanged. One request's BF16 Indexer K
is prepared once per scoring invocation, then reused by its Q chunks. Objects
are local to the call: no cross-layer/forward KV-value cache is introduced.
"""

import os
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("SGLANG_DV41_MQA_BF16", "0") == "1"
BALANCE_CHUNKS = os.environ.get("SGLANG_DV41_MQA_BALANCE_CHUNKS", "0") == "1"


def eligible(rows, length):
    # Include only long histories where preparing K amortizes its cost.
    return 256 <= rows <= 4096 and 32768 <= length <= 131072


def budgeted_rows(rows, width, length, query_rows):
    """Charge the prepared K and metadata against the existing logits budget."""
    scratch = length * 128 * 2 + query_rows * 3 * 4 + 8 * 4
    remaining = rows * width * 4 - scratch
    cap = min(rows, max(0, remaining // (width * 4)))
    return cap // 32 * 32 if cap >= 32 else cap


@triton.jit(do_not_specialize=["HEADS"])
def _query_exponent_bounds(Q, BOUNDS, HEADS, GROUP: tl.constexpr):
    # One row of the tile is one complete 128-wide dot product.
    heads = tl.program_id(0) * GROUP + tl.arange(0, GROUP)
    cols = tl.arange(0, 128)
    bits = tl.load(
        Q + heads[:, None] * 128 + cols[None, :], heads[:, None] < HEADS, 0
    ).to(tl.uint16, bitcast=True) & 0x7FFF
    exponent = bits >> 7
    mantissa = bits & 127
    live = bits != 0
    half = mantissa == 64
    # E2M1 magnitudes have normalized significand 1 or 1.5.
    invalid = live & ((exponent == 0) | (exponent == 255) | ((mantissa != 0) & ~half))
    low = tl.min(tl.where(live, exponent.to(tl.int32) - half.to(tl.int32), 255), 1)
    high = tl.max(tl.where(live, exponent, 0), 1).to(tl.int32)
    tl.atomic_max(BOUNDS, tl.max(255 - low, 0), sem="relaxed")
    tl.atomic_max(BOUNDS + 1, tl.max(high, 0), sem="relaxed")
    tl.atomic_max(BOUNDS + 2, tl.max(tl.maximum(0, high - low), 0), sem="relaxed")
    tl.atomic_max(BOUNDS + 3, tl.max(tl.max(invalid.to(tl.int32), 1), 0), sem="relaxed")


@triton.jit(do_not_specialize=["N"])
def _scale_exponent_bounds(S, BOUNDS, N, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    scales = tl.load(S + rows, rows < N, 0x7F7F7F7F).to(tl.uint32)
    exponents = ((scales[:, None] >> (tl.arange(0, 4)[None, :] * 8)) & 255).to(tl.int32)
    low = tl.min(exponents, 1)
    high = tl.max(exponents, 1)
    tl.atomic_max(BOUNDS + 4, tl.max(tl.where(rows < N, 255 - low, 0), 0), sem="relaxed")
    tl.atomic_max(BOUNDS + 5, tl.max(tl.where(rows < N, high, 0), 0), sem="relaxed")
    tl.atomic_max(BOUNDS + 6, tl.max(high - low, 0), sem="relaxed")


@triton.jit(do_not_specialize=["M"])
def _prepare_windows(BOUNDS, KS, KE, ZERO, BF16_END, FP4_END, M, BLOCK: tl.constexpr):
    q_min = 255 - tl.load(BOUNDS)
    q_max = tl.load(BOUNDS + 1)
    q_span = tl.load(BOUNDS + 2)
    invalid_q = tl.load(BOUNDS + 3)
    k_min = 255 - tl.load(BOUNDS + 4)
    k_max = tl.load(BOUNDS + 5)
    k_span = tl.load(BOUNDS + 6)
    # A 128-term dot is bounded by 2**7 times the largest product. A Q
    # exponent gives a factor <2 above its bin, and E2M1 K spans [.5, 8).
    # Keep products normal in FP32 and the entire integer sum within 24 bits.
    exact = (
        (q_span + k_span + 12 <= 24)
        & (q_min + k_min - 255 >= -126)
        & (q_max + k_max - 243 <= 128)
    )
    use_bf16 = (
        (invalid_q == 0) & (k_min >= 2) & (k_min <= k_max) & (k_max <= 250)
        & ((q_max == 0) | exact)
    )
    if tl.program_id(0) == 0:
        tl.store(BOUNDS + 7, use_bf16.to(tl.int32))
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(KS + rows, rows < M, 0)
    end = tl.load(KE + rows, rows < M, 0)
    tl.store(ZERO + rows, 0, rows < M)
    tl.store(BF16_END + rows, tl.where(use_bf16, end - start, 0), rows < M)
    tl.store(FP4_END + rows, tl.where(use_bf16, 0, end), rows < M)


def _exponent_bounds(q, scales):
    bounds = torch.zeros(8, dtype=torch.int32, device=q.device)
    num_heads = q.shape[0] * q.shape[1]
    _query_exponent_bounds[(triton.cdiv(num_heads, 16),)](q, bounds, num_heads, 16)
    _scale_exponent_bounds[(triton.cdiv(scales.numel(), 256),)](
        scales, bounds, scales.numel(), 256
    )
    return bounds


@triton.jit(do_not_specialize=["N"])
def _dequant_prepared_k(P, S, O, BOUNDS, N, BLOCK: tl.constexpr):
    if tl.load(BOUNDS + 7) == 0:
        return
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = x // 128, x % 128
    raw = tl.load(P + row * 64 + col // 2, row < N, 0).to(tl.uint8)
    nib = (raw >> ((col % 2) * 4)) & 15
    mag = nib & 7
    val = tl.where(
        mag < 2,
        mag.to(tl.float32) * 0.5,
        tl.where(
            mag < 4,
            (mag - 2).to(tl.float32) * 0.5 + 1.0,
            tl.where(
                mag < 6,
                (mag - 4).to(tl.float32) + 2.0,
                (mag - 6).to(tl.float32) * 2.0 + 4.0,
            ),
        ),
    )
    val = tl.where((nib & 8) != 0, -val, val)
    scale = tl.load(S + row, row < N, 0).to(tl.uint32)
    e = (scale >> ((col // 32) * 8)) & 255
    bits = tl.where(e == 0, 0x00400000, e << 23)
    bits = tl.where(e == 255, 0x7FC00000, bits)
    tl.store(O + x, val * bits.to(tl.uint32).to(tl.float32, bitcast=True), row < N)


@triton.jit(do_not_specialize=["N", "WIDTH"])
def _mask_bf16_tail(OUT, END, BOUNDS, N, WIDTH, BLOCK: tl.constexpr):
    if tl.load(BOUNDS + 7) != 0:
        row = tl.program_id(0)
        end = tl.maximum(tl.load(END + row), 0)
        for start in range(end, N, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            tl.store(OUT + row * WIDTH + cols, -float("inf"), cols < N)


@dataclass
class PreparedRequest:
    q: torch.Tensor
    k: torch.Tensor
    weights: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor
    kv: tuple[torch.Tensor, torch.Tensor]
    fp4_starts: torch.Tensor
    fp4_ends: torch.Tensor
    bounds: torch.Tensor
    width: int
    length: int


def prepare_request(q, kv, weights, ks, ke, width, length, key_offset, chunk_rows):
    rows = min(q.shape[0], chunk_rows)
    values, scales = kv
    if (
        not ENABLED
        or os.getenv("LIGHTOP_MQA_LOGITS_BETA", "0") != "1"
        or not eligible(rows, length)
        or q.ndim != 3
        or q.shape[0] < 384
    ):
        return None
    if (
        not q.is_cuda
        or torch.cuda.is_current_stream_capturing()
        or not getattr(torch.cuda.get_device_properties(q.device), "gcnArchName", "").startswith("gfx936")
        or q.shape[1:] != (32, 128)
        or q.dtype != torch.bfloat16
        or values.shape[1:] != (64,)
        or values.dtype != torch.int8
        or scales.dtype != torch.int32
        or weights.dtype != torch.float32
        or weights.shape != (q.shape[0], 32)
        or any(x.device != q.device for x in (values, scales, weights, ks, ke))
        or scales.ndim != 1
        or scales.numel() != values.shape[0]
        or ks.shape != (q.shape[0],)
        or ke.shape != (q.shape[0],)
        or ks.dtype != torch.int32
        or ke.dtype != torch.int32
        or key_offset < 0
        or key_offset + length > values.shape[0]
        or any(not x.is_contiguous() for x in (q, values, scales, weights, ks, ke))
        or width < length
        or width % 4
    ):
        return None
    keys = slice(key_offset, key_offset + length)
    bounds = _exponent_bounds(q, scales[keys])
    k = torch.empty((length, 128), device=q.device, dtype=torch.bfloat16)
    zeros = torch.empty_like(ks)
    ends = torch.empty_like(ke)
    fp4_ends = torch.empty_like(ke)
    _prepare_windows[(triton.cdiv(q.shape[0], 256),)](
        bounds, ks, ke, zeros, ends, fp4_ends, q.shape[0], 256
    )
    _dequant_prepared_k[(triton.cdiv(length * 128, 1024),)](
        values[keys], scales[keys], k, bounds, length, 1024
    )
    return PreparedRequest(
        q, k, weights, zeros, ends, kv, ks, fp4_ends, bounds, width, length
    )


def balanced_step(state, count, step):
    # Rebalance only when a prepared BF16 request would leave a packed tail.
    # Never increase the number of rows or bytes allowed by the score budget.
    if state is None or not BALANCE_CHUNKS or count <= step:
        return step
    tail = count % step
    if not 0 < tail < 256:
        return step
    chunks = triton.cdiv(count, step)
    candidate = triton.cdiv(triton.cdiv(count, chunks), 32) * 32
    last = count - candidate * (chunks - 1)
    if last < 256 or candidate > step:
        return step
    return candidate


def score_prepared(state, start, end):
    if state is None or not eligible(end - start, state.length):
        return None
    from lightop.attention import fp8_fp4_mqa_logits, mqa_logits

    rows = slice(start, end)
    q = state.q[rows]
    weights = state.weights[rows]
    # The dense FP4 op initializes the shared output to -inf. Device-only
    # windows leave exactly one scorer active. BF16 with clean_logit=False
    # leaves entire empty tiles untouched, including the FP4 fallback.
    logits = fp8_fp4_mqa_logits(
        (q, None), state.kv, weights, state.fp4_starts[rows],
        state.fp4_ends[rows], False, state.width,
    )
    ends = state.ends[rows]
    mqa_logits(
        q,
        state.k,
        weights,
        state.starts[rows],
        ends,
        clean_logit=False,
        D_out=logits,
    )
    # A partially covered BF16 tile can write past an individual row's end.
    _mask_bf16_tail[(end - start,)](
        logits, ends, state.bounds, state.length, state.width, 1024
    )
    return logits
