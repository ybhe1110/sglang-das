"""BF16/FP8 DSV4.1 Markov projection and greedy candidates on gfx938."""

import torch
import triton
import triton.language as tl

_VOCAB_TILE = 128
_CANDIDATE_WIDTH = 4096


@triton.jit
def _first_max(value_a, index_a, value_b, index_b):
    nan_a, nan_b = value_a != value_a, value_b != value_b
    tied = (value_a == value_b) | (nan_a & nan_b)
    take_a = (nan_a & ~nan_b) | (~nan_b & (value_a > value_b))
    take_a |= tied & (index_a <= index_b)
    return tl.where(take_a, value_a, value_b), tl.where(take_a, index_a, index_b)


@triton.jit
def _markov_partial_kernel(
    Base,
    Prev,
    Embed,
    Weight,
    Partial,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    VOCAB: tl.constexpr,
    VOCAB_START: tl.constexpr,
    PARTS: tl.constexpr,
    BASE_STRIDE: tl.constexpr,
    PREV_STRIDE: tl.constexpr,
    EMBED_STRIDE: tl.constexpr,
    WEIGHT_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.arange(0, BLOCK_M)
    token = tl.load(Prev + row * PREV_STRIDE, row < ROWS, other=0)
    column = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, 64)
    accum = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for part in range(4):
        offset = part * 64 + inner
        embedding = tl.load(
            Embed + token[:, None] * EMBED_STRIDE + offset[None, :],
            (row[:, None] < ROWS)
            & (token[:, None] >= 0)
            & (token[:, None] < VOCAB),
            other=0,
        )
        weight = tl.load(
            Weight + column[None, :] * WEIGHT_STRIDE + offset[:, None],
            column[None, :] < WIDTH,
            other=0,
        )
        accum = tl.dot(embedding, weight, accum)
    base = tl.load(
        Base + row[:, None] * BASE_STRIDE + column[None, :],
        (row[:, None] < ROWS) & (column[None, :] < WIDTH),
        other=0,
    ).to(tl.float32)
    # Match F.linear(..., BF16 weight) followed by the DSV4.1 FP32 add.
    score = base + accum.to(tl.bfloat16).to(tl.float32)
    score = tl.where(column[None, :] < WIDTH, score, -float("inf"))
    index = tl.broadcast_to(
        tl.where(column < WIDTH, column + VOCAB_START, 2147483647)[None, :],
        (BLOCK_M, BLOCK_N),
    )
    value, index = tl.reduce((score, index), 1, _first_max)
    dest = (row * PARTS + tile) * 2
    tl.store(Partial + dest, value, row < ROWS)
    tl.store(Partial + dest + 1, index.to(tl.float32, bitcast=True), row < ROWS)


@triton.jit
def _e4m3fn_bytes_to_bf16(raw):
    """Decode E4M3FN without backend FP8 load or conversion instructions."""
    raw = raw.to(tl.uint32)
    exponent = (raw >> 3) & 15
    mantissa = raw & 7
    # E4M3FN has bias 7; exponent 15 is finite except mantissa 7 (NaN).
    normal_bits = ((exponent + 120) << 23) | (mantissa << 20)
    subnormal = mantissa.to(tl.float32) * 0.001953125  # mantissa * 2**-9
    bits = tl.where(exponent == 0, subnormal.to(tl.uint32, bitcast=True), normal_bits)
    bits = tl.where((exponent == 15) & (mantissa == 7), 0x7FC00000, bits)
    bits = bits | ((raw & 128) << 24)
    return bits.to(tl.float32, bitcast=True).to(tl.bfloat16)


@triton.jit
def _markov_fp8_partial_kernel(
    Base,
    Prev,
    Embed,
    EmbedScale,
    Weight,
    WeightScale,
    Partial,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    VOCAB: tl.constexpr,
    VOCAB_START: tl.constexpr,
    PARTS: tl.constexpr,
    BASE_STRIDE: tl.constexpr,
    PREV_STRIDE: tl.constexpr,
    EMBED_STRIDE: tl.constexpr,
    EMBED_SCALE_STRIDE: tl.constexpr,
    WEIGHT_STRIDE: tl.constexpr,
    WEIGHT_SCALE_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.arange(0, BLOCK_M)
    token = tl.load(Prev + row * PREV_STRIDE, row < ROWS, other=0)
    valid_token = (row < ROWS) & (token >= 0) & (token < VOCAB)
    column = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, 64)
    accum = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    # Some HCU Triton versions reject even the integer-zero fill for a masked
    # fp8e4nv load. Reading bytes also avoids unsupported native FP8 casts.
    embed_bytes = Embed.to(tl.pointer_type(tl.uint8))
    weight_bytes = Weight.to(tl.pointer_type(tl.uint8))
    for part in range(4):
        offset = part * 64 + inner
        # E4M3 values are exactly representable in BF16. gfx938 uses BF16
        # MFMA on the decoded FP8 operands; do not fold the scales into them.
        embedding = _e4m3fn_bytes_to_bf16(
            tl.load(
                embed_bytes + token[:, None] * EMBED_STRIDE + offset[None, :],
                valid_token[:, None],
                other=0,
            )
        )
        weight = _e4m3fn_bytes_to_bf16(
            tl.load(
                weight_bytes + column[None, :] * WEIGHT_STRIDE + offset[:, None],
                column[None, :] < WIDTH,
                other=0,
            )
        )
        accum = tl.dot(embedding, weight, accum)
    xs = tl.load(
        EmbedScale + token * EMBED_SCALE_STRIDE, valid_token, other=0
    )
    ws = tl.load(
        WeightScale + column * WEIGHT_SCALE_STRIDE, column < WIDTH, other=0
    )
    # Per-token A scale and per-channel B scale apply to the FP32 dot, then
    # the projection rounds to BF16 before the existing FP32 base-logit add.
    projection = (accum * xs[:, None]) * ws[None, :]
    base = tl.load(
        Base + row[:, None] * BASE_STRIDE + column[None, :],
        (row[:, None] < ROWS) & (column[None, :] < WIDTH),
        other=0,
    ).to(tl.float32)
    score = base + projection.to(tl.bfloat16).to(tl.float32)
    score = tl.where(column[None, :] < WIDTH, score, -float("inf"))
    index = tl.broadcast_to(
        tl.where(column < WIDTH, column + VOCAB_START, 2147483647)[None, :],
        (BLOCK_M, BLOCK_N),
    )
    value, index = tl.reduce((score, index), 1, _first_max)
    dest = (row * PARTS + tile) * 2
    tl.store(Partial + dest, value, row < ROWS)
    tl.store(Partial + dest + 1, index.to(tl.float32, bitcast=True), row < ROWS)


@triton.jit
def _compact_partial_kernel(
    Partial,
    Out,
    PARTS: tl.constexpr,
    OUT_PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    offset = part * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(
        Partial + (row * PARTS + offset) * 2,
        offset < PARTS,
        other=-float("inf"),
    )
    index = tl.load(
        Partial + (row * PARTS + offset) * 2 + 1,
        offset < PARTS,
        other=0,
    ).to(tl.int32, bitcast=True)
    index = tl.where(offset < PARTS, index, 2147483647)
    value, index = tl.reduce((value, index), 0, _first_max)
    tl.store(Out + (row * OUT_PARTS + part) * 2, value)
    tl.store(
        Out + (row * OUT_PARTS + part) * 2 + 1,
        index.to(tl.float32, bitcast=True),
    )


def supports_dsv41_markov_partials(
    base,
    prev,
    embedding,
    weight,
    *,
    vocab_size,
    embedding_scale=None,
    weight_scale=None,
):
    """Shape/dtype gate; the runtime separately checks gfx938 and model policy."""
    if not (
        base.ndim == 2
        and 1 <= base.shape[0] <= 32
        and base.shape[1] > 0
        and base.stride(1) == 1
        and base.dtype in (torch.bfloat16, torch.float32)
        and base.is_cuda
        and prev.shape == (base.shape[0],)
        and prev.dtype in (torch.int32, torch.int64)
        and embedding.ndim == weight.ndim == 2
        and embedding.shape[0] >= vocab_size > 0
        and embedding.shape[1] == weight.shape[1] == 256
        and weight.shape[0] <= base.shape[1]
        and embedding.stride(1) == weight.stride(1) == 1
        and prev.device == embedding.device == weight.device == base.device
    ):
        return False
    if embedding_scale is None and weight_scale is None:
        return embedding.dtype == weight.dtype == torch.bfloat16
    return (
        embedding.dtype == weight.dtype == torch.float8_e4m3fn
        and embedding_scale is not None
        and weight_scale is not None
        and embedding_scale.shape == (embedding.shape[0], 1)
        and weight_scale.shape == (weight.shape[0], 1)
        and embedding_scale.dtype == weight_scale.dtype == torch.float32
        and embedding_scale.device == weight_scale.device == base.device
    )


def dsv41_markov_greedy_partials(
    base, prev, embedding, weight, *, vocab_start, vocab_size, out
):
    """Write [rows, ceil(padded shard / 128), 2] (score, ID-bits) pairs.

    The caller owns the FP32 contiguous scratch. Empty vocab shards still write
    invalid candidates. NaNs win and ties take the lowest global token, matching
    DSV4.1's existing sharded greedy sampler. No full-vocab bias is stored.
    """
    rows, padded_width = base.shape
    parts = triton.cdiv(padded_width, _VOCAB_TILE)
    assert supports_dsv41_markov_partials(
        base, prev, embedding, weight, vocab_size=vocab_size
    )
    assert 0 <= vocab_start <= vocab_size
    assert vocab_start + weight.shape[0] <= vocab_size
    assert out.shape == (rows, parts, 2) and out.is_contiguous()
    assert out.dtype == torch.float32 and out.device == base.device
    _markov_partial_kernel[(parts,)](
        base,
        prev,
        embedding,
        weight,
        out,
        rows,
        weight.shape[0],
        vocab_size,
        vocab_start,
        parts,
        base.stride(0),
        prev.stride(0),
        embedding.stride(0),
        weight.stride(0),
        16 if rows <= 16 else 32,
        _VOCAB_TILE,
        num_warps=4,
        num_stages=2,
        matrix_instr_nonkdim=16,
    )


def dsv41_markov_fp8_greedy_partials(
    base,
    prev,
    embedding,
    embedding_scale,
    weight,
    weight_scale,
    *,
    vocab_start,
    vocab_size,
    out,
):
    """Fuse cached E4M3 lookup, scaled projection, add and tile top-1.

    ``embedding``/``embedding_scale`` must come from the same LightOp
    per-token quantizer as the unfused Markov path. Weight scales are sliced
    together with the TP-local weight. No activation quantization or full-vocab
    projection buffer is created per step.
    """
    assert supports_dsv41_markov_partials(
        base,
        prev,
        embedding,
        weight,
        vocab_size=vocab_size,
        embedding_scale=embedding_scale,
        weight_scale=weight_scale,
    )
    rows, padded_width = base.shape
    parts = triton.cdiv(padded_width, _VOCAB_TILE)
    assert 0 <= vocab_start <= vocab_size
    assert vocab_start + weight.shape[0] <= vocab_size
    assert out.shape == (rows, parts, 2) and out.is_contiguous()
    assert out.dtype == torch.float32 and out.device == base.device
    _markov_fp8_partial_kernel[(parts,)](
        base,
        prev,
        embedding,
        embedding_scale,
        weight,
        weight_scale,
        out,
        rows,
        weight.shape[0],
        vocab_size,
        vocab_start,
        parts,
        base.stride(0),
        prev.stride(0),
        embedding.stride(0),
        embedding_scale.stride(0),
        weight.stride(0),
        weight_scale.stride(0),
        16 if rows <= 16 else 32,
        _VOCAB_TILE,
        num_warps=4,
        num_stages=2,
        matrix_instr_nonkdim=16,
        enable_fp_fusion=False,
    )


def dsv41_compact_markov_partials(partials, *, out):
    """Compress 128-wide tile winners to the existing 4096-wide TP payload."""
    rows, parts, pair = partials.shape
    block = _CANDIDATE_WIDTH // _VOCAB_TILE
    out_parts = triton.cdiv(parts, block)
    assert pair == 2 and partials.is_contiguous()
    assert partials.dtype == torch.float32 and partials.is_cuda
    assert out.shape == (rows, out_parts, 2) and out.is_contiguous()
    assert out.dtype == partials.dtype and out.device == partials.device
    _compact_partial_kernel[(rows, out_parts)](
        partials, out, parts, out_parts, block, num_warps=4
    )


@triton.jit
def _sharded_greedy_finish_kernel(
    P,
    OUT,
    BS: tl.constexpr,
    PARTS: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    valid = i < PARTS * WORLD
    rank, part = i // PARTS, i % PARTS
    offset = ((rank * BS + row) * PARTS + part) * 2
    value = tl.load(P + offset, valid, -float("inf"))
    idx = tl.load(P + offset + 1, valid, 0).to(tl.int32, bitcast=True)
    # The NVLink push transport changes +0 to -0 as its Lamport sentinel.
    # Indices are nonnegative int32 bits, so strip that sign bit to recover ID 0.
    idx &= 2147483647
    valid &= idx != 2147483647
    nan = valid & (value != value)
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    maximum = tl.max(tl.where(valid & ~nan, value, -float("inf")), 0)
    wins = tl.where(has_nan, nan, valid & (value == maximum))
    result = tl.min(tl.where(wins, idx, 2147483647), 0)
    tl.store(OUT + row * OUT_STRIDE, result.to(tl.int64))


def merge_sharded_greedy_partials(partials, *, rows, world_size, out):
    """Merge rank-major (score, ID-bits) pairs directly into a token column."""
    assert rows > 0 and world_size > 0
    assert partials.dtype == torch.float32 and partials.is_contiguous()
    assert partials.is_cuda
    assert partials.numel() % (world_size * rows * 2) == 0
    assert out.shape == (rows,) and out.dtype == torch.int64
    assert out.device == partials.device
    parts = partials.numel() // (world_size * rows * 2)
    assert parts > 0
    _sharded_greedy_finish_kernel[(rows,)](
        partials,
        out,
        rows,
        parts,
        world_size,
        triton.next_power_of_2(parts * world_size),
        out.stride(0),
        num_warps=4,
    )
    return out

