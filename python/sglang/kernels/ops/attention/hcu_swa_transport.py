"""Lossless transport of the native paged SWA bytes through CP AllGather.

The installed Norm/RoPE/quantization kernel is unchanged. Only byte movement
changes; no new quantization or dequantization is introduced. Used by the guarded CP Prefill transport path.
"""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M", "OUT_BYTES"])
def pack_rows(
    CACHE,
    OUT,
    M,
    OUT_BYTES,
    DATA: tl.constexpr,
    SCALE: tl.constexpr,
    VALID_SCALE: tl.constexpr,
    PAGE: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // (DATA + SCALE), i % (DATA + SCALE)
    page, pos = row // PAGE, row % PAGE
    offset = page * PAGE_BYTES + tl.where(
        col < DATA, pos * DATA + col, PAGE * DATA + pos * SCALE + col - DATA
    )
    value = tl.load(CACHE + offset, (row < M) & (col < DATA + VALID_SCALE), 0)
    # Explicitly initialize transport padding without reading extra cache rows.
    tl.store(OUT + i, value, i < OUT_BYTES)


@triton.jit(do_not_specialize=["M", "RANK_BYTES"])
def scatter_ranked(
    SOURCE,
    LOC,
    CACHE,
    M,
    WORLD: tl.constexpr,
    RANK_BYTES,
    DATA: tl.constexpr,
    SCALE: tl.constexpr,
    VALID_SCALE: tl.constexpr,
    PAGE: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token, col = i // (DATA + SCALE), i % (DATA + SCALE)
    # Raw AllGather is rank-major, model positions are interleaved.
    src_offset = (token % WORLD) * RANK_BYTES + (token // WORLD) * (DATA + SCALE) + col
    loc = tl.load(LOC + token, token < M * WORLD, -1).to(tl.int64)
    page, pos = loc // PAGE, loc % PAGE
    valid = (token < M * WORLD) & (loc >= 0) & (col < DATA + VALID_SCALE)
    value = tl.load(SOURCE + src_offset, valid, 0)
    target = page * PAGE_BYTES + tl.where(
        col < DATA, pos * DATA + col, PAGE * DATA + pos * SCALE + col - DATA
    )
    tl.store(CACHE + target, value, valid)


def pack(cache, output, layout, page_size=256, rows=None):
    m = output.shape[0] if rows is None else rows
    assert output.numel() >= m * layout.bytes_per_token
    valid_scale = 7 if layout.value == "v4" else layout.scale_bytes
    pack_rows[(triton.cdiv(output.numel(), 1024),)](
        cache,
        output,
        m,
        output.numel(),
        layout.data_bytes,
        layout.scale_bytes,
        valid_scale,
        page_size,
        layout.page_bytes(page_size),
        1024,
        num_warps=4,
    )


def scatter(source, locations, cache, local_m, layout, world=8, page_size=256):
    rank_bytes = source.numel() // world
    assert (
        source.numel() % world == 0 and rank_bytes >= local_m * layout.bytes_per_token
    )
    valid_scale = 7 if layout.value == "v4" else layout.scale_bytes
    scatter_ranked[(triton.cdiv(locations.numel() * layout.bytes_per_token, 1024),)](
        source,
        locations,
        cache,
        local_m,
        world,
        rank_bytes,
        layout.data_bytes,
        layout.scale_bytes,
        valid_scale,
        page_size,
        layout.page_bytes(page_size),
        1024,
        num_warps=4,
    )
