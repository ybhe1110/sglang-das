# SPDX-License-Identifier: Apache-2.0
"""Compensated mHC for full DeepSeek-V4.1 CP8 Prefill chunks."""

import logging
from functools import lru_cache

import torch

from sglang.srt.layers.hcu_dsv41_prefill_policy import (
    auxiliary_prefill_supported,
    gfx938_prefill_enabled,
    is_gfx938_device,
)

from .hcu_mhc_grouped_reduce import reduce_sinkhorn_rows
from .hcu_mhc_official_kernels import _hc_mix_stats_bf16x3_kernel
from .hcu_mhc_post_combine_kernel import post_combine_norm


@lru_cache(maxsize=None)
def _supported(index: int, rows: int) -> bool:
    device = torch.cuda.get_device_properties(index)
    return auxiliary_prefill_supported(
        device.gcnArchName,
        device.multi_processor_count,
        rows,
        gfx938_prefill_enabled(),
    )


@lru_cache(maxsize=None)
def _log_path(index, path, rows):
    logging.getLogger(__name__).info(
        "Unified Prefill mHC %s active on device %s (%s rows)", path, index, rows
    )


def mix_stats(hc, x):
    cfg = hc.cfg
    parts = hc.bf16_parts
    rows = x.shape[0] if x.ndim == 2 else 0
    if (
        x.ndim != 2
        or x.shape[1] != 20480
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or cfg.mult != 4
        or cfg.hidden != 5120
        or not cfg.cp_prefill
        or parts is None
        or len(parts) != 3
        or not _supported(x.device.index, rows)
    ):
        return None
    if any(
        part.shape != (24, 20480)
        or part.dtype != x.dtype
        or part.device != x.device
        or not part.is_contiguous()
        for part in parts
    ):
        return None
    # Temporaries are allocated on the caller's stream. Returned coefficients
    # have their own storage and follow the model's existing stream handoff.
    partials = torch.empty((16, rows, 24), device=x.device, dtype=torch.float32)
    squares = torch.empty((16, rows), device=x.device, dtype=torch.float32)
    pre = torch.empty((rows, 4), device=x.device, dtype=torch.float32)
    post = torch.empty_like(pre)
    comb = torch.empty((rows, 4, 4), device=x.device, dtype=torch.float32)
    block_m = 128 if rows == 4096 and is_gfx938_device(x.device.index) else 64
    _hc_mix_stats_bf16x3_kernel[((rows + block_m - 1) // block_m, 16)](
        x,
        *parts,
        partials,
        squares,
        rows,
        K=20480,
        K_PER_SLICE=1280,
        MIX_COLS=24,
        MIX_PAD=32,
        BLOCK_K=128,
        BLOCK_M=block_m,
        num_warps=4,
        num_stages=1,
    )
    reduce_sinkhorn_rows[((rows + 7) // 8,)](
        partials,
        squares,
        hc.scale,
        hc.base,
        pre,
        post,
        comb,
        rows,
        1 / 20480,
        cfg.rms_eps,
        HC=4,
        MIX=24,
        SLICES=16,
        ITERS=cfg.sinkhorn_iters,
        EPS=cfg.eps,
        ROWS=8,
        num_warps=2,
    )
    if not torch.cuda.is_current_stream_capturing():
        _log_path(x.device.index, "BF16x3 stats", rows)
    return pre, post, comb


def boundary(next_hc, y, residual, pre, post, comb):
    norm = next_hc.norm
    rows = y.shape[0] if y.ndim == 2 else 0
    if (
        y.ndim != 2
        or y.shape[1] != 5120
        or residual.shape != (rows, 4, 5120)
        or pre.shape != (rows, 4)
        or post.shape != (rows, 4)
        or comb.shape != (rows, 4, 4)
        or not (pre.dtype == post.dtype == comb.dtype == torch.float32)
        or norm.weight.dtype != torch.bfloat16
        or norm.weight.shape != (5120,)
        or residual.dtype != torch.bfloat16
        or y.dtype != torch.bfloat16
        or not y.is_cuda
        or any(
            t.device != y.device or not t.is_contiguous()
            for t in (y, residual, pre, post, comb, norm.weight)
        )
        or not _supported(y.device.index, rows)
    ):
        return None
    updated = torch.empty_like(residual)
    normalized = torch.empty_like(y)
    post_combine_norm[(rows,)](
        y,
        residual,
        norm.weight,
        post,
        comb,
        pre,
        updated,
        normalized,
        norm.variance_epsilon,
        num_warps=8,
        enable_fp_fusion=False,
    )
    stats = mix_stats(next_hc, updated.flatten(1))
    if stats is None:
        return None
    if not torch.cuda.is_current_stream_capturing():
        _log_path(y.device.index, "post/combine/norm", rows)
    return updated, normalized, stats
