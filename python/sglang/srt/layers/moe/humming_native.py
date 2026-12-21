"""Shared N32 layout and execution checks for Humming Native MegaMoE."""

import math
from functools import lru_cache

import torch

from sglang.srt.environ import envs


@lru_cache(maxsize=1)
def is_humming_native_enabled() -> bool:
    if envs.SGLANG_HCU_MEGAMOE_BACKEND.get() != "humming_native":
        return False
    if (
        not envs.SGLANG_ENABLE_HUMMING_MOE.get()
        or envs.SGLANG_HCU_W4A8_MOE_GEMM_BACKEND.get() != "humming"
    ):
        raise ValueError("Humming Native requires Humming W4A8 N32 expert weights")
    from humming.ops import hip_megamoe  # noqa: F401

    return True


def _n32_view(weight, scale):
    # Both SGLang loaders already packed these words and restored the channel
    # scales. A view exposes the N32 panels without another resident copy.
    if weight.ndim != 3 or weight.dtype != torch.int32 or not weight.is_contiguous():
        raise ValueError("Expected a contiguous int32 Humming N32 expert tensor")
    local, n, words = weight.shape
    if (
        not local
        or not n
        or not words
        or n % 512
        or words % 32
        or weight.data_ptr() % 16
    ):
        raise ValueError(f"Invalid N32 panel shape or alignment: {tuple(weight.shape)}")
    if scale.ndim == 3 and scale.shape[-1] == 1:
        scale = scale.squeeze(-1)
    if (
        scale.shape != (local, n)
        or scale.device != weight.device
        or scale.dtype != torch.float32
        or not scale.is_contiguous()
    ):
        raise ValueError("Expected contiguous FP32 channel scales on the weight device")
    return weight.view(local, words // 32, n // 512, 4, 16, 64, 4), scale


def _expert_weights(experts):
    w13, s13 = _n32_view(experts.w13_weight, experts.w13_weight_scale)
    w2, s2 = _n32_view(experts.w2_weight, experts.w2_weight_scale)
    if (
        w13.device != w2.device
        or w13.shape[0] != w2.shape[0]
        or w13.shape[1] * 256 != s2.shape[1]
        or w2.shape[1] * 512 != s13.shape[1]
    ):
        raise ValueError("Humming W13 and W2 dimensions do not agree")
    return w13, s13, w2, s2


def _swiglu_limit(moe):
    values = {
        float(value)
        for source in (moe.config, moe.experts.moe_runner_config, moe)
        if (value := getattr(source, "swiglu_limit", None)) is not None
    }
    if not values:
        return None
    if len(values) != 1:
        raise ValueError(f"Inconsistent SwiGLU limits: {sorted(values)}")
    value = values.pop()
    if value <= 0 or not math.isfinite(value):
        raise ValueError(f"Invalid SwiGLU limit: {value}")
    return value
