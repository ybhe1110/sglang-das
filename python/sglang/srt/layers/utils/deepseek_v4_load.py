"""CPU-safe streaming checkpoint transforms for DeepSeek V4 and V4.1."""

from __future__ import annotations

import logging
from typing import Iterable, Tuple

import torch

from sglang.srt.layers.utils.common import get_layer_id
from sglang.srt.utils.runai_utils import RUNAI_STREAMER_TENSOR_ATTR

logger = logging.getLogger(__name__)


def local_layer_weights(
    weights: Iterable[Tuple[str, torch.Tensor]], start: int, end: int
) -> Iterable[Tuple[str, torch.Tensor]]:
    """Discard other pipeline stages before any pairing or dequantization."""
    for name, tensor in weights:
        if name.startswith(("layers.", "model.layers.")):
            layer_id = get_layer_id(name)
            if layer_id is not None and not start <= layer_id < end:
                continue
        yield name, tensor


_DSV41_DEQUANT_CHUNK_BYTES = 4 << 20


def _dequant_dsv41_cpu(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize a channelwise head or block-scaled wo_a with one FP32 tile."""
    height, width = weight.shape
    groups, columns = scale.shape
    if min(height, width, groups, columns) <= 0 or height % groups or width % columns:
        raise ValueError(f"Invalid FP8 scale shape {scale.shape} for {weight.shape}")
    block_rows, block_cols = height // groups, width // columns
    # Each tile must cover whole scale groups, including the last short tile.
    groups_per_tile = max(1, _DSV41_DEQUANT_CHUNK_BYTES // (block_rows * width * 4))
    rows = min(groups, groups_per_tile) * block_rows
    out = torch.empty_like(weight, dtype=torch.bfloat16)
    scratch = torch.empty((rows, width), device="cpu", dtype=torch.float32)
    for start in range(0, height, rows):
        block = slice(start, start + rows)
        tmp = scratch[: weight[block].shape[0]]
        tmp.copy_(weight[block])
        scales = scale[start // block_rows : (start + rows) // block_rows].float()
        tmp.view(-1, block_rows, columns, block_cols).mul_(scales[:, None, :, None])
        out[block].copy_(tmp)
    return out


def _dequant_fp8(
    weight: torch.Tensor, scale: torch.Tensor, *, limit_load_memory: bool = False
) -> torch.Tensor:
    assert (
        weight.dtype == torch.float8_e4m3fn
    ), f"expected fp8_e4m3fn, got {weight.dtype}"
    assert scale.dtype in (
        torch.float8_e8m0fnu,
        torch.float32,
    ), f"expected fp8_e8m0fnu or float32, got {scale.dtype}"

    if limit_load_memory and weight.device.type == "cpu":
        return _dequant_dsv41_cpu(weight, scale)

    from einops import rearrange

    # Block size is per-checkpoint: V4 128x128, V4.1 32x32.
    bn = weight.shape[0] // scale.shape[0]
    bk = weight.shape[1] // scale.shape[1]
    weight_f32 = rearrange(
        weight.float(), "(sn bn) (sk bk) -> sn bn sk bk", bn=bn, bk=bk
    )
    result = rearrange(
        weight_f32 * scale.float()[:, None, :, None], "sn bn sk bk -> (sn bn) (sk bk)"
    )

    return result.to(torch.bfloat16)


def _clone_if_runai_streamed_tensor(tensor: torch.Tensor) -> torch.Tensor:
    # Only a real streamer reuses its buffer. A retained safetensors
    # view keeps its mapping alive without materializing a private copy.
    if getattr(tensor, RUNAI_STREAMER_TENSOR_ATTR, False):
        return tensor.clone().detach()
    return tensor


def _dequant_fp8_wo_a_streaming(
    weights: Iterable[Tuple[str, torch.Tensor]],
    *,
    limit_load_memory: bool = False,
) -> Iterable[Tuple[str, torch.Tensor]]:
    pending: dict[str, dict[str, torch.Tensor]] = {}
    saw_wo_a_scale = False
    emitted = False

    for name, tensor in weights:
        if name.endswith(".wo_a.weight"):
            # Unscaled weights must reach their loader before advancing the
            # stream. Otherwise BF16 layers pile up until the end of the shard set.
            if tensor.dtype == torch.int8 or (
                limit_load_memory
                and tensor.dtype in (torch.bfloat16, torch.float16, torch.float32)
            ):
                yield name, tensor
                continue
            prefix = name[: -len(".weight")]
            bucket = pending.setdefault(prefix, {})
            scale = bucket.pop("scale", None)
            if scale is not None:
                pending.pop(prefix, None)
                emitted = True
                yield name, _dequant_fp8(
                    tensor, scale, limit_load_memory=limit_load_memory
                )
                del scale
            else:
                bucket["weight"] = _clone_if_runai_streamed_tensor(tensor)
            continue

        if name.endswith((".wo_a.scale", ".wo_a.weight_scale_inv")):
            saw_wo_a_scale = True
            prefix = name[: name.rindex(".wo_a.") + len(".wo_a")]
            bucket = pending.setdefault(prefix, {})
            weight = bucket.pop("weight", None)
            if weight is not None:
                pending.pop(prefix, None)
                emitted = True
                result = _dequant_fp8(
                    weight, tensor, limit_load_memory=limit_load_memory
                )
                # The last delayed weight can keep an entire mapped shard live.
                # Release it before the destination loader touches the output.
                del weight
                yield prefix + ".weight", result
                del result
            else:
                bucket["scale"] = _clone_if_runai_streamed_tensor(tensor)
            continue

        yield name, tensor

    if emitted:
        logger.info("Finished streaming dequant fp8 wo_a")
    for prefix, bucket in pending.items():
        if "weight" in bucket:
            assert not saw_wo_a_scale, f"{prefix}.scale is missing"
            yield prefix + ".weight", bucket["weight"]
        if "scale" in bucket:
            yield prefix + ".scale", bucket["scale"]


def _dequant_fp8_lm_head_streaming(
    weights: Iterable[Tuple[str, torch.Tensor]],
    *,
    limit_load_memory: bool = False,
) -> Iterable[Tuple[str, torch.Tensor]]:
    """Dequantize a serialized channelwise FP8 head for a BF16 destination.

    Only the top-level head is handled; draft heads and non-FP8 weights retain
    their existing loading path. Pending RunAI buffers must survive reuse.
    """
    weight_name, scale_name = "head.weight", "head.weight_scale_inv"
    pending: dict[str, torch.Tensor] = {}
    passthrough = False
    for name, tensor in weights:
        if name not in (weight_name, scale_name) or passthrough:
            yield name, tensor
            continue
        if name == weight_name and tensor.dtype != torch.float8_e4m3fn:
            passthrough = True
            if "scale" in pending:
                yield scale_name, pending.pop("scale")
            yield name, tensor
            continue
        key = "weight" if name == weight_name else "scale"
        # Only the first operand must survive advancing the weight iterator.
        pending[key] = (
            tensor
            if limit_load_memory and pending and key not in pending
            else _clone_if_runai_streamed_tensor(tensor)
        )
        if len(pending) == 2:
            weight, scale = pending.pop("weight"), pending.pop("scale")
            if scale.ndim == 1:
                scale = scale.unsqueeze(-1)
            if scale.shape != (weight.shape[0], 1):
                raise ValueError(
                    f"{scale_name}: expected channelwise scale "
                    f"{(weight.shape[0], 1)}, got {tuple(scale.shape)}"
                )
            if limit_load_memory and weight.device.type == "cpu" and weight.ndim == 2:
                result = _dequant_dsv41_cpu(weight, scale)
            else:
                result = (weight.float() * scale.float()).to(torch.bfloat16)
            del weight, scale
            yield weight_name, result
            del result
            logger.info("Finished streaming dequant fp8 lm_head")
    if pending:
        raise ValueError(
            "FP8 head.weight and head.weight_scale_inv must both be present; "
            f"got {sorted(pending)}"
        )
