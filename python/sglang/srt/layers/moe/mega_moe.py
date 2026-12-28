# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.

# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Mega-MoE forward path and expert-weight prep shared by Deepseek V2/V4."""

from __future__ import annotations

import functools
import logging
import os
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.kernels.ops.moe.dsv4 import mega_moe_pre_dispatch
from sglang.kernels.ops.moe.fill_padded_rows import _fill_padded_rows
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.dp_attention import get_attention_dp_size, get_dp_global_num_tokens
from sglang.srt.layers.moe.mega_moe_sm90 import (
    is_sm90_fp8_mega_moe_available,
    run_sm90_mega_routed,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.models.deepseek_common.utils import _device_sm
from sglang.srt.runtime_context import get_disagg, get_exec, get_forward
from sglang.srt.utils import hcu_prefill_memory, is_hcu, is_hip, is_sm100_supported
from sglang.srt.multimodal.dsv41.vl_routing import vision_topk

if TYPE_CHECKING:
    from deep_gemm import SymmBuffer

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE


_MEGA_MOE_SYMM_BUFFER: dict = {}
_W4A8_OVERLAP_STREAMS: dict = {}
_MEGA_MOE_DG_ENV_APPLIED = False
_MEGA_MOE_HCU_W8A8_PRE_DISPATCH_QUANT: Optional[Any] = None
_MEGA_MOE_HCU_W8A8_PRE_DISPATCH_QUANT_CHECKED = False
_is_hcu = is_hcu()

_HCU_MEGA_MOE_RUNTIME_DEEP_GEMM = "deep_gemm"
_HCU_MEGA_MOE_RUNTIME_MEGAMOE = "megamoe"
_HCU_MEGA_MOE_RUNTIMES = {
    _HCU_MEGA_MOE_RUNTIME_DEEP_GEMM,
    _HCU_MEGA_MOE_RUNTIME_MEGAMOE,
}

_MEGA_MOE_HCU_BACKEND_ENV = "MEGAMOE_HCU_BACKEND"
_MEGA_MOE_HCU_BACKEND_AUTO = "auto"
_MEGA_MOE_HCU_BACKEND_LL = "ll"
_MEGA_MOE_HCU_BACKEND_NORMAL = "normal"
_MEGA_MOE_HCU_NORMAL_LL_TOKEN_THRESHOLD_ENV = "MEGAMOE_HCU_NORMAL_LL_TOKEN_THRESHOLD"
_MEGA_MOE_HCU_NORMAL_LL_TOKEN_THRESHOLD = 496
_MEGA_MOE_HCU_K3_TAIL_REDUCE_ENV = "K3_USE_ASM_TAIL_REDUCE"

logger = logging.getLogger(__name__)


def _disable_hcu_megamoe_asm_tail_reduce_default() -> None:
    """Disable the standalone HCU ASM tail-reduce path before graph capture.

    MegaMoE reads this environment flag while constructing its symmetric buffer;
    setting it from the later CP dispatch selection is too late for decode graph
    capture. An explicit user value retains precedence.
    """
    if not _is_hcu:
        return
    if get_hcu_mega_moe_runtime() != _HCU_MEGA_MOE_RUNTIME_MEGAMOE:
        return
    os.environ.setdefault(_MEGA_MOE_HCU_K3_TAIL_REDUCE_ENV, "0")


def get_hcu_mega_moe_runtime() -> str:
    runtime = envs.SGLANG_HCU_MEGA_MOE_RUNTIME.get().strip().lower()
    if runtime not in _HCU_MEGA_MOE_RUNTIMES:
        raise ValueError(
            "SGLANG_HCU_MEGA_MOE_RUNTIME must be one of "
            f"{sorted(_HCU_MEGA_MOE_RUNTIMES)}, got {runtime!r}"
        )
    return runtime


_disable_hcu_megamoe_asm_tail_reduce_default()


def _is_standalone_megamoe_runtime() -> bool:
    return _is_hcu and get_hcu_mega_moe_runtime() == _HCU_MEGA_MOE_RUNTIME_MEGAMOE


def _is_pd_prefill_instance() -> bool:
    try:
        return get_disagg().disaggregation_mode == "prefill"
    except ValueError:
        return False


def _get_hcu_normal_ll_token_threshold() -> int:
    value = os.environ.get(_MEGA_MOE_HCU_NORMAL_LL_TOKEN_THRESHOLD_ENV)
    if value is None:
        return _MEGA_MOE_HCU_NORMAL_LL_TOKEN_THRESHOLD
    try:
        threshold = int(value)
    except ValueError:
        logger.warning(
            "Invalid %s=%s, fallback to %s",
            _MEGA_MOE_HCU_NORMAL_LL_TOKEN_THRESHOLD_ENV,
            value,
            _MEGA_MOE_HCU_NORMAL_LL_TOKEN_THRESHOLD,
        )
        return _MEGA_MOE_HCU_NORMAL_LL_TOKEN_THRESHOLD
    if threshold < 0:
        logger.warning(
            "Invalid %s=%s, fallback to %s",
            _MEGA_MOE_HCU_NORMAL_LL_TOKEN_THRESHOLD_ENV,
            value,
            _MEGA_MOE_HCU_NORMAL_LL_TOKEN_THRESHOLD,
        )
        return _MEGA_MOE_HCU_NORMAL_LL_TOKEN_THRESHOLD
    return threshold


def _select_hcu_megamoe_backend_by_tokens(selector_tokens: int) -> str:
    if selector_tokens < 0:
        raise ValueError("MegaMoE backend selector token count must be non-negative")
    if is_dsa_enable_prefill_cp():
        # CP prefill uses rank barriers and local reduction. The standalone
        # HCU LL/tail-reduce path can VMFault under sustained CP traffic.
        os.environ.setdefault(_MEGA_MOE_HCU_K3_TAIL_REDUCE_ENV, "0")
    if _is_pd_prefill_instance():
        return _MEGA_MOE_HCU_BACKEND_NORMAL

    mode = os.environ.get(_MEGA_MOE_HCU_BACKEND_ENV, _MEGA_MOE_HCU_BACKEND_AUTO)
    mode = mode.strip().lower()
    if mode == _MEGA_MOE_HCU_BACKEND_AUTO:
        if is_dsa_enable_prefill_cp():
            return _MEGA_MOE_HCU_BACKEND_NORMAL
        return (
            _MEGA_MOE_HCU_BACKEND_LL
            if selector_tokens <= _get_hcu_normal_ll_token_threshold()
            else _MEGA_MOE_HCU_BACKEND_NORMAL
        )
    if mode in {_MEGA_MOE_HCU_BACKEND_LL, _MEGA_MOE_HCU_BACKEND_NORMAL}:
        return mode
    raise ValueError(
        f"{_MEGA_MOE_HCU_BACKEND_ENV} must be one of "
        f"{[_MEGA_MOE_HCU_BACKEND_AUTO, _MEGA_MOE_HCU_BACKEND_LL, _MEGA_MOE_HCU_BACKEND_NORMAL]}, "
        f"got {mode!r}"
    )


def _select_hcu_megamoe_backend(selector_tokens: int, buf) -> str:
    backend = _select_hcu_megamoe_backend_by_tokens(selector_tokens)
    if backend == _MEGA_MOE_HCU_BACKEND_LL:
        from megamoe.dcu_megamoe_opt.v3_config import staged_v3_capability_supported

        if not staged_v3_capability_supported(
            quant="fp8",
            backend="ll",
            num_ranks=buf.group.size(),
            num_experts=buf.num_experts,
            num_topk=buf.num_topk,
            hidden=buf.hidden,
            intermediate_hidden=buf.intermediate_hidden,
        ):
            # V4.1 target and DSpark shapes use the dynamic NORMAL kernel.
            # An explicit unsupported LL request must not silently change mode.
            if os.getenv(_MEGA_MOE_HCU_BACKEND_ENV, "auto").strip().lower() == "ll":
                raise ValueError(
                    "standalone MegaMoE LL does not support this model shape; use normal or auto"
                )
            return _MEGA_MOE_HCU_BACKEND_NORMAL
    return backend


def _get_hcu_cuda_graph_max_tokens_per_rank(
    num_max_tokens_per_rank: int,
    selector_tokens: int,
) -> int:
    graph_tokens = max(
        _get_hcu_normal_ll_token_threshold(),
        int(selector_tokens),
        1,
    )
    if graph_tokens > num_max_tokens_per_rank:
        raise ValueError(
            "Standalone HCU MegaMoE CUDA graph requires "
            "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK to be at "
            f"least {graph_tokens}, got {num_max_tokens_per_rank}"
        )
    return graph_tokens


def _get_hcu_w8a8_pre_dispatch_quant():
    global _MEGA_MOE_HCU_W8A8_PRE_DISPATCH_QUANT
    global _MEGA_MOE_HCU_W8A8_PRE_DISPATCH_QUANT_CHECKED

    if _MEGA_MOE_HCU_W8A8_PRE_DISPATCH_QUANT_CHECKED:
        return _MEGA_MOE_HCU_W8A8_PRE_DISPATCH_QUANT

    try:
        from lightop.quant import per_token_quant_fp8

        _MEGA_MOE_HCU_W8A8_PRE_DISPATCH_QUANT = per_token_quant_fp8
    except Exception as exc:
        logger.warning(
            "lightop per-token FP8 quantization is unavailable; falling back "
            "to megamoe.cast_to_fp8_channelwise: %s",
            exc,
        )
        _MEGA_MOE_HCU_W8A8_PRE_DISPATCH_QUANT = None
    _MEGA_MOE_HCU_W8A8_PRE_DISPATCH_QUANT_CHECKED = True
    return _MEGA_MOE_HCU_W8A8_PRE_DISPATCH_QUANT


def _try_stage_standalone_megamoe_inputs(hidden_states, topk_ids, topk_weights, buf):
    # Eager validation and dispatch cost more than the saved copies on small inputs.
    # Use workload size so this policy is independent of the device and quant dtype.
    if (
        not envs.SGLANG_OPT_DSV41_SMALL_OP_FUSION.get()
        or hidden_states.ndim != 2
        or hidden_states.shape[0] < 1024
        or hidden_states.numel() < 4 * 1024 * 1024
    ):
        return False
    from sglang.kernels.ops.moe.per_token_quant_stage import (
        try_quantize_and_stage_moe_inputs,
    )

    return try_quantize_and_stage_moe_inputs(
        hidden_states,
        topk_ids,
        topk_weights,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
    )


def _prepare_standalone_megamoe_inputs(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    buf,
    num_tokens: int,
) -> None:
    quant = _get_hcu_w8a8_pre_dispatch_quant()
    if quant is not None and _try_stage_standalone_megamoe_inputs(
        hidden_states, topk_ids, topk_weights, buf
    ):
        return
    if quant is not None:
        quant_input = (
            hidden_states
            if hidden_states.is_contiguous()
            else hidden_states.contiguous()
        )
        quant(
            quant_input,
            dtype=buf.x.dtype,
            out_q=buf.x[:num_tokens],
            # MegaMoE stores one FP32 scale per token as a flat buffer, while
            # the public LightOp wrapper validates the per-token scale output
            # as [num_tokens, 1]. The view preserves the underlying symmetric
            # buffer layout expected by MegaMoE.
            out_scale=buf.x_sf[:num_tokens].view(num_tokens, 1),
        )
    else:
        import megamoe

        x_fp8, x_scale = megamoe.cast_to_fp8_channelwise(hidden_states)
        buf.x[:num_tokens].copy_(x_fp8)
        buf.x_sf[:num_tokens].copy_(x_scale)

    buf.topk_idx[:num_tokens].copy_(topk_ids.to(buf.topk_idx.dtype))
    buf.topk_weights[:num_tokens].copy_(topk_weights.to(buf.topk_weights.dtype))


@torch.inference_mode()
def set_mega_moe_cuda_graph_num_tokens(num_tokens: int) -> None:
    if not _is_standalone_megamoe_runtime():
        return
    for buf in _MEGA_MOE_SYMM_BUFFER.values():
        graph_num_tokens = getattr(buf, "cuda_graph_num_tokens", None)
        if graph_num_tokens is not None:
            graph_num_tokens.fill_(num_tokens)


def _apply_mega_moe_dg_env() -> None:
    """Forward sglang's FP4/MXF4 opt-in flags to DeepGEMM via env vars.

    DeepGEMM reads `DG_USE_FP4_ACTS` (and `DG_USE_MXF4_KIND`) at host-function
    call time — both `get_symm_buffer_for_mega_moe` and `fp8_fp4_mega_moe`.
    Forwarding once at first use is sufficient (these are static config
    flags, not per-request state) and matches the `setdefault` pattern so
    explicit `DG_USE_*` overrides from outside still win.
    """
    global _MEGA_MOE_DG_ENV_APPLIED
    if _MEGA_MOE_DG_ENV_APPLIED:
        return
    if envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_USE_FP4_ACTS.get():
        os.environ.setdefault("DG_USE_FP4_ACTS", "1")
    if envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_USE_MXF4_KIND.get():
        os.environ.setdefault("DG_USE_MXF4_KIND", "1")
    _MEGA_MOE_DG_ENV_APPLIED = True


_is_hip = is_hip()


def _use_amd_flydsl_mega_moe() -> bool:
    # aiter MegaMoEv2 exists only on ROCm; the platform check keeps the env from
    # diverting a CUDA run into a path whose kernels it does not have. HCU reports
    # as HIP but has neither those kernels; it runs its own MegaMoE runtimes.
    return _is_hip and not _is_hcu and envs.SGLANG_AMD_USE_FLYDSL_MEGA_MOE.get()


def _mega_moe_mma_type(experts) -> str:
    if _is_hcu:
        # HCU W4A8 experts predate upstream per-layer NVFP4/W4A4 flags.
        return (
            "nvfp4xnvfp4"
            if getattr(experts, "_mega_moe_nvfp4", False)
            else (
                "mxf4xmxf4" if getattr(experts, "_mega_moe_w4a4", False) else "fp8xfp4"
            )
        )
    if experts._mega_moe_nvfp4:
        return "nvfp4xnvfp4"
    # Per layer: a draft may differ from the target (draft_model_build_scope).
    return "mxf4xmxf4" if experts._mega_moe_w4a4 else "fp8xfp4"


@functools.lru_cache(maxsize=1)
def _mega_moe_max_num_sms() -> Optional[int]:
    if _device_sm < 100:
        # The SM90 MegaMoE implementation does not use the whole-grid clustered
        # launch that needs a residency margin.
        return None

    # Physical count, not deep_gemm.get_num_sms(): two-batch overlap and the DSA
    # indexer reconfigure that process-wide, so reserving on top would compound.
    num_sms = torch.cuda.get_device_properties(device="cuda").multi_processor_count
    reserved_num_sms = max(envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.get(), 0)
    return max(2, num_sms - reserved_num_sms)


@contextmanager
def _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
    max_num_sms = _mega_moe_max_num_sms()
    if max_num_sms is None:
        yield
        return

    current_num_sms = deep_gemm.get_num_sms()
    # Stay under an outer context's budget instead of claiming SMs back from it.
    target_num_sms = min(max_num_sms, current_num_sms)
    # Round down: the clustered launch needs an even CTA count.
    target_num_sms -= target_num_sms % 2
    if target_num_sms == current_num_sms:
        yield
        return

    deep_gemm.set_num_sms(target_num_sms)
    try:
        yield
    finally:
        deep_gemm.set_num_sms(current_num_sms)


def check_mega_moe_shapes(hidden: int, intermediate: int, mma_type: str) -> None:
    # SGLang's pre-dispatch requires 16-byte input SF rows (hidden % 512).
    # The pinned DeepGEMM FP8/FP4 path copies intermediate scales separately
    # from token TMA loads, so intermediate % 128 suffices, including V4.1
    # Flash's 2304-wide intermediate dimension.
    # Keep the existing restrictions on the other MMA paths.
    scale_group = 16 if mma_type == "nvfp4xnvfp4" else 32
    align = 128 if mma_type == "fp8xfp4" else 16 * scale_group
    hidden_align = 16 * scale_group
    if hidden % hidden_align != 0 or intermediate % align != 0:
        raise ValueError(
            f"DeepGEMM MegaMoE ({mma_type}) needs hidden_size to be a multiple "
            f"of {hidden_align} and moe_intermediate_size to be a multiple of "
            f"{align}; got "
            f"hidden_size={hidden}, moe_intermediate_size={intermediate}. "
            "Use another --moe-a2a-backend for this model."
        )


def _get_mega_moe_symm_buffer(
    group,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_shared_experts: int = 0,
    *,
    mma_type: str,
    runtime: str = _HCU_MEGA_MOE_RUNTIME_DEEP_GEMM,
    cuda_graph_max_tokens_per_rank: Optional[int] = None,
    quant_mode: str = "fp8",
) -> SymmBuffer:
    if _is_hcu and runtime == _HCU_MEGA_MOE_RUNTIME_MEGAMOE:
        import megamoe

        package_key = _HCU_MEGA_MOE_RUNTIME_MEGAMOE
        factory = megamoe.get_symm_buffer_for_mega_moe
        # The standalone runtime does not launch through deep_gemm, so the grid
        # budget below neither applies to it nor belongs in its key.
        num_sms_ctx = nullcontext()
        get_num_sms = None
    elif _is_hcu:
        import deepgemm.mega

        package_key = _HCU_MEGA_MOE_RUNTIME_DEEP_GEMM
        factory = deepgemm.mega.get_symm_buffer_for_mega_moe
        cuda_graph_max_tokens_per_rank = None
        num_sms_ctx = nullcontext()
        get_num_sms = None
    else:
        import deep_gemm

        _apply_mega_moe_dg_env()
        package_key = _HCU_MEGA_MOE_RUNTIME_DEEP_GEMM
        factory = deep_gemm.get_symm_buffer_for_mega_moe
        cuda_graph_max_tokens_per_rank = None
        num_sms_ctx = _configure_mega_moe_deep_gemm_num_sms(deep_gemm)
        get_num_sms = deep_gemm.get_num_sms

    with num_sms_ctx:
        key = (
            package_key,
            quant_mode,
            id(group),
            num_max_tokens_per_rank,
            cuda_graph_max_tokens_per_rank,
            num_experts,
            num_topk,
            hidden,
            intermediate_hidden,
            mma_type,
            num_shared_experts,
            get_num_sms() if get_num_sms is not None else None,
        )
        buf = _MEGA_MOE_SYMM_BUFFER.get(key)
        if buf is None:
            kwargs = {}
            if _is_hcu:
                kwargs["use_fp8_dispatch"] = True
                if quant_mode != "fp8":
                    kwargs["quant_mode"] = quant_mode
            else:
                kwargs["mma_type"] = mma_type
                kwargs["num_shared_experts"] = num_shared_experts
            if cuda_graph_max_tokens_per_rank is not None:
                kwargs["cuda_graph_max_tokens_per_rank"] = (
                    cuda_graph_max_tokens_per_rank
                )
            if hcu_prefill_memory.trace:
                hcu_prefill_memory.trace.record(
                    "moe_symm_before", cap=num_max_tokens_per_rank, quant=quant_mode
                )
            buf = factory(
                group,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                activation="swiglu",
                **kwargs,
            )
            _MEGA_MOE_SYMM_BUFFER[key] = buf
            if hcu_prefill_memory.trace:
                hcu_prefill_memory.trace.record(
                    "moe_symm_after",
                    cap=num_max_tokens_per_rank,
                    size=getattr(getattr(buf, "buffer", None), "nbytes", None),
                )
            if _is_hcu and group.rank() == 0:
                logger.info(
                    "HCU MegaMoE buffer: runtime=%s quant=%s experts=%d topk=%d "
                    "hidden=%d intermediate=%d cap=%d graph_cap=%s factory=%s",
                    runtime,
                    quant_mode,
                    num_experts,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                    num_max_tokens_per_rank,
                    cuda_graph_max_tokens_per_rank,
                    factory.__module__,
                )
    return buf


def is_mega_moe_experts_ready(experts) -> bool:
    if not getattr(experts, "_mega_moe_weights_built", False):
        return False
    if _is_hcu:
        # The HCU runtimes are not gated on a CUDA compute capability;
        # should_use_mega_moe() checks the built runtime instead.
        return True
    if _device_sm == 90:
        return is_sm90_fp8_mega_moe_available(experts)
    # The SM100 mega kernels exist for compute capability 10.x only.
    return _device_sm // 10 == 10


def should_use_mega_moe(moe: DeepseekV2MoE, hidden_states: torch.Tensor) -> bool:
    if _use_amd_flydsl_mega_moe():
        from sglang.srt.layers.moe.mega_moe_flydsl import (
            should_use_mega_moe as should_use_flydsl_mega_moe,
        )

        return should_use_flydsl_mega_moe(moe, hidden_states)

    if not get_moe_a2a_backend().is_megamoe():
        return False
    if _is_hcu and not hasattr(moe.experts, "_hcu_humming_native_prefill"):
        from sglang.srt.layers.moe.humming_native import is_humming_native_enabled

        if is_humming_native_enabled():
            raise RuntimeError(
                "Humming Native Prefill requires prepared W4A8 MegaMoE experts"
            )
    if not is_mega_moe_experts_ready(moe.experts):
        return False
    if _is_hcu:
        runtime = get_hcu_mega_moe_runtime()
        built_runtime = getattr(moe.experts, "_mega_moe_hcu_runtime", None)
        if built_runtime != runtime:
            raise RuntimeError(
                "HCU MegaMoE runtime changed after expert weights were built: "
                f"built={built_runtime!r}, current={runtime!r}. Restart the "
                "server after changing SGLANG_HCU_MEGA_MOE_RUNTIME."
            )
    if get_is_capture_mode():
        if getattr(moe.experts, "_mega_moe_hcu_int4_weights", False):
            raise RuntimeError("HCU INT4 MegaMoE requires --disable-cuda-graph")
        if getattr(moe.experts, "_mega_moe_hcu_w4a8_weights", False):
            raise RuntimeError("HCU W4A8 MegaMoE requires disabled CUDA graphs")
        # deepgemm.mega supports capture with the graph's static padded rows;
        # topk masks the non-token rows. Keep the same prepared weights/runtime
        # during capture rather than falling back to the generic MoE runner.
        return True

    if _is_hcu and getattr(moe.experts, "_hcu_humming_native_prefill", False):
        # Native Prefill chunks all ranks together when any rank exceeds capacity.
        return True

    global_num_tokens = get_dp_global_num_tokens()
    if global_num_tokens and not is_dsa_enable_prefill_cp():
        max_tokens_per_rank = max(global_num_tokens)
    else:
        max_tokens_per_rank = hidden_states.shape[0]
    cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    if _is_hcu and max_tokens_per_rank > cap:
        # Prepared Mega weights cannot be consumed by the generic fallback.
        raise ValueError(
            f"HCU MegaMoE needs {max_tokens_per_rank} tokens per rank, exceeds cap {cap}; "
            "raise SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK "
            "or shrink the prefill batch"
        )
    return max_tokens_per_rank <= cap


def should_fuse_mega_moe_shared_experts(moe: DeepseekV2MoE) -> bool:
    # DeepGEMM's in-kernel shared expert takes FP8 weights on SM100 fp8xfp4 only.
    return (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_FUSE_SHARED_EXPERTS.get()
        and get_moe_a2a_backend().is_megamoe()
        and getattr(moe.experts, "_mega_moe_weights_built", False)
        and is_sm100_supported()
        and _mega_moe_mma_type(moe.experts) == "fp8xfp4"
        and moe.shared_experts_is_fp8
        and moe.shared_experts_weight_block_size is not None
        and moe.shared_experts_weight_block_size[1] % 32 == 0
    )


_REUSE_SHARED_INPUT = os.getenv("SGLANG_HCU_DSV41_REUSE_SHARED_INPUT") == "1"


def _shared_from_staged(moe, x, staged):
    if (
        staged is not None
        and moe.config.model_type == "deepseek_v41"
        and moe.shared_experts.is_replicated
        and getattr(moe.shared_experts.gate_up_proj.quant_method, "supports_prequantized_input", False)
        and getattr(x, "_hip_mxfp8_operand", None) is None
        and moe._shared_expert_input_quant_args is None
    ):
        from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput

        q = staged.x[: x.shape[0]]
        scales = staged.x_sf[: x.shape[0]]
        if (
            q.shape == x.shape and q.dtype == torch.int8 and q.is_contiguous()
            and scales.shape == (x.shape[0],) and scales.dtype == torch.float32
            and scales.is_contiguous()
        ):
            return moe._forward_shared_experts(
                x, pre_quant_input=Int8PerTokenInput(x=x, q=q, scale=scales[:, None])
            )
    return moe._forward_shared_experts(x)


def forward_mega_moe(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: Optional[ForwardBatch] = None,
    input_ids_global: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if _use_amd_flydsl_mega_moe():
        from sglang.srt.layers.moe.mega_moe_flydsl import (
            forward_mega_moe as forward_flydsl_mega_moe,
        )

        return forward_flydsl_mega_moe(
            moe, hidden_states, forward_batch, input_ids_global
        )

    num_tokens = hidden_states.shape[0]
    is_w4a8 = getattr(moe.experts, "_mega_moe_hcu_w4a8_weights", False)
    native_prefill = getattr(moe.experts, "_hcu_humming_native_prefill", False)
    eager_w4a8_overlap = (
        is_w4a8
        and _is_hcu
        and hidden_states.is_cuda
        and _hcu_shared_overlap_enabled(moe)
        and forward_batch is not None
        and forward_batch.forward_mode.is_extend()
        and not get_is_capture_mode()
    )
    overlap_stream = moe.alt_stream
    if eager_w4a8_overlap:
        device = hidden_states.device
        if device not in _W4A8_OVERLAP_STREAMS:
            _W4A8_OVERLAP_STREAMS[device] = torch.cuda.Stream(device=device)
        overlap_stream = _W4A8_OVERLAP_STREAMS[device]

    if native_prefill and eager_w4a8_overlap:
        # Let Humming publish the input before the shared expert starts.
        # It can then reuse the INT8 input while the peers gather it.
        return _run_mega_routed(
            moe,
            hidden_states,
            forward_batch,
            input_ids_global,
            num_tokens,
            shared_overlap=(
                lambda staged=None: _shared_from_staged(moe, hidden_states, staged),
                overlap_stream,
            ),
        )

    # Standalone INT8 combine overlaps shared experts with dispatch only.
    # Humming manages its own IPC buffers and overlap hook.
    if eager_w4a8_overlap and not native_prefill and _is_pd_prefill_instance():
        from sglang.srt.runtime_context import get_parallel

        if (
            num_tokens in (3968, 4096)
            and moe.num_fused_shared_experts == 0
            and get_hcu_mega_moe_runtime() == _HCU_MEGA_MOE_RUNTIME_MEGAMOE
            and envs.SGLANG_DSV41_PREFILL_MOE_COMBINE_EPILOGUE.get()
            and _can_combine_int8(
                moe.experts,
                _w4a8_activation_clamp(moe),
                hidden_states.shape[1],
                moe.config.num_experts_per_tok,
                get_parallel().moe_ep_group.device_group.size(),
            )
        ):
            hidden_states.record_stream(overlap_stream)
            return _run_mega_routed(
                moe, hidden_states, forward_batch, input_ids_global, num_tokens,
                shared_overlap=(
                    lambda staged=None: _shared_from_staged(moe, hidden_states, staged),
                    overlap_stream,
                ),
            )
        # Tiny tail batches retain the fused serial path.
        eager_w4a8_overlap = False
        overlap_stream = moe.alt_stream

    fused_shared = not _is_hcu and moe.mega_shared_l1_weights is not None
    fork_mega_moe = (
        overlap_stream is not None
        and (fused_shared or moe.num_fused_shared_experts == 0)
        and num_tokens > 0
        and (get_is_capture_mode() or eager_w4a8_overlap)
    )

    if fork_mega_moe:
        current_stream = torch.cuda.current_stream()
        overlap_stream.wait_stream(current_stream)
        if eager_w4a8_overlap:
            for tensor in (
                hidden_states,
                input_ids_global,
                getattr(forward_batch, "num_token_non_padded", None),
            ):
                if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                    tensor.record_stream(overlap_stream)
        mega_stream_ctx = torch.cuda.stream(overlap_stream)
    else:
        mega_stream_ctx = nullcontext()

    shared_output = None if fused_shared else moe._forward_shared_experts(hidden_states)
    fuse_combine_epilogue = (
        _is_hcu
        and not native_prefill
        and not fork_mega_moe
        and shared_output is not None
        and envs.SGLANG_DSV41_PREFILL_MOE_COMBINE_EPILOGUE.get()
        and _is_pd_prefill_instance()
        and getattr(moe.experts, "_mega_moe_hcu_w4a8_weights", False)
        and shared_output.dtype == torch.bfloat16
        and shared_output.shape == hidden_states.shape
        and shared_output.is_contiguous()
    )

    with mega_stream_ctx:
        y = _run_mega_routed(
            moe, hidden_states, forward_batch, input_ids_global, num_tokens,
            shared_output=shared_output if fuse_combine_epilogue else None,
        )

    if fork_mega_moe:
        current_stream.wait_stream(overlap_stream)
        if eager_w4a8_overlap:
            y.record_stream(current_stream)

    if shared_output is not None and not fuse_combine_epilogue:
        y.add_(shared_output)
    return y


_PREFIX_GRAPH_EXPERTS = _is_hcu and envs.SGLANG_HCU_BOUNDED_PREFIX_BCG.get() > 0


def _mega_topk(moe, hidden_states, forward_batch, input_ids_global):
    router_logits = moe.gate(hidden_states, forward_batch=forward_batch)
    topk_kwargs = {"input_ids": input_ids_global} if moe.is_hash else {}
    num_token_non_padded = (
        forward_batch.moe_num_token_non_padded()
        if forward_batch is not None
        else None
    )
    # DSpark stage indices overlap the target layers, but its weight loader
    # keeps logical expert order. Only route through a map the weights used.
    dispatch_info = (
        None
        if getattr(moe.experts, "_skip_expert_location", False)
        else ExpertLocationDispatchInfo.init_new(layer_id=moe.layer_id)
    )
    use_vision_topk = (
        not moe.is_hash
        and getattr(moe.gate, "e_score_correction_bias_vl", None) is not None
    )
    if use_vision_topk and _is_hcu and forward_batch is not None:
        # Local batch metadata describes every routed row only without attention DP.
        # During capture keep the token-dependent choice available for graph replay.
        if (
            forward_batch.forward_mode.is_extend_without_speculative()
            and get_attention_dp_size() == 1
            and not get_is_capture_mode()
            and forward_batch.input_embeds is None
            and forward_batch.mm_input_embeds is None
            and not forward_batch.contains_mm_inputs()
        ):
            use_vision_topk = False
    if use_vision_topk:
        topk_output = vision_topk(
            moe,
            router_logits,
            input_ids_global,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=dispatch_info,
        )
    else:
        topk_output = moe.topk(
            hidden_states,
            router_logits,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=dispatch_info,
            **topk_kwargs,
        )
    return topk_output.topk_ids, topk_output.topk_weights


def _prefix_topk_stub(runner, moe, x):
    return tuple(
        x.new_empty((x.shape[0], *dims), dtype=dtype)
        for dims, dtype in moe._prefix_topk_spec
    )


@eager_on_graph(capture_stub=_prefix_topk_stub)
def _prefix_topk(runner, moe, x):
    live_rows = getattr(runner, "live_rows", None)
    if live_rows is not None and live_rows < x.shape[0]:
        ids_live, w_live = _mega_topk(
            moe, x[:live_rows], runner.forward_batch, runner.global_ids
        )
        # Fill padded rows with valid distinct expert IDs (from row 0) and zero
        # weights so MegaMoE never sees duplicate expert-0 IDs on a single token.
        ids = ids_live[:1].expand(x.shape[0], *ids_live.shape[1:]).contiguous()
        w = w_live.new_zeros((x.shape[0], *w_live.shape[1:]))
        ids[:live_rows].copy_(ids_live)
        w[:live_rows].copy_(w_live)
        return ids, w
    return _mega_topk(moe, x, runner.forward_batch, runner.global_ids)


def _run_mega_routed(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: Optional[ForwardBatch],
    input_ids_global: Optional[torch.Tensor],
    num_tokens: int,
    *,
    shared_output: Optional[torch.Tensor] = None,
    shared_overlap=None,
) -> torch.Tensor:
    hidden_size = moe.config.hidden_size
    num_token_non_padded = None

    if num_tokens > 0:
        prefix = get_forward().dsv41_tail_graph_runner if _PREFIX_GRAPH_EXPERTS else None
        if prefix is not None and getattr(prefix, "capture_experts", False):
            topk_ids, topk_weights = _prefix_topk(prefix, moe, hidden_states)
        else:
            # Use the layout-aware bound: gathered/CP inputs need not have a
            # contiguous prefix of real rows. Bounded-prefix experts graphs
            # above deliberately keep None until their replay count is bridged
            # to a stable device address alongside the eager top-k outputs.
            if (
                _is_hcu
                and envs.SGLANG_HCU_MEGAMOE_SKIP_PADDED_ROUTES.get()
                and forward_batch is not None
            ):
                num_token_non_padded = forward_batch.moe_num_token_non_padded()
            topk_ids, topk_weights = _mega_topk(
                moe, hidden_states, forward_batch, input_ids_global
            )
            if _PREFIX_GRAPH_EXPERTS and not hasattr(moe, "_prefix_topk_spec"):
                # Capture only needs a bridge with the warmed router layout.
                moe._prefix_topk_spec = tuple(
                    (t.shape[1:], t.dtype) for t in (topk_ids, topk_weights)
                )
    else:
        # An empty rank still joins the per-layer LPLB count all-reduce.
        if get_exec().moe.ep_dispatch_algorithm == "lp" and not getattr(
            moe.experts, "_skip_expert_location", False
        ):
            moe.topk.empty_topk_output(hidden_states.device, layer_id=moe.layer_id)
        topk_ids = None
        topk_weights = None

    activation_clamp = _w4a8_activation_clamp(moe)

    return run_mega_routed_experts(
        moe.experts,
        hidden_states,
        topk_ids,
        topk_weights,
        hidden_size=hidden_size,
        intermediate_size=moe.config.moe_intermediate_size,
        top_k=moe.config.num_experts_per_tok + moe.num_fused_shared_experts,
        num_tokens=num_tokens,
        num_token_non_padded=num_token_non_padded,
        activation_clamp=activation_clamp,
        routed_scaling_factor=(
            1.0
            if (
                getattr(
                    moe.topk, "topk_config", moe.topk
                ).apply_routed_scaling_factor_on_output
                if _is_hcu
                else moe.experts.should_fuse_routed_scaling_factor_in_topk
            )
            else float(moe.routed_scaling_factor)
        ),
        num_shared_experts=(
            0 if moe.mega_shared_l1_weights is None else moe.n_shared_experts
        ),
        shared_l1_weights=moe.mega_shared_l1_weights,
        shared_l2_weights=moe.mega_shared_l2_weights,
        shared_output=shared_output,
        shared_overlap=shared_overlap,
        forward_batch=forward_batch,
    )


_HCU_W4A8_TAIL_BUFFER_CAP = 128


def _hcu_shared_overlap_enabled(moe):
    return (
        os.getenv("SGLANG_HCU_W4A8_SHARED_OVERLAP", "0") == "1"
        and getattr(moe, "shared_experts", None) is not None
    )


def _w4a8_activation_clamp(moe):
    if getattr(moe.experts, "_hcu_humming_native_prefill", False):
        from sglang.srt.layers.moe.humming_native import _swiglu_limit

        return _swiglu_limit(moe)
    limit = moe.experts.moe_runner_config.swiglu_limit
    if _is_hcu and limit is None:
        limit = getattr(moe.config, "swiglu_limit", None)
    return limit


def _can_combine_int8(experts, activation_clamp, hidden, topk, ranks):
    return (
        envs.SGLANG_HCU_PREFILL_MOE_INT8_COMBINE.get()
        and _is_pd_prefill_instance()
        and (
            getattr(experts, "mega_w4a8_combine_groups", None) is None
            or envs.SGLANG_HCU_PREFILL_MOE_INT8_PHYSICAL_GROUPS.get()
        )
        and activation_clamp is not None
        and hidden == 5120
        and topk == 6
        and ranks == 8
    )


def prepare_hcu_prefill_moe_ipc(model, parallel):
    """Only reserve EP transport for built W4A8 layers, not GEMM workspaces."""
    if (
        not _is_standalone_megamoe_runtime()
        or not get_moe_a2a_backend().is_megamoe()
        or parallel.moe_ep_size != 8
    ):
        return

    from sglang.srt.layers.moe.hcu_prefill_int8_combine import (
        prepare_combine_transports,
        uses_groupwise_combine,
    )

    group = parallel.moe_ep_group
    cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    caps = [cap]
    if (
        cap > _HCU_W4A8_TAIL_BUFFER_CAP
        and envs.SGLANG_HCU_PREFILL_W4A8_SMALL_TAIL_BUFFER.get()
        and parallel.attn_cp_group.ranks == group.ranks
        and is_dsa_enable_prefill_cp()
    ):
        caps.append(_HCU_W4A8_TAIL_BUFFER_CAP)

    layouts = []
    for moe in model.modules():
        experts = getattr(moe, "experts", None)
        if not getattr(experts, "_mega_moe_hcu_w4a8_weights", False):
            continue
        # Native Humming owns its IPC pool and bypasses standalone combine.
        if getattr(experts, "_hcu_humming_native_prefill", False):
            continue
        hidden = moe.config.hidden_size
        topk = moe.config.num_experts_per_tok + moe.num_fused_shared_experts
        if not _can_combine_int8(
            experts, _w4a8_activation_clamp(moe), hidden, topk, group.world_size
        ):
            continue
        groupwise = uses_groupwise_combine(experts._hcu_humming_w4a8)
        for size in caps:
            layouts.append((size, hidden, groupwise))
        # Only the full 3968/4096-row overlap path can switch a per-token
        # layer to groupwise partials. Its tail keeps the per-token layout.
        if (
            not groupwise
            and cap >= 3968
            and _hcu_shared_overlap_enabled(moe)
            and moe.num_fused_shared_experts == 0
            and envs.SGLANG_DSV41_PREFILL_MOE_COMBINE_EPILOGUE.get()
        ):
            layouts.append((cap, hidden, True))
    prepare_combine_transports(group, layouts)
    group.hcu_prefill_moe_prepared = True


def _hcu_w4a8_tail_fits_small_buffer(forward_batch, parallel) -> bool:
    if (
        forward_batch is None
        or not forward_batch.forward_mode.is_extend_without_speculative()
        or get_is_capture_mode()
        or parallel.attn_cp_size != 8
        or parallel.attn_cp_group.ranks != parallel.moe_ep_group.ranks
    ):
        return False

    backend = get_attn_backend()
    tail_metadata = getattr(backend, "tail_forward_metadata", None)
    if tail_metadata is None or backend.forward_metadata is not tail_metadata:
        return False
    cp_metadata = tail_metadata.late_layer_tail.cp_metadata
    if cp_metadata is None or cp_metadata is not forward_batch.attn_cp_metadata:
        return False
    # CP pads every rank to the maximum tail length computed from the
    # shared extend lengths, so all participants select the same buffer.
    return 0 < max(cp_metadata.max_rank_len) <= _HCU_W4A8_TAIL_BUFFER_CAP


@functools.lru_cache(maxsize=None)
def _native_prefill_pool(group, control_group, device):
    from humming.ops.hip_megamoe import HummingMegaMoEPool

    return HummingMegaMoEPool(group, device, control_group=control_group)


@functools.lru_cache(maxsize=None)
@torch.inference_mode(False)
def _native_prefill_plan(pool, spec):
    # IPC bootstrap uses Gloo object collectives, which update tensors from
    # outside the inference context. Only the initial binding needs this.
    return pool.get_prefill_plan(spec)


def _native_prefill_global_max_tokens(forward_batch, parallel) -> Optional[int]:
    """Return a rank-uniform physical row bound, or let Humming reduce MAX."""
    from sglang.srt.layers.attention.dsa.utils import (
        dsa_use_prefill_cp,
        is_dsa_prefill_cp_round_robin_split,
    )
    from sglang.srt.layers.utils.hcu_cp_utils import ContextParallelMetadata

    # Only branch on the shared batch layout. A local size check would let
    # some ranks skip the control collective while peers are waiting in it.
    cp_size = parallel.attn_cp_size
    if (
        forward_batch is None
        or cp_size != 8
        or parallel.attn_cp_group.ranks != parallel.moe_ep_group.ranks
        or not dsa_use_prefill_cp(forward_batch)
        or forward_batch.tbo_parent_token_range is not None
    ):
        return None

    # The late-layer switch installs a new layout before the terminal FFN.
    # Re-read it for each layer, including physical padding on uneven tails.
    metadata = forward_batch.attn_cp_metadata
    lengths = getattr(metadata, "max_rank_len", None)
    if lengths is not None and len(lengths) == cp_size:
        return max(lengths)

    # Legacy HCU round-robin keeps the padded global IDs in ForwardBatch.
    # Only the IDs passed to the layer have been sharded as [rank::cp_size].
    if (
        isinstance(metadata, ContextParallelMetadata)
        and is_dsa_prefill_cp_round_robin_split()
        and forward_batch.input_ids is not None
    ):
        return (forward_batch.input_ids.shape[0] + cp_size - 1) // cp_size
    return None


class _NativePrefillShared:
    """Humming split hook for shared-expert and routed-expert overlap."""

    def __init__(self, callback, stream, scale):
        self.callback = callback
        self.stream = stream
        self.scale = scale
        self.output = None

    def trigger_after_prequant(self, q, scale):
        from types import SimpleNamespace

        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            staged = SimpleNamespace(x=q, x_sf=scale.view(-1))
            self.output = self.callback(staged)

    def trigger_after_l2(self):
        # Both projections are already queued on the shared expert stream.
        pass

    def wait_and_consume(self):
        current = torch.cuda.current_stream()
        current.wait_stream(self.stream)
        if self.output is not None:
            self.output.record_stream(current)
        return self.output, self.scale


def _run_native_prefill(
    experts,
    hidden_states,
    topk_ids,
    topk_weights,
    *,
    ep_group,
    shared_overlap,
    global_max_tokens,
    hidden_size,
    intermediate_size,
    top_k,
    capacity,
    activation_clamp,
    routed_scaling_factor,
):
    from humming.ops.hip_megamoe import MoESpec

    # The router has already mapped logical IDs to the static EPLB slots.
    spec = MoESpec(
        ep_size=ep_group.device_group.size(),
        num_experts=experts.num_experts,
        topk=top_k,
        hidden=hidden_size,
        inter=intermediate_size,
        capacity=capacity,
    )
    pool = _native_prefill_pool(
        ep_group.device_group, ep_group.cpu_group, hidden_states.device
    )
    plan = _native_prefill_plan(pool, spec)
    if hidden_states.shape[0] == 0:
        topk_ids = hidden_states.new_empty((0, top_k), dtype=torch.int32)
        topk_weights = hidden_states.new_empty((0, top_k), dtype=torch.float32)
    hook = shared = None
    if shared_overlap is not None and hidden_states.shape[0]:
        callback, stream = shared_overlap
        if global_max_tokens is not None and global_max_tokens <= capacity:
            hidden_states.record_stream(stream)
            hook = _NativePrefillShared(callback, stream, routed_scaling_factor)
        else:
            # In a multi-chunk launch Humming accepts a full shared tensor.
            shared = callback()
    # Empty ranks must process peer routes in every chunk of this collective.
    return plan.forward(
        None,
        None,
        topk_ids,
        topk_weights,
        experts.mega_l1_weights,
        experts.mega_l2_weights,
        x_bf16=hidden_states,
        shared_out=shared,
        split_hook=hook,
        routed_scale=routed_scaling_factor,
        activation_limit=activation_clamp,
        global_max_tokens=global_max_tokens,
    )


def run_mega_routed_experts(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    num_token_non_padded: Optional[torch.Tensor] = None,
    activation_clamp: Optional[float] = None,
    routed_scaling_factor: float = 1.0,
    num_shared_experts: int = 0,
    shared_l1_weights=None,
    shared_l2_weights=None,
    shared_output: Optional[torch.Tensor] = None,
    shared_overlap=None,
    forward_batch: Optional[ForwardBatch] = None,
) -> torch.Tensor:
    # Rows are this rank's tokens; the returned rows are fully combined.
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    ep_group = parallel.moe_ep_group.device_group
    num_experts = experts.num_experts
    num_max_tokens_per_rank = (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    )
    if _is_hcu and getattr(experts, "_hcu_humming_native_prefill", False):
        if shared_output is not None:
            raise RuntimeError("Unexpected precomputed shared expert output")
        return _run_native_prefill(
            experts,
            hidden_states,
            topk_ids,
            topk_weights,
            ep_group=parallel.moe_ep_group,
            shared_overlap=shared_overlap,
            global_max_tokens=_native_prefill_global_max_tokens(
                forward_batch, parallel
            ),
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            capacity=num_max_tokens_per_rank,
            activation_clamp=activation_clamp,
            routed_scaling_factor=routed_scaling_factor,
        )
    assert num_tokens <= num_max_tokens_per_rank, (
        f"mega MoE: num_tokens={num_tokens} exceeds cap "
        f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="
        f"{num_max_tokens_per_rank}; raise the env var or lower "
        f"--cuda-graph-max-bs-decode / --chunked-prefill-size accordingly"
    )

    if _is_hcu:
        runtime = get_hcu_mega_moe_runtime()
        if (
            envs.SGLANG_HCU_PREFILL_W4A8_SMALL_TAIL_BUFFER.get()
            and runtime == _HCU_MEGA_MOE_RUNTIME_MEGAMOE
            and getattr(experts, "_mega_moe_hcu_w4a8_weights", False)
            and envs.SGLANG_HCU_PREFILL_MOE_INT8_COMBINE.get()
            and _is_pd_prefill_instance()
            and is_dsa_enable_prefill_cp()
            and _hcu_w4a8_tail_fits_small_buffer(forward_batch, parallel)
        ):
            num_max_tokens_per_rank = min(
                num_max_tokens_per_rank, _HCU_W4A8_TAIL_BUFFER_CAP
            )
        # The a2a is sized by the widest rank, not by our own row count. CP has
        # already split the padded prefill batch across attention ranks, so the
        # DP-global count would size the dispatch as if each rank held it all.
        global_num_tokens = get_dp_global_num_tokens()
        dispatch_num_tokens = (
            max(global_num_tokens)
            if global_num_tokens and not is_dsa_enable_prefill_cp()
            else num_tokens
        )
        assert dispatch_num_tokens <= num_max_tokens_per_rank, (
            f"mega MoE: max_tokens_per_rank={dispatch_num_tokens} exceeds cap "
            f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="
            f"{num_max_tokens_per_rank}; raise the env var or lower "
            f"--cuda-graph-max-bs-decode / --chunked-prefill-size accordingly"
        )
        cuda_graph_max_tokens_per_rank = (
            _get_hcu_cuda_graph_max_tokens_per_rank(
                num_max_tokens_per_rank,
                dispatch_num_tokens,
            )
            if runtime == _HCU_MEGA_MOE_RUNTIME_MEGAMOE and get_is_capture_mode()
            else None
        )
    else:
        runtime = _HCU_MEGA_MOE_RUNTIME_DEEP_GEMM
        cuda_graph_max_tokens_per_rank = None

    mma_type = _mega_moe_mma_type(experts)
    buf = _get_mega_moe_symm_buffer(
        ep_group,
        num_experts=num_experts,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        num_topk=top_k,
        hidden=hidden_size,
        intermediate_hidden=intermediate_size,
        num_shared_experts=num_shared_experts,
        mma_type=mma_type,
        runtime=runtime,
        cuda_graph_max_tokens_per_rank=cuda_graph_max_tokens_per_rank,
        quant_mode=(
            "w4a8" if getattr(experts, "_mega_moe_hcu_w4a8_weights", False) else "fp8"
        ),
    )

    if _is_hcu:
        is_w4a8 = getattr(experts, "_mega_moe_hcu_w4a8_weights", False)
        if is_w4a8:
            if (
                shared_output is not None or shared_overlap is not None
            ) and runtime == _HCU_MEGA_MOE_RUNTIME_MEGAMOE:
                return _run_standalone_hcu_w4a8_mega_moe(
                    hidden_states, topk_ids, topk_weights, experts, buf,
                    activation_clamp=activation_clamp,
                    routed_scaling_factor=routed_scaling_factor,
                    shared_output=shared_output,
                    shared_overlap=shared_overlap,
                )
            run_w4a8 = (
                _run_standalone_hcu_w4a8_mega_moe
                if runtime == _HCU_MEGA_MOE_RUNTIME_MEGAMOE
                else _run_deep_gemm_hcu_w4a8_mega_moe
            )
            y = run_w4a8(
                hidden_states,
                topk_ids,
                topk_weights,
                experts,
                buf,
                activation_clamp=activation_clamp,
            )
            if routed_scaling_factor != 1.0:
                y.mul_(routed_scaling_factor)
            if shared_output is not None:
                y.add_(shared_output)
            return y
        run_hcu = (
            _run_standalone_hcu_w8a8_mega_moe
            if runtime == _HCU_MEGA_MOE_RUNTIME_MEGAMOE
            else _run_deep_gemm_hcu_w8a8_mega_moe
        )
        native_fp8_kwargs = (
            {"num_token_non_padded": num_token_non_padded}
            if runtime == _HCU_MEGA_MOE_RUNTIME_DEEP_GEMM
            else {}
        )
        y = run_hcu(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            experts=experts,
            buf=buf,
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            dispatch_num_tokens=dispatch_num_tokens,
            activation_clamp=activation_clamp,
            **native_fp8_kwargs,
        )
        if routed_scaling_factor != 1.0:
            y.mul_(routed_scaling_factor)
        return y

    import deep_gemm

    if num_tokens > 0:
        topk_ids_in = topk_ids.to(torch.int32)
        topk_weights_in = topk_weights.to(torch.float32)
    else:
        topk_ids_in = hidden_states.new_empty((0, top_k), dtype=torch.int32)
        topk_weights_in = hidden_states.new_empty((0, top_k), dtype=torch.float32)

    if _device_sm == 90:
        return run_sm90_mega_routed(
            experts,
            hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf,
            num_tokens,
            hidden_size=hidden_size,
            activation_clamp=activation_clamp,
            routed_scaling_factor=routed_scaling_factor,
        )

    if routed_scaling_factor != 1.0:
        topk_weights_in = topk_weights_in * routed_scaling_factor

    mega_kwargs = {"recipe": (1, 1, 32)}
    if mma_type == "nvfp4xnvfp4":
        # Per-token outer scales go to buf.x_scales; the kernel folds them with
        # the per-expert alphas in the L1 / L2 epilogues.
        deep_gemm.mega_moe_pre_dispatch(
            hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            num_tokens=num_tokens,
            group_size=16,
            mma_type=mma_type,
            buf_x_scales=buf.x_scales,
        )
        mega_kwargs = {
            "recipe": (1, 1, 16),
            "use_x_scales": True,
            "l1_alphas": experts.mega_l1_alphas,
            "l2_alphas": experts.mega_l2_alphas,
            "l2_act_scales": experts.mega_l2_act_scales,
        }
    elif mma_type == "mxf4xmxf4":
        # FP4 path goes through DeepGEMM's mega_moe_pre_dispatch which
        # handles the E2M1 packing variant. The jit implementation
        # only emits FP8.
        deep_gemm.mega_moe_pre_dispatch(
            hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            num_tokens=num_tokens,
            group_size=32,
            mma_type=mma_type,
        )
    else:
        shared_block_m = 0
        if shared_l1_weights is not None:
            shared_block_m = deep_gemm.get_block_m_for_mega_moe(
                num_ranks=buf.group.size(),
                num_experts=buf.num_experts,
                # DeepGEMM rounds the requested capacity up for its buffer.
                num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
                # Match the non-null output allocation passed to DeepGEMM.
                num_tokens=max(num_tokens, 1),
                num_topk=buf.num_topk,
                mma_type=buf.mma_type,
            )
        mega_moe_pre_dispatch(
            hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            quant_group_size=32,
            shared_x_sf=(
                buf.shared_l1_acts_sf if shared_l1_weights is not None else None
            ),
            shared_block_m=shared_block_m,
        )

    # Allocate at least one row so y has a non-null CUDA data_ptr;
    # the DeepGEMM tvm-ffi binding rejects nullptr in convert_to_torch_tensor().
    y = torch.empty(
        (max(num_tokens, 1), hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        deep_gemm.fp8_fp4_mega_moe(
            y,
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            buf,
            shared_l1_weights=shared_l1_weights,
            shared_l2_weights=shared_l2_weights,
            activation="swiglu",
            activation_clamp=activation_clamp,
            fast_math=True,
            **mega_kwargs,
        )
    return y[:num_tokens]


def _run_deep_gemm_hcu_w8a8_mega_moe(
    *,
    hidden_states: torch.Tensor,
    topk_ids: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    experts,
    buf,
    num_tokens: int,
    hidden_size: int,
    dispatch_num_tokens: int,
    num_token_non_padded: Optional[torch.Tensor] = None,
    activation_clamp: Optional[float] = None,
) -> torch.Tensor:
    import deepgemm.mega

    if num_tokens > 0:
        deepgemm.mega.mega_moe_preprocess(
            hidden_states.to(torch.bfloat16).contiguous(),
            topk_ids.contiguous(),
            topk_weights.contiguous(),
            buf,
            num_tokens,
        )
        if (
            envs.SGLANG_HCU_MEGAMOE_SKIP_PADDED_ROUTES.get()
            and num_token_non_padded is not None
        ):
            # Finalize the native input, after all remapping/shared-slot writes
            # and the copy into the symmetric buffer. Never modify the router
            # tensors (which can alias recorder inputs) or reuse DeepEP's gate.
            # Reuse the existing padded-row helper; two launches avoid a
            # separate MegaMoE-specific kernel implementation.
            _fill_padded_rows(buf.topk_idx[:num_tokens], num_token_non_padded, -1)
            _fill_padded_rows(buf.topk_weights[:num_tokens], num_token_non_padded, 0.0)

    y = torch.empty(
        (num_tokens, hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    # Empty ranks must still participate in the peer-memory barriers. The
    # operator reads this rank's actual token count from y, with buf providing
    # the shared capacity; it does not accept dispatch_num_tokens or recipe.
    deepgemm.mega.fp8_mega_moe(
        y,
        experts.mega_l1_weights,
        experts.mega_l2_weights,
        buf,
        activation_clamp=activation_clamp
        if activation_clamp is not None
        else float("inf"),
        fast_math=True,
    )
    return y


def _run_standalone_hcu_w8a8_mega_moe(
    *,
    hidden_states: torch.Tensor,
    topk_ids: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    experts,
    buf,
    num_tokens: int,
    hidden_size: int,
    dispatch_num_tokens: int,
    activation_clamp: Optional[float] = None,
) -> torch.Tensor:
    import megamoe

    is_graph_capture = get_is_capture_mode()
    if num_tokens == 0 and dispatch_num_tokens == 0:
        return torch.empty(
            (0, hidden_size),
            dtype=torch.bfloat16,
            device=hidden_states.device,
        )

    if num_tokens > 0:
        _prepare_standalone_megamoe_inputs(
            hidden_states,
            topk_ids,
            topk_weights,
            buf,
            num_tokens,
        )

    output_rows = (
        int(buf.cuda_graph_max_tokens_per_rank) if is_graph_capture else num_tokens
    )
    y = torch.empty(
        (output_rows, hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    api_kwargs = {
        "megamoe_backend": _select_hcu_megamoe_backend(dispatch_num_tokens, buf)
    }
    if is_graph_capture:
        api_kwargs["graph"] = True
    else:
        api_kwargs["capacity_num_tokens"] = dispatch_num_tokens

    megamoe.fp8_w8a8_mega_moe(
        y,
        experts.mega_l1_weights,
        experts.mega_l2_weights,
        buf,
        cumulative_local_expert_recv_stats=(
            None if is_graph_capture else getattr(experts, "mega_moe_recv_stats", None)
        ),
        activation_clamp=activation_clamp,
        fast_math=True,
        **api_kwargs,
    )
    return y[:num_tokens]


def _run_deep_gemm_hcu_w4a8_mega_moe(
    hidden_states, topk_ids, topk_weights, experts, buf, *, activation_clamp=None
):
    import deepgemm.mega

    tokens, hidden = hidden_states.shape
    if tokens:
        deepgemm.mega.mega_moe_preprocess(
            hidden_states.to(torch.bfloat16).contiguous(),
            topk_ids.contiguous(),
            topk_weights.contiguous(),
            buf,
            tokens,
            mode="w4a8",
        )
    y = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=hidden_states.device)
    # Empty ranks still join the fused kernel's peer-memory barriers.
    deepgemm.mega.fp8_mega_moe(
        y,
        experts.mega_l1_weights,
        experts.mega_l2_weights,
        buf,
        mode="w4a8",
        activation_clamp=(
            activation_clamp if activation_clamp is not None else float("inf")
        ),
        fast_math=True,
    )
    return y


def _run_standalone_hcu_w4a8_mega_moe(
    hidden_states, topk_ids, topk_weights, experts, buf, *, activation_clamp=None,
    routed_scaling_factor=1.0, shared_output=None, shared_overlap=None,
):
    from lightop.quant import per_token_quant_int8
    from megamoe.w4a8 import w4a8_mega_moe

    reference_tables = None
    use_humming = getattr(experts, "_hcu_humming_w4a8", False)
    tokens, hidden = hidden_states.shape
    if tokens and not _try_stage_standalone_megamoe_inputs(
        hidden_states, topk_ids, topk_weights, buf
    ):
        qx, scale = per_token_quant_int8(hidden_states)
        buf.x[:tokens].copy_(qx)
        buf.x_sf[:tokens].copy_(scale.reshape(-1))
        buf.topk_idx[:tokens].copy_(topk_ids)
        buf.topk_weights[:tokens].copy_(topk_weights)
    y = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=hidden_states.device)
    combine_group_map = getattr(experts, "mega_w4a8_combine_groups", None)
    if (
        _can_combine_int8(experts, activation_clamp, hidden, buf.num_topk, buf.group.size())
        and not torch.cuda.is_current_stream_capturing()
    ):
        from sglang.srt.layers.moe.hcu_prefill_int8_combine import (
            run_w4a8_moe_with_int8_combine,
        )

        # Staging ran on this stream. GateUp and dispatch only read these
        # local rows before the next layer is allowed to reuse the buffer.
        if _REUSE_SHARED_INPUT and shared_overlap is not None:
            callback, dispatch_stream = shared_overlap
            shared_overlap = (lambda: callback(buf), dispatch_stream)

        return run_w4a8_moe_with_int8_combine(
            y,
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            buf,
            activation_clamp=activation_clamp,
            routed_scaling_factor=routed_scaling_factor,
            shared_output=shared_output,
            shared_overlap=shared_overlap,
            use_humming=use_humming,
            reference_groups=(
                reference_tables[0] if reference_tables is not None else None
            ),
        )
    if use_humming:
        raise RuntimeError("Humming MegaMoE requires the Prefill W4A8 INT8 combine path")
    assert shared_overlap is None, (
        "Shared dispatch overlap requires the INT8 combine path"
    )
    # Empty ranks still participate in routing and both peer-memory barriers.
    w4a8_mega_moe(
        y,
        experts.mega_l1_weights,
        experts.mega_l2_weights,
        buf,
        activation_clamp=activation_clamp,
        combine_group_map=combine_group_map,
    )
    if routed_scaling_factor != 1.0:
        y.mul_(routed_scaling_factor)
    if shared_output is not None:
        y.add_(shared_output)
    return y


def build_hcu_w4a8_mega_moe_experts_weights(experts) -> None:
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.layers.moe.hcu_humming_w4a8 import (
        pack_humming_w4a8_spark,
        use_humming_w4a8,
    )
    from sglang.srt.layers.moe.humming_native import is_humming_native_enabled
    from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled

    if getattr(experts, "_mega_moe_weights_built", False):
        return
    if not _is_hcu:
        raise ValueError("W4A8 MegaMoE requires HCU")
    runtime = get_hcu_mega_moe_runtime()
    use_humming = use_humming_w4a8()
    native_prefill = is_humming_native_enabled()
    if native_prefill and not use_humming:
        raise ValueError("Humming Native Prefill requires Humming W4A8 N32 weights")
    if use_humming:
        if runtime != _HCU_MEGA_MOE_RUNTIME_MEGAMOE:
            raise ValueError(
                "Humming Prefill requires SGLANG_HCU_MEGA_MOE_RUNTIME=megamoe"
            )
        if not native_prefill and not envs.SGLANG_HCU_PREFILL_MOE_INT8_COMBINE.get():
            raise ValueError("Standalone Humming Prefill requires INT8 combine")
        pack_weight = pack_humming_w4a8_spark
    else:
        from deepgemm import pack_w4a8_moe_hipc_weight

        pack_weight = pack_w4a8_moe_hipc_weight
    if get_exec().moe.enable_eplb:
        raise ValueError(
            "W4A8 MegaMoE supports offline EPLB via --init-expert-location; online EPLB is unsupported"
        )
    if not cuda_graph_fully_disabled():
        raise ValueError("W4A8 MegaMoE prefill currently requires --disable-cuda-graph")
    if runtime == _HCU_MEGA_MOE_RUNTIME_DEEP_GEMM:
        from deepgemm.mega import tile256_gate_up

        if (
            experts.w13_weight.shape[1:] != (4608, 2560)
            or experts.w2_weight.shape[1:] != (5120, 1152)
            or experts.w13_weight.shape[0] > 64
        ):
            raise ValueError("DeepGEMM W4A8 MegaMoE requires H=5120, I=2304, local experts <=64")
        experts.w13_weight.data = tile256_gate_up(experts.w13_weight.data)
        experts.w13_weight_scale.data = tile256_gate_up(
            experts.w13_weight_scale.data
        )
    # The loader has already placed logical experts into the static physical
    # slots. Repack each slot independently without changing expert order.
    for name in ("w13_weight", "w2_weight"):
        weight = getattr(experts, name)
        setattr(
            experts,
            name,
            torch.nn.Parameter(
                pack_weight(weight.data),
                requires_grad=False,
            ),
        )
    for name in ("w13_weight_scale", "w2_weight_scale"):
        scale = getattr(experts, name)
        setattr(
            experts, name, torch.nn.Parameter(scale.data * 16.0, requires_grad=False)
        )
    if native_prefill:
        from sglang.srt.layers.moe.humming_native import _expert_weights

        w13, s13, w2, s2 = _expert_weights(experts)
        experts.mega_l1_weights = (w13, s13)
        experts.mega_l2_weights = (w2, s2)
    else:
        experts.mega_l1_weights = (experts.w13_weight, experts.w13_weight_scale)
        experts.mega_l2_weights = (experts.w2_weight, experts.w2_weight_scale)
    metadata = get_global_expert_location_metadata()
    if metadata is not None and not native_prefill:
        logical_experts = metadata.num_logical_experts
        if logical_experts % 8:
            raise ValueError(
                "W4A8 MegaMoE canonical reduction requires logical experts divisible by EP8"
            )
        groups = (
            (
                metadata.physical_to_logical_map[experts.layer_id]
                // (logical_experts // 8)
            )
            .to(torch.int32)
            .contiguous()
        )
        physical_groups = torch.arange(
            groups.numel(), device=groups.device, dtype=torch.int32
        ) // (groups.numel() // 8)
        # Resolve the identity case once at load time so the runtime may
        # reduce locally before sending a single BF16 partial to each peer.
        if torch.equal(groups, physical_groups):
            groups = None
        experts.register_buffer("mega_w4a8_combine_groups", groups, persistent=False)
    experts._mega_moe_hcu_runtime = runtime
    experts._hcu_humming_w4a8 = use_humming
    experts._hcu_humming_native_prefill = native_prefill
    if native_prefill:
        logger.info_once(
            "HCU W4A8 MegaMoE: prepared Humming Native Prefill N32 weights"
        )
    elif use_humming:
        logger.info_once("HCU W4A8 MegaMoE: Humming N32 with Prefill INT8 combine")
    experts._mega_moe_hcu_w4a8_weights = True
    experts._mega_moe_weights_built = True


def _interleave_mega_moe_gate_up(t: torch.Tensor, gran: int = 8) -> torch.Tensor:
    # Match DeepGEMM's L1 gate/up layouts. FP8 activations use contiguous
    # gran-8 chunks; packed MXFP4 activations use even/odd gran-16 chunks.
    num_groups, n, *rest = t.shape
    half = n // 2
    gate = t[:, :half].reshape(num_groups, half // gran, gran, *rest)
    up = t[:, half:].reshape(num_groups, half // gran, gran, *rest)
    if gran == 16:
        result = torch.cat(
            [gate[:, :, 0::2], up[:, :, 0::2], gate[:, :, 1::2], up[:, :, 1::2]],
            dim=2,
        ).reshape(num_groups, n, *rest)
    else:
        result = torch.stack([gate, up], dim=2).reshape(num_groups, n, *rest)
    return torch.empty_like(t).copy_(result)


def _interleave_mega_moe_l1_weights(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    mma_type: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    gran = 16 if mma_type == "mxf4xmxf4" else 8
    return (
        _interleave_mega_moe_gate_up(l1_weights[0], gran=gran),
        _interleave_mega_moe_gate_up(l1_weights[1], gran=gran),
    )


def _transpose_mega_moe_sf_for_utccp(sf: torch.Tensor) -> torch.Tensor:
    num_groups, mn, packed_sf_k = sf.shape
    assert sf.dtype == torch.int and mn % 128 == 0
    result = (
        sf.reshape(num_groups, -1, 4, 32, packed_sf_k)
        .transpose(2, 3)
        .reshape(num_groups, mn, packed_sf_k)
    )
    return torch.empty_like(sf).copy_(result)


def build_mega_moe_experts_weights(experts) -> None:
    if _use_amd_flydsl_mega_moe():
        from sglang.srt.layers.moe.mega_moe_flydsl import (
            build_mega_moe_experts_weights as build_flydsl_mega_moe_weights,
        )

        build_flydsl_mega_moe_weights(experts)
        return

    from deep_gemm import (
        transform_sf_into_required_layout,
        transform_weights_for_mega_moe,
    )

    if getattr(experts, "_mega_moe_weights_built", False):
        return

    mma_type = _mega_moe_mma_type(experts)
    w13 = experts.w13_weight.data
    w13_sf_fp32 = experts.w13_weight_scale_inv.data
    w2 = experts.w2_weight.data
    w2_sf_fp32 = experts.w2_weight_scale_inv.data

    num_groups, n1, half_k1 = w13.shape
    k1 = half_k1 * 2
    check_mega_moe_shapes(hidden=k1, intermediate=n1 // 2, mma_type=mma_type)
    _, n2, half_k2 = w2.shape
    k2 = half_k2 * 2

    w13_sf = transform_sf_into_required_layout(
        w13_sf_fp32,
        mn=n1,
        k=k1,
        recipe=(1, 32),
        num_groups=num_groups,
        disable_ue8m0_cast=False,
    )
    w2_sf = transform_sf_into_required_layout(
        w2_sf_fp32,
        mn=n2,
        k=k2,
        recipe=(1, 32),
        num_groups=num_groups,
        disable_ue8m0_cast=False,
    )

    if envs.SGLANG_OPT_FIX_MEGA_MOE_MEMORY.get():
        # Build the interleaved L1 weight + scale once; share the weight buffer
        # between `w13_weight.data` (normal deep-ep path) and `mega_l1_weights[0]`
        # (mega moe path). Mega moe additionally needs a UTCCP-transposed scale;
        # the deep-ep path consumes the non-transposed interleaved scale and a
        # swizzle-aware activation kernel. L2 weight is untouched by the mega
        # transform, so the existing `w2_weight.data` is shared directly.
        w13_interleaved, w13_sf_interleaved = _interleave_mega_moe_l1_weights(
            (w13, w13_sf), mma_type
        )
        w13_sf_utccp = _transpose_mega_moe_sf_for_utccp(w13_sf_interleaved)
        w2_sf_utccp = _transpose_mega_moe_sf_for_utccp(w2_sf)

        experts.w13_weight.data = w13_interleaved
        experts.w13_weight_scale_inv.data = w13_sf_interleaved
        experts.w2_weight_scale_inv.data = w2_sf
        experts.w13_weight_scale_inv.format_ue8m0 = True
        experts.w2_weight_scale_inv.format_ue8m0 = True

        experts.mega_l1_weights = (experts.w13_weight.data, w13_sf_utccp)
        experts.mega_l2_weights = (experts.w2_weight.data, w2_sf_utccp)
        # EPLB moves each expert's slice of every parameter, so the UTCCP copies
        # move with the scales they are transposed from.
        experts.register_parameter(
            "mega_w13_weight_scale_utccp",
            torch.nn.Parameter(w13_sf_utccp, requires_grad=False),
        )
        experts.register_parameter(
            "mega_w2_weight_scale_utccp",
            torch.nn.Parameter(w2_sf_utccp, requires_grad=False),
        )
    else:
        l1_pair, l2_pair = transform_weights_for_mega_moe((w13, w13_sf), (w2, w2_sf))

        experts.mega_l1_weights = l1_pair
        experts.mega_l2_weights = l2_pair

    experts._mega_moe_weights_built = True


def _hcu_channelwise_scale(experts, names, rows: int, label: str) -> torch.Tensor:
    num_experts = int(experts.w13_weight.shape[0])
    for name in names:
        scale_param = getattr(experts, name, None)
        if scale_param is None:
            continue
        scale = scale_param.data if hasattr(scale_param, "data") else scale_param
        if scale.dim() == 3 and scale.shape == (num_experts, rows, 1):
            return scale.squeeze(-1).to(torch.float32).contiguous()
        if scale.dim() == 2 and scale.shape == (num_experts, rows):
            return scale.to(torch.float32).contiguous()
    raise ValueError(
        "HCU W8A8 MegaMoE requires channelwise FP32 scales shaped "
        f"[expert,row] for {label}; checked {', '.join(names)}"
    )


def build_hcu_w8a8_mega_moe_experts_weights(experts) -> None:
    runtime = get_hcu_mega_moe_runtime()

    if getattr(experts, "_mega_moe_weights_built", False):
        built_runtime = getattr(experts, "_mega_moe_hcu_runtime", None)
        if built_runtime != runtime:
            raise RuntimeError(
                "HCU MegaMoE expert weights were already built for "
                f"{built_runtime!r}, cannot reuse them with {runtime!r}"
            )
        return

    w13 = experts.w13_weight.data
    w2 = experts.w2_weight.data
    if w13.dim() != 3 or w2.dim() != 3 or w13.shape[0] != w2.shape[0]:
        raise ValueError("HCU W8A8 MegaMoE expects grouped 3D expert weights")
    if w13.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        raise ValueError("HCU W8A8 MegaMoE expects torch.float8_e4m3fn expert weights")

    num_experts, l1_rows, hidden = w13.shape
    _, l2_rows, intermediate = w2.shape
    if l1_rows != 2 * intermediate or l2_rows != hidden:
        raise ValueError("HCU W8A8 MegaMoE expects w13=[E,2I,H] and w2=[E,H,I]")

    w13_scale = _hcu_channelwise_scale(
        experts,
        ("w13_weight_scale", "w13_weight_scale1"),
        l1_rows,
        "w13",
    )
    w2_scale = _hcu_channelwise_scale(
        experts,
        ("w2_weight_scale", "w2_weight_scale1"),
        l2_rows,
        "w2",
    )

    if runtime == _HCU_MEGA_MOE_RUNTIME_DEEP_GEMM:
        if l1_rows % 16 != 0 or hidden % 64 != 0 or intermediate % 64 != 0:
            raise ValueError(
                "deep_gemm HCU W8A8 MegaMoE requires rows divisible by 16 "
                "and K divisible by 64"
            )
        import deepgemm.mega

        # Interleave both L1 gate/up weights and their channel scales before
        # Marlin w6 packing, exactly as in the operator team's FP8 demo.
        experts.mega_l1_weights, experts.mega_l2_weights = (
            deepgemm.mega.transform_weights_for_mega_moe(
                (w13, w13_scale), (w2, w2_scale)
            )
        )
        experts._mega_moe_hcu_weight_layout = "marlin_w6_interleaved"
    else:
        from megamoe.dcu_megamoe_opt.v3_config import staged_pack5_dims_supported

        if not (0 < num_experts <= 64) or not staged_pack5_dims_supported(
            hidden=hidden,
            intermediate_hidden=intermediate,
        ):
            raise ValueError(
                "standalone MegaMoE NORMAL requires 1..64 local experts, "
                "hidden divisible by 256 and intermediate divisible by 128 (<=4096)"
            )
        for label, weight in (("w13", w13), ("w2", w2)):
            _, rows, cols = weight.shape
            if rows % 256 != 0 or cols % 64 != 0:
                raise ValueError(
                    "standalone megamoe pack5 requires weight rows divisible "
                    f"by 256 and K divisible by 64, got {label}={tuple(weight.shape)}"
                )

        import megamoe

        normal_only_shape = (hidden, intermediate) not in {(4096, 2048), (7168, 3072)}
        if _is_pd_prefill_instance() or normal_only_shape:
            experts.mega_l1_weights = {
                "normal": (
                    megamoe.flatten_pack5_weight_asm_normal(w13.contiguous()),
                    w13_scale,
                )
            }
            experts.mega_l2_weights = {
                "normal": (
                    megamoe.flatten_pack5_weight_asm_normal(w2.contiguous()),
                    w2_scale,
                )
            }
            experts._mega_moe_hcu_weight_layout = "normal"
        else:
            experts.mega_l1_weights = {
                "unified": (
                    megamoe.flatten_pack5_weight(w13.contiguous()),
                    w13_scale,
                )
            }
            experts.mega_l2_weights = {
                "unified": (
                    megamoe.flatten_pack5_weight(w2.contiguous()),
                    w2_scale,
                )
            }
            experts._mega_moe_hcu_weight_layout = "unified"

    # Keep one GPU copy of each expert weight. V4.1's EP8 routed weights
    # occupy about 63 GiB/rank before shared/draft experts and KV cache;
    # retaining both checkpoint and Mega layouts exceeds device capacity.
    # Preserve parameter shapes for accounting, while sharing packed storage.
    for name, pair in (
        ("w13_weight", experts.mega_l1_weights),
        ("w2_weight", experts.mega_l2_weights),
    ):
        if isinstance(pair, dict):
            pair = next(iter(pair.values()))
        parameter = getattr(experts, name)
        parameter.data = pair[0].view(parameter.shape)

    experts._mega_moe_hcu_runtime = runtime
    experts._mega_moe_hcu_w8a8_weights = True
    experts._mega_moe_weights_built = True


def build_mega_moe_shared_weights(
    shared_experts,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    from deep_gemm import transform_weights_for_mega_moe

    gate_up_proj, down_proj = shared_experts.gate_up_proj, shared_experts.down_proj
    # L1 is copied interleaved (2*moe_intermediate*hidden FP8 bytes per layer);
    # the original stays for the forward_normal fallback above the token cap.
    return transform_weights_for_mega_moe(
        (gate_up_proj.weight.data, _transform_mega_moe_shared_sf(gate_up_proj)),
        (down_proj.weight.data, _transform_mega_moe_shared_sf(down_proj)),
    )


def _transform_mega_moe_shared_sf(linear) -> torch.Tensor:
    from deep_gemm import transform_sf_into_required_layout

    from sglang.srt.layers.quantization.fp8_utils import inverse_transform_scale_ue8m0

    n, k = linear.weight.shape
    sf = linear.weight_scale_inv.data
    if sf.dtype == torch.int32:
        # Requantized for the DeepGEMM linear runner.
        sf = inverse_transform_scale_ue8m0(sf, mn=n)[:, : k // 128]
        block_m, block_k = 128, 128
    else:
        block_m, block_k = linear.quant_method.quant_config.weight_block_size
    sf = sf.repeat_interleave(block_k // 32, dim=-1)
    if block_m == 128:
        return transform_sf_into_required_layout(
            sf, mn=n, k=k, recipe=(128, 32), disable_ue8m0_cast=False
        )
    if block_m != 1:
        sf = sf.repeat_interleave(block_m, dim=0)
    return transform_sf_into_required_layout(
        sf.unsqueeze(0).contiguous(),
        mn=n,
        k=k,
        recipe=(1, 32),
        num_groups=1,
        disable_ue8m0_cast=False,
    ).squeeze(0)
