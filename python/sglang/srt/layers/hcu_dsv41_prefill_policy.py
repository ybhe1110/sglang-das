# SPDX-License-Identifier: Apache-2.0
"""Device and shape predicates for DeepSeek V4.1 W4A8 prefill."""

from functools import lru_cache

GFX938_PREFILL_CUS = (64, 72)
GFX938_PREFILL_ROWS = (512, 3584, 4096)
GFX938_DENSE_PREFILL_ROWS = tuple(range(512, 4097, 512))


@lru_cache(maxsize=None)
def is_gfx938_device(index):
    """Check the actual device lazily, after each worker selects its rank."""
    import torch

    if getattr(index, "type", "cuda") != "cuda" or not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(index)
    return (
        getattr(props, "gcnArchName", "").split(":", 1)[0] == "gfx938"
        and props.multi_processor_count in GFX938_PREFILL_CUS
    )


def dense_device_supported(arch, cu, enable_gfx938):
    arch = arch.split(":", 1)[0]
    return (arch == "gfx936" and cu == 80) or (
        enable_gfx938 and arch == "gfx938" and cu in GFX938_PREFILL_CUS
    )


def dense_shape_supported(arch, rows):
    if arch.split(":", 1)[0] == "gfx938":
        return rows in GFX938_DENSE_PREFILL_ROWS
    return rows == 4096


def auxiliary_prefill_supported(arch, cu, rows, enable_gfx938):
    """Keep the original gfx936 contract; opt in only validated gfx938 rows."""
    arch = arch.split(":", 1)[0]
    return (arch == "gfx936" and cu == 80 and rows == 4096) or (
        enable_gfx938
        and arch == "gfx938"
        and cu in GFX938_PREFILL_CUS
        and rows in GFX938_PREFILL_ROWS
    )


def gfx938_prefill_enabled():
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_disagg

    return (
        envs.SGLANG_HCU_DSV41_GFX938_PREFILL.get()
        and get_disagg().disaggregation_mode == "prefill"
    )


def gfx938_engram_supported(rows, enabled, index):
    # Smaller buckets are qualified only for the upstream gfx936 kernel.
    return enabled and rows == 4096 and is_gfx938_device(index)


def normal_device_supported(arch, cu, enable_gfx938, unified_prefill):
    arch = arch.split(":", 1)[0]
    return (arch == "gfx936" and cu == 80) or (
        enable_gfx938
        and unified_prefill
        and arch == "gfx938"
        and cu in GFX938_PREFILL_CUS
    )


def graph_local_experts(num_experts, *, redundant, static, gfx938):
    """Return the validated physical width, or zero to keep eager dispatch."""
    if num_experts == 384 and redundant == 0:
        return 48
    # Both placements retain 384 logical experts. Account for every physical
    # slot when reserving alignment padding and validating normal/LL graphs.
    if (
        static
        and gfx938
        and redundant in (64, 128)
        and num_experts == 384 + redundant
    ):
        return num_experts // 8
    return 0


def prefill_graph_width(num_experts, index):
    if num_experts == 384:
        return 48
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_exec

    moe = get_exec().moe
    return graph_local_experts(
        num_experts,
        redundant=moe.ep_num_redundant_experts,
        static=moe.ep_dispatch_algorithm == "static" and not moe.enable_eplb,
        gfx938=(
            gfx938_prefill_enabled()
            and envs.SGLANG_HCU_DSV41_UNIFIED_PREFILL.get()
            and is_gfx938_device(index)
        ),
    )


def normal_shape_supported(arch, layer_id, rows, *, cp=None):
    if arch.split(":", 1)[0] != "gfx938":
        return True
    if 0 <= layer_id < 21:
        # Front layers use the same exact and padded buckets as gfx936.
        # bucket_size() has already checked the configured shapes and padding.
        return 0 < rows <= 4096
    # The caller checks M == 16 * batch_size. Require the same unpadded
    # tail on every rank before entering the fixed-capacity collective.
    return (
        21 <= layer_id < 40
        and rows in range(32, 513, 16)
        and cp is not None
        and getattr(cp, "per_rank_actual_token", None) == [rows] * 8
        and getattr(cp, "per_rank_logical_token", None) == [rows] * 8
    )


def normal_graph_enabled(index=None):
    from sglang.srt.environ import envs

    if not (
        envs.SGLANG_HCU_DSV41_GFX938_NORMAL_MOE_GRAPH.get()
        and envs.SGLANG_HCU_DSV41_UNIFIED_PREFILL.get()
        and gfx938_prefill_enabled()
    ):
        return False
    if index is None:
        import torch

        index = torch.cuda.current_device()
    return is_gfx938_device(index)


def tail_graph_device_supported(arch, cu, enable_gfx938, tail_ll, unified):
    """Independent LL16 graph qualification; normal opt-in never admits tails."""
    arch = arch.split(":", 1)[0]
    return (arch == "gfx936" and cu == 80) or (
        arch == "gfx938"
        and cu in GFX938_PREFILL_CUS
        and enable_gfx938
        and tail_ll
        and unified
    )


def uniform_ll16_tail(cp):
    """All eight ranks must enter the capture vote with the same live shape."""
    return (
        tuple(getattr(cp, "per_rank_actual_token", None) or ()) == (16,) * 8
        and tuple(getattr(cp, "per_rank_logical_token", None) or ()) == (16,) * 8
    )


def tail_graph_enabled(index):
    from sglang.srt.environ import envs

    return (
        envs.SGLANG_HCU_DSV41_GFX938_TAIL_GRAPH.get()
        and gfx938_prefill_enabled()
        and envs.SGLANG_HCU_DSV41_UNIFIED_PREFILL.get()
        and is_gfx938_device(index)
    )


@lru_cache(maxsize=8)
def accepts_gemm_keyword(gemm, keyword):
    """Opaque native bindings cannot opt in to optional graph arguments."""
    import inspect

    try:
        param = inspect.signature(gemm).parameters.get(keyword)
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def gfx938_indexer_tail_supported(batch, tail, parallel, execution):
    """Restrict trimming to a single full CP8 chunk with a contiguous tail."""
    import torch

    cp = tail.cp_metadata
    return (
        is_gfx938_device(tail.positions.device)
        and torch.cuda.get_device_properties(tail.positions.device).multi_processor_count == 72
        and parallel.tp_group.ranks == parallel.attn_cp_group.ranks
        and parallel.tp_group.ranks == parallel.moe_ep_group.ranks
        and batch.batch_size == 1
        and batch.extend_seq_lens_cpu == [32768]
        and tail.local_lens_cpu == [16]
        and cp is not None
        and cp.per_rank_logical_token == [16] * 8
        and cp.per_rank_actual_token == [16] * 8
        and batch.hcu_moe_valid_token_mask is None
        and batch.pd_hidden_capture_layer_ids is None
        and not execution.features.enable_return_hidden_states
        and not execution.moe.enable_eplb
        and execution.moe.ep_dispatch_algorithm == "static"
    )
