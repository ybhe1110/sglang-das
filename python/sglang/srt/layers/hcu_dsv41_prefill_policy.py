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
