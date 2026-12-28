# SPDX-License-Identifier: Apache-2.0
"""CP8 Engram lookup with the Unified FP8/E8M0 ReduceScatter payload."""

from functools import lru_cache
import logging

import torch

from sglang.srt.layers.hcu_dsv41_prefill_policy import (
    gfx938_engram_supported,
    gfx938_prefill_enabled,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _supported_device(index):
    props = torch.cuda.get_device_properties(index)
    return (
        props.gcnArchName.split(":")[0] == "gfx936"
        and props.multi_processor_count == 80
    )


def maybe_lookup(embedding, indices, all_indices, parallel):
    if (
        not indices.is_cuda
        or embedding.host_table is None
        or embedding.host_table.layout != "per_rank"
        or embedding.dim != 256
        or indices.ndim != 2
        or indices.shape[1] != 24
        or not 128 <= indices.shape[0] <= 4096
        or embedding.tp_size != 8
        or parallel.attn_cp_size != 8
        or parallel.tp_group.ranks != parallel.attn_cp_group.ranks
        or parallel.tp_group.rank_in_group != parallel.attn_cp_rank
    ):
        return None
    gfx938 = gfx938_engram_supported(
        indices.shape[0], gfx938_prefill_enabled(), indices.device.index
    )
    if not gfx938 and not _supported_device(indices.device.index):
        return None

    from sglang.kernels.ops.embeddings.hcu_engram_packed import gather_packed, unpack

    packed = all_indices.new_empty((*all_indices.shape, 264), dtype=torch.uint8)
    local_packed = indices.new_empty((*indices.shape, 264), dtype=torch.uint8)
    local = embedding._empty(indices)
    gather_packed(
        *embedding._table_ptrs(),
        all_indices.reshape(-1),
        packed,
        embedding.row_start,
        embedding.row_start + embedding.rows,
        rows=16 if gfx938 else 4,
    )
    # One owner contributes each row. Integer SUM transports the original bits.
    parallel.tp_group.reduce_scatter_tensor(
        local_packed.view(torch.int32), packed.view(torch.int32)
    )
    unpack(local_packed, local)
    if not getattr(embedding, "_unified_packed_logged", False):
        embedding._unified_packed_logged = True
        logger.info("Unified Prefill Engram: FP8/E8M0 packed ReduceScatter")
    return local
