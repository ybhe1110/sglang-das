"""Large-query CP8 SWA transport using the native quantized cache bytes.

The existing FP32 Norm/RoPE/quantization kernel runs on local rows. Communication
then carries 584 bytes per row instead of 1024. This is transport compression,
not a change to the model's quantization. Tail/permuted layouts retain native
materialization until separately validated. Buffers are shared across layers
on one stream and carry no KV validity across forwards.
"""

import os
import torch

ENABLED = os.environ.get("SGLANG_DV41_SWA_PACKED_CP", "0") == "1"


def maybe_store(
    kv, positions, forward_batch, backend, pool, layer_id, weight, eps, freqs
):
    if not ENABLED:
        return False
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.layers.attention.dsa.utils import (
        is_dsa_prefill_cp_round_robin_split,
    )
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    parallel = get_parallel()
    m = kv.shape[0]
    metadata = backend.forward_metadata
    reason = None
    if parallel.attn_cp_size != 8 or not is_dsa_prefill_cp_round_robin_split():
        reason = "cp_layout"
    # Only the full 32K/CP8 shape has a measured communication-chain gain.
    elif m != 4096:
        reason = "unmeasured_or_small_rows"
    elif (
        kv.ndim != 2
        or kv.shape[1] != 512
        or kv.dtype != torch.bfloat16
        or kv.stride(1) != 1
        or positions.numel() != m
    ):
        reason = "tensor_layout"
    elif (
        pool.kv_layout != KVLayout.V4
        or pool.swa_page_size != 256
        or pool.uniform_fp8
        or pool.is_bf16_attention_kv_cache
    ):
        reason = "cache_layout"
    elif (
        metadata.late_layer_tail is not None
        or getattr(forward_batch.attn_cp_metadata, "gather_index", None) is not None
    ):
        reason = "tail_or_permuted_layout"
    elif torch.cuda.is_current_stream_capturing():
        reason = "outer_graph"
    if reason:
        return False
    loc = backend.get_swa_out_cache_loc(forward_batch)
    if loc.numel() != m * 8 or not loc.is_contiguous():
        return False
    if getattr(pool, "request_window", None) is not None:
        core = getattr(metadata, "core_attn_metadata", None)
        window_layout = getattr(core, "request_window_layout", None)
        # Only real, full CP rows may target the active window workspace.
        # Tail, execution padding, and alternate location tables keep fallback.
        if (
            window_layout is None
            or window_layout.pos.numel() != m * 8
            or window_layout.write_loc.numel() != m * 8
            or window_layout.write_loc.data_ptr() != loc.data_ptr()
        ):
            return False
    from sglang.kernels.ops.attention.dsv4.elementwise import fused_k_norm_rope_flashmla
    from sglang.kernels.ops.attention.hcu_swa_transport import pack, scatter
    from sglang.srt.layers.dp_attention import attn_cp_all_gather_into_tensor

    layout, page = pool.kv_layout, pool.swa_page_size
    stream = torch.cuda.current_stream(kv.device)
    key = (kv.device.index, stream.cuda_stream)
    workspaces = getattr(pool, "_hcu_swa_transport_workspaces", None)
    if workspaces is None:
        workspaces = pool._hcu_swa_transport_workspaces = {}
    buffers = workspaces.get(key)
    if buffers is None or buffers[0] < m:
        capacity = ((m + 255) // 256) * 256
        rank_capacity = ((capacity * layout.bytes_per_token + 255) // 256) * 256
        buffers = (
            capacity,
            torch.empty(
                (capacity // page, layout.page_bytes(page)),
                device=kv.device,
                dtype=torch.uint8,
            ),
            torch.arange(capacity, device=kv.device, dtype=torch.int32),
            torch.empty(rank_capacity, device=kv.device, dtype=torch.uint8),
            torch.empty(rank_capacity * 8, device=kv.device, dtype=torch.uint8),
        )
        workspaces[key] = buffers
    _, scratch, local_loc, send_buf, receive_buf = buffers
    rank_bytes = ((m * layout.bytes_per_token + 255) // 256) * 256
    send, received = send_buf[:rank_bytes], receive_buf[: rank_bytes * 8]
    fused_k_norm_rope_flashmla(
        kv, weight, eps, freqs, positions.contiguous(), local_loc[:m], scratch, page, layout
    )
    pack(scratch, send, layout, page_size=page, rows=m)
    attn_cp_all_gather_into_tensor(received, send)
    # LayerSplit receives the same packed rows on every rank, but only the
    # owner may write persistent SWA. Non-owners read staging after prefetch.
    owns_layer = getattr(pool, "_owns_swa_layer_id", None)
    if owns_layer is None or owns_layer(layer_id):
        scatter(
            received,
            loc,
            pool.get_swa_raw_buffer(layer_id),
            m,
            layout,
            world=8,
            page_size=page,
        )
    return True
