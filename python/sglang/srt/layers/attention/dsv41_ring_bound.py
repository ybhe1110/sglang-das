"""HCU VERIFY6 compact gather with per-layer SWA and shared compressed KV."""

import torch
import triton
import triton.language as tl


@triton.jit
def setup_ring(I, C, A, L, E, S, D, HI, HL, NI, NL, Total, Blank, Q: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, 1024)
    n = tl.load(L + r)
    b = tl.load(E + r)
    row = tl.load(A + r * 128 + j, j < n, 0)
    old = tl.load(C + r * 640 + j - n, (j >= n) & (j < n + b), -1)
    h = Q // 6 * 128
    off = tl.where(row < h, (row // 128) * 256 + row % 128, 128 + row - h)
    out = tl.where(j < n, Q * 640 + tl.where(row >= 0, off, 2 * h), old)
    tl.store(I + r * 640 + j, tl.where(j < n + b, out, -1), j < 640)
    tl.store(Total + r, n + b)
    if r < Q // 6:
        src = tl.load(S + r * 128 + j, j < 128, 0)
        dst = tl.load(D + r * 128 + j, j < 128, 0)
        tl.store(HI + dst, src.to(tl.int32), j < 128)
        tl.store(HL + r, 128)
        tl.store(NI + r * 128 + j, tl.where((r == 0) & (j < Q), h + j, -1), j < 128)
        tl.store(NL + r, tl.where(r == 0, Q, 0))
    if r == 0:
        tl.store(Blank + j, 0.0, j < 512)


# Refresh at the start of each group of layers sharing compressed KV.
SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)


def ring_action(
    *,
    layer,
    q,
    page,
    group,
    target,
    draft,
    ragged,
    capturing,
    encoder,
    split,
    tokens,
    layout_rows,
    history_rows,
    swa_width,
    extra_width,
    capacity,
    swa_page,
    record_bytes,
    strides,
    workspace_pages,
    layout_match,
    view_match,
    signature,
    last,
):
    if not (
        target
        and capturing
        and not (draft or ragged or encoder or split)
        and layer in range(2, 40)
        and group == (6 if q in (24, 48) else 1)
        and tokens == 6
        and q in (24, 48, 60, 72, 84, 96)
        and page == (128 if layer < 20 else 256)
        and swa_width == 128
        and extra_width == 512
        and capacity == swa_page == 256
        and record_bytes == 584
        and history_rows == q // 6 * 128
        and layout_rows == history_rows + q
        and workspace_pages * 256 >= layout_rows
        and len(strides) == 2
        and all(s in (149504, 149760) for s in strides)
        and layout_match
        and view_match
        and signature is not None
    ):
        return "fallback", None
    key = (q, page, tuple(strides), signature)
    if layer in SOURCES:
        return "refresh", (layer, key)
    if last == (layer - 1, key):
        return "reuse", (layer, key)
    return "fallback", None


def prepare_ring(
    backend,
    layer,
    q,
    page,
    group,
    target,
    ragged,
    split,
    swa,
    ids,
    lengths,
    extra,
    ei,
    el,
    gathered,
    compact,
    gather,
):
    previous = getattr(backend, "_ring_last", None)
    backend._ring_last = None
    if not (
        target
        and not backend.is_dspark_draft
        and not ragged
        and not split
        and q in (24, 48, 60, 72, 84, 96)
        and layer in range(2, 40)
        and torch.cuda.is_current_stream_capturing()
    ):
        return None
    pool = backend.token_to_kv_pool
    window = getattr(pool, "request_window", None)
    meta = getattr(backend.forward_metadata, "core_attn_metadata", None)
    layout = getattr(meta, "request_window_layout", None)
    if (
        window is None
        or layout is None
        or window.layout is not layout
        or window.workspace is None
    ):
        return None
    loc = getattr(meta, "swa_out_cache_loc", None)
    write = getattr(layout, "write_loc", None)
    pending = getattr(window, "_pending_history", None)
    if (
        loc is None
        or write is None
        or pending is None
        or pending[1] is not layout
        or loc.shape != write.shape
        or tuple(loc.shape) != (q,)
        or loc.dtype != torch.int32
        or write.dtype != torch.int32
        or loc.device != write.device
        or loc.device != swa.device
        or not loc.is_contiguous()
        or not write.is_contiguous()
        or loc.data_ptr() != write.data_ptr()
    ):
        return None
    local = pool._swa_local_layer_id(layer)
    if not 0 <= local < len(window.state.kv_buffer):
        return None
    raw = window.state.kv_buffer[local]
    src = getattr(window, "_history_src_cache", None)
    if (
        src is None
        or raw.ndim != 2
        or swa.ndim != 4
        or extra is None
        or ei is None
        or el is None
    ):
        return None
    history = layout.history_loc
    dev = gathered.device
    tensors = (swa, ids, lengths, extra, ei, el, gathered, compact, src, history)
    if any(x.device != dev for x in tensors + (raw,)) or not raw.is_cuda:
        return None
    if not (
        raw.dtype == torch.uint8
        and raw.is_contiguous()
        and raw.size(1) >= 149504
        and swa.element_size() == extra.element_size() == 1
        and tuple(swa.shape[1:]) == (256, 1, 584)
        and tuple(extra.shape[1:]) == (page, 1, 584)
        and swa.stride(1) == 584
        and swa.stride(-1) == 1
        and all(x.is_contiguous() for x in tensors[1:3] + tensors[4:])
        and all(x.dtype == torch.int32 for x in (ids, lengths, ei, el, compact))
        and history.dtype == src.dtype == torch.int64
        and src.numel() == history.numel()
        and gathered.dtype == torch.bfloat16
        and tuple(gathered.shape) == (q, 640, 1, 512)
        and tuple(compact.shape) == (q, 1, 640)
        and tuple(ids.shape) == (q, 128)
        and tuple(ei.shape) == (q, 512)
        and lengths.shape == el.shape == (q,)
        and getattr(window, "_history_src_last_layer", None) == local
    ):
        return None
    signature = (
        id(layout),
        loc.data_ptr(),
        torch.cuda.current_stream(device=dev).cuda_stream,
        tuple((x.data_ptr(), tuple(x.stride())) for x in tensors),
    )
    action, key = ring_action(
        layer=layer,
        q=q,
        page=page,
        group=group,
        target=target,
        draft=backend.is_dspark_draft,
        ragged=ragged,
        capturing=True,
        encoder=getattr(backend, "encoder_replay", False),
        split=split,
        tokens=backend.speculative_num_draft_tokens,
        layout_rows=layout.size,
        history_rows=history.numel(),
        swa_width=ids.size(1),
        extra_width=ei.size(1),
        capacity=window.capacity,
        swa_page=window.page_size,
        record_bytes=swa.size(-1),
        strides=(raw.stride(0), swa.stride(0)),
        workspace_pages=swa.size(0),
        layout_match=(
            meta.swa_page_indices.shape == layout.indices.shape == ids.shape
            and meta.swa_page_indices.data_ptr() == ids.data_ptr()
            and meta.swa_topk_lengths.data_ptr()
            == layout.lengths.data_ptr()
            == lengths.data_ptr()
        ),
        view_match=window.workspace.kv_buffer[0].data_ptr() == swa.data_ptr(),
        signature=signature,
        last=previous,
    )
    if action == "fallback":
        return None
    nr = q // 6
    # Q72 packs two histories per segment. Leave the zero sentinel at 2*nr.
    segments, width, setup = (
        (nr // 2, 256, setup_segments) if q == 72 else (nr, 128, setup_ring)
    )
    if action == "refresh":

        def ints(*shape):
            return torch.empty(shape, device=dev, dtype=torch.int32)

        storage = torch.empty(
            ((q * 768 + 639) // 640, 640, 1, 512), device=dev, dtype=gathered.dtype
        )
        hi, hl, ni, nl, rt, ir = (
            ints(segments, width),
            ints(segments),
            ints(segments, 128),
            ints(segments),
            ints(q),
            ints(segments, 1, width + 128),
        )
        backend._ring_active = (storage, hi, hl, ni, nl, rt, ir)
    storage, hi, hl, ni, nl, rt, ir = backend._ring_active
    tail = storage.view(-1, 512)[q * 640 : q * 768].view(q, 128, 1, 512)
    y = swa.view(torch.uint8)
    if action == "refresh":
        tmp = torch.empty_like(compact)
        gather(
            y,
            ids,
            torch.zeros_like(lengths),
            extra.view(torch.uint8),
            ei,
            el,
            storage[:q],
            tmp,
            page,
            reuse_group=1,
        )
        setup[(q,)](
            compact,
            tmp,
            ids,
            lengths,
            el,
            src,
            history,
            hi,
            hl,
            ni,
            nl,
            rt,
            tail[2 * nr],
            q,
            num_warps=4,
        )
    ring = raw[:, :149504].view(-1, 256, 1, 584)
    gather(
        ring,
        hi,
        hl,
        y,
        ni,
        nl,
        tail[: segments * ((width + 128) // 128)].view(segments, width + 128, 1, 512),
        ir,
        256,
        reuse_group=1,
    )
    backend._ring_last = key
    return storage, compact, rt, None, None, None


@triton.jit
def setup_segments(I, C, A, L, E, S, D, HI, HL, NI, NL, Total, Blank, Q: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, 1024)
    n = tl.load(L + r)
    b = tl.load(E + r)
    row = tl.load(A + r * 128 + j, j < n, 0)
    old = tl.load(C + r * 640 + j - n, (j >= n) & (j < n + b), -1)
    h = Q // 6 * 128
    off = tl.where(row < h, (row // 256) * 384 + row % 256, 256 + row - h)
    out = tl.where(j < n, Q * 640 + tl.where(row >= 0, off, 2 * h), old)
    tl.store(I + r * 640 + j, tl.where(j < n + b, out, -1), j < 640)
    tl.store(Total + r, n + b)
    if r < Q // 6:
        src = tl.load(S + r * 128 + j, j < 128, 0)
        dst = tl.load(D + r * 128 + j, j < 128, 0)
        tl.store(HI + dst, src.to(tl.int32), j < 128)
        if r < Q // 12:
            tl.store(HL + r, 256)
            tl.store(NI + r * 128 + j, tl.where((r == 0) & (j < Q), h + j, -1), j < 128)
            tl.store(NL + r, tl.where(r == 0, Q, 0))
    if r == 0:
        tl.store(Blank + j, 0.0, j < 512)
