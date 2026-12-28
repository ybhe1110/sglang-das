# SPDX-License-Identifier: Apache-2.0
"""CP8/EP8 normal-mode MoE graphs with shared fixed-capacity storage.

The original model method still owns router, shared-expert/SBO hooks and merge.
Only the dispatcher/expert internals use the already validated vendor fused
dispatch_scatter and combine_gather APIs. No signal-based GEMM overlap is used."""
from contextlib import contextmanager
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
import time
import weakref
from types import SimpleNamespace


import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.layers.hcu_dsv41_prefill_policy import (
    accepts_gemm_keyword,
    gfx938_prefill_enabled,
    normal_device_supported,
    normal_graph_enabled,
    normal_shape_supported,
    prefill_graph_width,
)
from sglang.srt.utils.common import hcu_graph_capture_guard

UNIFIED_PREFILL = envs.SGLANG_HCU_DSV41_UNIFIED_PREFILL.get()
MODE = "graph" if UNIFIED_PREFILL else os.environ.get("SGLANG_DV41_NORMAL_MOE_GRAPH", "off")
if MODE not in ("off", "eager", "graph"):
    raise ValueError("SGLANG_DV41_NORMAL_MOE_GRAPH must be off, eager or graph")
AUDIT = os.environ.get("SGLANG_DV41_NORMAL_MOE_AUDIT_DIR")
VERIFY_CALLS = int(os.environ.get("SGLANG_DV41_NORMAL_MOE_VERIFY_CALLS", "0"))
MAX_M = 4096 if UNIFIED_PREFILL else int(
    os.environ.get("SGLANG_DV41_NORMAL_MOE_MAX_M", "4096")
)
FIRST_LAYERS = os.environ.get("SGLANG_DV41_NORMAL_MOE_FIRST_LAYERS", "0") == "1"
if MAX_M not in (64, 992, 2048, 4096):
    raise ValueError("Normal MoE max M must be a validated shape")
SIZES = tuple(m for m in (64, 992, 2048, 4096) if m <= MAX_M)
BUCKETED = os.environ.get("SGLANG_DV41_NORMAL_MOE_BUCKETED", "0") == "1"
MULTI_REQUEST = os.environ.get("SGLANG_DV41_NORMAL_MOE_MULTI_REQUEST", "0") == "1"
COMPACT_ACTIVATION = UNIFIED_PREFILL or (
    os.environ.get("SGLANG_DV41_NORMAL_MOE_COMPACT_ACTIVATION", "0") == "1"
)
TAIL_MULTI = os.environ.get("SGLANG_DV41_NORMAL_MOE_TAIL_MULTI", "0") == "1"
EXTENDED_BATCHES = UNIFIED_PREFILL or (
    os.environ.get("SGLANG_DV41_NORMAL_MOE_EXTENDED_BATCHES", "0") == "1"
)
# Exact CP8 tail shapes cover B5..B32, including non-power-of-two batches.
# Larger shapes serve short cached queries in the ordinary MoE layers.
# 2176/2688 cover 17/21 packed 1K requests without exceeding 12.5% padding.
# Capture coverage changes; GEMMs, routing and combine arithmetic do not.
EXTENDED_SIZES = tuple(range(80, 513, 16)) + (
    640,
    768,
    896,
    1280,
    1536,
    1792,
    2176,
    2560,
    2688,
    3072,
    3584,
)
# A comparison may reserve the same arena while enabling different subsets
# of validated routes. Without an override, preserve the original capacity.
RESERVE_MAX_M = 4096 if UNIFIED_PREFILL else int(
    os.environ.get("SGLANG_DV41_NORMAL_MOE_RESERVE_MAX_M", str(MAX_M))
)
if RESERVE_MAX_M not in (64, 992, 2048, 4096) or RESERVE_MAX_M < MAX_M:
    raise ValueError("Normal MoE reserved max M must be validated and cover all routes")
RESERVE_SIZES = tuple(m for m in (64, 992, 2048, 4096) if m <= RESERVE_MAX_M)
# HIPC mode 1006 selects one expert per 128-row tile. A 64-row expert
# boundary can leave the next expert's live rows unwritten.
H, I, E, WORLD, TOPK = 5120, 2304, 48, 8, 6
ALIGN = 64 if UNIFIED_PREFILL else 128
_workspaces = {}
_graph_owners = weakref.WeakSet()
REUSE_FALLBACK = os.environ.get(
    "SGLANG_DV41_NORMAL_MOE_FALLBACK_REUSE", "1" if UNIFIED_PREFILL else "0"
) == "1"
REUSE_CP = os.environ.get(
    "SGLANG_DV41_CP_GATHER_REUSE_MOE_ARENA", "1" if UNIFIED_PREFILL else "0"
) == "1"


@contextmanager
def _arena_use(arena):
    if arena.active:
        raise RuntimeError("Concurrent normal MoE Graph arena use is unsupported")
    arena.active = True
    complete = False
    try:
        ordered = REUSE_FALLBACK or REUSE_CP
        stream = torch.cuda.current_stream(arena.down.device) if ordered else None
        event = getattr(arena, "_borrow_event", None)
        if ordered and event is not None and arena._borrow_stream != stream.cuda_stream:
            stream.wait_event(event)
        yield
        complete = True
    finally:
        try:
            if complete and ordered:
                if event is None:
                    event = arena._borrow_event = torch.cuda.Event()
                # A lease can span target forward and its draft KV consumer.
                # Record the last consumer's stream, not only the producer's.
                stream = torch.cuda.current_stream(arena.down.device)
                event.record(stream)
                arena._borrow_stream = stream.cuda_stream
        finally:
            arena.active = False


def _borrow_candidate(x, rows, dtype=torch.bfloat16):
    arena = _workspaces.get(x.device.index)
    if (
        arena is None
        or arena.active
        or torch.cuda.is_current_stream_capturing()
        or x.ndim != 2
        or x.shape[1] != H
        or x.dtype != dtype
        or not x.is_contiguous()
        or not 0 < rows <= arena.down.shape[0]
        or x.untyped_storage().data_ptr() == arena.down.untyped_storage().data_ptr()
    ):
        return None
    return arena


@contextmanager
def reusable_humming_workspace(output, shared_output, sym):
    """Lend BF16 scratch only for a sequential eager CP8 call."""
    arena = _borrow_candidate(output, output.shape[0])
    if (
        arena is None
        or not UNIFIED_PREFILL
        or not REUSE_FALLBACK
        or sym.hidden != H
        or sym.intermediate_hidden != I
        or sym.group.size() != WORLD
        or sym.num_topk != TOPK
        or (shared_output is not None and
            shared_output.untyped_storage().data_ptr() == arena.storage.data_ptr())
    ):
        yield None
        return
    from sglang.srt.batch_overlap.two_batch_overlap import is_tbo_enabled

    if is_tbo_enabled():
        yield None
        return
    # The lease waits for prior graph/replay users. The main stream joins
    # dispatch before the GEMMs, and the combine consumes down before release.
    with _arena_use(arena):
        yield arena


@contextmanager
def reusable_masked_workspace(layer, x, padded_m):
    if not REUSE_FALLBACK:
        yield None
        return
    if layer.w13_weight_scale.ndim != 3:
        yield None
        return
    local = layer.w13_weight_scale.shape[0]
    if (
        tuple(layer.w13_weight_scale.shape) != (local, 2 * I, 1)
        or tuple(layer.w2_weight_scale.shape) != (local, H, 1)
        or layer.w4a8_padded_intermediate_size != I
    ):
        yield None
        return
    rows = local * padded_m
    arena = _borrow_candidate(x, rows)
    if arena is None or local != arena.local_experts:
        yield None
        return
    with _arena_use(arena):
        if not getattr(arena, "masked_borrow_audited", False):
            arena.masked_borrow_audited = True
            _audit(-1, x.shape[0], "masked_workspace", rows=rows,
                   borrowed_bytes=rows * H * 2, return_storage_independent=True)
        yield arena.down[:rows].view(local, padded_m, H)


@contextmanager
def reusable_cp_gather_workspace(x, cp_size):
    if not REUSE_CP or cp_size != WORLD:
        yield None
        return
    rows = x.shape[0] * cp_size
    arena = _borrow_candidate(x, rows)
    if arena is None:
        yield None
        return
    with _arena_use(arena):
        if not getattr(arena, "cp_borrow_audited", False):
            arena.cp_borrow_audited = True
            _audit(-1, x.shape[0], "cp_gather_workspace", rows=rows,
                   borrowed_bytes=rows * H * 2,
                   lifetime="until_compressor_projection_completes")
        yield arena.down[:rows]


@contextmanager
def reusable_cp_aux_workspace(x, cp_size):
    """Borrow packed DSpark aux until its draft KV consumer has completed."""
    if not REUSE_CP or cp_size != WORLD:
        yield None
        return
    if x.ndim != 2 or x.shape[1] != 3 * H or not x.is_contiguous():
        yield None
        return
    from sglang.srt.layers.utils.hcu_cp_utils import (
        _use_inplace_cp_output,
        _use_segmented_cp_output,
    )

    global_rows = x.shape[0] * cp_size
    arena = _borrow_candidate(x.view(-1, H), global_rows * 3)
    if arena is None or not (
        _use_inplace_cp_output(x, global_rows, cp_size)
        or _use_segmented_cp_output(x, global_rows, cp_size)
    ):
        yield None
        return
    with _arena_use(arena):
        if not getattr(arena, "cp_aux_borrow_audited", False):
            arena.cp_aux_borrow_audited = True
            logging.getLogger(__name__).info(
                "DSpark CP aux reuses %.1f MiB of the reserved MoE workspace "
                "through draft KV injection", global_rows * 3 * H * 2 / 2**20,
            )
            _audit(-1, x.shape[0], "cp_aux_workspace",
                   borrowed_bytes=global_rows * 3 * H * 2,
                   lifetime="until_draft_kv_injection_completes")
        yield arena.down[: global_rows * 3].view(global_rows, 3 * H)


@contextmanager
def reusable_contiguous_workspace(x, rows, gate_width):
    if not REUSE_FALLBACK or gate_width != 2 * I:
        yield None
        return
    arena = _borrow_candidate(x, rows, dtype=torch.int8)
    if arena is None or (
        x.untyped_storage().data_ptr() == arena.a.untyped_storage().data_ptr()
    ):
        yield None
        return
    with _arena_use(arena):
        down = arena.down[:rows]
        gate = down.view(-1)[: rows * gate_width].view(rows, gate_width)
        if not getattr(arena, "contiguous_borrow_audited", False):
            arena.contiguous_borrow_audited = True
            _audit(-1, x.shape[0], "contiguous_workspace", rows=rows,
                   borrowed_bytes=rows * (3 * H + 4), return_storage_independent=True)
        yield arena.a[:rows], arena.scale[:rows], gate, down


def _capture_hold(state, *objects):
    """Own native metadata/event resources for the lifetime of the graph entry.

    Do not retain the unused token-major recv payload. EventOverlap may carry
    auxiliary tensors; retaining its native EventHandle suffices for event life.
    """
    refs = getattr(state, "_capture_refs", None)
    if refs is None:
        return

    def add(value):
        if value is None:
            return
        if isinstance(value, (tuple, list)):
            for part in value:
                add(part)
        elif hasattr(value, "event"):
            if value.event is not None:
                refs.append(value.event)
        else:
            refs.append(value)

    for value in objects:
        add(value)


def note_fixed_work(buffer):
    """Track the last host-counter writer without blocking Graph execution.

    The vendor normal notify kernel writes mapped host counters even with a
    fixed receive capacity. A subsequent host-count dispatch resets/polls the
    same counters on the CPU. Its stream dependency cannot order that CPU
    reset against an outstanding Graph writer. Record a completion event and
    wait only when actually returning to a host-count dispatch.
    """
    event = getattr(buffer, "_hcu_fixed_dispatch_event", None)
    if event is None:
        event = buffer._hcu_fixed_dispatch_event = torch.cuda.Event()
    event.record(torch.cuda.current_stream())
    buffer._hcu_fixed_dispatch_pending = True


def synchronize_normal_fallback(buffer):
    if getattr(buffer, "_hcu_fixed_dispatch_pending", False):
        buffer._hcu_fixed_dispatch_event.synchronize()
        buffer._hcu_fixed_dispatch_pending = False


@triton.jit(do_not_specialize=["REAL"])
def _copy_padded_input(X, Y, REAL, TOTAL: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + i, i < REAL, 0)
    tl.store(Y + i, value, i < TOTAL)


def bucket_size(rows):
    if rows <= 0:
        return None
    if TAIL_MULTI and rows in (32, 48):
        return rows
    if rows in SIZES:
        return rows
    extra = tuple(m for m in EXTENDED_SIZES if m <= MAX_M) if EXTENDED_BATCHES else ()
    if rows in extra:
        return rows
    if BUCKETED:
        for size in sorted(set((64, 992, 1024, 2048, 4096) + extra)):
            if rows <= size <= MAX_M and size * 8 <= rows * 9:
                return size
    return None


@triton.jit
def _block_counts(MI, C, N: tl.constexpr, GROUP: tl.constexpr):
    group = tl.program_id(0) * GROUP + tl.arange(0, GROUP)
    row = tl.arange(0, 64)
    ids = tl.load(MI + group[:, None] * 64 + row[None, :], group[:, None] < N, -1)
    tl.store(C + group, tl.sum((ids >= 0).to(tl.int32), 1), group < N)


@triton.jit
def _compact_live_rows(MI, COUNT, BANDS: tl.constexpr, BLOCK: tl.constexpr):
    # Expert padding can contain empty 64-row bands before later live experts.
    # Find the final live band without assuming a monotonic validity predicate.
    band = tl.arange(0, BLOCK)
    valid = tl.load(MI + band * 64, band < BANDS, -1) >= 0
    end = tl.max(tl.where(valid, band + 1, 0), 0)
    tl.store(COUNT, end * 64)


def _audit(layer, m, kind, **values):
    if AUDIT:
        from sglang.srt.runtime_context import get_parallel

        rank = get_parallel().tp_rank
        directory = Path(AUDIT) / f"rank{rank}"
        directory.mkdir(parents=True, exist_ok=True)
        values.update(time_ns=time.time_ns(), layer=layer, local_m=m, rank=rank)
        (directory / f"layer{layer}_m{m}_{kind}.json").write_text(
            json.dumps(values, indent=2) + "\n"
        )


@lru_cache(None)
def _supported_device(device):
    p = torch.cuda.get_device_properties(device)
    return normal_device_supported(
        p.gcnArchName,
        p.multi_processor_count,
        envs.SGLANG_HCU_DSV41_GFX938_NORMAL_MOE_GRAPH.get()
        and gfx938_prefill_enabled(),
        UNIFIED_PREFILL,
    )


def _native_graph_supported(buffer):
    # The fixed-layout path in DeepEP is valid only in one RDMA rank.
    runtime = getattr(buffer, "runtime", None)
    ranks = getattr(runtime, "get_num_rdma_ranks", None)
    return (
        callable(getattr(buffer, "dispatch_scatter", None))
        and callable(getattr(buffer, "combine_gather", None))
        and callable(ranks)
        and ranks() == 1
    )


def _capacity(m, align, local_experts):
    # Each physical expert pads its own live rows independently.
    worst = WORLD * m * TOPK + local_experts * (align - 1)
    return triton.cdiv(worst, align) * align


def reserve_for_model(model):
    """Charge persistent storage before the ordinary KV capacity calculation.

    SGLang invokes the model's post-load precompile hook before profiling free
    bytes for KV. A service must not allocate this persistent worst-case arena
    from the activation headroom after that capacity has already been fixed.
    The optional reserve-only flag lets a controlled A/B match KV capacity.
    """
    if MODE == "off" and os.environ.get("SGLANG_DV41_NORMAL_MOE_RESERVE", "0") != "1":
        return
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if p.attn_cp_size != WORLD or p.moe_ep_size != WORLD:
        return
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) != "deepseek_v41":
        return
    for module in model.modules():
        expert = getattr(module, "experts", None)
        if not getattr(expert, "use_hcu_w4a8_reference", False):
            continue
        device = expert.w13_weight.device
        if not _supported_device(device.index):
            return
        gfx938 = normal_graph_enabled(device.index)
        local = E
        if gfx938:
            local = prefill_graph_width(expert.w13_weight_scale.shape[0] * WORLD, device.index)
            inners = getattr(expert.dispatcher, "_inners", ())
            if not local or len(inners) != 1:
                return
            normal = getattr(inners[0], "_normal_dispatcher", None)
            if normal is None:
                return
        if MAX_M == 4096:
            from deep_ep import Buffer, Config
            from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPConfig

            config = DeepEPConfig.get_instance().normal_combine_config
            if config is None:
                config = Buffer.get_combine_config(WORLD)
            required = Config(24, 4, 512, 6, 128).get_nvl_buffer_size_hint(H * 2, WORLD)
            if config.get_nvl_buffer_size_hint(H * 2, WORLD) < required:
                if gfx938:
                    return
                raise RuntimeError(
                    "M4096 normal Graph needs the validated enlarged DeepEP NVL buffer; "
                    "pass --deepep-config with 24 SMs and NVL receive capacity 512"
                )
        if gfx938 and not _native_graph_supported(normal._get_buffer()):
            return
        if device.index not in _workspaces:
            if envs.SGLANG_DSV4_CP_OUTPUT_INPLACE.get():
                from sglang.srt.layers.utils.hcu_cp_output_chunked import preload

                preload(device)
            if UNIFIED_PREFILL:
                try:
                    from deepgemm import m_grouped_w4a8_gemm_nt_contiguous_hipc
                except ImportError:
                    if gfx938:
                        return
                    raise

                if not accepts_gemm_keyword(
                    m_grouped_w4a8_gemm_nt_contiguous_hipc, "config"
                ):
                    if gfx938:
                        return
                    raise RuntimeError(
                        "Unified Prefill requires DeepGEMM contiguous HIPC config support"
                    )
            arena = _workspaces[device.index] = _Workspace(device, local)
            if UNIFIED_PREFILL:
                logging.getLogger(__name__).info(
                    "Unified Prefill normal MoE Graph: max M=4096, expert alignment=%s, mode=%s",
                    arena.align,
                    arena.gemm_mode,
                )
            arena.mi.fill_(-1)
            reserve_shapes = sorted(
                set(RESERVE_SIZES)
                | {32, 48}
                | ({1024} if RESERVE_MAX_M >= 1024 else set())
            )
            if EXTENDED_BATCHES:
                reserve_shapes = sorted(
                    set(reserve_shapes)
                    | {m for m in EXTENDED_SIZES if m <= RESERVE_MAX_M}
                )
            for m in reserve_shapes:
                cap = _capacity(m, arena.align, local)
                bands = cap // 64
                _block_counts[(triton.cdiv(bands, 16),)](
                    arena.mi, arena.counts, bands, 16, num_warps=4
                )
                if m >= 992:
                    _compact_live_rows[(1,)](
                        arena.mi, arena.compact_count, bands, triton.next_power_of_2(bands), num_warps=1
                    )
            _audit(
                -1,
                RESERVE_MAX_M,
                "arena_reserve",
                arena_bytes=arena.bytes,
                before_kv_capacity_planning=True,
                mode=MODE,
                routing_max_m=MAX_M,
                reserved_max_m=RESERVE_MAX_M,
                counts_kernels_loaded=True,
            )
        return
    raise RuntimeError(
        "Normal MoE arena requested but no supported W4A8 expert module was found"
    )


class _Workspace:
    """A single worst-case arena, plus small input/output buffers per M.

    The bound covers all source tokens selecting all six experts on one rank.
    It is independent of expected expert load. Sequential use is mandatory.
    """

    def __init__(self, device, local_experts=None):
        self.local_experts = E if local_experts is None else local_experts
        self.gfx938 = normal_graph_enabled(device)
        # Keep the existing 1002 layout on gfx936. Mode 1006 needs 128-row
        # boundaries for each physical expert, including replica slots.
        self.gemm_mode = 1006 if self.gfx938 else 1002
        self.align = 128 if self.gfx938 else ALIGN
        cap = _capacity(RESERVE_MAX_M, self.align, self.local_experts)
        # W13 reads a and writes gate. W2 reads q and writes down. Lay out
        # gate/down at the start and put q past the end of down, allowing
        # dispatch a to overlap only the unused tail of down during W13.
        gate_bytes = cap * 2 * I * 2
        down_bytes = cap * H * 2
        normal_bytes = gate_bytes + cap * H
        nbytes = normal_bytes
        if (
            UNIFIED_PREFILL and REUSE_FALLBACK
            and os.environ.get("SGLANG_HCU_PREFILL_HUMMING_MOE_ARENA", "1") == "1"
            and os.environ.get("SGLANG_HCU_PREFILL_HUMMING_MOE_INT8_ARENA", "1") == "1"
            and os.environ.get("SGLANG_ENABLE_HUMMING_MOE") == "1"
        ):
            # Reserve before KV sizing. The CP8 deployment has two EPLB
            # replicas per rank. Check the actual padded capacity again at use.
            rows = triton.cdiv(WORLD * RESERVE_MAX_M * TOPK + (E + 2) * 63, 64) * 64
            # Match _w4a8_scratch: X + BF16 gate, then act + BF16 down.
            nbytes = max(nbytes, rows * max(H + 4 * I, I + 2 * H))
        storage = torch.empty(nbytes, device=device, dtype=torch.int8)
        self.storage = storage
        self.a = storage[gate_bytes:normal_bytes].view(cap, H)
        self.down = storage[:down_bytes].view(torch.bfloat16).view(cap, H)
        self.q = storage[down_bytes : down_bytes + cap * I].view(cap, I)
        self.scale = torch.empty((cap, 1), device=device, dtype=torch.float32)
        self.mi = torch.empty((cap,), device=device, dtype=torch.int32)
        self.oi = torch.empty(
            (WORLD * RESERVE_MAX_M, TOPK), device=device, dtype=torch.int32
        )
        self.counts = torch.empty((cap // 64,), device=device, dtype=torch.int32)
        self.compact_count = torch.empty((1,), device=device, dtype=torch.int32)
        # Captures already share one sequential arena. Only the inputs may
        # share storage across shapes: copy_ precedes replay on the same stream.
        # Keep each shape's returned result independent of this input storage.
        self.shared_input = (
            torch.empty((RESERVE_MAX_M, H), device=device, dtype=torch.bfloat16)
            if EXTENDED_BATCHES
            and os.environ.get("SGLANG_DV41_NORMAL_MOE_SHARED_INPUT", "0") == "1"
            else None
        )
        self.states = {}
        # The arena already requires sequential use. Captured intermediates
        # never escape: inputs and result live outside the private Graph pool.
        # Share temporary storage across M as well as layers; otherwise dozens
        # of new batch shapes retain independent pools after warmup.
        self.shared_variant_pools = {}
        self.active = False
        self.bytes = sum(
            t.numel() * t.element_size()
            for t in (
                storage,
                self.scale,
                self.mi,
                self.oi,
                self.counts,
                self.compact_count,
            )
        )
        if self.shared_input is not None:
            self.bytes += self.shared_input.numel() * self.shared_input.element_size()

    def state(self, m, count):
        if not 0 < m <= RESERVE_MAX_M:
            raise ValueError("Normal MoE Graph shape exceeds its reserved arena")
        if m not in self.states:
            self.states[m] = _Shape(self, m, count)
        state = self.states[m]
        if (count is None) != (state.count is None):
            raise RuntimeError("Normal MoE Graph live-count contract changed")
        if count is not None:
            if count.dtype != state.count.dtype:
                raise RuntimeError("Normal MoE Graph live-count dtype changed")
            state.count.copy_(count)
        return state


class _Shape:
    def __init__(self, arena, m, count):
        self.m = m
        self.local_experts = arena.local_experts
        self.align, self.gemm_mode = arena.align, arena.gemm_mode
        self.cap = _capacity(m, self.align, self.local_experts)
        self.a, self.down = arena.a[: self.cap], arena.down[: self.cap]
        self.scale = arena.scale[: self.cap]
        self.mi, self.oi = arena.mi[: self.cap], arena.oi[: WORLD * m]
        self.counts = arena.counts[: self.cap // 64]
        self.compact_count = arena.compact_count
        # GEMM1 has consumed a/scale before activation writes q/scale.
        # GEMM2 can then overwrite gate and the first part of a with down.
        self.q = arena.q[: self.cap]
        self.gate = self.down.view(-1)[: self.cap * 2 * I].view(self.cap, 2 * I)
        self.fixed = (
            arena.shared_input[:m]
            if arena.shared_input is not None
            else torch.empty((m, H), device=arena.a.device, dtype=torch.bfloat16)
        )
        self.result = torch.empty_like(self.fixed)
        self.count = count.clone() if count is not None else None
        self.pool = torch.cuda.graph_pool_handle()
        self.recv_ids = self.recv_weights = None

    def dispatch(self, normal, x, ids, weights, previous):
        from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPConfig

        assert isinstance(x, tuple) and x[0].shape == (self.m, H)
        assert x[0].dtype == torch.int8 and x[1].dtype == torch.float32
        assert ids.shape == (self.m, TOPK) and ids.dtype == torch.int64
        buffer = normal._get_buffer()
        _capture_hold(self, previous)
        pr, pd, pe, mask, previous = buffer.get_dispatch_layout(
            ids,
            self.local_experts * WORLD,
            previous_event=previous,
            async_finish=normal.async_finish,
            allocate_on_comm_stream=previous is not None,
        )
        _capture_hold(self, x, ids, weights, pr, pd, pe, mask, previous)
        recv, self.recv_ids, self.recv_weights, counts, handle, event = (
            buffer.dispatch_scatter(
                x,
                self.a,
                self.oi,
                self.scale,
                self.mi,
                topk_idx=ids,
                topk_weights=weights,
                num_tokens_per_rank=pr,
                num_tokens_per_rdma_rank=pd,
                num_tokens_per_expert=pe,
                is_token_in_rank=mask,
                expert_alignment=self.align,
                config=DeepEPConfig.get_instance().normal_dispatch_config,
                previous_event=previous,
                async_finish=normal.async_finish,
                allocate_on_comm_stream=previous is not None and normal.async_finish,
                num_worst_tokens=WORLD * self.m,
            )
        )
        # The token-major recv payload is intentionally not populated by the
        # fused API. Only our expert branch may consume this dispatch output.
        if counts is not None and not (isinstance(counts, list) and len(counts) == 0):
            raise RuntimeError(
                "Fixed-capacity dispatch unexpectedly returned host expert counts"
            )
        _capture_hold(self, self.recv_ids, self.recv_weights, handle, event)
        normal.handle = handle
        return recv, self.recv_ids, self.recv_weights, counts, event

    def experts(self, layer):
        from deepgemm import m_grouped_w4a8_gemm_nt_contiguous_hipc as gemm
        from lightop import fuse_silu_mul_clamp_quant_ep

        gemm_kwargs = {"config": {"MODE": self.gemm_mode}} if UNIFIED_PREFILL else {}
        gemm(
            (self.a, self.scale),
            (layer.w13_weight, layer.w13_weight_scale),
            self.gate,
            self.mi,
            **gemm_kwargs,
        )
        bands = self.cap // 64
        if COMPACT_ACTIVATION and self.m >= 992:
            from lightop import fuse_silu_mul_clamp_quant

            _compact_live_rows[(1,)](self.mi, self.compact_count, bands, triton.next_power_of_2(bands), num_warps=1)
            fuse_silu_mul_clamp_quant(
                self.gate,
                10.0,
                output=self.q,
                scales=self.scale,
                num_local_tokens_tensor=self.compact_count,
            )
        else:
            _block_counts[(triton.cdiv(bands, 16),)](
                self.mi, self.counts, bands, 16, num_warps=4
            )
            fuse_silu_mul_clamp_quant_ep(
                self.gate.view(bands, 64, 2 * I),
                10.0,
                self.counts,
                64,
                output=self.q.view(bands, 64, I),
                scales=self.scale.view(bands, 64, 1),
            )
        gemm(
            (self.q, self.scale),
            (layer.w2_weight, layer.w2_weight_scale),
            self.down,
            self.mi,
            **gemm_kwargs,
        )
        return self.down

    def combine(self, normal, x, previous):
        from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPConfig

        if x.data_ptr() != self.down.data_ptr() or tuple(x.shape) != tuple(
            self.down.shape
        ):
            raise RuntimeError(
                "Fixed-capacity MoE combine received an unexpected workspace"
            )
        _capture_hold(self, previous)
        result, _, event = normal._get_buffer().combine_gather(
            x,
            normal.handle,
            self.oi,
            self.recv_ids,
            self.recv_weights,
            config=DeepEPConfig.get_instance().normal_combine_config,
            previous_event=previous,
            async_finish=normal.async_finish,
            allocate_on_comm_stream=previous is not None,
        )
        _capture_hold(self, result, event)
        return result, event


@contextmanager
def _active(module, normal, arena, state):
    with _arena_use(arena):
        module._hcu_normal_graph_active = True
        normal._hcu_normal_graph_context = state
        module.experts._hcu_normal_graph_context = state
        try:
            # Graph replay skips these Python mode/layout transitions.
            buffer = normal._get_buffer()
            if buffer.runtime.get_num_rdma_ranks() != 1:
                raise RuntimeError(
                    "Fixed-capacity normal Graph is validated for intranode EP8 only"
                )
            yield
        finally:
            normal._hcu_normal_graph_context = None
            module.experts._hcu_normal_graph_context = None
            state.recv_ids = state.recv_weights = None
            module._hcu_normal_graph_active = False


def _shadow(
    module, normal, state, batch, entry, reference_input=None, reference_batch=None
):
    rows = reference_input.shape[0] if reference_input is not None else state.m
    result = state.result[:rows]
    if entry.checked >= VERIFY_CALLS:
        return result
    candidate = result.clone()
    # Leave the recursion guard in place while temporarily restoring the
    # ordinary host-count, 256-aligned dispatch/scatter/GEMM/gather path.
    normal._hcu_normal_graph_context = None
    module.experts._hcu_normal_graph_context = None
    try:
        reference = module.forward_deepep(
            reference_input if reference_input is not None else state.fixed,
            reference_batch or batch,
            input_ids_global=None,
        ).clone()
    finally:
        normal._hcu_normal_graph_context = state
        module.experts._hcu_normal_graph_context = state
    torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
    if not bool(torch.isfinite(candidate).all()):
        raise AssertionError("Nonfinite normal Graph output")
    _audit(
        module.layer_id,
        state.m,
        f"{entry.signature}_verify{entry.checked}",
        passed=True,
        route_signature=entry.signature,
        full_output_bitwise=True,
        original_alignment=256,
        candidate_alignment=state.align,
        input_norm=float(state.fixed.float().norm()),
        note="Actual router, weights, shared expert and merge; full original eager reference",
    )
    entry.checked += 1
    result.copy_(candidate)
    return result


def maybe_forward(module, hidden, forward_batch):
    # Both wrappers recursively invoke the unmodified method with deliberately
    # minimal static metadata. Reject either recursion before reading requests.
    if (
        MODE == "off"
        or getattr(module, "_hcu_normal_graph_active", False)
        or getattr(module, "_tail_graph_active", False)
    ):
        return None
    from sglang.srt.runtime_context import get_parallel, get_exec
    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
        _ExpertDistributionRecorderNoop,
    )

    from sglang.srt.models.deepseek_common.amd.deepseek_v2_hip_moe import (
        batch_has_images,
    )

    p = get_parallel()
    # Preserve the single-request LL tail. Multi-request tails keep normal
    # dispatch/combine arithmetic; only their capture coverage changes.
    layer_id = module.layer_id
    if 0 <= layer_id < 3:
        # Use the same shape, padding and multi-request guards as layers 3..20.
        # Short final chunks and packed requests retain the same router and
        # collective contract; hash-routed variants remain excluded below.
        if not FIRST_LAYERS:
            return None
    elif not 3 <= layer_id < 21:
        if (
            not TAIL_MULTI
            or not 21 <= layer_id < 40
            or forward_batch is None
            or not 2 <= forward_batch.batch_size <= (32 if EXTENDED_BATCHES else 4)
            or hidden.shape != (16 * forward_batch.batch_size, H)
        ):
            return None
    if (
        forward_batch is None
        or not forward_batch.forward_mode.is_context_parallel_extend()
        or (forward_batch.batch_size != 1 and not MULTI_REQUEST)
        or p.attn_cp_size != WORLD
        or p.moe_ep_size != WORLD
        or hidden.ndim != 2
        or (padded_m := bucket_size(hidden.shape[0])) is None
        or hidden.shape[1] != H
        or hidden.dtype != torch.bfloat16
        or not hidden.is_cuda
        or not hidden.is_contiguous()
        or not _supported_device(hidden.device.index)
        or getattr(forward_batch, "hcu_moe_valid_token_mask", None) is not None
        or getattr(module, "is_nextn", False)
        or not getattr(module.gate, "is_deepseek_v4", False)
        or getattr(module, "is_hash", False)
        or (module.gate.e_score_correction_bias_vl is not None
            and batch_has_images(forward_batch))
        or get_exec().moe.enable_eplb
        or not isinstance(
            get_global_expert_distribution_recorder(), _ExpertDistributionRecorderNoop
        )
        or not getattr(module.experts, "use_hcu_w4a8_reference", False)
        or getattr(module, "_shared_expert_input_quant_args", None) is not None
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    local = prefill_graph_width(module.num_experts, hidden.device.index)
    if not local:
        return None
    if normal_graph_enabled(hidden.device.index) and (
        not normal_shape_supported(
            "gfx938", layer_id, hidden.shape[0], cp=forward_batch.attn_cp_metadata
        )
        or hidden.device.index not in _workspaces
    ):
        # Never allocate a previously rejected arena after KV sizing.
        return None
    expert = module.experts
    inspected = getattr(module, "_hcu_normal_eligibility_shapes", None)
    if inspected is None:
        inspected = module._hcu_normal_eligibility_shapes = set()
    if hidden.shape[0] not in inspected:
        inspected.add(hidden.shape[0])
        _audit(
            module.layer_id,
            hidden.shape[0],
            "eligibility",
            w13_scale_shape=list(expert.w13_weight_scale.shape),
            w2_scale_shape=list(expert.w2_weight_scale.shape),
            padded_intermediate=expert.w4a8_padded_intermediate_size,
            activation=expert.moe_runner_config.activation,
            swiglu_limit=expert.moe_runner_config.swiglu_limit,
        )
    if (
        expert.moe_runner_config.activation != "silu"
        or expert.moe_runner_config.swiglu_limit != 10.0
        or tuple(expert.w13_weight_scale.shape) != (local, 2 * I, 1)
        or tuple(expert.w2_weight_scale.shape) != (local, H, 1)
        or expert.w4a8_padded_intermediate_size != I
    ):
        return None
    inners = getattr(expert.dispatcher, "_inners", [])
    if len(inners) != 1 or not hasattr(inners[0], "_normal_dispatcher"):
        raise RuntimeError(
            "Normal MoE Graph requires TBO disabled and a normal dispatcher"
        )
    inner, normal = inners[0], inners[0]._normal_dispatcher
    if inner._get_impl() is not normal:
        return None
    if normal.router_topk != TOPK or not normal.quant_config.get(
        "hcu_w4a8_int8_dispatch", False
    ):
        return None
    count = forward_batch.moe_num_token_non_padded()
    if padded_m != hidden.shape[0] and count is None:
        # Only layouts whose real rows form a prefix have a valid scalar.
        # Do not invent a count for a gathered/irregular layout.
        return None
    if count is not None and (count.device != hidden.device or count.numel() != 1):
        raise RuntimeError("Normal MoE Graph expects a device scalar live-token count")
    key = hidden.device.index
    if key not in _workspaces:
        _workspaces[key] = _Workspace(hidden.device)
    arena = _workspaces[key]
    if arena.local_experts != local:
        return None
    if arena.active:
        raise RuntimeError("Concurrent normal MoE Graph arena use is unsupported")
    state = arena.state(padded_m, count)
    if padded_m == hidden.shape[0]:
        state.fixed.copy_(hidden)
    else:
        _copy_padded_input[(triton.cdiv(state.fixed.numel(), 4096),)](
            hidden, state.fixed, hidden.numel(), state.fixed.numel(), 4096
        )
    entries = getattr(module, "_hcu_normal_graph_entries", None)
    if entries is None:
        entries = module._hcu_normal_graph_entries = {}
        if arena.gfx938:
            _graph_owners.add(module)
    signature = "fixed"
    graph_key = (state.m, signature)
    # Only private intermediates use this pool. Each shape's inputs and returned
    # result live outside it, and the arena already enforces sequential use.
    pools = arena.shared_variant_pools
    if signature not in pools:
        pools[signature] = torch.cuda.graph_pool_handle()
    batch = SimpleNamespace(
        forward_mode=forward_batch.forward_mode,
        moe_num_token_non_padded=lambda: state.count,
        contains_image_inputs=lambda: False,
        hcu_moe_valid_token_mask=None,
    )
    with _active(module, normal, arena, state):

        def original():
            return module.forward_deepep(state.fixed, batch, input_ids_global=None)

        if MODE == "eager":
            state.result.copy_(original())
            note_fixed_work(normal._get_buffer())
            entry = entries.setdefault(
                graph_key, SimpleNamespace(checked=0, signature=signature)
            )
            return _shadow(module, normal, state, batch, entry, hidden, forward_batch)
        entry = entries.get(graph_key)
        if entry is None:
            with hcu_graph_capture_guard(p.tp_group.cpu_group) as can_capture:
                if not can_capture:
                    return None
                original()
                reference = original().clone()
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                graph = torch.cuda.CUDAGraph()
                capture_refs = [] if arena.gfx938 else None
                state._capture_refs = capture_refs
                try:
                    with torch.cuda.graph(graph, pool=pools[signature]):
                        value = original()
                        state.result.copy_(value)
                        del value
                finally:
                    state._capture_refs = None
            # Keep the returned buffer outside the pool and release temporary
            # recv metadata; later layer captures may reuse pool allocations.
            state.recv_ids = state.recv_weights = None
            graph.replay()
            try:
                torch.testing.assert_close(state.result, reference, atol=0, rtol=0)
            except AssertionError:
                # Preserve a bounded real-input reproducer before fail-fast.
                # Never relax the numerical check or let ranks choose different
                # fallback paths for a rank-synchronous MoE collective.
                if AUDIT:
                    from sglang.srt.runtime_context import get_parallel

                    directory = Path(AUDIT) / f"rank{get_parallel().tp_rank}"
                    directory.mkdir(parents=True, exist_ok=True)
                    gate = getattr(module, "gate", None)
                    weight = getattr(gate, "weight", None)
                    torch.save(
                        dict(
                            input=state.fixed.cpu(),
                            reference=reference.cpu(),
                            candidate=state.result.cpu(),
                            router_weight=(
                                weight.cpu()
                                if isinstance(weight, torch.Tensor)
                                else None
                            ),
                            count=(
                                state.count.cpu() if state.count is not None else None
                            ),
                            layer=module.layer_id,
                            signature=signature,
                        ),
                        directory
                        / f"capture_failure_layer{module.layer_id}_m{state.m}.pt",
                    )
                raise
            entry = entries[graph_key] = SimpleNamespace(
                graph=graph, checked=0, replays=1, signature=signature,
                capture_refs=capture_refs,
            )
            _audit(
                module.layer_id,
                state.m,
                "capture_" + signature,
                passed=True,
                route_signature=signature,
                fixed_capacity=state.cap,
                arena_bytes=arena.bytes,
                allocation_delta_bytes=torch.cuda.memory_allocated() - before,
                allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved(),
                pool_shared_by_shape=True,
                external_return_buffer=True,
                pool_shared_across_shapes=True,
                pool_id=list(graph.pool()),
                preserves_router_shared_expert_sbo=True,
            )
        else:
            entry.graph.replay()
            entry.replays += 1
        note_fixed_work(normal._get_buffer())
        return _shadow(module, normal, state, batch, entry, hidden, forward_batch)


def invalidate_after_profiler():
    """Opt-in recovery from gfx938 profiler/graph resource-lifetime failures.

    This deliberately recaptures graphs on the next warmup. It does not claim
    that an old graph remains replayable after profiling. Native allocations,
    tuning and the external fixed arena retain their original budget.
    """
    if not normal_graph_enabled(torch.cuda.current_device()):
        return
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPBuffer
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if any(arena.active for arena in _workspaces.values()):
        raise RuntimeError("Cannot reset active normal MoE graphs")
    torch.cuda.synchronize()
    parallel.moe_ep_group.barrier()
    for module in list(_graph_owners):
        entries = getattr(module, "_hcu_normal_graph_entries", {})
        for entry in entries.values():
            graph = getattr(entry, "graph", None)
            if graph is not None:
                graph.reset()
        entries.clear()
    for arena in _workspaces.values():
        if arena.gfx938:
            arena.shared_variant_pools.clear()
    buffer = DeepEPBuffer._state().buffer
    if buffer is not None:
        buffer._hcu_fixed_dispatch_pending = False
        buffer._hcu_fixed_dispatch_event = None
    torch.cuda.synchronize()
    parallel.moe_ep_group.barrier()
