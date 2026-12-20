"""SGLang CP layout selection and buffer caching for LightOp IPC."""

import ctypes
import logging
import os
import socket

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.utils import hcu_prefill_memory as memory

logger = logging.getLogger(__name__)


@triton.jit
def _stage_words(src, staging, slot_words, words: tl.constexpr, block: tl.constexpr):
    dst = tl.load(staging).to(tl.pointer_type(tl.int32)) + slot_words
    i = tl.program_id(0) * block + tl.arange(0, block)
    tl.store(dst + i, tl.load(src + i, i < words, 0), i < words)


@triton.jit
def _pull_words(peers, dst, slot_words, words: tl.constexpr, block: tl.constexpr,
                local_rank: tl.constexpr, ranks: tl.constexpr, row_words: tl.constexpr):
    # Stripe peers within each wave of CTAs so all local GPUs do not read the
    # same remote GPU at once. Preserve the rank-major destination layout.
    rank = (tl.program_id(0) + local_rank) % ranks
    src = tl.load(peers + rank).to(tl.pointer_type(tl.int32)) + slot_words
    i = tl.program_id(1) * block + tl.arange(0, block)
    if row_words:
        out_offset = (i // row_words * ranks + rank) * row_words + i % row_words
    else:
        out_offset = rank * words + i
    tl.store(dst + out_offset, tl.load(src + i, i < words, 0), i < words)


@triton.jit
def _peer_epoch(flags, local, rank: tl.constexpr, ranks: tl.constexpr):
    lanes = tl.arange(0, ranks)
    my_flags = tl.load(local).to(tl.pointer_type(tl.int32))
    epoch = tl.load(my_flags + ranks) + 1
    remote_flags = tl.load(flags + lanes).to(tl.pointer_type(tl.int32))
    tl.atomic_xchg(remote_flags + rank, epoch, sem="release", scope="sys")
    observed = tl.atomic_add(my_flags + lanes, 0, sem="acquire", scope="sys")
    while tl.min(observed, 0) < epoch:
        observed = tl.atomic_add(my_flags + lanes, 0, sem="acquire", scope="sys")
    tl.store(my_flags + ranks, epoch)


class PrefillPeerBuffer:
    """Own the local HIP allocation and opened mappings until shutdown."""

    def __init__(
        self, group, size, device, control_group=None, *,
        peer_sync=False, data_fine_grained=False, double_buffer=False,
    ):
        self.group = group
        self.control_group = control_group if control_group is not None else group
        self.rank = group.rank()
        self.size = size
        self.device = device
        self.double_buffer = double_buffer and peer_sync
        self._slot = 0
        hosts = [None] * group.size()
        dist.all_gather_object(hosts, socket.gethostname(), group=self.control_group)
        if len(set(hosts)) != 1:
            raise ValueError("Prefill HIP IPC requires a process group on one host")

        self.hip = ctypes.CDLL("libamdhip64.so")
        self.storage, self.peers = self._allocate(
            size * (2 if self.double_buffer else 1),
            fine_grained=(peer_sync or data_fine_grained),
        )
        self.local = self.peers[self.rank : self.rank + 1]
        self.fence = torch.zeros(1, dtype=torch.int32, device=device)
        self.flags = self.local_flags = None
        self.native_barrier = None
        if peer_sync:
            self.flag_storage, self.flags = self._allocate(128, fine_grained=True)
            self.local_flags = self.flags[self.rank : self.rank + 1]
            library = os.environ.get("SGLANG_HCU_PREFILL_CP_IPC_BARRIER_LIBRARY")
            if library:
                self.native_barrier = ctypes.CDLL(library).sglang_prefill_peer_epoch
                self.native_barrier.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                    ctypes.c_int, ctypes.c_void_p,
                ]
                self.native_barrier.restype = ctypes.c_int
        self.completed = torch.cuda.Event()
        self.completed.record()

    def _allocate(self, size, *, fine_grained=False):
        storage = ctypes.c_void_p()
        if fine_grained:
            # hipDeviceMallocFinegrained supports system-scope peer atomics.
            self._check(self.hip.hipExtMallocWithFlags(
                ctypes.byref(storage), ctypes.c_size_t(size), ctypes.c_uint(1)
            ))
            self._check(self.hip.hipMemset(storage, 0, ctypes.c_size_t(size)))
            self._check(self.hip.hipDeviceSynchronize())
        else:
            self._check(self.hip.hipMalloc(ctypes.byref(storage), ctypes.c_size_t(size)))
        local_handle = _HipIpcHandle()
        self._check(self.hip.hipIpcGetMemHandle(ctypes.byref(local_handle), storage))
        handles = [None] * self.group.size()
        dist.all_gather_object(handles, bytes(local_handle), group=self.control_group)
        peer_ptrs = []
        for rank, handle in enumerate(handles):
            if rank == self.rank:
                peer_ptrs.append(storage.value)
            else:
                peer = ctypes.c_void_p()
                self._check(self.hip.hipIpcOpenMemHandle(
                    ctypes.byref(peer), _HipIpcHandle.from_buffer_copy(handle), ctypes.c_uint(1)
                ))
                peer_ptrs.append(peer.value)
        return storage, torch.tensor(peer_ptrs, dtype=torch.int64, device=self.device)

    def _check(self, code):
        if code:
            raise RuntimeError(f"Prefill HIP IPC operation failed with HIP status {code}")

    def start(self):
        self.completed.wait()

    def finish(self):
        self.completed.record()

    def barrier(self):
        # Publish the copy before peer reads and prevent the next collective
        # from reusing the same staging bytes until all peer reads have finished.
        if self.flags is None:
            dist.all_reduce(self.fence, group=self.group)
        elif self.native_barrier is not None:
            self._check(self.native_barrier(
                self.flags.data_ptr(), self.flag_storage, self.rank, self.group.size(),
                torch.cuda.current_stream(self.device).cuda_stream,
            ))
        else:
            _peer_epoch[(1,)](self.flags, self.local_flags, self.rank, self.group.size(), num_warps=1)

    def gather(self, output, input, block=2048, *, row_words=0):
        words = input.numel()
        size = self.group.size()
        if (
            input.dtype != torch.int32
            or output.dtype != torch.int32
            or not 0 < words * 4 <= self.size
            or output.numel() != words * size
            or (row_words and words % row_words)
        ):
            raise ValueError("Invalid word layout for the Prefill IPC buffer")
        tiles = triton.cdiv(words, block)
        slot_words = self._slot * (self.size // 4)
        self.start()
        _stage_words[(tiles,)](input, self.local, slot_words, words, block)
        self.barrier()
        _pull_words[(size, tiles)](
            self.peers, output, slot_words, words, block, self.rank, size, row_words
        )
        if self.double_buffer:
            # Each rank finishes reading N before publishing N+1. All ranks
            # have observed that publication before N+2 can reuse N's slot.
            self._slot ^= 1
        else:
            self.barrier()
        self.finish()


class _HipIpcHandle(ctypes.Structure):
    _fields_ = [("opaque", ctypes.c_char * 64)]


_CP_BUFFERS = {}
_CP_MAX_BYTES = 4 << 20
_CP_AUX_MAX_BYTES = 8 << 20
_CP_COMPRESSOR_BUFFERS = {}
_COMPRESSOR_SHAPE = (4096, 1024)
_COMPRESSOR_SLOT_BYTES = _COMPRESSOR_SHAPE[0] * _COMPRESSOR_SHAPE[1] * 2


def _new_peer_buffer(group, device, size, peer_sync, double_buffer, name):
    from lightop.communication import IpcPeerBuffer

    trace = memory.trace
    fields = dict(
        buffer=name,
        slot_bytes=size,
        storage_bytes=size * (2 if peer_sync and double_buffer else 1),
    )
    if trace:
        trace.record("ipc_before", **fields)
    try:
        buf = IpcPeerBuffer(
            group.device_group,
            size,
            device,
            control_group=group.cpu_group,
            peer_sync=peer_sync,
            double_buffer=double_buffer,
        )
    except Exception:
        # A peer may already be exchanging handles. Never fall back locally.
        if trace:
            trace.record("ipc_failed", error=True, **fields)
        logger.exception(
            "HCU Prefill IPC initialization failed: cp_rank=%s device=%s buffer=%s bytes=%d",
            group.rank_in_group,
            device,
            name,
            fields["storage_bytes"],
        )
        raise
    if trace:
        trace.record("ipc_after", **fields)
    return buf


def _cp_buffer(group, device, peer_sync, double_buffer, max_bytes):
    key = (group, peer_sync, double_buffer, max_bytes)
    if key not in _CP_BUFFERS:
        _CP_BUFFERS[key] = _new_peer_buffer(
            group,
            device,
            max_bytes,
            peer_sync,
            double_buffer,
            "aux" if max_bytes == _CP_AUX_MAX_BYTES else "gather",
        )
    return _CP_BUFFERS[key]


def prepare_prefill_ipc(group, *, dspark, round_robin):
    """Reserve fixed CP8 buffers in identical order before profiling free memory."""
    if group.world_size != 8:
        return
    if envs.SGLANG_HCU_PREFILL_CP_IPC_GATHER.get():
        _cp_buffer(
            group,
            group.device,
            envs.SGLANG_HCU_PREFILL_CP_IPC_PEER_SYNC.get(),
            envs.SGLANG_HCU_PREFILL_CP_IPC_DOUBLE_BUFFER.get(),
            _CP_MAX_BYTES,
        )
        if (
            round_robin
            and envs.SGLANG_OPT_DSV41_CP_LOCAL_COMPRESSOR_PROJECTION.get()
            and envs.SGLANG_DSV41_PREFILL_COMPRESSOR_BF16_IPC.get()
            and group not in _CP_COMPRESSOR_BUFFERS
        ):
            _CP_COMPRESSOR_BUFFERS[group] = _new_peer_buffer(
                group, group.device, _COMPRESSOR_SLOT_BYTES, True, True, "compressor"
            )
    if dspark and envs.SGLANG_DSV41_PREFILL_DSPARK_AUX_IPC.get():
        _cp_buffer(group, group.device, True, True, _CP_AUX_MAX_BYTES)


def try_prefill_ipc_all_gather(
    group,
    output: torch.Tensor,
    input: torch.Tensor,
    *,
    interleave: bool = False,
    peer_sync: bool = False,
    double_buffer: bool = False,
    draft_aux: bool = False,
) -> bool:
    """Gather in rank-major order, or write round-robin token order directly."""
    max_bytes = _CP_AUX_MAX_BYTES if draft_aux else _CP_MAX_BYTES
    if (
        group.world_size != 8
        or not input.is_cuda
        or not input.is_contiguous()
        or not output.is_contiguous()
        or output.numel() != input.numel() * group.world_size
        or input.dtype != output.dtype
        or input.device != output.device
        or not 0 < input.numel() * input.element_size() <= max_bytes
        or input.numel() * input.element_size() % 4
        or input.data_ptr() % 4
        or output.data_ptr() % 4
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    row_words = 0
    if interleave:
        row_bytes = input.numel() // input.shape[0] * input.element_size()
        if row_bytes % 4:
            return False
        row_words = row_bytes // 4

    # The model's CP collective requires the same shape/strides on each rank.
    # Use flat byte views to make the transport independent of the payload dtype.
    _cp_buffer(group, input.device, peer_sync, double_buffer, max_bytes).all_gather(
        output.view(-1).view(torch.int32),
        input.view(-1).view(torch.int32),
        row_words=row_words,
    )
    return True


def gather_prefill_compressor_bf16_as_fp32(group, values: torch.Tensor) -> torch.Tensor:
    """Gather rounded compressor values in CP token order, promoting as written."""
    if values.dtype != torch.bfloat16 or tuple(values.shape) != _COMPRESSOR_SHAPE:
        raise ValueError("Expected a (4096, 1024) BF16 compressor projection")
    buf = _CP_COMPRESSOR_BUFFERS.get(group)
    if buf is None:
        raise RuntimeError("Prefill compressor IPC was not prepared before KV sizing")
    width = values.shape[1]
    shape = (values.shape[0] * group.world_size, width)
    trace = memory.trace
    log_output = trace is not None and not trace.logged_compressor
    if log_output:
        trace.record("compressor_before", shape=shape, output_bytes=shape[0] * width * 4)
    try:
        output = values.new_empty(shape, dtype=torch.float32)
    except Exception:
        if trace:
            trace.record("compressor_failed", error=True, shape=shape)
        raise
    if log_output:
        trace.record("compressor_after", shape=shape)
        trace.logged_compressor = True
    buf.all_gather(
        output.view(-1).view(torch.int32),
        values.view(-1).view(torch.int32),
        block=4096,
        row_words=width // 2,
        expand_bf16=True,
    )
    return output
