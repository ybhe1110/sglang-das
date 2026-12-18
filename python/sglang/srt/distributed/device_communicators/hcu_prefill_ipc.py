"""SGLang CP layout selection and buffer caching for LightOp IPC."""

import ctypes
import os
import socket

import torch
import torch.distributed as dist
import triton
import triton.language as tl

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
    key = (group, peer_sync, double_buffer, max_bytes)
    if key not in _CP_BUFFERS:
        from lightop.communication import IpcPeerBuffer

        _CP_BUFFERS[key] = IpcPeerBuffer(
            group.device_group,
            max_bytes,
            input.device,
            control_group=group.cpu_group,
            peer_sync=peer_sync,
            double_buffer=double_buffer,
        )
    _CP_BUFFERS[key].all_gather(
        output.view(-1).view(torch.int32),
        input.view(-1).view(torch.int32),
        row_words=row_words,
    )
    return True


def gather_prefill_compressor_bf16_as_fp32(group, values: torch.Tensor) -> torch.Tensor:
    """Gather rounded compressor values in CP token order, promoting as written."""
    width = values.shape[1]
    output = values.new_empty(
        (values.shape[0] * group.world_size, width), dtype=torch.float32
    )
    if group not in _CP_COMPRESSOR_BUFFERS:
        from lightop.communication import IpcPeerBuffer

        _CP_COMPRESSOR_BUFFERS[group] = IpcPeerBuffer(
            group.device_group,
            values.numel() * values.element_size(),
            values.device,
            control_group=group.cpu_group,
            peer_sync=True,
            double_buffer=True,
        )
    _CP_COMPRESSOR_BUFFERS[group].all_gather(
        output.view(-1).view(torch.int32),
        values.view(-1).view(torch.int32),
        block=4096,
        row_words=width // 2,
        expand_bf16=True,
    )
    return output
