"""Single-host HIP IPC for HCU Prefill. The coordinator owns all mappings."""

import ctypes
import logging
import socket
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.distributed as dist
from sglang.srt.environ import envs
from sglang.srt.utils import hcu_prefill_memory as memory

logger = logging.getLogger(__name__)


class _HipIpcHandle(ctypes.Structure):
    _fields_ = [("opaque", ctypes.c_char * 64)]


@dataclass(frozen=True)
class BufferSpec:
    name: str
    size: int
    peer_sync: bool = False
    double_buffer: bool = False
    fine_grained: bool = False
    barrier_library: str = ""

    @property
    def storage_bytes(self):
        return self.size * (2 if self.peer_sync and self.double_buffer else 1)


class _PeerError(RuntimeError):
    """All peers have completed the same CPU collective and can roll back."""


def _exchange(group, stage, local):
    # local() must contain no collectives. Exchange either the result or its
    # error in the SAME collective, even when HIP cannot allocate another byte.
    try:
        entry = (stage, None, local())
    except Exception as exc:
        entry = (stage, f"{type(exc).__name__}: {exc}", None)
    results = [None] * group.world_size
    dist.all_gather_object(results, entry, group=group.cpu_group)
    errors = [
        f"rank={rank} {step}: {error or 'unexpected phase'}"
        for rank, (step, error, _) in enumerate(results)
        if error or step != stage
    ]
    if errors:
        raise _PeerError("HCU Prefill IPC failed: " + "; ".join(errors))
    return [value for _, _, value in results]


def _lightop_ops():
    from lightop import op

    return op


class PrefillPeerBuffer:
    """Allocate, export and map in separate phases before publishing any buffer."""

    def __init__(self, group, spec):
        self.group = group.device_group
        self.device = group.device
        self.rank = group.rank_in_group
        self.spec = spec
        self._owned = []
        self._mapped = []
        self._slot = 0
        self.retired = False

    @staticmethod
    def _check(code):
        if code:
            raise RuntimeError(
                f"Prefill HIP IPC operation failed with HIP status {code}"
            )

    def _allocate(self, size, fine_grained):
        storage = ctypes.c_void_p()
        nbytes = ctypes.c_size_t(size)
        if fine_grained:
            self._check(
                self.hip.hipExtMallocWithFlags(
                    ctypes.byref(storage), nbytes, ctypes.c_uint(1)
                )
            )
        else:
            self._check(self.hip.hipMalloc(ctypes.byref(storage), nbytes))
        self._owned.append(storage)
        if fine_grained:
            self._check(self.hip.hipMemset(storage, 0, nbytes))
            self._check(self.hip.hipDeviceSynchronize())
        handle = _HipIpcHandle()
        self._check(self.hip.hipIpcGetMemHandle(ctypes.byref(handle), storage))
        return storage, bytes(handle)

    def export(self):
        self.hip = ctypes.CDLL("libamdhip64.so")
        spec = self.spec
        self.storage, data = self._allocate(
            spec.storage_bytes, spec.peer_sync or spec.fine_grained
        )
        flags = None
        if spec.peer_sync:
            self.flag_storage, flags = self._allocate(128, True)
        return data, flags

    def _map(self, storage, handles):
        pointers = []
        for rank, handle in enumerate(handles):
            if rank == self.rank:
                pointers.append(storage.value)
            else:
                peer = ctypes.c_void_p()
                self._check(
                    self.hip.hipIpcOpenMemHandle(
                        ctypes.byref(peer),
                        _HipIpcHandle.from_buffer_copy(handle),
                        ctypes.c_uint(1),
                    )
                )
                self._mapped.append(peer)
                pointers.append(peer.value)
        return torch.tensor(pointers, dtype=torch.int64, device=self.device)

    def connect(self, handles):
        # Import native ops during the collective setup. Import or ABI errors
        # must be visible to peers before any rank enters a device barrier.
        if self.spec.name != "moe_groupwise":
            op = _lightop_ops()
            if self.spec.name == "moe_per_token":
                self.combine_send = op.moe_int8_combine_send
                self.combine_receive = op.moe_int8_combine_receive
            else:
                self.stage = op.ipc_all_gather_stage
                self.pull = op.ipc_all_gather_pull
            if self.spec.peer_sync:
                self.ipc_barrier = op.ipc_barrier
        data, flags = zip(*handles)
        self.peers = self._map(self.storage, data)
        self.local = self.peers[self.rank : self.rank + 1]
        self.fence = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.flags = self.native_barrier = None
        if self.spec.peer_sync:
            self.flags = self._map(self.flag_storage, flags)
            if self.spec.barrier_library:
                self.native_barrier = ctypes.CDLL(
                    self.spec.barrier_library
                ).sglang_prefill_peer_epoch
                self.native_barrier.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                self.native_barrier.restype = ctypes.c_int
        self.completed = torch.cuda.Event()
        self.completed.record()

    def unmap(self):
        while self._mapped:
            self._check(self.hip.hipIpcCloseMemHandle(self._mapped[-1]))
            self._mapped.pop()

    def free(self):
        while self._owned:
            self._check(self.hip.hipFree(self._owned[-1]))
            self._owned.pop()

    def start(self):
        if self.retired:
            raise RuntimeError("Prefill IPC buffer has been retired")
        self.completed.wait()

    def finish(self):
        self.completed.record()

    def barrier(self):
        if self.flags is None:
            dist.all_reduce(self.fence, group=self.group)
        elif self.native_barrier is not None:
            self._check(
                self.native_barrier(
                    self.flags.data_ptr(),
                    self.flag_storage,
                    self.rank,
                    self.group.size(),
                    torch.cuda.current_stream(self.device).cuda_stream,
                )
            )
        else:
            self.ipc_barrier(self.flags, self.flag_storage.value, self.rank)

    def all_gather(self, output, input, block=2048, *, row_words=0, expand_bf16=False):
        # Use LightOp's same kernels and word offsets, without invoking its
        # constructor (it exchanges handles before reporting local failures).
        words = input.numel()
        if (
            input.dtype != torch.int32
            or output.dtype != torch.int32
            or input.device != self.device
            or output.device != self.device
            or not input.is_contiguous()
            or not output.is_contiguous()
            or not 0 < words * 4 <= self.spec.size
            or output.numel() != words * self.group.size() * (2 if expand_bf16 else 1)
            or (row_words and words % row_words)
            or (expand_bf16 and not row_words)
        ):
            raise ValueError("Invalid word layout for the Prefill IPC buffer")
        offset = self._slot * (self.spec.size // 4)
        self.start()
        self.stage(input, self.storage.value, offset, block)
        self.barrier()
        self.pull(
            self.peers, output, offset, words, block, self.rank, row_words, expand_bf16
        )
        if self.spec.double_buffer and self.spec.peer_sync:
            self._slot ^= 1
        else:
            self.barrier()
        self.finish()


def _release(group, buffers):
    # An exporter may release a HIP pointer only after every importer has
    # closed it. Never run these collectives on the local-only abort path.
    def unmap():
        for buf in buffers:
            buf.unmap()

    def free():
        for buf in buffers:
            buf.free()

    _exchange(group, "unmap", unmap)
    _exchange(group, "free", free)


def require_active_ipc(group):
    if getattr(group, "hcu_prefill_ipc_retiring", False):
        raise RuntimeError("Prefill IPC teardown incomplete, retry cleanup first")


def destroy_prefill_ipc(group):
    buffers = group.hcu_prefill_ipc
    if not buffers:
        return
    # Withdraw every lookup before even the first destructive collective.
    # On failure retain the ownership lists for a coordinated retry. A peer
    # may already have closed any subset of the mappings.
    group.hcu_prefill_ipc_retiring = True
    group.hcu_prefill_moe_transports.clear()
    for buf in buffers.values():
        buf.retired = True
    _exchange(group, "drain", lambda: torch.cuda.synchronize(group.device))
    _release(group, buffers.values())
    buffers.clear()
    group.hcu_prefill_ipc_retiring = False


def prepare_buffers(group, specs):
    """Collectively prepare missing buffers and commit the plan as a unit."""
    require_active_ipc(group)
    pending = tuple(s for s in dict.fromkeys(specs) if s not in group.hcu_prefill_ipc)
    plans = _exchange(group, "plan", lambda: (socket.gethostname(), pending))
    if any(plan != plans[0] for plan in plans):
        raise _PeerError("HCU Prefill IPC requires one host and matching buffer plans")
    created = {}
    for spec in pending:
        trace = memory.trace
        fields = dict(
            buffer=spec.name, slot_bytes=spec.size, storage_bytes=spec.storage_bytes
        )
        if trace:
            trace.record("ipc_before", **fields)
        buf = created[spec] = PrefillPeerBuffer(group, spec)
        try:
            handles = _exchange(group, f"{spec.name}.export", buf.export)
            _exchange(group, f"{spec.name}.connect", lambda: buf.connect(handles))
        except _PeerError:
            if trace:
                trace.record("ipc_failed", error=True, **fields)
            logger.exception(
                "Prefill IPC failed: rank=%s device=%s buffer=%s bytes=%d",
                group.rank_in_group,
                group.device,
                spec.name,
                spec.storage_bytes,
            )
            # None of these buffers has been used by a kernel yet.
            _release(group, created.values())
            raise
        if trace:
            trace.record("ipc_after", **fields)
    group.hcu_prefill_ipc.update(created)


_CP_MAX_BYTES = 4 << 20
_CP_AUX_MAX_BYTES = 8 << 20
_COMPRESSOR_SHAPE = (4096, 1024)
_COMPRESSOR = BufferSpec("compressor", 4096 * 1024 * 2, True, True)
_AUX = BufferSpec("aux", _CP_AUX_MAX_BYTES, True, True)


@lru_cache(maxsize=4)
def _gather_spec(peer_sync: bool, double_buffer: bool) -> BufferSpec:
    # The four immutable CP layouts hold no group or device pointers.
    return BufferSpec("gather", _CP_MAX_BYTES, peer_sync, double_buffer)


def prepare_prefill_ipc(group, *, dspark, round_robin, server_args):
    """Reserve CP8 buffers before profiling free memory for KV."""
    if group.world_size != 8:
        return
    specs = []
    if envs.SGLANG_HCU_PREFILL_CP_IPC_GATHER.get():
        specs.append(
            _gather_spec(
                envs.SGLANG_HCU_PREFILL_CP_IPC_PEER_SYNC.get(),
                envs.SGLANG_HCU_PREFILL_CP_IPC_DOUBLE_BUFFER.get(),
            )
        )
        # A fixed 16K deployment cannot use a full 4096-row CP8 shard.
        # Keep the reservation for dynamic, disabled or unknown chunk limits.
        full = _COMPRESSOR_SHAPE[0] * group.world_size
        limits = (server_args.chunked_prefill_size, server_args.max_prefill_tokens)
        if (
            round_robin
            and envs.SGLANG_OPT_DSV41_CP_LOCAL_COMPRESSOR_PROJECTION.get()
            and envs.SGLANG_DSV41_PREFILL_COMPRESSOR_BF16_IPC.get()
            and (
                server_args.enable_dynamic_chunking
                or not all(limit and 0 < limit < full for limit in limits)
            )
        ):
            specs.append(_COMPRESSOR)
    if dspark and envs.SGLANG_DSV41_PREFILL_DSPARK_AUX_IPC.get():
        specs.append(_AUX)
    prepare_buffers(group, specs)
    group.hcu_prefill_cp_prepared = True


def has_prefill_compressor_buffer(group):
    require_active_ipc(group)
    return _COMPRESSOR in group.hcu_prefill_ipc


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
    require_active_ipc(group)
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
    spec = _AUX if draft_aux else _gather_spec(peer_sync, double_buffer)
    if spec not in group.hcu_prefill_ipc:
        if getattr(group, "hcu_prefill_cp_prepared", False):
            # The caller already supports a regular collective for this layout.
            return False
        # Other models may use this collective without DSV4.1 startup preparation.
        prepare_buffers(group, [spec])
    group.hcu_prefill_ipc[spec].all_gather(
        output.view(-1).view(torch.int32),
        input.view(-1).view(torch.int32),
        row_words=row_words,
    )
    return True


def gather_prefill_compressor_bf16_as_fp32(group, values: torch.Tensor) -> torch.Tensor:
    """Gather rounded compressor values in CP token order, promoting as written."""
    if values.dtype != torch.bfloat16 or tuple(values.shape) != _COMPRESSOR_SHAPE:
        raise ValueError("Expected a (4096, 1024) BF16 compressor projection")
    require_active_ipc(group)
    buf = group.hcu_prefill_ipc.get(_COMPRESSOR)
    if buf is None:
        raise RuntimeError("Prefill compressor IPC was not prepared before KV sizing")
    width = values.shape[1]
    shape = (values.shape[0] * group.world_size, width)
    trace = memory.trace
    log_output = trace is not None and not trace.logged_compressor
    if log_output:
        trace.record(
            "compressor_before", shape=shape, output_bytes=shape[0] * width * 4
        )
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
