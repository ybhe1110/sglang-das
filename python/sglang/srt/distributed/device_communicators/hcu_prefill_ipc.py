"""SGLang CP layout selection and buffer caching for LightOp IPC."""

import torch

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
