"""Native wave-per-row SwiGLU for the HCU Prefill W4A8 experts."""

import ctypes
import functools

import torch


@functools.lru_cache
def _load_kernels(library):
    module = ctypes.CDLL(library)
    build = module.sglang_prefill_swiglu_build_table
    build.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p]
    build.restype = ctypes.c_int
    launch = module.sglang_prefill_swiglu_d2304
    launch.argtypes = [ctypes.c_void_p] * 5 + [
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    launch.restype = ctypes.c_int
    return build, launch


@functools.lru_cache(maxsize=None)
def _silu_table(library, device, limit):
    build, _ = _load_kernels(library)
    table = torch.empty(65536, device=device, dtype=torch.int16)
    stream = torch.cuda.current_stream(device)
    if status := build(table.data_ptr(), limit, stream.cuda_stream):
        raise RuntimeError(f"Failed to build Prefill SwiGLU table (HIP {status})")
    ready = stream.record_event()
    return table, stream, ready


def launch_prefill_swiglu(library, gate, valid_rows, output, scales, limit):
    """Consume the existing padded workspace and device-resident valid row count."""
    _, launch = _load_kernels(library)
    table, table_stream, ready = _silu_table(library, gate.device, limit)
    stream = torch.cuda.current_stream(gate.device)
    if stream != table_stream:
        stream.wait_event(ready)
    status = launch(
        gate.data_ptr(), valid_rows.data_ptr(), output.data_ptr(), scales.data_ptr(),
        table.data_ptr(), output.shape[0], limit, stream.cuda_stream,
    )
    if status:
        raise RuntimeError(f"Prefill SwiGLU launch failed (HIP {status})")
