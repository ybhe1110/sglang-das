"""V4.1 Engram lookup for row-wise groups of 32, zero point 8."""
import torch
import triton
import triton.language as tl


@triton.jit
def _lookup_int4(w_ptr, s_ptr, ids_ptr, out_ptr, lo, hi):
    row = tl.program_id(0).to(tl.int64)
    idx = tl.load(ids_ptr + row).to(tl.int64)
    owned = (idx >= lo) & (idx < hi)
    local = tl.where(owned, idx - lo, 0).to(tl.int64)
    words = w_ptr.to(tl.int64).to(tl.pointer_type(tl.int32))
    scales = s_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    cols = tl.arange(0, 256)
    packed = tl.load(words + local * 32 + cols // 8, mask=owned, other=0)
    scale = tl.load(scales + local * 8 + cols // 32, mask=owned, other=0).to(tl.float32)
    value = ((packed >> (4 * (cols % 8))) & 15) - 8
    result = tl.where(owned, value.to(tl.float32) * scale, 0.0)
    tl.store(out_ptr + row * 256 + cols, result.to(tl.bfloat16))


def gather_int4(w_ptr, s_ptr, ids, out, lo, hi):
    assert ids.is_cuda and ids.is_contiguous() and ids.dtype in (torch.int32, torch.int64)
    assert out.device == ids.device and out.is_contiguous() and out.dtype == torch.bfloat16
    assert out.numel() == ids.numel() * 256
    if ids.numel():
        _lookup_int4[(ids.numel(),)](w_ptr, s_ptr, ids, out, lo, hi, num_warps=1)
    return out
