"""Direct checkpoint reads for DeepSeek V4.1 resident Engram tables."""

from __future__ import annotations

import os
import stat

import torch

_READ_BYTES = 16 << 20


def _file_region(start: int, size: int) -> tuple[str, int, int, int] | None:
    """Locate an unmodified private safetensors mapping containing the full slice."""
    with open("/proc/self/smaps", encoding="utf-8", errors="surrogateescape") as maps:
        for line in maps:
            if not line.endswith(".safetensors\n"):
                continue
            span, perms, offset, device, inode, path = line[:-1].split(maxsplit=5)
            lo, hi = (int(addr, 16) for addr in span.split("-"))
            if not (lo <= start and start + size <= hi):
                continue
            if not perms.startswith("r") or not perms.endswith("p") or inode == "0":
                return None
            # A private mapping can contain edits that are absent from the file.
            # Never use another mapping's Anonymous count if this one lacks it.
            for detail in maps:
                if detail.startswith("Anonymous:"):
                    if detail.split()[1:] != ["0", "kB"]:
                        return None
                    major, minor = (int(part, 16) for part in device.split(":"))
                    return (
                        path,
                        os.makedev(major, minor),
                        int(inode),
                        int(offset, 16) + start - lo,
                    )
                if "-" in detail.split(maxsplit=1)[0]:
                    break
            return None
    return None


def read_resident_rows(dst: torch.Tensor, src: torch.Tensor) -> bool:
    """Read immutable checkpoint bytes into final rows. On False copy all rows again."""
    if (
        type(src) is not torch.Tensor
        or src.device.type != "cpu"
        or dst.device.type != "cpu"
        or src.dtype != dst.dtype
        or src.shape != dst.shape
        or not src.is_contiguous()
        or not dst.is_contiguous()
        or not src.numel()
        or src.is_neg()
        or src.is_conj()
        or dst.is_neg()
        or dst.is_conj()
    ):
        return False

    size = src.numel() * src.element_size()
    try:
        region = _file_region(src.data_ptr(), size)
        if region is None:
            return False
        path, device, inode, offset = region
        with open(path, "rb", buffering=0) as shard:
            info = os.fstat(shard.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or (info.st_dev, info.st_ino) != (device, inode)
                or offset + size > info.st_size
            ):
                return False
            shard.seek(offset)
            # A byte view works for FP8, BF16 and packed INT4 without conversion.
            data = memoryview(dst.detach().view(torch.uint8).numpy()).cast("B")
            written = 0
            while written < size:
                n = shard.readinto(data[written : written + _READ_BYTES])
                if not n:
                    return False
                written += n
            return True
    except (OSError, ValueError, RuntimeError):
        return False
