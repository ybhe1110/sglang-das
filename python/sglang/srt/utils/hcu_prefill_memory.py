"""Opt-in HCU Prefill allocator diagnostics. One scheduler process per rank."""

import ctypes
import json
import logging
import os
from contextlib import contextmanager

import torch

logger = logging.getLogger(__name__)


def _pci_id(device):
    try:
        bus = ctypes.create_string_buffer(32)
        hip = ctypes.CDLL("libamdhip64.so")
        if hip.hipDeviceGetPCIBusId(bus, len(bus), device.index) == 0:
            return bus.value.decode()
    except (AttributeError, OSError, TypeError, ValueError):
        pass
    return "unknown"


class PrefillMemoryTrace:
    """Never synchronize ranks or disturb allocator peaks and caches."""

    def __init__(self, group, tp_rank):
        self.device = group.device
        self.identity = dict(
            pid=os.getpid(),
            tp_rank=tp_rank,
            cp_rank=group.rank_in_group,
            device=str(self.device),
            pci=_pci_id(self.device),
        )
        # An explicit trace request must also work with --log-level error.
        logger.setLevel(logging.INFO)
        self.logged_compressor = False
        self.forward_id = 0
        self._last = None

    @contextmanager
    def forward(self, forward_id, batch):
        self.forward_id = forward_id
        try:
            yield
        except Exception:
            self.record("forward_failed", error=True)
            raise
        else:
            self.record(
                "forward_end",
                batch_size=batch.batch_size,
                tokens=batch.input_ids.numel() if batch.input_ids is not None else None,
            )

    def record(self, event, *, error=False, **fields):
        log = logger.error if error else logger.info
        try:
            if not error and torch.cuda.is_current_stream_capturing():
                return
            free, total = torch.cuda.mem_get_info(self.device)
            stats = torch.cuda.memory_stats(self.device)
            reserved = stats["reserved_bytes.all.current"]
            active = stats["active_bytes.all.current"]
            retries = stats.get("num_alloc_retries", 0)
            # Catch transient peaks even if usage falls again by forward end.
            peak = stats.get("allocated_bytes.all.peak", 0)
            current = (free, reserved, active, peak, retries)
            if event == "forward_end" and self._last is not None:
                if retries == self._last[-1] and all(
                    abs(current[i] - self._last[i]) < (128 << 20) for i in range(4)
                ):
                    return
            if event == "forward_end":
                self._last = current
            fields.update(
                free=free,
                total=total,
                allocated=stats["allocated_bytes.all.current"],
                active=active,
                reserved=reserved,
                reserved_inactive=reserved - active,
                pending_free=active - stats["allocated_bytes.all.current"],
                inactive_split=stats.get("inactive_split_bytes.all.current"),
                peak_allocated=stats.get("allocated_bytes.all.peak"),
                peak_reserved=stats.get("reserved_bytes.all.peak"),
                alloc_retries=retries,
                ooms=stats.get("num_ooms", 0),
                # Device-wide residual includes driver and other processes too.
                outside_torch=total - free - reserved,
            )
        except Exception as exc:
            # The allocator may already be failing. Keep the original exception.
            fields["stats_error"] = str(exc)
        log(
            "hcu_prefill_memory %s",
            json.dumps(
                dict(self.identity, event=event, forward=self.forward_id, **fields),
                separators=(",", ":"),
                default=str,
            ),
        )


# Shared by the target and its workspaces in this scheduler process only.
trace = None
