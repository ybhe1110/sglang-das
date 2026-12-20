"""Opt-in HCU Prefill allocator diagnostics. One scheduler process per rank."""

import ctypes
import json
import logging
import os
from contextlib import contextmanager

import torch
from sglang.srt.environ import envs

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
        self._interval = max(1, envs.SGLANG_LOG_HCU_PREFILL_MEMORY_INTERVAL.get())
        self._remaining = 0
        self._max_tokens = 0

    @contextmanager
    def forward(self, forward_id, batch):
        self.forward_id = forward_id
        try:
            yield
        except Exception:
            self.record("forward_failed", error=True)
            raise
        else:
            tokens = batch.input_ids.numel() if batch.input_ids is not None else 0
            # Rate-limit the allocator queries themselves, not just the log lines.
            if self._remaining and tokens <= self._max_tokens:
                self._remaining -= 1
                return
            if self.record("forward_end", batch_size=batch.batch_size, tokens=tokens):
                self._remaining = self._interval - 1
                self._max_tokens = max(tokens, self._max_tokens)

    def record(self, event, *, error=False, **fields):
        log = logger.error if error else logger.info
        try:
            if not error and torch.cuda.is_current_stream_capturing():
                return False
            free, total = torch.cuda.mem_get_info(self.device)
            fields.update(free=free, total=total)
        except Exception as exc:
            # A failing HIP call must not hide the caching allocator's counters.
            fields["mem_info_error"] = str(exc)
        try:
            stats = torch.cuda.memory_stats(self.device)
            reserved = stats["reserved_bytes.all.current"]
            active = stats["active_bytes.all.current"]
            allocated = stats["allocated_bytes.all.current"]
            fields.update(
                allocated=allocated,
                active=active,
                reserved=reserved,
                reserved_inactive=reserved - active,
                pending_free=active - allocated,
                inactive_split=stats.get("inactive_split_bytes.all.current"),
                peak_allocated=stats.get("allocated_bytes.all.peak"),
                peak_reserved=stats.get("reserved_bytes.all.peak"),
                alloc_retries=stats.get("num_alloc_retries", 0),
                ooms=stats.get("num_ooms", 0),
            )
            if "free" in fields:
                # Device-wide residual includes driver and other processes too.
                fields["outside_torch"] = total - free - reserved
        except Exception as exc:
            fields["stats_error"] = str(exc)

        if event == "forward_end" and "outside_torch" in fields:
            current = (free, reserved, active, fields["peak_allocated"] or 0)
            counters = (fields["alloc_retries"], fields["ooms"])
            if self._last is not None:
                previous, counts = self._last
                if (
                    fields.get("tokens", 0) <= self._max_tokens
                    and counters == counts
                    and all(abs(x - y) < (128 << 20) for x, y in zip(current, previous))
                ):
                    return True
            self._last = current, counters
        log(
            "hcu_prefill_memory %s",
            json.dumps(
                dict(self.identity, event=event, forward=self.forward_id, **fields),
                separators=(",", ":"),
                default=str,
            ),
        )
        return True


# Shared by the target and its workspaces in this scheduler process only.
trace = None
