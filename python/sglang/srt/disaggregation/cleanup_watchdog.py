"""Fail-stop deadline for abort cleanup with unknown resource side effects.

This owns no allocator or tree operations. Keep the request reachable and never
turn an unknown operation into a retry or successful retirement.
"""

from __future__ import annotations

import math
import time
from typing import NamedTuple


class PrefillCleanupTimeoutError(RuntimeError):
    """A prefill replica must exit rather than reuse ambiguous resources."""


class UnknownCleanup(NamedTuple):
    request: object
    started_at: float
    steps: tuple[str, ...]
    error: str


class CleanupWatchdog:
    def __init__(self, timeout_s: float, *, clock=time.monotonic):
        timeout_s = float(timeout_s)
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("prefill abort unknown timeout must be finite and > 0")
        self.timeout_s = timeout_s
        self.clock = clock
        self.records: dict[int, UnknownCleanup] = {}
        self.blocked = False
        self.expired = False

    def contains(self, req) -> bool:
        return id(req) in self.records

    def record(self, req, error: Exception) -> None:
        if self.contains(req):
            return
        steps = tuple(
            name
            for name, (state, _) in getattr(
                req, "external_kv_cleanup_steps", {}
            ).items()
            if state == "unknown"
        )
        if not steps:
            return  # RetryableCleanupError and failures outside a cleanup step.
        self.records[id(req)] = UnknownCleanup(
            req, self.clock(), steps, type(error).__name__
        )
        self.blocked = True

    def local_status(self) -> list[int]:
        now = self.clock()
        expired = any(
            now - record.started_at >= self.timeout_s
            for record in self.records.values()
        )
        return [int(self.blocked), int(self.expired or expired)]

    def observe(self, status) -> None:
        # Sticky across empty queues, response delivery, and subsequent polls.
        self.blocked |= bool(status[0]) or bool(status[1])
        self.expired |= bool(status[1])

    def raise_if_expired(self) -> None:
        if not self.expired:
            return
        details = "; ".join(
            f"rid={record.request.rid} steps={','.join(record.steps)} "
            f"first_error={record.error} age={self.clock() - record.started_at:.3f}s"
            for record in self.records.values()
        )
        raise PrefillCleanupTimeoutError(
            "Unknown prefill cleanup exceeded its deadline; admission remains "
            "frozen, terminating the P replica. "
            + (details or "A peer rank reported an expired cleanup.")
        )
