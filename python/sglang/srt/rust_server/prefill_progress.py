"""Rank-local work remaining for Rust /v2/loads. No device reads or collectives."""

from __future__ import annotations

import logging
import time
import weakref
from collections import OrderedDict
from functools import wraps
from typing import TYPE_CHECKING, Callable

from sglang.srt.disaggregation.optimistic_pd import real_request
from sglang.srt.disaggregation.utils import is_external_kv_load_failure
from sglang.srt.managers.utils import is_health_check_generate_req

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch

logger = logging.getLogger(__name__)

# Reserve the first three steps of each execution epoch for state changes.
_RESET, _RESUMED, _MATCH = range(3)
_U64_MAX = (1 << 64) - 1
_Update = tuple[str, int, int, int]


def _eligible(req: Req) -> bool:
    return (
        real_request(req)
        and not is_health_check_generate_req(req)
        and not req.prefill_ready_failed
        and not req.external_kv_abort_requested
        and not is_external_kv_load_failure(req)
        and type(req.rid) is str
        and type(req.retraction_count) is int
        and 0 <= req.retraction_count <= _U64_MAX
    )


def _best_effort(method):
    """Never let malformed batch metadata interrupt a TP group or KV handoff."""

    @wraps(method)
    def guarded(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception:
            self._invalid()

    return guarded


class PrefillProgress:
    """Scheduler-thread only. Never retain a request or its KV for telemetry."""

    _MAX_PENDING = 4096
    _RETRY_BATCH = 64
    _RETRY_INTERVAL = 0.05

    def __init__(self, update: Callable[[list[_Update]], None]):
        self._update = update
        self._pending: OrderedDict[str, tuple[weakref.ReferenceType[Req], _Update]] = (
            OrderedDict()
        )
        self._next_retry = 0.0
        self.publish_failures = 0
        self.dropped_updates = 0
        self.invalid_rows = 0

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def _invalid(self):
        self.invalid_rows += 1
        if self.invalid_rows == 1:
            logger.warning("Skipping invalid Rust prefill progress metadata")

    def _publish(self, rows: list[tuple[Req, _Update]]):
        if not rows:
            return
        # A newer absolute value subsumes a failed match, chunk or reset. Never
        # let a delayed callback evict a newer outstanding value for this RID.
        if self._pending:
            rows = [
                (req, u)
                for req, u in rows
                if (old := self._pending.get(u[0])) is None or old[1][1:3] < u[1:3]
            ]
            if not rows:
                return
        try:
            self._update([u for _, u in rows])
        except Exception:
            self.publish_failures += 1
            for req, update in rows:
                rid = update[0]
                try:
                    self._pending[rid] = (weakref.ref(req), update)
                except TypeError:
                    self._invalid()
                    continue
                if len(self._pending) > self._MAX_PENDING:
                    self._pending.popitem(last=False)
                    self.dropped_updates += 1
            # Log at powers of two during an extended outage.
            if self.publish_failures & (self.publish_failures - 1) == 0:
                logger.exception(
                    "Rust prefill progress failed: failures=%d pending=%d dropped=%d",
                    self.publish_failures,
                    self.pending_count,
                    self.dropped_updates,
                )
            return
        for req, (rid, epoch, step, _) in rows:
            if self._pending:
                self._pending.pop(rid, None)
            if step >= _MATCH:
                try:
                    req.rust_prefill_match_epoch = epoch
                except Exception:
                    self._invalid()

    @_best_effort
    def retire(self, rid: str):
        self._pending.pop(rid, None)

    @_best_effort
    def retire_finished(self, rids, finish_reasons):
        for rid, reason in zip(rids, finish_reasons):
            if reason is not None:
                self._pending.pop(rid, None)

    @_best_effort
    def poll(self, admitted: list[Req]) -> None:
        """Called on both P loops, including when no further chunk is launched."""
        if admitted:
            resumed = []
            for req in admitted:
                try:
                    epoch = getattr(req, "rust_prefill_parked_epoch", None)
                    if epoch is None or epoch != req.retraction_count:
                        continue
                    if _eligible(req):
                        # D registered. The checkpoint may already have been evicted.
                        resumed.append(
                            (req, (req.rid, epoch, _RESUMED, len(req.origin_input_ids)))
                        )
                    req.rust_prefill_parked_epoch = None
                except Exception:
                    self._invalid()
            self._publish(resumed)

        if not self._pending or time.monotonic() < self._next_retry:
            return
        retry = []
        for _ in range(min(len(self._pending), self._RETRY_BATCH)):
            rid, (ref, update) = self._pending.popitem(last=False)
            req = ref()
            try:
                if (
                    req is not None
                    and req.rid == rid
                    and req.retraction_count == update[1]
                    and _eligible(req)
                ):
                    retry.append((req, update))
            except Exception:
                self._invalid()
        self._publish(retry)
        # Failed rows rotate to the tail. Limit retry work even on an idle spin.
        self._next_retry = (
            time.monotonic() + self._RETRY_INTERVAL if self._pending else 0.0
        )

    @_best_effort
    def requeued(self, req: Req, *, wait_for_decode: bool = False) -> None:
        if _eligible(req):
            epoch = req.retraction_count
            # Only a completed, unsent prefill can park waiting for D. Fence its
            # old callbacks now but keep it KV-pending until actual readmission.
            req.rust_prefill_parked_epoch = epoch if wait_for_decode else None
            remaining = 0 if wait_for_decode else len(req.origin_input_ids)
            self._publish([(req, (req.rid, epoch, _RESET, remaining))])

    @_best_effort
    def begin(self, batch: ScheduleBatch) -> None:
        batch.rust_prefill_progress = None
        prefixes, lengths = batch.prefix_lens, batch.extend_lens
        if (
            not isinstance(prefixes, (list, tuple))
            or not isinstance(lengths, (list, tuple))
            or len(prefixes) != len(batch.reqs)
            or len(lengths) != len(batch.reqs)
        ):
            self._invalid()
            return
        matches, chunks = [], []
        for req, prefix, length in zip(batch.reqs, prefixes, lengths, strict=True):
            try:
                # CP uses global host lengths. Never coerce tensors or bools.
                if type(prefix) is not int or type(length) is not int:
                    self._invalid()
                    continue
                if length == 0 or not _eligible(req):
                    continue
                prompt = len(req.origin_input_ids)
                if prefix < 0 or length < 0 or prefix + length > prompt:
                    self._invalid()
                    continue
                rid, epoch = req.rid, req.retraction_count
                if getattr(req, "rust_prefill_match_epoch", None) != epoch:
                    # A failed match is retried with its original prefix. The
                    # next overlap launch may include an unfinished chunk.
                    matches.append((req, (rid, epoch, _MATCH, prompt - prefix)))
                chunks.append((req, rid, epoch, prompt - prefix - length))
            except Exception:
                self._invalid()
        batch.rust_prefill_progress = chunks
        self._publish(matches)

    @_best_effort
    def complete(self, batch: ScheduleBatch) -> None:
        chunks = batch.rust_prefill_progress
        if not chunks:
            return
        batch.rust_prefill_progress = None
        step = batch.forward_iter
        if type(step) is not int or not 0 < step <= _U64_MAX - _MATCH:
            self._invalid()
            return
        rows = []
        for chunk in chunks:
            try:
                req, rid, epoch, remaining = chunk
                if type(remaining) is not int or not 0 <= remaining <= _U64_MAX:
                    self._invalid()
                    continue
                if req.rid == rid and req.retraction_count == epoch and _eligible(req):
                    rows.append((req, (rid, epoch, step + _MATCH, remaining)))
            except Exception:
                self._invalid()
        self._publish(rows)
