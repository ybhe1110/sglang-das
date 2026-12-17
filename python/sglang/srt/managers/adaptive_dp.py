"""Feedback-driven DP selection. Only the DPC thread owns the pending FIFO.

The snapshot and its ticket prefix form one atomic observation. Notifications
are absolute states, so missed, repeated or reordered messages cannot double
release credit. Scheduler allocation is always authoritative.
"""

from __future__ import annotations

import logging
import time
from collections import Counter, deque
from dataclasses import dataclass

import msgspec

logger = logging.getLogger(__name__)


class Admission(msgspec.Struct, array_like=True):
    slots: int
    full: int
    metadata: int | None = None
    swa: int | None = None
    page: int = 1
    window: int = 0
    reserve: int = 0
    swa_reserve: int = 0
    clip: int = 0
    retractable: int = 0
    swa_retractable: int = 0

    def charge(self, tokens: int, output: int) -> tuple[int, int]:
        """No prefix hit assumed. Round each allocation up to whole pages."""
        page = self.page
        tail = (
            tokens - max(0, tokens - self.window) // page * page
            if self.window
            else tokens
        )
        future = min(output, self.clip)
        full = max(
            (tokens + page - 1) // page * page + self.reserve,
            tokens + future - self.retractable,
        )
        if not self.window:
            return full, full
        swa = max(
            (tail + page - 1) // page * page + self.swa_reserve,
            tail + future - self.swa_retractable,
        )
        return full, swa


class AdaptiveFeedback(msgspec.Struct, array_like=True):
    admission: Admission
    running: int
    ready: int
    prealloc: int
    transfer: int
    retracted: int
    remaining: int
    # Mean decode step and fitted per-sequence marginal cost in microseconds.
    step_us: float
    marginal_us: float
    batch_mean: float
    tokens_per_step: float


def _limit(req):
    limit = getattr(req.sampling_params, "max_new_tokens", None)
    return max(0, limit) if limit is not None else 4096


def _step_model(moments):
    if not moments:
        return 0.0, 0.0, 0.0, 1.0
    count, batch, step, batch_sq, batch_step, generated = moments
    if count <= 0 or batch <= 0 or step <= 0:
        return 0.0, 0.0, 0.0, 1.0
    variance = count * batch_sq - batch * batch
    slope = (count * batch_step - batch * step) / variance if variance > 0 else 0
    return (
        step / count,
        min(max(slope, 0), step / batch),
        batch / count,
        max(1.0, generated / batch),
    )


class AdaptiveSource:
    """Rank-local output length samples. No request bodies or IDs retained."""

    def __init__(self):
        self.history = {}
        self.last_publish = float("-inf")
        self._last_finished = set()
        self._collection_failed = False

    @staticmethod
    def _bucket(req):
        # Bound cardinality and separate long prompts and capped completions.
        return min(6, len(req.origin_input_ids) // 4096), min(
            8, _limit(req).bit_length() // 2
        )

    def observe(self, reqs, abort_type):
        """Record a terminal batch once, after result processing."""
        finished = set()
        for req in reqs:
            if not req.finished():
                continue
            finished.add(id(req))
            if id(req) in self._last_finished:
                continue
            if req.output_ids and not isinstance(req.finished_reason, abort_type):
                key = self._bucket(req)
                if key not in self.history:
                    self.history[key] = deque(maxlen=64)
                self.history[key].append(len(req.output_ids))
        changed = bool(finished - self._last_finished)
        self._last_finished = finished
        return changed

    def remaining(self, req):
        generated = len(req.output_ids)
        cap = max(0, _limit(req) - generated)
        lengths = self.history.get(self._bucket(req), ())
        survivors = [n - generated for n in lengths if n > generated]
        estimate = (
            sum(survivors) // len(survivors) if survivors else max(128, generated // 2)
        )
        return min(cap, estimate)

    def attach(self, scheduler, load):
        # Failure of a capacity probe must not suppress the causal ACK or
        # public load snapshot. A missing admission record grants no credit.
        try:
            self._collect(scheduler, load)
        except Exception:
            if not self._collection_failed:
                logger.exception("Adaptive DP feedback unavailable, retaining ACK")
            self._collection_failed = True
        else:
            self._collection_failed = False

    def _collect(self, scheduler, load):
        running = [r for r in scheduler.running_batch.reqs if not r.finished()]
        ready = scheduler.waiting_queue
        pre = scheduler.disagg_decode_prealloc_queue
        transfer = (
            scheduler.disagg_decode_transfer_queue.queue if pre is not None else ()
        )
        pending = pre.queue if pre is not None else ()
        retracted = pre.retracted_queue if pre is not None else ()
        # Finished overlap rows can stay in running_batch until the next filter.
        # Correct only the internal cut, leaving public /v1/loads unchanged.
        cut = load.dp_budget
        live = cut.total_requests - (load.num_running_reqs - len(running))
        slots = max(0, load.max_running_requests - live)
        if pre is not None:
            capacity = pre.adaptive_admission(slots)
        else:
            capacity = Admission(
                slots, max(0, load.max_total_num_tokens - cut.total_tokens)
            )
        if scheduler._engine_paused:
            capacity.slots = 0
        work = sum(self.remaining(r) for r in running)
        work += sum(self.remaining(r) for r in ready)
        work += sum(self.remaining(r.req) for r in transfer) // 2
        work += sum(self.remaining(r.req) for r in pending) // 4
        work += sum(self.remaining(r) for r in retracted)
        load.adaptive = AdaptiveFeedback(
            capacity,
            len(running),
            len(ready),
            len(pending),
            len(transfer),
            len(retracted),
            work,
            *_step_model(load.decode_moments),
        )
        cut.total_requests = live


@dataclass(slots=True)
class Pending:
    request: object
    tokens: int
    output: int
    arrived: float


class AdaptiveDispatcher:
    """Single-owner bounded late binding, woken by new traffic or feedback."""

    POLL_S = 0.002
    MAX_BUFFERED_TOKENS = 1 << 20

    def __init__(
        self, budget, reader, active, send, *, reject, wait_ms, queue_size, stale_ms
    ):
        self.budget = budget
        self.reader = reader
        self.active = active
        self.send = send
        self.reject = reject
        self.wait = wait_ms / 1000
        self.limit = queue_size
        self.stale = stale_ms / 1000
        self.queue = deque()
        self.buffered = 0
        self.cursor = 0
        self.loads = [None] * budget.dp_size
        self.next_poll = 0.0
        self._rescan = False
        self.next_log = time.monotonic() + 30
        self.stats = Counter()

    def refresh(self, now):
        if now < self.next_poll:
            return
        self.next_poll = now + self.POLL_S
        try:
            loads = self.reader.read_all()
        except OSError:
            # Admission is advisory. Let the existing queue deadline apply.
            self.stats["read_failures"] += 1
            loads = ()
        for load in loads:
            rank = load.dp_rank
            if not 0 <= rank < self.budget.dp_size or load.dp_budget is None:
                continue
            previous = self.budget.publications[rank]
            self.budget.update_budget((load,))
            if previous != self.budget.publications[rank]:
                self._rescan = True
                old = self.loads[rank]
                self.loads[rank] = load
                if (
                    old
                    and old.dp_budget.total_requests
                    and not load.dp_budget.total_requests
                ):
                    self.stats["idle_transitions"] += 1
                    self.stats["idle_feedback_us"] += max(
                        0, int((time.time() - load.timestamp) * 1e6)
                    )
        if now >= self.next_log:
            self.next_log = now + 30
            if self.stats:
                counts = self.budget.total_requests
                mean = sum(counts) / len(counts)
                cv = (
                    (sum((v - mean) ** 2 for v in counts) / len(counts)) ** 0.5 / mean
                    if mean
                    else 0.0
                )
                logger.info(
                    "Adaptive DP: %s pending=%d unconfirmed=%d load_cv=%.3f",
                    dict(self.stats),
                    len(self.queue),
                    sum(self.budget.sent_requests)
                    - sum(self.budget.confirmed_requests),
                    cv,
                )
                self.stats.clear()

    def _fits(self, rank, item, capacity):
        b = self.budget
        n = b.sent_requests[rank] - b.confirmed_requests[rank]
        if capacity.slots <= n or (
            capacity.metadata is not None and capacity.metadata <= n
        ):
            return False
        # A cumulative prefix suffices even during long feedback outages. Charge
        # at most one partial page per unconfirmed prompt, never forget a ticket.
        pending = b.sent_tokens[rank] - b.confirmed_tokens[rank]
        full, swa = capacity.charge(item.tokens, item.output)
        if full + pending + n * (capacity.page - 1 + capacity.reserve) > capacity.full:
            return False
        if capacity.swa is not None:
            reserve = capacity.swa_reserve if capacity.window else capacity.reserve
            tail = (
                min(pending, n * (capacity.window + capacity.page - 1))
                if capacity.window
                else pending
            )
            if swa + tail + n * (capacity.page - 1 + reserve) > capacity.swa:
                return False
        return True

    def _score(self, rank, item, feedback, default_step):
        b = self.budget
        count = b.total_requests[rank]
        rotation = (rank - self.cursor) % b.dp_size
        if not count:
            return (0, rotation)
        pending = b.sent_requests[rank] - b.confirmed_requests[rank]
        batch = feedback.running + feedback.ready + pending + 1
        step = feedback.step_us or default_step
        step += (batch - feedback.batch_mean) * feedback.marginal_us
        tpot = max(1.0, step) / feedback.tokens_per_step
        # Proxy for waiting on either the compute queue or the KV pipeline.
        # Batch slots run concurrently, so do not sum serial decode times.
        pd = self.loads[rank].disaggregation
        transfer_us = max(0.0, pd.kv_transfer_latency_ms * 1000) if pd else 0.0
        kv_wait = (feedback.prealloc + feedback.transfer) * max(tpot, transfer_us)
        slot_wait = (feedback.ready + feedback.retracted) * tpot
        work = feedback.remaining + pending * 128
        finish = max(kv_wait, slot_wait) + (min(item.output, 128) + work / batch) * tpot
        return (
            1 if not feedback.ready and not feedback.retracted else 2,
            finish,
            count,
            b.total_tokens[rank],
            rotation,
        )

    def choose(self, item, force):
        active = self.active()
        if not active:
            return None
        now = time.time()
        fresh = [
            i
            for i in active
            if self.loads[i] is not None
            and self.loads[i].adaptive is not None
            and 0 <= now - self.loads[i].timestamp <= self.stale
        ]
        eligible = [
            i for i in fresh if self._fits(i, item, self.loads[i].adaptive.admission)
        ]
        if eligible or force:
            self.stats["stale_or_missing"] += len(active) - len(fresh)
            if fresh:
                self.stats["max_fresh_age_us"] = max(
                    self.stats["max_fresh_age_us"],
                    int(max(now - self.loads[i].timestamp for i in fresh) * 1e6),
                )
        if eligible:
            step = (
                max((self.loads[i].adaptive.step_us for i in eligible), default=0) or 1
            )
            rank = min(
                eligible,
                key=lambda i: self._score(i, item, self.loads[i].adaptive, step),
            )
            self.stats["eligible_dispatches"] += 1
            idle = sum(self.budget.total_requests[i] == 0 for i in eligible)
            self.stats["eligible_idle_ranks"] += idle
            if idle and self.budget.total_requests[rank]:
                self.stats["avoidable_busy"] += 1
            if idle and any(self.loads[i].adaptive.ready for i in fresh):
                self.stats["idle_with_ready"] += 1
            return rank
        if not force:
            return None
        # Bounded fail-open: preserve the normal scheduler's admission/abort
        # protocol when telemetry is missing or every rank is out of credit.
        self.stats["fallback"] += 1
        b = self.budget
        return min(
            fresh or active,
            key=lambda i: (
                b.total_requests[i],
                b.total_tokens[i],
                (i - self.cursor) % b.dp_size,
            ),
        )

    def _dispatch(self, item, rank, pinned=False):
        if rank is None:
            self.stats["unavailable"] += 1
            self.reject(item.request, "No active DP worker available", 503)
            return
        b = self.budget
        req = item.request
        b.reserve(rank, item.tokens)
        try:
            req.dp_budget_ticket = b.ticket(rank)
            self.send(rank, req)
        except BaseException:
            b.undo_send(rank, item.tokens)
            req.dp_budget_ticket = None
            raise
        self.cursor = (rank + 1) % b.dp_size
        self.stats["pinned" if pinned else "selected"] += 1
        self.stats[f"rank_{rank}"] += 1

    def submit(self, req):
        now = time.monotonic()
        self.refresh(now)
        item = Pending(
            req,
            len(req.input_ids) if req.input_ids is not None else 0,
            _limit(req),
            now,
        )
        if req.routed_dp_rank is not None:
            if req.routed_dp_rank not in self.active():
                self.reject(req, f"DP rank {req.routed_dp_rank} is not active.", 503)
                return
            self._dispatch(item, req.routed_dp_rank, pinned=True)
            return
        # Keep IPC-backed features, sessions and large embeddings out of the FIFO.
        immediate = (
            not self.wait
            or item.tokens > self.MAX_BUFFERED_TOKENS
            or any(
                getattr(req, name, None) is not None
                for name in (
                    "mm_inputs",
                    "input_embeds",
                    "positional_embed_overrides",
                    "session_id",
                    "session_params",
                )
            )
        )
        self.drain()
        while self.queue and (
            len(self.queue) >= self.limit
            or self.buffered + item.tokens > self.MAX_BUFFERED_TOKENS
        ):
            self._pop(0, force=True)
        # A large head may not fit the available credit. A later short
        # request can use it without extending the head's original deadline.
        rank = self.choose(item, immediate)
        if rank is not None or immediate:
            self._dispatch(item, rank)
            return
        self.queue.append(item)
        self.buffered += item.tokens
        self.stats["queued"] += 1

    def cancel(self, abort):
        """Remove only unbound requests. Already bound work still gets the broadcast."""
        for _ in range(len(self.queue)):
            item = self.queue.popleft()
            if abort.abort_all or item.request.rid.startswith(abort.rid):
                self.buffered -= item.tokens
                self.stats["cancelled"] += 1
                self.reject(
                    item.request,
                    abort.abort_message or "Aborted before DP dispatch",
                    None,
                )
            else:
                self.queue.append(item)

    def _pop(self, index, force):
        item = self.queue[index]
        now = time.monotonic()
        force = force or now - item.arrived >= self.wait
        rank = self.choose(item, force)
        if rank is None and not force:
            return False
        self._dispatch(item, rank)
        del self.queue[index]
        self.buffered -= item.tokens
        self.stats["wait_us"] += int((now - item.arrived) * 1e6)
        return True

    def drain(self, force=False):
        self.refresh(time.monotonic())
        # Keep arrival order for equally eligible requests. Look past a blocked
        # head once per new feedback cut, preserving all original deadlines.
        index = 0
        while index < len(self.queue):
            if self._pop(index, force):
                continue
            if not self._rescan:
                break
            index += 1
        self._rescan = False
