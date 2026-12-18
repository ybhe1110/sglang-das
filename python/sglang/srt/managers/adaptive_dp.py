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
import zmq

from sglang.srt.managers.adaptive_pd import valid_pair

logger = logging.getLogger(__name__)


class SharedPages(msgspec.Struct, array_like=True):
    """Price extensions from the common gap only after per-pool holes."""

    gap: int
    full_bytes: int
    swa_bytes: int
    full_holes: int
    swa_holes: int
    full_reserved: int = 0
    swa_reserved: int = 0

    def fits(self, full, swa, page):
        full_pages = (full + self.full_reserved + page - 1) // page
        swa_pages = (swa + self.swa_reserved + page - 1) // page
        return (
            max(0, full_pages - self.full_holes) * self.full_bytes
            + max(0, swa_pages - self.swa_holes) * self.swa_bytes
        ) <= self.gap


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
    shared: SharedPages | None = None
    queued_growth: int = 0
    queued_swa_growth: int = 0
    protected_prefix: int = 0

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
    fully_idle: bool = True
    deferred: int = 0
    quarantine: int = 0
    offloading: int = 0
    paused: bool = False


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
        deferred = quarantine = offloading = 0
        if pre is not None:
            queue = scheduler.disagg_decode_transfer_queue
            deferred = len(queue._deferred_releases)
            quarantine = len(queue._deferred_release_quarantine)
            offload = scheduler.decode_offload_manager
            if offload is not None:
                offloading = len(offload.ongoing_offload)
        if scheduler._engine_paused or retracted or quarantine:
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
            fully_idle=not live
            and not (deferred or quarantine or offloading or scheduler._engine_paused)
            and scheduler.is_fully_idle(),
            deferred=deferred,
            quarantine=quarantine,
            offloading=offloading,
            paused=scheduler._engine_paused,
        )
        cut.total_requests = live


@dataclass(slots=True)
class Pending:
    request: object
    tokens: int
    output: int
    arrived: float


@dataclass(slots=True)
class Reservation:
    sequence: int
    cumulative: int
    tokens: int
    output: int


class RankLedger:
    """Keep only unconfirmed ticket costs, never prompt payloads.

    Allocation costs add up. Growth headroom is the largest single-request
    extra, matching the decode allocator's retractable-token model.
    """

    def __init__(self):
        self.entries = deque()
        self.capacity = None
        self.full = self.swa = self.growth = self.swa_growth = self.work = 0

    def _cost(self, item):
        cap = self.capacity
        base, tail = cap.charge(item.tokens, 0)
        full, swa = cap.charge(item.tokens, item.output)
        return base, tail, full - base, swa - tail

    def fits(self, item):
        cap = self.capacity
        n = len(self.entries)
        if cap.slots <= n or (cap.metadata is not None and cap.metadata <= n):
            return False
        base, tail, growth, swa_growth = self._cost(item)
        full = self.full + base + max(cap.queued_growth, self.growth, growth)
        swa = self.swa + tail + max(cap.queued_swa_growth, self.swa_growth, swa_growth)
        return (
            full <= cap.full
            and (cap.swa is None or swa <= cap.swa)
            and (cap.shared is None or cap.shared.fits(full, swa, cap.page))
        )

    def can_probe_prefix(self, item):
        """Bound speculative reuse to one fresh request. Never discount SWA."""
        cap = self.capacity
        if (
            self.entries
            or cap is None
            or cap.protected_prefix <= 0
            or cap.slots <= 0
            or (cap.metadata is not None and cap.metadata <= 0)
        ):
            return False
        # Keep the final page for the uncached suffix. Scheduler still has
        # to match, lock and check the actual shared pool before allocation.
        prefix = min(cap.protected_prefix, item.tokens - 1) // cap.page * cap.page
        if prefix <= 0:
            return False
        full, _ = cap.charge(item.tokens - prefix, item.output)
        _, swa = cap.charge(item.tokens, item.output)
        return (
            full <= cap.full
            and (cap.swa is None or swa <= cap.swa)
            and (cap.shared is None or cap.shared.fits(full, swa, cap.page))
        )

    def _charge(self, item):
        self.work += min(item.output, 128)
        if self.capacity is not None:
            base, tail, growth, swa_growth = self._cost(item)
            self.full += base
            self.swa += tail
            self.growth = max(self.growth, growth)
            self.swa_growth = max(self.swa_growth, swa_growth)

    def append(self, ticket, item):
        entry = Reservation(ticket[2], ticket[3], item.tokens, item.output)
        self.entries.append(entry)
        self._charge(entry)

    def confirm(self, ack, capacity):
        # A flight sent on unknown capacity is priced on the first real cut.
        if self.entries and self.entries[0].sequence <= ack:
            while self.entries and self.entries[0].sequence <= ack:
                self.entries.popleft()
        elif self.capacity == capacity:
            return
        self.capacity = capacity
        self.full = self.swa = self.growth = self.swa_growth = self.work = 0
        for entry in self.entries:
            self._charge(entry)


@dataclass(slots=True)
class UncertainSend:
    """Only identity and cancellation metadata, never the prompt or payload."""

    ticket: tuple
    previous_tokens: int
    started: float
    rid: str
    bootstrap_host: str | None
    bootstrap_port: int | None
    bootstrap_room: int | None
    bootstrap_pair_key: str | None
    retry_at: float = 0.0
    attempts: int = 0


class DispatchNotSent(Exception):
    """Serialization failed or the transport explicitly declined the message."""


class AdaptiveDispatcher:
    """Single-owner bounded late binding, woken by new traffic or feedback."""

    POLL_S = 0.002
    MAX_BUFFERED_TOKENS = 1 << 20
    MAX_UNCONFIRMED = 4096

    def __init__(
        self,
        budget,
        reader,
        active,
        send,
        *,
        reject,
        wait_ms,
        queue_size,
        stale_ms,
        pd_mode=False,
        paired_cancel=False,
        cancel_stats=None,
        reconcile=None,
        cancel_missing=None,
    ):
        self.budget = budget
        self.reader = reader
        self.active = active
        self.send = send
        self.reject = reject
        self.pd_mode = pd_mode
        self.paired_cancel = paired_cancel
        self.cancel_stats = cancel_stats
        self.reconcile = reconcile
        self.cancel_missing = cancel_missing
        self.uncertain = {}
        self.isolated_since = {}
        self.wait = wait_ms / 1000
        self.limit = queue_size
        self.stale = stale_ms / 1000
        self.queue = deque()
        self.buffered = 0
        self.cursor = 0
        self.loads = [None] * budget.dp_size
        self.ledgers = [RankLedger() for _ in self.loads]
        self.received = [0.0] * budget.dp_size
        self.seen_fresh = set()
        self.isolated = set()
        self.next_poll = 0.0
        self._rescan = False
        self.next_log = time.monotonic() + 30
        self.stats = Counter()

    def _retry_reconciliation(self, now):
        if self.reconcile is None:
            return
        for rank, pending in self.uncertain.items():
            if now < pending.retry_at or pending.attempts >= 8:
                continue
            pending.retry_at = now + min(2.0, 0.05 * 2**pending.attempts)
            pending.attempts += 1
            try:
                self.reconcile(rank, pending)
            except (zmq.ZMQError, OSError) as exc:
                if getattr(exc, "errno", None) in (zmq.ETERM, zmq.ENOTSOCK):
                    raise
                self.stats["reconcile_send_errors"] += 1
            if pending.attempts == 8:
                logger.warning(
                    "Final DP reconciliation attempt for rank %d; keep isolated without confirmation",
                    rank,
                )

    def _finish_reconciliation(self, rank, cut):
        pending = self.uncertain.get(rank)
        if pending is None or cut.epoch != self.budget.epoch:
            return
        sequence = pending.ticket[2]
        if cut.confirmed_requests != sequence or cut.reconciled_sequence != sequence:
            return
        if cut.reconciled_received:
            self.stats["reconciled_bound"] += 1
        else:
            self.stats["reconciled_missing"] += 1
            if self.cancel_missing is not None:
                self.cancel_missing(pending)
        self.stats["reconciliation_max_ms"] = max(
            self.stats["reconciliation_max_ms"],
            int((time.monotonic() - pending.started) * 1000),
        )
        del self.uncertain[rank]
        self.isolated.remove(rank)
        self.isolated_since.pop(rank, None)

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
            cut = load.dp_budget
            if (
                rank in self.isolated and rank not in self.uncertain
            ) or cut.epoch not in (None, self.budget.epoch):
                continue
            previous = self.budget.publications[rank]
            ledger = self.ledgers[rank]
            try:
                advance = cut.confirmed_requests - self.budget.confirmed_requests[rank]
                if (
                    cut.publication > previous
                    and advance > 0
                    and (
                        advance > len(ledger.entries)
                        or ledger.entries[advance - 1].cumulative
                        != cut.confirmed_tokens
                    )
                ):
                    raise ValueError(
                        "Ticket prefix and cumulative input tokens disagree"
                    )
                self.budget.update_budget((load,))
            except ValueError as error:
                # An epoch reset cannot establish the fate of outstanding sends.
                # Never replay or rewind. A coordinated restart recovers this rank.
                self.isolated.add(rank)
                self.isolated_since.setdefault(rank, now)
                self.uncertain.pop(rank, None)
                self._rescan = True
                logger.error(
                    "Isolating adaptive DP rank %d until group restart: %s", rank, error
                )
                continue
            if previous != self.budget.publications[rank]:
                # An ACK hands ownership to the scheduler. Only capacity from
                # this same publication can replace the retired reservations.
                if load.adaptive is None:
                    self.stats["capacity_probe_failures"] += 1
                ledger.confirm(
                    cut.confirmed_requests,
                    load.adaptive.admission if load.adaptive else None,
                )
                self._finish_reconciliation(rank, cut)
                self.received[rank] = now
                self._rescan = True
                old = self.loads[rank]
                self.loads[rank] = load
                if self._fresh(rank, time.time(), now):
                    self.seen_fresh.add(rank)
                if (
                    old
                    and old.adaptive
                    and not old.adaptive.fully_idle
                    and self._idle(rank)
                ):
                    self.stats["idle_transitions"] += 1
                    self.stats["idle_feedback_us"] += max(
                        0, int((time.time() - load.timestamp) * 1e6)
                    )
        if self.uncertain:
            self._retry_reconciliation(now)
        if now >= self.next_log:
            self.next_log = now + 30
            if self.cancel_stats is not None:
                self.stats.update(self.cancel_stats())
            if (
                self.stats
                or self.isolated
                or any(ledger.entries for ledger in self.ledgers)
            ):
                counts = self.budget.total_requests
                self.stats.setdefault("avoidable_busy", 0)
                active = self.active()
                wall = time.time()
                fresh = sum(self._fresh(i, wall, now) for i in active)
                self.stats["fresh_rank_count"] = fresh
                self.stats["stale_rank_count"] = len(active) - fresh
                self.stats["fresh_rank_ratio"] = fresh / len(active) if active else 0.0
                for rank, started in self.isolated_since.items():
                    self.stats[f"isolated_rank_{rank}_ms"] = int((now - started) * 1000)
                for rank, send in self.uncertain.items():
                    self.stats[f"uncertain_ticket_rank_{rank}_ms"] = int(
                        (now - send.started) * 1000
                    )
                mean = sum(counts) / len(counts)
                cv = (
                    (sum((v - mean) ** 2 for v in counts) / len(counts)) ** 0.5 / mean
                    if mean
                    else 0.0
                )
                logger.info(
                    "Adaptive DP: %s pending=%d unconfirmed=%d load_cv=%.3f "
                    "unconfirmed_per_rank=%s deferred_per_rank=%s quarantine_per_rank=%s isolated=%s",
                    dict(self.stats),
                    len(self.queue),
                    sum(self.budget.sent_requests)
                    - sum(self.budget.confirmed_requests),
                    cv,
                    [len(ledger.entries) for ledger in self.ledgers],
                    [
                        s.adaptive.deferred if s and s.adaptive else None
                        for s in self.loads
                    ],
                    [
                        s.adaptive.quarantine if s and s.adaptive else None
                        for s in self.loads
                    ],
                    sorted(self.isolated),
                )
                self.stats.clear()

    def _idle(self, rank):
        load = self.loads[rank]
        f = load.adaptive if load else None
        return bool(
            f
            and f.fully_idle
            and not self.budget.total_requests[rank]
            and not (
                f.paused or f.retracted or f.deferred or f.quarantine or f.offloading
            )
        )

    def _stalled(self, rank, mono):
        return self.loads[rank] is None or mono - self.received[rank] > self.stale

    def _fresh(self, rank, now, mono):
        load = self.loads[rank]
        return (
            not self._stalled(rank, mono)
            and load.adaptive is not None
            and 0 <= now - load.timestamp <= self.stale
            and rank not in self.isolated
        )

    def _blocked(self, rank, item, fresh):
        load = self.loads[rank]
        f = load.adaptive if load else None
        ledger = self.ledgers[rank]
        return (
            rank in self.isolated
            # Never turn a failed capacity probe into startup credit.
            or (load is not None and f is None)
            # At most one unconfirmed probe per silent worker, including pins.
            or (not fresh and bool(ledger.entries))
            or len(ledger.entries) >= self.MAX_UNCONFIRMED
            or (f is not None and (f.paused or f.retracted or f.quarantine))
            or (
                ledger.capacity is not None
                and not ledger.fits(item)
                and not (fresh and not f.prealloc and ledger.can_probe_prefix(item))
            )
        )

    def _score(self, rank, item, default_step):
        b = self.budget
        f = self.loads[rank].adaptive
        rotation = (rank - self.cursor) % b.dp_size
        if self._idle(rank):
            return (0, rotation)
        ledger = self.ledgers[rank]
        batch = f.running + f.ready + len(ledger.entries) + 1
        step = f.step_us or default_step
        step += (batch - f.batch_mean) * f.marginal_us
        tpot = max(1.0, step) / f.tokens_per_step
        pd = self.loads[rank].disaggregation
        transfer_us = max(0.0, pd.kv_transfer_latency_ms * 1000) if pd else 0.0
        kv_wait = (f.prealloc + f.transfer) * max(tpot, transfer_us)
        slot_wait = f.ready * tpot
        # Only confirmed batch members amortize the measured work. An extra
        # pending send cannot lower this rank's predicted completion time.
        work = (f.remaining + ledger.work) / max(1, f.running + f.ready)
        finish = max(kv_wait, slot_wait) + (min(item.output, 128) + work) * tpot
        # A draining rank pays one slot of penalty. An absolute preference
        # for non-draining ranks would funnel a burst into the last one.
        draining = bool(f.deferred or f.offloading)
        return (
            1,
            b.total_requests[rank] + int(draining),
            draining,
            bool(f.ready),
            finish,
            b.total_tokens[rank],
            rotation,
        )

    def choose(self, item, force):
        active = self.active()
        now, mono = time.time(), time.monotonic()
        eligible, unknown, probes = [], [], []
        b = self.budget

        # Keep the last confirmed load even after local publications stop.
        # Clock-skewed but advancing sources can still acknowledge probes.
        silent, lost = [], []
        fresh = 0
        for rank in active:
            load = self.loads[rank]
            valid = self._fresh(rank, now, mono)
            fresh += int(valid)
            if not valid and rank in self.seen_fresh:
                lost.append(rank)
            if self._blocked(rank, item, valid):
                continue
            if valid:
                if self.ledgers[rank].fits(item):
                    eligible.append(rank)
                else:
                    probes.append(rank)
            elif rank in self.seen_fresh or (
                load is not None and self._stalled(rank, mono)
            ):
                silent.append(rank)
            else:
                unknown.append(rank)

        # Prefer guaranteed capacity to speculative reuse.
        if not eligible:
            eligible = probes
        self.stats["fresh_rank_ratio"] = fresh / len(active) if active else 0.0
        self.stats["fresh_rank_count"] = fresh
        self.stats["stale_rank_count"] = len(active) - fresh
        self.stats["eligible_rank_count"] = len(eligible)
        # A stalled peer never displaces a fresh candidate. A worker
        # without its first publication may receive a single startup probe.
        if lost and 2 * len(lost) >= len(active):
            # Feedback loss is not a health check. Limit each survivor to
            # one additional flight and at most one above the lightest
            # missing peer. Wait for feedback rather than flooding it.
            low = min(b.total_requests[i] for i in lost)
            eligible = [
                i
                for i in eligible
                if not self.ledgers[i].entries and b.total_requests[i] <= low
            ]
            self.stats["eligible_rank_count"] = len(eligible)
            if not eligible:
                if force:
                    self.stats["coverage_reject"] += 1
                return None
        if not eligible:
            unknown.extend(silent)
        if eligible and unknown:
            low = min(b.total_requests[i] for i in unknown)
            overloaded = min(b.total_requests[i] for i in eligible) > low
            # Even one missing peer matters at concurrency == dp_size. ACK
            # moves work into the snapshot; it must not reopen the burst cap.
            if overloaded and any(b.sent_requests[i] for i in eligible):
                if not force:
                    return None
                self.stats["partial_coverage_fallback"] += 1
                eligible = []
        if not eligible and not force:
            return None

        self.stats["stale_or_missing"] += len(active) - fresh
        if eligible:
            self.stats["max_fresh_age_us"] = max(
                self.stats["max_fresh_age_us"],
                int(max(now - self.loads[i].timestamp for i in eligible) * 1e6),
            )
            step = max(self.loads[i].adaptive.step_us for i in eligible) or 1
            rank = min(eligible, key=lambda i: self._score(i, item, step))
            idle = sum(self._idle(i) for i in eligible)
            self.stats["eligible_idle_ranks"] += idle
            if idle and not self._idle(rank):
                self.stats["avoidable_busy"] += 1
            if idle and any(self.loads[i].adaptive.ready for i in eligible):
                self.stats["idle_with_ready"] += 1
            return rank
        if not unknown:
            self.stats["blocked_reject"] += 1
            return None
        return min(
            unknown,
            key=lambda i: (
                b.total_requests[i] + int(i in silent),
                b.sent_tokens[i] - b.confirmed_tokens[i],
                (i - self.cursor) % b.dp_size,
            ),
        )

    def _dispatch(self, item, rank, pinned=False):
        if rank is None:
            self.stats["unavailable"] += 1
            for i in self.active():
                ledger = self.ledgers[i]
                cap = ledger.capacity
                if (
                    cap is not None
                    and cap.protected_prefix > 0
                    and cap.slots > len(ledger.entries)
                    and (cap.metadata is None or cap.metadata > len(ledger.entries))
                    and not ledger.fits(item)
                ):
                    self.stats["kv_conservative_reject"] += 1
                    break
            self.reject(item.request, "No DP worker with admission capacity", 503)
            return
        b = self.budget
        req = item.request
        fresh = self._fresh(rank, time.time(), time.monotonic())
        b.reserve(rank, item.tokens)
        try:
            req.dp_budget_ticket = b.ticket(rank)
            self.send(rank, req)
        except DispatchNotSent:
            b.undo_send(rank, item.tokens)
            req.dp_budget_ticket = None
            self.stats["send_rejected"] += 1
            self.reject(req, "DP request could not be sent", 503)
            return
        except (zmq.ZMQError, OSError) as exc:
            if getattr(exc, "errno", None) in (zmq.ETERM, zmq.ENOTSOCK):
                raise
            # Failure after hand-off is ambiguous. Do not replay, re-use the
            # sequence number, or tell P it is safe to cancel unbound work.
            self.ledgers[rank].append(b.ticket(rank), item)
            self.isolated.add(rank)
            now = time.monotonic()
            self.isolated_since[rank] = now
            self.uncertain[rank] = UncertainSend(
                b.ticket(rank),
                b.sent_tokens[rank] - item.tokens,
                now,
                getattr(req, "rid", ""),
                getattr(req, "bootstrap_host", None),
                getattr(req, "bootstrap_port", None),
                getattr(req, "bootstrap_room", None),
                getattr(req, "bootstrap_pair_key", None),
            )
            self.stats["send_uncertain"] += 1
            logger.exception(
                "Uncertain DP send, isolating rank %d pending reconciliation", rank
            )
            self._retry_reconciliation(now)
            self.reject(req, "DP worker delivery uncertain", 503)
            return
        ledger = self.ledgers[rank]
        if fresh and not ledger.fits(item):
            self.stats["kv_prefix_probe"] += 1
        ledger.append(b.ticket(rank), item)
        if not pinned:
            if self.stats["stale_rank_count"]:
                self.stats["dispatch_with_partial_coverage"] += 1
            if self.stats["eligible_rank_count"] == 1 and fresh:
                self.stats["single_eligible_dispatch"] += 1
        if self.loads[rank] is None:
            self.stats["dispatch_without_capacity"] += 1
        if not fresh:
            self.stats[f"stale_dispatch_rank_{rank}"] += 1
            if not pinned:
                self.stats["fallback"] += 1
                if self.stats["eligible_rank_count"]:
                    self.stats["fallback_with_fresh_capacity"] += 1
        elif not pinned:
            self.stats["eligible_dispatches"] += 1
        self.cursor = (rank + 1) % b.dp_size
        self.stats["dispatch_max_min_gap"] = max(
            self.stats["dispatch_max_min_gap"],
            max(b.total_requests) - min(b.total_requests),
        )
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
            rank = req.routed_dp_rank
            if rank not in self.active() or self._blocked(
                rank, item, self._fresh(rank, time.time(), now)
            ):
                self.stats["pinned_unavailable"] += 1
                self.reject(req, f"DP rank {req.routed_dp_rank} is not available.", 503)
                return
            self._dispatch(item, req.routed_dp_rank, pinned=True)
            return
        # Keep IPC-backed features, sessions and large embeddings out of the FIFO.
        immediate = (
            not self.wait
            or (
                self.pd_mode
                and not (
                    self.paired_cancel
                    and valid_pair(
                        getattr(req, "bootstrap_room", None),
                        getattr(req, "bootstrap_pair_key", None),
                    )
                )
            )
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
        # Direct sends never consume FIFO capacity. In particular a short
        # request must not evict a long head that is still within its deadline.
        rank = self.choose(item, immediate)
        if rank is not None or immediate:
            self._dispatch(item, rank)
            return
        while self.queue and (
            len(self.queue) >= self.limit
            or self.buffered + item.tokens > self.MAX_BUFFERED_TOKENS
        ):
            self._pop(0, force=True)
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
                self.stats["pending_abort_before_bind"] += 1
                self.reject(
                    item.request,
                    abort.abort_message or "Aborted before DP dispatch",
                    None,
                )
            else:
                self.queue.append(item)

    def _pop(self, index, force, control=False):
        item = self.queue[index]
        now = time.monotonic()
        force = force or now - item.arrived >= self.wait
        rank = self.choose(item, force)
        if rank is None and not force:
            return False
        if rank is None and now - item.arrived < self.wait:
            self.stats["early_queue_reject"] += 1
            if control:
                self.stats["control_forced_reject"] += 1
        self._dispatch(item, rank)
        del self.queue[index]
        self.buffered -= item.tokens
        self.stats["wait_us"] += int((now - item.arrived) * 1e6)
        return True

    def drain(self, force=False, *, control=False):
        self.refresh(time.monotonic())
        # Keep arrival order for equally eligible requests. Look past a blocked
        # head once per new feedback cut, preserving all original deadlines.
        index = 0
        while index < len(self.queue):
            if self._pop(index, force, control):
                continue
            if not self._rescan:
                break
            index += 1
        self._rescan = False
