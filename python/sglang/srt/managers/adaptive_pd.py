"""Paired cancellation before Decode allocates a receiver or publishes KV addresses.

Only the router's shared (room, pair key) identifies the P request. There is
no destination memory to fence or drain ACK to generate on this path.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import threading
import time
from collections import Counter, OrderedDict

logger = logging.getLogger(__name__)

CANCEL_PATH = "/cancel_unbound"
CANCEL_TAG = b"CANCEL_UNBOUND"
RECORDED = b"CANCEL_RECORDED"
CONFIRM_HEADER = "X-SGLang-Cancel-Recorded"


def valid_pair(room, key):
    return (
        type(room) is int
        and 0 <= room < 1 << 64
        and isinstance(key, str)
        and 0 < len(key) <= 128
        and key.isascii()
    )


class PendingCancellations:
    """Called under source_drain.lock. These tombstones own no DMA addresses."""

    def __init__(self, ttl, limit=16384):
        self.ttl = ttl
        self.limit = limit
        self.entries = OrderedDict()

    def add(self, room, key) -> bool:
        now = time.monotonic()
        while self.entries and next(iter(self.entries.values())) <= now:
            self.entries.popitem(last=False)
        if (room, key) in self.entries:
            return True
        if len(self.entries) >= self.limit:
            logger.warning(
                "Pre-admission cancellation cache full; using bootstrap timeout"
            )
            return False
        self.entries[room, key] = now + self.ttl
        return True

    def cancelled(self, room, key):
        return self.entries.get((room, key), 0) > time.monotonic()


class PrefillCancelSender:
    """Bound work and keep network waits and prompt payloads out of the DPC loop."""

    MAX_PENDING = 256
    MAX_PER_PEER = 128
    DEADLINE_S = 5.0

    def __init__(self, port):
        self.port = port
        self.jobs = OrderedDict()
        self.started = False
        self._ready = threading.Condition()
        self._active = set()
        self._stats = Counter()

    def _expire(self, now):
        while self.jobs and next(iter(self.jobs.values())) + self.DEADLINE_S <= now:
            self.jobs.popitem(last=False)
            self._stats["prefill_cancel_expired"] += 1
            self._stats["prefill_cancel_dropped"] += 1

    def take_stats(self):
        with self._ready:
            now = time.monotonic()
            self._expire(now)
            stats, self._stats = self._stats, Counter()
            stats["prefill_cancel_queue_depth"] = len(self.jobs)
            stats["prefill_cancel_oldest_ms"] = int(
                (now - next(iter(self.jobs.values()), now)) * 1000
            )
            stats["prefill_cancel_inflight"] = len(self._active)
            return stats

    def submit(self, req):
        room = getattr(req, "bootstrap_room", None)
        key = getattr(req, "bootstrap_pair_key", None)
        host = getattr(req, "bootstrap_host", None)
        port = getattr(req, "bootstrap_port", None) or self.port
        if (
            not isinstance(host, str)
            or not host
            or not valid_pair(room, key)
            or type(port) is not int
            or not 0 < port < 65536
        ):
            return False
        job = (host.strip("[]"), port, room, key)
        with self._ready:
            now = time.monotonic()
            self._expire(now)
            if job in self.jobs or job in self._active:
                self._stats["prefill_cancel_coalesced"] += 1
                return True
            if (
                len(self.jobs) >= self.MAX_PENDING
                or sum(other[:2] == job[:2] for other in self.jobs) >= self.MAX_PER_PEER
            ):
                self._stats["prefill_cancel_queue_full"] += 1
                return False
            if not self.started:
                for _ in range(4):
                    threading.Thread(
                        target=self._run, name="dp-prefill-cancel", daemon=True
                    ).start()
                self.started = True
            self.jobs[job] = now
            self._ready.notify()
            return True

    def _next_job(self):
        # Caller holds _ready. Keep two lanes available to other P instances.
        self._expire(time.monotonic())
        busy = Counter(job[:2] for job in self._active)
        job = next((j for j in self.jobs if busy[j[:2]] < 2), None)
        if job is None:
            return None
        self._active.add(job)
        return self.jobs.pop(job), job

    def _run(self):
        loop = asyncio.new_event_loop()
        try:
            while True:
                with self._ready:
                    while (entry := self._next_job()) is None:
                        self._ready.wait()
                start, job = entry
                try:
                    loop.run_until_complete(self._deliver(start, job))
                finally:
                    with self._ready:
                        self._active.remove(job)
                        self._ready.notify_all()
        finally:
            loop.close()

    async def _deliver(self, start, job):
        confirmed = expired = False
        remaining = start + self.DEADLINE_S - time.monotonic()
        try:
            if remaining <= 0:
                expired = True
            else:
                confirmed = await asyncio.wait_for(
                    self._notify(*job), timeout=remaining
                )
        except asyncio.TimeoutError:
            expired = True
        except Exception:
            logger.exception("Failed to notify P of an unbound cancellation")
        elapsed = int((time.monotonic() - start) * 1e6)
        with self._ready:
            if confirmed:
                self._stats["prefill_cancel_confirmed"] += 1
                self._stats["prefill_cancel_latency_us"] += elapsed
            else:
                if expired:
                    self._stats["prefill_cancel_expired"] += 1
                self._stats["prefill_cancel_dropped"] += 1

    async def _notify(self, host, port, room, key):
        from aiohttp import ClientError, ClientSession, ClientTimeout
        from yarl import URL

        url = URL.build(scheme="http", host=host, port=port, path=CANCEL_PATH)
        async with ClientSession(timeout=ClientTimeout(total=1)) as client:
            for attempt in range(3):
                if attempt:
                    await asyncio.sleep(0.05 * attempt)
                try:
                    async with client.post(
                        url, json={"room": room, "pair": key}, allow_redirects=False
                    ) as response:
                        if (
                            response.status == 202
                            and response.headers.get(CONFIRM_HEADER) == "1"
                        ):
                            return True
                        if 400 <= response.status < 500:
                            break
                except asyncio.TimeoutError:
                    with self._ready:
                        self._stats["prefill_cancel_timeout"] += 1
                except (OSError, ClientError):
                    pass
        logger.warning(
            "Unbound cancellation not accepted by P for room %s; relying on router/timeout",
            room,
        )
        return False


def reply_to_cancel(socket, handle):
    """Reply on the incoming REP channel only, never to a supplied address."""
    frames = socket.recv_multipart()
    recorded = False
    try:
        if len(frames) == 4 and frames[0] == CANCEL_TAG:
            recorded = handle(frames)
    except Exception:
        logger.exception("Could not record pre-admission cancellation")
    socket.send(RECORDED if recorded else b"NOT_RECORDED")


async def _forward(peer, room, key):
    """Use only the P registry's own worker addresses and incarnation IDs."""
    import zmq.asyncio

    ip = ipaddress.ip_address(peer.rank_ip.strip("[]"))
    target = f"[{ip}]" if ip.version == 6 else str(ip)
    sock = zmq.asyncio.Context.instance().socket(zmq.REQ)
    try:
        sock.setsockopt(zmq.IMMEDIATE, 1)
        sock.setsockopt(zmq.SNDHWM, 1)
        if ip.version == 6:
            sock.setsockopt(zmq.IPV6, 1)
        sock.connect(f"tcp://{target}:{peer.cancel_port}")
        # One REQ per attempt binds this reply to this pair and incarnation.
        await sock.send_multipart(
            [
                CANCEL_TAG,
                str(room).encode("ascii"),
                key.encode("ascii"),
                peer.control_instance_id.encode("ascii"),
            ]
        )
        return (await sock.recv()) == RECORDED
    finally:
        sock.close(linger=0)


async def cancel_unbound(server, request):
    """Relay only to compatible Mooncake senders, even before DP registration."""
    from aiohttp import web

    if request.content_length is None or request.content_length > 2048:
        return web.Response(status=400)
    try:
        data = await request.json()
        room, key = data["room"], data["pair"]
    except (ValueError, KeyError, TypeError):
        return web.Response(status=400)
    if not valid_pair(room, key):
        return web.Response(status=400)
    if not server._is_ready() or server.cancel_inflight >= 8:
        return web.Response(status=503)

    # The P rank may not have been chosen yet. A different pair in the same
    # room is protected on each worker by the source lifecycle lock.
    def registered_peers():
        return [
            p
            for dp in server.prefill_port_table.values()
            for cp in dp.values()
            for tp in cp.values()
            for p in tp.values()
        ]

    peers = registered_peers()
    if not peers or any(
        not p.control_instance_id
        or not p.supports_unbound_cancel
        or not getattr(p, "cancel_port", None)
        for p in peers
    ):
        return web.Response(status=503)
    server.cancel_inflight += 1
    try:
        results = await asyncio.gather(
            *(
                asyncio.wait_for(_forward(peer, room, key), timeout=0.6)
                for peer in peers
            ),
            return_exceptions=True,
        )
        if peers != registered_peers() or not all(result is True for result in results):
            return web.Response(status=503)
        # Every worker recorded the cancellation. Never a KV drain ACK.
        return web.Response(status=202, headers={CONFIRM_HEADER: "1"})
    finally:
        server.cancel_inflight -= 1
