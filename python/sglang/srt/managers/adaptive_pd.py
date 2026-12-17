"""Paired cancellation before Decode allocates a receiver or publishes KV addresses.

Only the router's shared (room, pair key) identifies the P request. There is
no destination memory to fence or drain ACK to generate on this path.
"""

from __future__ import annotations

import asyncio
import http.client
import ipaddress
import json
import logging
import queue
import threading
import time
from collections import OrderedDict

logger = logging.getLogger(__name__)

CANCEL_PATH = "/cancel_unbound"
CANCEL_TAG = b"CANCEL_UNBOUND"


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

    def add(self, room, key):
        now = time.monotonic()
        while self.entries and next(iter(self.entries.values())) <= now:
            self.entries.popitem(last=False)
        if (room, key) in self.entries:
            return
        if len(self.entries) >= self.limit:
            logger.warning(
                "Pre-admission cancellation cache full; using bootstrap timeout"
            )
            return
        self.entries[room, key] = now + self.ttl

    def cancelled(self, room, key):
        return self.entries.get((room, key), 0) > time.monotonic()


class PrefillCancelSender:
    """Bound work and keep network waits and prompt payloads out of the DPC loop."""

    def __init__(self, port):
        self.port = port
        self.jobs = queue.Queue(maxsize=256)
        self.started = False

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
        if not self.started:
            for _ in range(2):
                threading.Thread(
                    target=self._run, name="dp-prefill-cancel", daemon=True
                ).start()
            self.started = True
        try:
            self.jobs.put_nowait((host.strip("[]"), port, room, key))
        except queue.Full:
            return False
        return True

    def _run(self):
        while True:
            job = self.jobs.get()
            try:
                self._notify(*job)
            except Exception:
                logger.exception("Failed to notify P of an unbound cancellation")
            finally:
                self.jobs.task_done()

    @staticmethod
    def _notify(host, port, room, key):
        data = json.dumps({"room": room, "pair": key})
        for attempt in range(3):
            if attempt:
                time.sleep(0.05 * attempt)
            conn = http.client.HTTPConnection(host, port, timeout=1)
            try:
                conn.request(
                    "POST",
                    CANCEL_PATH,
                    body=data,
                    headers={"Content-Type": "application/json"},
                )
                status = conn.getresponse().status
                if status == 202:
                    return
                if 400 <= status < 500:
                    break
            except (OSError, http.client.HTTPException):
                pass
            finally:
                conn.close()
        logger.warning(
            "Unbound cancellation not accepted by P for room %s; relying on router/timeout",
            room,
        )


async def _forward(peer, room, key):
    """Use only the P registry's own worker addresses and incarnation IDs."""
    import zmq.asyncio

    ip = ipaddress.ip_address(peer.rank_ip.strip("[]"))
    target = f"[{ip}]" if ip.version == 6 else str(ip)
    sock = zmq.asyncio.Context.instance().socket(zmq.PUSH)
    try:
        sock.setsockopt(zmq.IMMEDIATE, 1)
        sock.setsockopt(zmq.SNDHWM, 1)
        if ip.version == 6:
            sock.setsockopt(zmq.IPV6, 1)
        sock.connect(f"tcp://{target}:{peer.rank_port}")
        await asyncio.wait_for(
            sock.send_multipart(
                [
                    CANCEL_TAG,
                    str(room).encode("ascii"),
                    key.encode("ascii"),
                    peer.control_instance_id.encode("ascii"),
                ]
            ),
            timeout=0.4,
        )
    finally:
        sock.close(linger=500)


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
    peers = [
        p
        for dp in server.prefill_port_table.values()
        for cp in dp.values()
        for tp in cp.values()
        for p in tp.values()
    ]
    if not peers or any(
        not p.control_instance_id or not p.supports_unbound_cancel for p in peers
    ):
        return web.Response(status=503)
    server.cancel_inflight += 1
    try:
        results = await asyncio.gather(
            *(_forward(peer, room, key) for peer in peers), return_exceptions=True
        )
        if any(isinstance(result, BaseException) for result in results):
            return web.Response(status=503)
        # Accepted by the transport, never a KV drain acknowledgement.
        return web.Response(status=202)
    finally:
        server.cancel_inflight -= 1
