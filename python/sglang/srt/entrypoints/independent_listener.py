"""Opt-in, per-worker TCP listeners for Uvicorn's spawn supervisor."""

import importlib
import socket
import sys

import uvicorn


def _bind_worker_socket(family, address):
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        sock.bind(address)
        return [sock]
    except BaseException:
        sock.close()
        raise


class _WorkerSockets(list):
    """Rebuild the socket list in each spawned worker, including replacements."""

    def __init__(self, reservation):
        super().__init__([reservation])

    def __reduce__(self):
        # Passing a plain socket would duplicate the parent's descriptor and
        # share the accept queue. Send only the resolved bind address instead.
        sock = self[0]
        return _bind_worker_socket, (sock.family, sock.getsockname())


def run_with_independent_listeners(app, **kwargs):
    """Keep the parent's port reserved without accepting connections on it."""
    if sys.platform != "linux" or not hasattr(socket, "SO_REUSEPORT"):
        raise RuntimeError("Independent HTTP listeners require Linux SO_REUSEPORT")
    config = uvicorn.Config(app, **kwargs)
    if config.workers < 2 or config.reload or config.uds or config.fd is not None:
        raise ValueError(
            "Independent listeners require multiple TCP workers without reload"
        )

    # Resolve at call time to keep SGLang's worker startup readiness checks.
    supervisor = importlib.import_module("uvicorn.main").Multiprocess
    # Bind normally first so an existing listener causes a startup error.
    # The parent never calls listen(), so only workers receive connections.
    with config.bind_socket() as reservation:
        reservation.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        supervisor(config, sockets=_WorkerSockets(reservation)).run()
