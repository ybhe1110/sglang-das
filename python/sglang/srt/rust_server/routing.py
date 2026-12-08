"""Direct-rank routing configuration and exclusive, early listener ownership.

This module has no accelerator imports. A listener reservation remains open until
the native runtime duplicates it; checking then closing a port is not a reservation.
"""

from __future__ import annotations

import ipaddress
import json
import socket
import uuid
from dataclasses import dataclass, field
from pathlib import Path


def address(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def split_address(value: str) -> tuple[str, int]:
    from urllib.parse import urlsplit

    parsed = urlsplit("http://" + value)
    host, port = parsed.hostname, parsed.port
    if not host or not port or parsed.path or parsed.query or parsed.fragment:
        raise ValueError("expected an explicit IP:port address")
    ipaddress.ip_address(host)
    if address(host, port) != value:
        raise ValueError("address must be canonical IP:port")
    return host, port


def read_config(path: str) -> dict:
    data = Path(path).read_bytes()
    if len(data) > 65536:
        raise ValueError("routing configuration exceeds 64 KiB")
    config = json.loads(data)
    required = {
        "schema_version",
        "group_id",
        "engine_id",
        "engine_generation",
        "advertise_host",
        "startup_address",
        "startup_token",
    }
    defaults = dict(
        sample_interval_ms=200,
        sample_ttl_ms=5000,
        max_subscribers=64,
        bind_timeout_s=30,
        startup_timeout_s=900,
    )
    if (
        not isinstance(config, dict)
        or not required <= config.keys()
        or config.keys() - required - defaults.keys()
    ):
        raise ValueError("invalid direct-rank routing configuration fields")
    if type(config["schema_version"]) is not int or config["schema_version"] != 2:
        raise ValueError("routing schema_version must be 2")
    for key in ("group_id", "engine_id", "engine_generation", "startup_token"):
        value = config[key]
        if (
            not isinstance(value, str)
            or not value
            or len(value) > 256
            or any(c.isspace() or ord(c) < 33 or ord(c) == 127 for c in value)
        ):
            raise ValueError(f"invalid {key}")
    if len(config["startup_token"]) < 32 or not config["startup_token"].isascii():
        raise ValueError("startup_token must contain at least 32 ASCII characters")
    if not isinstance(config["advertise_host"], str) or not isinstance(
        config["startup_address"], str
    ):
        raise ValueError("advertise_host and startup_address must be strings")
    host = ipaddress.ip_address(config["advertise_host"])
    if host.is_unspecified or host.is_multicast:
        raise ValueError("advertise_host must be a reachable unicast IP")
    control_host, _ = split_address(config["startup_address"])
    if (
        ipaddress.ip_address(control_host).is_unspecified
        or ipaddress.ip_address(control_host).is_multicast
    ):
        raise ValueError("startup_address must name a reachable unicast IP")
    result = defaults | config
    for key in defaults:
        if type(result[key]) is not int or result[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if (
        not 10 <= result["sample_interval_ms"]
        or not 2 * result["sample_interval_ms"] <= result["sample_ttl_ms"] <= 300000
    ):
        raise ValueError(
            "require 10 <= sample_interval_ms and 2 * interval <= TTL <= 300000"
        )
    if not result["bind_timeout_s"] <= result["startup_timeout_s"] <= 86400:
        raise ValueError("invalid startup deadlines")
    if result["max_subscribers"] > 1024:
        raise ValueError("max_subscribers exceeds 1024")
    return result


def port_plan(
    *,
    host: str,
    http_base: int,
    grpc_base: int | None,
    tp_size: int,
    pp_size: int,
    nnodes: int,
    node_rank: int,
    attn_tp_size: int,
    attn_cp_size: int,
    prefill: bool,
    bootstrap_port: int | None,
    reserved: dict[int, str] | None = None,
) -> dict[int, dict[str, int]]:
    """Return world-rank listener ports, checking the *whole* local port plan."""
    ipaddress.ip_address(host)
    nodes_per_pp = max(nnodes // pp_size, 1)
    tp_per_node = tp_size // nodes_per_pp
    if tp_per_node < 1 or tp_size % nodes_per_pp:
        raise ValueError("TP placement does not divide evenly across nodes")
    pp_per_node = max(pp_size // nnodes, 1)
    pp_start = pp_per_node * (node_rank // nodes_per_pp)
    tp_start = tp_per_node * (node_rank % nodes_per_pp)
    width = attn_tp_size * attn_cp_size
    used = dict(reserved or {})
    result = {}
    for pp in range(pp_start, pp_start + pp_per_node):
        for tp in range(tp_start, tp_start + tp_per_node):
            if pp != 0 or tp % width:
                continue
            offset = (tp % tp_per_node) // width
            ports = {"http": http_base + offset}
            if grpc_base is not None:
                ports["grpc"] = grpc_base + offset
            if (
                prefill
                and tp == 0
                and bootstrap_port
                and bootstrap_port != ports["http"]
            ):
                ports["bootstrap"] = bootstrap_port
            rank = pp * tp_size + tp
            for kind, port in ports.items():
                if type(port) is not int or not 1 <= port <= 65535:
                    raise ValueError(f"rank {rank} {kind} port {port} outside 1..65535")
                owner = f"rank {rank} {kind}"
                if port in used:
                    raise ValueError(f"port {port} collision: {used[port]} and {owner}")
                used[port] = owner
            result[rank] = ports
    return result


@dataclass
class Reservation:
    ports: dict[str, int]
    sockets: dict[str, socket.socket] = field(default_factory=dict)

    @classmethod
    def bind(cls, host: str, ports: dict[str, int]) -> Reservation:
        result = cls(ports)
        try:
            for kind, port in ports.items():
                sock = socket.socket(
                    socket.AF_INET6 if ":" in host else socket.AF_INET,
                    socket.SOCK_STREAM,
                )
                result.sockets[kind] = sock
                # No SO_REUSEPORT: one scheduler must exclusively own this address.
                if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    sock.bind((host, port))
                    sock.listen(2048)
                    sock.setblocking(False)
                except OSError as error:
                    raise OSError(
                        f"binding {kind} listener {address(host, port)} failed: {error}"
                    ) from error
            return result
        except BaseException:
            result.close()
            raise

    def close(self):
        for sock in self.sockets.values():
            sock.close()
        self.sockets.clear()

    def fds(self) -> dict[str, int]:
        return {kind: sock.fileno() for kind, sock in self.sockets.items()}


def member(config: dict, *, rank: int, role: str, ports: dict[str, int]) -> dict:
    host = config["advertise_host"]
    return dict(
        group_id=config["group_id"],
        engine_id=config["engine_id"],
        engine_generation=config["engine_generation"],
        role=role,
        global_dp_rank=rank,
        source_instance_id=str(uuid.uuid4()),
        http_address=address(host, ports["http"]),
        grpc_address=address(host, ports["grpc"]),
        bootstrap_address=address(host, ports["http"]) if role == "prefill" else None,
    )
