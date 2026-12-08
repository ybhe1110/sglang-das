"""Bounded Engine startup rendezvous, independent of GPU process groups.

One launcher owns this small control endpoint for one Engine generation. It
never collects runtime load. Every scheduler participates, including CP/TP
followers without an HTTP listener. A failure poisons the generation.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import random
import signal
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .routing import Reservation, member, port_plan, read_config, split_address

logger = logging.getLogger(__name__)


class StartupState:
    def __init__(self, config, world_size, dp_size):
        if not 1 <= world_size <= 4096 or not 1 <= dp_size <= world_size:
            raise ValueError("invalid startup world/DP size")
        self.config, self.world_size, self.dp_size = config, world_size, dp_size
        self.lock = threading.Lock()
        self.bound, self.initialized = {}, set()
        self.failed = None
        self.started = time.monotonic()

    def update(self, body):
        with self.lock:
            if not isinstance(body, dict):
                raise ValueError("startup body must be an object")
            if body.get("engine_generation") != self.config["engine_generation"]:
                raise ValueError("startup generation mismatch")
            # A late final registration cannot resurrect an expired generation,
            # even if nobody polled while the deadline elapsed.
            if self._view()["error"]:
                return self._view()
            rank = body.get("world_rank")
            if type(rank) is not int or not 0 <= rank < self.world_size:
                raise ValueError("invalid startup world rank")
            phase = body.get("phase")
            if phase == "failed":
                self.failed = (
                    self.failed
                    or f"rank {rank}: {str(body.get('error', 'failed'))[:2048]}"
                )
            elif phase == "bound":
                entry = body.get("member")
                if entry is not None:
                    if not isinstance(entry, dict) or any(
                        entry.get(k) != self.config[k]
                        for k in ("group_id", "engine_id", "engine_generation")
                    ):
                        raise ValueError("startup member identity mismatch")
                    if (
                        type(entry.get("global_dp_rank")) is not int
                        or not 0 <= entry["global_dp_rank"] < self.dp_size
                    ):
                        raise ValueError("invalid member DP rank")
                    if entry.get("role") not in ("prefill", "decode") or not entry.get(
                        "source_instance_id"
                    ):
                        raise ValueError("invalid member role or instance")
                    for key in ("http_address", "grpc_address"):
                        split_address(entry[key])
                    expected = (
                        entry["http_address"] if entry["role"] == "prefill" else None
                    )
                    if entry.get("bootstrap_address") != expected:
                        raise ValueError("invalid bootstrap address")
                if rank in self.bound and self.bound[rank] != entry:
                    self.failed = (
                        self.failed
                        or f"world rank {rank} registered a different instance"
                    )
                else:
                    self.bound[rank] = entry
                if len(self.bound) == self.world_size:
                    entries = [m for m in self.bound.values() if m is not None]
                    ranks = sorted(m["global_dp_rank"] for m in entries)
                    addresses = [
                        m[k] for m in entries for k in ("http_address", "grpc_address")
                    ]
                    if (
                        ranks != list(range(self.dp_size))
                        or len(set(addresses)) != len(addresses)
                        or len({m["role"] for m in entries}) != 1
                        or len({m["source_instance_id"] for m in entries})
                        != len(entries)
                    ):
                        self.failed = "incomplete/duplicate rank listeners or overlapping HTTP/gRPC addresses"
            elif phase == "initialized":
                if rank not in self.bound or len(self.bound) != self.world_size:
                    raise ValueError("initialized before all ranks bound")
                self.initialized.add(rank)
            else:
                raise ValueError("invalid startup phase")
            return self._view()

    def view(self):
        with self.lock:
            return self._view()

    def _view(self):
        elapsed = time.monotonic() - self.started
        if (
            len(self.bound) < self.world_size
            and elapsed >= self.config["bind_timeout_s"]
        ):
            self.failed = self.failed or "listener binding deadline exceeded"
        if (
            len(self.initialized) < self.world_size
            and elapsed >= self.config["startup_timeout_s"]
        ):
            self.failed = self.failed or "Engine initialization deadline exceeded"
        return dict(
            engine_generation=self.config["engine_generation"],
            error=self.failed,
            phase="failed"
            if self.failed
            else "ready"
            if len(self.initialized) == self.world_size
            else "bound"
            if len(self.bound) == self.world_size
            else "binding",
            members=sorted(
                (m for m in self.bound.values() if m is not None),
                key=lambda m: m["global_dp_rank"],
            ),
        )


class StartupServer:
    def __init__(self, config, world_size, dp_size):
        state = self.state = StartupState(config, world_size, dp_size)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.respond(False)

            def do_POST(self):
                self.respond(True)

            def respond(self, update):
                self.connection.settimeout(3)
                if self.path != "/startup" or not hmac.compare_digest(
                    self.headers.get("Authorization", ""),
                    "Bearer " + config["startup_token"],
                ):
                    self.send_error(403)
                    return
                try:
                    if update:
                        size = int(self.headers.get("Content-Length", "0"))
                        if not 0 < size <= 8192:
                            raise ValueError("invalid startup request size")
                        result = state.update(json.loads(self.rfile.read(size)))
                    else:
                        result = state.view()
                    data = json.dumps(result).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (ValueError, KeyError, TypeError) as error:
                    self.send_error(400, str(error))

        host, port = split_address(config["startup_address"])

        class Server(ThreadingHTTPServer):
            address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
            daemon_threads = True
            request_queue_size = 128
            allow_reuse_address = False

            # Slow/misbehaving clients must not create unbounded threads.
            slots = threading.BoundedSemaphore(128)

            def get_request(self):
                connection, peer = super().get_request()
                connection.settimeout(3)
                return connection, peer

            def process_request(self, request, client_address):
                if not self.slots.acquire(blocking=False):
                    self.shutdown_request(request)
                    return
                try:
                    super().process_request(request, client_address)
                except BaseException:
                    self.slots.release()
                    raise

            def process_request_thread(self, request, client_address):
                try:
                    super().process_request_thread(request, client_address)
                finally:
                    self.slots.release()

        self.server = Server((host, port), Handler)
        self.thread = threading.Thread(
            target=self.server.serve_forever, name="rust-startup-control", daemon=True
        )
        self.thread.start()

    def shutdown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)


class StartupClient:
    def __init__(self, config, world_rank):
        self.config, self.world_rank = config, world_rank
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.deadline = time.monotonic() + config["startup_timeout_s"]

    def request(self, phase=None, **fields):
        data = (
            None
            if phase is None
            else json.dumps(
                dict(
                    engine_generation=self.config["engine_generation"],
                    world_rank=self.world_rank,
                    phase=phase,
                    **fields,
                )
            ).encode()
        )
        request = urllib.request.Request(
            "http://" + self.config["startup_address"] + "/startup",
            data=data,
            headers={
                "Authorization": "Bearer " + self.config["startup_token"],
                "Content-Type": "application/json",
            },
        )
        with self.opener.open(request, timeout=2) as response:
            raw = response.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise ValueError("startup directory exceeds size limit")
        view = json.loads(raw)
        if view["engine_generation"] != self.config["engine_generation"]:
            raise ValueError("startup generation mismatch")
        if view["error"]:
            raise RuntimeError(view["error"])
        return view

    def wait(self, phase, **fields):
        limit = (
            min(self.deadline, time.monotonic() + self.config["bind_timeout_s"])
            if phase == "bound"
            else self.deadline
        )
        registered = False
        while time.monotonic() < limit:
            try:
                view = self.request(None if registered else phase, **fields)
                registered = True
                if view["phase"] in (
                    ("bound", "ready") if phase == "bound" else ("ready",)
                ):
                    return view
            except urllib.error.HTTPError:
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if registered:
                    raise RuntimeError(
                        "startup coordinator lost after registration"
                    ) from None
            time.sleep(random.uniform(0.08, 0.16))
        raise TimeoutError(f"Engine startup {phase} deadline exceeded")


class RankStartup:
    def __init__(self, config, world_rank, ports, role, dp_rank, bind_host):
        self.config = config
        self.client = StartupClient(config, world_rank)
        self.reservation = None
        self.member = None
        self.stop = threading.Event()
        self.watchdog = None
        try:
            if ports:
                self.reservation = Reservation.bind(bind_host, ports)
                self.member = member(config, rank=dp_rank, role=role, ports=ports)
            self.directory = self.client.wait("bound", member=self.member)["members"]
        except BaseException as error:
            self.fail(error)
            self.close()
            raise

    def arm(self, fatal):
        def watch():
            failures = 0
            while not self.stop.wait(0.5):
                try:
                    if time.monotonic() >= self.client.deadline:
                        raise RuntimeError("Engine startup deadline exceeded")
                    self.client.request()
                    failures = 0
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    failures += 1
                    if failures < 3:
                        continue
                    fatal("startup coordinator is unreachable")
                    return
                except Exception as error:
                    fatal(str(error))
                    return

        self.watchdog = threading.Thread(
            target=watch, name="rust-startup-watchdog", daemon=True
        )
        self.watchdog.start()

    def initialized(self):
        self.client.wait("initialized")
        self.stop.set()
        if self.watchdog:
            self.watchdog.join(timeout=3)

    def fail(self, error):
        try:
            self.client.request("failed", error=str(error))
        except Exception:
            pass  # The local fatal path and peers' deadlines remain authoritative.

    def close(self):
        self.stop.set()
        if self.reservation:
            self.reservation.close()

    def native_config(self):
        return dict(
            identity=self.member,
            dp_listeners=self.directory,
            sample_interval_ms=self.config["sample_interval_ms"],
            sample_ttl_ms=self.config["sample_ttl_ms"],
            max_subscribers=self.config["max_subscribers"],
        )


def local_port_plan(port_args, config):
    from sglang.srt.runtime_context import (
        get_disagg,
        get_observability,
        get_parallel,
        get_serving,
    )

    p, serving, disagg = get_parallel(), get_serving(), get_disagg()
    plan_args = dict(
        host=serving.host,
        http_base=serving.port,
        grpc_base=serving.grpc_port,
        tp_size=p.tp_size,
        pp_size=p.pp_size,
        nnodes=p.nnodes,
        node_rank=p.node_rank,
        attn_tp_size=p.attn_tp_size,
        attn_cp_size=p.attn_cp_size,
        prefill=disagg.disaggregation_mode == "prefill",
        bootstrap_port=disagg.disaggregation_bootstrap_port,
    )
    local_plan = port_plan(**plan_args)
    local_dp_ranks = [rank // (p.attn_tp_size * p.attn_cp_size) for rank in local_plan]
    reserved = {}

    def reserve(port, label):
        if port in reserved:
            raise ValueError(f"port {port} collision: {reserved[port]} and {label}")
        reserved[port] = label

    control_host, control_port = split_address(config["startup_address"])
    if control_host == config["advertise_host"] or p.node_rank == 0:
        reserve(control_port, "startup coordinator")
    from urllib.parse import urlsplit

    for key in (
        "tokenizer_ipc_name",
        "scheduler_input_ipc_name",
        "detokenizer_ipc_name",
        "rpc_ipc_name",
        "metrics_ipc_name",
        "load_collector_ipc_name",
    ):
        endpoint = getattr(port_args, key, "") or ""
        if endpoint.startswith("tcp://"):
            parsed = urlsplit(endpoint)
            if parsed.hostname in (
                config["advertise_host"],
                "127.0.0.1",
                "::1",
                "0.0.0.0",
                "::",
            ):
                reserve(parsed.port, key)
    if p.node_rank == 0:
        reserve(port_args.nccl_port, "distributed initialization")
        if p.attn_dp_size > 1:
            from sglang.srt.server_args import DP_ATTENTION_HANDSHAKE_PORT_DELTA
            from sglang.srt.utils.network import NetworkAddress

            handshake_base = serving.port
            if p.dist_init_addr is not None:
                dist = NetworkAddress.parse(p.dist_init_addr)
                handshake_base = dist.port
                if dist.port != port_args.nccl_port:
                    reserve(dist.port, "distributed store")
            reserve(
                handshake_base + DP_ATTENTION_HANDSHAKE_PORT_DELTA,
                "DP controller handshake",
            )
    # Optional community KV/load publishers retain their existing resolved
    # ranges. Include them in the same plan before claiming API listeners.
    obs = get_observability()
    if obs.kv_events_config:
        from sglang.srt.disaggregation.kv_events import (
            KVEventsConfig,
            parse_bindable_tcp,
            parse_tcp_port,
            resolve_load_pub_range,
        )

        kv = KVEventsConfig.from_cli(obs.kv_events_config)
        kv_bind = (
            kv.bind
            if kv.bind is not None
            else parse_bindable_tcp(kv.endpoint) is not None
        )
        for label, endpoint in (
            ("KV events", kv.endpoint if kv_bind else None),
            ("KV replay", kv.replay_endpoint),
        ):
            base = parse_tcp_port(endpoint)
            if kv.publisher != "null" and base is not None:
                for rank in local_dp_ranks:
                    reserve(base + rank, label)
        load_range, reason = resolve_load_pub_range(
            kv_endpoint=kv.endpoint,
            replay_endpoint=kv.replay_endpoint,
            dp_size=p.attn_dp_size,
            load_publish_endpoint=obs.load_publish_endpoint,
        )
        if reason:
            raise ValueError(reason)
        if load_range and kv.publisher != "null":
            for rank in local_dp_ranks:
                reserve(load_range[1] + rank, "legacy load publisher")
    return port_plan(**plan_args, reserved=reserved)


def prepare_rank(port_args):
    from sglang.srt.runtime_context import (
        get_disagg,
        get_parallel,
        get_resources,
        get_serving,
    )

    serving = get_serving()
    if serving.rust_routing_config is None:
        return None
    config = read_config(serving.rust_routing_config)
    p, disagg = get_parallel(), get_disagg()
    try:
        plan = local_port_plan(port_args, config)
    except Exception as error:
        try:
            StartupClient(config, p.pp_rank * p.tp_size + p.tp_rank).request(
                "failed", error=str(error)
            )
        except Exception:
            pass
        raise
    world_rank = p.pp_rank * p.tp_size + p.tp_rank
    result = RankStartup(
        config,
        world_rank,
        plan.get(world_rank),
        disagg.disaggregation_mode,
        p.attn_dp_rank,
        serving.host,
    )
    get_resources().rust_routing_startup = result
    parent = os.getppid()

    def fatal(reason):
        logger.error("Rust Engine startup failed: %s", reason)
        try:
            os.kill(parent, signal.SIGQUIT)
        finally:
            os._exit(1)

    result.arm(fatal)
    return result


def start_coordinator(port_args):
    from sglang.srt.runtime_context import get_parallel, get_serving

    path = get_serving().rust_routing_config
    if path is None:
        return None
    config = read_config(path)
    local_port_plan(port_args, config)  # Reject known overlaps before spawning workers.
    p = get_parallel()
    if p.node_rank != 0:
        return None
    return StartupServer(config, p.tp_size * p.pp_size, p.attn_dp_size)


def bootstrap_address(rank):
    from sglang.srt.runtime_context import get_resources

    startup = get_resources().rust_routing_startup
    return next(
        m["bootstrap_address"] for m in startup.directory if m["global_dp_rank"] == rank
    )
