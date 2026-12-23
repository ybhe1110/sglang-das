"""Drive one real streaming /generate request across two deployed PD listeners."""

import argparse
import json
import secrets
from contextlib import ExitStack
from http.client import HTTPConnection
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4


def events(response):
    event = ""
    lines = []
    for raw in response:
        line = raw.decode("utf8").rstrip("\r\n")
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            lines.append(line[5:].lstrip())
        elif not line:
            if lines:
                data = "\n".join(lines)
                if data == "[DONE]":
                    return
                frame = json.loads(data)
                reason = (frame.get("meta_info") or {}).get("finish_reason") or {}
                if "error" in frame or (
                    isinstance(reason, dict) and reason.get("type") == "abort"
                ):
                    raise RuntimeError("Generation failed or was aborted")
                yield event, frame
            event, lines = "", []
    raise RuntimeError("SSE closed before [DONE]")


def get_json(address, path, timeout):
    connection = HTTPConnection(address, timeout=timeout)
    try:
        connection.request("GET", path)
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(
                    f"GET {address}{path} returned HTTP {response.status}"
                )
            return json.load(response)
    finally:
        connection.close()


def bootstrap_endpoint(info, address, rank):
    """rust-http-v1 takes host P from the chosen listener and port T from discovery."""
    selected = urlsplit("http://" + address)
    if not selected.hostname or not selected.port:
        raise ValueError("Invalid P address")
    deployment = info.get("deployment_info") or {}
    if "dp_listeners" in info:
        rows = [row for row in info["dp_listeners"] if row.get("dp_rank") == rank]
        if len(rows) != 1 or urlsplit(rows[0]["url"]).netloc != address:
            raise ValueError("P listener mismatch")
        raw = rows[0].get("bootstrap_address") or ""
        registry = urlsplit(raw if "://" in raw else "http://" + raw)
        if registry.hostname != selected.hostname:
            raise ValueError("Invalid P bootstrap_address or host mismatch")
        port = registry.port
    else:
        if deployment.get("dp_rank") not in (None, rank):
            raise ValueError("Community P listener rank mismatch")
        port = deployment.get("disaggregation_bootstrap_port")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Missing or invalid P bootstrap port")
    return selected.hostname, port


def check_bootstrap(address, rank, timeout):
    """Read the same aggregate and worker routes the SGLang decoder needs."""

    def route(dp, other):
        return get_json(
            address,
            f"/route?prefill_dp_rank={dp}&prefill_cp_rank={other}"
            f"&target_tp_rank={other}&target_pp_rank={other}",
            timeout,
        )

    info = route(-1, -1)
    if not 0 <= rank < info["dp_size"] or "cp_cache_layer_split" not in info:
        raise RuntimeError("Invalid rank or incomplete SGLang topology")
    worker = route(rank, 0)
    if not worker.get("rank_ip") or not 0 < int(worker["rank_port"]) <= 65535:
        raise RuntimeError("Invalid P worker route")
    print(
        f"Registry {address} P rank {rank} -> {worker['rank_ip']}:{worker['rank_port']} (CP/TP/PP 0)"
    )
    return info["dp_size"]


def select_member(view, role, engine, rank, started):
    candidates = []
    for item in view["members"]:
        if item["role"] != role or item["engine_id"] != engine:
            continue
        if rank is not None and rank != item["global_dp_rank"]:
            continue
        load = item.get("load") or {}
        if (
            item["status"] == "ready"
            and item["remaining_ttl_ms"] > (monotonic() - started) * 1000
            and item.get("source_instance_id")
            and load.get("dp_rank") == item["global_dp_rank"]
        ):
            candidates.append(item)
    if not candidates:
        raise RuntimeError(f"No fresh {role} member for {engine} rank {rank}")
    # Deterministic diagnostic policy. Production AIgate owns budget reservations.
    return min(
        candidates,
        key=lambda m: (
            m["load"]["num_waiting_reqs"],
            m["load"]["num_running_reqs"],
            m["global_dp_rank"],
        ),
    )


def directory(args):
    started = monotonic()
    view = get_json(args.collector, "/v1/dp_state", args.timeout)
    if view["schema_version"] != 1 or len(view["members"]) != view["expected_members"]:
        raise RuntimeError("Invalid DP directory")
    return view, started


def submit(stack, address, payload, timeout, instance=None, *, path="/generate"):
    connection = HTTPConnection(address, timeout=timeout)
    stack.callback(connection.close)
    headers = {"Content-Type": "application/json"}
    if instance:
        headers["X-SGLang-Instance-Id"] = instance
    connection.request("POST", path, json.dumps(payload), headers)
    response = stack.enter_context(connection.getresponse())
    if not payload["stream"]:
        if (
            response.status != 200
            or response.headers.get_content_type() != "application/json"
        ):
            raise RuntimeError(
                f"{address} did not return JSON (HTTP {response.status})"
            )
        return json.load(response)
    if (
        response.status != 200
        or response.headers.get_content_type() != "text/event-stream"
    ):
        raise RuntimeError(f"{address} did not return SSE (HTTP {response.status})")
    return events(response)


def probe(args):
    rid = "sg-pd-" + uuid4().hex
    room = getattr(args, "bootstrap_room", None)
    if room is None:
        room = secrets.randbits(63)
    if not 0 <= room < 2**63:
        raise ValueError("bootstrap_room must be a nonnegative int64")
    collector = getattr(args, "collector", None)
    p_addr, p_rank = args.prefill, args.prefill_rank
    host, port = args.bootstrap_host, args.bootstrap_port
    p_instance = d_instance = None
    if collector:
        initial, started = directory(args)
        p = select_member(initial, "prefill", args.prefill_engine, p_rank, started)
        p_addr, p_rank, p_instance = (
            p["http_address"],
            p["global_dp_rank"],
            p["source_instance_id"],
        )
        registry = urlsplit("http://" + p["bootstrap_address"])
        host, port = registry.hostname, registry.port
    elif host is None or port is None:
        discovered = bootstrap_endpoint(
            get_json(p_addr, "/server_info", args.timeout), p_addr, p_rank
        )
        if (host is not None and host != discovered[0]) or (
            port is not None and port != discovered[1]
        ):
            raise ValueError("Bootstrap override conflicts with discovery")
        host, port = discovered
    if getattr(args, "check_bootstrap", False):
        address = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        size = check_bootstrap(address, p_rank, args.timeout)
        print(f"room {room} % {size} = {room % size}, selected P rank {p_rank}")
    payload = dict(
        rid=rid,
        stream=True,
        input_ids=args.input_ids,
        sampling_params={"max_new_tokens": 4, "temperature": 0},
        bootstrap_host=host,
        bootstrap_port=port,
        bootstrap_pair_key=secrets.token_hex(16),
        bootstrap_room=room,
        disagg_prefill_dp_rank=p_rank,
    )
    omit_rank = getattr(args, "omit_routed_dp_rank", True)
    if not omit_rank:
        payload["routed_dp_rank"] = p_rank
    with ExitStack() as stack:
        prefill = submit(stack, p_addr, payload, args.timeout, p_instance)
        name, ready = next(prefill, ("", {}))
        expected = {
            "event": "READY",
            "rid": rid,
            "bootstrap_room": room,
            "bootstrap_host": host,
            "bootstrap_port": port,
            "disagg_prefill_dp_rank": p_rank,
        }
        if (
            name != "READY"
            or any(
                type(ready.get(k)) is not type(v) or ready[k] != v
                for k, v in expected.items()
            )
            or (ready.get("meta_info") or {}).get("id") != rid
        ):
            raise RuntimeError("Missing READY or P identity/room/registry mismatch")
        print(
            "event: READY\ndata: " + json.dumps(ready, ensure_ascii=False), flush=True
        )
        d_addr, d_rank = args.decode, args.decode_rank
        if collector:
            current, started = directory(args)
            if any(
                current[k] != initial[k]
                for k in ("group_id", "collector_epoch", "deployment_revision")
            ):
                raise RuntimeError("DP directory changed while waiting for READY")
            same = select_member(
                current, "prefill", args.prefill_engine, p_rank, started
            )
            if any(
                same[k] != p[k]
                for k in ("source_instance_id", "http_address", "bootstrap_address")
            ):
                raise RuntimeError(
                    "P restarted or changed registry while waiting for READY"
                )
            d = select_member(current, "decode", args.decode_engine, d_rank, started)
            d_addr, d_rank, d_instance = (
                d["http_address"],
                d["global_dp_rank"],
                d["source_instance_id"],
            )
        decode = dict(payload)
        if p_instance is not None:
            decode["disagg_prefill_instance_id"] = p_instance
        if not omit_rank:
            decode["routed_dp_rank"] = d_rank
        for field in (
            "bootstrap_host",
            "bootstrap_port",
            "bootstrap_room",
            "disagg_prefill_dp_rank",
        ):
            decode[field] = ready[field]
        generated = False
        for event, result in submit(stack, d_addr, decode, args.timeout, d_instance):
            if event == "READY":
                raise RuntimeError("Unexpected READY from D")
            meta = result.get("meta_info") or {}
            if meta.get("id") != rid:
                raise RuntimeError("D returned a different request id")
            if meta.get("dp_rank") is not None and meta["dp_rank"] != d_rank:
                raise RuntimeError("D returned an unexpected rank")
            generated |= bool(result.get("output_ids") or result.get("text"))
        if not generated:
            raise RuntimeError("D finished without output tokens")
        for event, _ in prefill:
            if event == "READY":
                raise RuntimeError("Duplicate READY from P")
    print(f"PASS {rid} P {p_addr} rank {p_rank} -> READY -> D {d_addr} rank {d_rank}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", help="P HTTP host:port")
    parser.add_argument("--decode", help="D HTTP host:port")
    parser.add_argument("--prefill-rank", type=int)
    parser.add_argument("--decode-rank", type=int)
    parser.add_argument("--bootstrap-host")
    parser.add_argument(
        "--bootstrap-port", type=int, help="Default: discover from P /server_info"
    )
    parser.add_argument("--input-ids", nargs="+", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument(
        "--bootstrap-room", type=int, help="Use a fresh int64 room, random by default"
    )
    ranks = parser.add_mutually_exclusive_group()
    ranks.add_argument(
        "--omit-routed-dp-rank",
        action="store_true",
        default=True,
        help="Select the destination by listener address alone (default)",
    )
    ranks.add_argument(
        "--assert-routed-dp-rank",
        dest="omit_routed_dp_rank",
        action="store_false",
        help="Also send the optional destination rank for validation",
    )
    parser.add_argument(
        "--check-bootstrap", action="store_true", help="Verify /route before inference"
    )
    parser.add_argument(
        "--collector", help="Use /v1/dp_state on host:port instead of fixed endpoints"
    )
    parser.add_argument("--prefill-engine")
    parser.add_argument("--decode-engine")
    args = parser.parse_args()
    if args.collector:
        if (
            not args.prefill_engine
            or not args.decode_engine
            or args.prefill
            or args.decode
            or args.bootstrap_host
        ):
            parser.error(
                "collector mode requires both engine names and no static addresses"
            )
    elif not (
        args.prefill
        and args.decode
        and args.prefill_rank is not None
        and args.decode_rank is not None
    ):
        parser.error("provide P and D addresses and ranks, or use --collector")
    if any(
        rank is not None and rank < 0 for rank in (args.prefill_rank, args.decode_rank)
    ):
        parser.error("DP ranks must be nonnegative")
    probe(args)
