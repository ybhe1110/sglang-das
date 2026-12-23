"""Exercise one rust-http-v1 Chat pair in a single transfer group, without AIgate."""

import argparse
import json
import secrets
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from http.client import HTTPConnection, HTTPException
from urllib.parse import urlsplit
from uuid import uuid4

if __package__:
    from .probe_pd import bootstrap_endpoint, check_bootstrap, get_json, submit
else:
    from probe_pd import bootstrap_endpoint, check_bootstrap, get_json, submit


def snapshot(seed, role, timeout):
    """Read each advertised listener once. No synchronous load refresh after READY."""
    info = get_json(seed, "/server_info", timeout)
    if info.get("disaggregation_mode") != role:
        raise ValueError(f"{seed} is not a {role} listener")
    rows = info.get("dp_listeners")
    if rows is None:
        rank = info["deployment_info"].get("dp_rank") or 0
        rows = [{"dp_rank": rank, "url": "http://" + seed}]
    candidates = {}
    for row in rows:
        rank = row["dp_rank"]
        address = urlsplit(row["url"]).netloc
        if type(rank) is not int or rank < 0 or rank in candidates or not address:
            raise ValueError("Invalid listener directory")
        view = get_json(address, "/v1/loads", timeout)
        if view.get("global_dp_rank", rank) != rank or len(view["loads"]) != 1:
            raise ValueError(f"Invalid load snapshot for {address}")
        load = view["loads"][0]
        candidates[rank] = (load["num_waiting_reqs"], load["num_running_reqs"], address)
    return info, candidates


def select(candidates, rank):
    if rank is None and candidates:
        rank = min(candidates, key=lambda i: (*candidates[i][:2], i))
    if rank not in candidates:
        raise ValueError("Requested rank not in listener directory")
    return candidates[rank][2], rank


def validate_ready(event, body, request):
    fields = ("rid", "bootstrap_host", "bootstrap_port", "bootstrap_room")
    rank = body.get("disagg_prefill_dp_rank", request["disagg_prefill_dp_rank"])
    if (
        event != "READY"
        or body.get("event") != "READY"
        or any(
            type(body.get(k)) is not type(request[k]) or body[k] != request[k]
            for k in fields
        )
        or (body.get("meta_info") or {}).get("id", request["rid"]) != request["rid"]
        or type(rank) is not int
        or rank != request["disagg_prefill_dp_rank"]
    ):
        raise ValueError("Missing READY or P identity/room/registry mismatch")
    return rank


def abort(address, rid, timeout):
    connection = HTTPConnection(address, timeout=min(2, timeout))
    try:
        connection.request(
            "POST",
            "/abort_request",
            json.dumps({"rid": rid, "abort_all": False}),
            {"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            response.read()
    except (OSError, HTTPException):
        pass  # Best effort. Preserve the original failure.
    finally:
        connection.close()


def check_choice(choice):
    reason = choice.get("finish_reason")
    if reason in ("abort", "error"):
        raise ValueError("Chat aborted")
    return isinstance(reason, str) and bool(reason.strip())


def drain(frames, emit=None, *, allow_ready=False):
    finished = False
    for event, item in frames:
        if event == "READY" or item.get("event") == "READY":
            if allow_ready:
                allow_ready = False
                continue
            raise ValueError("Unexpected READY")
        if "error" in item:
            raise ValueError("Chat stream error")
        for choice in item.get("choices", []):
            finished |= check_choice(choice)
        if emit:
            emit(item)
    if not finished:
        raise ValueError("Missing Chat finish reason")
    if emit:
        emit("[DONE]")


def run_pair(
    p_address,
    request,
    choose_decode,
    *,
    stream,
    decouple,
    timeout,
    optimistic=True,
    emit=print,
):
    """P is always SSE. Only D frames are delivered. Wait for both final responses."""
    pending = set()
    buffered = []
    deliver = emit if stream and decouple else buffered.append

    def start(stack, address, body):
        pending.add(address)
        return submit(stack, address, body, timeout, path="/v1/chat/completions")

    def finish_prefill(frames):
        drain(frames, allow_ready=not optimistic)
        pending.discard(p_address)

    def concurrent_prefill():
        with ExitStack() as stack:
            finish_prefill(start(stack, p_address, request))

    def decode(address, rank):
        with ExitStack() as stack:
            body = dict(request, stream=stream, disagg_prefill_dp_rank=rank)
            result = start(stack, address, body)
            if stream:
                drain(result, deliver)
            else:
                if (
                    "error" in result
                    or not result.get("choices")
                    or not all(
                        choice.get("message") and check_choice(choice)
                        for choice in result["choices"]
                    )
                ):
                    raise ValueError("Invalid Chat JSON")
                deliver(result)
            pending.discard(address)

    with ExitStack() as stack, ThreadPoolExecutor(2) as pool:
        try:
            if optimistic:
                frames = start(stack, p_address, request)
                event, ready = next(frames, ("", {}))
                rank = validate_ready(event, ready, request)
                d_address = choose_decode()
                prefill = pool.submit(finish_prefill, frames)
            else:
                rank = request["disagg_prefill_dp_rank"]
                d_address = choose_decode()
                prefill = pool.submit(concurrent_prefill)
            for done in as_completed(
                [prefill, pool.submit(decode, d_address, rank)], timeout=timeout
            ):
                done.result()
        except BaseException:
            for address in pending.copy():
                abort(address, request["rid"], timeout)
            raise
    for item in buffered:
        emit(item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", required=True, help="P discovery seed host:port")
    parser.add_argument("--decode", required=True, help="D discovery seed host:port")
    parser.add_argument("--prefill-rank", type=int)
    parser.add_argument("--decode-rank", type=int)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--pd-stream-decoupling", action="store_true")
    parser.add_argument(
        "--default", action="store_true", help="Pair upfront and submit concurrently"
    )
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    p_info, p_loads = snapshot(args.prefill, "prefill", args.timeout)
    _, d_loads = snapshot(args.decode, "decode", args.timeout)
    p, rank = select(p_loads, args.prefill_rank)
    host, port = bootstrap_endpoint(p_info, p, rank)
    registry = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    check_bootstrap(registry, rank, args.timeout)
    request = dict(
        rid="sg-chat-" + uuid4().hex,
        model=args.model,
        stream=True,
        max_tokens=64,
        messages=[{"role": "user", "content": args.prompt}],
        disagg_prefill_dp_rank=rank,
        bootstrap_host=host,
        bootstrap_port=port,
        bootstrap_room=secrets.randbits(63),
        bootstrap_pair_key=secrets.token_hex(16),
    )

    def choose_decode():
        d, d_rank = select(d_loads, args.decode_rank)
        print(
            f"{request['rid']} P {p} rank {rank} registry {registry} -> D {d} rank {d_rank}"
        )
        return d

    try:
        run_pair(
            p,
            request,
            choose_decode,
            stream=args.stream,
            decouple=args.pd_stream_decoupling,
            timeout=args.timeout,
            optimistic=not args.default,
            emit=lambda item: print(
                item if isinstance(item, str) else json.dumps(item, ensure_ascii=False),
                flush=True,
            ),
        )
    except TimeoutError as exc:
        raise SystemExit(f"504 PD timeout: {exc}") from exc
    except (ValueError, RuntimeError, HTTPException, OSError) as exc:
        raise SystemExit(f"502 PD upstream error: {exc}") from exc


if __name__ == "__main__":
    main()
