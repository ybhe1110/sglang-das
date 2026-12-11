#!/usr/bin/env python3
"""Probe the four AIgate HTTP contracts without sending a generation request."""

from __future__ import annotations

import argparse
import json
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def origin(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in ("", "/")
    ):
        raise ValueError("expected an http(s)://host:port origin")
    # Also validate the numeric port before making a network request.
    _ = parsed.port
    return urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))


def check(
    url: str, *, metrics_url: str | None, expected_rank: int | None, timeout: float
) -> dict:
    url = origin(url)
    client = build_opener(ProxyHandler({}), NoRedirect)
    headers = {}

    def request(base, path, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        req_headers = {**headers}
        if data is not None:
            req_headers["Content-Type"] = "application/json"
        req = Request(base + path, data=data, headers=req_headers)
        with client.open(req, timeout=timeout) as response:
            payload = response.read(4 * 1024 * 1024 + 1)
            if len(payload) > 4 * 1024 * 1024:
                raise ValueError(f"{path}: response exceeds AIgate's 4 MiB probe limit")
            return response.headers, payload

    def get_json(base, path, body=None):
        _, data = request(base, path, body)
        result = json.loads(data)
        if not isinstance(result, dict):
            raise ValueError(f"{path}: expected a JSON object")
        return result

    info = get_json(url, "/server_info")
    context = info.get("context_length")
    if (
        type(context) is not int
        or context <= 0
        or context != info.get("max_context_length")
    ):
        raise ValueError(
            "server_info must expose the effective positive context_length"
        )
    capabilities = info.get("routing_capabilities", {})
    if (
        not isinstance(capabilities, dict)
        or capabilities.get("schema_version") not in (1, 2)
        or capabilities.get("direct_rank_http") is not True
    ):
        raise ValueError("server_info is missing a supported routing capability schema")
    identity = info.get("listener_identity", {})
    if not isinstance(identity, dict):
        raise ValueError("server_info listener_identity must be an object")
    if capabilities.get("instance_fencing"):
        instance = identity.get("source_instance_id")
        if not isinstance(instance, str) or not instance:
            raise ValueError("instance fencing is enabled without a listener identity")
        headers["X-SGLang-Instance-ID"] = instance
    if capabilities.get("routing_mode") == "direct_rank_v2":
        monitor = info.get("load_monitor", {})
        listeners = info.get("dp_listeners", [])
        if (
            capabilities.get("schema_version") != 2
            or 2 not in capabilities.get("load_monitor_versions", [])
            or not identity.get("engine_generation")
            or not monitor.get("address")
            or monitor.get("engine_ready") is not True
            or not any(
                item.get("dp_rank") == identity.get("global_dp_rank")
                for item in listeners
            )
        ):
            raise ValueError(
                "direct-rank discovery is incomplete or Engine is not ready"
            )

    counted = get_json(
        url,
        "/v1/tokenize",
        {
            "model": info.get("served_model_name", "default"),
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    count, tokens = counted.get("count"), counted.get("tokens")
    if (
        type(count) is not int
        or count <= 0
        or not isinstance(tokens, list)
        or len(tokens) != count
    ):
        raise ValueError(
            "tokenize did not return a positive scalar count matching tokens"
        )

    loads = get_json(url, "/v1/loads?include=core,disagg,queues")
    entries = loads.get("loads")
    if (
        not isinstance(entries, list)
        or len(entries) != 1
        or not isinstance(entries[0], dict)
        or entries[0].get("dp_rank") != 0
    ):
        raise ValueError("loads must contain this listener's one locally-numbered rank")
    rank = loads.get("global_dp_rank")
    if type(rank) is not int or rank < 0:
        raise ValueError("loads is missing a nonnegative global_dp_rank")
    if expected_rank is not None and rank != expected_rank:
        raise ValueError(f"wrong global rank: expected {expected_rank}, got {rank}")
    if identity and identity.get("global_dp_rank") != rank:
        raise ValueError("directory identity and loads global rank disagree")
    if (
        entries[0].get("max_total_num_tokens", 0) <= 0
        or entries[0].get("max_running_requests", 0) <= 0
    ):
        raise ValueError(
            "loads has no positive routing capacity; wait for a Scheduler sample"
        )

    observability = info.get("observability", {})
    if not isinstance(observability, dict):
        raise ValueError("server_info observability must be an object")
    if not observability.get("metrics_enabled"):
        raise ValueError("metrics is disabled; launch with --enable-metrics")
    if metrics_url is None:
        address = observability.get("metrics_address")
        if address:
            metrics_url = origin(urlsplit(url).scheme + "://" + address)
        else:
            parsed = urlsplit(url)
            host = parsed.hostname
            port = observability.get("metrics_port")
            if type(port) is not int or not 0 < port < 65536:
                raise ValueError("metrics address is unknown; supply --metrics-url")
            metrics_url = origin(
                f"{parsed.scheme}://{'[' + host + ']' if ':' in host else host}:{port}"
            )
    else:
        metrics_url = origin(metrics_url)
    # A node-wide scrape can belong to a different rank process. Do not forward
    # the inference listener's instance fence to that independent endpoint.
    headers.clear()
    response_headers, payload = request(metrics_url, "/metrics")
    if not response_headers.get("Content-Type", "").startswith("text/plain"):
        raise ValueError("metrics did not return Prometheus text")
    text = payload.decode("utf-8")
    if not any(line and not line.startswith("#") for line in text.splitlines()):
        raise ValueError("metrics returned no samples")
    return {
        "ok": True,
        "listener_url": url,
        "global_dp_rank": rank,
        "context_length": context,
        "token_count": count,
        "metrics_url": metrics_url + "/metrics",
        "loads_scope": "listener",
        "metrics_scope": observability.get("metrics_scope"),
        "instance_fencing": capabilities.get("instance_fencing"),
        "routing_mode": capabilities.get("routing_mode"),
        "load_monitor": info.get("load_monitor"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", required=True, help="one Rust inference listener origin"
    )
    parser.add_argument(
        "--metrics-url", help="override the separately advertised metrics origin"
    )
    parser.add_argument("--expected-rank", type=int)
    parser.add_argument("--timeout", type=float, default=20)
    args = parser.parse_args()
    if args.timeout <= 0 or (args.expected_rank is not None and args.expected_rank < 0):
        parser.error("timeout must be positive and rank must be nonnegative")
    try:
        result = check(
            args.url,
            metrics_url=args.metrics_url,
            expected_rank=args.expected_rank,
            timeout=args.timeout,
        )
    except (HTTPError, URLError, ValueError, TimeoutError, OSError) as error:
        print(
            json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
