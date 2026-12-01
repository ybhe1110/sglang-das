"""Deployment-supplied P/D directory configuration; no runtime global state."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from urllib.parse import urlsplit


def _identifier(value):
    return (
        isinstance(value, str)
        and 0 < len(value.encode()) <= 256
        and not any(ord(c) < 32 or ord(c) == 127 for c in value)
    )


def _address(value):
    if not isinstance(value, str) or any(c.isspace() or c in "/?#@\\" for c in value):
        return False
    try:
        url = urlsplit("http://" + value)
        return (
            url.hostname not in (None, "0.0.0.0", "::")
            and url.port is not None
            and 0 < url.port <= 65535
        )
    except ValueError:
        return False


def read_config(path: str) -> dict:
    raw = Path(path).read_bytes()
    if len(raw) > 1024 * 1024:
        raise ValueError("DP state configuration exceeds 1 MiB")
    config = json.loads(raw)
    required = {
        "group_id",
        "engine_id",
        "advertise_host",
        "collector_url",
        "collector_key",
        "topology",
    }
    allowed = required | {
        "sample_interval_ms",
        "sample_ttl_ms",
        "request_timeout_ms",
        "transport_budget_ms",
        "registration_ttl_ms",
    }
    if (
        not isinstance(config, dict)
        or required - config.keys()
        or config.keys() - allowed
    ):
        raise ValueError("invalid DP state configuration fields")
    topology = config["topology"]
    if not isinstance(topology, dict) or set(topology) != {
        "deployment_revision",
        "members",
    }:
        raise ValueError("invalid DP topology fields")
    if (
        type(topology["deployment_revision"]) is not int
        or topology["deployment_revision"] <= 0
    ):
        raise ValueError("deployment_revision must be positive")
    members = topology["members"]
    if not isinstance(members, list) or not 1 <= len(members) <= 1024:
        raise ValueError("DP state requires 1..1024 expected members")
    seen, addresses = set(), set()
    for member in members:
        required_member = {
            "engine_id",
            "role",
            "global_dp_rank",
            "http_address",
            "context_length",
        }
        if (
            not isinstance(member, dict)
            or required_member - member.keys()
            or member.keys() - (required_member | {"grpc_address", "bootstrap_address"})
        ):
            raise ValueError("invalid DP member fields")
        key = (member["engine_id"], member["role"], member["global_dp_rank"])
        if (
            not _identifier(key[0])
            or key[1] not in ("prefill", "decode")
            or type(key[2]) is not int
            or not 0 <= key[2] <= 2**31 - 1
        ):
            raise ValueError("invalid DP member identity")
        if (
            type(member["context_length"]) is not int
            or member["context_length"] <= 0
            or not _address(member["http_address"])
        ):
            raise ValueError("invalid DP member address/context")
        if member.get("grpc_address") is not None and not _address(
            member["grpc_address"]
        ):
            raise ValueError("invalid DP gRPC address")
        expected_bootstrap = member["http_address"] if key[1] == "prefill" else None
        if member.get("bootstrap_address") != expected_bootstrap:
            raise ValueError(
                "P bootstrap must be the rank HTTP listener; D has no bootstrap"
            )
        if key in seen or member["http_address"] in addresses:
            raise ValueError("duplicate DP member identity or HTTP address")
        seen.add(key)
        addresses.add(member["http_address"])
    if not _identifier(config["group_id"]) or not _identifier(config["engine_id"]):
        raise ValueError("invalid group/engine ID")
    collector_url = config["collector_url"]
    if (
        not isinstance(collector_url, str)
        or not collector_url.startswith("http://")
        or not _address(collector_url.removeprefix("http://").removesuffix("/"))
    ):
        raise ValueError("collector_url must be an explicit HTTP host:port")
    budgets = dict(
        sample_interval_ms=200,
        sample_ttl_ms=5000,
        request_timeout_ms=300,
        transport_budget_ms=300,
        registration_ttl_ms=30000,
    )
    budgets.update({k: config[k] for k in budgets if k in config})
    if any(
        type(v) is not int or not 0 < v <= 3600000 for v in budgets.values()
    ) or not (
        budgets["sample_interval_ms"] >= 10
        and budgets["transport_budget_ms"] >= budgets["request_timeout_ms"]
        and budgets["sample_interval_ms"] + budgets["transport_budget_ms"]
        < budgets["sample_ttl_ms"]
        <= 300000
        and budgets["sample_ttl_ms"] < budgets["registration_ttl_ms"]
    ):
        raise ValueError("invalid DP publication time budgets")
    collector = config["collector_key"]
    if not isinstance(collector, dict) or set(collector) != {
        "engine_id",
        "role",
        "global_dp_rank",
    }:
        raise ValueError("invalid collector identity")
    if (
        collector["engine_id"],
        collector["role"],
        collector["global_dp_rank"],
    ) not in seen:
        raise ValueError("collector must be an expected member")
    selected = next(m for m in members if all(m[k] == v for k, v in collector.items()))
    if (
        collector_url.removeprefix("http://").removesuffix("/")
        != selected["http_address"]
    ):
        raise ValueError("collector_url must match the representative listener")
    return config


def member_for(config: dict, role: str, rank: int) -> dict:
    matches = [
        m
        for m in config["topology"]["members"]
        if (m["engine_id"], m["role"], m["global_dp_rank"])
        == (config["engine_id"], role, rank)
    ]
    if len(matches) != 1:
        raise ValueError("listener is not in the expected DP member manifest")
    return matches[0]


def build_config(
    path: str | None, *, role: str, rank: int, port: int, context_length: int
) -> dict | None:
    if path is None:
        return None
    config = read_config(path)
    member = member_for(config, role, rank)
    host = config["advertise_host"].strip("[]")
    if not host or host in ("0.0.0.0", "::"):
        raise ValueError("DP state requires an explicit reachable advertise_host")
    address = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    if member["http_address"] != address or member["context_length"] != context_length:
        raise ValueError(
            "DP manifest address/context does not match this bound listener"
        )
    key = {k: member[k] for k in ("engine_id", "role", "global_dp_rank")}
    result = {
        "group_id": config["group_id"],
        "collector_url": config["collector_url"],
        "collector": key == config["collector_key"],
        "member": member,
        "source_instance_id": str(uuid.uuid4()),
        "topology": config["topology"],
        "sample_interval_ms": 200,
        "sample_ttl_ms": 5000,
        "request_timeout_ms": 300,
        "transport_budget_ms": 300,
        "registration_ttl_ms": 30000,
    }
    for key in (
        "sample_interval_ms",
        "sample_ttl_ms",
        "request_timeout_ms",
        "transport_budget_ms",
        "registration_ttl_ms",
    ):
        if key in config:
            result[key] = config[key]
    return result


def bootstrap_address(path: str, rank: int) -> str:
    """All TP/CP participants register into their selected P leader's registry."""
    member = member_for(read_config(path), "prefill", rank)
    if member.get("bootstrap_address") != member["http_address"]:
        raise ValueError("P bootstrap_address must be its actual Rust HTTP address")
    return member["bootstrap_address"]
