"""Discover direct HTTP v1 PD listeners without involving the DP controller."""

from __future__ import annotations

import ipaddress
import json
import os
from datetime import timedelta


def _advertise_host(bind):
    if bind in ("0.0.0.0", "::", ""):
        bind = os.environ.get("LOCAL_IP") or os.environ.get("POD_IP")
        if not bind:
            from sglang.srt.utils.network import get_local_ip_auto

            bind = get_local_ip_auto()
    ip = ipaddress.ip_address(bind.strip("[]"))
    if ip.is_unspecified or ip.is_multicast:
        raise ValueError("Rust listener requires a unicast IP")
    return f"[{ip}]" if ip.version == 6 else str(ip)


def _exchange(rank, size, row):
    # Only the PP0/TP0/CP0 leader of each attention group participates.
    # A WORLD collective here would block the workers initializing Mooncake.
    from torch.distributed import PrefixStore
    from torch.distributed.distributed_c10d import _get_default_store

    store = PrefixStore("sglang/rust/pd_listeners/", _get_default_store())
    keys = [str(i) for i in range(size)]
    key = keys[rank]
    if store.add(key + "/owners", 1) != 1:
        raise ValueError(f"duplicate Rust listener for rank {rank}")
    store.set(key, json.dumps(row))
    store.wait(keys, timedelta(seconds=180))
    return [json.loads(store.get(k)) for k in keys]


def listener_directory(info, parallel, bind):
    """The global directory uses each host's actual node-local port offset."""
    size, rank = info["dp_size"], info["dp_rank"]
    local = info["node_listeners"]
    if size > 1 and parallel.dp_size > 1 and parallel.nnodes > 1:
        # Independent system replicas do not share a launch store.
        return []
    host = _advertise_host(bind)
    rows = [
        {"dp_rank": entry["dp_rank"], "endpoint": f"http://{host}:{entry['http_port']}"}
        for entry in local
    ]
    if parallel.nnodes > 1 and size > 1:
        if size != parallel.attn_dp_size or parallel.dp_size != 1:
            raise ValueError("unsupported Rust attention-DP placement")
        own = next(row for row in rows if row["dp_rank"] == rank)
        rows = _exchange(rank, size, own)
    rows.sort(key=lambda r: r["dp_rank"])
    if [r["dp_rank"] for r in rows] != list(range(size)) or len(
        {r["endpoint"] for r in rows}
    ) != size:
        raise ValueError("incomplete or duplicate Rust DP listener directory")
    return rows
