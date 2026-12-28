"""Opt-in compact CPU protocol for PD hidden-layer metadata."""

from threading import local

import torch
import torch.distributed as dist

_CAPACITY = 64
_scratch = local()


def gather_pd_capture_layers(layer_ids, group):
    # Do not share mutable storage between scheduler threads. Only the group
    # size affects the buffer layout. The blocking collective finishes before reuse.
    world = dist.get_world_size(group)
    if getattr(_scratch, "world", None) != world:
        _scratch.send = torch.empty(_CAPACITY + 1, dtype=torch.int64, device="cpu")
        _scratch.received = [torch.empty_like(_scratch.send) for _ in range(world)]
        _scratch.world = world
    send, received = _scratch.send, _scratch.received
    values = layer_ids or []
    send.zero_()
    supported = len(values) <= _CAPACITY and all(
        type(x) is int and -(1 << 63) <= x < (1 << 63) for x in values
    )
    send[0] = len(values) if supported else -1
    if supported and values:
        send[1 : len(values) + 1] = torch.tensor(values, dtype=torch.int64, device="cpu")
    dist.all_gather(received, send, group=group)
    if any(int(x[0]) < 0 for x in received):
        result = [None] * world
        dist.all_gather_object(result, layer_ids, group=group)
        return result
    # Empty None/[] both mean no requested capture, matching the caller's
    # truthiness filter. Preserve the caller's local value when all are empty.
    return [x[1 : int(x[0]) + 1].tolist() for x in received]
