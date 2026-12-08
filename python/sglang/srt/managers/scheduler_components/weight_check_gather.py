"""Collect checksums only among ranks that received the same control request."""

import torch.distributed as dist


def gather_weight_checksums(payload, groups):
    records = [payload]
    for group in groups:
        size = dist.get_world_size(group=group)
        if size > 1:
            gathered = [None] * size
            dist.all_gather_object(gathered, records, group=group)
            records = [record for part in gathered for record in part]
    # CP then TP gathering interleaves ranks; preserve the original TP ordering
    # so the public per-engine digest is unchanged for identical weights.
    records.sort(key=lambda record: record["parallelism_info"][0]["rank"])
    return records
