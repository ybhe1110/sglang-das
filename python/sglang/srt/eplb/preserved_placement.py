"""Keep the zero-redundancy numerical groups when placing extra experts."""

import torch


def preserve_base_experts(base, replicated, logical_count, ep_size):
    base = base.detach().to(device="cpu", dtype=torch.int64)
    replicated = replicated.detach().to(device="cpu", dtype=torch.int64)
    counts = logical_count.detach().to(device="cpu", dtype=torch.float64)
    if counts.ndim == 3:
        counts = counts.sum(0)
    layers, logical_experts = base.shape
    if logical_experts % ep_size or replicated.shape[1] % ep_size:
        raise ValueError("Expert counts must be divisible by EP size")
    if counts.shape != base.shape or replicated.shape[0] != layers:
        raise ValueError("Placement and load shapes must match")
    if not torch.equal(
        base.sort(1).values, torch.arange(logical_experts).expand_as(base)
    ):
        raise ValueError(
            "The reference placement must contain each logical expert once"
        )
    local = logical_experts // ep_size
    extra_per_rank = (replicated.shape[1] - logical_experts) // ep_size
    physical_layers, references = [], []
    for layer in range(layers):
        replicas = torch.bincount(replicated[layer], minlength=logical_experts).tolist()
        if len(replicas) != logical_experts or min(replicas) < 1:
            raise ValueError("Replicated placement must cover all logical experts")
        original = base[layer].reshape(ep_size, local).tolist()
        load = [
            sum(float(counts[layer, e]) / replicas[e] for e in row) for row in original
        ]
        added = [[] for _ in range(ep_size)]
        extras = [e for e, n in enumerate(replicas) for _ in range(n - 1)]
        extras.sort(key=lambda e: float(counts[layer, e]) / replicas[e], reverse=True)
        for expert in extras:
            available = [
                rank for rank in range(ep_size) if len(added[rank]) < extra_per_rank
            ]
            unique = [
                rank
                for rank in available
                if expert not in original[rank] and expert not in added[rank]
            ]
            rank = min(unique or available, key=lambda r: (load[r], r))
            added[rank].append(expert)
            load[rank] += float(counts[layer, expert]) / replicas[expert]
        physical_layers.append(
            torch.tensor(
                [e for rank in range(ep_size) for e in original[rank] + added[rank]]
            )
        )
        reference = torch.empty(logical_experts, dtype=torch.int32)
        reference.scatter_(
            0, base[layer], torch.arange(logical_experts, dtype=torch.int32) // local
        )
        references.append(reference)
    return torch.stack(physical_layers), torch.stack(references)
