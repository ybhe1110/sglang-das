"""Snapshot the actual Mooncake key layout once, before the Rust listener starts."""

import json
import logging

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


def _pool_keys(store, linker, pool_name, transfer):
    """Mirror MooncakeStore.batch_exists and its hybrid component keys."""
    if linker is None and pool_name == "kv":
        if store.mem_pool_host.kv_buffer is None:
            return []
        if store.is_mla_backend:
            return [f"_{store.mla_suffix}_k"]
        ranks = store.mha_suffix if store.should_split_heads else [store.mha_suffix]
        return [f"_{rank}_{part}" for rank in ranks for part in ("k", "v")]
    keys, multiplier = store._get_hybrid_page_component_keys(
        [""], transfer(name=pool_name)
    )
    if not keys or len(keys) != multiplier:
        raise ValueError("Incomplete Mooncake pool layout")
    return keys


def _window(name, spec, linker, swa, page, groups):
    sources = getattr(getattr(linker, "pool_group", None), "sources", {})
    source = sources.get(name, spec.indices_from_pool if spec else name)
    policy = (
        spec.hit_policy.value
        if spec and linker is None
        else ("trailing_pages" if source in ("swa", "mamba") else "all_pages")
    )
    if policy == "all_pages":
        return 0
    if policy != "trailing_pages" or groups != 1:
        raise ValueError("Unsupported Mooncake hit policy")
    if source == "mamba":
        return 1
    if source == "swa" and swa is not None:
        window = (
            (swa.sliding_window_size + page - 1) // page
            if linker is not None
            else swa.full_window_pages
        )
        if window > 0:
            return window
    raise ValueError("Unsupported Mooncake trailing window")


def _layout(cache, store, linker, page, transfer):
    groups = getattr(linker, "storage_group_pages", 1)
    if page <= 0 or groups not in (1, 2, 4):
        raise ValueError("Invalid Mooncake page geometry")
    specs = {s.pool_name: s for s in getattr(cache, "sidecar_pool_specs", ())}
    swa = next(
        (v for k, v in getattr(cache, "components", {}).items() if k.name == "SWA"),
        None,
    )
    (prefix,) = store._tag_keys([""])
    pools = []
    names = list(store.registered_pools)
    if linker is None and "kv" not in names:
        names.append("kv")
    for name in names:
        window = _window(name, specs.get(name), linker, swa, page, groups)
        for suffix in _pool_keys(store, linker, name, transfer):
            pools.append((prefix, suffix, window))
    if not pools:
        raise ValueError("No physical Mooncake pools")
    core = getattr(cache, "tree_core", cache)
    # A single Master can still isolate tenants. Never put this ID on the wire.
    tenant = getattr(getattr(store, "config", None), "tenant_id", "default")
    return (page, groups, bool(getattr(core, "is_eagle", False)), tenant), pools


def _local(scheduler):
    from sglang.srt.mem_cache.hicache_storage import PoolTransfer
    from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore

    cache = scheduler.tree_cache
    linker = getattr(getattr(cache, "linker", None), "cache_linker", None)
    if linker is None:
        store = getattr(
            getattr(cache, "cache_controller", None), "storage_backend", None
        )
    else:
        store = getattr(linker, "storage", None)
    if not isinstance(store, MooncakeStore):
        return None, None
    page = _logical_page(cache, store, linker)
    return _layout(cache, store, linker, page, PoolTransfer), store.store.batch_is_exist


def _logical_page(cache, store, linker):
    # DCP widens a *hash* page. Storage grouping instead takes the last hash
    # of several logical pages, so multiplying group_pages would change keys.
    page = cache.page_size
    controller = getattr(cache, "cache_controller", None)
    logical = getattr(getattr(store, "storage_config", None), "logical_page_size", None)
    if (
        not isinstance(page, int)
        or page <= 0
        or getattr(controller, "page_size", page) != page
        or (logical is not None and logical != page)
        or (getattr(store, "dcp_size", 1) > 1 and logical is None)
    ):
        raise ValueError("Inconsistent Mooncake logical page size")
    width = page * getattr(linker, "storage_group_pages", 1)
    if getattr(linker, "storage_page_size", width) != width:
        raise ValueError("Inconsistent Mooncake storage group size")
    return page


def _merge(layouts):
    if not layouts or any(layout is None for layout in layouts):
        return None
    geometry, _ = layouts[0]
    if any(other != geometry for other, _ in layouts):
        return None
    page, groups, bigram, _tenant = geometry
    # Replicated MLA ranks can produce the same key. Sharded pools must all exist.
    pools = sorted({pool for _, entries in layouts for pool in entries})
    if not pools or len(pools) > 512:
        return None
    return json.dumps(
        {
            "page_size": page,
            "group_pages": groups,
            "bigram": bigram,
            "pools": [{"prefix": p, "suffix": s, "window": w} for p, s, w in pools],
        }
    )


def _candidate(scheduler):
    from sglang.srt.runtime_context import get_disagg, get_exec

    role = get_disagg().disaggregation_mode
    if role == "decode":
        return (role, None, None), None
    budget = envs.SGLANG_MOONCAKE_PREQUERY_TIMEOUT_MS
    timeout = budget.get()
    if not budget.is_set():
        timeout = 50
    if timeout is None or not 1 <= timeout <= 1000:
        raise ValueError("Invalid Mooncake prequery timeout")
    # Scheduler appends the live EP size to extra_key after admission.
    if get_exec().moe.elastic_ep_backend is not None:
        return (role, timeout, None), None
    layout, client = _local(scheduler)
    return (role, timeout, layout), client


def _gather(scheduler, candidate):
    # All ranks of a Rust replica take the same collectives, even if this
    # rank's optional feature is off, its config is invalid or its store failed.
    records = [candidate]
    groups = [
        getattr(scheduler, "attn_cp_group", None),
        getattr(scheduler, "attn_tp_group", None),
    ]
    if any(group is None for group in groups):
        groups = [getattr(scheduler, "tp_group", None)]
    for group in [*groups, getattr(scheduler, "pp_group", None)]:
        if group is not None and group.world_size > 1:
            records = [
                entry for part in group.all_gather_object(records) for entry in part
            ]
    return records


def prepare(scheduler):
    """Return no extension when off, an unavailable probe, or a live client.

    Called once on every Rust scheduler rank. Only listener ranks pass the
    result to PyO3. Never exchange Python store handles across ranks.
    """
    candidate, client = None, None
    if envs.SGLANG_ENABLE_MOONCAKE_PREQUERY.get():
        try:
            candidate, client = _candidate(scheduler)
        except Exception as exc:
            logger.warning(
                "Mooncake prequery unavailable locally (%s)", type(exc).__name__
            )
            candidate = ("invalid", None, None)
    records = _gather(scheduler, candidate)
    if all(record is None for record in records):
        return None

    unavailable = ("", None, 50)
    if candidate is None or any(r is None or r[:2] != candidate[:2] for r in records):
        logger.warning("Mooncake prequery disabled for inconsistent rank settings")
        return unavailable
    role, timeout, _ = candidate
    if role == "decode":
        return unavailable
    config = _merge([r[2] for r in records])
    if config is None:
        logger.warning("Mooncake prequery unavailable for this tenant or cache layout")
        return unavailable
    return config, client, timeout
