"""Prefill admission and READY. Only the scheduler decides when to notify D."""

from __future__ import annotations

import logging

from sglang.srt.disaggregation.utils import (
    FAKE_BOOTSTRAP_HOST,
    all_reduce_min_flags,
    is_aborted,
)
from sglang.srt.runtime_context import get_memory, get_parallel

logger = logging.getLogger(__name__)


def prefill_rank(manager) -> int:
    # Exactly the DP key used by PUT /route, including system DP.
    return (
        manager.attn_dp_rank if manager.system_dp_size == 1 else manager.system_dp_rank
    )


def real_request(req) -> bool:
    return (
        req.bootstrap_room is not None
        and req.bootstrap_host != FAKE_BOOTSTRAP_HOST
        and not is_aborted(req)
    )


def can_start_locally(queue, req) -> bool:
    """Cache/hidden state that must be allocated by D needs queue-time READY."""
    if queue._requires_pd_hidden_transfer(req):
        return False
    scheduler = queue.scheduler
    if not scheduler.enable_hierarchical_cache:
        return True
    memory = get_memory()
    if memory.hicache_write_policy == "write_back":
        return memory.hicache_storage_backend is None
    if memory.hicache_write_policy != "write_through" or (
        memory.hicache_storage_backend is not None
        and memory.hicache_host_memory_mode != "buffer_only"
    ):
        return False
    return not scheduler.tree_cache.supports_mamba() and (
        req.swa_branching_seqlen is None
        or req.swa_branching_seqlen <= req.kv.cache_protected_len
    )


def _reject_ready(req) -> None:
    req.prefill_ready_failed = True
    # A chunk checkpoint can run before the previous forward result is
    # consumed. Do not let an outstanding one-shot insertion override this.
    req.skip_radix_cache_insert = True
    req.allow_radix_cache_insert_once = False
    if not getattr(req, "external_kv_sender_abort_requested", False):
        try:
            req.disagg_kv_sender.abort()
        except Exception:
            # A local transport exception must not strand peers in the vote.
            # The ordered abort path will retry before releasing the source.
            logger.exception("Failed to abort rejected READY sender for %s", req.rid)
        else:
            req.external_kv_sender_abort_requested = True


def notify_once(scheduler, req) -> None:
    if req.prefill_ready_failed:
        # A request waiting for bootstrap resources has no forward result
        # yet. Retry a failed sender abort here, never the one-shot READY.
        _reject_ready(req)
        return
    if not req.stream or req.prefill_ready_sent or not real_request(req):
        return
    parallel = get_parallel()
    if parallel.pp_rank or parallel.attn_tp_rank or parallel.attn_cp_rank:
        return
    manager = req.disagg_kv_sender.kv_mgr
    rank = prefill_rank(manager)
    # A direct V2 listener serves its own registry. HTTP v1 uses the
    # configured node-local port. Ingress has checked the supplied port.
    port = req.bootstrap_port or manager.bootstrap_port
    if scheduler.rust_server is not None:
        try:
            accepted = scheduler.rust_server.server.push_prefill_ready(
                req.rid, req.bootstrap_room, req.bootstrap_host, port, rank
            )
        except Exception:
            logger.exception("Could not publish READY for %s", req.rid)
            accepted = False
        if not accepted:
            # A cancelled, mismatched or closed one-shot cannot be retried.
            # Nothing in the callback may free a row owned by a forward.
            _reject_ready(req)
            logger.warning(
                "READY rejected for rid=%s room=%s P rank=%s",
                req.rid,
                req.bootstrap_room,
                rank,
            )
            return
    else:
        from sglang.srt.managers.io_struct import PrefillReadyOutput

        output = PrefillReadyOutput(
            rid=req.rid,
            bootstrap_room=req.bootstrap_room,
            bootstrap_host=req.bootstrap_host,
            bootstrap_port=port,
            disagg_prefill_dp_rank=rank,
        )
        scheduler.ipc_channels.send_to_tokenizer.send_output(output, req)
    # Preserve across KV retraction and subsequent re-admission.
    req.prefill_ready_sent = True


def before_forward(scheduler, batch, mode: str) -> None:
    if not batch.forward_mode.is_extend_without_speculative():
        return
    for req in batch.reqs:
        if mode == "end" and req.extend_end != len(req.full_untruncated_fill_ids):
            continue
        notify_once(scheduler, req)

    # In start mode a chunk checkpoint can precede forward result handling.
    # In end mode just use the result-time vote, after hidden-state writes.
    if mode != "start":
        return
    if scheduler.attn_cp_cpu_group is None and scheduler.attn_tp_cpu_group is None:
        return
    # Requests that already completed the rank-wide READY vote with ok=True
    # never emit READY again; skip the redundant collective on later chunks.
    unsynced = [
        req for req in batch.reqs if not getattr(req, "prefill_ready_synced", False)
    ]
    if not unsynced:
        return
    accepted = all_reduce_min_flags(
        [int(not req.prefill_ready_failed) for req in unsynced],
        scheduler.attn_cp_cpu_group,
        scheduler.attn_tp_cpu_group,
        request_ids=[req.rid for req in unsynced],
    )
    for req, ok in zip(unsynced, accepted, strict=True):
        if ok:
            req.prefill_ready_synced = True
        else:
            _reject_ready(req)
