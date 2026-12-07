# SPDX-License-Identifier: Apache-2.0
"""Avoid an unneeded decode after a known terminal, single-token prefill.

Optional HCU serving switch. This drains a real pending result, never
fabricates a sampled token or advances a request's cache accounting. Regular
decode, speculative execution, chunked prefill and Attention DP use the
original scheduler. TP/CP ranks process the same request list."""

import os

from sglang.srt.environ import envs
from sglang.srt.utils import is_hcu

UNIFIED_PREFILL = is_hcu() and envs.SGLANG_HCU_DSV41_UNIFIED_PREFILL.get()
ENABLED = UNIFIED_PREFILL
WHOLE_BATCH = UNIFIED_PREFILL


def keep_complete_terminal_batch(adder, candidate):
    """Defer a partial extra request after complete single-token requests.

    A mixed complete/partial batch cannot use should_drain(). Its completed
    requests can then occupy running slots until the prefill queue empties.
    Stop admission before the partial extra request; the first long request
    still uses ordinary chunking, so this never prevents forward progress.
    This only selects the batch: it does not alter KV or result accounting.
    """
    from sglang.srt.runtime_context import get_disagg

    # PD Prefill processes completed requests in its transfer loop and never
    # calls should_drain(). Keep its ordinary mixed chunk admission so a short
    # final chunk can share the compute budget with the next request.
    if (
        not ENABLED
        or not WHOLE_BATCH
        or get_disagg().disaggregation_mode == "prefill"
        or not adder.can_run_list
        or adder.new_chunked_req is not None
        or adder.dllm_config is not None
    ):
        return False
    if any(
        req.extend_end != len(req.full_untruncated_fill_ids)
        for req in adder.can_run_list
    ):
        return False
    # Selection can defer new work while the previous middle result is pending.
    # Result draining below still requires every middle result to be consumed.
    return all(
        req.sampling_params.max_new_tokens == 1
        and not req.output_ids
        and not req.is_retracted
        and not req.finished()
        and getattr(req, "beam_group", None) is None
        for req in (*adder.can_run_list, candidate)
    )


def should_drain(scheduler):
    if not ENABLED or not scheduler.is_generation or scheduler.attn_dp_enabled:
        return False
    if not scheduler.spec_algorithm.is_none():
        return False
    last = scheduler.last_batch
    pending = scheduler.result_queue
    if last is None or len(pending) != 1:
        return False
    batch, result = pending[0]
    if (
        not batch.forward_mode.is_extend_without_speculative()
        or batch.chunked_req is not None
        or last.chunked_req is not None
        or not batch.reqs
        or not result.has_sampled_token_ids
    ):
        return False
    return all(
        req.sampling_params.max_new_tokens == 1
        and len(req.output_ids) == 0
        and req.inflight_middle_chunks <= 0
        and not req.is_retracted
        and not req.finished()
        and getattr(req, "beam_group", None) is None
        for req in batch.reqs
    )
