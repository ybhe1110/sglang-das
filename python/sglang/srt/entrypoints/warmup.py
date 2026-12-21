from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, List

import numpy as np
import torch
import torch.distributed as dist
import tqdm

from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.runtime_context import (
    get_disagg,
    get_parallel,
    get_platform,
    get_schedule,
    get_serving,
)

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__file__)

_warmup_registry = {}
HCU_PREFILL_WARMUP_PREFIX = "HCU_PREFILL_WARMUP_"


def hcu_prefill_warmup_tokens(owner) -> int:
    """Resolve the logical budget on the scheduler, before HTTP startup."""
    if (
        get_disagg().disaggregation_mode != "prefill"
        or get_serving().skip_server_warmup
        or get_parallel().nnodes != 1
        or get_parallel().attn_cp_size != 8
        or not get_platform().is_hcu
    ):
        return 0
    model = owner.model_config
    if getattr(getattr(model, "hf_text_config", None), "model_type", None) not in (
        "deepseek_v41",
        "deepseek_v41_text",
    ):
        return 0

    requested = envs.SGLANG_HCU_PREFILL_WARMUP_TOKENS.get()
    if requested == 0:
        return 0
    if model.vocab_size <= 0:
        raise ValueError("Prefill warmup requires a positive vocabulary size")
    schedule = get_schedule()
    chunk = getattr(owner, "chunked_prefill_size", schedule.chunked_prefill_size)
    batch_limit = schedule.max_prefill_tokens
    # The per-request limit is already bounded by effective logical KV
    # capacity. Also reserve scheduler pages and speculative forward positions.
    max_input = getattr(owner, "max_req_input_len", None) or model.context_len
    reserve = getattr(owner, "spec_context_reserve", 0)
    limit = min(
        max_input - 1,
        getattr(owner, "max_req_len", model.context_len - 1) - reserve - 2,
        (getattr(owner, "max_total_num_tokens", None) or max_input)
        - 2 * (schedule.page_size or 1),
    )
    if chunk and chunk > 0:
        # Exercise an intermediate full chunk as well as the final chunk.
        auto = min(chunk, batch_limit, 32768) * 2
    else:
        limit = min(limit, batch_limit)
        auto = min(batch_limit, 32768)
    if requested == -1:
        return max(0, min(auto, limit))
    if not 0 < requested <= limit:
        raise ValueError(
            f"SGLANG_HCU_PREFILL_WARMUP_TOKENS={requested} is invalid for "
            f"this scheduler (-1, 0, or 1..{max(0, limit)})"
        )
    return requested


def _warmup_headroom(group, tokens: int, *, allow_skip: bool) -> int:
    """Every CP rank must agree before any rank enters a model collective."""
    floor = envs.SGLANG_HCU_PREFILL_WARMUP_MIN_FREE_MIB.get()
    try:
        free, _ = torch.cuda.mem_get_info(group.device)
        free_mib = int(free) // (1 << 20)
    except Exception:
        # Even a failed HIP query must take part in the CPU collective.
        logger.exception("Unable to measure HCU prefill warmup headroom")
        free_mib = -1
    samples = [None] * group.world_size
    dist.all_gather_object(
        samples, (tokens, floor, allow_skip, free_mib), group=group.cpu_group
    )
    if floor <= 0 or any(sample[:3] != (tokens, floor, allow_skip) for sample in samples):
        raise RuntimeError(f"Invalid or inconsistent CP warmup configuration: {samples}")
    rank, minimum = min(enumerate(s[3] for s in samples), key=lambda pair: pair[1])
    logger.info(
        "HCU prefill warmup tokens=%d free_mib=%s floor_mib=%d",
        tokens,
        [s[3] for s in samples],
        floor,
    )
    if minimum < 0:
        raise RuntimeError("Unable to measure HCU prefill warmup memory on all CP ranks")
    if minimum < floor:
        reason = (
            f"Insufficient HCU warmup headroom on CP rank {rank}: "
            f"{minimum} MiB free, require {floor} MiB"
        )
        if allow_skip:
            logger.warning("%s, skipping automatic long prefill warmup", reason)
            return 0
        raise RuntimeError(reason)
    return tokens


def plan_hcu_prefill_warmup(scheduler) -> int:
    tokens = hcu_prefill_warmup_tokens(scheduler)
    if not tokens:
        return 0
    return _warmup_headroom(
        scheduler.attn_cp_group,
        tokens,
        allow_skip=envs.SGLANG_HCU_PREFILL_WARMUP_TOKENS.get() == -1,
    )


def check_hcu_prefill_warmup(scheduler, req):
    # Only the startup request gets a second check after PD setup and the
    # short forward. Never start kernels if headroom has since fallen.
    if req.bootstrap_host != FAKE_BOOTSTRAP_HOST or not req.rid.startswith(
        HCU_PREFILL_WARMUP_PREFIX
    ):
        return
    tokens = scheduler.prefill_warmup_tokens
    if len(req.input_ids) != tokens:
        raise RuntimeError("HCU prefill warmup input length changed during preparation")
    _warmup_headroom(scheduler.attn_cp_group, tokens, allow_skip=False)
    scheduler._prefill_warmup_pending = False


def warmup(name: str):
    def decorator(fn):
        _warmup_registry[name] = fn
        return fn

    return decorator


async def execute_warmups(
    disaggregation_mode: str,
    warmup_names: List[str],
    tokenizer_manager: TokenizerManager,
):
    for warmup_name in warmup_names:
        if warmup_name not in _warmup_registry:
            logger.warning(f"Could not find custom warmup {warmup_name}")
            continue
        logger.info(f"Running warmup {warmup_name}")
        await _warmup_registry[warmup_name](disaggregation_mode, tokenizer_manager)


@warmup("whisper_autodetect")
async def whisper_autodetect(
    disaggregation_mode: str, tokenizer_manager: TokenizerManager
):
    """Pre-compile the xgrammar FSM for both Whisper auto-detect regexes.

    The first request that uses each structured-generation regex incurs a
    ~15-20s compilation cost. xgrammar caches compiled grammars by the
    exact regex string, so we warm both the notimestamps and timestamps
    variants here — otherwise the first ``language=None +
    timestamp_granularities`` request would still pay the full spike.
    """
    # A short silent audio encoded as base64 WAV (0.1s, 16kHz, mono) —
    # soundfile produces the WAV header + PCM data from a list of floats.
    import base64
    import io

    import soundfile as sf

    from sglang.srt.entrypoints.openai.transcription_adapters.whisper import (
        FUSED_AUTODETECT_FLAG,
        WHISPER_AUTODETECT_REGEX,
        WHISPER_AUTODETECT_TS_REGEX,
    )

    sr, dur = 16000, 0.1
    n = int(sr * dur)
    buf = io.BytesIO()
    sf.write(buf, [0.0] * n, sr, format="WAV")
    audio_b64 = base64.b64encode(buf.getvalue()).decode()
    audio_data_uri = f"data:audio/wav;base64,{audio_b64}"

    for variant_name, regex in (
        ("notimestamps", WHISPER_AUTODETECT_REGEX),
        ("timestamps", WHISPER_AUTODETECT_TS_REGEX),
    ):
        logger.info(
            "Compiling Whisper auto-detect regex FSM (%s, one-time, ~15-20s)...",
            variant_name,
        )
        req = GenerateReqInput(
            text="",
            audio_data=audio_data_uri,
            sampling_params={
                "max_new_tokens": 4,
                "temperature": 0,
                "regex": regex,
                "skip_special_tokens": False,
                "spaces_between_special_tokens": False,
                FUSED_AUTODETECT_FLAG: True,
            },
            modalities=["audio"],
        )
        # PD prefill servers assert req.bootstrap_room is not None in the
        # default follow_bootstrap_room scheduler; the fake values match
        # what the voice_chat warmup uses for the same reason.
        if disaggregation_mode != "null":
            req.bootstrap_room = 0
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        # Drain the generator so the FSM is fully installed and any
        # downstream exception surfaces instead of being swallowed after
        # the first yield.
        async for _ in tokenizer_manager.generate_request(req, None):
            pass
    logger.info("Whisper auto-detect regex FSMs compiled.")


@warmup("voice_chat")
async def voice_chat(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    # this warms up the fused_moe triton kernels and caches them
    # if we don't do this we break real time inference for voice chat
    for i in tqdm.trange(1, 512):
        size = i * 4
        generate_req_input = GenerateReqInput(
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 30,
                "temperature": 0.8,
                "stop_token_ids": [1],
                "min_p": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        await tokenizer_manager.generate_request(generate_req_input, None).__anext__()


@warmup("prefill_shapes")
async def prefill_shapes(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    """Warmup Triton kernels across a wide range of prefill seq_lens (up to 32K).

    Uses power-of-2 sizes plus intermediate points to cover the shape space
    that fused_moe, attention extend, and other Triton kernels may encounter.
    """
    page_size = 64
    sizes = set()
    base = 64
    while base <= 32768:
        sizes.add(base)
        mid = base * 3 // 2
        mid = (mid + page_size - 1) // page_size * page_size
        if mid <= 32768:
            sizes.add(mid)
        base *= 2
    sizes = sorted(sizes)

    for size in tqdm.tqdm(sizes, desc="Warmup prefill shapes (up to 32K)"):
        generate_req_input = GenerateReqInput(
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 1,
                "temperature": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        await tokenizer_manager.generate_request(generate_req_input, None).__anext__()


@warmup("prefill_input_shapes")
async def prefill_input_shapes(
    disaggregation_mode: str, tokenizer_manager: TokenizerManager
):
    """Run caller-configured input-length warmup requests before serving traffic."""
    server_args = getattr(tokenizer_manager, "server_args", None)
    raw_lengths = os.getenv(
        "SGLANG_PREFILL_WARMUP_INPUT_LENS",
        "32,96,192,384,768,4096,8192,16384,24576",
    )
    if not raw_lengths.strip():
        return
    try:
        input_lengths = list(
            dict.fromkeys(
                int(value.strip()) for value in raw_lengths.split(",") if value.strip()
            )
        )
    except ValueError as exc:
        raise ValueError(
            "SGLANG_PREFILL_WARMUP_INPUT_LENS must be a comma-separated "
            f"list of positive integers, got {raw_lengths!r}."
        ) from exc

    if not input_lengths or any(length <= 0 for length in input_lengths):
        raise ValueError(
            "SGLANG_PREFILL_WARMUP_INPUT_LENS must contain positive lengths, "
            f"got {raw_lengths!r}."
        )

    chunk_size = getattr(server_args, "chunked_prefill_size", None)
    if chunk_size and chunk_size > 0:
        skipped = [length for length in input_lengths if length > chunk_size]
        input_lengths = [length for length in input_lengths if length <= chunk_size]
        if skipped:
            logger.warning(
                "Skipping warmup lengths > chunked_prefill_size=%s: %s",
                chunk_size,
                skipped,
            )
    if not input_lengths:
        logger.warning("No warmup lengths remain after chunk-size filtering")
        return

    for input_length in input_lengths:
        request = GenerateReqInput(
            input_ids=[1] * input_length,
            sampling_params={"max_new_tokens": 1, "temperature": 0.0},
        )
        if disaggregation_mode != "null":
            request.bootstrap_room = 0
            request.bootstrap_host = FAKE_BOOTSTRAP_HOST

        generator = tokenizer_manager.generate_request(request, None)
        try:
            async for _ in generator:
                pass
        finally:
            await generator.aclose()

        flush_result = await tokenizer_manager.flush_cache(timeout_s=30)
        if not flush_result.success:
            logger.warning(
                "Could not flush cache after warmup length %s: %s",
                input_length,
                flush_result.message,
            )
