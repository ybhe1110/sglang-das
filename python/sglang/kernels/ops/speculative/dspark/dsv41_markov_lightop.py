"""Graph-safe adapters for LightOp's native DSV4.1 FP8 Markov kernels."""


def has_dsv41_lightop_markov(
    *, tile_rows=128, packed_argmax=False, packed_merge=False, k_stage=256
):
    """Check the loaded extension, not just wrappers from a newer checkout."""
    try:
        from lightop import op
        from lightop import sampling
    except ImportError:
        return False
    available = all(
        callable(getattr(module, name, None))
        for module in (op, sampling)
        for name in (
            "dsv41_markov_fp8_partials",
            "dsv41_markov_compact_partials",
            "dsv41_markov_merge_partials",
        )
    )
    if not available or tile_rows not in (64, 128) or k_stage not in (64, 256):
        return False

    required = []
    if tile_rows != 128:
        required.append(("dsv41_markov_fp8_partials", "tile_rows"))
    if packed_argmax:
        required.append(("dsv41_markov_fp8_partials", "packed_argmax"))
    if k_stage != 256:
        required.append(("dsv41_markov_fp8_partials", "k_stage"))
    if packed_merge:
        required.append(("dsv41_markov_merge_partials", "packed_argmax"))
    if not required:
        return True

    # Python files and the extension can be upgraded separately. Check both:
    # an old wrapper rejects tile_rows, and an old binary lacks the argument.
    from inspect import Parameter, signature

    for name, argument in required:
        try:
            parameter = signature(getattr(sampling, name)).parameters.get(argument)
        except (TypeError, ValueError):
            return False
        if (
            parameter is None
            or parameter.kind
            not in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
            or argument not in (getattr(op, name).__doc__ or "")
        ):
            return False
    return True


def dsv41_markov_fp8_native_partials(
    base,
    prev,
    embedding,
    embedding_scale,
    weight,
    weight_scale,
    *,
    vocab_start,
    vocab_size,
    out,
    tile_rows=128,
    packed_argmax=False,
    k_stage=256,
):
    """Write 64/128-wide score/ID-bit candidates using gfx938 native FP8 MMAC."""
    from lightop.sampling import dsv41_markov_fp8_partials

    # Preserve calls to old Python wrappers when using the default tile.
    tile_options = {"tile_rows": tile_rows} if tile_rows != 128 else {}
    if packed_argmax:
        tile_options["packed_argmax"] = True
    if k_stage != 256:
        tile_options["k_stage"] = k_stage
    dsv41_markov_fp8_partials(
        base,
        prev,
        embedding,
        embedding_scale,
        weight,
        weight_scale,
        vocab_start=vocab_start,
        vocab_size=vocab_size,
        out=out,
        **tile_options,
    )


def dsv41_compact_markov_native_partials(partials, *, out):
    """Keep the existing 4096-wide TP payload without Triton launches."""
    from lightop.sampling import dsv41_markov_compact_partials

    dsv41_markov_compact_partials(partials, out=out)


def merge_sharded_greedy_native_partials(
    partials, *, rows, world_size, out, packed_argmax=False
):
    """Write the winner directly to a strided int64 token column."""
    from lightop.sampling import dsv41_markov_merge_partials

    merge_options = {"packed_argmax": True} if packed_argmax else {}
    return dsv41_markov_merge_partials(
        partials, rows=rows, world_size=world_size, out=out, **merge_options
    )
