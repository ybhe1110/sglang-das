"""Humming N32 compute for the HCU W4A8 DeepSeek-V4.1 MoE."""

import torch

from sglang.srt.environ import envs


def use_humming_w4a8() -> bool:
    if not envs.SGLANG_ENABLE_HUMMING_MOE.get():
        return False
    backend = envs.SGLANG_HCU_W4A8_MOE_GEMM_BACKEND.get()
    if backend not in ("humming", "megamoe"):
        raise ValueError(f"Unknown HCU W4A8 MoE GEMM backend: {backend}")
    return backend == "humming"


def pack_humming_w4a8_spark(weight: torch.Tensor) -> torch.Tensor:
    from humming.jit.hip import device_arch, launch
    from humming.tune.hcu import hcu_heuristics_map

    experts, n, packed_k = weight.shape
    k = 2 * packed_k
    policy = hcu_heuristics_map[device_arch(weight.device)]
    if not policy.supports_w4a8_n32(experts, n, k):
        raise ValueError(f"Unsupported Humming W4A8 N32 weight shape: {(experts, n, k)}")
    # Spark uses high-nibble-first signed INT4. The Humming packer takes
    # low-nibble-first offset-binary INT4 words.
    spark = weight.view(torch.uint8)
    words = (((spark << 4) | (spark >> 4)) ^ 0x88).view(torch.int32)
    packed = words.new_empty(words.shape)
    launch("w4a8_n32", "humming_pack_n32", "ppiii", weight.device,
           words, packed, experts, n, k)
    return packed


def humming_w4a8_gemm(inputs, input_scale, weights, output, layout, *, masked, expected_m=0):
    from humming.ops.hip_w4a8 import hip_w4a8_gemm

    weight, weight_scale = weights
    return hip_w4a8_gemm(
        inputs, weight, input_scale, weight_scale,
        expert_layout=layout,
        gemm_type="grouped_masked" if masked else "grouped_contiguous",
        outputs=output,
        weight_format="mmac_n32",
        valid_shape_m=expected_m,
    )


def humming_w4a8_masked_moe(inputs, scales, l1, l2, counts, expected_m, swiglu_limit):
    from lightop import fuse_silu_mul_clamp_quant_ep, fuse_silu_mul_quant_ep

    experts, capacity, _ = inputs.shape
    gate_up = inputs.new_empty((experts, capacity, l1[0].shape[-2]), dtype=torch.bfloat16)
    humming_w4a8_gemm(inputs, scales, l1, gate_up, counts, masked=True, expected_m=expected_m)
    if swiglu_limit is None:
        activation, activation_scales = fuse_silu_mul_quant_ep(
            gate_up, tokens_per_expert=counts, expect_m=expected_m
        )
    else:
        activation, activation_scales = fuse_silu_mul_clamp_quant_ep(
            input=gate_up, limit=swiglu_limit, mask_m=counts, expect_m=expected_m
        )
    del gate_up
    output = inputs.new_empty((experts, capacity, l2[0].shape[-2]), dtype=torch.bfloat16)
    return humming_w4a8_gemm(
        activation, activation_scales, l2, output, counts, masked=True, expected_m=expected_m,
    )
