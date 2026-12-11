# DeepSeek V4.1 normal MoE Graph on HCU

This optional path captures normal-mode MoE work during CP8 Prefill on
gfx936 devices with 80 CUs. It calls the original model router, shared experts
and SBO hooks. Fixed-capacity `dispatch_scatter` and `combine_gather` replace
the host-count dispatch, expert scatter and gather inside that call.

The default is off. This path requires the HCU DeepGEMM W4A8 HIPC backend,
the vendor DeepEP fused APIs and LightOp's expert activation/quantization.
It does not select the MegaMoE backend.

## Configuration

Set the variables before importing SGLang:

```bash
export SGLANG_USE_W4A8_CONTIGUOUS_HIPC=1
export SGLANG_USE_W4A8_MASKED_HIPC=1
export SGLANG_DV41_NORMAL_MOE_GRAPH=graph
export SGLANG_DV41_NORMAL_MOE_MAX_M=2048
export SGLANG_DV41_NORMAL_MOE_RESERVE_MAX_M=2048
export SGLANG_DV41_NORMAL_MOE_MULTI_REQUEST=1
export SGLANG_DV41_NORMAL_MOE_BUCKETED=1
export SGLANG_DV41_NORMAL_MOE_TAIL_MULTI=1
```

Use CP8/EP8, `--moe-runner-backend deep_gemm`,
`--moe-a2a-backend deepep`, `--deepep-mode auto`, and disable TBO and dynamic
EPLB. Static expert placement remains supported. `MAX_M` counts local rows:
4096 local rows normally correspond to a full 32768-token CP8 chunk. The
2048-row configuration keeps larger inputs on the original MoE path. Start
with this smaller arena when using DSPARK on 64 GiB devices; enabling the
4096-row path requires additional activation headroom and long-input testing.

For 4096 local rows, use an explicitly enlarged DeepEP NVL configuration:

```json
{
  "normal_dispatch": {
    "num_sms": 24,
    "num_max_nvl_chunked_send_tokens": 6,
    "num_max_nvl_chunked_recv_tokens": 512,
    "num_max_rdma_chunked_send_tokens": 6,
    "num_max_rdma_chunked_recv_tokens": 128
  },
  "normal_combine": {
    "num_sms": 24,
    "num_max_nvl_chunked_send_tokens": 4,
    "num_max_nvl_chunked_recv_tokens": 512,
    "num_max_rdma_chunked_send_tokens": 6,
    "num_max_rdma_chunked_recv_tokens": 128
  }
}
```

Pass the JSON file with `--deepep-config`. The default receive capacity of 256
does not cover this fused 4096-row gather. The reservation hook checks capacity
before workers enter a collective.

## Memory and lifetime

The worst-case workspace covers every source token routing all six experts to
one EP rank. Expert segments use 128-row alignment for the installed HIPC
mode 1006. Using 64-row alignment with that mode can leave valid rows unwritten.

The workspace is reserved in the post-load precompile hook before KV capacity
planning. It requires approximately 2.9 GiB per device at `MAX_M=4096`, in
addition to communication buffers, per-shape input/result tensors and Graph
intermediates. Preserve sufficient activation headroom for DSPARK auxiliary
outputs; increasing the static memory fraction does not create free VRAM.
`MAX_M=2048` with the same reserved limit halves the arena. Larger MoE inputs
then retain the original path; the attention chunk can remain 32768 tokens.

Captures share one private Graph pool across layers and shapes. Their inputs
and returned results live outside the pool, and no intermediate may escape a
capture. The arena requires sequential use. Returning to ordinary host-count
dispatch waits for the preceding fixed-capacity writer before resetting the
mapped counters.

Unsupported inputs retain the original model path. This includes image batches,
hash/next-token layers, dynamic EPLB, TBO, unsupported expert layouts and outer
Graph capture. A dispatcher already using low latency retains that path. The
existing bounded-tail LL Graph controls remain separate.

## Validation

For acceptance, additionally set:

```bash
export SGLANG_DV41_NORMAL_MOE_VERIFY_CALLS=1
export SGLANG_DV41_NORMAL_MOE_AUDIT_DIR=/path/to/graph-audit
```

Each new capture checks replay against fixed-capacity eager output. With
`VERIFY_CALLS=1`, the first replay is also checked bitwise against the original
host-count model path, including the router, shared experts and merge. Successful
audits contain `passed: true`; a saved failure tensor is not a passing capture.
Keep verification disabled for production throughput measurements.

Run the CPU and HCU regressions:

```bash
python3 -m pytest -q test/registered/unit/models/test_deepseek_v41_normal_moe_graph.py
python3 -m pytest -q test/registered/kernels/moe/test_dsv41_normal_graph_hcu.py
```

Validate mixed input sizes and requests on all eight ranks, then run the original
serving benchmark and full accuracy datasets. First capture includes warmup,
synchronization and compilation, so measure throughput after warmup.
