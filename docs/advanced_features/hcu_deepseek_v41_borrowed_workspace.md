# DeepSeek V4.1 CP8/EP8 borrowed workspace

These optional paths borrow the BF16 storage already reserved by the HCU normal
MoE Graph implementation. They do not reserve another arena or change expert
weights, quantization, routing, or GEMM row counts.

```bash
export SGLANG_DV41_NORMAL_MOE_GRAPH=graph
export SGLANG_DV41_NORMAL_MOE_MAX_M=2048
export SGLANG_DV41_NORMAL_MOE_RESERVE_MAX_M=2048
export SGLANG_DV41_NORMAL_MOE_FALLBACK_REUSE=1
export SGLANG_DV41_CP_GATHER_REUSE_MOE_ARENA=1
```

Both reuse switches default to off. An unavailable, active, undersized, aliased,
or incompatible arena falls back to the original allocation. Borrowing is
disabled during outer graph capture. Use the existing normal MoE Graph
requirements and buffer configuration when reserving its arena.

- The normal-mode HCU W4A8 fallback reuses one BF16 buffer for scatter input,
  gate/up output, and down output in that order. Quantized activations and scales
  remain separate. Gather writes a private output before releasing the borrow.
- Equal-share, round-robin CP can gather into the arena and run the compressor
  projection before releasing it. The projection result remains private. This
  path excludes CP-v2, TBO, symmetric allocation, and bounded-tail gather indices.
- The existing 4096-row local compressor projection retains priority. Reuse of a
  gather-first buffer does not replace that communication optimization.

The arena is exclusive on the host. Uses on different streams wait on a GPU
completion event; storage must not escape its context. Capacity checks preserve
the original fallback for larger or skewed expert distributions. Reducing
temporary allocation does not establish an end-to-end throughput improvement;
measure the original workload with matching KV capacity and graph coverage.

## Validation and profiling limitation

On the tested gfx936/80-CU CP8/EP8 configuration, the original complete serving
benchmark and the full GSM8K (1319) and HumanEval (164) runs completed without
request errors. Eight-rank tests cover exact outputs, native CP gather, private
return storage, capacity fallback, and reuse on non-default streams.

CPU/GPU profiling of active MoE Graph shapes remains a known limitation:
additional 16K profiling reproduced a failure after trace export. This has not
been established as a workspace-reuse defect or fixed by this change. The reuse
paths remain opt-in; successful unprofiled serving does not establish profiling
safety. The full 32K local-projection path keeps its existing allocation order.
