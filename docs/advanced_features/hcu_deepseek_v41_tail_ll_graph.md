# DeepSeek V4.1 bounded-tail Low-Latency Graph on HCU

The existing `HcuDSV41TailGraphRunner` already implements local MoE Graph
capture for the bounded Prefill tail. Reuse that runner rather than adding the
donor's second tail runner. Attention and tail selection remain outside this
local MoE graph; this does not enable a graph for the entire Prefill forward.

## Configuration

Use the HCU DeepGEMM W4A8 HIPC backend, CP8/EP8, bounded SWA replay, DeepEP
`auto`, and TBO disabled. `normal` cannot switch to the LL dispatcher. The
normal-mode frontend remains available for larger Prefill work.

```bash
export SGLANG_USE_W4A8_CONTIGUOUS_HIPC=1
export SGLANG_USE_W4A8_MASKED_HIPC=1
source examples/runtime/deepseek_v41_hcu_tail_ll.env
```

Set these before importing SGLang and launch with
`--moe-runner-backend deep_gemm --moe-a2a-backend deepep --deepep-mode auto`
and `--enable-decoder-swa-bounded-replay`. Keep the normal MoE Graph settings
separate, as described in `hcu_deepseek_v41_normal_moe_graph.md`.

The tested preset sets `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=16`.
This is a **process-wide** LL capacity, including speculative-model dispatchers;
it is not a per-layer override. The model's bounded-tail eligibility and the
dispatcher's capacity checks still apply. A larger tail that exceeds capacity
retains normal dispatch rather than being truncated. Leave Decode capacity
unchanged in its separate process. Validate other model, batch, and speculative
configurations before reusing this capacity.

## Recorded validation

On gfx936/80-CU CP8/EP8 with DSPARK block size 5, normal Graph maximum 2048
local rows, chunk size 32768, and the same KV limits, the original complete
40-point serving benchmark completed. GSM8K used all 1319 cases (97.04%) and
HumanEval all 164 (96.34%), with zero request errors. A fixed 32K input matched
its LL eager output token and Top20 log probabilities exactly across capture
and replay. These are recorded results for that configuration, not a universal
throughput guarantee or a numerical comparison between normal and LL combine.

CPU/GPU profiling with active MoE Graphs remains a known limitation: a request
failure or stall can occur after trace export. Similar failures were also
observed with tail LL disabled. This preset does not fix or establish the cause
of that issue; successful unprofiled benchmark and accuracy runs do not establish
profiling safety. Both tail switches retain their source defaults of off.
