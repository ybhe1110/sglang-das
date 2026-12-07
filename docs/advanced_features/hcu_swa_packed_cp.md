# Packed SWA transport for HCU CP8 Prefill

Set `SGLANG_DV41_SWA_PACKED_CP=1` before startup to communicate the native
quantized SWA cache bytes instead of the BF16 KV input. The default is off.
The existing Norm/RoPE/quantization kernel and persistent cache format stay
unchanged: each token carries 584 bytes rather than 1024 bytes through CP
AllGather, including the transport scale padding.

The measured fast path is limited to 4096 local rows (a full 32K CP8 chunk),
BF16 input, V4 cache layout and 256-token pages. Small inputs, bounded tails,
request-window and permuted layouts, BF16/uniform-FP8 caches and outer Graph
capture retain the original materialization path.

All ranks participate in AllGather. With LayerSplit, only the layer owner
writes persistent SWA cache; other ranks read staging through the existing
prefetch lifecycle. Scratch storage carries no validity across forwards.

Validate exact native cache bytes, restarted RoPE positions, non-contiguous
inputs, non-owner writes and non-default streams with:

```bash
python3 -m pytest -q test/registered/kernels/attention/test_dsv41_swa_packed_cp_hcu.py
```

Operator-chain timings do not establish an end-to-end improvement. Run the
original serving benchmark and full accuracy datasets after enabling the path.
