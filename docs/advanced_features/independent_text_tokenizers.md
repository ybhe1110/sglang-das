# Independent text tokenizer workers

The text offload path can use two or four independent copies of a Fast
tokenizer. Each worker owns one copy, so concurrent requests do not modify
the same padding or truncation state. Requests are not batched together.

Set these variables before starting SGLang:

```bash
export SGLANG_ENABLE_TOKENIZER_OFFLOAD=1
export SGLANG_HCU_TEXT_TOKENIZER_WORKERS=2
```

The worker default is `1`, which preserves the original single-thread
offload behavior. Values `2` and `4` require a Fast tokenizer and disabled
dynamic tokenizer batching. Other worker counts are rejected.

Only direct text-tokenizer calls use the independent pool. Other offloaded
functions retain their original executor, and inline execution remains
unchanged when offload is disabled. Per-request tokenization timing follows
the executor that actually performs the work.

This option does not affect benchmarks that send pre-tokenized `input_ids`.
Evaluate string-request latency and full dataset accuracy separately.

Run the state-isolation and manager-routing tests with:

```bash
python3 -m pytest -q test/registered/unit/managers/test_independent_tokenizer_pool.py
```
