"""Warm a routed PD deployment and probe its schedulers during streaming.

Pass an OpenAI base URL ending in /v1, a P listener URL, and the base D
listener URL (rank zero). Only the routed request receives the API key.
Run this on an isolated deployment before starting a benchmark.
"""

import argparse
import asyncio
import json
import math
import os
import statistics
import time
from urllib.parse import urlsplit

import aiohttp


async def generate(session, args, index, streaming):
    # Vary input length and prefix without warming on benchmark questions.
    values = " ".join(str((index * 37 + i * 13) % 997) for i in range(120 + index % 90))
    prompt = (
        f"Task {index}. Write a Python function finding a longest increasing "
        "subsequence in O(n log n). Include reconstruction and tests. "
        f"Sample input: {values}"
    )
    fields = dict(
        model=args.model,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=args.max_tokens,
        temperature=1.0,
        top_p=0.95,
        reasoning_effort="high",
        chat_template_kwargs={"thinking": True},
    )
    key = os.getenv("API_KEY") or os.getenv("OPENAI_KEY") or "EMPTY"
    start = time.monotonic()
    first = None
    tokens = 0
    async with session.post(
        args.base_url.rstrip("/") + "/chat/completions",
        json=fields,
        headers={"Authorization": f"Bearer {key}"},
        allow_redirects=False,
    ) as r:
        r.raise_for_status()
        async for line in r.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                if first is None or tokens <= 0:
                    raise RuntimeError("No generated text or missing token accounting")
                return first, tokens
            payload = json.loads(data)
            if payload.get("error"):
                raise RuntimeError("Error in SSE response")
            for choice in payload.get("choices") or []:
                delta = choice.get("delta") or {}
                if first is None and (
                    delta.get("content") or delta.get("reasoning_content")
                ):
                    first = time.monotonic() - start
                    streaming.set()
            tokens = (payload.get("usage") or {}).get("completion_tokens") or tokens
    raise RuntimeError("Incomplete generation stream")


async def snapshot(session, url, rank, size):
    async with session.get(url + "/v1/loads", timeout=8) as r:
        r.raise_for_status()
        data = await r.json()
        if data["global_dp_rank"] != rank or data["global_dp_size"] != size:
            raise RuntimeError(f"Unexpected DP topology for {url}")
        return data["loads"][0]["timestamp"]


async def probe(session, url):
    start = time.monotonic()
    async with session.get(url, timeout=60, allow_redirects=False) as r:
        if r.status != 200:
            raise RuntimeError(f"{url}: HTTP {r.status}")
        return time.monotonic() - start


async def main(args):
    d = urlsplit(args.decode)
    if not d.hostname or not d.port or d.path not in ("", "/"):
        raise ValueError("--decode requires the rank-zero scheme, host and port")
    listeners = [(args.prefill.rstrip("/"), 0, 1)] + [
        (f"{d.scheme}://{d.hostname}:{d.port + i}", i, args.dp) for i in range(args.dp)
    ]
    timeout = aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(
        timeout=timeout, connector=aiohttp.TCPConnector(limit=0)
    ) as session:

        async def loads():
            return await asyncio.gather(*(snapshot(session, *x) for x in listeners))

        offset = 0
        for size in args.stages:
            before = await loads()
            start = time.monotonic()
            streaming = asyncio.Event()
            tasks = [
                asyncio.create_task(generate(session, args, offset + i, streaming))
                for i in range(size)
            ]
            offset += size
            checks = []
            pending = asyncio.gather(*tasks)
            first_delta = asyncio.create_task(streaming.wait())
            try:
                if size >= args.dp:
                    # Start checks on a real token, not during connection setup.
                    await asyncio.wait(
                        [first_delta, pending], return_when=asyncio.FIRST_COMPLETED
                    )
                    while not pending.done():
                        checks.extend(
                            await asyncio.gather(
                                *(
                                    probe(session, base + path)
                                    for base, _, _ in listeners
                                    for path in ("/health", "/health_generate")
                                )
                            )
                        )
                        await asyncio.wait([pending], timeout=1)
                results = await pending
            finally:
                for task in [first_delta, *tasks]:
                    task.cancel()
                await asyncio.gather(
                    first_delta, pending, *tasks, return_exceptions=True
                )
            ttft = sorted(t for t, _ in results)
            after = await loads()
            stale = [
                url for (url, _, _), a, b in zip(listeners, before, after) if b <= a
            ]
            print(
                json.dumps(
                    dict(
                        concurrency=size,
                        streams=len(results),
                        output_tokens=sum(n for _, n in results),
                        ttft_median_s=round(statistics.median(ttft), 3),
                        ttft_p95_s=round(ttft[math.ceil(size * 0.95) - 1], 3),
                        probes=len(checks),
                        probe_max_s=round(max(checks, default=0), 3),
                        stale=stale,
                        seconds=round(time.monotonic() - start, 2),
                    )
                ),
                flush=True,
            )
            if size >= args.dp and (stale or not checks):
                raise RuntimeError("Missing concurrent probes or stalled load samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prefill", required=True)
    parser.add_argument("--decode", required=True)
    parser.add_argument("--dp", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--stages", type=int, nargs="+", default=[1, 8, 32, 64, 64])
    args = parser.parse_args()
    if min(args.stages + [args.dp, args.max_tokens]) < 1:
        parser.error("Batch size, DP count and token limit must be positive")
    asyncio.run(main(args))
