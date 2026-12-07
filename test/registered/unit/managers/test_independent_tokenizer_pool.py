"""Independent fast-tokenizer state and real TokenizerManager offload routing."""

import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.utils.independent_tokenizer_pool import IndependentTokenizerPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, stage="base-a", runner_config="cpu")


def make_tokenizer():
    backend = Tokenizer(
        WordLevel({"[UNK]": 0, "[PAD]": 1, "one": 2, "two": 3}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    )


class TestIndependentTokenizerPool(CustomTestCase):
    def test_real_fast_tokenizers_have_independent_padding_and_truncation(self):
        tokenizer = make_tokenizer()
        cases = [
            (["one two one", "two"], dict(padding=True)),
            (["one two one two", "one"], dict(truncation=True, max_length=2)),
            (["one", "two one"], dict(padding="max_length", max_length=6)),
        ] * 8
        expected = [dict(tokenizer(text, **kwargs)) for text, kwargs in cases]
        original = PreTrainedTokenizerFast.__call__
        for workers in (2, 4):
            with self.subTest(workers=workers):
                pool = IndependentTokenizerPool(tokenizer, workers)
                barrier, lock = threading.Barrier(workers), threading.Lock()
                seen_threads, seen_tokenizers = set(), set()

                def tracked(instance, *args, **kwargs):
                    with lock:
                        first = threading.get_ident() not in seen_threads
                        seen_threads.add(threading.get_ident())
                        seen_tokenizers.add(id(instance))
                    if first:
                        barrier.wait(timeout=10)
                    return original(instance, *args, **kwargs)

                try:
                    with patch.object(PreTrainedTokenizerFast, "__call__", tracked):
                        futures = [
                            pool.executor.submit(pool.encode, text, **kwargs)
                            for text, kwargs in cases
                        ]
                        actual = [dict(f.result(timeout=15)) for f in futures]
                    self.assertEqual(actual, expected)
                    self.assertEqual(len(seen_threads), workers)
                    self.assertEqual(len(seen_tokenizers), workers)
                    self.assertNotIn(id(tokenizer), seen_tokenizers)
                    self.assertEqual(dict(tokenizer(cases[0][0], **cases[0][1])), expected[0])
                finally:
                    pool.shutdown()

    def test_manager_routes_only_direct_text_calls_to_the_pool(self):
        manager = TokenizerManager.__new__(TokenizerManager)
        manager.tokenizer = make_tokenizer()
        manager.tokenizer_offload_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="shared_tokenizer_test"
        )
        manager.text_tokenizer_pool = IndependentTokenizerPool(manager.tokenizer, 2)
        timing = {}

        async def run():
            text = await manager.run_tokenizer_offload(
                manager.tokenizer, ["one two"], _tokenization_timing=timing
            )
            other = await manager.run_tokenizer_offload(
                lambda: threading.current_thread().name
            )
            return text, other

        try:
            with patch.object(
                manager.text_tokenizer_pool,
                "encode",
                wraps=manager.text_tokenizer_pool.encode,
            ) as encode:
                text, other = asyncio.run(run())
            encode.assert_called_once_with(["one two"])
            self.assertEqual(text["input_ids"], [[2, 3]])
            self.assertTrue(other.startswith("shared_tokenizer_test"))
            self.assertLessEqual(timing["queue_entry"], timing["exec_start"])
            self.assertLessEqual(timing["exec_start"], timing["exec_finish"])
        finally:
            manager.text_tokenizer_pool.shutdown()
            manager.tokenizer_offload_executor.shutdown(wait=True)

    def test_disabled_offload_keeps_inline_behavior(self):
        manager = TokenizerManager.__new__(TokenizerManager)
        manager.tokenizer = make_tokenizer()
        manager.tokenizer_offload_executor = None
        result = asyncio.run(manager.run_tokenizer_offload(lambda: 7))
        self.assertEqual(result, 7)

    def test_rejects_shared_slow_tokenizer_and_invalid_worker_counts(self):
        with self.assertRaises(ValueError):
            IndependentTokenizerPool(object(), 2)
        tokenizer = make_tokenizer()
        for workers in (0, 1, 3, 8):
            with self.subTest(workers=workers), self.assertRaises(ValueError):
                IndependentTokenizerPool(tokenizer, workers)


if __name__ == "__main__":
    unittest.main()
