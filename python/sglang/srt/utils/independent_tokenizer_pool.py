"""Opt-in per-thread fast tokenizers; requests are never batched together."""

import copy
import threading
from concurrent.futures import ThreadPoolExecutor


class IndependentTokenizerPool:
    def __init__(self, tokenizer, workers, thread_initializer=None):
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("Independent tokenizer pool requires a fast tokenizer")
        if workers not in (2, 4):
            raise ValueError("Independent tokenizer pool supports 2 or 4 workers")
        # Copy before accepting work. Never mutate or concurrently encode through
        # the main tokenizer used by multimodal and chat-template processing.
        self._copies = [copy.deepcopy(tokenizer) for _ in range(workers)]
        self._local = threading.local()
        self._lock = threading.Lock()
        self._thread_initializer = thread_initializer
        self.executor = ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="text_tokenizer",
            initializer=self._initialize_thread,
        )

    def _initialize_thread(self):
        if self._thread_initializer is not None:
            self._thread_initializer()
        with self._lock:
            self._local.tokenizer = self._copies.pop()

    def encode(self, *args, **kwargs):
        return self._local.tokenizer(*args, **kwargs)

    def shutdown(self):
        self.executor.shutdown(wait=True)
