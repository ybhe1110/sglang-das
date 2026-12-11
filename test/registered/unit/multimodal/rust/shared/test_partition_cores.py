"""``rust_server.config._partition_cores``: the pool cores must
be a *bounded* slice of this rank's allowed cores, not the whole remainder —
sibling TP ranks share the NUMA node, so an unbounded mask lets MM preprocessing
bursts preempt a sibling's CUDA-launch thread (measured: ~20 ms of ViT wall time
per image request on TP4). Pure computation, so no Rust extension needed."""

import unittest
from contextlib import ExitStack
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.runtime_context import get_context  # noqa: E402
from sglang.srt.rust_server.config import (  # noqa: E402
    _listener_cores,
    _partition_cores,
)

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def partition(node_cores, **kwargs):
    with patch("os.sched_getaffinity", return_value=set(node_cores), create=True):
        return _partition_cores(**kwargs)


class TestPartitionCores(CustomTestCase):
    def setUp(self):
        super().setUp()
        overrides = ExitStack()
        self.addCleanup(overrides.close)
        overrides.enter_context(
            get_context().override_server_args(
                tokenizer_worker_num=1,
                detokenizer_worker_num=1,
                rust_chat_prepare_workers=None,
                rust_tokenizer_workers=None,
            )
        )
        overrides.enter_context(envs.SGLANG_RUST_UTILITY_WORKERS.override(1))

    def test_pool_is_bounded_not_the_node_remainder(self):
        # A 120-core NUMA node shared with sibling TP ranks: the pools must
        # NOT get cores 2..119.
        launch, pool = partition(range(120), mm_workers=8)
        self.assertEqual(launch, [0, 1])
        self.assertEqual(pool, list(range(2, 16)))  # MM budget + two utility lanes

    def test_budget_scales_with_mm_workers_with_a_floor(self):
        _, pool_text = partition(range(120), mm_workers=0)
        _, pool_mm = partition(range(120), mm_workers=16)
        self.assertEqual(len(pool_text), 11)  # disjoint text pools + two utility lanes
        self.assertEqual(len(pool_mm), 22)

    def test_independent_pools_expand_budget_without_using_launch_cores(self):
        with get_context().override_server_args(
            rust_chat_prepare_workers=4,
            rust_tokenizer_workers=6,
            detokenizer_worker_num=2,
        ):
            launch, pool = partition(range(120))
            self.assertEqual(launch, [0, 1])
            self.assertEqual(pool, list(range(2, 22)))
            # A tight cpuset remains fenced; Rust shares only these frontend CPUs.
            self.assertEqual(partition(range(8)), ([0, 1], list(range(2, 8))))

    def test_small_allowance_degrades_gracefully(self):
        # Fewer allowed cores than the budget: take what exists after the
        # launch reserve, never raise.
        launch, pool = partition(range(6), mm_workers=8)
        self.assertEqual(launch, [0])  # min(2, 6 // 4) == 1
        self.assertEqual(pool, list(range(1, 6)))
        # Below the split threshold: unpinned.
        self.assertEqual(partition(range(3), mm_workers=8), ([0], [1, 2]))
        self.assertEqual(partition(range(1)), (None, None))

    def test_dp8_partitions_do_not_overlap_or_use_sibling_scheduler_cores(self):
        used = set()
        for rank in range(8):
            launch, pool = partition(range(96), local_rank=rank, local_world_size=8)
            current = set(launch + pool)
            self.assertTrue(current)
            self.assertFalse(used & current)
            self.assertFalse(set(launch) & set(pool))
            self.assertTrue(current <= set(range(96)))
            used.update(current)
        with self.assertRaisesRegex(ValueError, "two allowed CPUs"):
            partition(range(8), local_rank=0, local_world_size=8)

    def test_partial_affinity_masks_and_numa_ownership_are_process_independent(self):
        # Slicing each rank's own sorted mask would give both ranks CPU 2.
        first = _listener_cores([0, 1, 2, 3, 4, 5], 0, 2)
        second = _listener_cores([1, 2, 3, 4, 5, 6], 1, 2)
        self.assertFalse(set(first) & set(second))
        with patch("pathlib.Path.read_text", side_effect=lambda *args: "0-15"):
            owners = [
                _listener_cores(list(range(16)), rank, 8, [0] * 8) for rank in range(8)
            ]
        self.assertEqual(len(set().union(*map(set, owners))), 16)
        self.assertEqual(sum(map(len, owners)), 16)

    def test_tokenizer_eight_expands_budget_without_expanding_http_workers(self):
        with get_context().override_server_args(tokenizer_worker_num=8):
            launch, pool = partition(range(120))
            self.assertEqual(
                len(pool), 25
            )  # API 4 + prep 8 + encode 8 + detok 1 + TM 2 + utility 2
            self.assertFalse(set(launch) & set(pool))

    def test_launch_and_pool_cores_are_disjoint(self):
        launch, pool = partition(range(32), mm_workers=8)
        self.assertFalse(set(launch) & set(pool))


if __name__ == "__main__":
    unittest.main()
