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
from sglang.srt.rust_server.config import _partition_cores  # noqa: E402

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
                rust_prompt_prepare_workers=None,
                rust_http_workers=None,
            )
        )
        overrides.enter_context(envs.SGLANG_RUST_UTILITY_WORKERS.override(1))
        overrides.enter_context(envs.SGLANG_RUST_PREPARED_CHAT_CONFIG.override(""))

    def test_pool_is_bounded_not_the_node_remainder(self):
        # A 120-core NUMA node shared with sibling TP ranks: the pools must
        # NOT get cores 2..119.
        launch, pool = partition(range(120), mm_workers=8)
        self.assertEqual(launch, [0, 1])
        self.assertEqual(pool, list(range(2, 16)))  # MM budget + two utility lanes

    def test_budget_scales_with_mm_workers_with_a_floor(self):
        _, pool_text = partition(range(120), mm_workers=0)
        _, pool_mm = partition(range(120), mm_workers=16)
        self.assertEqual(len(pool_text), 11)  # independent text pools and two lanes
        self.assertEqual(len(pool_mm), 22)

    def test_prompt_cores_are_reserved_only_for_enabled_listeners(self):
        with get_context().override_server_args(
            rust_http_workers=4,
            rust_chat_prepare_workers=8,
            rust_tokenizer_workers=2,
            rust_prompt_prepare_workers=8,
            rust_prompt_prepare_capacity=64,
        ):
            launch, disabled = partition(range(96))
            self.assertEqual(len(disabled), 19)
            with envs.SGLANG_RUST_PREPARED_CHAT_CONFIG.override("/test/profile.json"):
                _, enabled = partition(range(96))
                self.assertEqual(len(enabled), 27)
                self.assertFalse(set(launch) & set(enabled))
                self.assertEqual(partition(range(8)), ([0, 1], list(range(2, 8))))

    def test_small_allowance_degrades_gracefully(self):
        # Fewer allowed cores than the budget: take what exists after the
        # launch reserve, never raise.
        launch, pool = partition(range(6), mm_workers=8)
        self.assertEqual(launch, [0])  # min(2, 6 // 4) == 1
        self.assertEqual(pool, list(range(1, 6)))
        self.assertEqual(partition(range(3), mm_workers=8), ([0], [1, 2]))
        self.assertEqual(partition(range(1)), (None, None))

    def test_dp_listeners_never_share_frontend_or_scheduler_cores(self):
        """Identical inherited affinity must not pin every DP frontend together."""
        used = set()
        for rank in range(8):
            launch, pool = partition(range(96), local_rank=rank, local_world_size=8)
            self.assertTrue(launch)
            self.assertTrue(pool)
            self.assertFalse(set(launch) & set(pool))
            current = set(launch + pool)
            self.assertFalse(used & current)
            self.assertTrue(current <= set(range(96)))
            used.update(current)
        with self.assertRaisesRegex(ValueError, "two allowed CPUs"):
            partition(range(8), local_rank=0, local_world_size=8)

    def test_partially_overlapping_cpuset_has_consistent_ownership(self):
        """Rank-local list offsets must not assign a CPU to two listeners."""
        masks = [set(range(6)), set(range(1, 7))]
        partitions = [
            partition(mask, local_rank=rank, local_world_size=2)
            for rank, mask in enumerate(masks)
        ]
        first, second = [set(launch + pool) for launch, pool in partitions]
        self.assertFalse(first & second)
        self.assertTrue(first <= masks[0])
        self.assertTrue(second <= masks[1])

    def test_numa_ownership_uses_node_cpu_order_inside_allowed_mask(self):
        """Sparse CPU IDs and multiple NUMA nodes still give each peer a share."""
        nodes = [0, 1, 0, 1]
        masks = [{0, 2, 4, 6, 8, 10, 12, 14}, set(range(1, 16, 2))]
        cpulists = {"node0": "0,2,4,6,8,10,12,14", "node1": "1,3,5,7,9,11,13,15"}
        used = set()
        with patch(
            "pathlib.Path.read_text",
            autospec=True,
            side_effect=lambda path: cpulists[path.parent.name],
        ):
            for rank, node in enumerate(nodes):
                launch, pool = partition(
                    masks[node], local_rank=rank, local_world_size=4, numa_nodes=nodes
                )
                current = set(launch + pool)
                self.assertTrue(launch)
                self.assertTrue(pool)
                self.assertTrue(current <= masks[node])
                self.assertFalse(used & current)
                used.update(current)
        self.assertEqual(used, set(range(16)))

    def test_launch_and_pool_cores_are_disjoint(self):
        launch, pool = partition(range(32), mm_workers=8)
        self.assertFalse(set(launch) & set(pool))


if __name__ == "__main__":
    unittest.main()
