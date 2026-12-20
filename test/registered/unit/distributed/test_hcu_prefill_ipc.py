"""Regress the CP8 first-full-chunk OOM without a HIP device or a server."""

import json
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import torch

from sglang.srt.distributed.device_communicators import hcu_prefill_ipc as ipc
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import SparsePrefillWorkspace
from sglang.srt.mem_cache.cp_cache_layer_split.staging import StagingBufferManager
from sglang.srt.utils import hcu_prefill_memory as memory
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

MIB = 1 << 20


class Group:
    world_size = 8
    rank_in_group = 5
    device = torch.device("meta")

    def __init__(self):
        self.device_group = object()
        self.cpu_group = object()


class TestPrefillIpc(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.stack = stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(ipc._CP_BUFFERS, clear=True))
        stack.enter_context(patch.dict(ipc._CP_COMPRESSOR_BUFFERS, clear=True))
        stack.enter_context(patch.object(memory, "trace", None))
        for flag in (
            envs.SGLANG_HCU_PREFILL_CP_IPC_GATHER,
            envs.SGLANG_HCU_PREFILL_CP_IPC_PEER_SYNC,
            envs.SGLANG_HCU_PREFILL_CP_IPC_DOUBLE_BUFFER,
            envs.SGLANG_DSV41_PREFILL_DSPARK_AUX_IPC,
            envs.SGLANG_OPT_DSV41_CP_LOCAL_COMPRESSOR_PROJECTION,
            envs.SGLANG_DSV41_PREFILL_COMPRESSOR_BF16_IPC,
        ):
            stack.enter_context(flag.override(True))
        self.group = Group()
        self.allocations = []
        self.transfers = []
        self.free = 40 * MIB

        def allocate(
            device_group, size, device, *, control_group, peer_sync, double_buffer
        ):
            self.assertIs(device_group, self.group.device_group)
            self.assertIs(control_group, self.group.cpu_group)
            self.assertEqual(device, self.group.device)
            storage = size * (2 if peer_sync and double_buffer else 1)
            if self.free < storage:
                raise RuntimeError("HIP status 2")
            self.free -= storage
            self.allocations.append(storage)

            def gather(dst, src, **kwargs):
                self.transfers.append((dst.nbytes, src.nbytes, kwargs))

            return SimpleNamespace(all_gather=gather)

        stack.enter_context(
            patch.dict(
                "sys.modules",
                {"lightop.communication": SimpleNamespace(IpcPeerBuffer=allocate)},
            )
        )

    def prepare(self, dspark=True, round_robin=True):
        ipc.prepare_prefill_ipc(self.group, dspark=dspark, round_robin=round_robin)

    def _size_pool(
        self,
        *,
        mode="prefill",
        draft=False,
        hcu=True,
        nodes=1,
        cp=8,
        model="deepseek_v41",
    ):
        from sglang.srt.layers.attention.dsa import utils as dsa
        from sglang.srt.model_executor import model_runner as mr

        class SizingReached(Exception):
            pass

        at_sizing = []

        def configure(**kwargs):
            at_sizing.append(tuple(self.allocations))
            raise SizingReached

        runner = SimpleNamespace(
            is_draft_worker=draft,
            server_args=SimpleNamespace(disaggregation_mode=mode, nnodes=nodes),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type=model)
            ),
            spec_algorithm=SimpleNamespace(is_dspark=lambda: True),
            init_kv_cache_configurator=lambda: None,
            kv_cache_configurator=SimpleNamespace(configure=configure),
            pre_model_load_memory=63,
        )
        parallel = SimpleNamespace(
            attn_cp_size=cp, attn_cp_group=self.group, tp_rank=self.group.rank_in_group
        )
        with (
            patch.object(mr, "get_parallel", return_value=parallel),
            patch.object(mr, "is_hcu", return_value=hcu),
            patch.object(dsa, "is_dsa_prefill_cp_round_robin_split", return_value=True),
            envs.SGLANG_LOG_HCU_PREFILL_MEMORY.override(False),
            self.assertRaises(SizingReached),
        ):
            mr.ModelRunner.alloc_memory_pool(runner)
        return at_sizing[0]

    def test_rank_order_before_kv_sizing(self):
        for rank in range(8):
            with self.subTest(rank=rank):
                self.group = Group()
                self.group.rank_in_group = rank
                self.free = 40 * MIB
                self.allocations.clear()
                self.assertEqual(self._size_pool(), (8 * MIB, 16 * MIB, 16 * MIB))
                self.assertIn(self.group, ipc._CP_COMPRESSOR_BUFFERS)

    def test_no_ipc_for_unrelated_runners(self):
        for kwargs in (
            dict(mode="decode"),
            dict(draft=True),
            dict(hcu=False),
            dict(nodes=2),
            dict(cp=4),
            dict(model="deepseek_v4"),
        ):
            with self.subTest(**kwargs):
                self.assertEqual(self._size_pool(**kwargs), ())
        self.assertEqual(self.free, 40 * MIB)

    def test_first_full_chunk_under_pressure(self):
        """Once KV sizing has consumed the remaining space, no new HIP IPC is possible."""
        self.prepare()
        self.assertEqual(self.allocations, [8 * MIB, 16 * MIB, 16 * MIB])
        self.assertEqual(self.free, 0)
        self.prepare()
        values = torch.empty((4096, 1024), device="meta", dtype=torch.bfloat16)
        for _ in range(2):
            output = ipc.gather_prefill_compressor_bf16_as_fp32(self.group, values)
            self.assertEqual(output.shape, (32768, 1024))
            self.assertEqual(output.dtype, torch.float32)
        transfer = (
            128 * MIB,
            8 * MIB,
            dict(block=4096, row_words=512, expand_bf16=True),
        )
        self.assertEqual(self.transfers, [transfer, transfer])
        self.assertEqual(self.allocations, [8 * MIB, 16 * MIB, 16 * MIB])

    def test_gather_and_aux_reuse_separate_slots(self):
        self.prepare()
        x = torch.empty((4, 128), device="meta", dtype=torch.bfloat16)
        out = torch.empty((32, 128), device="meta", dtype=torch.bfloat16)
        with (
            patch.object(
                torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            for aux in (False, True):
                self.assertTrue(
                    ipc.try_prefill_ipc_all_gather(
                        self.group,
                        out,
                        x,
                        interleave=True,
                        peer_sync=True,
                        double_buffer=True,
                        draft_aux=aux,
                    )
                )
        self.assertEqual(self.transfers, [(8192, 1024, {"row_words": 64})] * 2)
        self.assertEqual(len(self.allocations), 3)

    def test_no_inference_time_handle_exchange(self):
        self.free = 0
        values = torch.empty((4096, 1024), device="meta", dtype=torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, "not prepared"):
            ipc.gather_prefill_compressor_bf16_as_fp32(self.group, values)

    def test_disabled_and_distinct_buffers(self):
        self.group.world_size = 4
        self.prepare()
        self.assertEqual(self.allocations, [])
        self.group.world_size = 8
        with envs.SGLANG_HCU_PREFILL_CP_IPC_GATHER.override(False):
            self.prepare(dspark=False)
            self.assertEqual(self.allocations, [])
            self.prepare()
        self.assertEqual(self.allocations, [16 * MIB])
        with envs.SGLANG_DSV41_PREFILL_COMPRESSOR_BF16_IPC.override(False):
            self.prepare()
        self.prepare(round_robin=False)
        with envs.SGLANG_OPT_DSV41_CP_LOCAL_COMPRESSOR_PROJECTION.override(False):
            self.prepare()
        self.assertEqual(self.allocations, [16 * MIB, 8 * MIB])
        self.assertNotIn(self.group, ipc._CP_COMPRESSOR_BUFFERS)

    def test_failure_prevents_partial_compressor_publication(self):
        self.free = 8 * MIB
        with self.assertLogs(ipc.logger, "ERROR") as logs:
            with self.assertRaisesRegex(RuntimeError, "HIP status 2"):
                self.prepare()
        self.assertIn("cp_rank=5", logs.output[0])
        self.assertNotIn(self.group, ipc._CP_COMPRESSOR_BUFFERS)
        self.assertEqual(self.transfers, [])

    def test_distinct_groups_and_wrong_projection_size(self):
        self.prepare(dspark=False)
        with self.assertRaises(ValueError):
            ipc.gather_prefill_compressor_bf16_as_fp32(
                self.group,
                torch.empty((4097, 1024), device="meta", dtype=torch.bfloat16),
            )
        self.free = 24 * MIB
        self.group = Group()
        self.prepare(dspark=False)
        self.assertEqual(self.free, 0)
        self.assertEqual(len(ipc._CP_COMPRESSOR_BUFFERS), 2)


class TestPrefillMemory(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.stack = stack = ExitStack()
        self.addCleanup(stack.close)
        self.addCleanup(memory.logger.setLevel, memory.logger.level)
        stack.enter_context(
            patch.object(memory, "_pci_id", return_value="0000:03:00.0")
        )
        stack.enter_context(
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)
        )
        self.mem_info = stack.enter_context(
            patch.object(
                torch.cuda, "mem_get_info", return_value=(500 * MIB, 65520 * MIB)
            )
        )
        self.stats = {
            "reserved_bytes.all.current": 60000 * MIB,
            "active_bytes.all.current": 55500 * MIB,
            "allocated_bytes.all.current": 55000 * MIB,
            "num_alloc_retries": 0,
        }
        stack.enter_context(
            patch.object(torch.cuda, "memory_stats", return_value=self.stats)
        )
        self.trace = memory.PrefillMemoryTrace(Group(), 5)
        stack.enter_context(patch.object(memory, "trace", self.trace))

    def test_rank_attribution_retry_and_error(self):
        batch = SimpleNamespace(
            batch_size=1, input_ids=torch.empty(32768, device="meta")
        )
        with self.assertLogs(memory.logger, "INFO") as logs:
            for i in range(3):
                self.stats["num_alloc_retries"] = int(i == 2)
                with self.trace.forward(i, batch):
                    pass
            self.mem_info.side_effect = ValueError("allocator unavailable")
            with self.assertRaisesRegex(RuntimeError, "original failure"):
                with self.trace.forward(3, batch):
                    raise RuntimeError("original failure")
        records = [json.loads(r.getMessage().split(" ", 1)[1]) for r in logs.records]
        self.assertEqual([r["forward"] for r in records], [0, 2, 3])
        self.assertEqual(records[0]["outside_torch"], 5020 * MIB)
        self.assertEqual(records[0]["reserved_inactive"], 4500 * MIB)
        self.assertEqual(records[0]["pending_free"], 500 * MIB)
        self.assertEqual(records[0]["cp_rank"], 5)
        self.assertEqual(records[0]["pci"], "0000:03:00.0")
        self.assertEqual(records[1]["alloc_retries"], 1)
        self.assertEqual(records[2]["event"], "forward_failed")
        self.assertIn("allocator unavailable", records[2]["stats_error"])

    def test_no_stats_during_capture(self):
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            self.trace.record("forward_end")
        self.mem_info.assert_not_called()

    def test_workspace_growth_and_shared_storage(self):
        from sglang.srt.layers.moe.hcu_prefill_int8_combine import (
            _ensure_w4a8_workspace,
        )

        sparse = SparsePrefillWorkspace(torch.device("meta"))
        staging = StagingBufferManager()

        def alloc(n):
            return torch.empty((n, 64), dtype=torch.uint8, device="meta")

        staging.allocate_shared({"c1": (32, alloc), "c2": (16, alloc)}, lazy=True)
        sym = SimpleNamespace(num_max_tokens_per_rank=4096)
        with self.assertLogs(memory.logger, "INFO") as logs:
            for n in (8, 4, 12):
                staging.ensure_shared_pages("c1", n)
                staging.ensure_shared_pages("c2", n)
                sparse.get(n)
                _ensure_w4a8_workspace(sym, 199680, 5120, 2304, torch.device("meta"))
        records = [json.loads(r.getMessage().split(" ", 1)[1]) for r in logs.records]

        def sizes(event):
            return [r["size"] for r in records if r["event"] == event]

        self.assertEqual(sizes("staging_after"), [512, 768])
        self.assertEqual(sizes("sparse_after"), [8192, 12288])
        # The two projections reuse storage. Counting named views would double it.
        self.assertEqual(sizes("moe_workspace_after"), [199680 * (5120 * 3 + 12)])


if __name__ == "__main__":
    unittest.main()
