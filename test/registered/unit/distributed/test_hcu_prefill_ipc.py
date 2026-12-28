"""Regress the CP8 first-full-chunk OOM without a HIP device or a server."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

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
        self.device_group = SimpleNamespace(
            size=lambda: 8, rank=lambda: self.rank_in_group
        )
        self.cpu_group = object()
        self.ranks = list(range(8))
        self.hcu_prefill_ipc = {}
        self.hcu_prefill_moe_transports = {}
        self.hcu_prefill_moe_prepared = False


class TestPrefillIpc(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.stack = stack = ExitStack()
        self.addCleanup(stack.close)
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
        self.free = 40 * MIB

        self.args = SimpleNamespace(
            chunked_prefill_size=32768,
            max_prefill_tokens=32768,
            enable_dynamic_chunking=False,
        )
        self.ep = Group()
        self.layers = []
        self.hip = Mock()
        self.op = Mock()
        self.hip.hipDeviceSynchronize.return_value = 0
        self.hip.hipMemset.return_value = 0
        self.hip.hipIpcGetMemHandle.return_value = 0
        self.hip.hipIpcCloseMemHandle.return_value = 0
        self.hip.hipFree.return_value = 0

        def allocate(ptr, size, *flags):
            storage = size.value
            if storage > 128:
                if self.free < storage:
                    return 2
                self.free -= storage
                self.allocations.append(storage)
            ptr._obj.value = 100
            return 0

        def open_peer(ptr, *args):
            ptr._obj.value = 101
            return 0

        def gather(results, value, *, group):
            self.assertIn(group, (self.group.cpu_group, self.ep.cpu_group))
            results[:] = [value] * len(results)

        self.hip.hipExtMallocWithFlags.side_effect = allocate
        self.hip.hipMalloc.side_effect = allocate
        self.hip.hipIpcOpenMemHandle.side_effect = open_peer
        stack.enter_context(patch.object(ipc.dist, "all_gather_object", gather))
        mock_ctypes = Mock(wraps=ipc.ctypes)
        mock_ctypes.CDLL.return_value = self.hip
        stack.enter_context(patch.object(ipc, "ctypes", mock_ctypes))
        stack.enter_context(patch.object(torch.cuda, "Event", Mock()))
        stack.enter_context(patch.object(ipc, "_lightop_ops", return_value=self.op))
        stack.enter_context(envs.SGLANG_HCU_MEGA_MOE_RUNTIME.override("megamoe"))
        stack.enter_context(envs.SGLANG_HCU_PREFILL_MOE_INT8_COMBINE.override(True))
        stack.enter_context(
            envs.SGLANG_HCU_PREFILL_W4A8_SMALL_TAIL_BUFFER.override(False)
        )
        stack.enter_context(
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(4096)
        )
        stack.enter_context(
            envs.SGLANG_DSV41_PREFILL_MOE_COMBINE_SKIP_INVALID.override(False)
        )
        stack.enter_context(envs.SGLANG_HCU_PREFILL_CP_IPC_BARRIER_LIBRARY.override(""))
        stack.enter_context(envs.SGLANG_HCU_PREFILL_W4A8_SWIGLU_LIBRARY.override(""))

    def prepare(self, dspark=True, round_robin=True):
        ipc.prepare_prefill_ipc(
            self.group, dspark=dspark, round_robin=round_robin, server_args=self.args
        )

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
        from sglang.srt.layers.moe import mega_moe
        from sglang.srt.model_executor import model_runner as mr

        class SizingReached(Exception):
            pass

        at_sizing = []

        def configure(**kwargs):
            at_sizing.append(tuple(self.allocations))
            raise SizingReached

        runner = SimpleNamespace(
            is_draft_worker=draft,
            server_args=SimpleNamespace(
                disaggregation_mode=mode, nnodes=nodes, **vars(self.args)
            ),
            model=SimpleNamespace(modules=lambda: self.layers),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type=model)
            ),
            spec_algorithm=SimpleNamespace(is_dspark=lambda: True),
            init_kv_cache_configurator=lambda: None,
            kv_cache_configurator=SimpleNamespace(configure=configure),
            pre_model_load_memory=63,
        )
        parallel = SimpleNamespace(
            moe_ep_size=8,
            moe_ep_group=self.ep,
            attn_cp_size=cp,
            attn_cp_group=self.group,
            tp_rank=self.group.rank_in_group,
        )
        with (
            patch.object(mr, "get_parallel", return_value=parallel),
            patch.object(mr, "is_hcu", return_value=hcu),
            patch.object(mega_moe, "_is_hcu", hcu),
            patch.object(
                mega_moe,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_megamoe=lambda: True),
            ),
            patch.object(
                mega_moe, "_is_pd_prefill_instance", return_value=mode == "prefill"
            ),
            patch.object(mega_moe, "is_dsa_enable_prefill_cp", return_value=True),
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
                self.assertTrue(ipc.has_prefill_compressor_buffer(self.group))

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
        calls = self.op.ipc_all_gather_pull.call_args_list
        self.assertEqual(len(calls), 2)
        for slot, call in enumerate(calls):
            self.assertEqual(call.args[1].nbytes, 128 * MIB)
            self.assertEqual(
                call.args[2:], (slot * 2 * MIB, 2 * MIB, 4096, 5, 512, True)
            )
        self.assertEqual(self.op.ipc_barrier.call_count, 2)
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
        self.assertEqual(self.op.ipc_all_gather_pull.call_count, 2)
        for call in self.op.ipc_all_gather_pull.call_args_list:
            self.assertEqual(call.args[2:], (0, 256, 2048, 5, 64, False))
        self.assertEqual(len(self.allocations), 3)

    def test_cp_spec_reuses_only_identical_layouts(self):
        specs = {
            (sync, double): ipc._gather_spec(sync, double)
            for sync in (False, True)
            for double in (False, True)
        }
        self.assertEqual(len(set(specs.values())), 4)
        self.prepare()
        for key, spec in specs.items():
            self.assertIs(ipc._gather_spec(*key), spec)
        self.assertIs(next(iter(self.group.hcu_prefill_ipc)), specs[True, True])

    def test_moe_transports_follow_group_lifetime_and_layout(self):
        from sglang.srt.layers.moe import hcu_prefill_int8_combine as combine

        layouts = [(128, 5120, True), (128, 5120, False)]
        with patch.object(
            combine, "int8_buffer_spec", wraps=combine.int8_buffer_spec
        ) as spec:
            combine.prepare_combine_transports(self.ep, layouts * 4)
            combine.prepare_combine_transports(self.ep, layouts)
            self.assertEqual(spec.call_count, 2)
        wrapper, per_token = self.ep.hcu_prefill_moe_transports.values()
        self.assertIsNot(wrapper.buffer, per_token)
        with patch.object(torch.cuda, "synchronize"):
            ipc.destroy_prefill_ipc(self.ep)
        self.assertFalse(self.ep.hcu_prefill_moe_transports)
        combine.prepare_combine_transports(self.ep, layouts[:1])
        fresh = self.ep.hcu_prefill_moe_transports[layouts[0]]
        self.assertIsNot(fresh, wrapper)
        self.assertIsNot(fresh.buffer, wrapper.buffer)
        combine.prepare_combine_transports(self.group, layouts[:1])
        self.assertIsNot(self.group.hcu_prefill_moe_transports[layouts[0]], fresh)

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
        self.assertFalse(ipc.has_prefill_compressor_buffer(self.group))

    def test_failure_prevents_partial_compressor_publication(self):
        self.free = 8 * MIB
        with self.assertLogs(ipc.logger, "ERROR") as logs:
            with self.assertRaisesRegex(RuntimeError, "HIP status 2"):
                self.prepare()
        self.assertIn("rank=5", logs.output[0])
        self.assertFalse(ipc.has_prefill_compressor_buffer(self.group))
        self.op.ipc_all_gather_pull.assert_not_called()
        self.assertFalse(self.group.hcu_prefill_ipc)
        self.assertEqual(self.hip.hipFree.call_count, 2)

    def test_distinct_groups_and_wrong_projection_size(self):
        self.prepare(dspark=False)
        with self.assertRaises(ValueError):
            ipc.gather_prefill_compressor_bf16_as_fp32(
                self.group,
                torch.empty((4097, 1024), device="meta", dtype=torch.bfloat16),
            )
        previous = self.group
        self.free = 24 * MIB
        self.group = Group()
        self.prepare(dspark=False)
        self.assertEqual(self.free, 0)
        self.assertIsNot(
            previous.hcu_prefill_ipc[ipc._COMPRESSOR],
            self.group.hcu_prefill_ipc[ipc._COMPRESSOR],
        )

    def test_fixed_chunk_skips_compressor_dynamic_reserves(self):
        self.args.chunked_prefill_size = self.args.max_prefill_tokens = 16384
        self.prepare()
        self.assertFalse(ipc.has_prefill_compressor_buffer(self.group))
        self.assertEqual(self.free, 16 * MIB)
        self.args.enable_dynamic_chunking = True
        self.prepare()
        self.assertTrue(ipc.has_prefill_compressor_buffer(self.group))
        self.assertEqual(self.free, 0)

    def _layer(self, humming=True):
        layer = SimpleNamespace(
            experts=SimpleNamespace(
                _mega_moe_hcu_w4a8_weights=True,
                _hcu_humming_w4a8=humming,
                moe_runner_config=SimpleNamespace(swiglu_limit=None),
            ),
            config=SimpleNamespace(
                hidden_size=5120, num_experts_per_tok=6, swiglu_limit=7
            ),
            num_fused_shared_experts=0,
        )
        self.layers.append(layer)
        return layer

    def test_native_humming_does_not_reserve_standalone_combine(self):
        self._layer().experts._hcu_humming_native_prefill = True
        with envs.SGLANG_HCU_PREFILL_W4A8_SMALL_TAIL_BUFFER.override(True):
            self.assertEqual(self._size_pool(), (8 * MIB, 16 * MIB, 16 * MIB))
        self.assertFalse(self.ep.hcu_prefill_moe_transports)
        self.assertFalse(self.ep.hcu_prefill_ipc)

    def test_ep8_w4a8_full_and_tail_before_kv(self):
        from sglang.srt import runtime_context
        from sglang.srt.layers.moe import hcu_prefill_int8_combine as combine

        self._layer()
        self._layer()
        full = 8 * 4096 * (5120 + 20 * 4)
        tail = full // 32
        self.free += full + tail
        with envs.SGLANG_HCU_PREFILL_W4A8_SMALL_TAIL_BUFFER.override(True):
            self.assertEqual(
                self._size_pool(), (8 * MIB, 16 * MIB, 16 * MIB, full, tail)
            )
        self.assertEqual(self.free, 0)
        self.assertEqual(len(self.group.hcu_prefill_ipc), 3)
        self.assertEqual(len(self.ep.hcu_prefill_ipc), 2)
        parallel = SimpleNamespace(moe_ep_group=self.ep)
        sym = SimpleNamespace(group=self.ep.device_group, hidden=5120)
        expected = dict(self.ep.hcu_prefill_moe_transports)
        self.assertEqual(len(expected), 2)
        with (
            patch.object(runtime_context, "get_parallel", return_value=parallel),
            patch.object(
                combine, "Int8RankPartials", side_effect=AssertionError("late wrapper")
            ),
            patch.object(
                combine, "int8_buffer_spec", side_effect=AssertionError("late spec")
            ),
        ):
            for cap in (128, 4096, 128):
                sym.num_max_tokens_per_rank = cap
                partials = combine._combine_transport(sym, groupwise=True)
                self.assertIs(partials, expected[cap, 5120, True])
                self.assertEqual(partials.buffer.spec.size, cap * 8 * 5200)
            sym.num_max_tokens_per_rank = 256
            with self.assertRaisesRegex(RuntimeError, "not prepared"):
                combine._combine_transport(sym, groupwise=True)
        self.assertEqual(len(self.allocations), 5)

    def test_ep8_tail_failure_rolls_back_both_layouts_before_retry(self):
        self._layer()
        full = 8 * 4096 * (5120 + 20 * 4)
        tail = full // 32
        self.free += full + tail
        connects = 0

        def reject_tail(results, value, *, group):
            nonlocal connects
            results[:] = [value] * len(results)
            if group is self.ep.cpu_group and value[0] == "moe_groupwise.connect":
                connects += 1
                if connects == 2:
                    results[3] = (value[0], "tail mapping failed", None)

        with envs.SGLANG_HCU_PREFILL_W4A8_SMALL_TAIL_BUFFER.override(True):
            with (
                patch.object(ipc.dist, "all_gather_object", reject_tail),
                self.assertRaisesRegex(RuntimeError, "rank=3 .*tail mapping failed"),
            ):
                self._size_pool()

            self.assertFalse(self.ep.hcu_prefill_moe_prepared)
            self.assertFalse(self.ep.hcu_prefill_ipc)
            self.assertFalse(self.ep.hcu_prefill_moe_transports)
            self.assertEqual(self.hip.hipIpcCloseMemHandle.call_count, 2 * 7)
            self.assertEqual(self.hip.hipFree.call_count, 2)
            # Keep the previously committed CP buffers. Only the failed EP
            # transaction should need space or exchange handles on retry.
            cp_buffers = dict(self.group.hcu_prefill_ipc)
            self.assertEqual(len(cp_buffers), 3)
            self.free = full + tail
            self.assertEqual(self._size_pool()[-2:], (full, tail))
            self.assertEqual(self.group.hcu_prefill_ipc, cp_buffers)
            self.assertTrue(self.ep.hcu_prefill_moe_prepared)
            self.assertEqual(
                set(self.ep.hcu_prefill_moe_transports),
                {(4096, 5120, True), (128, 5120, True)},
            )

    def test_ep8_per_token_and_ineligible_experts(self):
        layer = self._layer(humming=False)
        layer.config.swiglu_limit = None
        self._size_pool()
        self.assertFalse(self.ep.hcu_prefill_ipc)
        layer.config.swiglu_limit = 7
        with envs.SGLANG_HCU_PREFILL_MOE_INT8_COMBINE.override(False):
            self._size_pool()
            self.assertFalse(self.ep.hcu_prefill_ipc)
        self.free = 8 * 4096 * 5124
        self._size_pool()
        self.assertEqual(self.free, 0)
        (spec,) = self.ep.hcu_prefill_ipc
        self.assertEqual(spec.name, "moe_per_token")
        self.assertTrue(spec.peer_sync)

    def test_per_token_combine_reuses_storage_and_participates_with_no_rows(self):
        from sglang.srt import runtime_context
        from sglang.srt.layers.moe.hcu_prefill_int8_combine import (
            run_w4a8_moe_with_int8_combine,
        )

        self._layer(humming=False)
        self.free += 8 * 4096 * 5124
        self._size_pool()
        sym = SimpleNamespace(
            group=self.ep.device_group,
            num_experts=384,
            num_max_tokens_per_rank=4096,
            hidden=5120,
            intermediate_hidden=2304,
            num_topk=6,
            buffer=object(),
            topk_idx=object(),
        )
        parallel = SimpleNamespace(moe_ep_group=self.ep)
        ext = Mock()
        ext.count_routes.return_value = [0]
        kernels = {
            "lightop.activation": SimpleNamespace(fuse_silu_mul_clamp_quant_ep=Mock()),
            "megamoe.dcu_megamoe_opt": SimpleNamespace(w4a8_ext=ext),
            "megamoe.dcu_megamoe_opt.K3_fused.k3_fused": SimpleNamespace(
                rank_barrier=Mock()
            ),
            "megamoe.w4a8": SimpleNamespace(grouped_gemm=Mock()),
        }
        with (
            patch.object(runtime_context, "get_parallel", return_value=parallel),
            patch.dict("sys.modules", kernels),
            patch.object(
                ipc.dist, "all_gather_object", side_effect=AssertionError("late IPC")
            ),
        ):
            for rows in (1, 0):
                output = torch.empty((rows, 5120), device="meta", dtype=torch.bfloat16)
                result = run_w4a8_moe_with_int8_combine(
                    output, None, None, sym, activation_clamp=7
                )
                self.assertIs(result, output)
        send = self.op.moe_int8_combine_send
        self.assertEqual(send.call_count, 2)
        self.assertEqual(send.call_args.args[4:], (4096, 5120, 5, 6, 32, 4, True))
        self.assertEqual(self.op.ipc_barrier.call_count, 2)
        self.assertEqual(self.op.moe_int8_combine_receive.call_count, 1)
        self.assertEqual(
            self.op.moe_int8_combine_receive.call_args.args[5:],
            (4096, 48, 6, 1024, True),
        )

    def test_teardown_does_not_free_export_when_unmap_fails(self):
        self.prepare()
        self.hip.hipIpcCloseMemHandle.return_value = 2
        with patch.object(torch.cuda, "synchronize"):
            with self.assertRaisesRegex(RuntimeError, "unmap.*HIP status 2"):
                ipc.destroy_prefill_ipc(self.group)
            self.hip.hipFree.assert_not_called()
            self.hip.hipIpcCloseMemHandle.return_value = 0
            ipc.destroy_prefill_ipc(self.group)
        self.assertFalse(self.group.hcu_prefill_ipc)
        self.assertEqual(self.hip.hipFree.call_count, 6)

    def test_partial_teardown_blocks_cached_and_lazy_moe_until_retry(self):
        from sglang.srt import runtime_context
        from sglang.srt.layers.moe import hcu_prefill_int8_combine as combine

        layout = (128, 5120, True)
        sym = SimpleNamespace(
            group=self.ep.device_group, hidden=5120, num_max_tokens_per_rank=128
        )
        parallel = SimpleNamespace(moe_ep_group=self.ep)
        with (
            patch.object(runtime_context, "get_parallel", return_value=parallel),
            patch.object(torch.cuda, "synchronize"),
        ):
            for stage in ("drain", "unmap", "free"):
                with self.subTest(stage=stage):
                    combine.prepare_combine_transports(self.ep, [layout])
                    old = combine._combine_transport(sym, groupwise=True)

                    def fail_peer(results, value, *, group):
                        results[:] = [value] * len(results)
                        if value[0] == stage:
                            results[3] = (stage, "HIP status 2", None)

                    with patch.object(ipc.dist, "all_gather_object", fail_peer):
                        with self.assertRaisesRegex(RuntimeError, "rank=3"):
                            ipc.destroy_prefill_ipc(self.ep)
                    self.assertFalse(self.ep.hcu_prefill_moe_transports)
                    self.assertTrue(self.ep.hcu_prefill_ipc)
                    # A remote drain failure forbids even local unmapping. A
                    # remote unmap failure still forbids freeing exports.
                    self.assertEqual(bool(old.buffer._mapped), stage == "drain")
                    self.assertEqual(bool(old.buffer._owned), stage != "free")
                    with self.assertRaisesRegex(RuntimeError, "retired"):
                        old.buffer.start()
                    with self.assertRaisesRegex(RuntimeError, "teardown incomplete"):
                        combine._combine_transport(sym, groupwise=True)
                    with self.assertRaisesRegex(RuntimeError, "teardown incomplete"):
                        combine.prepare_combine_transports(self.ep, [layout])
                    with self.assertRaisesRegex(RuntimeError, "teardown incomplete"):
                        ipc.has_prefill_compressor_buffer(self.ep)
                    ipc.destroy_prefill_ipc(self.ep)
                    self.assertFalse(old.buffer._mapped)
                    self.assertFalse(old.buffer._owned)
                    self.assertFalse(self.ep.hcu_prefill_ipc)
                    self.assertFalse(self.ep.hcu_prefill_ipc_retiring)

    def test_ordered_teardown_and_recreation(self):
        from sglang.srt.distributed.parallel_state import GroupCoordinator

        self.prepare()
        self.group.pcie_ipc_comm = self.group.pynccl_comm = None
        self.group.pymscclpp_comm = self.group.ca_comm = self.group.mq_broadcaster = (
            None
        )
        with (
            patch.object(torch.cuda, "synchronize") as sync,
            patch.object(ipc.dist, "destroy_process_group") as destroy,
        ):
            GroupCoordinator.destroy(self.group)
            GroupCoordinator.destroy(self.group)
        self.assertEqual(destroy.call_count, 2)
        sync.assert_called_once_with(self.group.device)
        self.assertFalse(self.group.hcu_prefill_ipc)
        self.assertEqual(self.hip.hipIpcCloseMemHandle.call_count, 42)
        self.assertEqual(self.hip.hipFree.call_count, 6)
        self.group = Group()
        self.free = 40 * MIB
        self.prepare()
        self.assertEqual(len(self.allocations), 6)

    def test_one_rank_failure_aborts_all_peers_before_publication(self):
        # All eight participants must finish the same CPU phases, including
        # rollback. No local exception may strand another rank in connect().
        for stage in ("export", "connect"):
            with self.subTest(stage=stage):
                groups = [Group() for _ in range(8)]
                for rank, group in enumerate(groups):
                    group.cpu_group = group.rank_in_group = rank
                barrier = Barrier(8, timeout=8)
                messages = [None] * 8
                stages = [[] for _ in groups]
                original = getattr(ipc.PrefillPeerBuffer, stage)

                def exchange(results, value, *, group):
                    stages[group].append(value[0])
                    messages[group] = value
                    barrier.wait()
                    results[:] = messages
                    barrier.wait()

                def inject(buf, *args):
                    if buf.rank == 3:
                        raise RuntimeError("HIP status 2")
                    return original(buf, *args)

                def run_rank(group):
                    with self.assertRaisesRegex(
                        RuntimeError, f"rank=3 gather.{stage}.*HIP status 2"
                    ):
                        ipc.prepare_buffers(group, [ipc.BufferSpec("gather", 4096)])
                    self.assertFalse(group.hcu_prefill_ipc)

                with (
                    patch.object(ipc.dist, "all_gather_object", exchange),
                    patch.object(ipc.PrefillPeerBuffer, stage, inject),
                    patch.object(ipc.logger, "exception"),
                    ThreadPoolExecutor(max_workers=8) as pool,
                ):
                    list(pool.map(run_rank, groups))
                expected = ["plan", "gather.export"]
                if stage == "connect":
                    expected.append("gather.connect")
                self.assertEqual(stages, [expected + ["unmap", "free"]] * 8)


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
        self.get_stats = stack.enter_context(
            patch.object(torch.cuda, "memory_stats", return_value=self.stats)
        )
        stack.enter_context(envs.SGLANG_LOG_HCU_PREFILL_MEMORY_INTERVAL.override(2))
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
        self.assertIn("allocator unavailable", records[2]["mem_info_error"])
        self.assertEqual(records[2]["alloc_retries"], 1)
        self.assertNotIn("outside_torch", records[2])

    def test_queries_are_sampled_and_growth_and_failure_bypass_interval(self):
        batch = SimpleNamespace(batch_size=1, input_ids=torch.empty(16, device="meta"))
        with envs.SGLANG_LOG_HCU_PREFILL_MEMORY_INTERVAL.override(32):
            trace = memory.PrefillMemoryTrace(Group(), 0)
        with self.assertLogs(memory.logger, "INFO") as logs:
            for index in range(1000):
                with trace.forward(index, batch):
                    pass
            self.assertEqual(self.mem_info.call_count, 32)
            self.assertEqual(self.get_stats.call_count, 32)
            batch.input_ids = torch.empty(32768, device="meta")
            with trace.forward(1000, batch):
                pass
            self.get_stats.side_effect = RuntimeError("stats failed")
            with self.assertRaisesRegex(ValueError, "original"):
                with trace.forward(1001, batch):
                    raise ValueError("original")
        self.assertEqual(self.mem_info.call_count, 34)
        self.assertEqual(len(logs.records), 3)
        record = json.loads(logs.records[-1].getMessage().split(" ", 1)[1])
        self.assertEqual(record["stats_error"], "stats failed")
        self.assertEqual(record["free"], 500 * MIB)

    def test_no_stats_during_capture(self):
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            self.trace.record("forward_end")
        self.mem_info.assert_not_called()

    def test_staging_before_observes_the_old_allocation(self):
        staging = StagingBufferManager()
        staging.allocate_shared(
            {"kv": (64, lambda n: torch.empty((n, 32), dtype=torch.uint8))}, lazy=True
        )
        staging.ensure_shared_pages("kv", 8)
        before = []

        def record(event, **fields):
            if event == "staging_before":
                before.append((fields["old_bytes"], staging._buffers["kv"].nbytes))

        with patch.object(self.trace, "record", side_effect=record):
            staging.ensure_shared_pages("kv", 16)
        self.assertEqual(before, [(256, 256)])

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
