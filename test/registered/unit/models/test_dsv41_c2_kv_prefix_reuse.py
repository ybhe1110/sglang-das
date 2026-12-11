"""Test C2 prefix reuse through the sparse-prefill attention entry point."""

import ast
import gc
import sys
import unittest
import weakref
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _load(name, file, namespace):
    tree = ast.parse(file.read_text(encoding="utf-8"))
    node = next(node for node in ast.walk(tree) if getattr(node, "name", None) == name)
    tree = ast.Module(body=[tree.body[0], node], type_ignores=[])
    # The test executes the real control flow without importing GPU libraries.
    tree.body[0] = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    exec(compile(ast.fix_missing_locations(tree), str(file), "exec"), namespace)
    return namespace[name]


@unittest.skipUnless(torch.cuda.is_available() and torch.version.hip, "requires HIP")
class TestCPMetadataLifetime(CustomTestCase):
    def test_native_pair_reads_survive_producer_storage_reuse(self):
        from lightop.attention import dsv41_pair_partners

        directory = Path(__file__).resolve().parents[4] / "python/sglang/srt/layers/attention"
        record = _load(
            "_record_hcu_cp_metadata_stream",
            directory / "deepseek_v4_backend.py",
            dict(torch=torch, _is_hcu=True),
        )
        producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
        rows, dim, ring = 16384, 512, 8
        # Both the expanded vector and its scheduler-owned scalar can outlive
        # their Python scope while a native consumer is queued on another stream.
        for expanded_on_producer in (True, False):
            with self.subTest(expanded_on_producer=expanded_on_producer):
                with torch.cuda.stream(producer):
                    kv = torch.zeros((rows, dim), device="cuda")
                    score = torch.zeros_like(kv)
                    pos = torch.arange(1, rows + 1, device="cuda", dtype=torch.int64)
                    pad = torch.zeros(rows, device="cuda", dtype=torch.bool)
                    state = torch.arange(9 * ring + 1, device="cuda", dtype=torch.float32)
                    state = state[:, None].expand(-1, dim * 2).contiguous()
                    request = torch.ones(
                        (rows if expanded_on_producer else 1,),
                        device="cuda", dtype=torch.int64,
                    )
                producer.synchronize()
                consumer.wait_stream(producer)
                with torch.cuda.stream(consumer):
                    torch.cuda._sleep(200000000)
                    req_global = request if expanded_on_producer else request.repeat_interleave(rows)
                    batch = SimpleNamespace(
                        req_pool_indices=request, extend_seq_lens=None, positions=pos,
                    )
                    record(batch, req_global, pos)
                    out = dsv41_pair_partners(kv, score, req_global, pos, pad, state, ring)
                del batch, request, req_global
                gc.collect()
                with torch.cuda.stream(producer):
                    # Use another valid request ID; a broken lifetime reads the
                    # wrong carry value without causing an out-of-bounds access.
                    overwrite = torch.full(
                        (rows if expanded_on_producer else 1,),
                        7, device="cuda", dtype=torch.int64,
                    )
                producer.synchronize()
                consumer.synchronize()
                self.assertEqual(out[0][0, 0].item(), ring)
                del kv, score, pos, pad, state, out, overwrite


@unittest.skipUnless(torch.cuda.is_available() and torch.version.hip, "requires HIP")
class TestCPBroadcastLifetime(CustomTestCase):
    def make_pool(self, delay_selection=False):
        directory = Path(__file__).resolve().parents[4] / "python/sglang/srt/mem_cache/cp_cache_layer_split"
        slots_type = _load(
            "BroadcastSlots", directory / "broadcast.py",
            dict(torch=torch, contextmanager=contextmanager,
                 PendingBroadcast=lambda: SimpleNamespace(stream=None, layer_id=None, active=False)),
        )
        method = _load(
            "prefetch_low_ratio_extra_layer", directory / "deepseek_v4_pool.py",
            dict(torch=torch, nullcontext=nullcontext, _USE_STATIC_CP_LAYER_SPLIT_PAGES=True,
                 contiguous_request_page_capacity=lambda *args: 16384,
                 remap_indices_to_staging=lambda indices, *args, **kwargs: indices.clone()),
        )
        storage = SimpleNamespace(page_size=64)
        cache = SimpleNamespace(selected_pages=None, remapped=None, static_selected_pages=False)

        def select(indices, *args):
            if delay_selection:
                torch.cuda._sleep(200000000)
            return indices.clone()

        pool = SimpleNamespace(
            compression_ratios=[1], kv_pools={1: storage}, _extra_full_read_key=None,
            _batch_active_pages={"c1": cache}, _broadcast_slots=slots_type(["extra"]),
            request_window=None, wait_layer_transfer=lambda _: None,
            _clear_extra_read_state=lambda: None, _pool_num_pages=lambda _: 16384,
            source_layer_of=lambda _: 0, _extra_family_name=lambda _: "c1",
            _active_pages_for_indices=select, _get_staging_buffer=lambda _: None,
            _is_layer_owned=lambda _: False, _compact_broadcast_for_read=lambda *args, **kwargs: None,
        )
        return pool, method, cache

    def test_prefetch_keeps_main_stream_inputs_alive(self):
        pool, prefetch, cache = self.make_pool(delay_selection=True)
        original = torch.ones(16384, dtype=torch.int64, device="cuda")
        torch.cuda.synchronize()
        prefetch(pool, 0, original, read_indices=original, num_reqs=1)
        del original
        gc.collect()
        overwrite = torch.full((16384,), 7, dtype=torch.int64, device="cuda")
        torch.cuda.current_stream().synchronize()
        pool._broadcast_slots.finish("extra", 0)
        torch.cuda.synchronize()
        self.assertTrue(bool((cache.selected_pages == 1).all()))
        del overwrite

    def test_prefetch_keeps_side_stream_outputs_alive(self):
        pool, prefetch, cache = self.make_pool()
        original = torch.ones(16384, dtype=torch.int64, device="cuda")
        prefetch(pool, 0, original, read_indices=original, num_reqs=1)
        pool._broadcast_slots.finish("extra", 0)
        side = pool._broadcast_slots.pending("extra").stream
        torch.cuda.synchronize()
        torch.cuda._sleep(200000000)
        total = cache.selected_pages.sum()
        cache.selected_pages = pool._extra_remapped_indices = None
        gc.collect()
        with torch.cuda.stream(side):
            overwrites = [torch.full_like(original, 7) for _ in range(4)]
        side.synchronize()
        torch.cuda.synchronize()
        self.assertEqual(total.item(), original.numel())
        del overwrites


class TestCPBroadcastOwnership(CustomTestCase):
    def test_inputs_record_side_stream_without_changing_capture(self):
        directory = Path(__file__).resolve().parents[4] / "python/sglang/srt/mem_cache/cp_cache_layer_split"
        for capturing in (False, True):
            with self.subTest(capturing=capturing):
                recorded = []
                device = SimpleNamespace(type="cuda")
                side = SimpleNamespace(device=device, wait_stream=lambda _: None)
                main = SimpleNamespace(wait_stream=lambda _: None)
                module = SimpleNamespace(
                    Stream=lambda **kwargs: side,
                    current_stream=lambda device: main,
                    is_current_stream_capturing=lambda: capturing,
                    stream=lambda stream: nullcontext(),
                )
                slots_type = _load(
                    "BroadcastSlots", directory / "broadcast.py",
                    dict(torch=SimpleNamespace(get_device_module=lambda _: module),
                         contextmanager=contextmanager,
                         PendingBroadcast=lambda: SimpleNamespace(stream=None, layer_id=None, active=False)),
                )
                slots = slots_type(["extra"])
                tensor = SimpleNamespace(is_cuda=True, record_stream=recorded.append)
                cpu_tensor = SimpleNamespace(is_cuda=False)
                with slots.launch("extra", 1, device, inputs=(tensor, None, cpu_tensor)):
                    self.assertEqual(recorded, [] if capturing else [side])
                slots.finish("extra", 1)
                self.assertFalse(slots.pending("extra").active)


class TestC2KVPrefixReuse(CustomTestCase):
    def setUp(self):
        self.version = 1
        self.stream = 1
        self.enabled = True
        self.compact = True
        self.window_layout = None
        self.calls = []
        self.raw = torch.arange(8 * 512, dtype=torch.float32).view(8, 1, 512).bfloat16()
        self.swa = torch.zeros_like(self.raw[:2])
        self.layout = object()
        self.ids = torch.tensor([1, 0, -1, 3, 2, 6], dtype=torch.int32)
        self.q = torch.zeros((2, 1, 1, 512), dtype=torch.bfloat16)
        directory = Path(__file__).resolve().parents[4] / "python/sglang/srt/layers/attention"
        def flag(read):
            return SimpleNamespace(get=read)
        environment = dict(
            torch=torch, WORKSPACE_DIM=512, _is_hcu=True,
            _hcu_selected_topk_supported=True,
            _use_dsv41_compact_sparse_prefill_workspace=lambda _: self.compact,
            is_cp_cache_layer_split_deepseek_v4_pool=lambda _: True,
            KVLayout=SimpleNamespace(V4=self.layout), fp8_dtype=torch.float8_e4m3fn,
            envs=SimpleNamespace(
                SGLANG_DSV41_PREFILL_TOPK_KV_WORKSPACE=flag(lambda: True),
                SGLANG_HCU_DSV41_C2_KV_PREFIX_REUSE=flag(lambda: self.enabled),
                SGLANG_LIGHTOP_DEQUANTIZE_K_CACHE_PAGED=flag(lambda: False),
            ),
            dequantize_k_cache_paged=self.dequant,
        )
        workspace = _load("SparsePrefillWorkspace", directory / "dsv4/sparse_prefill_utils.py", environment)
        self.forward = _load("_forward_prefill_sparse", directory / "deepseek_v4_backend.py", environment)
        self.backend = SimpleNamespace(
            is_dsv41=True,
            sparse_prefill_workspace=workspace(torch.device("cpu")),
            forward_metadata=SimpleNamespace(sparse_prefill_cache=self.new_cache()),
            softmax_scale=1.0, head_dim_v=512,
        )
        self.pool = SimpleNamespace(
            get_c2_full_read_version=lambda layer: self.version,
            get_extra_key_page_size=lambda layer: 2,
            get_extra_key_buffer=lambda layer: self.raw,
            get_extra_key_layout=lambda layer: self.layout,
            get_swa_key_layout=lambda: self.layout,
            get_swa_key_buffer_radix=lambda layer: self.swa,
            remap_flat_token_ids_for_read=lambda layer, ids, **kwargs: ids,
        )

    def new_cache(self):
        return SimpleNamespace(
            c2_prefix_identity=object(),
            compact_seq_lens_cpu=(6,) if self.compact else None,
            swa_token_ids=torch.arange(2, dtype=torch.int32),
            swa_page_size=2,
            c0_combined_indices=torch.zeros(2, 1, dtype=torch.int32),
            c0_combined_lens=torch.ones(2, dtype=torch.int32),
            layer_inputs=lambda *args: (self.ids, self.indices, torch.full((2,), 2, dtype=torch.int32)),
        )

    def dequant(self, source, ids, out, page_size, **kwargs):
        self.calls.append("swa" if source.data_ptr() == self.swa.data_ptr() else "full")
        self.assertTrue(bool((ids >= 0).all()))
        out.copy_(source.view(torch.bfloat16)[ids.long()])

    def selected(self, source, ids, indices, lens, out, topk, page_size, **kwargs):
        self.calls.append("selected")
        compressed = indices[:, :1].flatten().long()
        out[compressed] = source.view(torch.bfloat16)[ids[compressed].long()]
        return torch.tensor([compressed.numel()])

    def attention(self, *, kv, indices, **kwargs):
        return kv[indices.long()].clone(), None, None

    def run_layer(self, layer, ratio=2):
        self.swa.fill_(100 + layer)
        selected = layer % 4
        if selected >= 2:
            selected += 1
        self.indices = torch.tensor([[selected, 6], [selected, 7]], dtype=torch.int32)
        meta = SimpleNamespace(
            request_window_layout=self.window_layout,
            sparse_raw_indices=lambda ratio: torch.empty((2, 3)),
        )
        modules = {
            "lightop": ModuleType("lightop"),
            "lightop.kvcache": ModuleType("lightop.kvcache"),
            "flash_mla": ModuleType("flash_mla"),
            "flash_mla.flash_mla_interface": ModuleType("flash_mla.flash_mla_interface"),
        }
        modules["lightop"].dequantize_k_cache_paged_hcu = self.dequant
        modules["lightop.kvcache"].dsv4_dequantize_sparse_topk_out = self.selected
        modules["flash_mla.flash_mla_interface"].flash_mla_sparse_fwd = self.attention
        with (
            patch.dict(sys.modules, modules),
            patch.object(torch.cuda, "current_stream", side_effect=lambda device: SimpleNamespace(cuda_stream=self.stream)),
        ):
            return self.forward(self.backend, self.q, layer, ratio, None, self.pool, meta, None)

    def test_consumers_keep_their_own_indices_and_swa(self):
        self.enabled = False
        original = [self.run_layer(i) for i in range(6)]
        self.assertEqual(self.calls.count("selected"), 6)
        self.calls.clear()
        self.enabled = True
        for i, expected in enumerate(original):
            torch.testing.assert_close(self.run_layer(i), expected, rtol=0, atol=0)
        self.assertEqual(self.calls, ["full"] + ["swa"] * 6)

    def test_invalidations_before_reuse(self):
        for kind in ("forward", "version", "stream", "layout", "growth", "c0"):
            with self.subTest(kind=kind):
                self.run_layer(2)
                if kind == "forward":
                    self.backend.forward_metadata.sparse_prefill_cache = self.new_cache()
                elif kind == "version":
                    self.version += 1
                elif kind == "stream":
                    self.stream += 1
                elif kind == "layout":
                    self.ids = self.ids.flip(0).contiguous()
                elif kind == "growth":
                    self.backend.sparse_prefill_workspace.get(100)
                else:
                    self.run_layer(3, ratio=0)
                self.calls.clear()
                self.run_layer(4)
                self.assertEqual(self.calls, ["full", "swa"])
                if kind == "layout":
                    self.ids = self.ids.flip(0).contiguous()

    def test_partial_staging_falls_back(self):
        self.run_layer(2)
        self.version = None
        self.calls.clear()
        self.run_layer(3)
        self.assertEqual(self.calls, ["selected", "swa"])

    def test_packed_cp_workspace_lifetime_keeps_attention_output(self):
        self.window_layout = object()
        self.ids = torch.arange(6, dtype=torch.int32)
        self.backend.forward_metadata.sparse_prefill_cache = self.new_cache()
        workspace = self.backend.sparse_prefill_workspace
        for ratio in (0, 1, 2):
            with self.subTest(ratio=ratio):
                with patch.object(workspace, "get", wraps=workspace.get) as get:
                    # An ineligible graph/TBO path must retain its old policy.
                    self.compact = False
                    self.backend.forward_metadata.sparse_prefill_cache = self.new_cache()
                    expected = self.run_layer(1, ratio=ratio)
                    self.assertFalse(get.call_args.kwargs["release_before_grow"])
                    # Main also compacts packed CP; keep that layout while
                    # eligible eager execution discards the old scratch owner.
                    self.compact = True
                    self.backend.forward_metadata.sparse_prefill_cache = self.new_cache()
                    actual = self.run_layer(1, ratio=ratio)
                    self.assertTrue(get.call_args.kwargs["release_before_grow"])
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_growth_drops_owner_without_invalidating_retained_views(self):
        workspace = self.backend.sparse_prefill_workspace
        workspace.get(8)
        owner = weakref.ref(workspace._buffer)
        empty = torch.empty

        def allocate_after_release(*args, **kwargs):
            self.assertIsNone(owner())
            return empty(*args, **kwargs)

        with patch.object(torch, "empty", side_effect=allocate_after_release):
            workspace.get(16, release_before_grow=True)

        retained = workspace.get(16).fill_(7)
        owner = weakref.ref(workspace._buffer)
        workspace.get(32, release_before_grow=True)
        self.assertIsNotNone(owner())
        self.assertTrue(bool((retained == 7).all()))


if __name__ == "__main__":
    unittest.main()
