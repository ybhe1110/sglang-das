"""Startup layout snapshots and per-DP shard coverage, without GPU or SDK imports."""

import json
import tempfile
import unittest
from enum import Enum
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.rust_server import mooncake_prequery as mq
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class Component(Enum):
    SWA = 1


class LayoutTests(CustomTestCase):
    def test_disabled_does_not_require_a_cache(self):
        with envs.SGLANG_ENABLE_MOONCAKE_PREQUERY.override(False):
            self.assertIsNone(mq.prepare(object()))

    def test_decode_without_store_is_unknown(self):
        with envs.SGLANG_ENABLE_MOONCAKE_PREQUERY.override(True), patch(
            "sglang.srt.runtime_context.get_disagg",
            return_value=NS(disaggregation_mode="decode"),
        ):
            self.assertEqual(mq.prepare(NS()), ("", None, 50))

    def test_mha_and_namespaced_aux(self):
        store = NS(
            registered_pools={"swa": 1},
            _tag_keys=lambda keys: ["tag_" + k for k in keys],
            mem_pool_host=NS(kv_buffer=True),
            is_mla_backend=False,
            should_split_heads=True,
            mha_suffix=["0", "1"],
            _get_hybrid_page_component_keys=lambda keys, transfer: (
                [f"_{transfer.name}_pool_layout=s"],
                1,
            ),
        )
        cache = NS(
            components={Component.SWA: NS(full_window_pages=3)},
            tree_core=NS(is_eagle=True),
        )
        layout = mq._layout(cache, store, None, 256, NS)
        result = json.loads(mq._merge([layout, layout]))
        self.assertTrue(result["bigram"])
        self.assertEqual(len(result["pools"]), 5)
        self.assertIn(
            {"prefix": "tag_", "suffix": "_swa_pool_layout=s", "window": 3},
            result["pools"],
        )
        self.assertIn(
            {"prefix": "tag_", "suffix": "_1_v", "window": 0}, result["pools"]
        )

    def test_direct_group_and_inconsistent_geometry(self):
        direct = NS(storage_group_pages=4, pool_group=NS(sources={"draft": "kv"}))
        store = NS(
            registered_pools={"kv": 1, "draft": 1},
            _tag_keys=lambda keys: ["layout_"],
            _get_hybrid_page_component_keys=lambda keys, t: (
                ["_tp0_cp1_pp0_" + t.name],
                1,
            ),
        )
        result = mq._layout(NS(), store, direct, 64, NS)
        self.assertEqual(result[0], (64, 4, False, "default"))
        self.assertIn(("layout_", "_tp0_cp1_pp0_draft", 0), result[1])
        self.assertIsNone(mq._merge([result, None]))
        self.assertIsNone(mq._merge([result, ((64, 1, False, "default"), result[1])]))

    def test_dcp_uses_logical_page_and_rejects_uncertain_geometry(self):
        cache = NS(page_size=512, cache_controller=NS(page_size=512))
        store = NS(dcp_size=2, storage_config=NS(logical_page_size=512))
        self.assertEqual(mq._logical_page(cache, store, None), 512)
        for wrong in (256, None):
            store.storage_config.logical_page_size = wrong
            with self.assertRaises(ValueError):
                mq._logical_page(cache, store, None)
        store.storage_config.logical_page_size = 512
        cache.cache_controller.page_size = 256
        with self.assertRaises(ValueError):
            mq._logical_page(cache, store, None)
        with self.assertRaises(ValueError):
            mq._logical_page(
                NS(page_size=64), NS(), NS(storage_group_pages=4, storage_page_size=128)
            )

    def test_dsv41_direct_linker_uses_real_cp_split_object_keys(self):
        """A missing CP-owned KV or replicated indexer must stop the prefix."""
        from sglang.srt.mem_cache.hicache_storage import PoolName
        from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
            DevicePoolEntry,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeStore,
        )

        layouts = []
        for rank in range(2):
            # Metadata only. DirectLinker packs each device entry into one
            # physical object, even when it has several buffers.
            store = MooncakeStore.__new__(MooncakeStore)
            store.config_prefix = "dsv41"
            store.mla_suffix = f"layers_cp2_tp0_cp{rank}_pp0"
            store.store = NS(batch_is_exist=lambda keys: [1] * len(keys))
            pools = [
                PoolName.DEEPSEEK_V4_C1 if rank == 0 else PoolName.DEEPSEEK_V4_C2,
                PoolName.DEEPSEEK_V4_C1_INDEXER,
            ]
            store.registered_pools = {
                name: DevicePoolEntry.__new__(DevicePoolEntry) for name in pools
            }
            linker = NS(
                storage=store,
                pool_group=NS(sources={name: PoolName.KV for name in pools}),
            )
            cache = NS(page_size=64, linker=NS(cache_linker=linker))
            layout, client = mq._local(NS(tree_cache=cache))
            self.assertIs(client, store.store.batch_is_exist)
            layouts.append(layout)
        config = json.loads(mq._merge(layouts))
        self.assertEqual(
            {p["prefix"] + "hash" + p["suffix"] for p in config["pools"]},
            {
                "dsv41_hash_layers_cp2_tp0_cp0_pp0_deepseek_v4_c1",
                "dsv41_hash_layers_cp2_tp0_cp0_pp0_deepseek_v4_c1_indexer",
                "dsv41_hash_layers_cp2_tp0_cp1_pp0_deepseek_v4_c2",
                "dsv41_hash_layers_cp2_tp0_cp1_pp0_deepseek_v4_c1_indexer",
            },
        )

    def test_tenant_consensus_is_internal(self):
        store = NS(
            registered_pools={},
            mem_pool_host=NS(kv_buffer=True),
            is_mla_backend=True,
            mla_suffix="0",
            _tag_keys=lambda keys: keys,
        )
        store.config = NS(tenant_id="alpha")
        left = mq._layout(NS(), store, None, 64, NS)
        store.config.tenant_id = "beta"
        right = mq._layout(NS(), store, None, 64, NS)
        self.assertIsNone(mq._merge([left, right]))
        self.assertNotIn("alpha", mq._merge([left, left]))

    def test_invalid_timeout_and_elastic_ep_disable_only_probe(self):
        for timeout, elastic in [
            ("bad", None),
            ("0", None),
            ("1001", None),
            ("50", "mooncake"),
        ]:
            with self.subTest(
                timeout=timeout, elastic=elastic
            ), envs.SGLANG_ENABLE_MOONCAKE_PREQUERY.override(
                True
            ), envs.SGLANG_MOONCAKE_PREQUERY_TIMEOUT_MS.override(
                timeout
            ), patch(
                "sglang.srt.runtime_context.get_disagg",
                return_value=NS(disaggregation_mode="prefill"),
            ), patch(
                "sglang.srt.runtime_context.get_exec",
                return_value=NS(moe=NS(elastic_ep_backend=elastic)),
            ), patch.object(
                mq,
                "_local",
                return_value=(((64, 1, False, "default"), [("", "_key", 0)]), object()),
            ):
                self.assertEqual(mq.prepare(NS()), ("", None, 50))

    def test_startup_gloo(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as tmp:
            mp.start_processes(
                _worker,
                args=(8, (Path(tmp) / "store").as_uri()),
                nprocs=8,
                start_method="fork",
            )


def _worker(rank, size, uri):
    from contextlib import nullcontext
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=uri,
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=45),
    )

    def wrap(group):
        count = dist.get_world_size(group)

        def gather(obj):
            items = [None] * count
            dist.all_gather_object(items, obj, group=group)
            return items

        return NS(world_size=count, all_gather_object=gather)

    scheduler = NS(
        attn_cp_group=wrap(dist.group.WORLD),
        attn_tp_group=NS(world_size=1),
        pp_group=None,
    )
    layout = ((64, 1, False, "default"), [("tag_", f"_shard{rank}_k", 0)])

    def snapshot():
        return mq.prepare(scheduler)

    try:
        with envs.SGLANG_ENABLE_MOONCAKE_PREQUERY.override(
            True
        ), envs.SGLANG_MOONCAKE_PREQUERY_TIMEOUT_MS.override(50), patch(
            "sglang.srt.runtime_context.get_disagg",
            return_value=NS(disaggregation_mode="prefill"),
        ), patch(
            "sglang.srt.runtime_context.get_exec",
            return_value=NS(moe=NS(elastic_ep_backend=None)),
        ), patch.object(
            mq, "_local", return_value=(layout, object())
        ) as local:
            assert len(json.loads(snapshot()[0])["pools"]) == size
            if size == 8:
                # TP2 x CP2 x PP2. All processes create the groups in identical order.
                for bit, attr in enumerate(
                    ("attn_tp_group", "attn_cp_group", "pp_group")
                ):
                    for start in range(size):
                        if start & (1 << bit):
                            continue
                        ranks = [start, start + (1 << bit)]
                        group = dist.new_group(ranks, timeout=timedelta(seconds=30))
                        if rank in ranks:
                            setattr(scheduler, attr, wrap(group))
                assert len(json.loads(snapshot()[0])["pools"]) == size

            for key, value in [
                (envs.SGLANG_ENABLE_MOONCAKE_PREQUERY, False),
                (envs.SGLANG_MOONCAKE_PREQUERY_TIMEOUT_MS, "70"),
                (envs.SGLANG_MOONCAKE_PREQUERY_TIMEOUT_MS, "oops"),
            ]:
                with key.override(value) if rank == size - 1 else nullcontext():
                    assert snapshot()[1] is None
            if rank == size - 1:
                local.side_effect = ValueError("unavailable")
            assert snapshot()[1] is None
            local.side_effect = None
            assert snapshot()[1] is not None
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
