import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.elementwise import fused_k_norm_rope_flashmla
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.hcu_swa_transport import pack
from sglang.srt.layers.utils import hcu_swa_packed_cp as packed
from sglang.srt.utils import is_hcu
from sglang.test.ci.ci_register import register_hcu_ci
from sglang.test.test_utils import CustomTestCase

register_hcu_ci(est_time=90, suite="stage-b-test-1-hcu-small")


@unittest.skipUnless(torch.cuda.is_available() and is_hcu(), "HCU required")
class TestSwaPackedCpHcu(CustomTestCase):
    def check_case(self, m, strided=False):
        layout, page, world = KVLayout.V4, 256, 8
        total = m * world
        torch.manual_seed(20261120 + m)
        values = torch.randn((total, 768 if strided else 512),
                             device="cuda", dtype=torch.bfloat16)[:, -512:]
        weight = torch.rand(512, device="cuda", dtype=torch.bfloat16)
        angles = torch.randn((total + 256, 32), device="cuda")
        freqs = torch.polar(torch.ones_like(angles), angles)
        positions = torch.arange(total, device="cuda", dtype=torch.int64)
        if strided:
            # Flattened requests restart absolute RoPE positions independently.
            positions.remainder_(1024)
        locations = torch.arange(total, device="cuda", dtype=torch.int32)
        locations[::17] = -1
        reference = torch.zeros(((total + page - 1) // page, layout.page_bytes(page)),
                                device="cuda", dtype=torch.uint8)
        fused_k_norm_rope_flashmla(values.clone(), weight, 1e-6, freqs, positions,
                                   locations, reference, page, layout)
        sends = []
        rank_bytes = ((m * layout.bytes_per_token + 255) // 256) * 256
        for rank in range(world):
            local = values[rank::world]
            scratch = torch.zeros(((m + page - 1) // page, layout.page_bytes(page)),
                                  device="cuda", dtype=torch.uint8)
            loc = torch.arange(m, device="cuda", dtype=torch.int32)
            fused_k_norm_rope_flashmla(local, weight, 1e-6, freqs, positions[rank::world].contiguous(),
                                       loc, scratch, page, layout)
            send = torch.empty(rank_bytes, device="cuda", dtype=torch.uint8)
            pack(scratch, send, layout, page_size=page, rows=m)
            sends.append(send)
        gathered = torch.cat(sends)
        raw = torch.zeros_like(reference)
        metadata = SimpleNamespace(late_layer_tail=None)
        backend = SimpleNamespace(forward_metadata=metadata,
                                  get_swa_out_cache_loc=lambda batch: locations)
        batch = SimpleNamespace(attn_cp_metadata=SimpleNamespace(gather_index=None))
        owns = [True]

        def raw_buffer(layer_id):
            self.assertTrue(owns[0], "non-owner attempted a persistent/staging write")
            return raw

        pool = SimpleNamespace(kv_layout=layout, swa_page_size=page, uniform_fp8=False,
                               is_bf16_attention_kv_cache=False, request_window=None,
                               _owns_swa_layer_id=lambda layer_id: owns[0],
                               get_swa_raw_buffer=raw_buffer)
        calls = []

        def all_gather(out, send):
            self.assertEqual(send.numel(), rank_bytes)
            self.assertTrue(torch.equal(send, sends[0]), "local cache quantization changed")
            calls.append(send.numel())
            out.copy_(gathered)

        with patch.object(packed, "ENABLED", True), patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(attn_cp_size=8),
        ), patch(
            "sglang.srt.layers.attention.dsa.utils.is_dsa_prefill_cp_round_robin_split",
            return_value=True,
        ), patch(
            "sglang.srt.layers.dp_attention.attn_cp_all_gather_into_tensor", all_gather
        ):
            self.assertTrue(packed.maybe_store(values[::world], positions[::world], batch,
                                               backend, pool, 3, weight, 1e-6, freqs))
            # The eighth scale byte is padding. Both paths leave its cache bytes zero.
            self.assertTrue(torch.equal(raw, reference), f"{m=}, {strided=}")
            raw.fill_(77)
            owns[0] = False
            self.assertTrue(packed.maybe_store(values[::world], positions[::world], batch,
                                               backend, pool, 3, weight, 1e-6, freqs))
            self.assertTrue(torch.all(raw == 77).item())
            self.assertEqual(len(calls), 2, "non-owner must participate in communication")

    def test_native_cache_bytes_and_layer_ownership(self):
        for m, strided in ((4096, False), (4096, True)):
            with self.subTest(m=m, strided=strided):
                self.check_case(m, strided)

    def test_nondefault_stream(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            self.check_case(4096, True)
        stream.synchronize()

    def test_disabled_helper_does_not_inspect_inputs(self):
        with patch.object(packed, "ENABLED", False):
            self.assertFalse(packed.maybe_store(*([None] * 9)))


if __name__ == "__main__":
    unittest.main()
