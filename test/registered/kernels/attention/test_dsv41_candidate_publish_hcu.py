import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import hcu_candidate_publish as publish
from sglang.srt.layers.attention.dsv4.candidate_indexer import select_candidate_blocks
from sglang.srt.utils import is_hcu
from sglang.test.ci.ci_register import register_hcu_ci
from sglang.test.test_utils import CustomTestCase

register_hcu_ci(est_time=40, suite="stage-b-test-1-hcu-small")


@unittest.skipUnless(torch.cuda.is_available() and is_hcu(), "HCU required")
class TestCandidatePublishHcu(CustomTestCase):
    @staticmethod
    def inputs(width, kind):
        rows = 32
        lens = torch.tensor(
            [0, 1, 7, 8, 9, 16376, 16384, width - 1] * 4,
            dtype=torch.int32, device="cuda",
        ).clamp_max(width)
        if kind == "random":
            torch.manual_seed(20261119)
            scores = torch.randn(rows, width, device="cuda")
        elif kind == "ties":
            scores = torch.zeros(rows, width, device="cuda")
        else:
            scores = torch.full((rows, width), -torch.inf, device="cuda")
        # Unreachable logits may contain arbitrary data. Selection must use lens.
        scores.masked_fill_(
            torch.arange(width, device="cuda")[None, :] >= lens[:, None], 1e20
        )
        return scores, lens

    def check_case(self, width, kind):
        scores, lens = self.inputs(width, kind)
        reference = scores.clone()
        reference.masked_fill_(
            torch.arange(width, device="cuda")[None, :] >= lens[:, None], -torch.inf
        )
        _, expected = select_candidate_blocks(reference, lens[:, None], 2048, 8,
                                               return_block_ids=True)
        destination = torch.full((36, 2048), -77, device="cuda", dtype=torch.int32)
        actual = publish.select_ids(scores, lens, out=destination[2:34])
        self.assertEqual(actual.data_ptr(), destination[2:].data_ptr())
        self.assertTrue(torch.equal(actual, expected), f"{width=}, {kind=}")
        self.assertTrue(torch.all(destination[:2] == -77).item())
        self.assertTrue(torch.all(destination[34:] == -77).item())

    def test_candidate_ids_match_existing_selector(self):
        for width in (16384, 32772, 65536, 131072):
            for kind in ("random", "ties", "negative_infinity"):
                with self.subTest(width=width, kind=kind):
                    self.check_case(width, kind)

    def test_nondefault_stream(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            self.check_case(32768, "random")
        stream.synchronize()

    def test_graph_replay_updates_input_and_lengths(self):
        scores, lens = self.inputs(32768, "random")
        out = torch.empty((32, 2048), dtype=torch.int32, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            publish.select_ids(scores, lens, out=out)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            publish.select_ids(scores, lens, out=out)
        for kind in ("ties", "random"):
            new_scores, new_lens = self.inputs(32768, kind)
            scores.copy_(new_scores)
            lens.copy_(new_lens.roll(3))
            graph.replay()
            expected_scores = scores.clone().masked_fill_(
                torch.arange(32768, device="cuda")[None, :] >= lens[:, None],
                -torch.inf,
            )
            _, expected = select_candidate_blocks(
                expected_scores, lens[:, None], 2048, 8, return_block_ids=True
            )
            self.assertTrue(torch.equal(out, expected))

    def test_unsupported_paths_keep_fallback(self):
        scores = torch.empty((16, 16384), dtype=torch.float32)
        lens = torch.empty(16, dtype=torch.int32)
        with patch.object(publish, "ENABLED", True):
            self.assertFalse(publish.supports(scores, lens, 2048, 8))
        scores, lens = self.inputs(16384, "random")
        with patch.object(publish, "ENABLED", False):
            self.assertFalse(publish.supports(scores, lens, 2048, 8))
        with patch.object(publish, "ENABLED", True):
            self.assertFalse(publish.supports(scores, lens, 2048, 8))
            scores = torch.empty((512, 65536), device="cuda")
            lens = torch.empty(512, device="cuda", dtype=torch.int32)
            self.assertTrue(publish.supports(scores, lens, 2048, 8))
            self.assertFalse(publish.supports(scores, lens, 1024, 8))
            self.assertFalse(publish.supports(scores[:8], lens[:8], 2048, 8))
            self.assertFalse(publish.supports(scores.half(), lens, 2048, 8))


if __name__ == "__main__":
    unittest.main()
