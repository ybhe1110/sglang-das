import unittest
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import patch

from sglang.srt.managers import hcu_terminal_prefill as terminal
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="stage-a-test-cpu")


def request(**fields):
    result = NS(sampling_params=NS(max_new_tokens=1), output_ids=[],
                inflight_middle_chunks=0, is_retracted=False,
                finished=lambda: False, beam_group=None,
                extend_end=8, full_untruncated_fill_ids=list(range(8)))
    result.__dict__.update(fields)
    return result


class TestHcuTerminalPrefill(CustomTestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.stack.enter_context(patch.object(terminal, "ENABLED", True))
        self.stack.enter_context(patch.object(terminal, "WHOLE_BATCH", True))
        self.disagg = NS(disaggregation_mode="null")
        self.stack.enter_context(patch(
            "sglang.srt.runtime_context.get_disagg", return_value=self.disagg
        ))
        self.addCleanup(self.stack.close)

    def scheduler(self):
        batch = NS(forward_mode=NS(is_extend_without_speculative=lambda: True),
                   chunked_req=None, reqs=[request(), request()])
        return NS(is_generation=True, attn_dp_enabled=False,
                  spec_algorithm=NS(is_none=lambda: True), last_batch=batch,
                  result_queue=[(batch, NS(has_sampled_token_ids=True))])

    def test_terminal_result_is_consumed_without_request_mutation(self):
        scheduler = self.scheduler()
        original = scheduler.last_batch.reqs[0].__dict__.copy()
        self.assertTrue(terminal.should_drain(scheduler))
        self.assertEqual(scheduler.last_batch.reqs[0].__dict__, original)

    def test_drain_requires_actual_sample_and_supported_mode(self):
        for field, value in (("is_generation", False), ("attn_dp_enabled", True),
                             ("spec_algorithm", NS(is_none=lambda: False)),
                             ("last_batch", None), ("result_queue", [])):
            with self.subTest(field=field):
                scheduler = self.scheduler()
                setattr(scheduler, field, value)
                self.assertFalse(terminal.should_drain(scheduler))
        for field, value in (("chunked_req", object()), ("reqs", []),
                             ("forward_mode", NS(is_extend_without_speculative=lambda: False))):
            scheduler = self.scheduler()
            setattr(scheduler.last_batch, field, value)
            self.assertFalse(terminal.should_drain(scheduler))
        scheduler = self.scheduler()
        scheduler.result_queue[0][1].has_sampled_token_ids = False
        self.assertFalse(terminal.should_drain(scheduler))
        with patch.object(terminal, "ENABLED", False):
            self.assertFalse(terminal.should_drain(self.scheduler()))

    def test_incomplete_or_multitoken_requests_keep_original_path(self):
        fields = (("sampling_params", NS(max_new_tokens=2)), ("output_ids", [1]),
                  ("inflight_middle_chunks", 1), ("is_retracted", True),
                  ("finished", lambda: True), ("beam_group", object()))
        for field, value in fields:
            with self.subTest(field=field):
                scheduler = self.scheduler()
                setattr(scheduler.last_batch.reqs[0], field, value)
                self.assertFalse(terminal.should_drain(scheduler))

    def test_complete_chunk_defers_partial_request_with_pending_middle_result(self):
        # The previous middle chunk is still pending under overlap scheduling.
        # Deferring new work is safe; draining this result must still wait.
        final = request(inflight_middle_chunks=1)
        adder = NS(can_run_list=[final], new_chunked_req=None, dllm_config=None)
        self.assertTrue(terminal.keep_complete_terminal_batch(adder, request()))
        scheduler = self.scheduler()
        scheduler.last_batch.reqs = [final]
        self.assertFalse(terminal.should_drain(scheduler))
        final.inflight_middle_chunks = 0
        self.assertTrue(terminal.should_drain(scheduler))

    def test_disabled_guard_does_not_require_runtime_context(self):
        for flag in ("ENABLED", "WHOLE_BATCH"):
            with self.subTest(flag=flag), patch.object(terminal, flag, False), patch(
                "sglang.srt.runtime_context.get_disagg",
                side_effect=ValueError("config namespace 'disagg' not published"),
            ) as get_disagg:
                self.assertFalse(terminal.keep_complete_terminal_batch(NS(), NS()))
                get_disagg.assert_not_called()

    def test_pd_prefill_keeps_mixed_chunk_admission(self):
        final = request(inflight_middle_chunks=1)
        candidate = request()
        adder = NS(can_run_list=[final], new_chunked_req=None, dllm_config=None)
        self.assertTrue(terminal.keep_complete_terminal_batch(adder, candidate))
        self.disagg.disaggregation_mode = "prefill"
        before = final.__dict__.copy()
        self.assertFalse(terminal.keep_complete_terminal_batch(adder, candidate))
        self.assertEqual(final.__dict__, before)
        self.disagg.disaggregation_mode = "decode"
        self.assertTrue(terminal.keep_complete_terminal_batch(adder, candidate))

    def test_defer_partial_extra_request_only_after_complete_batch(self):
        adder = NS(can_run_list=[request()], new_chunked_req=None, dllm_config=None)
        self.assertTrue(terminal.keep_complete_terminal_batch(adder, request()))
        for field, value in (("can_run_list", []), ("new_chunked_req", object()),
                             ("dllm_config", object())):
            original = getattr(adder, field)
            setattr(adder, field, value)
            self.assertFalse(terminal.keep_complete_terminal_batch(adder, request()))
            setattr(adder, field, original)
        adder.can_run_list[0].extend_end = 4
        self.assertFalse(terminal.keep_complete_terminal_batch(adder, request()))
        adder.can_run_list[0].extend_end = 8
        self.assertFalse(terminal.keep_complete_terminal_batch(
            adder, request(sampling_params=NS(max_new_tokens=2))))
        with patch.object(terminal, "WHOLE_BATCH", False):
            self.assertFalse(terminal.keep_complete_terminal_batch(adder, request()))


if __name__ == "__main__":
    unittest.main()
