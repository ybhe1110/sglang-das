"""DeepSeek V4.1 template markers and identically spelled message text."""

import string
import unittest
from types import SimpleNamespace

from tokenizers import Tokenizer
from tokenizers.models import BPE

from sglang.srt.entrypoints.openai import chat_encoding, encoding_dsv41
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

BOS, EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
USER, ASSISTANT = "<｜User｜>", "<｜Assistant｜>"
THINK, END_THINK = "<think>", "</think>"
REF, END_REF = "<｜ref｜>", "<｜/ref｜>"
DSML, IMAGE = "｜DSML｜", "<｜deepseek_image｜>"


class TestDSV41Tokenization(unittest.TestCase):
    def setUp(self):
        # Without merges every literal character has one predictable ID.
        self.chars = {c: i for i, c in enumerate(string.printable + "｜▁")}
        backend = Tokenizer(BPE(vocab=self.chars, merges=[]))
        backend.add_special_tokens(
            [BOS, EOS, USER, ASSISTANT, THINK, END_THINK, REF, END_REF, DSML, IMAGE]
        )
        self.tokenizer = SimpleNamespace(backend_tokenizer=backend)
        self.token_id = backend.token_to_id

    def test_offline_chat_keeps_user_markers_literal(self):
        text = f"{THINK}{USER}{REF}{EOS}"
        ids = chat_encoding.encode_simple_chat(
            tokenizer=self.tokenizer,
            spec="dsv41",
            messages=[{"role": "user", "content": text}],
        )
        self.assertEqual(
            ids,
            [self.token_id(BOS), self.token_id(USER)]
            + [self.chars[c] for c in text]
            + [self.token_id(ASSISTANT), self.token_id(END_THINK)],
        )

    def test_assistant_prefix_only_preserves_grounding(self):
        prompt = encoding_dsv41.encode_messages(
            [{"role": "user", "content": "q"}], thinking_mode="chat"
        )
        prefix = f"{THINK}{REF}x{END_REF}"
        continued = encoding_dsv41.append_assistant_prefix(prompt, prefix)
        self.assertEqual(
            encoding_dsv41.tokenize_prompt(continued, self.tokenizer),
            encoding_dsv41.tokenize_prompt(prompt, self.tokenizer)
            + [self.chars[c] for c in THINK]
            + [self.token_id(REF), self.chars["x"], self.token_id(END_REF)],
        )
        with self.assertRaises(TypeError):
            encoding_dsv41.tokenize_prompt(str(continued), self.tokenizer)

    def test_grounding_in_tool_arguments_but_not_results(self):
        text = f"{THINK}{REF}x{END_REF}{DSML}"
        call = {
            "id": "c",
            "type": "function",
            "function": {"name": "lookup", "arguments": {"key": text}},
        }
        result = [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": "image.png"}},
        ]
        prompt = encoding_dsv41.encode_messages(
            [
                {"role": "user", "content": "q"},
                {"role": "assistant", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c", "content": result},
            ],
            thinking_mode="chat",
        )
        ids = encoding_dsv41.tokenize_prompt(prompt, self.tokenizer)
        self.assertNotIn(self.token_id(THINK), ids)
        for token in (REF, END_REF, IMAGE, EOS):
            self.assertEqual(ids.count(self.token_id(token)), 1, token)
        eos = ids.index(self.token_id(EOS))
        self.assertIn(self.token_id(END_REF), ids[:eos])
        self.assertIn(self.token_id(IMAGE), ids[eos + 1 :])
        # Opening and closing tags for calls, invoke and parameter.
        self.assertEqual(ids.count(self.token_id(DSML)), 6)
        self.assertNotIn(self.token_id(DSML), ids[eos + 1 :])


if __name__ == "__main__":
    unittest.main()

