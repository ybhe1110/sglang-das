"""CPU checks for VERIFY6 reuse decisions without importing the HCU runtime."""

import ast
import unittest
from pathlib import Path


def load_policy():
    root = Path(__file__).resolve().parents[5]
    path = root / "python/sglang/srt/layers/attention/dsv41_ring_bound.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign) or getattr(node, "name", None) == "ring_action"
    ]
    scope = {}
    exec(compile(tree, str(path), "exec"), scope)
    return scope["ring_action"]


decide = load_policy()


def inputs(q):
    history = q // 6 * 128
    return dict(
        q=q,
        group=6 if q <= 48 else 1,
        target=True,
        draft=False,
        ragged=False,
        capturing=True,
        encoder=False,
        split=False,
        tokens=6,
        layout_rows=history + q,
        history_rows=history,
        swa_width=128,
        extra_width=512,
        capacity=256,
        swa_page=256,
        record_bytes=584,
        strides=(149504, 149760),
        workspace_pages=(history + q + 255) // 256,
        layout_match=True,
        view_match=True,
        signature=(1, 2, 3),
    )


class TestRingBound(unittest.TestCase):
    def test_refresh_boundaries(self):
        for q in (24, 48, 60, 72, 84, 96):
            last = None
            for layer in range(2, 40):
                action, last = decide(
                    **inputs(q), layer=layer, page=128 if layer < 20 else 256, last=last
                )
                refresh = layer in (2, 8, 14, 20, 24, 28, 32, 36)
                self.assertEqual(action, "refresh" if refresh else "reuse")

    def test_reject_stale_or_incompatible_history(self):
        args = dict(inputs(72), page=256, layer=20, last=None)
        _, key = decide(**args)
        args.update(layer=21, last=key)
        for name, value in dict(
            signature=(1, 2, 4),
            layer=22,
            page=128,
            ragged=True,
            capturing=False,
            draft=True,
            split=True,
            encoder=True,
            target=False,
            workspace_pages=6,
            view_match=False,
            layout_match=False,
            strides=(1, 2),
            tokens=5,
            last=None,
        ).items():
            with self.subTest(name=name):
                self.assertEqual(decide(**{**args, name: value}), ("fallback", None))


if __name__ == "__main__":
    unittest.main()
