"""Regression tests for empty neural replies (early <|end|>).

    python -m unittest test_v11_generation
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from test_v11_runtime import TMP, _tiny_npz  # noqa: E402


class EarlyEndTests(unittest.TestCase):
    def setUp(self):
        import torch

        from hgai11.chat_format import encode_dialogue
        from hgai11.train import load_checkpoint
        pt, self.npz = _tiny_npz()
        self.model, self.tok, _ = load_checkpoint(pt)
        self.prompt, _ = encode_dialogue(self.tok, [{"role": "user", "content": "안녕"}], add_generation_prompt=True)
        self.stop = {self.tok.end, self.tok.eos, self.tok.pad, *self.tok.special.values()}
        with torch.no_grad():
            first = self.model(torch.tensor([self.prompt]))[0][0, -1]
        # Pick whichever stop id we bias: make the model end the turn at once.
        self.bias = torch.zeros_like(first)
        self.bias[self.tok.end] = 1e4

    def _patched(self, bias):
        import torch
        real = self.model.forward

        def fwd(idx, targets=None, cache=None):
            logits, loss = real(idx, targets, cache=cache)
            return logits + bias.to(logits.dtype), loss
        self.model.forward = fwd
        return real

    def test_torch_min_new_tokens(self):
        from hgai11.generate import generate
        real = self._patched(self.bias)
        try:
            self.assertEqual(generate(self.model, self.prompt, self.stop, 8, temperature=0), [])  # the bug
            out = generate(self.model, self.prompt, self.stop, 8, temperature=0, min_new_tokens=1)
            self.assertTrue(out)
            self.assertNotIn(out[0], self.stop)
            ids, logp = generate(self.model, self.prompt, self.stop, 8, temperature=0.7, seed=1,
                                 min_new_tokens=1, return_logprob=True)
            self.assertTrue(ids)
            self.assertLess(logp, -5)  # confidence keeps the real (low) probability of the forced token
        finally:
            self.model.forward = real

    def test_numpy_min_new_tokens(self):
        import numpy as np

        from hgai11.npmodel import NumpyLM
        nm = NumpyLM(self.npz, weights="int8")
        real = nm.forward
        b = self.bias.numpy().astype(np.float32)

        def fwd(ids, cache, all_positions=False):
            return real(ids, cache, all_positions=all_positions) + b
        nm.forward = fwd
        self.assertEqual(nm.generate(self.prompt, self.stop, 8, temperature=0), [])
        out = nm.generate(self.prompt, self.stop, 8, temperature=0, min_new_tokens=1)
        self.assertTrue(out and out[0] not in self.stop)

    def test_engine_never_returns_empty_neural_text(self):
        from hgai11.engine import HGAIEngineV11
        e = HGAIEngineV11(str(self.npz), neural="on", backend="numpy", seed=3)
        real = e.backend.model.forward
        import numpy as np
        b = self.bias.numpy().astype(np.float32)
        e.backend.model.forward = lambda ids, cache, all_positions=False: real(ids, cache, all_positions=all_positions) + b
        text, _ = e._generate("안녕", [], 0.0, 8)
        self.assertTrue(text.strip())


if __name__ == "__main__":
    unittest.main()
