import unittest

import numpy as np

from hgai11.gen.audit import audit, correct
from hgai11.gen.build import LANGS, build
from hgai11.npmodel import NumpyLM
from hgai11.sft_data import build_sft


class GeneratedTest(unittest.TestCase):
    def test_bank(self):
        rows = build()
        stats = audit(rows)
        self.assertFalse(stats["checks_flagged"])
        self.assertEqual(stats["duplicate_prompt_rate"], 0)
        self.assertGreaterEqual(stats["rows"], 10000)
        self.assertEqual(stats["max_shape"], 28)
        self.assertEqual(set(stats["languages"]), set(LANGS))
        self.assertEqual(
            {r["reply_lang"] for r in rows if r["category"] == "translation"},
            set(LANGS),
        )
        self.assertEqual(
            {r["lang"] for r in rows if len(r["messages"]) == 4}, set(LANGS)
        )
        self.assertFalse(correct("order", "(4 + 2) × 5", "14"))
        self.assertFalse(correct("clock", "10:50 + 25", "11:25"))

    def test_integrated(self):
        train, val, _ = build_sft(profile="pi-ml")
        gen = [r for r in train if r["source"] == "hgaim-gen"]
        self.assertGreaterEqual(len(gen), 10000)
        self.assertFalse({r["group"] for r in gen} & {r["group"] for r in val})
        from hgai11.sft_data import disjoint_validation
        self.assertEqual(disjoint_validation(train, val), val)
        self.assertFalse(any(r["source"] == "stitched" for r in train))

    def test_chunked_projection(self):
        m = object.__new__(NumpyLM)
        rng = np.random.default_rng(9)
        m.emb = None
        m.emb_q = rng.integers(-127, 128, (2051, 32), dtype=np.int8)
        m.emb_s = rng.random(2051, dtype=np.float32)
        h = rng.random((1, 32), dtype=np.float32)
        np.testing.assert_allclose(
            m._logits(h),
            (m.emb_q.astype(np.float32) @ h[0] * m.emb_s)[None],
            atol=0.0001,
        )
