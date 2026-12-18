"""V12 data: exact language shares in the multilingual pretraining corpus."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from hgai11.mlcorpus import build_ml_corpus

EN = ("The river town wakes early. Fishermen check their nets while bakers open their shops, and children walk "
      "to school along the old stone bridge. Number {i} of the morning stories tells how the market fills with "
      "voices, fresh bread and baskets of apples before the sun is high.")
JA = ("川沿いの町は朝早く目を覚ます。漁師は網を確かめ、パン屋は店を開け、子どもたちは古い石橋を渡って学校へ向かう。"
      "朝の物語の第{i}話では、日が高くなる前に市場が人の声と焼きたてのパンとりんごのかごでいっぱいになる様子を描く。")


class ExactShares(unittest.TestCase):
    def build(self, mode, budget):
        d = Path(tempfile.mkdtemp())
        (d / "pre").mkdir()
        with (d / "pre" / "web.jsonl").open("w", encoding="utf-8") as f:
            for i in range(300):
                f.write(json.dumps({"text": EN.format(i=i) + f" Tag {i * 7919}.", "lang": "en"}) + "\n")
            for i in range(60):
                f.write(json.dumps({"text": JA.format(i=i) + f"記録{i * 104729}。", "lang": "ja"}) + "\n")
        return build_ml_corpus(d / "corpus.jsonl", pretrain_dirs=[d / "pre"], sft_dirs=[], budget=budget,
                               budget_mode=mode, seed=0)

    def test_exact_mode_reaches_every_share(self):
        budget = {"ko": 0.4, "en": 0.4, "ja": 0.2}
        st = self.build("exact", budget)
        present = sum(budget[l] for l in st["by_lang"] if l in budget)
        for lang, r in st["by_lang"].items():
            if lang in budget:
                self.assertAlmostEqual(r["share"], budget[lang] / present, delta=0.06, msg=(lang, st["by_lang"]))
        self.assertIn(st["limited_by"], budget)

    def test_cap_mode_unchanged(self):
        st = self.build("cap", {"ko": 0.4, "en": 0.4, "ja": 0.2})
        self.assertEqual(st["budget_mode"], "cap")
        self.assertIsNone(st["limited_by"])


if __name__ == "__main__":
    unittest.main()
