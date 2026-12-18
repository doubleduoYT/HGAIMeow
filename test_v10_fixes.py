#!/usr/bin/env python3
"""Regression tests for Phase 0 fixes in the v10 runtime (no torch needed)."""
from __future__ import annotations
import re
import unittest

import hgai_core as h
from hgaim_v16_grounded import detect_games


class RegexFixTests(unittest.TestCase):
    def test_unknown_metadata_is_refused_with_spaces_and_english(self):
        engine = h.HGAIEngine(load_model=False)
        for q in ["Gunsaw 출시 연도 알려줘", "Gunsaw 개발자 몇 살이야?",
                  "What is the release date of Gunsaw?", "How old is the Gunsaw developer?"]:
            engine.history.clear()
            answer = engine.reply(q, mode="hybrid")
            self.assertTrue(re.search(r"근거|verified|reference", answer), (q, answer))

    def test_changed_game_context_word_boundaries(self):
        self.assertIn("Changed", detect_games("what is the game changed about puro"))
        self.assertNotIn("Changed", detect_games("i changed my password"))


class SplitTests(unittest.TestCase):
    def test_variants_share_base_key(self):
        keys = {h.base_question_key(q) for q in
                ["TCP가 뭐야?", "궁금한데 TCP가 뭐야?", "TCP 설명해줘", "TCP 좀 알려줘", "혹시 TCP 뭐임"]}
        self.assertEqual(len(keys), 1, keys)

    def test_no_base_question_leaks_into_validation(self):
        pairs = h.training_pairs(h.BASE_DIR / "train.txt")
        tr, va = h.split_pairs(pairs)
        self.assertTrue(va)
        trk = {h.base_question_key(q) for q, _ in tr}
        self.assertFalse(trk & {h.base_question_key(q) for q, _ in va})


if __name__ == "__main__":
    unittest.main()
