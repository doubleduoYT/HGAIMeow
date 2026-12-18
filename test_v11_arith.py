"""Word arithmetic in 8 languages, the wrong-arithmetic check, and the guards that
keep a retrieved answer about something else from being sent.

    python -m unittest test_v11_arith
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from hgai11.arith import arithmetic_reasons, foreign_numbers, proper_names, word_arithmetic  # noqa: E402
from hgai11.checks import check_reply  # noqa: E402


class WordArithmeticTests(unittest.TestCase):
    def test_eight_languages(self):
        qs = ["137 더하기 86은?", "What is 137 plus 86?", "137と86の和は？", "137加86是多少？", "137加86等於多少？",
              "Сколько будет 137 плюс 86?", "¿Cuánto es 137 más 86?", "Quanto é 137 mais 86?"]
        for q in qs:
            self.assertEqual(word_arithmetic(q), "223", q)

    def test_other_operators(self):
        self.assertEqual(word_arithmetic("20 빼기 7은?"), "13")
        self.assertEqual(word_arithmetic("What is 6 times 7?"), "42")
        self.assertEqual(word_arithmetic("12 divided by 4"), "3")
        self.assertEqual(word_arithmetic("10 나누기 4"), "2.5")
        self.assertEqual(word_arithmetic("6と7の積は？"), "42")

    def test_not_arithmetic(self):
        self.assertIsNone(word_arithmetic("12 나누기 0은?"))
        self.assertIsNone(word_arithmetic("Me voy por 2 días con 3 amigos"))
        self.assertIsNone(word_arithmetic("고양이는 몇 살까지 살아?"))

    def test_wrong_arithmetic_rejected(self):
        self.assertEqual(arithmetic_reasons("137 ÷ 8 = 24なので"), ["wrong_arithmetic"])
        self.assertEqual(arithmetic_reasons("137 + 86 = 223"), [])
        self.assertEqual(arithmetic_reasons("10 / 3 = 3.33"), [])
        self.assertIn("wrong_arithmetic", check_reply("137加86是多少？", "137 - 86 = 24。", lang="zh-Hans").reasons)

    def test_foreign_numbers(self):
        self.assertTrue(foreign_numbers("계산하면 45다냥", "137 더하기 86은?"))
        self.assertFalse(foreign_numbers("계산하면 223다냥", "137 더하기 86은?"))
        self.assertFalse(foreign_numbers("7429였다냥", "내 배낭 번호가 뭐였지?"))       # no numbers asked
        self.assertFalse(foreign_numbers("7429", "번호 7429 맞지?", "7429"))

    def test_proper_names(self):
        self.assertEqual(proper_names("Which city is the capital of Canada?"), {"canada"})
        self.assertFalse(proper_names("Which city is the capital of Canada?") & proper_names("X Tokyo is the capital of Japan"))


class EngineArithmeticTests(unittest.TestCase):
    def test_engine_answers_word_arithmetic_by_rule(self):
        from hgai11.engine import HGAIEngineV11
        from test_v11_runtime import _tiny_npz
        pt, _ = _tiny_npz()
        eng = HGAIEngineV11(pt, seed=1, neural="off", threads=1)
        for q, want in [("137 더하기 86은?", "223"), ("What is 137 plus 86?", "223"), ("137と86の和は？", "223"),
                        ("¿Cuánto es 137 más 86?", "223")]:
            eng.reset()
            tr = {}
            a = eng.reply(q, temperature=0, trace=tr)
            self.assertIn(want, a, q)
            self.assertEqual(tr["route"], "rule", q)
            self.assertNotIn("45", a)


if __name__ == "__main__":
    unittest.main()
