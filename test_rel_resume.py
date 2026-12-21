import json
import unittest
from unittest.mock import patch

from hgai11.arith_holdout import ITEMS, overlaps, reserved, slices
from hgai11.runtime_info import runtime_info_question


class RuntimeInfo(unittest.TestCase):
    def test_informal_definitions(self):
        for q, lg in [("Fotossíntese é o quê?", "pt"), ("Isso é o que?", "pt"),
                      ("量子力学是啥呀？", "zh-Hans"), ("重力是啥？", "zh-Hant")]:
            self.assertTrue(runtime_info_question(q, lg))
        self.assertFalse(runtime_info_question("O livro é o que eu queria.", "pt"))

    def test_failed_generation(self):
        from hgai11.engine import HGAIEngineV11
        from hgai11.checks import is_info_question
        self.assertFalse(is_info_question("何本ですか？"))
        self.assertFalse(runtime_info_question("Which AI model are you?", "en"))
        self.assertFalse(runtime_info_question("君は誰？", "ja"))
        self.assertTrue(runtime_info_question("Who invented the telephone?", "en"))
        e = HGAIEngineV11(None, seed=1)
        e.backend, e.profile = object(), "pi-ml"
        for lang, fact, social in [
            ("ko", "한 시간은 몇 분이야?", "오늘 저녁 뭐 먹을까?"),
            ("en", "Where is Lisbon?", "How are you?"),
            ("ja", "犬の足は何本？", "何して遊ぼう？"),
            ("zh-Hans", "一年有几天？", "你是谁？"),
            ("zh-Hant", "一年有幾天？", "你是誰？"),
            ("ru", "Сколько часов в сутках?", "Как дела?"),
            ("es", "¿Cuántos meses tiene un año?", "¿Quién eres?"),
            ("pt", "Quantos meses tem um ano?", "Quem é você?"),
        ]:
            for q, expected in [(fact, True), (social, False)]:
                with self.subTest(lang=lang, q=q), patch.object(e, "_generate", return_value=("", -10)):
                    self.assertEqual(runtime_info_question(q, lang), expected)
                    e.reset()
                    e.last_lang = lang
                    tr = {}
                    reply = e._reply_guarded(q, 0.3, 40, tr)
                    self.assertEqual(tr["abstain_kind"], "unverified" if expected else "generation_failed")
                    self.assertIn(reply, e.context_excluded)
                    self.assertNotIn(reply, str(e.prompt_history()))


class Holdout(unittest.TestCase):
    def test_all_turns(self):
        pairs = reserved()
        a, b = next(iter(pairs))
        messages = [{"role": "user", "content": "hello"}, {"role": "user", "content": f"{b} × {a}"}]
        self.assertEqual(list(overlaps(messages, pairs)), [(a, b)])

    def test_slices(self):
        self.assertIn("carry", set(slices(dict(a=490, b=20, op="+", answer=510))))
        self.assertEqual(set(slices(dict(a=89, b=103, op="-", answer=-14))), {"negative", "borrow", "multi_digit"})
        self.assertNotIn("borrow", set(slices(dict(a=99, b=12, op="-", answer=87))))
        from scripts.arith_generalization import score
        items = list(map(json.loads, ITEMS.read_text().splitlines()))
        s, _ = score(items, [""] * len(items), {})
        self.assertEqual(s["source_screened"]["n"], 251)
        self.assertEqual(s["seen"]["n"], 96)
