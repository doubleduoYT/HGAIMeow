"""REL-11: the web-chat failure sets (hgai11/gen/rel11), their evaluation set and the training plan."""
import json
import random
import re
import unittest
from collections import Counter
from pathlib import Path

import yaml

from hgai11.evalguard import grams

ROOT = Path(__file__).resolve().parent
LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")


def norm(s):
    return re.sub(r"[\W_]+", "", s.casefold())


class EvalSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(l) for l in (ROOT / "data/eval_release/rel11_v1.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_every_kind_in_every_language(self):
        self.assertEqual(len({r["id"] for r in self.rows}), len(self.rows))
        kinds = Counter((r["kind"], r["user_lang"]) for r in self.rows)
        for k in {r["kind"] for r in self.rows}:
            self.assertEqual({l for (kk, l) in kinds if kk == k}, set(LANGS), k)

    def test_patterns_are_lists_of_regexes(self):
        for r in self.rows:
            for k in ("need", "forbid"):
                v = r.get(k, [])
                self.assertIsInstance(v, list, (r["id"], k))
                for x in v:
                    re.compile(x)

    def test_written_by_the_script(self):
        import runpy
        g = runpy.run_path(str(ROOT / "scripts/gen_rel11_eval.py"))
        self.assertEqual([json.dumps(r, ensure_ascii=False) for r in g["rows"]],
                         [json.dumps(r, ensure_ascii=False) for r in self.rows])

    def test_judged_like_rel10(self):
        from scripts.eval_rel10 import SETS, TONE_SETS, judge10
        self.assertIn("rel11", SETS)
        self.assertIn("rel11", TONE_SETS)
        sc = next(r for r in self.rows if r["id"] == "r11-arith-ko-01")
        self.assertTrue(judge10(sc, {"replies": ["계산하면 144다냥 :3"]})["ok"])
        self.assertFalse(judge10(sc, {"replies": ["12 ÷ 12 = 2."]})["ok"])
        sc = next(r for r in self.rows if r["id"] == "r11-catreq-ko-00")
        self.assertFalse(judge10(sc, {"replies": ["好的,接下來我會以正式的語氣為您解答。"]})["ok"])
        self.assertTrue(judge10(sc, {"replies": ["좋아, 이제부터 고양이 말투로 말할게냥!"]})["ok"])
        sc = next(r for r in self.rows if r["id"] == "r11-game-ko-00")
        self.assertFalse(judge10(sc, {"replies": ["Casual는 AI 모델이다냥"]})["ok"])


class Generator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hgai11.gen import rel11
        cls.rows, cls.stats = rel11.build(scale=0.3)
        cls.eval_turns = [t for l in (ROOT / "data/eval_release/rel11_v1.jsonl").read_text(encoding="utf-8").splitlines()
                          for t in json.loads(l)["turns"]]

    def test_no_evaluation_wording(self):
        keys = {norm(t) for t in self.eval_turns}
        gs = [(t, grams(t)) for t in self.eval_turns]
        for r in self.rows:
            for m in r["messages"]:
                if m["role"] != "user":
                    continue
                self.assertNotIn(norm(m["content"]), keys, m["content"])
                g = grams(m["content"])
                for t, h in gs:
                    if len(norm(t)) >= 8:
                        self.assertLess(len(g & h) / len(g | h), 0.7, (m["content"], t))

    def test_kinds_and_languages(self):
        self.assertEqual(set(self.stats["by_lang"]), set(LANGS))
        self.assertTrue({"cat_on", "lang", "ability", "projects", "game", "story", "code_ask", "code", "arith"} <= set(self.stats["by_kind"]))

    def test_cat_request_is_answered_with_the_cat_voice_in_the_users_language(self):
        from hgai11.langs import detect_lang
        from hgai11.persona import nyang_count, profile
        for r in self.rows:
            if r["situation"] != "cat_on":
                continue
            i = r["tones"].index("cat")
            a = r["messages"][2 * i + 1]["content"]
            self.assertTrue(profile(a, r["lang"])["total"] or nyang_count(a), a)
            self.assertEqual((detect_lang(a, r["lang"]) or r["lang"])[:2], r["lang"][:2], a)

    def test_language_request_keeps_the_voice_and_answers_in_that_language(self):
        from hgai11.langs import detect_lang
        n = 0
        for r in self.rows:
            if r["situation"] != "lang" or r["tones"][0] != "cat":
                continue
            out = r.get("reply_lang", r["lang"])
            a = r["messages"][1]["content"]
            self.assertEqual((detect_lang(a, out) or out)[:2], out[:2], a)
            self.assertNotRegex(a, "평범|plain|普通|обычн|normal")
            n += 1
        self.assertGreater(n, 100)

    def test_projects_name_only_known_facts(self):
        for r in self.rows:
            if r["situation"] in ("projects", "game"):
                for m in r["messages"][1::2]:
                    self.assertNotRegex(m["content"], r"(?i)\bAI (?:model|모델)\b.*Casualties|Casualties[^.]*(?:AI 모델|an AI)")

    def test_code_answers_the_request(self):
        for r in self.rows:
            if r["situation"] != "code":
                continue
            q, a = r["messages"][-2]["content"], r["messages"][-1]["content"]
            if re.search("(?i)discord", q):
                self.assertIn("discord", a)
            if re.search("FizzBuzz", q):
                self.assertIn("Fizz", a)

    def test_arithmetic_is_right(self):
        from hgai11.arith import word_arithmetic
        for r in self.rows:
            if r["situation"] == "arith":
                q, a = r["messages"][0]["content"], r["messages"][1]["content"]
                v = word_arithmetic(q)
                if v is not None:
                    self.assertIn(str(v), a, q)


class Runtime(unittest.TestCase):
    """Hybrid: the identity intents the web chat showed missing, and no code fallback for "learn programming"."""

    def test_identity_intents(self):
        from hgai11.identity import intent
        for q, lang, want in [("HGSoft 프로젝트 소개해줘", "ko", "projects"), ("Introduce HGSoft's projects to me", "en", "projects"),
                              ("介绍一下HGSoft的项目", "zh-Hans", "projects"), ("Who is DoubDu", "en", "developer"),
                              ("DoubDu是做什么的？", "zh-Hans", "developer"), ("너는 뭘 할 수 있니?", "ko", "ability"),
                              ("So what are you able to do?", "en", "ability"), ("А что ты вообще умеешь?", "ru", "ability"),
                              ("HGSoft가 뭐야?", "ko", "org"), ("너 누구야?", "ko", "who_are_you")]:
            self.assertEqual(intent(q, lang), want, q)
        for q, lang in [("오늘 뭐 할 수 있을까?", "ko"), ("我能做什么？", "zh-Hans"), ("덥듀도 너처럼 고양이 AI야?", "ko")]:
            self.assertNotIn(intent(q, lang), ("ability", "developer"), q)

    def test_learning_to_program_is_not_a_failed_code_request(self):
        from hgai11.fallbacks import kind_of
        for q, lang in [("该怎么开始学编程？", "zh-Hans"), ("プログラミングの勉強はどう始めればいい？", "ja"), ("¿Cómo empiezo a aprender programación?", "es")]:
            self.assertNotEqual(kind_of(q, lang), "code", q)
        for q, lang in [("用Python写个函数", "zh-Hans"), ("Pythonで関数を書いて", "ja")]:
            self.assertEqual(kind_of(q, lang), "code", q)


class Plan(unittest.TestCase):
    def test_config(self):
        c = json.loads((ROOT / "SFT_REL11.json").read_text(encoding="utf-8"))
        self.assertEqual(c, json.loads((ROOT / "SFT_REL_NEXT.json").read_text(encoding="utf-8")))
        self.assertEqual(set(c["variants"]), {"REL11A", "REL11B"})
        a, b = c["variants"]["REL11A"], c["variants"]["REL11B"]
        self.assertEqual(a["merge"], b["merge"])      # only the starting checkpoint differs
        self.assertIn("data/sft_v12/rel11_20261228.jsonl", a["merge"])
        self.assertEqual(a["merge"][-1], "rel11")
        self.assertEqual({a["sft_init_from"]["artifact"], b["sft_init_from"]["artifact"]},
                         {"ablation-REL10A-unapproved", "ablation-REL10B-unapproved"})

    def test_mix(self):
        from hgai11.sft_data import MIX_PRESETS
        m = MIX_PRESETS["rel11"]
        self.assertLess(sum(m.values()), 0.8)
        self.assertTrue({"rel11-tone", "rel11-identity", "rel11-task", "rel11-arith"} <= set(m))

    def test_tone_policy_leaves_the_sets_as_written(self):
        from hgai11.gen.tone_policy import situations
        r = {"source": "rel11-tone", "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}
        self.assertEqual(list(situations(r)), [])

    def test_session_starts_from_the_named_sft_checkpoint(self):
        wf = (ROOT / ".github/workflows/sft_ablation_session.yml").read_text(encoding="utf-8")
        yaml.safe_load(wf)
        self.assertIn("INIT_PATH", wf)
        self.assertIn("sft_init_from", wf)
        self.assertIn("INIT_PATH", (ROOT / "scripts/run_sft_half.sh").read_text(encoding="utf-8"))
        v12 = (ROOT / ".github/workflows/sft_ablation_v12.yml").read_text(encoding="utf-8")
        self.assertIn("python -m hgai11.gen.rel11 --write", v12)


if __name__ == "__main__":
    unittest.main()
