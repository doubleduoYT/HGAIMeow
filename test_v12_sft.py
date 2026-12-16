"""V12: website failure sets, answer scoring, leakage guard and the checked skill dialogues."""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent

from hgai11.answerscore import list_items, numbers, run_reply_code, score
from hgai11.evalsets import protected_texts, skills_eval_items, web_eval


class WebSets(unittest.TestCase):
    def test_files_and_fields(self):
        rows = web_eval()
        reg = [r for r in rows if r["set"] == "web_regression_30"]
        rob = [r for r in rows if r["set"] == "web_robustness"]
        self.assertEqual(len(reg), 30)
        self.assertEqual(len(rob), 17)
        for r in rows:
            for k in ("id", "lang", "category", "prompt", "observed", "criteria", "failure_tags"):
                self.assertIn(k, r)
        self.assertEqual(len({r["id"] for r in rows}), len(rows))

    def test_automatic_scores_of_observed_replies_match_the_manual_baseline(self):
        reg = [r for r in web_eval() if r["set"] == "web_regression_30"]
        sc = [score(r, r["observed"]) for r in reg]
        self.assertEqual(sum(bool(s["strict"]) for s in sc), 1)      # manual: 1/30 fully correct
        self.assertEqual(sum(bool(s["partial"]) for s in sc), 5)     # 1 correct + 4 partially correct
        for r in reg:                                                  # the expected answers pass their own criteria
            if r["criteria"]["kind"] != "story":
                self.assertTrue(score(r, r["expected"])["strict"], r["id"])

    def test_protected(self):
        p = set(protected_texts())
        for r in web_eval() + skills_eval_items():
            self.assertIn(r["prompt"], p)


class Scoring(unittest.TestCase):
    def test_numbers_with_trailing_period(self):
        self.assertEqual(numbers("The answer is 37."), [37.0])
        self.assertEqual(numbers("1. 흰색 2.5 -3"), [1.0, 2.5, -3.0])

    def test_lists(self):
        self.assertEqual(list_items("좋아! 배, 망고, 포도."), ["배", "망고", "포도"])
        self.assertEqual(list_items("1. 고양이\n2. 기차\n3. 가방"), ["고양이", "기차", "가방"])
        it = {"criteria": {"kind": "list", "list_count": 3, "item_initial": "ㄱ"}, "prompt": "ㄱ"}
        self.assertTrue(score(it, "고양이, 기차, 가방.")["strict"])
        self.assertFalse(score(it, "고양이, 나비, 가방.")["strict"])

    def test_exact_and_arith(self):
        self.assertTrue(score({"criteria": {"kind": "exact", "exact": "7"}}, "7")["strict"])
        self.assertFalse(score({"criteria": {"kind": "exact", "exact": "7"}}, "7냥")["strict"])
        a = {"criteria": {"kind": "arith", "answer_number": 12}, "prompt": "고양이 3마리"}
        self.assertTrue(score(a, "4개씩 3마리니까 4 × 3 = 12개야.")["strict"])
        self.assertFalse(score(a, "12개다. 그런데 13개야.")["strict"])

    def test_code_exec_runs_only_safe_code(self):
        self.assertEqual(run_reply_code("```python\nprint(1 + 1)\n```"), "2")
        self.assertIsNone(run_reply_code("```python\nimport os\nprint(os.getcwd())\n```"))
        self.assertIsNone(run_reply_code("```python\nprint(__import__('os'))\n```"))
        self.assertIsNone(run_reply_code("no code here"))


class Guard(unittest.TestCase):
    def test_rules(self):
        from hgai11.evalguard import EvalGuard
        g = EvalGuard()
        self.assertEqual(g.user_reason("ㄴ"), "exact")               # one-character robustness input
        self.assertEqual(g.user_reason("???"), "exact")
        self.assertIsNotNone(g.user_reason("대한민국의 수도는 어디야"))
        self.assertIsNone(g.user_reason("프랑스의 수도는 어디야?"))
        self.assertEqual(g.answer_reason("정답: 대한민국의 수도는 서울이다냥."), "answer")


class SkillDialogues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hgai11.gen.v12 import build_v12
        cls.train, cls.held, cls.stats = build_v12()

    def test_size_languages_categories(self):
        self.assertGreater(len(self.train), 12000)
        langs = {r["lang"] for r in self.train}
        self.assertEqual(langs, {"ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt"})
        cats = {r["category"] for r in self.train}
        for c in ("math", "instruction", "knowledge", "identity", "uncertainty", "translation", "programming", "multiturn"):
            self.assertIn(c, cats)

    def test_deterministic(self):
        from hgai11.gen.v12 import build_v12
        t2, _, _ = build_v12()
        self.assertEqual(json.dumps(self.train[:200], ensure_ascii=False), json.dumps(t2[:200], ensure_ascii=False))

    def test_no_leak_and_heldout_disjoint(self):
        from hgai11.evalguard import EvalGuard
        g = EvalGuard()
        leaks = [r for r in self.train if g.messages_reason(r["messages"])]
        self.assertEqual(leaks, [])
        held = {r["prompt"] for r in skills_eval_items()}
        users = {m["content"] for r in self.train for m in r["messages"] if m["role"] == "user"}
        self.assertFalse(held & users)

    def test_no_cat_suffix_where_format_matters(self):
        cat = re.compile(r"냥|meow|にゃ|喵|мяу|miau", re.I)
        for r in self.train:
            if r["checked"] in ("exact", "code_exec", "translation"):
                self.assertFalse(cat.search(r["messages"][-1]["content"]), r["messages"])

    def test_answers_checked(self):
        from hgai11.answerscore import score as sc
        for r in self.train:
            if r["checked"] in ("arith", "list", "exact"):
                continue   # checked in build_v12 (gen.v12.check)
        for it in skills_eval_items():
            self.assertTrue(sc(it, it["reference"])["strict"], it["id"])

    def test_sft_build_includes_v12_only_when_asked(self):
        from hgai11.sft_data import build_sft
        base, _, _ = build_sft(profile="pi-ml")
        v12, _, _ = build_sft(profile="pi-ml", v12=True)
        self.assertFalse(any(e["source"].startswith("v12-") for e in base))
        self.assertGreater(sum(e["source"].startswith("v12-") for e in v12), 10000)


class CorpusFilters(unittest.TestCase):
    def test_date_heavy(self):
        from hgai11.dataprep import date_heavy, quality_reasons
        chron = "1905년 3월 설립. 1910년 8월 29일 병합. 1919년 3월 1일 운동. 1945년 8월 15일. 1948년 8월 15일. 1950년 6월 25일."
        self.assertTrue(date_heavy(chron))
        prose = "고양이는 고양잇과의 포유류이다. 사람과 오래 함께 살았고 기원전 7500년경의 무덤에서 함께 발견되기도 했다. " * 4
        self.assertFalse(date_heavy(prose))
        self.assertIn("date_heavy", quality_reasons(chron * 3, min_chars=10))



class ClauseRepetition(unittest.TestCase):
    def test_paraphrased_clauses_in_cjk(self):
        from hgai11.checks import check_reply, clause_repetition
        bad = "是的，我在1986年，我可以说得出的，所以我会说得出，所以我可以说出，我会说了。"
        self.assertTrue(clause_repetition(bad))
        self.assertIn("repeated_clause", check_reply("你会说中文吗？", bad, lang="zh-Hans").reasons)

    def test_normal_replies_and_code_pass(self):
        from hgai11.checks import clause_repetition
        for good in ("猫是一种小型哺乳动物，喜欢睡觉，也很会抓老鼠。",
                     "日本の首都は東京です。人口が多く、交通も便利です。",
                     "犬、猫、鳥、魚、馬。",
                     "可以這樣寫： ```python\ntotal = 0\nfor i in range(1, 7 + 1):\n    total += i\nprint(total)\n``` 執行結果： 28",
                     "先算 5 × 5 = 25，再算 25 + 3 = 28，所以答案是28。"):
            self.assertFalse(clause_repetition(good), good)

    def test_held_out_references_are_not_flagged(self):
        from hgai11.checks import clause_repetition
        rows = [json.loads(l) for l in (ROOT / "data/eval_v12/heldout_skills.jsonl").open(encoding="utf-8")]
        flagged = [r["id"] for r in rows if r.get("reference") and clause_repetition(r["reference"])]
        self.assertEqual(flagged, [])

if __name__ == "__main__":
    unittest.main()
