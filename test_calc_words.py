"""RT2.1 calculator: everyday-word arithmetic in eight languages, asking back, the voice the user asked for,
and the model's <calc> calls run only where a calculation was asked (never in chat, code or Raw)."""
import json
import sys
import unittest

sys.path.insert(0, "scripts")

from hgai11.calc_words import ambiguous, calc_reply, parse
from hgai11.tools import call_allowed, run_calls

CASES = {
    "7하고 6 합치면 몇이야?": 13, "8개씩 7줄이면 모두 몇 개야?": 56, "사과 12개에서 5개를 빼면 몇 개야?": 7,
    "20개를 4명이 똑같이 나누면 몇 개씩이야?": 5, "7의 3배는 얼마야?": 21,
    "If I put 7 and 6 together, how many is that?": 13, "7 rows of 8: how many in all?": 56,
    "Subtract 5 from 12, what's left?": 7, "Divide 20 by 4 please?": 5,
    "7と6を合わせるといくつになる？": 13, "8個ずつ7列だと全部でいくつ？": 56, "12から5を引くといくつ？": 7, "6かける7は？": 42,
    "7和6加起来是多少？": 13, "每排8个，共7排，一共多少个？": 56, "从12里减去5是多少？": 7, "20平均分给4人，每人几个？": 5,
    "7和6加起來是多少？": 13,
    "Сколько будет 8 рядов по 7?": 56, "Сложи 7 и 6, сколько?": 13, "Раздели 20 на 4, сколько?": 5,
    "¿Cuántos son 7 filas de 8?": 56, "¿Cuánto es la suma de 7 y 6?": 13, "Resta 5 de 12, ¿cuánto queda?": 7,
    "Quantos são 7 fileiras de 8?": 56, "Some 7 e 6, quanto dá?": 13, "Divida 20 por 4, quanto dá?": 5,
}
NOT_CALC = ["3시간씩 2번 운동했어", "나 3살 때 5번 이사했어", "파이썬으로 8개씩 7줄 출력하는 코드 써줘",
            "def f(): return 7 rows of 8?", "오늘 7시에 6명 만나", "I walked 3 miles and 2 blocks today."]


class Words(unittest.TestCase):
    def test_eight_languages(self):
        for q, v in CASES.items():
            self.assertEqual(parse(q) and parse(q)[1], v, q)

    def test_statements_and_code_are_not_calculations(self):
        for q in NOT_CALC:
            self.assertIsNone(parse(q), q)
            self.assertIsNone(calc_reply(q, "ko"), q)

    def test_ask_back_when_the_operation_is_not_said(self):
        for q in ("7이랑 6 계산해 줘", "Calculate 7 and 6", "7と6を計算して"):
            self.assertTrue(ambiguous(q), q)
            self.assertEqual(calc_reply(q, "ko")[1]["detail"], "calculator-ask")
        for q in ("7 더하기 6 계산해 줘", "3시랑 5시 중 언제 볼까?"):
            self.assertFalse(ambiguous(q), q)

    def test_basic_level_is_the_rt2_calculator(self):
        self.assertIsNone(calc_reply("8개씩 7줄이면 모두 몇 개야?", "ko", level="basic"))
        self.assertIsNone(calc_reply("8개씩 7줄이면 모두 몇 개야?", "ko", level="off"))
        self.assertEqual(calc_reply("6 곱하기 7", "ko", level="basic")[0], "계산하면 42다냥 :3")


class Voice(unittest.TestCase):
    def test_cat_voice_by_default_instruction_first(self):
        self.assertEqual(calc_reply("7하고 6 합치면 몇이야?", "ko")[0], "계산하면 13다냥 :3")
        self.assertEqual(calc_reply("말투는 빼고 결과 숫자 하나만 줘: 6 곱하기 7", "ko")[0], "42")
        self.assertEqual(calc_reply("Just the number: 7 rows of 8?", "en")[0], "56")
        self.assertEqual(calc_reply("6 곱하기 7은?", "ko", plain=True)[0], "답은 42야.")
        self.assertNotIn("냥", calc_reply("6 곱하기 7은?", "ko", plain=True)[0])


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hgai11.engine import HGAIEngineV11
        cls.e = HGAIEngineV11(None, seed=0)

    def ask(self, q, mode="hybrid"):
        self.e.reset()
        tr = {}
        return self.e.reply(q, trace=tr, mode=mode), tr

    def test_hybrid_answers_everyday_words(self):
        for q, v in [("8개씩 7줄이면 모두 몇 개야?", "56"), ("6かける7は？", "42"), ("7 rows of 8: how many in all?", "56")]:
            r, tr = self.ask(q)
            self.assertIn(v, r, q)
            self.assertEqual(tr["detail"], "calculator-natural")

    def test_raw_never_runs_the_calculator(self):
        r, tr = self.ask("8개씩 7줄이면 모두 몇 개야?", mode="raw")
        self.assertNotEqual(tr.get("route"), "rule")
        self.assertNotIn("56", r)


class ToolCalls(unittest.TestCase):
    def test_runs_only_where_asked(self):
        self.assertTrue(call_allowed("38이랑 47을 더한 값은?"))
        for q in ("안녕! 오늘 기분 어때?", "리스트 합을 구하는 파이썬 함수 써 줘 (예: [1, 2])", "Translate 'I have 3 cats' into Korean"):
            self.assertFalse(call_allowed(q), q)

    def test_not_run_when_not_allowed_or_inside_code(self):
        out, done = run_calls("음 <calc>3+4</calc> 그래", "ko", execute=False)
        self.assertEqual(done, [{"expr": "3+4", "value": None, "ran": False}])
        self.assertNotIn("<calc>", out)
        self.assertNotIn("7", out)
        out, done = run_calls("```python\nx = '<calc>3+4</calc>'\n```", "ko")
        self.assertEqual(done, [])
        self.assertIn("<calc>3+4</calc>", out)

    def test_no_code_runs(self):
        for bad in ("__import__('os').system('id')", "2**999999", "open('x')", "(lambda: 1)()"):
            out, done = run_calls(f"<calc>{bad}</calc>", "en")
            self.assertTrue(all(d["value"] is None and not d["ran"] for d in done), bad)
            self.assertNotRegex(out, r"\d{3,}|uid=", bad)

    def test_merge_filter_keeps_tool_rows(self):
        from merge_extra_sft import direct_arith
        row = {"messages": [{"role": "user", "content": "50 빼기 15 더하기 49은 얼마야?"}, {"role": "assistant", "content": "<calc>50-15+49</calc>"}]}
        self.assertFalse(direct_arith(row))
        row = {"messages": [{"role": "user", "content": "38 더하기 47은?"}, {"role": "assistant", "content": "85야."}]}
        self.assertTrue(direct_arith(row))


class Scorer(unittest.TestCase):
    def test_tool_metrics_read_from_the_trace(self):
        from eval_rel10 import judge10
        items = {json.loads(l)["id"]: json.loads(l) for l in open("data/eval_release/rel13_v1.jsonl", encoding="utf-8")}
        sc = items["r13-arith-ko-05"]
        row = {"replies": ["계산하면 68다냥 :3"], "source": ["neural"], "tools": [[{"expr": "43+25", "value": 68, "ran": True}]], "details": [None]}
        r = judge10(sc, row)
        self.assertTrue(r["tool_call"] and r["tool_intent"] and r["tool_ran"])
        self.assertEqual(r["answered_by"], "tool")
        row = {"replies": ["계산하면 68다냥 :3"], "source": ["rule"], "tools": [[]], "details": ["calculator-natural"]}
        r = judge10(sc, row)
        self.assertFalse(r["tool_call"])
        self.assertEqual(r["answered_by"], "rule")
        chat = next(v for v in items.values() if "answer" not in v)
        r = judge10(chat, {"replies": ["x"] * len(chat["turns"]), "source": ["neural"] * len(chat["turns"]),
                           "tools": [[{"expr": "1+1", "value": None, "ran": False}]] + [[]] * (len(chat["turns"]) - 1)})
        self.assertTrue(r["tool_unneeded"])


class EngineToolCalls(unittest.TestCase):
    """The model's own <calc> in Hybrid, through the engine with a stub model (REL13T experiment fixes)."""
    def run_(self, q, model_text, mode="hybrid", calc="off", tools="on"):
        from hgai11.engine import HGAIEngineV11
        e = HGAIEngineV11(None, seed=0)
        e.backend, e.neural_enabled = object(), True
        e.calc_rules, e.tool_calls = calc, tools != "off"
        e._prompt = lambda *a, **k: [0] * 8
        e._generate = lambda *a, **k: (model_text, -0.4)
        tr = {}
        return e.reply(q, mode=mode, trace=tr), tr

    def test_a_bare_call_is_answered_in_the_question_language(self):
        r, tr = self.run_("12 por 12", "<calc>12*12</calc>")
        self.assertIn("144", r)
        self.assertNotIn("answer", r.lower())            # Spanish, not "The answer is 144"
        self.assertEqual(tr["tool_calls"][0]["value"], 144)

    def test_raw_never_executes(self):
        r, tr = self.run_("What is 12 times 12?", "<calc>12*12</calc>", mode="raw")
        self.assertNotIn("144", r)
        self.assertFalse(tr.get("tool_calls"))

    def test_tools_off_never_executes(self):
        r, tr = self.run_("What is 12 times 12?", "<calc>12*12</calc>", tools="off")
        self.assertNotIn("144", r)

    def test_no_call_runs_in_a_code_request(self):
        r, tr = self.run_("파이썬으로 3 곱하기 4를 출력하는 코드 써 줘", "<calc>3*4</calc>")
        self.assertNotIn("12", r)
        self.assertFalse([c for c in tr.get("tool_calls", []) if c["ran"]])

    def test_unsafe_text_is_never_run(self):
        r, tr = self.run_("What is 2 plus 2?", "<calc>__import__('os').system('ls')</calc>")
        self.assertFalse(tr.get("tool_calls"))


class CalcLang(unittest.TestCase):
    def test_short_latin_requests(self):
        from hgai11.calc_words import calc_lang
        self.assertEqual(calc_lang("12 por 12"), "es")
        self.assertEqual(calc_lang("12 vezes 12"), "pt")
        self.assertEqual(calc_lang("7 times 8"), "en")
        self.assertIsNone(calc_lang("12 menos 3"))       # both languages


class ReleaseMatrix(unittest.TestCase):
    """RT2.1 release check through the engine (stub model: its reply is "MODEL"), Hybrid and Raw."""
    def ask(self, q, mode="hybrid", turns=()):
        from hgai11.engine import HGAIEngineV11
        e = HGAIEngineV11(None, seed=0)
        e.backend, e.neural_enabled = object(), True
        e._prompt = lambda *a, **k: [0] * 8
        e._generate = lambda *a, **k: ("MODEL", -0.4)
        for t in turns:
            e.reply(t, mode=mode)
        tr = {}
        return e.reply(q, mode=mode, trace=tr), tr

    CALC = [("8개씩 7줄이면 모두 몇 개야?", "56"), ("7하고 6 합치면 몇이야?", "13"), ("20에서 8 빼면 얼마야?", "12"),
            ("12개를 4명이 나누면 몇 개씩이야?", "3"), ("What is 7 rows of 8?", "56"), ("6かける7は？", "42"),
            ("每排8个，共7排，一共多少个？", "56"), ("每排8個，共7排，一共多少個？", "56"), ("Сколько будет 8 рядов по 7?", "56"),
            ("12 por 12", "144"), ("Quanto é 12 vezes 12?", "144")]

    def test_eight_languages_hybrid(self):
        for q, v in self.CALC:
            r, tr = self.ask(q)
            self.assertIn(v, r, q)
            self.assertEqual(tr.get("route"), "rule", q)

    def test_cat_voice_by_default(self):
        self.assertEqual(self.ask("8개씩 7줄이면 모두 몇 개야?")[0], "계산하면 56다냥 :3")
        self.assertIn("にゃ", self.ask("6かける7は？")[0])
        self.assertIn("miau", self.ask("12 por 12")[0])

    def test_exact_number_in_eight_languages(self):
        for q in ["숫자만 말해: 7 곱하기 8", "Just the number: 7 times 8", "数字だけ答えて：7かける8", "只给数字：7乘8", "只給數字：7乘8",
                  "Только число: 7 умножить на 8", "Solo el número: 7 por 8", "Só o número: 7 vezes 8"]:
            self.assertEqual(self.ask(q)[0], "56", q)

    def test_plain_tone(self):
        self.assertEqual(self.ask("이제부터 고양이 말투 없이 말해 줘. 8개씩 7줄이면 몇 개야?")[0], "답은 56이야.")
        r = self.ask("5 더하기 5는?", turns=["이제부터 고양이 말투 없이 평범하게 말해 줘"])[0]
        self.assertEqual(r, "답은 10이야.")

    def test_ask_back_when_ambiguous(self):
        r, tr = self.ask("7이랑 6 계산해 줘")
        self.assertIn("?", r)
        self.assertNotRegex(r, r"\b13\b|\b42\b|\b1\b")

    def test_never_in_code_chat_or_statements(self):
        for q in ["파이썬으로 3 곱하기 4를 출력하는 코드 써 줘", "Write a Python function that returns 3 times 4",
                  "3시간씩 2번 운동했어", "오늘 저녁 뭐 먹을까?", "\"3 곱하기 4\"를 영어로 번역해 줘"]:
            r, tr = self.ask(q)
            self.assertFalse(str(tr.get("detail", "")).startswith("calculator"), (q, r, tr.get("detail")))

    def test_raw_has_no_calculator(self):
        for q, _ in self.CALC + [("12*12는?", "144")]:
            r, tr = self.ask(q, mode="raw")
            self.assertEqual(r, "MODEL", q)


if __name__ == "__main__":
    unittest.main()
