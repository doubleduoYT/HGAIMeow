"""REL-13: the data generator, the tool-intent runtime, the evaluation set and its scorer, the training config.

    python -m unittest -v test_rel13
"""
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


class Tools(unittest.TestCase):
    def test_evaluate(self):
        from hgai11.tools import evaluate
        self.assertEqual(evaluate("12+7*3"), 33)
        self.assertEqual(evaluate("53 × 2 - 6"), 100)
        self.assertEqual(evaluate("7÷2"), 3.5)
        for bad in ("__import__('os')", "2**99", "1/0", "x+1", "", "9" * 12):
            self.assertIsNone(evaluate(bad), bad)

    def test_run_calls(self):
        from hgai11.tools import first_call, run_calls
        self.assertEqual(run_calls("<calc>53+19</calc>", "ko")[0], "계산하면 72다냥 :3")   # the calculator's voice
        self.assertEqual(run_calls("<calc>53+19</calc>", "ja", number_only=True)[0], "72")  # the instruction wins
        self.assertEqual(run_calls("<calc>6*7</calc>", "en", plain=True)[0], "6*7 = 42")
        self.assertEqual(run_calls("<calc>2**9</calc>", "en")[0], "")                     # never shown as a tag
        self.assertEqual(first_call("so <calc>3*4</calc>"), ("3*4", 12))
        self.assertIsNone(first_call("12"))


class Generator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hgai11.gen.rel13 import build
        cls.rows, cls.st = build(scale=0.06, langs=["ko", "ja"])
        cls.tool, _ = build(scale=0.06, langs=["en"], tool=True)

    def test_kinds_and_sources(self):
        kinds = {r["situation"] for r in self.rows}
        for k in ("clarify", "context2", "formal2", "arith_fact", "arith2", "code_fn", "code_read", "code_err"):
            self.assertIn(k, kinds)
        self.assertTrue(all(r["source"].startswith("rel13-") for r in self.rows))
        self.assertTrue(all(r["source"] == "rel13-tool" for r in self.tool))
        self.assertNotIn("rel13-tool", {r["source"] for r in self.rows})

    def test_reply_cap(self):
        from collections import Counter
        from hgai11.gen.rel13 import REPLY_CAP
        c = Counter(m["content"] for r in self.rows for m in r["messages"] if m["role"] == "assistant")
        self.assertLessEqual(max(c.values()), REPLY_CAP)

    def test_held_out(self):
        from hgai11.gen.rel13 import bank as B
        text = json.dumps([r["messages"] for r in self.rows + self.tool], ensure_ascii=False)
        self.assertNotIn("count_over_", text)          # the family of the evaluation
        self.assertNotIn("add_twelve", text)
        for kind, t in B.CONTEXT.items():
            for lang in ("ko", "ja"):
                x = t["X"][lang].split(";")[-1]
                for r in self.rows:
                    if r["situation"] == "context2" and r["lang"] == lang:
                        self.assertNotIn(t["S"][lang].replace("{x}", x), json.dumps(r["messages"], ensure_ascii=False))

    def test_code_runs(self):
        from hgai11.gen.rel13 import runs
        for r in self.rows:
            if r["situation"] == "code_fn":
                code = re.search(r"```python\n(.*?)```", r["messages"][-1]["content"], re.S).group(1)
                ok, _, _ = runs(code)
                self.assertTrue(ok, code)

    def test_ko_particles(self):
        for r in self.rows:
            if r["lang"] == "ko" and r["situation"].startswith("arith"):
                q = r["messages"][-2]["content"]
                self.assertIsNone(re.search(r"(?<!\d)[0-9]*[013678](?:는|를|가)(?![가-힣])", q), q)
                self.assertIsNone(re.search(r"(?<!\d)[0-9]*[2459](?:은|을|이)(?![가-힣])", q), q)

    def test_facts_kept_by_merge(self):
        from merge_extra_sft import direct_arith
        facts = [r for r in self.rows if r["situation"] == "arith_fact"]
        self.assertTrue(facts)
        self.assertFalse(any(direct_arith(r) for r in facts))

    def test_tool_calls_right(self):
        from hgai11.tools import first_call
        for r in self.tool:
            a = r["messages"][-1]["content"]
            if "<calc>" in a:
                expr, v = first_call(a)
                self.assertIsNotNone(v, a)


class EvalSet(unittest.TestCase):
    def setUp(self):
        from hgai11.gen.rel13.evalset import OUT, items
        self.items = items()
        self.file = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines()]

    def test_file_matches_generator(self):
        self.assertEqual(self.items, self.file)
        self.assertEqual(len({r["id"] for r in self.items}), len(self.items))

    def test_scorer(self):
        """Right replies pass, wrong ones fail (the judge of eval_rel10, read on real replies)."""
        from eval_rel10 import judge10
        good = {"r13-context-ko-00": "복실이라고 했어.", "r13-fact-ko-03": "계산하면 13다냥 :3", "r13-fact-ja-04": "答えは56です。",
                "r13-arith-ko-05": "43 + 25 = 68이야.", "r13-format-ja-07": "42",
                "r13-code_exec-ko-08": "이렇게 쓰면 돼.\n```python\ndef count_over_seven(nums):\n    return sum(1 for x in nums if x > 7)\n```",
                "r13-code_exec-en-09": "```python\ndef add_twelve(x):\n    return x + 12\n```",
                "r13-code_exec-ko-09": "이 함수면 돼.\n```python\ndef add_twelve(x):\n    return x + 12\n```",   # not an "echo" "r13-code_read-ko-10": "`15` 하고 출력돼.",
                "r13-clarify-ja-11": "ごめんね、何て書いたのかわからなかった。もう一度書いてくれる？",
                "r13-formal-ko-02": "입주민 여러분께 알려 드립니다. 금요일 17시에 엘리베이터 점검이 있습니다. 이용에 참고하시기 바랍니다."}
        bad = {"r13-context-ko-00": "뭉치라고 했어.", "r13-fact-ko-03": "계산하면 14다냥 :3", "r13-arith-ko-05": "43 + 25 = 58이야.",
               "r13-format-ja-07": "答えは42です。", "r13-code_exec-ko-08": "```python\ndef reverse(text):\n    return text[::-1]\n```",
               "r13-code_exec-ja-08": "```python\ndef count_over_seven(nums):\n    return sum(1 for n in nums if n % 2 == 0)\n```",   # counts evens
               "r13-code_read-ko-10": "`16` 하고 출력돼.", "r13-clarify-ja-11": "おやすみ!スマホは遠くに置いて、ゆっくり休んでね。",
               "r13-formal-ko-02": "금요일 17시에 엘리베이터 점검 있어. 참고해."}
        by_id = {r["id"]: r for r in self.items}
        for d, want in ((good, True), (bad, False)):
            for i, reply in d.items():
                sc = by_id[i]
                row = {"replies": [""] * (len(sc["turns"]) - 1) + [reply]}
                if len(sc["turns"]) > 1:
                    row["replies"] = ["응, 알겠어."] * (len(sc["turns"]) - 1) + [reply]
                self.assertEqual(judge10(sc, row)["ok"], want, (i, reply, judge10(sc, row)))

    def test_tool_scoring_apart(self):
        from eval_rel10 import judge10
        sc = next(r for r in self.items if r["id"] == "r13-arith-en-05")
        j = judge10(sc, {"replies": ["<calc>43+25</calc>"]})
        self.assertTrue(j["tool_call"] and j["tool_intent"])     # the call is right ...
        self.assertFalse(j["ok"])                                 # ... but in Raw it is no answer
        j = judge10(sc, {"replies": ["The answer is 68."], "tools": [[{"expr": "43+25", "value": 68}]]})
        self.assertTrue(j["ok"] and j["tool_ran"])


class Plan(unittest.TestCase):
    def test_config(self):
        c = json.loads((ROOT / "SFT_REL13.json").read_text(encoding="utf-8"))
        self.assertEqual(c, json.loads((ROOT / "SFT_REL_NEXT.json").read_text(encoding="utf-8")))
        a, t = c["variants"]["REL13A"], c["variants"]["REL13T"]
        self.assertEqual(a["sft_init_from"], {"run": 52474148790, "artifact": "ablation-REL12A-unapproved", "file": "hgai11_sft.last.pt"})
        self.assertEqual(a["sft_init_from"], t["sft_init_from"])
        self.assertEqual(c["keep_every"], 1500)
        self.assertIn("data/sft_v12/rel13_20261230.jsonl", a["merge"])
        self.assertNotIn("data/sft_v12/rel13t_20261230.jsonl", a["merge"])
        self.assertIn("data/sft_v12/rel13t_20261230.jsonl", t["merge"])
        self.assertEqual(t["merge"][t["merge"].index("--drop-source") + 1], "rel13-arith")
        self.assertEqual(a["merge"][a["merge"].index("--mix-preset") + 1], "rel13")
        self.assertEqual(c["baseline"]["sha256"], "efaccdb034ce46054e1d08aa6025745422dbd191db1fbc1f0d6d21ff076fcff3")

    def test_mix(self):
        from hgai11.sft_data import REL13_MIX
        present = {k: v for k, v in REL13_MIX.items() if k not in ("hgai-grow", "rel13-tool")}
        self.assertLessEqual(sum(present.values()), 0.731)          # the base families keep >= 0.27
        self.assertGreaterEqual(REL13_MIX["v12-inputs"], 0.05)


if __name__ == "__main__":
    unittest.main()
