"""REL-12: the evaluation set and its judge, the training set, leaks between them.

- every reference reply of data/eval_release/rel12_v1.jsonl is judged ok, and broken replies are not
  (the judge is checked before any model is scored with it);
- no user turn of the evaluation is a near-duplicate of a training turn in this repository, and no number
  pair or function of the evaluation is in the training sets;
- the code bank runs against its tests; "Chinese" without a script is answered in Simplified Chinese;
- the file in data/sft_v12 is what the generator writes.
"""
import itertools
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "data" / "eval_release" / "rel12_v1.jsonl"
DATA = ROOT / "data" / "sft_v12" / "rel12_20261229.jsonl"
TRAIN = [ROOT / "data" / "sft_v12" / n for n in ("rel10_20261227.jsonl", "rel11_20261228.jsonl", "rel12_20261229.jsonl",
                                                 "persona_20261216.jsonl", "halluc_20261218.jsonl", "inputs_20261218.jsonl",
                                                 "state_20261218.jsonl")] + sorted((ROOT / "data" / "sft_rel").glob("*.jsonl"))


def items():
    return [json.loads(x) for x in EVAL.open(encoding="utf-8")]


def user_turns(path):
    for line in path.open(encoding="utf-8"):
        for m in json.loads(line).get("messages") or []:
            if m["role"] == "user":
                yield m["content"]


class Judge(unittest.TestCase):
    def test_file_matches_script(self):
        import subprocess
        import sys
        import tempfile
        src = (ROOT / "scripts" / "gen_rel12_eval.py").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "rel12.jsonl"
            subprocess.run([sys.executable, "-c", src.replace("OUT = Path(__file__).resolve().parents[1] / \"data\" / \"eval_release\" / \"rel12_v1.jsonl\"",
                                                              f"OUT = __import__('pathlib').Path({str(out)!r})")], check=True, capture_output=True)
            self.assertEqual(out.read_text(encoding="utf-8"), EVAL.read_text(encoding="utf-8"))

    def test_shape(self):
        rows = items()
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        langs = {r["user_lang"] for r in rows}
        self.assertEqual(langs, {"ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt"})
        for r in rows:
            self.assertEqual(len(r["turns"]), len(r["tone"]), r["id"])
            self.assertEqual(len(r["turns"]), len(r["gold"]), r["id"])
            for p in r.get("need", []) + r.get("forbid", []):
                re.compile(p)

    def test_gold_replies_are_ok(self):
        from scripts.eval_rel10 import judge10
        for r in items():
            j = judge10(r, {"replies": r["gold"]})
            self.assertTrue(j["ok"], (r["id"], {k: j[k] for k in ("tones", "lang_ok", "form_defects", "need", "exec", "register", "loop", "salad")}))

    def test_broken_replies_are_not(self):
        from scripts.eval_rel10 import judge10

        def bad(r, last, mid=None):
            g = list(r["gold"])
            if mid is not None:
                g[mid[0]] = mid[1]
            g[-1] = last if last is not None else g[-1]
            return judge10(r, {"replies": g})["ok"]
        n = 0
        for r in items():
            k, lg = r["kind"], r["lang"]
            if k == "arith":
                self.assertFalse(bad(r, r["gold"][-1].replace(str(r["answer"]), str(r["answer"] + 1))), r["id"])
            elif k == "code_exec":
                broken = re.sub(r"return .*", "return None", r["gold"][-1])
                self.assertFalse(bad(r, broken), r["id"])
                self.assertFalse(bad(r, "def f():\n    pass"), r["id"])   # no code block
            elif k == "format":
                self.assertFalse(bad(r, r["gold"][-1] + " " + {"ko": "입니다냥", "en": "is the answer, meow"}.get(lg[:2], "!!! ok ok")), r["id"])
            elif k in ("plain", "formal"):
                cat = {"ko": " 냥냥~ :3", "en": " meow~ :3", "ja": " にゃん :3", "ru": " мяу :3", "es": " miau :3", "pt": " miau :3"}.get(lg, " 喵～ :3")
                self.assertFalse(bad(r, r["gold"][-1] + cat), r["id"])
            elif k == "switch":
                self.assertFalse(bad(r, None, (2, r["gold"][2] + " 냥 meow にゃ 喵 мяу miau :3")), r["id"])
            elif k == "lang":
                other = {"en": "Okay.", "es": "Vale.", "pt": "Certo."}
                wrong = "좋아, 그렇게 할게. 오늘은 날씨가 좋다." if lg != "ko" else "Okay, I will do that. The weather is nice today."
                self.assertFalse(bad(r, wrong), r["id"])
            elif k in ("context", "knowledge", "translate", "projects"):
                self.assertFalse(bad(r, {"ko": "잘 모르겠어.", "en": "I am not sure.", "ja": "よくわからない。", "zh-Hans": "我不太清楚。",
                                         "zh-Hant": "我不太清楚。", "ru": "Я не уверена.", "es": "No estoy segura.", "pt": "Não tenho certeza."}[lg]), r["id"])
            elif k == "code_explain":
                self.assertFalse(bad(r, r["gold"][-1] + "\n```python\nprint('hi')\n```"), r["id"])
            else:
                continue
            n += 1
        self.assertGreater(n, 120)


class Leaks(unittest.TestCase):
    def test_no_eval_turn_in_training(self):
        """The rule of every release-probe turn (evalsets.release_probe_turns): no training turn equals one
        or is a near-duplicate of one (character 3-grams, Jaccard >= 0.7)."""
        from hgai11.evalguard import NEAR_DUP, _exact_key, grams
        ev = [t for r in items() for t in r["turns"] if len(re.sub(r"\s+", "", t)) >= 8]
        exact = {_exact_key(t) for t in ev}
        gs = [grams(t) for t in ev]
        for p in TRAIN:
            if not p.exists():
                continue
            hits = set()
            for q in set(user_turns(p)):
                if _exact_key(q) in exact:
                    hits.add(q)
                elif len(q) <= 200:
                    g = grams(q)
                    if any(len(g & h) / len(g | h) >= NEAR_DUP for h in gs if g & h):
                        hits.add(q)
            self.assertFalse(hits, (p.name, sorted(hits)[:5]))

    def test_eval_numbers_and_functions_are_new(self):
        rows = items()
        pairs, triples = set(), set()
        for r in rows:
            ops = r.get("operands") or []
            if len(ops) == 2:
                pairs.update(itertools.permutations(ops, 2))
            elif ops:
                triples.add(tuple(ops))
        names = {n for r in rows if r.get("exec") for n in re.findall(r"assert (?:not )?(\w+)\(", r["exec"])}
        self.assertGreaterEqual(len(names), 16)
        for p in TRAIN:
            if not p.exists():
                continue
            for q in user_turns(p):
                ns = [int(x) for x in re.findall(r"\d+", q)][:4]
                hit = [(a, b) for a, b in itertools.permutations(ns, 2) if (a, b) in pairs]
                hit += [t for t in triples if tuple(ns[:3]) == t]
                self.assertFalse(hit, (p.name, q))
                self.assertFalse(names & set(re.findall(r"\b(\w+)\(", q)), (p.name, q))


class TrainingSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The set is generated in the training run (like rel10/rel11); without the file, build it here.
        if DATA.exists():
            cls.rows = [json.loads(x) for x in DATA.open(encoding="utf-8")]
        else:
            from hgai11.gen.rel12 import build
            cls.rows, _ = build()

    def test_code_bank_runs(self):
        from hgai11.gen.rel12 import code_ok, held_out
        self.assertTrue(all(code_ok().values()), code_ok())
        from hgai11.gen.rel12 import bank
        self.assertFalse({c[0] for c in bank.CODE} & held_out()[1])

    def test_code_rows_are_the_bank(self):
        from hgai11.gen.rel12 import bank
        codes = {c[2] for c in bank.CODE}
        for r in self.rows:
            if r["situation"] == "code":
                block = re.search(r"```python\n(.*?)\n```", r["messages"][-1]["content"] if "```" in r["messages"][-1]["content"]
                                  else r["messages"][-3]["content"], re.S)
                self.assertIn(block.group(1), codes)

    def test_arith_answers(self):
        from hgai11.gen.rel12 import bank
        words = {}
        for lg, ops in bank.OPS.items():
            for op, w in ops.items():
                words.setdefault(lg, []).append((w, op))
        n = 0
        for r in self.rows:
            if r["situation"] != "arith":
                continue
            q, a = r["messages"][-2]["content"], r["messages"][-1]["content"]
            got = int(re.findall(r"-?\d+", a.replace(":3", ""))[-1])   # the last number (after the working); ":3" is the cat face
            self.assertGreaterEqual(got, 0, q)
            e = q
            for w, op in sorted(words[r["lang"]], key=lambda x: -len(x[0])):
                e = e.replace(w, op)
            m = re.search(r"\d+\s*[-+*/]\s*\d+(?:\s*[-+*/]\s*\d+)?", e)
            if m:
                self.assertEqual(eval(m.group(0)), got, q)
                n += 1
        self.assertGreater(n, 400)

    def test_merge_keeps_the_arithmetic(self):
        """--drop-direct-arith (the training merge) removes one-step answers to a carry or a multi-digit
        product: the set answers those with working, so almost nothing is lost."""
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        from merge_extra_sft import direct_arith
        lost = sum(direct_arith(r) for r in self.rows)
        self.assertLess(lost, 0.01 * len(self.rows))

    def test_chinese_without_script_is_simplified(self):
        from hgai11.gen.rel11 import bank as B11
        for r in self.rows:
            if r["situation"] == "lang" and r.get("reply_lang") == "zh-Hant":
                self.assertEqual(r["lang"], "zh-Hant", r["messages"][0])

    def test_plain_lasts(self):
        from hgai11.persona import profile
        for r in self.rows:
            if r["situation"] == "plain_long":
                self.assertEqual(set(r["tones"]), {"none"})
                for m in r["messages"][1::2]:
                    self.assertEqual(profile(m["content"], r["lang"])["total"], 0, m["content"])

    def test_balance(self):
        from collections import Counter
        c = Counter(r["lang"] for r in self.rows)
        self.assertTrue(all(v > 900 for v in c.values()), c)
        self.assertGreater(c["zh-Hans"], c["en"])
        self.assertGreater(c["ja"], c["en"])
        s = Counter(r["source"] for r in self.rows)
        self.assertEqual(set(s), {"rel12-tone", "rel12-task", "rel12-identity", "rel12-code", "rel12-arith"})
        from hgai11.sft_data import FAMILY, MIX_PRESETS
        mix = MIX_PRESETS["rel12"]
        self.assertTrue(all(k in FAMILY for k in mix))
        self.assertLess(sum(mix.values()), 0.75)   # the base families keep a quarter or more of the batches
        if not all(p.exists() for p in TRAIN[:2]):
            return   # the REL-10 / REL-11 sets are generated in the training run
        old = {json.dumps(json.loads(x)["messages"], ensure_ascii=False) for p in TRAIN[:2] for x in p.open(encoding="utf-8")}
        self.assertFalse(old & {json.dumps(r["messages"], ensure_ascii=False) for r in self.rows})

    def test_file_matches_generator(self):
        if not (DATA.exists() and all(p.exists() for p in TRAIN[:2])):
            self.skipTest("generated sets not present (the training run builds them)")
        from hgai11.gen.rel12 import build
        rows, _ = build()
        self.assertEqual(len(rows), len(self.rows))
        self.assertEqual(rows[:50], self.rows[:50])
        self.assertEqual(rows[-50:], self.rows[-50:])


class Plan(unittest.TestCase):
    def test_config(self):
        c = json.loads((ROOT / "SFT_REL12.json").read_text(encoding="utf-8"))
        self.assertEqual(c, json.loads((ROOT / "SFT_REL_NEXT.json").read_text(encoding="utf-8")))
        a, b = c["variants"]["REL12A"], c["variants"]["REL12B"]
        self.assertEqual(a["merge"], b["merge"])               # only the learning rate differs
        self.assertEqual(a["sft_init_from"], b["sft_init_from"])
        self.assertEqual((a["sft_lr"], b["sft_lr"]), (1e-4, 5e-5))
        self.assertEqual(a["sft_init_from"]["run"], 52250445708)
        self.assertIn("data/sft_v12/rel12_20261229.jsonl", a["merge"])
        self.assertEqual(a["merge"][a["merge"].index("--mix-preset") + 1], "rel12")


if __name__ == "__main__":
    unittest.main()
