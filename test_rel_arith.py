"""REL-6: arithmetic with the working shown, the chain-aware arithmetic check and the merge filter."""
import json
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hgai11.answerscore import numbers  # noqa: E402
from hgai11.arith import arithmetic_reasons  # noqa: E402
from hgai11.gen import arith_steps as A  # noqa: E402


class ChainCheck(unittest.TestCase):
    def test_chains_are_one_expression(self):
        for t in ("1+1+1=3", "1×8+3=11", "12-8=4", "4x8=32", "10 ÷ 4 = 2.5"):
            self.assertEqual(arithmetic_reasons(t), [], t)

    def test_wrong_is_still_wrong(self):
        for t in ("137 ÷ 8 = 24", "2 + 3 = 50이야", "5/0=1", "1+1+1=4", "1×8+3=12"):
            self.assertEqual(arithmetic_reasons(t), ["wrong_arithmetic"], t)


class Working(unittest.TestCase):
    def test_every_working_is_right(self):
        rng = random.Random(5)
        for _ in range(3000):
            op = rng.choice("+-×÷")
            a, b = A.operands(op, rng)
            for lang in A.LANGS:
                text, r = A.reply(lang, op, a, b, rng)
                self.assertEqual(arithmetic_reasons(text), [], text)
                want = {"+": a + b, "-": a - b, "×": a * b, "÷": a // b if op == "÷" else 0}[op]
                self.assertEqual(r, want)
                self.assertEqual(numbers(text)[-1], float(r), text)

    def test_column_steps(self):
        self.assertEqual(A.add_steps(164, 191), ["4+1=5", "6+9=15", "1+1+1=3"])
        self.assertEqual(A.sub_steps(152, 38), ["12-8=4", "4-3=1", "1-0=1"])
        self.assertEqual(A.mul1_steps(93, 4), ["3×4=12", "9×4+1=37"])


class GeneratedSet(unittest.TestCase):
    path = ROOT / "data" / "sft_rel" / "arith_steps_20261221.jsonl"

    def test_rows(self):
        rows = [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 12000)
        by = {}
        for r in rows:
            by[r["lang"]] = by.get(r["lang"], 0) + 1
            self.assertEqual(r["category"], "arith_steps")   # never sampled down as math
            reply = r["messages"][1]["content"]
            self.assertEqual(numbers(reply)[-1], float(r["answer_number"]))
            self.assertEqual(arithmetic_reasons(reply), [])
        self.assertEqual(set(by.values()), {1500})

    def test_no_evaluation_calculation(self):
        banned = A.eval_triples()
        self.assertTrue(banned)
        for l in self.path.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            ns = [abs(int(x)) for x in numbers(r["messages"][0]["content"])][:2]
            if len(ns) == 2:
                self.assertNotIn(frozenset(ns), banned, r["messages"][0]["content"])

    def test_file_is_the_artifact_that_was_trained_on(self):
        """The file is frozen: REL-6, REL-7 and REL-8 all train on these exact bytes.

        It cannot be compared against a fresh build any more. The generator rejects a candidate
        when `checks.check_reply` finds a defect, so the seeded stream depends on the validator;
        narrowing the stutter rule on 2026-12-23 (a pair of operands such as "587 581" is not a
        restarted word) stopped 252 rejections and moved every later draw. Regeneration from the
        current ruler is covered by `test_build_is_deterministic`, the file's content by the tests
        above."""
        import hashlib
        stats = json.loads(self.path.with_suffix(".stats.json").read_text(encoding="utf-8"))
        # read as text: a Windows checkout with core.autocrlf stores the same rows with CRLF
        text = self.path.read_text(encoding="utf-8")
        self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), stats["sha256"])
        self.assertEqual(len(text.splitlines()), stats["rows"])

    def test_build_is_deterministic(self):
        a = A.build(per_lang=40, seed=7)[0]
        b = A.build(per_lang=40, seed=7)[0]
        self.assertEqual(a, b)
        self.assertEqual(len(a), 40 * len(A.LANGS))


class Process(unittest.TestCase):
    """The working must compute the asked operands, not only state true equations."""
    def test_every_trained_reply_is_a_valid_process(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from arith_generalization import process_of
        for l in A.OUT.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            it = {"prompt": r["messages"][0]["content"], "op": r["op"], "answer": r["answer_number"]}
            self.assertTrue(process_of(it, r["messages"][1]["content"])["ok"], r["messages"])

    def test_methods(self):
        from hgai11.arith_process import process
        ok = lambda a, b, op, ans, t: process(a, b, op, ans, t)["ok"]
        self.assertTrue(ok(956, 138, "+", 1094, "6+8=14, 5+3+1=9, 9+1=10. So 956 + 138 = 1094."))
        self.assertTrue(ok(956, 138, "+", 1094, "956+100=1056, 1056+38=1094."))            # chain
        self.assertTrue(ok(4, 11, "-", -7, "11 - 4: 11-4=7, 0-0=0. So 4 - 11 = -7."))       # negative
        self.assertTrue(ok(27, 27, "×", 729, "27×7: 7×7=49, 2×7+4=18 → 189; 27×2: 7×2=14, 2×2+1=5 → 54, "
                                          "×10 = 540; 189+540: 9+0=9, 8+4=12, 1+5+1=7. So 27 × 27 = 729."))
        self.assertTrue(ok(44, 4, "÷", 11, "4 × 11 = 44, so 44 ÷ 4 = 11."))
        self.assertTrue(ok(6, 7, "×", 42, "6 × 7 is 42."))

    def test_true_but_unrelated_or_wrong_working_fails(self):
        from hgai11.arith_process import process
        bad = lambda a, b, op, ans, t: not process(a, b, op, ans, t)["ok"]
        self.assertTrue(bad(956, 138, "+", 1094, "2+2=4, 3+3=6. So 956 + 138 = 1094."))      # unrelated
        self.assertTrue(bad(956, 138, "+", 1094, "6+8=14, 5+3+1=9, 9+1=10. So 956 + 138 = 1084."))  # wrong summary
        self.assertTrue(bad(956, 138, "+", 1094, "6+8=14, 5+3=8, 9+1=10. So 956 + 138 = 1094."))    # dropped carry
        self.assertTrue(bad(956, 138, "+", 1094, "6+7=13, 5+3+1=9, 9+1=10. So 956 + 138 = 1094."))  # other operand
        self.assertTrue(bad(956, 138, "+", 1094, "So 956 + 138 = 1094."))                     # no working, 3 digits
        self.assertTrue(bad(45, 38, "+", 83, "5+8=13, 4+3=7. So 45 + 38 = 83."))             # carry lost, right total


class MergeFilter(unittest.TestCase):
    def test_hard_only(self):
        from merge_extra_sft import direct_arith, hard_arith
        self.assertTrue(hard_arith("57", "+", "15"))
        self.assertFalse(hard_arith("52", "+", "10"))
        self.assertTrue(hard_arith("73", "-", "38"))
        self.assertFalse(hard_arith("7", "*", "12"))
        self.assertTrue(hard_arith("14", "×", "18"))
        row = lambda q, a: {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
        self.assertTrue(direct_arith(row("57 + 15", "72이야.")))
        self.assertFalse(direct_arith(row("57 + 15", "7+5=12, 5+1+1=7. 그래서 57 + 15 = 72야.")))
        self.assertFalse(direct_arith(row("2026-12-16만 출력해", "2026-12-16")))
        self.assertFalse(direct_arith(row("52 + 10", "62야.")))
        # one-digit facts are learned as facts (REL-13): a one-step answer stays
        self.assertFalse(hard_arith("7", "+", "6"))
        self.assertFalse(hard_arith("8", "×", "7"))
        self.assertFalse(hard_arith("13", "-", "8"))
        self.assertTrue(hard_arith("23", "-", "8"))
        self.assertFalse(direct_arith(row("7 더하기 6은?", "계산하면 13다냥 :3")))


if __name__ == "__main__":
    unittest.main()


class GeneralizationSet(unittest.TestCase):
    """data/eval_arith/arith_gen_v1.jsonl: calculations RSA never saw, to tell computing from recall."""

    def test_unseen_buckets_have_no_training_pair(self):
        import arith_generalization as G
        items = [json.loads(l) for l in G.ITEMS.read_text(encoding="utf-8").splitlines()]
        train = {G.pair_of(r["messages"][0]["content"]) for r in G.training_rows()}
        for it in items:
            if it["bucket"] != "seen":
                self.assertNotIn(frozenset((abs(it["a"]), abs(it["b"]))), train, it)
                want = {"+": it["a"] + it["b"], "-": it["a"] - it["b"], "×": it["a"] * it["b"]}[it["op"]]
                self.assertEqual(want, it["answer"])
        self.assertEqual({it["bucket"] for it in items}, {"seen", "unseen_same_range", "longer", "new_phrasing"})

    def test_rebuilds_identically(self):
        import arith_generalization as G
        text = "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in G.build())
        self.assertEqual(text, G.ITEMS.read_text(encoding="utf-8"))

    def test_scoring(self):
        import arith_generalization as G
        it = {"id": "x", "bucket": "unseen_same_range", "lang": "ko", "op": "+", "prompt": "345+678", "answer": 1023}
        s, rows = G.score([it, it], ["5+8=13, 4+7+1=12, 3+6+1=10. 그래서 345 + 678 = 1023이야.", "답은 1022야."], {})
        self.assertEqual(s["unseen_same_range"]["final"], 0.5)
        self.assertEqual(s["unseen_same_range"]["steps_ok_when_working"], 1.0)
