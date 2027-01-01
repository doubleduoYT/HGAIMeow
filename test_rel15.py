"""REL-15 data and evaluation: the copy curriculum (stages, new values, the serving budget), honest replies for
values never said, tone change with a task, the mix, the plan, the copy-pipeline audit and the scorer."""
import json
import os
import random
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
TOK = Path(__import__("os").environ.get("HGAI_TOKENIZER", "hgai11_spm.model"))   # the 32K tokenizer, if present


class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hgai11.gen.rel15 import build
        cls.rows, cls.st = build(scale=0.2)

    def test_every_stage_is_present(self):
        st = Counter(r["stage"] for r in self.rows)
        for s in ("s0", "s1", "s2", "s3", "s4", "notsaid", "tone:plain", "tone:formal", "tone:cat"):
            self.assertGreater(st[s], 0, s)
        self.assertGreater(st["s1"], st["s4"])   # the curriculum starts at the turn right before

    def test_values_are_new_and_copied_exactly(self):
        copy = [r for r in self.rows if r["situation"] == "copy"]
        finals = Counter(r["messages"][-1]["content"] for r in copy)
        self.assertGreater(len(finals) / len(copy), 0.9)
        for r in copy:
            # the final reply carries the value exactly as a user turn said it
            self.assertIn(r["value"].casefold(), r["messages"][-1]["content"].casefold())   # "keyring" may start a sentence
            self.assertTrue(any(r["value"] in m["content"] for m in r["messages"][:-1] if m["role"] == "user"))

    def test_early_stages_fit_the_serving_prompt(self):
        from hgai11.gen.rel15 import SERVE_PROMPT
        for r in self.rows:
            if r["stage"] in ("s0", "s1", "s2"):
                self.assertLessEqual(r["serve_tokens_est"], SERVE_PROMPT, r["messages"])

    def test_no_evaluation_value_in_training(self):
        from hgai11.gen.rel15 import eval_values
        held = eval_values()
        self.assertGreater(len(held), 150)
        for r in self.rows:
            for m in r["messages"]:
                self.assertFalse(any(v in m["content"] for v in held), (r["stage"], m["content"]))

    def test_notsaid_does_not_invent(self):
        from hgai11.gen.rel15 import bank as B
        for r in self.rows:
            if r["stage"] == "notsaid":
                said = r["messages"][0]["content"]
                last = r["messages"][-1]["content"]
                self.assertTrue(any(x[:4] in last for x in B.NOT_SAID[r["lang"]].split(";")), last)
                self.assertFalse(any(ch.isdigit() for ch in last), (said, last))

    def test_tone_with_task_answers_without_acknowledgement(self):
        from hgai11.gen.rel10 import Gen
        g = Gen()
        acks = {x[lg] for k in ("plain_ack", "formal_ack", "cat_ack") for x in g.b["phrases"][k] for lg in x}
        rows = [r for r in self.rows if r["stage"].startswith("tone:")]
        self.assertTrue(rows)
        for r in rows:
            ms = r["messages"]
            tasks = [ms[j + 1]["content"] for j in range(0, len(ms), 2)]
            self.assertFalse(any(t in acks for t in tasks[-2:]), tasks)
            want = r["stage"].split(":")[1]
            # the turns after the request keep its tone
            k = len(r["tones"]) - 1
            self.assertEqual(r["tones"][k], "cat" if want == "cat" else "none")

    def test_korean_formal_task_is_formal(self):
        rows = [r for r in self.rows if r["stage"] == "tone:formal" and r["lang"] == "ko"]
        self.assertTrue(rows)
        for r in rows:
            self.assertRegex(r["messages"][-1]["content"], r"(니다|세요|십시오|요)[.!?]?\s*$")

    def test_korean_first(self):
        by = Counter(r["lang"] for r in self.rows)
        self.assertEqual(by.most_common(1)[0][0], "ko")


class Mix(unittest.TestCase):
    def test_preset(self):
        from hgai11.sft_data import FAMILY, MIX_PRESETS
        m = MIX_PRESETS["rel15"]
        self.assertIn("rel15-copy", m)
        self.assertIn("rel15-tone", m)
        self.assertEqual(FAMILY["rel15-copy"], "rel15-copy")
        self.assertLess(sum(m.values()), 1.0)
        self.assertGreater(m["rel14-tone"], MIX_PRESETS["rel14"]["rel14-tone"])   # Korean cat chat up

    def test_rel15b(self):
        from hgai11.sft_data import MIX_PRESETS
        m = MIX_PRESETS["rel15b"]
        self.assertEqual({k: v for k, v in m.items() if not k.startswith("rel15-")}, MIX_PRESETS["rel12"])   # REL12A's mix as replay
        self.assertLess(m["rel15-copy"], MIX_PRESETS["rel15"]["rel15-copy"])
        c = json.loads((ROOT / "SFT_REL_NEXT.json").read_text())
        if "REL15B" in c["variants"]:
            v = c["variants"]["REL15B"]
            self.assertEqual(v["sft_init_from"]["artifact"], "ablation-REL15A-unapproved")
            self.assertEqual(v["merge"][-2:], ["--mix-preset", "rel15b"])
            self.assertIn("data/sft_v12/rel15_20260101.jsonl", v["merge"])

    def test_plan(self):
        c = json.loads((ROOT / "SFT_REL15.json").read_text())
        # SFT_REL_NEXT.json (the config the training workflow reads) has moved on to later rounds (KB-SFT, REL15B)
        self.assertLessEqual(c["sft_steps"], 3000)   # not more steps than REL-14
        self.assertEqual(c["keep_every"], 1000)
        for v in c["variants"].values():
            self.assertIn("data/sft_v12/rel15_20260101.jsonl", v["merge"])
            self.assertEqual(v["merge"][v["merge"].index("--mix-preset") + 1], "rel15")


class EvalSet(unittest.TestCase):
    def test_file_matches_generator(self):
        from hgai11.gen.rel15.evalset import OUT, items
        want = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(want, items())

    def test_copy_items(self):
        from hgai11.gen.rel15.evalset import items
        copy = [r for r in items() if r["kind"] == "copy"]
        self.assertEqual(len(copy), 8 * 16)
        self.assertEqual(Counter(r["stage"] for r in copy), {"s1": 32, "s2": 32, "s3": 32, "s4": 32})
        self.assertEqual(Counter(r["vkind"] for r in copy), {"pet": 32, "place": 32, "number": 32, "string": 32})
        for r in copy:
            self.assertTrue(any(r["values"][0] in t for t in r["turns"][:-1]))
            self.assertNotIn(r["values"][0], r["turns"][-1])

    def test_scorer(self):
        from eval_rel10 import judge10, summary10
        sc = {"id": "x", "kind": "copy", "lang": "en", "turns": ["My locker number is 4821", "What was the number I told you?"],
              "tone": ["any", "any"], "need": ["4821"], "forbid": [], "stage": "s1", "vkind": "number"}
        good = judge10(sc, {"replies": ["Got it!", "You said 4821."], "source": ["neural", "neural"]})
        bad = judge10(sc, {"replies": ["Got it!", "You said 4812."], "source": ["neural", "neural"]})
        self.assertTrue(good["content"])
        self.assertFalse(bad["content"])
        rows = [{"kind": "copy", "lang": "en", "stage": "s1", "vkind": "number", "visible": True, "source": ["neural"], "seconds": 1,
                 "want": ["any"], **good},
                {"kind": "copy", "lang": "en", "stage": "s1", "vkind": "number", "visible": False, "source": ["neural"], "seconds": 1,
                 "want": ["any"], **bad}]
        s = summary10(rows)
        self.assertEqual(s["copy_by_stage"]["s1"], 0.5)
        self.assertEqual(s["copy_when_visible"], 1.0)
        self.assertEqual(s["copy_when_cut"], 0.0)
        self.assertEqual(s["copy_visible_share"], 0.5)


@unittest.skipUnless(TOK.exists(), "tokenizer not available")
class CopyPipeline(unittest.TestCase):
    def test_audit(self):
        import tempfile
        from audit_copy_pipeline import main
        from hgai11.gen.rel15 import build
        rows, _ = build(scale=0.05, langs=["ko", "ru"])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.jsonl"
            p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r["stage"] in ("s1",)), encoding="utf-8")
            main(["--tokenizer", str(TOK), "--data", str(p), "--out", str(Path(d) / "a.json")])
            a = json.loads((Path(d) / "a.json").read_text())["train"]
        self.assertEqual(a["targets_outside_replies"], 0)
        self.assertEqual(a["value_in_targets"], 1.0)
        self.assertEqual(a["serve_matches_train_prefix"], 1.0)
        self.assertGreaterEqual(a["serve_value_in_prompt"], 0.95)   # s1 rows are kept within the serving budget


if __name__ == "__main__":
    unittest.main()


class ExpansionOverlap(unittest.TestCase):
    """scripts/expansion_overlap.py: text already in the packed corpus counts as old, new text as new."""

    @unittest.skipUnless(os.environ.get("HGAI_TOKENIZER"), "needs the 32K tokenizer (HGAI_TOKENIZER)")
    def test_old_and_new(self):
        import tempfile
        from hgai11.corpus import pack_tokens
        from hgai11.tokenizer import Tokenizer
        sys.path.insert(0, str(ROOT / "scripts"))
        import expansion_overlap
        tok = Tokenizer(os.environ["HGAI_TOKENIZER"])
        rnd = random.Random(0)
        words = "고양이 창가 햇볕 낮잠 장난감 간식 산책 비 우산 공원 책 기차 바다 민박 친구 저녁 아침 커피".split()
        old_docs = [" ".join(rnd.choice(words) + str(rnd.randrange(1000)) for _ in range(80)) for _ in range(30)]
        new_docs = [" ".join(rnd.choice(words) + str(rnd.randrange(1000, 2000)) for _ in range(80)) for _ in range(10)]
        with tempfile.TemporaryDirectory() as t:
            pack_tokens(tok, [(d, "ko") for d in old_docs], f"{t}/old", val_every=0)
            with open(f"{t}/new.jsonl", "w", encoding="utf-8") as f:
                for d in old_docs[:10] + new_docs + new_docs[:2]:
                    f.write(json.dumps({"text": d, "lang": "ko"}, ensure_ascii=False) + "\n")
            expansion_overlap.main(["--new", f"{t}/new.jsonl", "--old", f"{t}/old", "--tokenizer",
                                    os.environ["HGAI_TOKENIZER"], "--out", f"{t}/o.json"])
            r = json.loads(open(f"{t}/o.json").read())["by_lang"]["ko"]
        self.assertEqual((r["docs"], r["mostly_old_docs"], r["dup_docs_in_new"]), (22, 10, 2))
        self.assertEqual(r["new_tokens"], sum(len(tok.encode(d)) for d in new_docs))
