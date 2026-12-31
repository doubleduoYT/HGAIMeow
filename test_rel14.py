"""REL-14 data and evaluation: random context values, no evaluation value in training, Korean quality filters,
the mix, the plan, and the scorer on right and wrong replies."""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))


class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hgai11.gen.rel14 import build
        cls.rows, cls.st = build(scale=0.15)

    def test_values_are_new_in_nearly_every_dialogue(self):
        from hgai11.gen.rel14 import bank as B
        ctx = [r for r in self.rows if r["situation"] == "context3"]
        self.assertGreater(len(ctx), 150)
        answers = Counter(r["messages"][-1]["content"] for r in ctx)
        self.assertGreater(len(answers) / len(ctx), 0.9)   # the last reply carries a value drawn for that dialogue

    def test_no_evaluation_value_in_training(self):
        from hgai11.gen.rel14 import eval_values
        held = eval_values()
        self.assertGreater(len(held), 20)
        for r in self.rows:
            for m in r["messages"]:
                self.assertFalse(any(v in m["content"] for v in held), (r["situation"], m["content"]))

    def test_korean_mash_is_answered_with_a_question(self):
        ko = [r for r in self.rows if r["situation"] == "clarify_ko"]
        self.assertTrue(ko)
        for r in ko:
            self.assertRegex(r["messages"][-1]["content"], r"[?？]|말해 줘|적어 줘")

    def test_particles(self):
        from hgai11.gen.rel14.bank import fmt
        self.assertEqual(fmt("{x:이야/야}", "ko", x="보리"), "보리야")
        self.assertEqual(fmt("{x:이야/야}", "ko", x="복실"), "복실이야")
        self.assertEqual(fmt("{x:을/를} 받았어", "ko", x="우산"), "우산을 받았어")
        self.assertEqual(fmt("{x}. Lo recuerdo.", "es", x="una botella"), "Una botella. Lo recuerdo.")


class Filters(unittest.TestCase):
    def test_ko_quality(self):
        from merge_extra_sft import ko_unnatural
        row = lambda t: {"lang": "ko", "messages": [{"role": "user", "content": "안녕"}, {"role": "assistant", "content": t}]}
        self.assertEqual(ko_unnatural(row("좋아요냥")), "yonyang")
        self.assertEqual(ko_unnatural(row("밥을냥 먹었어")), "broken_ending")
        self.assertIsNone(ko_unnatural(row("좋다냥. 같이 놀자!")))
        self.assertIsNone(ko_unnatural({"lang": "en", "messages": [{"role": "assistant", "content": "좋아요냥"}]}))


class EvalSet(unittest.TestCase):
    def test_file_matches_generator(self):
        from hgai11.gen.rel14.evalset import OUT, items
        self.assertEqual([json.loads(l) for l in OUT.open(encoding="utf-8")], items())

    def test_scorer(self):
        from eval_rel10 import judge10
        items = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/eval_release/rel14_v1.jsonl", encoding="utf-8")}
        pet = items["r14-context-ko-00"]
        x1, x2 = pet["values"]
        ok = lambda sc, rs: judge10(sc, {"replies": rs, "source": ["neural"] * len(rs)})["ok"]
        self.assertTrue(ok(pet, ["좋아!", "따뜻하게 지내.", f"{x2}라고 했어."]))
        self.assertFalse(ok(pet, ["좋아!", "따뜻하게 지내.", f"{x1}라고 했어."]))      # the other pet
        self.assertFalse(ok(pet, ["좋아!", "따뜻하게 지내.", "고양이 이름은 예쁘지!"]))
        gib = items["r14-clarify-ko-03"]
        self.assertTrue(ok(gib, ["무슨 뜻인지 모르겠어. 다시 말해 줄래?"]))
        self.assertFalse(ok(gib, ["좋아! 더 이야기하고 싶은 게 있으면 말해 줘."]))
        plain = items["r14-plain-ko-09"]
        self.assertTrue(ok(plain, ["김치볶음밥 어때? 금방 만들 수 있어.", "과일 요거트가 가볍고 좋아."]))
        self.assertFalse(ok(plain, ["김치볶음밥 어때? 금방 만들 수 있어.", "과일 요거트가 좋다냥!"]))


class Plan(unittest.TestCase):
    def test_config(self):
        c = json.loads((ROOT / "SFT_REL14.json").read_text(encoding="utf-8"))
        self.assertEqual(c, json.loads((ROOT / "SFT_REL_NEXT.json").read_text(encoding="utf-8")))
        a, k = c["variants"]["REL14A"], c["variants"]["REL14K"]
        self.assertEqual(a["merge"], k["merge"])          # the same data; only the starting point differs
        self.assertEqual(a["sft_init_from"]["artifact"], "ablation-REL12A-unapproved")
        self.assertEqual(k["sft_init_from"], {"run": 52694260415, "artifact": "ablation-REL13T-unapproved", "file": "hgai11_sft.last.pt"})
        for f in ("--ko-quality", "--reply-cap", "data/sft_v12/rel14_20261231.jsonl"):
            self.assertIn(f, a["merge"])
        self.assertNotIn("data/sft_v12/rel13t_20261230.jsonl", a["merge"])
        self.assertEqual(a["merge"][a["merge"].index("--mix-preset") + 1], "rel14")
        self.assertLessEqual(c["sft_steps"], 4000)
        self.assertEqual(c["keep_every"], 1000)

    def test_mix(self):
        from hgai11.sft_data import REL14_MIX
        present = {k: v for k, v in REL14_MIX.items() if k not in ("hgai-grow", "rel13-tool")}
        self.assertLessEqual(sum(present.values()), 0.746)          # the base families keep >= 0.25
        self.assertEqual(REL14_MIX["rel13-tool"], 0.0)


if __name__ == "__main__":
    unittest.main()
