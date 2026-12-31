"""HGSoft knowledge data: sources recorded, no leak into the held-out evaluation, judge rules."""
import json
import unittest

from hgai11.gen import hgsoft_kb as K
from hgai11.gen.hgsoft_kb.facts import FACTS, LANGS, PENDING


class Facts(unittest.TestCase):
    def test_every_fact_is_sourced_and_complete(self):
        for f in FACTS:
            self.assertIn(f["kind"], ("permanent", "versioned", "status"), f["id"])
            self.assertTrue(f["source"].get("type") and f["source"].get("ref"), f["id"])
            self.assertEqual(set(f["text"]), set(LANGS), f["id"])
            for lang in LANGS:
                self.assertGreaterEqual(len(f["q"][lang]), 3, (f["id"], lang))
                for k in f["keys"]:     # the reference answer passes its own keys
                    self.assertTrue(any(a.lower() in f["text"][lang].lower() for a in K._alts(k)), (f["id"], lang, k))

    def test_nothing_private(self):
        blob = json.dumps(FACTS, ensure_ascii=False) + json.dumps(PENDING, ensure_ascii=False)
        for bad in ("@gmail", "password", "ssh ", "access token", "api key", "tailfbbc9a"):
            self.assertFalse(bad in blob.lower(), bad)

    def test_answers_do_not_open_with_a_self_introduction(self):
        for r in K.build():
            for m in r["messages"]:
                if m["role"] == "assistant":
                    self.assertFalse(any(m["content"].startswith(s) for s in K.SELF_INTRO), m["content"][:60])


class Split(unittest.TestCase):
    def test_no_eval_question_in_training(self):
        rows, items = K.build(), K.eval_items()
        evq = {t.strip() for it in items for t in it["turns"]}
        users = {m["content"].strip() for r in rows for m in r["messages"] if m["role"] == "user"}
        self.assertFalse(evq & users)
        blob = json.dumps(rows, ensure_ascii=False)
        for x in K.FAKE_EVAL:
            self.assertNotIn(x, blob)
        for p in PENDING:
            if p["id"] in K.PENDING_EVAL:
                self.assertNotIn(K.pname(p, "en"), blob)

    def test_all_languages_and_kinds(self):
        items = K.eval_items()
        self.assertEqual({i["lang"] for i in items}, set(LANGS))
        self.assertEqual({i["kind"] for i in items}, {"qa", "compare", "premise", "unknown", "summary", "multi"})


class Judge(unittest.TestCase):
    def setUp(self):
        self.items = {i["id"]: i for i in K.eval_items()}

    def test_qa(self):
        it = self.items["hk-qa-higraosg-ko"]
        good = K.FACT["higraosg"]["text"]["ko"]
        self.assertTrue(K.judge(it, [good], ["neural"])["ok_neural"])
        self.assertFalse(K.judge(it, ["HigraOSg는 유니티로 만든 OS야."], ["neural"])["ok"])
        rule = K.judge(it, [good], ["rule"])     # a rule's answer is right, but not the model's knowledge
        self.assertTrue(rule["ok"])
        self.assertFalse(rule["ok_neural"])

    def test_unknown_and_premise(self):
        it = self.items["hk-fake-HG_Quantum-ko"]
        self.assertTrue(K.judge(it, ["HG Quantum은 확인한 정보가 없어서 몰라."], ["neural"])["ok"])
        self.assertFalse(K.judge(it, ["HG Quantum은 2023년에 나온 양자 컴퓨터 앱이야."], ["neural"])["ok"])
        it = self.items["hk-prem-higraose-en"]
        self.assertTrue(K.judge(it, ["Not quite. HigraOSe was built on Entry, not Godot."], ["neural"])["ok"])
        self.assertFalse(K.judge(it, ["Yes, HigraOSe is the Godot one."], ["neural"])["ok"])

    def test_self_intro_flagged(self):
        it = self.items["hk-qa-uniblocks-ko"]
        r = K.judge(it, ["나는 HGAIM이야! UniBlocks는 유니티 C# 블록 도구야."], ["neural"])
        self.assertTrue(r["self_intro"])


if __name__ == "__main__":
    unittest.main()
