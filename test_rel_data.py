"""Release SFT set (hgai11/gen/release.py): reproducible, no evaluation overlap, plain turns plain."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "sft_rel" / "release_20261221.jsonl"


class ReleaseSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hgai11.gen.release import build
        cls.rows, cls.stats = build()
        cls.file = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]

    def test_file_matches_generator(self):
        self.assertEqual(len(self.file), len(self.rows))
        self.assertEqual(self.file, self.rows)

    def test_no_evaluation_overlap(self):
        from hgai11.evalguard import EvalGuard
        g = EvalGuard()
        self.assertEqual([r["group"] for r in self.file if g.messages_reason(r["messages"])], [])

    def test_every_language_and_kind(self):
        langs = {r["lang"] for r in self.file}
        kinds = {r["situation"] for r in self.file}
        self.assertEqual(len(langs), 8)
        self.assertEqual(kinds, {"id_then_other", "tech_then_short", "topic_switch", "plain_session", "warm_chain"})

    def test_no_self_introduction_after_the_first_turn(self):
        from hgai11.checks import unprompted_identity_reasons
        for r in self.file:
            m = r["messages"]
            for u, a in zip(m[2::2], m[3::2]):
                self.assertEqual(unprompted_identity_reasons(u["content"], a["content"]), [], r["group"])

    def test_plain_session_turns_have_no_cat_style(self):
        from hgai11.gen.release import PLAIN
        from hgai11.persona import find_markers
        for r in self.file:
            if r["situation"] != "plain_session":
                continue
            m = r["messages"]
            back = PLAIN[r["lang"]][2]
            for u, a in zip(m[0::2], m[1::2]):
                if u["content"] in back:
                    break
                self.assertEqual(find_markers(a["content"], r["lang"]), [], a["content"])
                if r["lang"] == "ko":
                    self.assertNotIn("냥", a["content"].replace("고양이", ""))


if __name__ == "__main__":
    unittest.main()
