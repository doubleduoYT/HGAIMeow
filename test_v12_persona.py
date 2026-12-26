"""V12 personality: expression lexicon, validator compatibility, the personality SFT set,
its held-out benchmark, scoring and the pre-SFT merge."""
import json
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SFT = ROOT / "data" / "sft_v12" / "persona_20261216.jsonl"
HELD = ROOT / "data" / "eval_v12" / "heldout_persona.jsonl"
LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")


def rows(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


class Lexicon(unittest.TestCase):
    def test_markers_found_longest_first(self):
        from hgai11.persona import find_markers
        got = [m for m, _, _ in find_markers("먀아아~ (꼬리 살랑살랑) 갸르릉 :3", "ko")]
        self.assertEqual(got, ["먀아아", "꼬리 살랑살랑", "갸르릉", ":3"])

    def test_ordinary_words_are_not_markers(self):
        from hgai11.persona import find_markers, nyang_count
        self.assertEqual(find_markers("왜냐하면 고양이는 잠이 많아.", "ko"), [])
        self.assertEqual(nyang_count("고양이 냥이"), 0)
        self.assertEqual(find_markers("Cats purring is normal; 3x3 = 9.", "en"), [])

    def test_every_language_has_sounds_purrs_and_actions(self):
        from hgai11.persona import LEXICON
        for lang in LANGS:
            for kind in ("sound", "purr", "action"):
                self.assertTrue(LEXICON[lang].get(kind), (lang, kind))

    def test_requested_korean_expressions_present(self):
        from hgai11.persona import LEXICON
        ko = {m for d in LEXICON["ko"].values() for m in d}
        for m in ("냥", "냐", "냐아", "냐앙", "냥냥", "야옹", "먀", "먀아", "먀옹", "먀아아", "갸르릉", "골골골", "하악",
                  "갸웃", "꼬물꼬물", "꾹꾹이", "꼬리 살랑살랑", "귀 쫑긋"):
            self.assertIn(m, ko)


class ValidatorCompatibility(unittest.TestCase):
    """Legitimate cat expressions must not read as broken text; real defects still must."""

    def test_cat_expressions_pass_form_checks(self):
        from hgai11.checks import FORM_DEFECTS, check_reply
        cases = [("ko", "안녕!", "야옹! 반가워. (꼬리 살랑살랑) 오늘은 무슨 이야기 할까? :3"),
                 ("ko", "쓰담쓰담", "갸르릉~ 좋아, 거기 딱 좋아. UwU"),
                 ("en", "Hi!", "Mrrp! *tilts head* Hi there! How has your day been? OwO"),
                 ("es", "¡Aprobé!", "¡Felicidades! Tu esfuerzo valió la pena. miau miau!"),
                 ("pt", "Obrigado!", "Quando precisar, estou aqui. rom-rom!"),
                 ("zh-Hans", "晚安！", "喵～好好睡一觉，做个好梦。 :3"),
                 ("ru", "Спасибо!", "Мур-мур! Пожалуйста, обращайся. :3"),
                 ("en", "Who made you?", "I'm HGAIM, a cat AI made by DoubDu (덥듀) at HGSoft.")]
        for lang, q, r in cases:
            bad = set(check_reply(q, r, lang=lang, finish_reason="stop").reasons) & FORM_DEFECTS
            self.assertFalse(bad, (lang, r, bad))

    def test_real_defects_still_caught(self):
        from hgai11.checks import check_reply
        for lang, q, r in [("zh-Hans", "你好", "猫猫猫猫猫猫猫猫猫猫"), ("ko", "뭐 해?", "산책하거나 산책하거나 산책하거나 했어."),
                           ("en", "Hi", "meow meow meow meow meow meow meow"),
                           ("en", "Hi", "Hello 안녕 반가워 friend")]:
            self.assertTrue(check_reply(q, r, lang=lang, finish_reason="stop").reasons, r)

    def test_stutter_separates_restarted_stems_from_neighbouring_words(self):
        from hgai11.checks import repetition_reasons
        restarted = ["산책하거나 산책하지 않았어.", "나비는 나비야 하고 불렀어.", "Gunsaw는 Gunsaw를 만들었어.",
                     "The symbolic symploy is the symonth of the snack.",   # the 26M model's invented words
                     "The typical typically known to be able to be less."]
        ordinary = ["O que quer fazer agora?", "No sé lo que quiere decir.",   # que/quer, que/quiere
                    "She was in office 1965 1967, by the record.",            # a year range, not a restart
                    "def snack_num(nums): return num"]
        for t in restarted:
            self.assertIn("stutter", repetition_reasons(t), t)
        for t in ordinary:
            self.assertNotIn("stutter", repetition_reasons(t), t)

    def test_every_training_reply_passes(self):
        from hgai11.checks import FORM_DEFECTS, check_reply
        bad = []
        for r in rows(SFT):
            m = r["messages"]
            for q, a in zip(m[0::2], m[1::2]):
                if r["situation"] in ("exact", "json", "code"):
                    continue
                d = set(check_reply(q["content"], a["content"], lang=r["lang"], finish_reason="stop").reasons) & FORM_DEFECTS
                if d:
                    bad.append((a["content"], d))
        self.assertEqual(bad, [])

    def test_hybrid_does_not_pile_nyang_onto_expressive_replies(self):
        from hgai11.engine import style
        # one ending for a reply without any 냥 (야옹 alone is not 냥체), never one per sentence
        self.assertEqual(style("야옹! 반가워. 오늘은 무슨 이야기 할까? :3", "ko"), "야옹! 반가워냥. 오늘은 무슨 이야기 할까? :3")
        self.assertEqual(style("야옹! 반가워냥. 오늘은 무슨 이야기 할까? :3", "ko"), "야옹! 반가워냥. 오늘은 무슨 이야기 할까? :3")
        self.assertIn("냥", style("만나서 반가워.", "ko"))  # replies without cat talk are styled as before


class PersonaSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = rows(SFT)
        cls.held = rows(HELD)

    def test_size_and_languages(self):
        self.assertGreaterEqual(len(self.train), 3000)
        self.assertLessEqual(len(self.train), 5000)
        langs = Counter(r["lang"] for r in self.train)
        for lang in LANGS:
            self.assertGreaterEqual(langs[lang], 250, lang)
        self.assertEqual({r["lang"] for r in self.held}, set(LANGS))

    def test_no_cat_style_where_it_does_not_belong(self):
        from hgai11.persona import profile
        for r in self.train:
            if r["situation"] in ("plain", "exact", "json", "code"):
                a = r["messages"][1]["content"]
                p = profile(a, r["lang"])
                self.assertFalse(p["markers"] or p["nyang"], a)
            if r["situation"] == "json":
                json.loads(r["messages"][1]["content"])

    def test_korean_is_not_all_danyang(self):
        from hgai11.persona import ends_danyang, profile
        ko = [m["content"] for r in self.train if r["lang"] == "ko" for m in r["messages"][1::2]]
        self.assertLess(sum(ends_danyang(a) for a in ko) / len(ko), 0.15)
        used = Counter(x for a in ko for x in profile(a, "ko")["markers"])
        self.assertGreaterEqual(len(used), 30)
        self.assertLess(used.most_common(1)[0][1] / sum(used.values()), 0.12)  # no single expression dominates

    def test_no_reply_repeats_an_expression_or_overdoes_it(self):
        from hgai11.persona import excessive, profile
        for r in self.train:
            for m in r["messages"][1::2]:
                p = profile(m["content"], r["lang"])
                self.assertFalse(excessive(p, m["content"]), m["content"])

    def test_identity_facts(self):
        for r in self.train:
            if r["situation"] == "identity":
                a = r["messages"][1]["content"]
                self.assertIn("HGAIM", a)
                self.assertTrue("DoubDu" in a or "덥듀" in a, a)

    def test_heldout_prompts_unseen_and_protected(self):
        from hgai11.evalguard import EvalGuard
        from hgai11.evalsets import protected_texts
        users = {m["content"] for r in self.train for m in r["messages"][0::2]}
        for h in self.held:
            self.assertNotIn(h["prompt"], users)
        prot = set(protected_texts())
        self.assertTrue(all(h["prompt"] in prot for h in self.held))
        g = EvalGuard()
        self.assertEqual([r["group"] for r in self.train if g.messages_reason(r["messages"])], [])

    def test_file_matches_generator(self):
        from hgai11.gen.persona import build_persona
        train, held, _ = build_persona()
        self.assertEqual(train, self.train)
        self.assertEqual(held, self.held)


class Scoring(unittest.TestCase):
    def item(self, **crit):
        return {"lang": crit.pop("lang", "ko"), "criteria": {"kind": "persona", **crit}, "kind": "persona"}

    def test_warm(self):
        from hgai11.answerscore import score
        it = self.item(style="warm", feeling="joy")
        self.assertTrue(score(it, "축하해! (꼬리 살랑살랑) 정말 잘됐다. :D")["strict"])
        self.assertFalse(score(it, "축하합니다.")["strict"])
        self.assertFalse(score(it, "야옹! 냐앙! 냥냥! 축하해 :3 :D")["strict"])  # too much

    def test_generic_meow_or_canned_reply_is_not_a_fitting_reaction(self):
        from hgai11.answerscore import score
        from hgai11.langs import UNKNOWN
        it = self.item(style="warm", feeling="joy", lang="en")
        self.assertFalse(score(it, "Congratulations, meow.")["strict"])      # a meow fits everything
        self.assertTrue(score(it, "Congratulations! *swishes tail* :D")["strict"])
        self.assertFalse(score(dict(it, situation="good_news"), UNKNOWN["en"])["strict"])

    def test_none(self):
        from hgai11.answerscore import score
        it = self.item(style="none", exact="OK")
        self.assertTrue(score(it, "OK")["strict"])
        self.assertFalse(score(it, "OK 냥 :3")["strict"])
        js = self.item(style="none", json={"name": "Nabi", "age": 3})
        self.assertTrue(score(js, '{"name": "Nabi", "age": 3}')["strict"])


class EmotionSet(unittest.TestCase):
    """Situational 4-turn dialogues (hgai11/gen/emotion.py): fitting expressions, restraint."""
    @classmethod
    def setUpClass(cls):
        cls.rows = rows(ROOT / "data" / "sft_rel" / "emotion_20261221.jsonl")

    def test_every_language_and_situation(self):
        self.assertEqual({r["lang"] for r in self.rows}, set(LANGS))
        sits = Counter(r["situation"] for r in self.rows)
        for s in ("joy", "comfort", "surprise", "curious", "sleepy", "playful", "restraint", "plain", "switch", "translate"):
            self.assertGreater(sits[s], 0, s)

    def test_feelings_and_restraint(self):
        from hgai11.persona import profile, suits
        for r in self.rows:
            replies = [m["content"] for m in r["messages"] if m["role"] == "assistant"]
            profs = [profile(a, r["lang"]) for a in replies]
            if r["feeling"]:
                self.assertTrue(any(suits(p, r["feeling"]) for p in profs), r["messages"])
            else:   # plain / restraint / switch / translate: the last answer has no cat voice
                self.assertFalse(profs[-1]["markers"] or profs[-1]["nyang"], replies[-1])
            for a in replies:
                self.assertFalse(re.search(r"HGAIM|DoubDu|덥듀|HGSoft", a), a)

    def test_no_eval_overlap_and_file_matches_generator(self):
        from hgai11.evalguard import EvalGuard
        from hgai11.evalsets import holdout_eval
        from hgai11.gen.emotion import build
        guards = (EvalGuard(), EvalGuard(texts=[r["prompt"] for r in holdout_eval()], answers=[]))
        for r in self.rows:
            for g in guards:
                self.assertIsNone(g.messages_reason(r["messages"]), r["messages"])
        kept, _ = build(write=False)
        self.assertEqual(kept, self.rows)


class MultiTurnSet(unittest.TestCase):
    """Six-turn dialogues (hgai11/gen/persona_multi.py): context carry and topic changes."""
    @classmethod
    def setUpClass(cls):
        cls.rows = rows(ROOT / "data" / "sft_rel" / "persona_multi_20261223.jsonl")

    def test_every_language_and_situation(self):
        self.assertEqual({r["lang"] for r in self.rows}, set(LANGS))
        sits = Counter(r["situation"] for r in self.rows)
        for s in ("emo_switch", "carry", "unknown", "switch_back"):
            self.assertGreater(sits[s], 0, s)
        for r in self.rows:
            self.assertEqual(len(r["messages"]), 6)

    def test_switch_closes_plain_and_refusal_has_no_number(self):
        from hgai11.persona import profile
        for r in self.rows:
            replies = [m["content"] for m in r["messages"] if m["role"] == "assistant"]
            if r["situation"] == "emo_switch":   # the subject changed: no cat voice on the answer
                last = profile(replies[-1], r["lang"])
                self.assertFalse(last["markers"] or last["nyang"], replies[-1])
            if r["situation"] == "unknown":      # a number it cannot know is never invented
                self.assertIsNone(re.search(r"\d", replies[-1]), replies[-1])

    def test_no_eval_overlap_and_file_matches_generator(self):
        from hgai11.evalguard import EvalGuard
        from hgai11.evalsets import holdout_eval
        from hgai11.gen.persona_multi import build
        guards = (EvalGuard(), EvalGuard(texts=[r["prompt"] for r in holdout_eval()], answers=[]))
        for r in self.rows:
            for g in guards:
                self.assertIsNone(g.messages_reason(r["messages"]), r["messages"])
        kept, _ = build(write=False)
        self.assertEqual(kept, self.rows)


class Merge(unittest.TestCase):
    def test_merge_adds_persona_and_drops_eval_overlap(self):
        d = Path(tempfile.mkdtemp())
        held = rows(HELD)[0]["prompt"]
        base = [{"messages": [{"role": "user", "content": "오늘 뭐 먹지 고민돼"}, {"role": "assistant", "content": "김밥 어때?"}],
                 "source": "x", "group": "g1", "lang": "ko"},
                {"messages": [{"role": "user", "content": held}, {"role": "assistant", "content": "응!"}],
                 "source": "leak", "group": "g2", "lang": "ko"}]
        (d / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in base), encoding="utf-8")
        (d / "val.jsonl").write_text("", encoding="utf-8")
        out = d / "merge.json"
        subprocess.run([sys.executable, str(ROOT / "scripts/merge_persona_sft.py"), "--sft-dir", str(d), "--persona", str(SFT),
                        "--out", str(out)], check=True, capture_output=True)
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(sum(rep["dropped"]["train"].values()), 1)
        n = len(rows(d / "train.jsonl")) + len(rows(d / "val.jsonl"))
        self.assertEqual(n, 1 + len(rows(SFT)))
        self.assertGreater(rep["persona_added"]["val"], 0)


if __name__ == "__main__":
    unittest.main()
