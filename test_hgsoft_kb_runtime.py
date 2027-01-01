"""HGSoft knowledge base at run time: answers only questions about a verified topic, never a task that only
mentions it; Raw and Guarded never use it."""
import unittest

from hgai11 import hgsoft_kb
from hgai11.identity import identity_answer as _identity_answer


def identity_answer(q, lang, **kw):
    return _identity_answer(q, lang, kb=True, **kw)

ASK = [
    ("HG가 무슨 뜻이야?", "ko", "hg-meaning"),
    ("HigraOSg 최신 버전 알려 줘", "ko", "higraosg"),
    ("Gunsaw Mobile 햅틱은 어떻게 돼?", "ko", "gunsaw-features"),
    ("Gunsaw Mobile 멀티플레이는 어떻게 만들었어?", "ko", "gunsaw-multiplayer"),
    ("What is HG Plaza?", "en", "hg-plaza"),
    ("C:U 3D는 어떻게 됐어?", "ko", "cu-3d"),
    ("HigraOSe랑 HigraOSg 차이가 뭐야?", "ko", "higraose-vs-g"),
    ("Gunsaw Mobileのマルチプレイはどう作った？", "ja", "gunsaw-multiplayer"),
    ("Что такое HGCUServer?", "ru", "hgcuserver"),
    ("HGDE가 뭐야?", "ko", "hgde"),
    ("UniBlocks", "en", "uniblocks"),
]
NOT_ASKED = [
    ("HigraOS로 짧은 이야기 써 줘", "ko"),
    ("HigraOS 재밌더라", "ko"),
    ("Translate 'HGAIM is a cat' into Korean", "en"),
    ("Write python code that prints HGAIM", "en"),
    ("Gunsaw Mobile을 영어로 번역해 줘", "ko"),
    ("오늘 날씨 어때?", "ko"),
    ("12 곱하기 7은?", "ko"),
    ("Écris un poème sur HigraOS", "es"),
    ("HGSoft 주가는 얼마야?", "ko"),            # a question the knowledge base does not answer: no description instead
    ("HGSoft에서 일하고 싶은데 채용해?", "ko"),
    ("HGAIM 가격 얼마야?", "ko"),
    ("How much does HGAIM cost?", "en"),
    ("Is HigraOS better than Windows?", "en"),
    ("Gunsaw Mobile 재밌어?", "ko"),
]


class Runtime(unittest.TestCase):
    def test_available(self):
        self.assertTrue(hgsoft_kb.available())

    def test_questions_get_the_right_fact(self):
        for q, lang, fid in ASK:
            r = identity_answer(q, lang)
            self.assertIsNotNone(r, q)
            self.assertEqual(r[0], "kb-" + fid, q)

    def test_mentions_are_not_answered(self):
        for q, lang in NOT_ASKED:
            self.assertIsNone(identity_answer(q, lang), q)

    def test_invented_variants_are_not_answered(self):
        for q, lang in [("HigraOS X Ultra는 언제 나왔어?", "ko"), ("When did HG Quantum come out?", "en"),
                        ("HigraOS Pro는 뭐야?", "ko"), ("HGAI Plus 요금이 얼마야?", "ko")]:
            self.assertIsNone(identity_answer(q, lang), q)
        self.assertIsNotNone(identity_answer("HG OS 2 PyGame판이 뭐야?", "ko"))
        for q in ("HigraOSg 1.5 버전", "Gunsaw Mobile v3.2.0", "HGAIM Pi 3B", "HigraOSe and HigraOSg"):
            self.assertFalse(hgsoft_kb.unknown_variant(q), q)

    def test_what_is_in_every_language(self):
        for q, lang in [("HigraOS가 뭐야?", "ko"), ("What is HigraOS?", "en"), ("HigraOSって何？", "ja"),
                        ("HigraOS是什么？", "zh-Hans"), ("HigraOS是什麼？", "zh-Hant"), ("Что такое HigraOS?", "ru"),
                        ("¿Qué es HigraOS?", "es"), ("O que é o HigraOS?", "pt")]:
            r = identity_answer(q, lang)
            self.assertEqual(r and r[0], "kb-higraos", q)

    def test_release_details(self):
        # Facts from public releases (detail_of an overview): asked for, they answer; too close to call, the overview does.
        for q, lang, want in [("Gunsaw Mobile 라이선스가 뭐야?", "ko", "kb-gunsaw-licenses"),
                              ("When did UniBlocks v0.9.0 come out?", "en", "kb-uniblocks-v090"),
                              ("KartSim Mobile APK는 몇 종류야?", "ko", "kb-kartsim-preview"),
                              ("How does Overuse Controller work?", "en", "kb-overuse-controller"),
                              ("Can I play KartSim Mobile now?", "en", "kb-kartsim-mobile"),
                              ("¿De qué género es ArenaSaw?", "es", "kb-arenasaw")]:
            r = identity_answer(q, lang)
            self.assertEqual(r and r[0], want, q)

    def test_switch_off(self):
        import os
        os.environ["HGAI_HGSOFT_KB"] = "0"
        try:
            self.assertIsNone(identity_answer("HG가 무슨 뜻이야?", "ko"))
        finally:
            del os.environ["HGAI_HGSOFT_KB"]

    def test_stored_answers_unchanged_without_kb(self):
        # The SFT generators call identity_answer without kb: their data must not change.
        self.assertEqual(_identity_answer("UniBlocks가 뭐야?", "ko")[0], "project_uniblocks")
        self.assertIsNone(_identity_answer("HG가 무슨 뜻이야?", "ko"))
        from hgai11.identity import ANSWERS, RUNTIME_PROJECTS
        self.assertIn("ArenaSaw", ANSWERS["projects"]["ko"][0])
        self.assertNotEqual(ANSWERS["projects"]["ko"], RUNTIME_PROJECTS["ko"])

    def test_core_identity_answers_unchanged(self):
        self.assertEqual(identity_answer("너는 누구야?", "ko")[0], "who_are_you")
        self.assertEqual(identity_answer("HGAI가 뭐야?", "ko")[0], "service")
        self.assertEqual(identity_answer("HGSoft 프로젝트 뭐 있어?", "ko")[0], "projects")
        self.assertEqual(identity_answer("Who made you?", "en")[0], "who_made_you")

    def test_answer_language_and_formal_register(self):
        r = identity_answer("HigraOS가 뭐예요?", "ko")
        self.assertTrue(r[1].endswith("목표예요."), r[1])
        r = identity_answer("What is HG Plaza?", "en", answer_lang="ja")
        self.assertIn("広場", r[1])

    def test_held_out_phrasings_are_not_in_the_runtime_file(self):
        import json
        from pathlib import Path
        root = Path(__file__).resolve().parent
        with (root / "data/eval_release/hgsoft_kb_v1.jsonl").open(encoding="utf-8") as fh:
            held = {json.loads(l)["turns"][-1] for l in fh}
        with (root / "data/hgsoft_kb/facts.jsonl").open(encoding="utf-8") as fh:
            facts = [json.loads(l) for l in fh]
        for f in facts:
            for phs in f["ask"].values():
                self.assertFalse(set(phs) & held, f["id"])

    def test_raw_and_guarded_do_not_call_it(self):
        import inspect
        from hgai11.engine import HGAIEngineV11
        for name in ("_reply_raw", "_reply_guarded"):
            src = inspect.getsource(getattr(HGAIEngineV11, name))
            for call in ("identity_answer", "_identity(", "kb_answer", "_fast("):
                self.assertNotIn(call, src, name)

if __name__ == "__main__":
    unittest.main()
