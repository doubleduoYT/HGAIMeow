"""Hybrid's honest fallbacks, plain tone, and names / code fences under no_repeat_ngram."""
import random
import re
import unittest

from hgai11.engine import FALLBACK_RESPONSE, HGAIEngineV11, keep_whole_sequences
from hgai11.fallbacks import _RX, ALL, REPLIES, fallback_reply, kind_of
from hgai11.npmodel import RepeatGuard
from hgai11.outputmode import decat, plain_request, split_plain
from hgai11.persona import canned, profile


class Fallbacks(unittest.TestCase):
    def test_every_kind_has_replies_in_both_tones(self):
        for lang, rx in _RX.items():
            for kind in {k for k, _ in rx} | {"talk"}:
                for cat, plain in REPLIES[lang][kind]:
                    p = profile(plain, lang)
                    self.assertFalse(p["total"] or p["nyang"], (kind, plain))
                    self.assertFalse(re.search(r"요냥|니다냥", cat), cat)
                    self.assertTrue(canned(cat) and canned(plain))

    def test_kinds(self):
        for q, k in {"이직 면접 최종 합격했대": "good", "시험 통과 못했어": "hard", "할머니가 돌아가셨어": "loss",
                     "커피랑 홍차 중에 뭐가 나아?": "choice", "치킨 먹을까 피자 먹을까?": "choice", "하늘은 왜 파란색이야?": "question",
                     "내가 아까 산다고 한 게 뭐지?": "recall", "배가 너무 아파": "sick", "자바로 정렬 코드 짜줘": "code",
                     "HGSoft는 사람이야, 아니면 회사야?": "names", "오늘 하루 어땠어?": "about_me", "비가 그쳤네": "talk", "과일 이름 두 개만 써 줘": "request",
                     "이제 자러 갈래": "bye", "오랜만이야": "hello", "정말 고마워": "thanks", "오늘 정말 신났어": "happy"}.items():
            self.assertEqual(kind_of(q, "ko"), k, q)
        for q, k in {"List 3 animals.": "request", "My dog died yesterday": "loss", "Tea or coffee?": "choice", "Why do cats purr?": "question"}.items():
            self.assertEqual(kind_of(q, "en"), k, q)

    def test_not_the_reply_just_given(self):
        rng, recent = random.Random(0), []
        for _ in range(len(REPLIES["ko"]["question"])):
            recent.append(fallback_reply("왜 그래?", "ko", rng, recent)[1])
        self.assertEqual(len(set(recent)), len(recent))


class Hybrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = HGAIEngineV11(None, seed=0)

    def setUp(self):
        self.e.reset()

    def test_no_fixed_sentence(self):
        out = [self.e.reply(q) for q in ("저녁놀이 참 붉더라", "달팽이는 왜 느려?", "창고 문이 삐걱거려")]
        self.assertFalse([r for r in out if FALLBACK_RESPONSE in r])
        self.assertEqual(len(set(out)), 3)
        self.assertEqual([a for _, a in self.e.history], out)
        self.assertEqual([a for _, a in self.e.v10.history], out)

    def test_plain_tone_holds_until_taken_back(self):
        self.assertNotIn("냥", self.e.reply("냥 붙이지 말고 말해 줘"))
        for q in ("달팽이는 왜 느려?", "저녁놀이 참 붉더라", "요즘 일이 너무 힘들어"):
            r = self.e.reply(q)
            self.assertFalse(profile(r, "ko")["total"] or "냥" in r, (q, r))
        self.assertIn("냥", self.e.reply("다시 냥체로 말해줘"))
        self.assertIn("냥", self.e.reply("달팽이는 왜 느려?"))

    def test_a_reply_of_only_meows_is_replaced(self):
        self.e.plain_tone = True
        self.assertIn(self.e._output_mode("안녕하신가", "고로롱 고로롱", {"lang": "ko"}), ALL)

    def test_question_in_the_same_message_is_answered(self):
        tr = {}
        r = self.e.reply("일반적인 말투로 설명해 줘. 달팽이는 왜 느려?", trace=tr)
        self.assertNotEqual(tr.get("detail"), "tone-request")
        self.assertIn(r, ALL)
        self.assertNotIn("냥", r)

    def test_requests(self):
        for q in ("냥냥거리지 말고 들어 줘", "고양이 말투는 빼고 대답해 줄래", "격식 있는 말투로만 답해 주세요", "격식 있게 답해 주세요", "Speak normally please",
                  "고양이처럼 말하지 마", "일반 말투로 바꿔 줘", "Can you drop the cat voice?",
                  "사람처럼 말해 줘", "냥냥체 싫어", "Stop meowing", "No cat talk please"):
            self.assertIs(plain_request(q), True, q)
            self.assertIsNone(split_plain(q), q)
        for q in ("정중하게 거절하는 말 알려줘", "고양이가 냥냥거려", "그냥 말하지 마", "사람처럼 말하는 고양이 있어?", "I have no cat", "고양이 말투 어떻게 써?", "냥이 없이 못 살아", "보통 고양이는 몇 살까지 살아?"):
            self.assertIsNone(plain_request(q), q)
        self.assertEqual(decat("(꾹꾹이) 고로롱~ 쉬어도 된다냥.", "ko"), "쉬어도 된다.")


class KeepWhole(unittest.TestCase):
    def _run(self, ids, keep):
        """The tokens of `ids` the guard would have banned."""
        g, out, bad = RepeatGuard(4, keep), [], []
        for t in ids:
            if t in g.banned(out):
                bad.append(len(out))
            out.append(t)
            g.push(out)
        return bad

    def test_name_may_be_finished_again_but_not_looped(self):
        name = (1, 2, 3, 4)
        text = [9, *name, 8, 7, *name, 6]
        self.assertTrue(self._run(text, ()))
        self.assertEqual(self._run(text, [name]), [])
        self.assertTrue(self._run([*name] * 6, [name]))                    # HGSoft HGSoft HGSoft ...
        self.assertTrue(self._run([5, *name, 6, 7, 5, *name, 6, 7], [name]))  # the same phrase twice

    def test_without_names_it_is_the_plain_rule(self):
        rng = random.Random(0)
        for _ in range(200):
            ids = [rng.randrange(3) for _ in range(30)]
            g, out = RepeatGuard(4), []
            for t in ids:
                want = {out[j + 3] for j in range(len(out) - 3) if out[j:j + 3] == out[-3:]} if len(out) >= 3 else set()
                self.assertEqual(g.banned(out), want)
                out.append(t)
                g.push(out)

    def test_nested_names(self):
        short, long = (1, 2), (0, 1, 2, 3)
        g, out = RepeatGuard(4, [short, long]), []
        for t in (0, 1, 2, 3):
            out.append(t)
            g.push(out)
        self.assertEqual(g.units, [long])

    def test_sequences_of_a_tokenizer(self):
        class Chars:   # one token per character, "\u2581" before a text of its own, like sentencepiece
            def encode(self, t):
                return [ord(c) for c in ("\u2581" + t if t else "")]

            def decode(self, ids):
                return "".join(map(chr, ids)).replace("\u2581", "")
        keep = keep_whole_sequences(Chars())
        self.assertIn(tuple(map(ord, "HGSoft")), keep)
        self.assertIn(tuple(map(ord, "```")), keep)
        for t in ("HGAIM은 HGSoft의 AI, HGSoft가 만듦", "코드:\n```a\n```\n끝"):
            self.assertEqual(self._run([ord(c) for c in t], keep), [], t)


if __name__ == "__main__":
    unittest.main()
