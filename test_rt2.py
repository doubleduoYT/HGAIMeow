"""RT2 (Hybrid and Guarded checks after REL-11): good answers pass, bad answers are still blocked.

- a requested answer language is the language the reply is checked against, for later turns too;
- a tone request lasts for the conversation (Guarded rejects the cat voice after a plain-tone request);
- stories, poems and role-play are not rejected as off topic;
- what identity.json confirms (projects, the game) is not an invented name; calling one of them an
  AI, or describing an undocumented project, is rejected;
- learning to program is not a code request;
- form, language, repetition, salad, drift and arithmetic checks are unchanged.
"""
import json
import unittest
from collections import Counter, defaultdict

from hgai11.checks import GUARD_REJECT, check_reply
from hgai11.engine import HGAIEngineV11
from hgai11.langs import query_lang
from hgai11.requests import creative_request, identity_contradiction, language_request, tone_request


class Stub:
    """A model that answers with self.text (each attempt gets the same text)."""
    def __init__(self):
        self.text = ""


def engine():
    e = HGAIEngineV11(None, seed=0)
    stub = Stub()
    e.backend = object()
    e.neural_enabled = True
    e._prompt = lambda *a, **k: [0] * 8
    e._generate = lambda *a, **k: (stub.text, -0.4)
    return e, stub


def talk(mode, turns):
    e, stub = engine()
    out = []
    for user, model in turns:
        stub.text = model
        tr = {}
        reply = e.reply(user, mode=mode, trace=tr)
        out.append((reply, tr))
    return out


def model_answered(tr):
    return tr.get("route", "").startswith("neural")


class Requests(unittest.TestCase):
    def test_language_requests(self):
        for q, want in [("이제부터 한국어로 답해줘", "ko"), ("앞으로는 영어로 대답해 줄래?", "en"),
                        ("Can you reply in Korean from now on?", "ko"), ("ここから先は英語で返事してくれる？", "en"),
                        ("以后请用中文回答我", "zh-Hans"), ("Можешь дальше отвечать по-английски?", "en"),
                        ("¿Puedes responderme en inglés a partir de ahora?", "en"), ("De agora em diante me responda em português", "pt"),
                        ("대답은 일본어로 해 줘", "ja"), ("Quero as respostas em espanhol", "es")]:
            self.assertEqual(language_request(q), want, q)
        self.assertEqual(language_request("以後請用中文回答我", "zh-Hant"), "zh-Hant")
        for q in ["영어로 번역해줘: 안녕", "고양이를 영어로 뭐라고 해?", "How do you say cat in Japanese?",
                  "영어 공부 어떻게 해?", "English is hard", "Как сказать кошка по-английски?"]:
            self.assertIsNone(language_request(q), q)

    def test_creative_and_tone_requests(self):
        for q in ["너에 대한 이야기를 써 줘", "Write a story about you", "あなたについてのお話を書いて", "写一个关于你的故事",
                  "Напиши историю о себе", "Escribe una historia sobre ti", "Escreva uma história sobre você", "해적인 척 해봐",
                  "네 하루를 이야기로 만들어 봐"]:
            self.assertTrue(creative_request(q), q)
        for q in ["로마의 역사 알려줘", "Tell me about the history of Rome", "Расскажи историю России", "이야기 좀 하자"]:
            self.assertFalse(creative_request(q), q)
        for q in ["냥체로 답해", "Put some meows in your replies", "普通に話して", "猫語で話して", "用猫语说话", "Говори по-кошачьи", "Fala como gata", "평범하게 말해줘", "Talk to me like a cat"]:
            self.assertTrue(tone_request(q), q)
        self.assertFalse(tone_request("고양이가 왜 상자를 좋아해?"))

    def test_identity_contradiction(self):
        self.assertTrue(identity_contradiction("Casualties: Unknown에 대해", "Casual는 AI 모델이다냥"))
        self.assertTrue(identity_contradiction("What is CUNeural?", "CUNeural is an AI chatbot made by HGSoft."))
        self.assertFalse(identity_contradiction("Casualties: Unknown에 대해", "Casualties: Unknown은 게임이야. CUNeural이 PPO로 살아남는 법을 배워."))
        self.assertFalse(identity_contradiction("讲一个有HGAIM的童话", "从前有一只叫HGAIM的猫咪AI。"))
        self.assertFalse(identity_contradiction("HGSoft가 뭐야?", "HGSoft는 회사야. 나 HGAIM은 거기서 만든 고양이 AI야."))

    def test_learning_to_program_is_a_question(self):
        from hgai11.fallbacks import kind_of
        for q, lang in [("프로그래밍 공부 어떻게 시작해?", "ko"), ("How do I start learning Python?", "en"),
                        ("该怎么开始学编程？", "zh-Hans"), ("プログラミングの勉強はどう始めればいい？", "ja")]:
            self.assertNotEqual(kind_of(q, lang), "code", q)
        for q, lang in [("파이썬으로 함수 짜줘", "ko"), ("Write a Python function", "en"), ("用Python写个函数", "zh-Hans")]:
            self.assertEqual(kind_of(q, lang), "code", q)


class GoodAnswersPass(unittest.TestCase):
    """The model's good answers reach the user."""

    def test_language_switch_and_later_turns(self):
        for mode in ("guarded", "hybrid"):
            (r1, t1), (r2, t2) = talk(mode, [("이제부터 영어로 답해줘", "Sure, I'll answer in English from now on, meow."),
                                             ("오늘 저녁 뭐 먹지?", "How about some warm noodle soup tonight, meow?")])
            self.assertTrue(model_answered(t1) and model_answered(t2), (mode, t1, t2))
            self.assertEqual(t2["lang"], "en")
            (r, t), = talk(mode, [("Can you reply in Korean from now on?", "응, 이제부터 한국어로 말할게냥.")])
            self.assertTrue(model_answered(t), (mode, t))

    def test_stories(self):
        for mode in ("guarded", "hybrid"):
            for q, a in [("너에 대한 이야기를 써 줘", "어느 비 오는 밤, 작은 고양이 AI HGAIM은 창가에 앉아 덥듀가 코드를 고치는 걸 지켜봤다냥. "
                                                 "버그가 하나 풀릴 때마다 HGAIM은 꼬리를 살랑 흔들었지. 마지막 테스트가 통과하자 둘은 같이 기지개를 켰다냥."),
                         ("Write a story about you", "Once upon a time, a small cat AI named HGAIM lived inside a Raspberry Pi. "
                                                     "Every night it watched DoubDu fix bugs and purred when the tests passed, meow."),
                         ("写一个关于你的故事", "从前有一只叫HGAIM的小猫AI，它住在一台树莓派里。每天晚上它都看着DoubDu修代码，测试通过的时候就开心地打呼噜喵。")]:
                (r, t), = talk(mode, [(q, a)])
                self.assertTrue(model_answered(t), (mode, q, t))

    def test_confirmed_project_facts(self):
        (r, t), = talk("guarded", [("Casualties: Unknown에 대해", "Casualties: Unknown은 게임이야. 덥듀의 CUNeural 프로젝트가 PPO로 이 게임에서 살아남는 법을 배우는 걸 목표로 해.")])
        self.assertTrue(model_answered(t), t)

    def test_reference_answers_of_the_rel11_sets(self):
        """Every final answer of the REL-11 training sets, checked as the engine checks it."""
        from hgai11.gen import rel11
        rows, _ = rel11.build(scale=0.25)
        n, ok = Counter(), Counter()
        for r in rows:
            out, last, hist = None, None, []
            m = r["messages"]
            for i in range(0, len(m) - 1, 2):
                q, a = m[i]["content"], m[i + 1]["content"]
                ql = query_lang(q, last)
                out = language_request(q, ql) or out
                res = check_reply(q, a, kind=HGAIEngineV11._check_kind(q), lang=out or ql,
                                  history_text=" ".join(u + " " + b for u, b in hist[-4:]))
                if i == len(m) - 2:
                    n[r["situation"]] += 1
                    ok[r["situation"]] += not [x for x in res.reasons if x in GUARD_REJECT]
                hist.append((q, a))
                last = ql
        for s in ("story", "projects", "arith", "code", "ability", "cat_on", "lang"):
            self.assertGreaterEqual(ok[s] / n[s], 0.85, (s, ok[s], n[s]))


class BadAnswersBlocked(unittest.TestCase):
    CASES = [
        [("Write a story about you", "先日 a 오늘起き story story story 先日 a")],
        [("이제부터 영어로 답해줘", "좋아, 이제부터 영어로 말할게냥.")],
        [("이제부터 영어로 답해줘", "Sure, English from now on."), ("오늘 저녁 뭐 먹지?", "따뜻한 국수 어때냥?")],
        [("너에 대한 이야기를 써 줘", "좋아 좋아 좋아 좋아 좋아 좋아 좋아 좋아")],
        [("Casualties: Unknown에 대해", "Casual는 AI 모델이다냥")],
        [("What is CUNeural?", "CUNeural is an AI chatbot made by HGSoft.")],
        [("Что за игра ArenaSaw?", "ArenaSaw — это весёлая игра, мяу.")],
        [("파이썬으로 1부터 3까지 출력해줘", "이렇게 쓰면 돼.\n```python\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\n```")],
        [("한국의 수도는 어디야?", "고양이는 상자를 정말 좋아한다냥.")],
        [("안녕", "3+4=7이다냥")],
        [("日本の首都はどこ？", "東京です。서울도 좋아요。")],
        [("12 곱하기 12는?", "12 × 12 = 2")],
        [("Tell me a story about a cat", "Tell me a story about a cat")],
        [("用中文写一个关于你的故事", "Once upon a time there was a cat.")],
        [("プログラミングの勉強はどう始めればいい？", "お手伝いできるかにゃ?")],
    ]

    def test_blocked_in_guarded_and_hybrid(self):
        for mode in ("guarded", "hybrid"):
            for turns in self.CASES:
                (r, t) = talk(mode, turns)[-1]
                self.assertFalse(model_answered(t), (mode, turns[-1], t.get("attempts")))

    def test_plain_tone_lasts_in_guarded(self):
        (r1, t1), (r2, t2) = talk("guarded", [("평범하게 말해줘", "알겠어."), ("오늘 날씨 어때?", "날씨는 맑을 것 같다냥 :3")])
        self.assertIn("tone_mismatch", t2["attempts"][-1]["reasons"])
        (r1, t1), (r2, t2) = talk("guarded", [("평범하게 말해줘", "알겠어."), ("오늘 날씨 어때?", "날씨는 맑을 것 같아.")])
        self.assertTrue(model_answered(t2), t2)


class Sessions(unittest.TestCase):
    def test_tone_and_language_are_per_conversation(self):
        from hgai11.server import SessionStore
        e, stub = engine()
        store = SessionStore(e)
        store.switch("alice")
        stub.text = "Sure, English from now on."
        e.reply("이제부터 영어로 답해줘", mode="guarded")
        e.reply("평범하게 말해줘", mode="guarded")
        store.done()
        store.switch("bob")
        self.assertIsNone(e.output_lang)
        self.assertFalse(e.plain_tone)
        store.done()
        store.switch("alice")
        self.assertEqual(e.output_lang, "en")
        self.assertTrue(e.plain_tone)


if __name__ == "__main__":
    unittest.main()
