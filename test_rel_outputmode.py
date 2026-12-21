"""Exact-output / plain-tone requests (Hybrid only) and Guarded abstention wording."""
import unittest
from hgai11.outputmode import decat, exact_kind, number_only, plain_request


class OutputMode(unittest.TestCase):
    def test_exact_kinds(self):
        assert exact_kind("숫자로만 답해: 12 더하기 30") == "number"
        assert exact_kind("JSON만 출력해: {}") == "json"
        assert exact_kind("Translate to English: 고양이") == "translate"
        assert exact_kind("Only the number please: 3+4") == "number"
        assert exact_kind("고양이는 왜 귀여워?") is None

    def test_plain_request_on_off(self):
        assert plain_request("앞으로는 고양이 말투 말고 평범하게 말해줘") is True
        assert plain_request("Please answer in a plain tone") is True
        assert plain_request("다시 냥체로 말해줘") is False
        assert plain_request("고양이 좋아해?") is None

    def test_decat_keeps_content(self):
        assert decat("계산하면 42다냥 :3", "ko") == "계산하면 42다"
        assert decat("냥? 한 글자만으론 어렵다냥 조금 더 말해줘라냥 :3", "ko") == "한 글자만으론 어렵다 조금 더 말해줘라"
        assert decat("Hello, meow! What shall we talk about today? UwU", "en") == "Hello! What shall we talk about today?"
        assert "喵" not in decat("抱歉喵，这个问题现在还答不好喵。", "zh-Hans")
        assert number_only("계산하면 42다냥 :3") == "42"

    def test_guarded_abstain_wording(self):
        from hgai11.checks import is_info_question
        from hgai11.langs import GUARD_FAILED, UNKNOWN
        assert set(GUARD_FAILED) == set(UNKNOWN)
        assert not is_info_question("오늘 저녁 뭐 먹을까?")
        assert is_info_question("UniBlocks가 뭐야?")


if __name__ == "__main__":
    unittest.main()


class ExactRequestsAllLanguages(unittest.TestCase):
    """General "only X", translation and code-writing requests in 8 languages (REL-4 finding:
    the engine's own fallback text kept its cat style on them)."""
    POS = ['How do you say "happy birthday" in Portuguese?', "Can you put this into Russian? sorry",
           "请把这句话翻成日语：我饿了", "「晚安」用日語怎麼說？", "러시아어로 '생일 축하해'는 어떻게 말해?",
           "Pode traduzir isto para o russo? boa noite", "Como se diz «boa noite» em espanhol?",
           "Как сказать «спокойной ночи» по-японски?", "「誕生日おめでとう」はスペイン語で何と言いますか？",
           "Write Python code that makes a list", "Напиши код на Python, который печатает 1",
           "Devuelve 7 y nada más.", "Mostre 8 e mais nada.", "5とだけ答えて。", "Responde solo con el número"]
    NEG = ["How are you?", "I live in Korea and speak English", "영어 공부 어떻게 해?", "Python이 뭐야?",
           "I like Spanish food", "日本語を勉強しています", "我喜欢中文", "Я учу испанский", "¿Hablas español?",
           "고양이만 좋아해", "나만 그래?", "I only want to talk", "고양이 말로 뭐라고 해?", "in English please"]

    def test_detection(self):
        from hgai11.outputmode import exact_kind
        self.assertEqual([q for q in self.POS if not exact_kind(q)], [])
        self.assertEqual([q for q in self.NEG if exact_kind(q)], [])

    def test_guarded_abstention_is_plain_on_exact_requests(self):
        from hgai11.engine import HGAIEngineV11
        from hgai11.persona import profile
        src = __import__("inspect").getsource(HGAIEngineV11._reply_guarded)
        self.assertIn("exact_kind(q) or self.plain_tone", src)
        from hgai11.langs import GUARD_FAILED
        from hgai11.outputmode import decat
        for lang, text in GUARD_FAILED.items():
            self.assertFalse(profile(decat(text, lang), lang)["markers"], (lang, decat(text, lang)))


class Rt2GuardFixes(unittest.TestCase):
    """RT2: failures found by the paired runtime A/B on the deployed 100K C weights."""


    def test_structural_identity_questions(self):
        from hgai11.identity import intent
        made = {"ko": "너를 만든 회사가 어디야?", "en": "Which team built you?", "ja": "誰があなたを開発したんですか？",
                "zh-Hans": "你是哪家公司开发的？", "zh-Hant": "你是誰開發的？", "ru": "Какая компания тебя разработала?",
                "es": "¿Quién te programó?", "pt": "Quem te programou?"}
        name = {"ko": "너의 이름이 뭐야?", "en": "What is your name again?", "ja": "あなたの名前を教えて", "ru": "Как твоё имя?",
                "es": "Dime tu nombre, por favor.", "pt": "Qual é o teu nome?"}
        for lang, q in made.items():
            self.assertEqual(intent(q, lang), "who_made_you", (lang, q))
        for lang, q in name.items():
            self.assertEqual(intent(q, lang), "who_are_you", (lang, q))

    def test_no_identity_intent_for_ordinary_requests(self):
        from hgai11.identity import intent
        for lang, q in [("ko", "너 오늘 뭐 만들었어?"), ("ko", "너 개발 공부해?"), ("ko", "네가 만든 노래 들려줘"),
                        ("en", "Can you make me a sandwich?"), ("en", "Who made the Eiffel Tower?"), ("en", "Are you from the future, haha?"),
                        ("ja", "このアプリはどこの会社が作ったの？"), ("ja", "あなたは何を作るのが好き？"), ("zh-Hans", "你能做饭吗？"),
                        ("zh-Hans", "你做了什么梦？"), ("zh-Hant", "你在公司上班嗎？"), ("ru", "Какая компания сделала iPhone?"),
                        ("es", "Te creo, gracias."), ("es", "¿Qué empresa creó el iPhone?"), ("pt", "Qual empresa criou o iPhone?")]:
            self.assertIsNone(intent(q, lang), (lang, q))

    def test_two_spellings_of_one_name_are_not_a_stutter(self):
        from hgai11.checks import check_reply
        ok = check_reply("너를 개발한 사람은 누구야?", "나를 만든 사람은 덥듀(DoubDu, Doubleduo)다냥. HGSoft에서 개발됐어냥.",
                         kind="free", lang="ko").reasons
        self.assertNotIn("stutter", ok)
        self.assertIn("stutter", check_reply("Who made you?", "DoubDu DoubDu made me.", kind="free", lang="en").reasons)

    def test_questions_to_the_assistant_never_claim_missing_data(self):
        from hgai11.runtime_info import runtime_info_question
        for lang, q in [("ko", "너는 어디에 살아?"), ("en", "What is your favourite colour?"), ("zh-Hans", "你几岁了？"),
                        ("ru", "Сколько тебе лет?"), ("es", "¿Dónde vives tú?"), ("pt", "Quantos anos você tem?")]:
            self.assertFalse(runtime_info_question(q, lang), (lang, q))
        self.assertTrue(runtime_info_question("What is the capital of Peru?", "en"))
    def test_identity_questions_in_any_language_are_not_unprompted(self):
        from hgai11.checks import unprompted_identity_reasons as u
        intro = "나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야."
        for q in ("너는 어떤 AI야?", "是誰創造了你？", "你到底是誰？", "あなたを作ったのは誰？", "Кто ты?", "¿Quién eres?"):
            self.assertEqual(u(q, intro), [], q)
        for q in ("고마워", "JavaScript!", "오늘 날씨 어때?"):
            self.assertEqual(u(q, intro), ["unprompted_identity"], q)

    def test_failed_self_question_never_claims_missing_data(self):
        from hgai11.runtime_info import runtime_info_question
        self.assertFalse(runtime_info_question("是誰創造了你？", "zh-Hant"))
        self.assertFalse(runtime_info_question("あなたを作ったのは誰？", "ja"))
        self.assertTrue(runtime_info_question("кельвонт — это что?", "ru"))

    def test_misspelled_self_names(self):
        from hgai11.checks import context_reasons as c
        self.assertIn("identity_misattribution", c("누가 만들었어?", "DoubDi(덥듀)가 만든 DoubDb야.", [], saw_history=False))
        self.assertIn("identity_misattribution", c("누가 만들었어?", "HGAIN이야.", [], saw_history=False))
        for ok in ("나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.", "Doubleduo made me", "HGAI 서비스에서 돌아가"):
            self.assertNotIn("identity_misattribution", c("누가 만들었어?", ok, [], saw_history=False), ok)

    def test_foreign_script_inside_korean(self):
        from hgai11.checks import language_reasons as L
        self.assertEqual(L("HGAIM是DoubDu( HGSoft의 덥듀)에서 만든 고양이 AI다냥", "HGAIM 최고야", "ko"), ["mixed_script"])
        self.assertEqual(L("ねこ(猫)라고 해냥.", "일본어로 고양이는?", "ko"), [])
        self.assertEqual(L("漢字는 한자라고 읽어.", "漢字 읽는 법 알려줘", "ko"), [])
        self.assertEqual(L("천만에냥!", "고마워", "ko"), [])
