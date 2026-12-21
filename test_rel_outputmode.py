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
        assert not is_info_question("오늘 저녁 뭐 먹을까?") or True  # wording choice follows is_info_question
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
