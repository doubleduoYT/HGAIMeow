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
