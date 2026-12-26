"""U+FFFD: byte-fallback tokens may only form valid UTF-8; the checker rejects U+FFFD."""
import unittest

import numpy as np

from hgai11.checks import GUARD_REJECT, check_reply
from hgai11.npmodel import Utf8Mask

BYTES = {100 + b: b for b in range(256)}


class Utf8AndIdentity(unittest.TestCase):
    @staticmethod
    def _allowed(m, vocab=400):
        z = np.zeros(vocab)
        m.apply(z)
        return {i for i in range(vocab) if np.isfinite(z[i])}

    def test_no_stray_continuation_or_bad_lead(self):
        m = Utf8Mask(BYTES, 400)
        a = self._allowed(m)
        assert 100 + 0x41 in a and 100 + 0xE2 in a and 5 in a          # ascii byte, lead byte, normal token
        assert 100 + 0x80 not in a and 100 + 0xC0 not in a and 100 + 0xFF not in a

    def test_lead_requires_exact_continuations(self):
        m = Utf8Mask(BYTES, 400)
        m.push(100 + 0xF0)                                              # 4-byte lead: next 0x90..0xBF only
        a = self._allowed(m)
        assert a == {100 + b for b in range(0x90, 0xC0)}
        m.push(100 + 0x9F)
        m.push(100 + 0x98)
        assert m.open == 3 and m.need == 1
        m.push(100 + 0xBA)                                              # 😺 complete
        assert m.need == 0 and m.open == 0
        assert 5 in self._allowed(m)
        assert bytes([0xF0, 0x9F, 0x98, 0xBA]).decode() == "😺"

    def test_checker_rejects_replacement_char(self):
        r = check_reply("🐱", "\ufffd귄 meow", kind="free", lang="en")
        assert "replacement_char" in r.reasons and "replacement_char" in GUARD_REJECT

    def test_tokenizer_byte_map(self):
        import glob
        from hgai11.tokenizer import Tokenizer
        models = glob.glob("data/**/*.model", recursive=True) + glob.glob("*.model")
        if not models:
            self.skipTest("no sentencepiece model in the checkout")
        bt = Tokenizer(models[0]).byte_tokens()
        assert len(bt) in (0, 256) and (not bt or sorted(bt.values()) == list(range(256)))

    def test_identity_answer_is_not_off_topic_and_unprompted_intro_is_flagged(self):
        ok = check_reply("너를 누가 만들었어?", "나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야.", kind="free", lang="ko")
        assert not set(ok.reasons) & GUARD_REJECT
        bad = check_reply("고마워", "나는 HGAIM이 만든 고양이 AI야.", kind="free", lang="ko")
        assert "unprompted_identity" in bad.reasons and "unprompted_identity" in GUARD_REJECT
        proj = check_reply("UniBlocks가 뭐야?", "UniBlocks는 HGSoft 프로젝트인데 자세한 자료는 없어냥.", kind="free", lang="ko")
        assert "unprompted_identity" not in proj.reasons


if __name__ == "__main__":
    unittest.main()
