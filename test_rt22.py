"""RT2.2 context budget: the 512-token window shared by prompt and reply, the user's turns kept when a reply
is kept out of the context, the prefill-time cap, the compact system prompts, and Raw without rule answers.
Parts need the 32K tokenizer (HGAI_TOKENIZER) or the real checkpoint (HGAI_REAL_NPZ)."""
import json
import os
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NPZ = os.environ.get("HGAI_REAL_NPZ")
TOK = os.environ.get("HGAI_TOKENIZER")


class TrainingFormatUnchanged(unittest.TestCase):
    """Serving options never change how training rows are serialized."""

    @unittest.skipUnless(TOK, "HGAI_TOKENIZER not set")
    def test_trim_off_is_the_old_encoding(self):
        from hgai11.chat_format import encode_dialogue
        from hgai11.tokenizer import Tokenizer
        tok = Tokenizer(TOK)
        msgs = []
        for i in range(6):
            msgs += [{"role": "user", "content": f"질문 {i}: 고양이 이름은 모카{i}야. " * 3},
                     {"role": "assistant", "content": f"답 {i}: 기억했다냥! " * 8}]
        msgs.append({"role": "user", "content": "아까 이름 뭐였지?"})
        for block in (None, 512, 192, 96):
            a = encode_dialogue(tok, msgs, None, block_size=block, add_generation_prompt=True)
            b = encode_dialogue(tok, msgs, None, block_size=block, add_generation_prompt=True, trim_replies=0)
            self.assertEqual(a, b)
        # trimming keeps more user turns inside the same window
        plain = tok.decode(encode_dialogue(tok, msgs, None, block_size=192, add_generation_prompt=True)[0])
        trim = tok.decode(encode_dialogue(tok, msgs, None, block_size=192, add_generation_prompt=True, trim_replies=8)[0])
        self.assertGreater(trim.count("모카"), plain.count("모카"))
        self.assertTrue(trim.rstrip().endswith("아까 이름 뭐였지?") or "아까 이름 뭐였지?" in trim)

    @unittest.skipUnless(TOK, "HGAI_TOKENIZER not set")
    def test_compact_system_prompts(self):
        from hgai11.langs import SYSTEM_COMPACT, SYSTEM_ML
        from hgai11.tokenizer import Tokenizer
        tok = Tokenizer(TOK)
        self.assertEqual(set(SYSTEM_COMPACT), set(SYSTEM_ML))
        for lang, text in SYSTEM_COMPACT.items():
            n, full = len(tok.encode(text)), len(tok.encode(SYSTEM_ML[lang]))
            self.assertLessEqual(n, 60, lang)
            self.assertLess(n, 0.6 * full, lang)
            self.assertIn("HGAIM", text)
            self.assertIn("HGSoft", text)
            self.assertIn("DoubDu", text)


@unittest.skipUnless(NPZ and Path(NPZ).exists(), "HGAI_REAL_NPZ not set")
class Budget(unittest.TestCase):
    TURNS = ["우리 집 고양이 이름은 모카야. 세 살이고 참치를 좋아해.",
             "오늘 날씨가 정말 좋아서 산책 다녀왔어. 너는 산책 좋아해?",
             "내 친구는 부산에 살아. 다음 달에 놀러 갈 거야.",
             "방금 말한 우리 고양이 이름 기억나?"]

    def engine(self, **kw):
        from hgai11.engine import HGAIEngineV11
        return HGAIEngineV11(NPZ, int8=True, neural="on", backend="numpy", threads=1, seed=0, max_seconds=60,
                             max_new_tokens=256, **kw)

    def test_old_rule_capped_the_prompt_at_256(self):
        e = self.engine(max_prompt_tokens=320)
        self.assertEqual(e._prompt_limit(256), 256)          # 512 - max_new_tokens
        e = self.engine(max_prompt_tokens=320, min_reply_tokens=128)
        self.assertEqual(e._prompt_limit(256), 320)
        e = self.engine(max_prompt_tokens=448, min_reply_tokens=128)
        self.assertEqual(e._prompt_limit(256), 384)          # the reply reserve is kept

    def test_prompt_plus_reply_fit_the_window(self):
        e = self.engine(max_prompt_tokens=320, min_reply_tokens=128, keep_user_turns=True)
        for t in self.TURNS:
            e.reply(t, mode="raw")
            b = e.last_budget
            self.assertLessEqual(b["prompt_tokens"], 320)
            self.assertGreaterEqual(b["reply_tokens"], 128)
            self.assertLessEqual(b["prompt_tokens"] + b["reply_tokens"], 511)

    def test_user_turn_stays_when_its_reply_is_excluded(self):
        e = self.engine(max_prompt_tokens=320, min_reply_tokens=128, keep_user_turns=True)
        e.history = [(self.TURNS[0], "냐아~ 냥냥 (꼬물꼬물)"), (self.TURNS[1], "좋아! 산책 좋아한다냥.")]
        e.context_excluded = ["냐아~ 냥냥 (꼬물꼬물)"]
        msgs = e._prompt_messages(self.TURNS[3])
        text = json.dumps(msgs, ensure_ascii=False)
        self.assertIn("모카", text)
        self.assertNotIn("꼬물꼬물", text)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user"])
        e.keep_user_turns = False
        self.assertNotIn("모카", json.dumps(e._prompt_messages(self.TURNS[3]), ensure_ascii=False))

    def test_prefill_cap_shortens_on_a_slow_device(self):
        e = self.engine(max_prompt_tokens=320, min_reply_tokens=128, prefill_seconds=1.0, keep_user_turns=True)
        e.history = [(t * 3, "응, 그렇구나냥. " * 10) for t in self.TURNS[:3]]
        e.speed["prefill_s_per_uncached_tok"] = 0.05        # 20 tokens/s: 1 s allows about 20 uncached tokens
        e.backend.model.clear_prefix_cache()
        toks = e._prompt(self.TURNS[3], [], 256, None)
        self.assertTrue(e.last_budget["shortened_for_speed"])
        self.assertLess(len(toks), 320)
        self.assertIn("기억나", e.tok.decode(toks))          # the question itself is kept
        e.speed["prefill_s_per_uncached_tok"] = 1e-5        # fast device: no shortening
        toks = e._prompt(self.TURNS[3], [], 256, None)
        self.assertFalse(e.last_budget["shortened_for_speed"])

    def test_raw_has_no_rule_answers(self):
        e = self.engine(max_prompt_tokens=320, min_reply_tokens=128, keep_user_turns=True)
        for q in ("8개씩 7줄이면 모두 몇 개야?", "12*12는?", "6かける7は？"):
            tr = {}
            e.reply(q, mode="raw", trace=tr)
            self.assertEqual(tr.get("route"), "raw-neural", q)
            self.assertFalse(tr.get("tool_calls"), q)


if __name__ == "__main__":
    unittest.main()
