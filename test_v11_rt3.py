"""RT3 runtime: chunked, cancellable prefill; prefix KV cache; finish reasons; bounded
continuation; quality checks; JSONL streaming (Hybrid validated, Raw tokens);
client-disconnect cancellation; Discord-safe message splitting.

Timings are from the machine running the tests (x86 CI), not a Raspberry Pi."""
from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

import test_v11_pi as pi  # sets HGAI_KERNEL_DIR and builds the kernel
from hgai11.npmodel import NumpyLM

TMP = Path(tempfile.mkdtemp(prefix="hgai-rt3-"))
NPZ = pi.tiny_npz(TMP / "tiny.npz", block=128)


class ByteTok:
    """Each token is one UTF-8 byte: a Korean character takes three tokens, so a
    prefix can end inside a character (as SentencePiece byte-fallback does)."""
    end = eos = pad = 0
    special = {}
    vocab_size = 300

    def encode(self, s):
        return list(s.encode())

    def decode(self, ids):
        return bytes(i for i in ids if 0 < i < 256).decode("utf-8", errors="replace")


class Generation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = NumpyLM(NPZ, weights="int8", threads=1, kernel="auto")
        cls.p = list(np.random.default_rng(3).integers(5, 290, 90))

    def test_chunked_prefill_matches_single_pass(self):
        m = self.m
        m.clear_prefix_cache()
        a = m.generate(self.p, {1}, 12, temperature=0, prefill_chunk=1000, use_prefix_cache=False)
        for chunk in (1, 7, 16):
            self.assertEqual(m.generate(self.p, {1}, 12, temperature=0, prefill_chunk=chunk, use_prefix_cache=False), a)

    def test_prefix_cache_reuses_prompt_and_matches(self):
        m = self.m
        m.clear_prefix_cache()
        m.generate(self.p, {1}, 4, temperature=0)
        longer = self.p + [7, 8, 9]
        a = m.generate(longer, {1}, 10, temperature=0)
        self.assertGreaterEqual(m.last_perf["cached_tokens"], len(self.p) - 1)
        b = m.generate(longer, {1}, 10, temperature=0, use_prefix_cache=False)
        self.assertEqual(a, b)
        self.assertLessEqual(sum(len(e[0]) for e in m.prefix_cache), max(m.prefix_cache_tokens, 128))

    def test_deadline_in_prefill_and_cancel(self):
        m = self.m
        out = m.generate(self.p, {1}, 20, deadline=time.monotonic() - 1, use_prefix_cache=False)
        self.assertEqual(out, [])
        self.assertEqual(m.last_perf["finish_reason"], "deadline")
        n = {"calls": 0}

        def cancel():
            n["calls"] += 1
            return n["calls"] > 2  # cancelled during prefill (chunk 16 of 90 tokens)
        self.assertEqual(m.generate(self.p, {1}, 20, cancel=cancel, use_prefix_cache=False), [])
        self.assertEqual(m.last_perf["finish_reason"], "cancelled")
        got = []
        m.generate(self.p, {1}, 20, temperature=0, on_token=lambda t: got.append(t) or len(got) < 3,
                   use_prefix_cache=False)
        self.assertEqual(len(got), 3)
        self.assertEqual(m.last_perf["finish_reason"], "cancelled")

    def test_length_and_ngram_blocking(self):
        m = self.m
        out = m.generate(self.p, set(), 30, temperature=0, no_repeat_ngram=3, use_prefix_cache=False)
        grams = [tuple(out[i:i + 3]) for i in range(len(out) - 2)]
        self.assertEqual(len(grams), len(set(grams)))
        self.assertIn(m.last_perf["finish_reason"], ("length", "repetition"))
        m.generate(self.p, set(), 5, temperature=0, use_prefix_cache=False)
        self.assertEqual(m.last_perf["finish_reason"], "length")

    def test_prefill_calibration_reported(self):
        if self.m.kernel is None:
            self.skipTest("no native kernel on this machine")
        cal = self.m.prefill_calibration
        self.assertIn(cal["chosen"], ("blas", "native"))
        x = np.random.default_rng(0).standard_normal((20, 48)).astype(np.float32)
        lin = self.m.layers[0]["attn.qkv"]
        old = self.m.prefill_kernel
        try:
            self.m.prefill_kernel = "blas"
            a = lin(x)
            self.m.prefill_kernel = "native"
            b = lin(x)
        finally:
            self.m.prefill_kernel = old
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3)


class Streaming(unittest.TestCase):
    def test_stream_decoder_utf8_safe(self):
        from hgai11.streaming import StreamDecoder
        text = "안녕하세요 cats 🐱 다냥."
        dec = StreamDecoder(ByteTok())
        parts = [dec.push(b) for b in text.encode()]
        self.assertEqual("".join(parts), text)
        self.assertFalse(any("�" in p for p in parts))

    def test_split_sentences_roundtrip(self):
        from hgai11.streaming import split_sentences
        for t in ("Hello there! How are you? Fine.", "고양이는 귀엽다냥. 그리고 잔다냥", "一つ。二つ！三つ", ""):
            self.assertEqual("".join(split_sentences(t)), t)
        self.assertEqual(len(split_sentences("A b. C d! E f?")), 3)

    def test_split_message_discord(self):
        from hgai11.streaming import split_message
        words = ("고양이는 낮잠을 좋아한다냥. " * 300) + "끝."
        parts = split_message(words, 2000)
        self.assertTrue(all(len(p) <= 2000 for p in parts))
        self.assertEqual("".join(parts).replace(" ", ""), words.replace(" ", ""))
        self.assertTrue(all(p.rstrip().endswith((".", "냥")) for p in parts[:-1]))
        code = "intro\n```python\n" + "\n".join(f"x{i} = {i}" for i in range(600)) + "\n```\nbye"
        parts = split_message(code, 500)
        self.assertTrue(all(len(p) <= 500 for p in parts))
        self.assertTrue(all(p.count("```") % 2 == 0 for p in parts))
        self.assertEqual(split_message("short"), ["short"])
        self.assertEqual(split_message(""), [""])


class Checks(unittest.TestCase):
    def test_new_reasons(self):
        from hgai11.checks import check_reply
        self.assertIn("irrelevant_arithmetic", check_reply("안녕 뭐해?", "3+4=7이다냥.").reasons)
        self.assertNotIn("irrelevant_arithmetic", check_reply("3 더하기 4는?", "3+4=7이다냥.").reasons)
        self.assertIn("prompt_copy", check_reply("What do cats eat?", "What do cats eat?").reasons)
        self.assertIn("incomplete_sentence",
                      check_reply("Tell me about cats", "Cats are small animals that", finish_reason="length").reasons)
        self.assertNotIn("incomplete_sentence",
                         check_reply("Tell me about cats", "Cats are small animals.", finish_reason="length").reasons)
        self.assertIn("empty", check_reply("hi there", "  ").reasons)
        self.assertIn("repeated_word", check_reply("该怎么开始学编程？", "答案: 1. 答案:答案:答案是研究的,它可以通过学编程和学习的,"
                                                   "例如: 2. 答案是研究和学习的。 3. 答案包括:答案、答案、答案等方面喵。").reasons)
        self.assertIn("repeated_word", check_reply("猫はなぜよく寝るの？", "猫は猫の猫を話するにゃ").reasons)
        self.assertIn("repeated_word", check_reply("猫はなぜよく寝るの？", "猫は猫の猫を話して、猫に話すように話すにゃ").reasons)
        for ok in ("猫はたくさん寝て、エネルギーを節約するにゃ。", "猫每天睡十二到十六个小时，用来保存体力喵。",
                   "고양이는 하루에 열두 시간 넘게 잔다냥. 사냥할 힘을 아끼는 거다냥.",
                   "HGAI는 HGSoft의 AI 서비스 이름이다냥. 나 HGAIM은 그 서비스의 고양이 AI고, 이름은 HGAI Meow에서 왔어냥."):
            self.assertNotIn("repeated_word", check_reply("q", ok).reasons, ok)
        self.assertIn("repeated_word", check_reply("q", "the cat the cat cat sat").reasons)


class FakeStreamBackend:
    """Deterministic backend: yields the bytes of `text` one token at a time and
    honours on_token / cancel / deadline like the numpy runtime."""
    name = "fake"
    weights = "fake"
    kernel = None
    block_size = 512

    def __init__(self, text, per_token=0.0):
        self.text, self.per_token = text, per_token
        self.last_perf = None
        self.calls = []

    def generate(self, prompt, stop, max_new_tokens, temperature, seed, deadline=None, on_token=None, cancel=None,
                 min_new_tokens=1):
        self.calls.append(max_new_tokens)
        ids = list(self.text.encode())
        start = len(prompt) - 40 if len(prompt) > 40 else 0  # continuation: prompt holds earlier output
        ids = ids[start:]
        out, finish = [], "stop"
        for t in ids:
            if cancel is not None and cancel():
                finish = "cancelled"
                break
            if deadline is not None and time.monotonic() > deadline:
                finish = "deadline"
                break
            if len(out) >= max_new_tokens:
                finish = "length"
                break
            if self.per_token:
                time.sleep(self.per_token)  # stands in for model compute in this fake backend
            out.append(t)
            if on_token is not None and on_token(t) is False:
                finish = "cancelled"
                break
        self.last_perf = {"prompt_tokens": len(prompt), "prefill_s": 0.0, "new_tokens": len(out), "decode_s": 0.01,
                          "finish_reason": finish}
        return out, -0.3

    def num_params(self):
        return 0


def stream_engine(text, per_token=0.0, **kw):
    e = pi.engine_with(FakeStreamBackend(text, per_token), **kw)
    e.tok = ByteTok()
    e.stop = {0}
    return e


class EngineModes(unittest.TestCase):
    def test_raw_streams_tokens_and_reports_checks(self):
        e = stream_engine("고양이는 하루에 열두 시간 넘게 잔다냥.")
        deltas, tr = [], {}
        r = e.reply("고양이는 얼마나 자?", mode="raw", trace=tr, on_delta=deltas.append)
        self.assertEqual("".join(deltas), r)
        self.assertGreater(len(deltas), 5)
        self.assertEqual(tr["route"], "raw-neural")
        self.assertEqual(tr["source"], "neural")
        self.assertEqual(tr["finish_reason"], "stop")
        self.assertIn("checks", tr)

    def test_hybrid_only_emits_validated_text(self):
        e = stream_engine("3+4=7이다냥.")  # an irrelevant equation: must not reach the client
        deltas, tr = [], {}
        r = e.reply("오늘 저녁에 뭐 하면 좋을까?", trace=tr, on_delta=deltas.append)
        self.assertEqual("".join(deltas), r)
        self.assertNotIn("3+4", r)
        self.assertNotEqual(tr["source"], "neural")
        self.assertEqual(tr["finish_reason"], "stop")
        self.assertEqual(tr.get("fallback_reason"), "validation_failed")

    def test_bounded_continuation_finishes_sentence(self):
        text = "Cats sleep a lot because they hunt at dawn and dusk. They save energy."
        e = stream_engine(text, max_new_tokens=40, continue_tokens=48)
        e.backend.block_size = 512
        tr = {}
        g, _ = e._generate("why do cats sleep", [], 0.7, 40, toks=list(range(40)))
        self.assertEqual(e.backend.calls, [40, 48])  # one bounded continuation
        self.assertTrue(g.endswith("."), g)
        self.assertNotIn("finish_reason", tr)

    def test_token_budget_respects_context(self):
        e = stream_engine("ok.")
        e.backend.block_size = 128
        self.assertEqual(e._budget(256, 100), 27)
        self.assertEqual(e._budget(10, 100), 10)


class SeqStreamBackend(FakeStreamBackend):
    """Each generate() call returns the next text: a first attempt and its retry."""

    def __init__(self, texts):
        super().__init__(texts[0])
        self.texts = list(texts)

    def generate(self, prompt, stop, max_new_tokens, temperature, seed, **kw):
        self.text = self.texts[min(len(self.calls), len(self.texts) - 1)]
        self.temps = getattr(self, "temps", []) + [temperature]
        return super().generate(prompt, stop, max_new_tokens, temperature, seed, **kw)


def guarded_engine(texts, **kw):
    e = pi.engine_with(SeqStreamBackend(texts), **kw)
    e.tok = ByteTok()
    e.stop = {0}
    return e


class GuardedMode(unittest.TestCase):
    def test_valid_first_attempt_is_returned_unchanged(self):
        e = guarded_engine(["Cats sleep a lot because they hunt at dawn and dusk."])
        deltas, tr = [], {}
        r = e.reply("Why do cats sleep so much?", mode="guarded", trace=tr, on_delta=deltas.append)
        self.assertEqual(r, "Cats sleep a lot because they hunt at dawn and dusk.")
        self.assertEqual("".join(deltas), r)
        self.assertEqual(tr["route"], "neural-guarded")
        self.assertEqual(tr["source"], "neural")
        self.assertTrue(tr["validated"])
        self.assertEqual(len(tr["attempts"]), 1)
        self.assertFalse(tr["retried"])

    def test_one_retry_at_lower_temperature(self):
        e = guarded_engine(["3+4=7이다냥.", "고양이는 하루에 열두 시간 넘게 잔다냥."])
        tr = {}
        r = e.reply("고양이는 얼마나 자?", mode="guarded", trace=tr, temperature=0.8)
        self.assertEqual(r, "고양이는 하루에 열두 시간 넘게 잔다냥.")
        self.assertTrue(tr["retried"])
        self.assertEqual(e.backend.temps[0], 0.8)
        self.assertLessEqual(e.backend.temps[1], 0.3)
        self.assertTrue(tr["attempts"][0]["rejected"])

    def test_abstains_honestly_after_two_failures(self):
        # Daily chat: "no verified data" would be untrue; the honest reply is that no good
        # answer was produced (langs.GUARD_FAILED), and it never enters later prompts.
        from hgai11.langs import GUARD_FAILED, UNKNOWN
        e = guarded_engine(["3+4=7이다냥.", "5+5=10이다냥.", "고양이는 잔다냥."])
        tr = {}
        r = e.reply("오늘 저녁에 뭐 하면 좋을까?", mode="guarded", trace=tr)
        self.assertEqual(r, GUARD_FAILED["ko"])
        self.assertEqual(tr["abstain_kind"], "generation_failed")
        self.assertEqual(len(e.backend.calls), 2)  # never more than one retry
        self.assertEqual(tr["route"], "guarded-abstain")
        self.assertEqual(tr["source"], "abstain")
        self.assertEqual(tr["fallback_reason"], "validation_failed")
        self.assertFalse(tr["validated"])
        self.assertNotIn(r, [a for _, a in e.prompt_history()])
        # A factual question keeps the "not verified" wording.
        e = guarded_engine(["3+4=7이다냥.", "5+5=10이다냥."])
        tr = {}
        r = e.reply("UniBlocks는 언제 출시됐어?", mode="guarded", trace=tr)
        self.assertEqual(r, UNKNOWN["ko"])
        self.assertEqual(tr["abstain_kind"], "unverified")

    def test_no_rule_or_card_answers_for_the_model(self):
        # Hybrid would answer this with the calculator; Guarded uses only the model.
        e = guarded_engine(["12 + 30 = 42."])
        tr = {}
        r = e.reply("What is 12 + 30?", mode="guarded", trace=tr)
        self.assertEqual(r, "12 + 30 = 42.")
        self.assertEqual(tr["route"], "neural-guarded")

    def test_server_maps_guarded_and_reports_metadata(self):
        from hgai11.server import HGAIServer
        d = tempfile.mkdtemp()
        e = guarded_engine(["3+4=7이다냥.", "고양이는 하루에 열두 시간 넘게 잔다냥."])
        srv = HGAIServer(e, Path(d) / "s.sock", socket_mode=0o600, request_timeout=10.0, log=lambda *_: None)
        reply, extra = srv.handle_text("고양이는 얼마나 자?", mode="guarded-neural")
        self.assertEqual(extra["mode"], "guarded")
        self.assertTrue(extra["validated"])
        self.assertEqual(len(extra["attempts"]), 2)
        self.assertIn("rejected", extra["attempts"][0])
        reply, extra = srv.handle_text("고양이는 얼마나 자?", mode="unknown-mode")
        self.assertEqual(extra["mode"], "hybrid")  # unknown modes never become raw or guarded
        self.assertIn("guarded", e.info()["modes"])


class ServerStreaming(unittest.TestCase):
    def setUp(self):
        from hgai11.server import HGAIServer
        self.dir = tempfile.mkdtemp()
        self.sock = Path(self.dir) / "s.sock"
        self.eng = stream_engine("Cats like warm places. They nap in the sun.", per_token=0.002,
                                 max_seconds=30, fallback_reserve=0.2)
        self.srv = HGAIServer(self.eng, self.sock, socket_mode=0o600, request_timeout=10.0, log=lambda *_: None)
        self.ready = threading.Event()
        threading.Thread(target=self.srv.serve_forever, kwargs={"ready": self.ready}, daemon=True).start()
        self.ready.wait(10)

    def tearDown(self):
        self.srv.stop()
        time.sleep(0.6)

    def ask(self, obj, close_after=None):
        s = socket.socket(socket.AF_UNIX)
        s.settimeout(10)
        s.connect(str(self.sock))
        s.sendall((json.dumps(obj, ensure_ascii=False) + "\n").encode())
        buf, ev = b"", []
        while True:
            c = s.recv(65536)
            if not c:
                break
            buf += c
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                ev.append(json.loads(line))
                if close_after and len(ev) >= close_after:
                    s.close()
                    return ev
            if ev and ev[-1].get("done"):
                break
        s.close()
        return ev

    def test_raw_stream_protocol(self):
        ev = self.ask({"prompt": "Where do cats nap?", "mode": "raw", "stream": True, "request_id": "r-1",
                       "session_id": "s-1"})
        deltas, done = ev[:-1], ev[-1]
        self.assertTrue(done["done"])
        self.assertGreater(len(deltas), 3)
        self.assertTrue(all(d["done"] is False and d["source"] == "neural" and d["validated"] is False for d in deltas))
        self.assertEqual("".join(d["delta"] for d in deltas), done["reply"])
        self.assertTrue(all(e["request_id"] == "r-1" and e["session_id"] == "s-1" for e in ev))
        self.assertEqual(done["mode"], "raw")
        self.assertIn(done["finish_reason"], ("stop", "length"))

    def test_hybrid_stream_is_validated_and_complete(self):
        ev = self.ask({"prompt": "안녕!", "stream": True})
        self.assertTrue(ev[-1]["done"])
        self.assertEqual("".join(e["delta"] for e in ev[:-1]), ev[-1]["reply"])
        self.assertTrue(all(e["validated"] for e in ev[:-1]))
        self.assertEqual(ev[-1]["mode"], "hybrid")
        self.assertEqual(ev[-1]["finish_reason"], "stop")

    def test_non_stream_unchanged_and_long_input(self):
        from hgai11.server import request
        r = json.loads(request(self.sock, "가" * 65536 + "?", fmt="json", timeout=20))
        self.assertTrue(r["reply"].strip())
        self.assertEqual(r["finish_reason"], "stop")
        self.assertEqual(request(self.sock, "ping-not-json\n", fmt="line", timeout=10)[-1:], b"\n")

    def test_disconnect_cancels_generation(self):
        self.eng.backend.per_token = 0.05
        self.ask({"prompt": "Tell me a long story about cats", "mode": "raw", "stream": True}, close_after=2)
        for _ in range(60):
            if self.srv.stats.get("cancelled"):
                break
            time.sleep(0.1)
        self.assertEqual(self.srv.stats.get("cancelled"), 1)
        self.assertEqual(self.srv.stats["last"][-1]["finish_reason"], "cancelled")
        self.assertFalse(self.srv.lock.locked())


class Sessions(unittest.TestCase):
    """RT4: isolated conversations, stateless anonymous requests, reset, TTL, bounds."""

    def setUp(self):
        from hgai11.server import HGAIServer
        self.eng = stream_engine("ok.")
        self.srv = HGAIServer(self.eng, Path(tempfile.mkdtemp()) / "s.sock", request_timeout=0, log=lambda *_: None,
                              session_ttl=0.5, max_sessions=3)

    def say(self, text, session=None, control=None):
        return self.srv.handle_text(text, session, control)[0]

    def test_isolation_and_anonymous_is_stateless(self):
        self.say("내 이름은 나비야", "A")
        self.assertIn("나비", self.say("내 이름 기억해?", "A"))
        self.assertNotIn("나비", self.say("내 이름 기억해?", "B"))
        self.assertNotIn("나비", self.say("내 이름 기억해?"))            # no key: nobody's history
        self.say("내 이름은 고등어야")                                     # anonymous: not remembered
        self.assertNotIn("고등어", self.say("내 이름 기억해?"))
        self.assertNotIn("고등어", self.say("내 이름 기억해?", "A"))
        self.assertEqual(self.eng.history[-1][0], "내 이름 기억해?")
        self.assertLessEqual(len(self.srv.sessions.states["A"]["history"]), 8)

    def test_reset_new_chat_ttl_and_bound(self):
        self.say("내 이름은 나비야", "A")
        self.say("", "A", control="new_chat")
        self.assertNotIn("나비", self.say("내 이름 기억해?", "A"))
        self.say("내 이름은 나비야", "A")
        time.sleep(0.7)
        self.say("안녕", "B")                                             # A expired meanwhile
        self.assertNotIn("A", self.srv.sessions.states)
        self.assertGreaterEqual(self.srv.sessions.snapshot()["expired"], 1)
        for k in "CDEF":
            self.say("안녕", k)
        self.assertLessEqual(len(self.srv.sessions.states), 3)

    def test_shared_default_is_opt_in(self):
        from hgai11.server import HGAIServer
        srv = HGAIServer(stream_engine("ok."), Path(tempfile.mkdtemp()) / "s.sock", log=lambda *_: None,
                         shared_default_session=True)
        srv.handle_text("내 이름은 나비야")
        self.assertIn("나비", srv.handle_text("내 이름 기억해?")[0])

    def test_concurrent_sessions_do_not_leak(self):
        from hgai11.server import HGAIServer, request
        sock = Path(tempfile.mkdtemp()) / "s.sock"
        srv = HGAIServer(stream_engine("ok."), sock, request_timeout=20, log=lambda *_: None)
        ready = threading.Event()
        threading.Thread(target=srv.serve_forever, kwargs={"ready": ready}, daemon=True).start()
        ready.wait(10)
        names = {f"u{i}": n for i, n in enumerate(["나비", "치즈", "보리", "호두", "모모", "두부"])}
        errors = []

        def user(uid, name):
            try:
                for _ in range(3):
                    request(sock, f"내 이름은 {name}야", fmt="json", extra={"session_id": uid}, timeout=20)
                    r = json.loads(request(sock, "내 이름 기억해?", fmt="json", extra={"session_id": uid}, timeout=20))
                    others = [n for n in names.values() if n != name and n in r["reply"]]
                    if name not in r["reply"] or others:
                        errors.append((uid, r["reply"]))
            except Exception as exc:  # noqa: BLE001
                errors.append((uid, repr(exc)))
        ths = [threading.Thread(target=user, args=kv) for kv in names.items()]
        for t in ths:
            t.start()
        for t in ths:
            t.join(60)
        srv.stop()
        self.assertEqual(errors, [])
        self.assertEqual(srv.stats["errors"], 0)


if __name__ == "__main__":
    unittest.main()
