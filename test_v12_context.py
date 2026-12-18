"""Conversation state: the latest message is in every prompt, earlier broken replies do
not fix later ones, sessions never share state, cached and uncached prefill agree,
and identity / HGSoft project answers stay correct.

Regression for the website report of 2026-12-18 ("Afgwv is a AI made by DoubDu (덥듀)
at HGSoft." repeated for every later message). Root cause, reproduced on the deployed
25k checkpoint (scripts/repro_session_v12.py, reports/v12/CONTEXT_FIXATION.md): the
model copies its own earlier replies when they are in the prompt; the prefix cache,
int8 weights and session store were verified not to cause it.
"""
from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

import test_v11_pi as pi  # sets HGAI_KERNEL_DIR and builds the kernel

SPECIAL = {"<|system|>": 256, "<|context|>": 257, "<|user|>": 258, "<|assistant|>": 259, "<|end|>": 260}
FIXATED = "Afgwv is a AI made by DoubDu (덥듀) at HGSoft."


class ByteTok:
    end = eos = pad = 260
    special = {}

    def token(self, name):
        return SPECIAL[name]

    def encode(self, s):
        return list(s.encode())

    def decode(self, ids):
        return bytes(i for i in ids if 0 < i < 256).decode("utf-8", errors="replace")


class ScriptBackend:
    """Records every prompt; replies `fixated` when the prompt carries an earlier
    assistant turn that contains it (a model that copies its history), else `fresh(q)`."""
    name = "script"
    weights = "fake"
    kernel = None
    block_size = 2048

    def __init__(self, fresh=None, fixated=FIXATED):
        self.prompts = []
        self.fresh = fresh or (lambda q: "Hello! How can I help you today?")
        self.fixated = fixated
        self.last_perf = None
        self.lock = threading.Lock()

    def generate(self, prompt, stop, max_new_tokens, temperature, seed, deadline=None, on_token=None, cancel=None,
                 min_new_tokens=1):
        text = ByteTok().decode(prompt)
        with self.lock:
            self.prompts.append(prompt)
        q = user_turns(prompt)[-1]
        reply = self.fixated if (self.fixated in text or q == "Afgwv") else self.fresh(q)
        out = []
        for t in reply.encode():
            out.append(t)
            if on_token is not None:
                on_token(t)
        self.last_perf = {"prompt_tokens": len(prompt), "new_tokens": len(out), "finish_reason": "stop", "prefill_s": 0.0,
                          "decode_s": 0.0}
        return out, -0.3

    def num_params(self):
        return 0


def engine(backend):
    from hgai11.engine import HGAIEngineV11
    e = HGAIEngineV11(None, seed=1)
    e.backend, e.neural_enabled, e.tok, e.profile = backend, True, ByteTok(), "pi-ml"
    e.stop = {260}
    e.max_seconds = 30
    return e


def user_turns(prompt):
    out, cur, inside = [], [], False
    for t in prompt:
        if t == SPECIAL["<|user|>"]:
            inside, cur = True, []
        elif t == SPECIAL["<|end|>"] and inside:
            out.append(bytes(cur).decode("utf-8", errors="replace"))
            inside = False
        elif inside:
            cur.append(t)
    return out


def assistant_turns(prompt):
    out, cur, inside = [], [], False
    for t in prompt:
        if t == SPECIAL["<|assistant|>"]:
            inside, cur = True, []
        elif t == SPECIAL["<|end|>"] and inside:
            out.append(bytes(cur).decode("utf-8", errors="replace"))
            inside = False
        elif inside:
            cur.append(t)
    return out


CONV = ["Afgwv", "hello", "안녕", "what is your name?", "Tell me something about the moon."]


class LatestMessage(unittest.TestCase):
    def test_every_prompt_ends_with_the_latest_user_message(self):
        b = ScriptBackend()
        e = engine(b)
        for q in CONV:
            n = len(b.prompts)
            e.reply(q, temperature=0.0, mode="raw")
            for p in b.prompts[n:]:
                self.assertEqual(user_turns(p)[-1], q)
                self.assertEqual(p[-1], SPECIAL["<|assistant|>"])


class Fixation(unittest.TestCase):
    def test_raw_reply_is_preserved_but_kept_out_of_later_prompts(self):
        b = ScriptBackend()
        e = engine(b)
        tr = {}
        r1 = e.reply("Afgwv", temperature=0.0, trace=tr, mode="raw")
        self.assertEqual(r1, FIXATED)                  # Raw output is never replaced
        self.assertIn("identity_misattribution", tr["checks"])
        self.assertTrue(tr.get("context_excluded"))
        r2 = e.reply("hello", temperature=0.0, mode="raw")
        self.assertNotIn(FIXATED, assistant_turns(b.prompts[-1]))
        self.assertNotEqual(r2, FIXATED)
        self.assertEqual([u for u, _ in e.history], ["Afgwv", "hello"])   # history itself is complete

    def test_raw_without_hygiene_reproduces_the_fixation(self):
        b = ScriptBackend()
        e = engine(b)
        e.raw_context_hygiene = False
        replies = [e.reply(q, temperature=0.0, mode="raw") for q in CONV]
        self.assertEqual(replies.count(FIXATED), len(CONV))   # the website failure, reproduced

    def test_guarded_retries_without_history_after_a_copy(self):
        b = ScriptBackend()
        e = engine(b)
        e.raw_context_hygiene = False
        e.reply("Afgwv", temperature=0.0, mode="raw")        # a broken reply enters the history
        tr = {}
        r = e.reply("hello", temperature=0.0, trace=tr, mode="guarded")
        self.assertNotEqual(r, FIXATED)
        self.assertTrue(tr["attempts"][0]["rejected"])
        self.assertTrue(tr["attempts"][-1]["context_reset"])
        self.assertEqual(assistant_turns(b.prompts[-1]), [])  # the retry saw no earlier turns
        self.assertTrue(e.diagnostics)

    def test_hybrid_never_returns_the_copied_reply(self):
        b = ScriptBackend()
        e = engine(b)
        e.raw_context_hygiene = False
        e.reply("Afgwv", temperature=0.0, mode="raw")
        for q in ["Tell me something about the moon.", "Describe a quiet evening."]:
            self.assertNotIn("Afgwv", e.reply(q, temperature=0.0, mode="hybrid"))

    def test_reset_clears_exclusions(self):
        e = engine(ScriptBackend())
        e.reply("Afgwv", temperature=0.0, mode="raw")
        self.assertTrue(e.context_excluded)
        e.reset()
        self.assertEqual((e.history, e.context_excluded), ([], []))


class ContextReasons(unittest.TestCase):
    def test_cases(self):
        from hgai11.checks import context_reasons as c
        h = [("Afgwv", FIXATED)]
        self.assertIn("copied_history", c("hello", FIXATED, h))
        self.assertIn("stale_subject", c("안녕", "Afgwv는 고양이야.", h))
        self.assertIn("identity_misattribution", c("what is Afgwv?", FIXATED, []))
        # a repeated question may get the same answer; a fresh retry is not a copy
        self.assertNotIn("copied_history", c("Afgwv", FIXATED, h))
        self.assertNotIn("copied_history", c("hello", FIXATED, h, saw_history=False))
        self.assertEqual(c("who are you?", "I'm HGAIM, a cat AI made by DoubDu at HGSoft.", []), [])
        self.assertEqual(c("너는 누구야?", "나는 덥듀가 만든 고양이 AI HGAIM이야.", []), [])
        self.assertEqual(c("hello", "Hi! Nice to see you.", h), [])


class Sessions(unittest.TestCase):
    def server(self, b):
        from hgai11.server import HGAIServer
        return HGAIServer(engine(b), "/nonexistent/test.sock", log=lambda *a: None)

    def test_sessions_never_share_turns(self):
        b = ScriptBackend()
        s = self.server(b)
        a_msgs = ["Afgwv", "what is your name?"]
        for qa in a_msgs:
            s.handle_text(qa, session="A", mode="raw")
            n = len(b.prompts)
            s.handle_text("hello", session="B", mode="raw")
            for p in b.prompts[n:]:
                self.assertFalse(set(user_turns(p)) & set(a_msgs), user_turns(p))
        self.assertEqual([u for u, _ in s.sessions.states["B"]["history"]], ["hello", "hello"])

    def test_requests_without_a_session_are_stateless(self):
        b = ScriptBackend()
        s = self.server(b)
        s.handle_text("Afgwv", mode="raw")
        s.handle_text("hello", mode="raw")
        self.assertEqual(user_turns(b.prompts[-1]), ["hello"])

    def test_simultaneous_users(self):
        b = ScriptBackend()
        s = self.server(b)
        s.request_timeout = 0

        def user(k):
            for i in range(3):
                s.handle_text(f"user{k} message {i}", session=f"u{k}", mode="raw")
        threads = [threading.Thread(target=user, args=(k,)) for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        for p in b.prompts:
            owners = {u.split()[0] for u in user_turns(p)}
            self.assertEqual(len(owners), 1, user_turns(p))

    def test_reset_command_clears_only_that_session(self):
        b = ScriptBackend()
        s = self.server(b)
        s.handle_text("hello", session="A", mode="raw")
        s.handle_text("hello", session="B", mode="raw")
        s.handle_text("", session="A", control="reset")
        self.assertNotIn("A", s.sessions.states)
        self.assertIn("B", s.sessions.states)


class LanguageSwitch(unittest.TestCase):
    def test_reply_language_follows_the_latest_message(self):
        e = engine(ScriptBackend())
        langs = []
        for q in ["hello there", "오늘 날씨 어때?", "What time is it?", "今天天气怎么样？"]:
            tr = {}
            e.reply(q, temperature=0.0, trace=tr, mode="raw")
            langs.append(tr["lang"])
        self.assertEqual(langs[:3], ["en", "ko", "en"])
        self.assertTrue(langs[3].startswith("zh"))


    def test_short_spanish_and_portuguese_are_not_english(self):
        from hgai11.langs import query_lang
        for q, want in (("estoy agotada", "es"), ("buenas tardes", "es"), ("me siento triste", "es"), ("valeu demais", "pt"),
                        ("boa noite gatinho", "pt"), ("estou cansado", "pt"), ("no way", "en"), ("me too", "en"),
                        ("tell me about Python", "en"), ("what is a gato", "en"), ("I like tacos", "en"),
                        ("List 3 animals as a numbered list.", "en"), ("as casas", "en")):
            self.assertEqual(query_lang(q), want, q)

    def test_code_names_and_unknown_tokens_keep_the_conversation_language(self):
        from hgai11.langs import query_lang
        # a program name, a code fragment or one unknown token says nothing about the reader's language
        for q in ("python3", "C++?", "const y =", "System.out.println(", "rust golang", "qzvbn"):
            for prev in ("ko", "ja", "zh-Hant", "ru"):
                self.assertEqual(query_lang(q, prev), prev, (q, prev))
            self.assertEqual(query_lang(q, "en"), "en", q)
        # English sentences and known English words stay English in any conversation
        for q in ("tell me about Python", "hello", "thanks", "help me", "I like pizza", "React hooks?"):
            self.assertEqual(query_lang(q, "ko"), "en", q)
        # chat words of every language do not switch an English conversation to Portuguese
        for q in ("no way", "no no no", "ok"):
            self.assertEqual(query_lang(q, "en"), "en", q)
        self.assertEqual(query_lang("No Brasil faz calor hoje"), "pt")
        self.assertEqual(query_lang("No me gusta nada"), "es")

    def test_interface_language_decides_only_language_less_messages(self):
        from hgai11.server import HGAIServer, lang_hint_of
        self.assertEqual(lang_hint_of({"locale": "pt-BR"}), "pt")
        self.assertEqual(lang_hint_of({"lang": "zh-TW"}), "zh-Hant")
        self.assertIsNone(lang_hint_of({"lang": "xx"}))
        e = engine(ScriptBackend())
        s = HGAIServer(e, "/nonexistent/test.sock", log=lambda *a: None)
        seen = []
        orig = e.reply

        def spy(q, **kw):
            tr = kw.setdefault("trace", {})
            r = orig(q, **kw)
            seen.append(tr.get("lang"))
            return r
        e.reply = spy
        s.handle_text("vywzwgr", session="a", mode="raw", lang_hint="es")      # no language of its own
        s.handle_text("?!...", session="b", mode="raw", lang_hint="ru")
        s.handle_text("hello there", session="c", mode="raw", lang_hint="ja")   # a clear language wins
        s.handle_text("vywzwgr", session="d", mode="raw")                       # no hint: unchanged default
        self.assertEqual(seen[:3], ["es", "ru", "en"])
        self.assertNotEqual(seen[3], "es")


class CacheEquivalence(unittest.TestCase):
    def test_conversation_prompts_cached_and_uncached_agree(self):
        from hgai11.npmodel import NumpyLM
        npz = pi.tiny_npz(Path(tempfile.mkdtemp(prefix="hgai-ctx-")) / "tiny.npz", block=256)
        m = NumpyLM(npz, weights="int8", threads=1, kernel="auto")
        rng = np.random.default_rng(7)
        system = list(rng.integers(5, 250, 30))
        turns = [list(rng.integers(5, 250, n)) for n in (5, 9, 3, 12)]
        m.clear_prefix_cache()
        prompt = list(system)
        for t in turns:   # each request extends the previous one, as a conversation does
            prompt = prompt + [3] + t + [4]
            a = m.generate(prompt, {1}, 8, temperature=0)
            cached = m.last_perf["cached_tokens"]
            b = m.generate(prompt, {1}, 8, temperature=0, use_prefix_cache=False)
            self.assertEqual(a, b)
        self.assertGreater(cached, len(system))
        # an unrelated prompt never reuses a cached conversation beyond the shared system prefix
        other = system + [3] + list(rng.integers(5, 250, 6)) + [4]
        m.generate(other, {1}, 4, temperature=0)
        self.assertLessEqual(m.last_perf["cached_tokens"], len(system) + 1)
        self.assertEqual(m.generate(other, {1}, 6, temperature=0), m.generate(other, {1}, 6, temperature=0, use_prefix_cache=False))


class Projects(unittest.TestCase):
    def test_project_answers_are_sourced(self):
        from hgai11.identity import identity_answer
        name, a = identity_answer("What is UniBlocks?", "en")
        self.assertEqual(name, "project_uniblocks")
        self.assertNotIn("SQL", a)
        self.assertIn("won't guess", a)
        self.assertIn("simulator", identity_answer("What is HigraOS?", "en")[1])
        self.assertIn("PPO", identity_answer("CUNeural이 뭐야?", "ko")[1])
        self.assertEqual(identity_answer("what model are you?", "en")[0], "who_are_you")
        self.assertIsNone(identity_answer("What is SQLBlocks?", "en"))


class HistoryCopyBlock(unittest.TestCase):
    """HGAI_HISTORY_COPY_BLOCK: off by default; never applies to the same question asked again."""

    def test_when_the_previous_reply_is_passed_to_the_sampler(self):
        e = engine(ScriptBackend())
        e.history = [("고양이는 왜 상자를 좋아해?", "좁은 곳이 안전하다고 느껴서 그렇다냥.")]
        e._current_q = "너는 누구야?"
        self.assertIsNone(e._copy_avoid())                       # off unless configured
        e.history_copy_block = 4
        self.assertEqual(e._copy_avoid(), [ByteTok().encode("좁은 곳이 안전하다고 느껴서 그렇다냥.")])
        e._current_q = "고양이는 왜 상자를 좋아해?"                  # intentional repeat: allowed
        self.assertIsNone(e._copy_avoid())
        e._current_q = "너는 누구야?"
        e.context_excluded = ["좁은 곳이 안전하다고 느껴서 그렇다냥."]   # not in the prompt anyway
        self.assertIsNone(e._copy_avoid())

    def test_the_serving_backend_passes_it_to_the_sampler(self):
        import inspect
        from hgai11.engine import NumpyBackend
        from hgai11.npmodel import NumpyLM
        for fn in (NumpyBackend.generate, NumpyLM.generate):
            self.assertIn("avoid", inspect.signature(fn).parameters, fn)
        calls = []

        class Model:
            def generate(self, *a, **k):
                calls.append(k)
                return [], -1.0
        b = NumpyBackend.__new__(NumpyBackend)
        b.model, b.no_repeat_ngram = Model(), 4
        b.generate([1], set(), 4, 0.7, 0, avoid=[[1, 2, 3, 4]], avoid_ngram=4)
        self.assertEqual((calls[0]["avoid"], calls[0]["avoid_ngram"]), ([[1, 2, 3, 4]], 4))


class RequestAuditShape(unittest.TestCase):
    """HGAI_REQUEST_AUDIT records the shape of website requests and never their content."""

    def test_audit_lines_carry_no_content(self):
        import json
        import os
        import socket
        from hgai11.server import HGAIServer
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "audit.jsonl"
            os.environ["HGAI_REQUEST_AUDIT"] = str(path)
            try:
                srv = HGAIServer(engine(ScriptBackend(fixated="SAME-REPLY")), "/nonexistent/test.sock", log=lambda *a: None)
            finally:
                os.environ.pop("HGAI_REQUEST_AUDIT")
            self.assertEqual(oct(path.stat().st_mode & 0o777), "0o600")

            def send(obj):
                a, b = socket.socketpair()
                t = threading.Thread(target=srv.handle_conn, args=(b,))
                t.start()
                a.sendall(json.dumps(obj).encode() + b"\n")
                a.shutdown(socket.SHUT_WR)
                data = a.recv(65536)
                t.join(10)
                a.close()
                return json.loads(data)
            transcript = "user: Afgwv\nassistant: SAME-REPLY\nuser: 안녕"
            send({"message": "Afgwv", "session": "visitor-secret-key-1", "mode": "raw", "lang": "ko"})
            send({"message": transcript, "session": "visitor-secret-key-1", "mode": "raw",
                  "history": [{"role": "user", "content": "Afgwv"}]})
            send({"cmd": "ping"})
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            raw = path.read_text()
        self.assertEqual(len(rows), 2)                       # pings are not recorded
        for secret in ("Afgwv", "visitor-secret-key-1", "SAME-REPLY", "안녕"):
            self.assertNotIn(secret, raw)
        self.assertEqual(rows[0]["fields"], ["lang", "message", "mode", "session"])
        self.assertEqual((rows[0]["lang"], rows[0]["mode"]), ("ko", "raw"))
        self.assertEqual(rows[1]["list_fields"], {"history": 1})
        self.assertEqual((rows[1]["msg_lines"], rows[1]["msg_role_lines"]), (3, 3))   # a transcript sent as one message
        self.assertEqual(rows[0]["session"], rows[1]["session"])
        self.assertTrue(rows[1]["same_reply_as_prev_in_session"])                      # the fixation shows up
        self.assertFalse(rows[1]["same_prompt_as_prev_in_session"])


if __name__ == "__main__":
    unittest.main()
