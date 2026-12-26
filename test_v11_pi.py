"""Raspberry Pi runtime regressions (numpy INT8 serving).

Covers the 2026-12-15 Pi failure: torch imported by the numpy server (RSS 307 MB),
every token dequantizing every weight, requests queued behind a generation that
ignored the client's timeout (health check: three "empty" replies after 90 s),
greetings/identity/arithmetic waiting for the transformer, and foreign-language
questions answered with unrelated text.

Most tests use a small random model in the real .npz format. Set HGAI_REAL_NPZ to
the released hgai11_int8.npz to also run them on the actual checkpoint
(the packaging workflow does). All timings here are from the machine running the
tests (x86 CI), not from a Raspberry Pi.
"""
from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from hgai11 import q8native  # noqa: E402
from hgai11.npmodel import NpKVCache, NumpyLM  # noqa: E402

REAL = os.environ.get("HGAI_REAL_NPZ")
REAL = REAL if REAL and Path(REAL).exists() else None
KDIR = tempfile.mkdtemp(prefix="hgai-kernel-")
os.environ["HGAI_KERNEL_DIR"] = KDIR
BUILD = q8native.build(KDIR)


def tiny_npz(path, vocab=300, d=48, layers=2, heads=4, ffn=96, block=64, seed=0):
    """A random model in the exact runtime format (int8 + per-row scales)."""
    rng = np.random.default_rng(seed)
    arrays = {}

    def q8(w):
        s = np.abs(w).max(1) / 127.0
        s[s == 0] = 1
        return np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8), s.astype(np.float32)

    shapes = {"embed.weight": (vocab, d)}
    for i in range(layers):
        shapes |= {f"blocks.{i}.attn.qkv.weight": (3 * d, d), f"blocks.{i}.attn.proj.weight": (d, d),
                   f"blocks.{i}.ff.gate.weight": (ffn, d), f"blocks.{i}.ff.up.weight": (ffn, d),
                   f"blocks.{i}.ff.down.weight": (d, ffn)}
        arrays[f"blocks.{i}.n1.weight"] = np.ones(d, np.float32)
        arrays[f"blocks.{i}.n2.weight"] = np.ones(d, np.float32)
    for k, sh in shapes.items():
        arrays[k + ".q"], arrays[k + ".s"] = q8(rng.standard_normal(sh).astype(np.float32) * 0.2)
    arrays["norm.weight"] = np.ones(d, np.float32)
    cfg = {"vocab_size": vocab, "block_size": block, "n_embd": d, "n_head": heads, "n_layer": layers, "ffn_hidden": ffn}
    arrays["config.json"] = np.frombuffer(json.dumps(cfg).encode(), np.uint8)
    arrays["meta.json"] = np.frombuffer(json.dumps({"step": 1, "mode": "sft", "profile": "pi-ml"}).encode(), np.uint8)
    arrays["tokenizer"] = np.frombuffer(b"\0", np.uint8)
    with open(path, "wb") as f:
        np.savez(f, **arrays)
    return path


class Int8Kernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.npz = REAL or tiny_npz(Path(cls.dir) / "tiny.npz")

    def test_native_kernel_builds_and_matches_numpy(self):
        if not BUILD["ok"]:
            self.skipTest("no C compiler: " + BUILD.get("error", ""))
        k = q8native.load(KDIR)
        self.assertIsNotNone(k)
        rng = np.random.default_rng(1)
        q = rng.integers(-127, 128, (1152, 384), dtype=np.int8)
        s = rng.random(1152, dtype=np.float32) / 50
        x = rng.standard_normal((1, 384)).astype(np.float32)
        ref = x @ (q.astype(np.float32) * s[:, None]).T
        np.testing.assert_allclose(k.matmul(q, s, x), ref, rtol=1e-4, atol=1e-4)

    def _models(self):
        modes = [("fp32", "numpy"), ("int8", "numpy")] + ([("int8", "native")] if BUILD["ok"] else [])
        return {m: NumpyLM(self.npz, weights=m[0], kernel=m[1]) for m in modes}

    def test_int8_paths_agree_with_fp32(self):
        """Same weights (dequantized once vs on the fly): logits nearly equal, same greedy tokens."""
        models = self._models()
        prompt = [5, 17, 42, 99, 7, 3 + 8, 120, 64, 31, 200][: models[("fp32", "numpy")].cfg.block_size - 20]
        outs = {m: lm.generate(prompt, set(), max_new_tokens=12, temperature=0) for m, lm in models.items()}
        ref = outs[("fp32", "numpy")]
        for m, o in outs.items():
            agree = sum(a == b for a, b in zip(o, ref)) / len(ref)
            self.assertGreaterEqual(agree, 0.9, (m, o, ref))
        lf = models[("fp32", "numpy")].forward(prompt, NpKVCache(models[("fp32", "numpy")].cfg.n_layer))
        for m, lm in models.items():
            li = lm.forward(prompt, NpKVCache(lm.cfg.n_layer))
            self.assertLess(float(np.abs(li - lf).max()), 1e-3 * max(1.0, float(np.abs(lf).max())), m)

    def test_no_persistent_fp32_copy_in_int8_mode(self):
        lm = NumpyLM(self.npz, weights="int8", kernel="numpy")
        self.assertIsNone(lm.emb)
        for L in lm.layers:
            for name in ("attn.qkv", "attn.proj", "ff.gate", "ff.up", "ff.down"):
                self.assertIsNone(L[name].wt)
                self.assertEqual(L[name].q.dtype, np.int8)
        lm.generate([1, 2, 3, 4], set(), max_new_tokens=4, temperature=0)
        rb = lm.runtime_bytes()
        # Scratch holds at most one weight matrix and one 2048-row embedding chunk.
        biggest = max(L[n].q.size for L in lm.layers for n in L if n not in ("n1", "n2"))
        self.assertLessEqual(rb["scratch"], 4 * (biggest + 2048 * lm.cfg.n_embd))
        self.assertLess(rb["weights"], 0.3 * lm.num_params() * 4)

    def test_preallocated_kv_cache_matches_full_forward(self):
        lm = NumpyLM(self.npz, weights="int8", kernel="auto")
        ids = [3, 9, 27, 81, 43, 129, 87, 61, 183, 49]
        full = lm.forward(ids, NpKVCache(lm.cfg.n_layer), all_positions=True)
        c = lm.new_cache()
        lm.forward(ids[:4], c)
        step = [lm.forward([t], c) for t in ids[4:]]
        np.testing.assert_allclose(np.array(step), full[4:], rtol=2e-3, atol=2e-3)
        self.assertEqual(c.length, len(ids))
        self.assertIs(lm.new_cache(), c)       # reused, not reallocated per request
        self.assertEqual(c.length, 0)

    def test_avoid_blocks_copying_a_given_sequence_only(self):
        lm = NumpyLM(self.npz, weights="int8")
        prompt = [5, 6, 7, 8]
        base = list(lm.generate(prompt, set(), max_new_tokens=12, temperature=0))
        self.assertGreaterEqual(len(base), 6)
        # forbid every 3-gram of the greedy output: the same prompt can no longer reproduce it
        out = list(lm.generate(prompt, set(), max_new_tokens=12, temperature=0, avoid=[base], avoid_ngram=3))
        grams = {tuple(base[j:j + 3]) for j in range(len(base) - 2)}
        self.assertFalse(any(tuple(out[j:j + 3]) in grams for j in range(len(out) - 2)), (base, out))
        self.assertGreater(lm.last_avoided, 0)
        # unrelated avoid sequences or avoid_ngram=0 leave greedy decoding unchanged
        self.assertEqual(list(lm.generate(prompt, set(), max_new_tokens=12, temperature=0, avoid=[[299, 298, 297, 296]],
                                          avoid_ngram=3)), base)
        self.assertEqual(list(lm.generate(prompt, set(), max_new_tokens=12, temperature=0, avoid=[base])), base)

    def test_generation_perf_and_deadline(self):
        lm = NumpyLM(self.npz, weights="int8")
        out = lm.generate([1, 2, 3], set(), max_new_tokens=8, temperature=0)
        p = lm.last_perf
        self.assertEqual(p["new_tokens"], len(out))
        self.assertGreater(p["prompt_tokens"], 0)
        self.assertIsNotNone(p["first_token_s"])
        out = lm.generate([1, 2, 3], set(), max_new_tokens=8, temperature=0, deadline=time.monotonic() - 1)
        self.assertEqual(out, [])
        self.assertEqual(lm.last_perf["stopped"], "deadline_before_start")

    def test_memory_regression_subprocess(self):
        """Peak RSS of load + one reply, measured in a fresh process (no torch).
        Limits leave room for x86 numpy/OpenBLAS; the Pi figures are measured on the Pi."""
        npz = str(self.npz)
        for mode, limit in (("int8:numpy", 200 if REAL else 120), ("int8:native", 200 if REAL else 120)):
            if mode.endswith("native") and not BUILD["ok"]:
                continue
            r = subprocess.run([sys.executable, str(BASE / "run_hgai11.py"), "bench-np", "--checkpoint", npz,
                                "--modes", mode, "--new-tokens", "8"], capture_output=True, text=True, timeout=300,
                               env=os.environ | {"HGAI_KERNEL_DIR": KDIR})
            js = json.loads(r.stdout.strip().splitlines()[-1])
            self.assertNotIn("error", js, js)
            self.assertLess(js["peak_rss_mb"], limit, js)
            if REAL:
                self.assertLess(js["weight_mb"], 27, js)


class NoTorchServing(unittest.TestCase):
    def test_hgai_core_skips_torch_when_disabled(self):
        code = ("import os,sys;os.environ['HGAI_NO_TORCH']='1';sys.path.insert(0,%r);import hgai_core,hgai11.engine,"
                "hgai11.server;print('torch' in sys.modules, hgai_core.TORCH_AVAILABLE)") % str(BASE)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.stdout.split(), ["False", "False"], r.stderr)


class SlowBackend:
    """A backend that takes `per_token` seconds per generated token and honours deadlines."""
    name = "slow"
    weights = "fake"
    kernel = None
    block_size = 512

    def __init__(self, per_token=0.2, text_ids=(10, 11, 12)):
        self.per_token = per_token
        self.text_ids = list(text_ids)
        self.calls = 0
        self.last_perf = None

    def generate(self, prompt, stop, max_new_tokens, temperature, seed, deadline=None):
        self.calls += 1
        t0 = time.monotonic()
        out = []
        for i in range(max_new_tokens):
            if deadline is not None and time.monotonic() > deadline:
                break
            time.sleep(self.per_token)
            out.append(self.text_ids[i % len(self.text_ids)])
        dt = time.monotonic() - t0
        self.last_perf = {"prompt_tokens": len(prompt), "prefill_s": 0.0, "first_token_s": self.per_token,
                          "new_tokens": len(out), "decode_s": dt, "tokens_per_s": None, "total_s": dt}
        return out, -0.5

    def num_params(self):
        return 0


def engine_with(backend, **kw):
    from hgai11.engine import HGAIEngineV11
    from hgai11.tokenizer import Tokenizer  # noqa: F401
    e = HGAIEngineV11(None, seed=1, **kw)
    e.backend = backend
    e.neural_enabled = True

    class Tok:  # minimal tokenizer: the reply text is fixed
        end = eos = pad = 0
        special = {}

        def encode(self, s):
            return list(range(min(len(s), 50)))

        def decode(self, ids):
            return "오늘은 산책을 하면 좋겠다냥"
    e.tok = Tok()
    e.stop = {0}
    e.profile = "pi-ml"
    import hgai11.engine as eng_mod
    e._prompt = lambda q, cards, mnt, system=None: list(range(40))  # noqa: E731
    del eng_mod
    return e


class Deadlines(unittest.TestCase):
    def test_engine_reply_respects_request_deadline(self):
        e = engine_with(SlowBackend(0.2), max_seconds=30, fallback_reserve=0.5)
        t = time.monotonic()
        tr = {}
        r = e.reply("오늘 저녁에 뭐 하면 좋을까?", trace=tr, deadline=t + 2.0)
        took = time.monotonic() - t
        self.assertTrue(r.strip())
        self.assertLess(took, 2.0 + 0.5, tr)
        self.assertTrue(any("time_budget" in a["reasons"] for a in tr.get("attempts", [])) or tr["route"].startswith("neural"), tr)

    def test_attempt_skipped_when_measured_speed_cannot_fit(self):
        e = engine_with(SlowBackend(0.05), max_seconds=30, fallback_reserve=0.2)
        e.speed = {"prefill_s_per_tok": 0.5, "decode_s_per_tok": 0.5}  # 40 prompt tokens -> 26 s estimate
        tr = {}
        t = time.monotonic()
        e.reply("오늘 저녁에 뭐 하면 좋을까?", trace=tr, deadline=t + 3)
        self.assertEqual(e.backend.calls, 0, tr)
        self.assertTrue(tr["attempts"][0].get("skipped"))
        self.assertLess(time.monotonic() - t, 3)

    def test_fast_routes_never_call_the_model(self):
        e = engine_with(SlowBackend(5.0), max_seconds=30)
        cases = {"안녕!": "rule", "너는 누구야?": "knowledge", "Who are you?": "knowledge", "12*12는?": "rule",
                 "Gunsaw 개발자는 누구야?": "knowledge", "HGSoft": "knowledge", "aaaa": "rule", "hello": "rule",
                 "こんにちは": "rule", "Hola": "rule", "Привет": "rule", "你好": "rule", "덥듀": "knowledge",
                 "137と86の和は？": "rule"}
        for q, src in cases.items():
            tr = {}
            t = time.monotonic()
            r = e.reply(q, trace=tr)
            self.assertLess(time.monotonic() - t, 1.0, q)
            self.assertTrue(r.strip(), q)
            self.assertEqual(tr["source"], src, (q, tr))
        self.assertEqual(e.backend.calls, 0)
        self.assertIn("144", e.reply("12*12는?"))
        self.assertIn("Orsoniks", e.reply("Gunsaw 개발자는 누구야?"))
        self.assertIn("223", e.reply("137と86の和は？"))


class Validation(unittest.TestCase):
    def test_rejects_known_bad_outputs(self):
        from hgai11.checks import check_reply
        bad = [
            ("该怎么开始学编程？", "大韩民国临时政府在上海成立，独立运动。", "zh-Hans"),
            ("该怎么开始学编程？", "1. HGAIM: HGSoft is a bit more, meow.", "zh-Hans"),
            ("プログラミングの勉強はどう始めればいい？", "お手伝いできるかにゃ?", "ja"),
            ("プログラミングの勉強はどう始めればいい？", "대통령 선거에서 정부가 발표했다냥", "ja"),
            ("Что за игра ArenaSaw?", "ArenaSaw — это весёлая игра, мяу.", "ru"),
            ("Что за игра ArenaSaw?", "およ!", "ru"),
            ("오늘 뭐 먹지?", "조선 왕조의 전쟁과 혁명 이야기다냥", "ko"),
            ("What should I eat tonight?", "I'm not a snack of the snack of the snack of the snack", "en"),
            ("HGSoft에 대해 알려줘", "", "ko"),
            ("Tell me a story", "meow.", "en"),
        ]
        for q, a, lang in bad:
            self.assertFalse(check_reply(q, a, lang=lang), (q, a))

    def test_accepts_reasonable_outputs(self):
        from hgai11.checks import check_reply
        ok = [
            ("该怎么开始学编程？", "先选一门简单的编程语言，每天练习一点就好喵。", "zh-Hans"),
            ("プログラミングの勉強はどう始めればいい？", "まずは簡単なプログラミング言語を選んで、毎日少しずつ勉強するといいにゃ。", "ja"),
            ("오늘 기분 어때?", "나는 오늘 기분이 좋다냥!", "ko"),
        ]
        for q, a, lang in ok:
            self.assertTrue(check_reply(q, a, lang=lang), (q, a, check_reply(q, a, lang=lang)))

    def test_eight_language_fallbacks_are_in_language(self):
        """With a model that only produces off-topic text, every language still gets a
        non-empty reply in its own language from a reviewed source."""
        from hgai11.langs import detect_lang
        e = engine_with(SlowBackend(0.0), max_seconds=5)
        qs = {"ko": "파이썬 공부는 어떻게 시작해?", "en": "How do I start learning to code?",
              "ja": "プログラミングの勉強はどう始めればいい？", "zh-Hans": "该怎么开始学编程？",
              "zh-Hant": "該怎麼開始學程式設計？", "ru": "Что за игра ArenaSaw?",
              "es": "¿Cómo empiezo a aprender a programar?", "pt": "Como começo a aprender a programar?"}
        for lang, q in qs.items():
            e.reset()
            tr = {}
            r = e.reply(q, trace=tr)
            self.assertTrue(r.strip(), q)
            d = detect_lang(r)
            self.assertTrue(d == lang or (d or "").startswith("zh") and lang.startswith("zh"), (lang, r, tr))
            self.assertNotEqual(tr["source"], "neural", (q, tr))  # the fake model always says a Korean sentence


class ServerBounds(unittest.TestCase):
    def setUp(self):
        from hgai11.server import HGAIServer
        self.dir = tempfile.mkdtemp()
        self.sock = Path(self.dir) / "s.sock"
        self.eng = engine_with(SlowBackend(0.25), max_seconds=30, fallback_reserve=0.5)
        self.srv = HGAIServer(self.eng, self.sock, socket_mode=0o600, request_timeout=3.0, log=lambda *_: None)
        self.ready = threading.Event()
        threading.Thread(target=self.srv.serve_forever, kwargs={"ready": self.ready}, daemon=True).start()
        self.ready.wait(10)

    def tearDown(self):
        self.srv.stop()
        time.sleep(0.6)

    def test_socket_mode_600_preserved(self):
        self.assertEqual(stat.S_IMODE(self.sock.stat().st_mode), 0o600)

    def test_slow_generation_is_bounded_and_queue_gets_fast_answers(self):
        from hgai11.server import request
        res = {}

        def slow():
            t = time.monotonic()
            res["slow"] = (json.loads(request(self.sock, "오늘 저녁에 뭐 하면 좋을까?", fmt="json", timeout=10)), time.monotonic() - t)
        th = threading.Thread(target=slow)
        th.start()
        time.sleep(0.3)  # the slow request holds the model now
        t = time.monotonic()
        quick = json.loads(request(self.sock, "12*12는?", fmt="json", timeout=10))
        q_dt = time.monotonic() - t
        t = time.monotonic()
        busy = json.loads(request(self.sock, "주말에 뭐 하고 놀까?", fmt="json", timeout=10))
        b_dt = time.monotonic() - t
        th.join(15)
        self.assertIn("144", quick["reply"])
        self.assertTrue(quick.get("queued"))
        self.assertLess(q_dt, 1.0)
        self.assertTrue(busy["reply"].strip())
        self.assertLess(b_dt, 3.5)
        reply, dt = res["slow"]
        self.assertTrue(reply["reply"].strip())
        self.assertLess(dt, 3.0 + 0.6)
        info = json.loads(request(self.sock, "", fmt="json", extra={"cmd": "info"}))["info"]
        self.assertLess(info["stats"]["max_seconds"], 3.6)
        self.assertEqual(info["stats"]["errors"], 0)

    def test_silent_client_does_not_block(self):
        from hgai11.server import request
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(str(self.sock))  # connects, never sends
        t = time.monotonic()
        r = request(self.sock, "안녕!", timeout=5)
        self.assertTrue(r.strip())
        self.assertLess(time.monotonic() - t, 1.0)
        s.close()

    def test_protocol_framings_and_json_keys(self):
        from hgai11.server import request
        js = json.loads(request(self.sock, "12*12는?", fmt="json", extra={"id": 7}))
        for k in ("reply", "response", "answer", "text"):
            self.assertIn("144", js[k])
        self.assertTrue(js["ok"])
        self.assertEqual(js["id"], 7)
        self.assertIn("144", request(self.sock, "12*12는?").decode())
        self.assertTrue(request(self.sock, "12*12는?", fmt="line").decode().endswith("\n"))
        raw = request(self.sock, "12*12는?", fmt="length")
        self.assertEqual(int.from_bytes(raw[:4], "big"), len(raw) - 4)

    def test_healthcheck_reports_timeout_not_empty(self):
        """A server that never answers: the health check must say 'timeout'."""
        silent = Path(self.dir) / "silent.sock"
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(silent))
        srv.listen(4)
        r = subprocess.run([sys.executable, str(BASE / "run_hgai11.py"), "healthcheck", "--socket", str(silent),
                            "--timeout", "1"], capture_output=True, text=True, timeout=30)
        srv.close()
        self.assertEqual(r.returncode, 1)
        self.assertIn("no answer", r.stdout)
        ok = subprocess.run([sys.executable, str(BASE / "run_hgai11.py"), "healthcheck", "--socket", str(self.sock),
                             "--format", "json", "--timeout", "8", "--fast-seconds", "2",
                             "--expect", "12*12는?=144"], capture_output=True, text=True, timeout=60)
        js = json.loads(ok.stdout)
        self.assertTrue(js["ok"], js)
        self.assertEqual(set(js["answers"]), {"안녕!", "Gunsaw 개발자는 누구야?", "12*12는?"})


@unittest.skipUnless(REAL, "set HGAI_REAL_NPZ to the released hgai11_int8.npz")
class RealCheckpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["HGAI_NO_TORCH"] = "1"
        from hgai11.engine import HGAIEngineV11
        cls.e = HGAIEngineV11(REAL, int8=True, neural="on", backend="numpy", threads=1, seed=0,
                              max_seconds=8, max_new_tokens=64)

    def test_metadata_is_the_authorized_candidate(self):
        m = self.e.meta
        self.assertEqual((m["step"], m["mode"], m["profile"]), (int(os.environ.get("HGAI_REAL_EXPECTED_STEP", "3000")), "sft", "pi-ml"))
        self.assertIsNone(m.get("approved"))  # never marked approved by the runtime
        self.assertEqual(self.e.backend.num_params(), 26450304)
        self.assertEqual(self.e.tok.vocab_size, 32000)

    def test_fast_paths_on_real_engine(self):
        for q, want in {"안녕!": None, "Gunsaw 개발자는 누구야?": "Orsoniks", "12*12는?": "144",
                        "너는 누구야?": "HGAIM", "Who are you?": "HGAIM", "HGSoft": "HGSoft", "aaaa": None}.items():
            tr = {}
            t = time.monotonic()
            r = self.e.reply(q, trace=tr)
            self.assertLess(time.monotonic() - t, 1.0, q)
            self.assertNotEqual(tr["source"], "neural", q)
            if want:
                self.assertIn(want, r, q)

    def test_regression_questions_real_model(self):
        from hgai11.checks import drift_reasons
        from hgai11.langs import detect_lang
        for q, lang in (("该怎么开始学编程？", "zh-Hans"), ("プログラミングの勉強はどう始めればいい？", "ja"),
                        ("Что за игра ArenaSaw?", "ru")):
            self.e.reset()
            tr = {}
            t = time.monotonic()
            r = self.e.reply(q, trace=tr, deadline=time.monotonic() + 20)
            self.assertLess(time.monotonic() - t, 20)
            self.assertTrue(r.strip(), q)
            self.assertEqual(detect_lang(r)[:2], lang[:2], (q, r, tr))
            self.assertFalse(drift_reasons(q, r), (q, r))
            print(json.dumps({"q": q, "reply": r, "route": tr.get("route"), "source": tr.get("source"),
                              "attempts": tr.get("attempts"), "perf": tr.get("perf")}, ensure_ascii=False))

    def test_served_like_the_pi(self):
        """The exact Pi command line in a fresh process: no torch, socket 600, health check passes."""
        d = tempfile.mkdtemp()
        sock = Path(d) / "hgaim.sock"
        env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "HGAI_KERNEL_DIR": KDIR}
        env.pop("HGAI_NO_TORCH", None)  # the serve command must set it itself
        p = subprocess.Popen([sys.executable, "-u", str(BASE / "run_hgai11.py"), "serve", "--checkpoint", REAL,
                              "--backend", "numpy", "--int8", "--neural", "on", "--threads", "1", "--socket", str(sock),
                              "--socket-mode", "600", "--soft-memory-mb", "220", "--max-seconds", "8",
                              "--max-new-tokens", "64", "--request-timeout", "25"],
                             env=env, stderr=subprocess.PIPE, text=True)
        try:
            for _ in range(120):
                if sock.exists():
                    break
                time.sleep(0.25)
            self.assertEqual(stat.S_IMODE(sock.stat().st_mode), 0o600)
            r = subprocess.run([sys.executable, str(BASE / "run_hgai11.py"), "healthcheck", "--socket", str(sock),
                                "--format", "json", "--timeout", "30", "--fast-seconds", "2", "--max-rss-mb", "300",
                                "--forbid-torch", "--expect", "12*12는?=144", "--expect", "Gunsaw 개발자는 누구야?=Orsoniks",
                                "--open-question", "오늘 저녁 뭐 먹을까?", "--open-question", "该怎么开始学编程？"],
                               capture_output=True, text=True, timeout=200)
            print(r.stdout)
            js = json.loads(r.stdout)
            self.assertTrue(js["ok"], js)
            self.assertFalse(js["torch_loaded"])
        finally:
            p.terminate()
            p.wait(20)
            print(p.stderr.read()[-2000:])

    def test_int8_greedy_matches_fp32_on_real_prompts(self):
        from hgai11.chat_format import encode_dialogue
        from hgai11.langs import system_prompt
        lm8, lm32 = self.e.model, NumpyLM(REAL, weights="fp32")
        total = hits = 0
        for lang, q in (("ko", "오늘 기분이 어때?"), ("en", "What is your favorite food?"), ("ja", "猫は好き？")):
            toks, _ = encode_dialogue(self.e.tok, [{"role": "user", "content": q}], system=system_prompt(lang, "pi-ml"),
                                      add_generation_prompt=True)
            a = lm8.generate(toks, self.e.stop, max_new_tokens=16, temperature=0)
            b = lm32.generate(toks, self.e.stop, max_new_tokens=16, temperature=0)
            n = min(len(a), len(b))
            hits += sum(x == y for x, y in zip(a[:n], b[:n]))
            total += max(len(a), len(b), 1)
        self.assertGreaterEqual(hits / total, 0.9)


if __name__ == "__main__":
    unittest.main()
