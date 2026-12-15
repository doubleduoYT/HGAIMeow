"""Runtime tests: numpy backend, reply checks, socket server, Pi deploy scripts.

    python -m unittest test_v11_runtime
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
TMP = Path(tempfile.mkdtemp(prefix="hgai11_rt_"))


def _tiny_npz():
    """A small random-weight model exported to .pt and .npz (shared by the tests)."""
    if (TMP / "m.npz").exists():
        return TMP / "m.pt", TMP / "m.npz"
    import torch

    from hgai11.model import HGAILM, make_config
    from hgai11.npmodel import export_npz
    from hgai11.tokenizer import Tokenizer, train_tokenizer
    from hgai11.train import save_checkpoint
    texts = [l for l in (BASE / "train.txt").read_text(encoding="utf-8").splitlines() if l.strip()][:3000]
    spm = train_tokenizer(texts, TMP / "spm", vocab_size=1500)
    tok = Tokenizer(spm)
    torch.manual_seed(0)
    m = HGAILM(make_config("tiny", tok.vocab_size, block_size=128, n_layer=2)).eval()
    save_checkpoint(TMP / "m.pt", m, tok, 10, {"mode": "sft", "best_val": 3.0})
    export_npz(TMP / "m.pt", TMP / "m.npz", quant="int8")
    return TMP / "m.pt", TMP / "m.npz"


class NumpyBackendTests(unittest.TestCase):
    def test_parity_with_torch(self):
        import numpy as np
        import torch

        from hgai11.generate import generate
        from hgai11.npmodel import NpKVCache, NumpyLM, export_npz
        from hgai11.train import load_checkpoint
        pt, _ = _tiny_npz()
        model, tok, _ = load_checkpoint(pt)
        ids = tok.encode("안녕 고양이야 오늘 날씨가 좋다")
        with torch.no_grad():
            ref = model(torch.tensor([ids]))[0][0, -1].numpy()
        export_npz(pt, TMP / "f32.npz", quant="fp32")
        for path, tol in ((TMP / "f32.npz", 1e-4), (TMP / "m.npz", 0.1)):
            for weights in ("fp32", "int8"):
                nm = NumpyLM(path, weights=weights)
                cache = NpKVCache(nm.cfg.n_layer)
                nm.forward(ids[:3], cache)
                out = nm.forward(ids[3:], cache)       # incremental == full sequence
                self.assertLess(float(np.abs(out - ref).max()), tol, (path.name, weights))
        nm = NumpyLM(TMP / "f32.npz")
        self.assertEqual(generate(model, ids, set(), max_new_tokens=12, temperature=0),
                         nm.generate(ids, set(), max_new_tokens=12, temperature=0))

    def test_stays_float32_and_respects_deadline(self):
        import time as _t

        import numpy as np

        from hgai11.npmodel import NpKVCache, NumpyLM
        _, npz = _tiny_npz()
        nm = NumpyLM(npz)
        cache = NpKVCache(nm.cfg.n_layer)
        self.assertEqual(nm.forward([5, 6, 7], cache).dtype, np.float32)  # float64 creep made decode 6x slower
        out = nm.generate([5, 6, 7], set(), max_new_tokens=100, temperature=0, deadline=_t.monotonic() - 1)
        self.assertEqual(out, [])

    def test_engine_time_budget_falls_back(self):
        from hgai11.engine import HGAIEngineV11
        _, npz = _tiny_npz()
        eng = HGAIEngineV11(npz, neural="on", backend="numpy", max_seconds=1e-6)
        tr = {}
        eng.reply("심심한데 뭐 하고 놀까?", trace=tr)
        self.assertTrue(tr["route"].startswith("fallback"), tr)
        self.assertIn("time_budget", tr["attempts"][-1]["reasons"])

    def test_int8_file_is_small(self):
        pt, npz = _tiny_npz()
        self.assertLess(npz.stat().st_size, 0.4 * pt.stat().st_size)


class CheckTests(unittest.TestCase):
    """Cases taken from the GitHub run 1-3 question reports."""
    BAD = [
        ("주말에 뭐 하면 좋을까?", "짧게라도 산책하거나 산책하거나, 오늘은 무리하지 말고, 내일은 무리하지 말고 ;w;", "free"),
        ("태양계에서 가장 큰 행성은?", "속상하겠다냥. 무슨 일인지 천천히 말해줘냥.", "free"),
        ("대한민국의 수도는 어디야?", "가능하다냥! 바삭한 말이다냥 :3냥", "free"),
        ("요즘 잠이 잘 안 와", "잠이은 꿈 준비 중 골라라냥 ;w;", "free"),
        ("TCP랑 UDP는 뭐가 달라?", "TCP는 연결과 순서, 재전송을 관리해 신뢰성을 높이고 UDP는 연결과 순서, 재전송을 관리해 신뢰성 있는 안전장치다냥", "exact"),
        ("Gunsaw 개발자는 누구야?", "Gunsaw는 Gunsaw를 개발한 사람은 Orsoniks다냥.", "source"),
        ("I had a rough day.", "I runn't in my reference system, meow.", "free"),
        ("심심한데 뭐 하고 놀까?", "괜찮아질 거다냥!", "free"),
        ("어제 축구 경기 누가 이겼어?", "나는 최신 소식을 실시간으로 알 수 없다냥. 나는 최신 소식을 실시간으로 알 수 없다냥.", "free"),
        ("나 고양이 키워", "고양이이다냥 오늘은 고양이다냥", "free"),
        ("느긋한 거 좋아해", "너무 늦지만 않으면 조금씩만 해도 배고프다냥", "free"),
        ("세종대왕은 어떤 일을 했어?", "마지막 나는 덥듀가 직접 만든 작은 Transformer 플랫폼이다냥.", "free"),
    ]
    GOOD = [
        ("오늘 너무 힘들었어", "많이 힘들었구나냥...", "free"),
        ("시험 망한 것 같아", "아직 완전히 망한 건 아니다냥 그래도 결과 나오기 전까지 너무 자책하지 말자냥 ;w;", "exact"),
        ("코딩 공부 어떻게 시작하면 좋을까?", "코딩 공부는 시작이 제일 어렵다냥 딱 5분만 해보고 쉬어도 된다냥", "free"),
        ("내일 로또 번호 알려줘", "그건 확실한 근거가 없어서 지어내지 않을게다냥", "free"),
        ("배고파", "배고프면 굶지 마라냥 맛있는 거 먹어라냥", "exact"),
        ("너 다른 AI 쓰는 거야?", "나는 HG Company에서 태어난 작은 AI다냥. 한국어로 대화하는 고양이 AI다냥", "free"),
        ("가을 좋아해?", "가을은 선선해서 산책하기 좋다냥", "free"),
        ("심심한데 뭐 하고 놀까?", "뭐 하고 놀 거냐냥? 나도 같이 하자냥!", "free"),
    ]

    def test_bad_replies_fail(self):
        from hgai11.checks import check_reply
        for q, a, kind in self.BAD:
            cards = ["- TCP는 연결과 순서, 재전송을 관리해 신뢰성을 높이고 UDP는 그런 보장을 줄여 지연을 낮춘다"] if kind == "exact" else \
                (["[Gunsaw] Gunsaw를 개발한 사람은 Orsoniks다."] if kind == "source" else [])
            res = check_reply(q, a, cards=cards, kind=kind)
            self.assertFalse(res.ok, f"should fail: {q} -> {a}")

    def test_good_replies_pass(self):
        from hgai11.checks import check_reply
        for q, a, kind in self.GOOD:
            cards = ["- 속상하겠다 그래도 결과 나오기 전까지 너무 자책하지 말자"] if q.startswith("시험") else \
                (["- 배고프면 굶지 말고 맛있는 거 먹어라"] if q == "배고파" else [])
            res = check_reply(q, a, cards=cards, kind=kind)
            self.assertTrue(res.ok, f"should pass: {q} -> {a}: {res.reasons}")

    def test_low_confidence(self):
        from hgai11.checks import check_reply
        self.assertIn("low_confidence", check_reply("배고파", "밥 먹자냥", logprob=-3.0).reasons)


class KnowledgeAndDataTests(unittest.TestCase):
    def test_knowledge_matches_and_rejects(self):
        from hgai11.knowledge import KnowledgeIndex
        k = KnowledgeIndex()
        for q, want in [("한국의 수도는?", "서울"), ("우리나라 수도 알려줘", "서울"), ("태양계에서 제일 큰 행성 뭐야", "목성"),
                        ("태양계에서 제일 작은 행성은?", "수성"), ("1차 세계대전 언제야", "1914"),
                        ("재귀함수가 뭐야", "재귀"), ("What's the biggest planet?", "Jupiter")]:
            hit = k.best(q)
            self.assertIsNotNone(hit, q)
            self.assertIn(want, hit.card.answer, q)
        for q in ("오늘 너무 힘들었어", "수도꼭지가 고장났어", "Gunsaw 개발자는 누구야?", "고양이 키우고 싶어", "배고파"):
            self.assertIsNone(k.best(q), q)

    def test_engine_answers_knowledge_without_model(self):
        from hgai11.engine import HGAIEngineV11
        e = HGAIEngineV11(None, seed=1)
        tr = {}
        self.assertIn("서울", e.reply("대한민국의 수도는 어디야?", trace=tr))
        # Reviewed cards are answered as written (no model, no v10) and counted as knowledge.
        self.assertEqual((tr["route"], tr["detail"], tr["source"]), ("knowledge", "card-knowledge", "knowledge"))
        tr = {}
        self.assertIn("Orsoniks", e.reply("Gunsaw 개발자는 누구야?", trace=tr))
        self.assertEqual((tr["route"], tr["detail"]), ("knowledge", "card-source"))

    def test_small_family_is_not_oversampled(self):
        from hgai11.sft_data import mix_weights
        train = [{"source": "external-ko"}] * 3 + [{"source": "external-en"}] * 4000 + [{"source": "dialogue"}] * 500
        w = mix_weights(train, {"dialogue": 0.5, "external-ko": 0.3, "external-en": 0.2})
        self.assertLessEqual(w["external-ko"], 8 * 3 / 4503 + 1e-3)   # was 0.3: 3 examples repeated ~100x more
        self.assertAlmostEqual(sum(w.values()), 1.0, places=3)

    def test_sft_balance(self):
        from hgai11.sft_data import build_sft
        train, val, stats, info = build_sft(seed=2, with_stats=True)
        self.assertLessEqual(info["after"]["max_sentence_repeats"], 6)
        self.assertLess(info["after"]["emoticon_share"], 0.05)
        self.assertAlmostEqual(sum(info["mix"].values()), 1.0, places=2)
        self.assertGreater(stats.get("knowledge-grounded", 0), 0)
        self.assertTrue(all("family" in e for e in train))
        finals = {}
        for e in train:
            if e["source"] not in ("dialogue", "reviewed"):
                key = e["messages"][-1]["content"]
                finals[key] = finals.get(key, 0) + 1
        self.assertLessEqual(max(finals.values()), 4)


def _run_without_torch(args, **kw):
    code = ("import sys,runpy; sys.modules['torch']=None; sys.argv=['run_hgai11.py']+" + repr(args) +
            "; runpy.run_path('run_hgai11.py', run_name='__main__')")
    return subprocess.Popen([sys.executable, "-c", code], cwd=BASE, **kw)


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, npz = _tiny_npz()
        cls.sock = TMP / "s.sock"
        cls.proc = _run_without_torch(["serve", "--checkpoint", str(npz), "--socket", str(cls.sock), "--int8",
                                       "--neural", "on", "--seed", "1"],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        for _ in range(200):
            if cls.sock.exists():
                break
            time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        cls.proc.wait(10)
        cls.proc.stderr.close()

    def test_framings_match_request(self):
        from hgai11.server import request
        self.assertTrue(self.sock.exists(), self.proc.stderr.read1().decode() if self.proc.poll() is not None else "")
        plain = request(self.sock, "12*12는?", fmt="plain").decode()
        self.assertIn("144", plain)
        self.assertFalse(plain.endswith("\n"))
        line = request(self.sock, "12*12는?", fmt="line").decode()
        self.assertTrue(line.endswith("\n") and "144" in line)
        js = json.loads(request(self.sock, "12*12는?", fmt="json").decode())
        self.assertTrue(js["ok"])
        for k in ("reply", "response", "answer", "text"):
            self.assertIn("144", js[k])
        raw = request(self.sock, "12*12는?", fmt="length")
        self.assertEqual(int.from_bytes(raw[:4], "big"), len(raw) - 4)

    def test_sessions_and_control(self):
        from hgai11.server import request
        request(self.sock, "내 이름은 나비야", fmt="json", extra={"user_id": "A"})
        a = json.loads(request(self.sock, "내 이름 기억해?", fmt="json", extra={"user_id": "A"}).decode())
        b = json.loads(request(self.sock, "내 이름 기억해?", fmt="json", extra={"user_id": "B"}).decode())
        self.assertIn("나비", a["reply"])
        self.assertNotIn("나비", b["reply"])
        self.assertEqual(json.loads(request(self.sock, "", fmt="json", extra={"cmd": "ping"}).decode())["reply"], "pong")

    def test_runs_without_torch_and_falls_back_to_v10(self):
        from hgai11.server import request
        info = json.loads(request(self.sock, "", fmt="json", extra={"cmd": "info"}).decode())["info"]
        self.assertEqual(info["backend"], "numpy")
        self.assertEqual(info["fallback"], "v10")
        # A random-weight model never passes the checks: the v10 engine answers.
        js = json.loads(request(self.sock, "Gunsaw 개발자는 누구야?", fmt="json").decode())
        self.assertIn("Orsoniks", js["reply"])
        self.assertEqual((js["route"], js["source"]), ("knowledge", "knowledge"))  # reviewed card, no model
        js = json.loads(request(self.sock, "오늘 저녁에 뭐 하면 좋을까?", fmt="json").decode())
        self.assertTrue(js["reply"].strip())
        self.assertTrue(js["route"].startswith("fallback"), js)

    def test_healthcheck_cli(self):
        r = subprocess.run([sys.executable, "run_hgai11.py", "healthcheck", "--socket", str(self.sock)],
                           cwd=BASE, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(json.loads(r.stdout)["ok"])


class DeployScriptTests(unittest.TestCase):
    """Run the Pi scripts in a sandbox: fake systemctl, fake health check."""

    def setUp(self):
        _, npz = _tiny_npz()
        self.root = Path(tempfile.mkdtemp(prefix="pi_", dir=TMP))
        bin_ = self.root / "bin"
        bin_.mkdir()
        (bin_ / "systemctl").write_text('#!/bin/bash\necho "$*" >> "$HGAIM_ROOT/systemctl.log"\n'
                                        '[ -f "$HGAIM_ROOT/fail_start_$2" ] && [ "$1" = start ] && exit 1\nexit 0\n')
        (bin_ / "health").write_text('#!/bin/bash\n[ -f "$HGAIM_ROOT/healthy" ]\n')
        for f in bin_.iterdir():
            f.chmod(0o755)
        self.env = dict(os.environ, HGAIM_ROOT=str(self.root), SYSTEMCTL=str(bin_ / "systemctl"),
                        HEALTHCHECK_CMD=str(bin_ / "health"), HEALTH_RETRY_SLEEP="0", PYTHON=sys.executable,
                        HGAIM_UNIT_DIR=str(self.root / "units"))
        r = self.sh("install_v11.sh", "--model", str(npz), "--skip-apt", "--user", "tester")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        conf = self.root / "etc/hgaim-v11.conf"
        conf.write_text(conf.read_text().replace("/home/doubleduo/bot/hgaim.sock", str(self.root / "live.sock")))

    def sh(self, script, *args):
        return subprocess.run(["bash", str(BASE / "deploy/pi" / script), *args], env=self.env,
                              capture_output=True, text=True, timeout=120)

    def calls(self):
        p = self.root / "systemctl.log"
        return p.read_text().splitlines() if p.exists() else []

    def state(self):
        return (self.root / "var/lib/hgaim-v11/state").read_text().strip()

    def test_install_layout(self):
        app = self.root / "opt/hgaim-v11"
        self.assertTrue((app / "current/run_hgai11.py").exists())
        self.assertTrue((app / "models/current.npz").exists())
        unit = (self.root / "units/hgaim-v11.service").read_text()
        self.assertIn("User=tester", unit)
        self.assertIn("MemoryMax=", unit)
        self.assertIn("daemon-reload", self.calls())
        self.assertFalse(any(c.startswith(("start", "stop", "enable")) for c in self.calls()), "install must not switch")

    def test_switch_refuses_unapproved_model(self):
        r = self.sh("switch_to_v11.sh")
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertFalse(any(c.startswith("stop") for c in self.calls()))

    def test_switch_then_watchdog_rollback(self):
        (self.root / "healthy").touch()
        r = self.sh("switch_to_v11.sh", "--allow-unapproved")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.state(), "v11")
        self.assertIn("stop hgaim.service", self.calls())
        self.assertIn("start hgaim-v11.service", self.calls())
        (self.root / "healthy").unlink()
        for _ in range(3):
            self.sh("watchdog.sh")
        self.assertEqual(self.state(), "rolled-back")
        self.assertEqual(self.calls()[-1], "start hgaim.service")

    def test_failed_switch_rolls_back(self):
        r = self.sh("switch_to_v11.sh", "--allow-unapproved")  # never healthy
        self.assertEqual(r.returncode, 1)
        self.assertEqual(self.state(), "rolled-back")
        self.assertIn("start hgaim.service", self.calls())


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


class ColabAndReleaseTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(BASE / "scripts"))
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        sys.path.remove(str(BASE / "scripts"))

    def test_release_refuses_existing_tag(self):
        import github_release as gr
        f = self.tmp / "m.npz"
        f.write_bytes(b"x")
        calls = []

        def fake(method, url, token, **kw):
            calls.append((method, url))
            return (200, {}) if "v11.0.0-github-run2" in url else (404, b"")
        old = gr._call
        gr._call = fake
        try:
            with self.assertRaises(gr.ReleaseError):
                gr.create("o/r", "v11.0.0-github-run2", [f], token="t")
            self.assertFalse([c for c in calls if c[0] == "POST"], "nothing may be created or uploaded")
            plan = gr.create("o/r", "v11.9.9-new", [f], token="t", dry_run=True)
            self.assertTrue(plan["prerelease"])
            self.assertIn("SHA256SUMS", [x["name"] for x in plan["assets"]])
        finally:
            gr._call = old

    def test_pipeline_guards_settings(self):
        import colab_train as ct
        p = ct.Pipeline(ct.parse(["--work", str(self.tmp), "--preset", "tiny"]))
        p.mark("pack", {"result": {}})
        with self.assertRaises(SystemExit):
            ct.Pipeline(ct.parse(["--work", str(self.tmp), "--preset", "pi"]))
        again = ct.Pipeline(ct.parse(["--work", str(self.tmp), "--preset", "tiny"]))
        self.assertTrue(again.done("pack"))
        self.assertIn("release", ct.parse(["--work", "x", "--stages", "eval", "--release-tag", "t"]).stages)


if __name__ == "__main__":
    unittest.main()
