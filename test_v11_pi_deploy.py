"""Experimental Pi installer/updater, run in a sandbox (no root, no real systemd).

A fake `systemctl` starts the server named in the experimental drop-in (the real
run_hgai11.py serve with a tiny model) or, without it, a stand-in "old" server.
Covered: socket mode 600 kept, successful switch, rollback after a failed health
check (old configuration restored byte for byte, old server back), reinstall after
a failed attempt (stale staging and failed dirs), lock contention with another
deployment or the production updater, and the updater's release selection,
hash pinning and failure memory.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

FAKE_SYSTEMCTL = r'''#!/usr/bin/env python3
import json, os, shlex, signal, subprocess, sys, time
from pathlib import Path
S = Path(os.environ["FAKE_STATE"]); S.mkdir(exist_ok=True)
svc = os.environ["HGAIM_SERVICE"]; drop = Path(os.environ["HGAIM_DROPIN_DIR"])
args = [a for a in sys.argv[1:] if a not in ("--quiet", "--no-pager")]
with open(S / "calls.log", "a") as f: f.write(" ".join(args) + "\n")
def pid():
    p = S / "pid"
    if not p.exists(): return None
    n = int(p.read_text())
    try: os.kill(n, 0); return n
    except OSError: return None
def stop():
    n = pid()
    if n:
        os.kill(n, signal.SIGTERM)
        for _ in range(100):
            try: os.kill(n, 0); time.sleep(0.1)
            except OSError: break
    sock = Path(os.environ["HGAIM_SOCKET"])
    if sock.exists(): sock.unlink()
def start():
    env = dict(os.environ); cmd = None
    for f in sorted(drop.glob("*.conf")) if drop.exists() else []:
        for line in f.read_text().splitlines():
            if line.startswith("Environment="):
                env.update(dict(kv.split("=", 1) for kv in shlex.split(line[12:])))
            if line.startswith("ExecStart=") and line[10:].strip():
                cmd = shlex.split(line[10:])
    if cmd is None:
        cmd = [sys.executable, os.environ["FAKE_OLD_SERVER"], os.environ["HGAIM_SOCKET"], os.environ.get("FAKE_OLD_MODE", "600")]
    log = open(S / "service.log", "a")
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log, start_new_session=True)
    (S / "pid").write_text(str(p.pid))
    (S / "cmd").write_text(json.dumps(cmd))
a = args[0]
if a == "is-active":
    unit = args[1]
    if unit == svc: sys.exit(0 if pid() else 3)
    sys.exit(0 if unit in os.environ.get("FAKE_ACTIVE_UNITS", "").split(",") else 3)
def effective(key):
    val = ""
    for f in sorted(drop.glob("*.conf")) if drop.exists() else []:
        for line in f.read_text().splitlines():
            if line.startswith(key + "="):
                val = line[len(key) + 1:]
    return val
if a == "show":
    prop = args[args.index("-p") + 1]
    ex = effective("ExecStart")
    print({"User": os.environ["HGAIM_USER"], "MemoryCurrent": "50000000", "MainPID": str(pid() or 0),
           "ExecStart": "{ path=x ; argv[]=" + ex + " ; }" if ex else ""}.get(prop, "")); sys.exit(0)
if a == "cat": print("# fake unit " + svc); sys.exit(0)
if a == "daemon-reload": sys.exit(0)
if a in ("restart", "start"): stop(); start(); sys.exit(0)
if a == "stop": stop(); sys.exit(0)
sys.exit(0)
'''

OLD_SERVER = r'''import os, socket, sys, signal
path, mode = sys.argv[1], int(sys.argv[2], 8)
if os.path.exists(path): os.unlink(path)
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.bind(path); os.chmod(path, mode); s.listen(4)
signal.signal(signal.SIGTERM, lambda *_: (os.unlink(path) if os.path.exists(path) else None, sys.exit(0)))
while True:
    c, _ = s.accept(); c.recv(65536); c.sendall("v10-old-server".encode()); c.close()
'''

RUNTIME_FILES = ["run_hgai11.py", "hgai11", "hgai_core.py", "hgaim_v14_client.py", "hgaim_v15_client.py",
                 "hgaim_v16_client.py", "hgaim_v16_grounded.py", "nyang_style_v14.py", "build_dataset.py", "train.txt",
                 "train_en.txt", "train_v10_extra.txt", "knowledge.json", "game_facts_v13.json", "personality.json",
                 "data/identity", "data/knowledge", "data/ml"]


def tiny_model(path: Path):
    from hgai11.tokenizer import train_tokenizer
    from test_v11_pi import tiny_npz
    import numpy as np
    texts = ["안녕 고양이 HGAIM 이다냥", "hello cat meow", "你好 喵", "こんにちは にゃ", "привет мяу", "hola miau", "olá miau"] * 50
    train_tokenizer(texts, path.parent / "tok", vocab_size=420)
    proto = (path.parent / "tok.model").read_bytes()
    from hgai11.tokenizer import Tokenizer
    tiny_npz(path, vocab=Tokenizer(model_proto=proto).vocab_size, block=512)
    z = dict(np.load(path))
    z["tokenizer"] = np.frombuffer(proto, np.uint8)
    with open(path, "wb") as f:
        np.savez(f, **z)


def make_bundle(root: Path, tag: str, model: Path, broken_health=False) -> Path:
    b = root / f"bundle-{tag}"
    b.mkdir()
    for f in RUNTIME_FILES:
        src = BASE / f
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, b / f)
    shutil.copy2(model, b / "hgai11_int8.npz")
    shutil.copy2(BASE / "deploy/pi/install_experimental.sh", b / "install.sh")
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    (b / "RELEASE.json").write_text(json.dumps({
        "tag": tag, "channel": "experimental", "model_sha256": sha,
        "checkpoint": {"step": 1, "mode": "sft", "profile": "pi-ml"},
        "authorization": {"experimental_approved": True, "production_approved": False}}))
    if broken_health:  # a runtime whose arithmetic is wrong: the health check must catch it
        p = b / "hgai11/arith.py"
        p.write_text(p.read_text() + "\n\ndef calc_text(v):\n    return '계산하면 0다냥'\n")
        core = b / "hgai_core.py"
        core.write_text(core.read_text().replace("def calculator_reply(", "def _real_calculator_reply(", 1)
                        + "\n\ndef calculator_reply(q):\n    return None\n")
    files = sorted(p for p in b.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    with open(b / "SHA256SUMS", "w") as f:
        for p in files:
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(b)}\n")
    return b


@unittest.skipUnless(shutil.which("flock") and shutil.which("bash"), "needs bash + flock")
class Installer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix="hgaim-deploy-"))
        cls.model = cls.root / "model" / "hgai11_int8.npz"
        cls.model.parent.mkdir()
        tiny_model(cls.model)

    def setUp(self):
        self.t = Path(tempfile.mkdtemp(dir=self.root))
        self.bin = self.t / "bin"
        self.bin.mkdir()
        sc = self.bin / "systemctl"
        sc.write_text(FAKE_SYSTEMCTL)
        sc.chmod(0o755)
        (self.t / "old_server.py").write_text(OLD_SERVER)
        self.sock = self.t / "bot/hgaimeow-v10-preview/hgaim.sock"
        self.sock.parent.mkdir(parents=True)
        self.drop = self.t / "systemd/hgaim.service.d"
        self.drop.mkdir(parents=True)
        # an unrelated existing drop-in that must survive untouched
        (self.drop / "10-memory.conf").write_text("[Service]\nMemoryMax=400M\n")
        (self.drop / "99-experimental-25k.conf").write_text("[Service]\n# legacy v1 drop-in\n")
        # the live server's hand-made override (same name the installer now uses)
        (self.drop / "99-hgaim-experimental.conf").write_text("[Service]\n# live rt2 override (local patch)\n")
        (self.drop / "90-hgaim-experimental.conf").write_text("[Service]\n# rt2 installer drop-in\n")
        # the legacy drop-in would start the model; for the "old" service it is a comment only
        meminfo = self.t / "meminfo"
        meminfo.write_text("MemAvailable:     300000 kB\n")
        import getpass
        self.env = os.environ | {
            "PATH": f"{self.bin}:{os.environ['PATH']}", "SYSTEMCTL": str(sc), "FAKE_STATE": str(self.t / "fake"),
            "FAKE_OLD_SERVER": str(self.t / "old_server.py"), "FAKE_OLD_MODE": "600",
            "HGAIM_SERVICE": "hgaim.service", "HGAIM_USER": getpass.getuser(), "HGAIM_BASE": str(self.t / "bot"),
            "HGAIM_SOCKET": str(self.sock), "HGAIM_PY": sys.executable, "HGAIM_DROPIN_DIR": str(self.drop),
            "HGAIM_STATE": str(self.t / "state"), "HGAIM_LOCK": str(self.t / "deploy.lock"),
            "HGAIM_BUSY_FLAG": str(self.t / "busy"), "HGAIM_REQUIRE_ROOT": "0", "HGAIM_RUNAS": "env",
            "HGAIM_MEMINFO": str(meminfo), "HGAIM_START_WAIT": "60", "HGAIM_FAST_SECONDS": "5",
            "HGAIM_SYS_PY": sys.executable}
        self.env.pop("HGAI_NO_TORCH", None)
        subprocess.run([str(sc), "start", "hgaim.service"], env=self.env, check=True)
        for _ in range(50):
            if self.sock.exists():
                break
            time.sleep(0.1)
        self.before = {p.name: p.read_bytes() for p in self.drop.iterdir()}

    def tearDown(self):
        subprocess.run([str(self.bin / "systemctl"), "stop", "hgaim.service"], env=self.env)

    def install(self, bundle, extra=None):
        return subprocess.run(["bash", str(bundle / "install.sh"), "--experimental"], env=self.env | (extra or {}),
                              capture_output=True, text=True, timeout=600)

    def ask(self, q="12*12"):
        from hgai11.server import request
        return request(self.sock, q, timeout=30).decode()

    def test_success_keeps_socket_600_and_backs_up(self):
        b = make_bundle(self.t, "v11-pi-ml-25k-experimental-49477336808-rt2", self.model)
        r = self.install(b)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(stat.S_IMODE(self.sock.stat().st_mode), 0o600)
        self.assertIn("144", self.ask())
        dest = self.t / "bot/hgaim-experimental-v11-pi-ml-25k-experimental-49477336808-rt2"
        conf = (self.drop / "99-hgaim-experimental.conf").read_text()
        self.assertIn(f"WorkingDirectory={dest}", conf)
        self.assertIn("--socket-mode 600", conf)
        self.assertIn("HGAI_NO_TORCH=1", conf)
        self.assertFalse((self.drop / "99-experimental-25k.conf").exists())       # legacy drop-in replaced
        self.assertFalse((self.drop / "90-hgaim-experimental.conf").exists())     # rt2 drop-in replaced
        self.assertIn("--max-new-tokens 256 --request-timeout 90 --max-prompt-tokens 320 --min-reply-tokens 128 "
                      "--prefill-seconds 12 --keep-user-turns", conf)     # RT2.2 context budget
        health = json.loads((self.t / "state/health-v11-pi-ml-25k-experimental-49477336808-rt2.json").read_text())
        self.assertEqual(len(health["context_probe"]["turns"]), 4)          # the long-conversation probe ran
        self.assertFalse((self.t / "state/pending-switch").exists())
        info = json.loads((self.t / "state/info-v11-pi-ml-25k-experimental-49477336808-rt2.json").read_text())
        self.assertEqual(info["stream_check"]["finish_reason"], "stop")
        self.assertEqual((self.drop / "10-memory.conf").read_bytes(), self.before["10-memory.conf"])
        backups = list((self.t / "state").glob("backup-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual({p.name for p in (backups[0] / "dropins").iterdir()}, set(self.before))
        health = json.loads((self.t / "state/health-v11-pi-ml-25k-experimental-49477336808-rt2.json").read_text())
        self.assertTrue(health["ok"])
        self.assertFalse(health["torch_loaded"])
        self.assertEqual((self.t / "state/current-tag").read_text().strip(), "v11-pi-ml-25k-experimental-49477336808-rt2")
        self.assertFalse((self.t / "busy").exists())
        # running it again is a no-op
        r = self.install(b)
        self.assertEqual(r.returncode, 0)
        self.assertIn("already the active", r.stdout)

    def test_failed_health_rolls_back_exactly_and_reinstall_works(self):
        tag = "v11-pi-ml-25k-experimental-49477336808-rt3"
        bad = make_bundle(self.t, tag, self.model, broken_health=True)
        r = self.install(bad)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("previous service configuration restored", r.stdout)
        self.assertEqual({p.name: p.read_bytes() for p in self.drop.iterdir()}, self.before)  # byte for byte
        self.assertEqual(self.ask(), "v10-old-server")                                      # old server back
        self.assertEqual(stat.S_IMODE(self.sock.stat().st_mode), 0o600)
        self.assertTrue((self.t / f"state/failed-{tag}.json").exists())
        self.assertFalse((self.t / "busy").exists())
        # A stale staging dir from a crash and the failed dir must not block a fixed bundle with the same tag.
        (self.t / f"bot/hgaim-experimental-{tag}.staging.999").mkdir()
        shutil.rmtree(bad)
        good = make_bundle(self.t, tag, self.model)
        r = self.install(good)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("144", self.ask())
        self.assertFalse((self.t / f"bot/hgaim-experimental-{tag}.staging.999").exists())
        self.assertEqual(len(list((self.t / "bot").glob(f"hgaim-experimental-{tag}.failed-*"))), 1)
        self.assertFalse((self.t / f"state/failed-{tag}.json").exists())

    def test_later_dropin_overriding_execstart_is_detected(self):
        (self.drop / "zz-local.conf").write_text("[Service]\nExecStart=\nExecStart=/usr/bin/false\n# hand edit\n")
        # the old service keeps running from its own process; only the effective unit changes
        self.before = {p.name: p.read_bytes() for p in self.drop.iterdir()}
        b = make_bundle(self.t, "v11-pi-ml-25k-experimental-49477336808-rt8", self.model)
        r = self.install(b)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("effective ExecStart is not the new release", r.stderr)
        self.assertEqual({p.name: p.read_bytes() for p in self.drop.iterdir()}, self.before)

    def test_interrupted_install_is_restored_first(self):
        tag = "v11-pi-ml-25k-experimental-49477336808-rt11"
        bk = self.t / "state/backup-interrupted"
        (bk / "dropins").mkdir(parents=True)
        for name, data in self.before.items():
            (bk / "dropins" / name).write_bytes(data)
        # what a kill right after the switch leaves behind: new drop-in in place, legacy ones gone
        (self.drop / "99-experimental-25k.conf").unlink()
        (self.drop / "99-hgaim-experimental.conf").write_text("[Service]\n# half-installed\n")
        (self.t / "state/pending-switch").write_text(f"v11-pi-ml-x-rt0 {bk}\n")
        b = make_bundle(self.t, tag, self.model)
        r = self.install(b)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("interrupted install", r.stdout)
        self.assertTrue((self.t / "state/failed-v11-pi-ml-x-rt0.json").exists())
        backups = sorted((self.t / "state").glob("backup-2*"))
        self.assertEqual(len(backups), 1)  # the new install backed up the restored configuration
        self.assertEqual({p.name: p.read_bytes() for p in (backups[0] / "dropins").iterdir()}, self.before)
        self.assertIn("144", self.ask())

    def test_lock_and_production_updater_block_without_changes(self):
        b = make_bundle(self.t, "v11-pi-ml-25k-experimental-49477336808-rt4", self.model)
        holder = subprocess.Popen(["flock", str(self.t / "deploy.lock"), "sleep", "30"])
        time.sleep(0.3)
        try:
            r = self.install(b)
        finally:
            holder.kill()
        self.assertEqual(r.returncode, 75, r.stderr)
        r = self.install(b, {"FAKE_ACTIVE_UNITS": "hgaim-autoupdate.service"})
        self.assertEqual(r.returncode, 75, r.stderr)
        self.assertEqual({p.name: p.read_bytes() for p in self.drop.iterdir()}, self.before)
        self.assertEqual(self.ask(), "v10-old-server")
        self.assertFalse((self.t / "busy").exists())

    def test_tampered_bundle_and_wrong_model_refused(self):
        b = make_bundle(self.t, "v11-pi-ml-25k-experimental-49477336808-rt5", self.model)
        (b / "hgai11/engine.py").write_text("# tampered\n")
        r = self.install(b)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("checksum", r.stderr)
        b2 = make_bundle(self.t, "v11-pi-ml-25k-experimental-49477336808-rt6", self.model)
        r = self.install(b2, {"HGAIM_PINNED_MODEL_SHA256": "0" * 64})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not the authorized", r.stderr)
        self.assertEqual({p.name: p.read_bytes() for p in self.drop.iterdir()}, self.before)

    def test_unexpected_socket_mode_refused(self):
        os.chmod(self.sock, 0o640)
        b = make_bundle(self.t, "v11-pi-ml-25k-experimental-49477336808-rt7", self.model)
        r = self.install(b)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unexpected socket mode 640", r.stderr)

    def _fake_github(self, tag, broken_health=False):
        """A release served from disk, plus a curl stub and the pointer that names it."""
        rel = self.t / ("rel-" + tag)
        rel.mkdir()
        b = make_bundle(self.t, tag, self.model, broken_health=broken_health)
        with tarfile.open(rel / "hgaim-experimental.tar.gz", "w:gz") as tf:
            for p in b.iterdir():
                tf.add(p, arcname=p.name)
        digest = hashlib.sha256((rel / "hgaim-experimental.tar.gz").read_bytes()).hexdigest()
        (rel / "SHA256SUMS").write_text(f"{digest}  hgaim-experimental.tar.gz\n")
        (rel / "release.json").write_text(json.dumps({"tag_name": tag, "draft": False, "assets": [
            {"name": "hgaim-experimental.tar.gz", "browser_download_url": f"file://{rel}/hgaim-experimental.tar.gz"},
            {"name": "SHA256SUMS", "browser_download_url": f"file://{rel}/SHA256SUMS"}]}))
        return rel, digest

    def _pointer(self, tag, model_sha):
        p = self.t / f"pointer-{tag}.json"
        p.write_text(json.dumps({"tag": tag, "channel": "experimental",
                                 "model": {"int8_npz_sha256": model_sha}}))
        return p

    def test_updater_follows_the_pointer_pins_model_and_remembers_failure(self):
        """The updater with a fake GitHub (curl stub): it installs the tag the pointer names,
        a failed archive is not retried, and a model the pointer does not authorize is refused
        before the installer runs."""
        tag = "v11-pi-ml-25k-experimental-49477336808-rt9"
        rel, digest = self._fake_github(tag, broken_health=True)
        model_sha = hashlib.sha256(self.model.read_bytes()).hexdigest()
        curl = self.bin / "fakecurl"
        curl.write_text(textwrap.dedent(f'''\
            #!/usr/bin/env bash
            out=""; url=""
            while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift 2;; -H|--connect-timeout|--max-time) shift 2;; -*) shift;; *) url="$1"; shift;; esac; done
            case "$url" in *releases/tags/*) cp "{self.t}/rel-${{url##*/}}/release.json" "$out";; file://*) cp "${{url#file://}}" "$out";; *) exit 22;; esac
            '''))
        curl.chmod(0o755)
        env = self.env | {"CURL": str(curl), "API": "https://api.example", "TMPDIR": str(self.t),
                          "HGAIM_UPDATE_CONF": str(self.t / "none.conf"),
                          "POINTER_URL": f"file://{self._pointer(tag, model_sha)}"}
        upd = ["bash", str(BASE / "deploy/pi/hgaim-experimental-update.sh")]
        r = subprocess.run(upd, env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)             # health failed -> rolled back
        self.assertIn(f"pointer authorizes {tag}", r.stdout)
        self.assertTrue((self.t / f"state/failed/{tag}-{digest}").exists())
        self.assertEqual(self.ask(), "v10-old-server")
        r = subprocess.run(upd, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0)
        self.assertIn("not retried automatically", r.stdout)
        wrong = env | {"POINTER_URL": f"file://{self._pointer(tag, '1' * 64)}"}
        r = subprocess.run(upd, env=wrong, capture_output=True, text=True, timeout=120)
        self.assertIn("not retried automatically", r.stdout)                # failure memory comes first
        os.remove(self.t / f"state/failed/{tag}-{digest}")
        r = subprocess.run(upd, env=wrong, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 1)
        self.assertIn("not the authorized", r.stdout)
        self.assertEqual({p.name: p.read_bytes() for p in self.drop.iterdir()}, self.before)

    def test_updater_switches_lineage_to_a_lower_rt_number(self):
        """The pointer moves the Pi from a C-lineage rt2 to an RSA-lineage rt1. Selecting the
        highest rtN would never do this, which is why the pointer decides."""
        installed = "v11-pi-ml-100k-c-experimental-50320693420-rt2"
        target = "v11-pi-ml-100k-rsa-experimental-50751981313-rt1"
        self._fake_github(installed)
        rel, _ = self._fake_github(target)
        model_sha = hashlib.sha256(self.model.read_bytes()).hexdigest()
        (self.t / "state").mkdir(exist_ok=True)
        (self.t / "state" / "current-tag").write_text(installed + "\n")
        curl = self.bin / "fakecurl2"
        curl.write_text(textwrap.dedent(f'''\
            #!/usr/bin/env bash
            out=""; url=""
            while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift 2;; -H|--connect-timeout|--max-time) shift 2;; -*) shift;; *) url="$1"; shift;; esac; done
            case "$url" in *releases/tags/*) cp "{self.t}/rel-${{url##*/}}/release.json" "$out";; file://*) cp "${{url#file://}}" "$out";; *) exit 22;; esac
            '''))
        curl.chmod(0o755)
        env = self.env | {"CURL": str(curl), "API": "https://api.example", "TMPDIR": str(self.t),
                          "HGAIM_UPDATE_CONF": str(self.t / "none.conf"),
                          "POINTER_URL": f"file://{self._pointer(target, model_sha)}"}
        upd = ["bash", str(BASE / "deploy/pi/hgaim-experimental-update.sh")]
        r = subprocess.run(upd, env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual((self.t / "state" / "current-tag").read_text().strip(), target)
        r = subprocess.run(upd, env=env, capture_output=True, text=True, timeout=120)
        self.assertIn("already installed", r.stdout)                        # no reinstall loop


if __name__ == "__main__":
    unittest.main()
