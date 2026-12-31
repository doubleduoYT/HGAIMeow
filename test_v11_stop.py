"""The server stops within seconds of SIGTERM (systemd sends SIGKILL after its stop timeout), also with a
streaming request in flight, and removes its socket. Needs a real checkpoint: HGAI_REAL_NPZ."""
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

NPZ = os.environ.get("HGAI_REAL_NPZ")
ROOT = Path(__file__).resolve().parent


@unittest.skipUnless(NPZ and Path(NPZ).exists(), "HGAI_REAL_NPZ not set")
class StopOnSigterm(unittest.TestCase):
    def start(self, d):
        sock = Path(d) / "s.sock"
        log = open(Path(d) / "serve.log", "w")
        p = subprocess.Popen([sys.executable, "-u", str(ROOT / "run_hgai11.py"), "serve", "--checkpoint", NPZ, "--backend", "numpy",
                              "--int8", "--kernel", "auto", "--neural", "on", "--threads", "1", "--socket", str(sock),
                              "--socket-mode", "600", "--max-seconds", "60", "--max-new-tokens", "256"],
                             stdout=log, stderr=subprocess.STDOUT, env=os.environ | {"HGAI_KERNEL_DIR": str(Path(d) / "k")})
        for _ in range(240):
            if sock.exists():
                break
            time.sleep(0.5)
        self.assertTrue(sock.exists(), (Path(d) / "serve.log").read_text())
        return p, sock

    def stop(self, p, d):
        t = time.monotonic()
        p.send_signal(signal.SIGTERM)
        code = p.wait(timeout=30)
        took = time.monotonic() - t
        self.assertLess(took, 10, (Path(d) / "serve.log").read_text())
        self.assertEqual(code, 0)
        self.assertIn("stopped in", (Path(d) / "serve.log").read_text())

    def test_idle(self):
        with tempfile.TemporaryDirectory() as d:
            p, sock = self.start(d)
            self.stop(p, d)
            self.assertFalse(sock.exists())

    def test_streaming_request_in_flight(self):
        with tempfile.TemporaryDirectory() as d:
            p, sock = self.start(d)
            c = socket.socket(socket.AF_UNIX)
            c.connect(str(sock))
            c.sendall(json.dumps({"prompt": "긴 이야기를 자세히 써 줘", "stream": True, "mode": "raw"}).encode() + b"\n")
            c.recv(1)   # generation has started
            self.stop(p, d)
            c.close()


if __name__ == "__main__":
    unittest.main()
