"""Optional native int8 kernel (hgai11/native/q8kern.c) loaded with ctypes.

The library is built on the machine that runs it (`run_hgai11.py build-kernel`,
run by the Pi installer): no wheels, no PyTorch, only a C compiler. If it is
missing or fails its self-check, `load()` returns None and the numpy path is used.
The library file name carries a hash of the source, so a stale build is never loaded.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np

# HGAI_KERNEL_SRC: build another kernel source (the Pi bench builds the previous kernel to compare outputs).
SRC = Path(os.environ.get("HGAI_KERNEL_SRC") or Path(__file__).resolve().parent / "native" / "q8kern.c")


def _tag() -> str:
    h = hashlib.sha256(SRC.read_bytes()).hexdigest()[:12]
    return f"q8kern-{platform.machine()}-{h}.so"


def default_dir() -> Path:
    return Path(os.environ.get("HGAI_KERNEL_DIR") or SRC.parent)


def build(out_dir: str | Path | None = None, cc: str | None = None) -> dict:
    out_dir = Path(out_dir or default_dir())
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / _tag()
    cc = cc or os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return {"ok": False, "error": "no C compiler (install gcc, or run without the native kernel)"}
    # -ffast-math lets the compiler vectorize the float reductions in this one file.
    tries = [["-O3", "-ffast-math", "-mcpu=native"], ["-O3", "-ffast-math", "-march=native"], ["-O3", "-ffast-math"], ["-O3"]]
    if platform.machine().startswith("armv7"):
        tries.insert(0, ["-O3", "-ffast-math", "-mcpu=native", "-mfpu=neon-fp-armv8"])
    err = ""
    for flags in tries:
        tmp = out.with_suffix(".tmp.so")
        r = subprocess.run([cc, *flags, "-shared", "-fPIC", "-pthread", "-o", str(tmp), str(SRC)], capture_output=True, text=True)
        if r.returncode == 0:
            os.replace(tmp, out)
            lib = load(out_dir)
            if lib is None:
                return {"ok": False, "error": "built but self-check failed", "flags": flags}
            return {"ok": True, "path": str(out), "flags": flags, "cc": cc}
        err = r.stderr[-400:]
        Path(tmp).unlink(missing_ok=True)
    return {"ok": False, "error": err}


class Q8Kernel:
    def __init__(self, lib):
        self.lib = lib
        lib.q8_matmul.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.q8_rows.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_int, ctypes.c_int]
        lib.q8_matmul_rows4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self._rowbuf = np.empty(4 * 4096, dtype=np.float32)
        self.threads = 1
        self.has_mt = hasattr(lib, "mt_init")
        if self.has_mt:
            lib.mt_init.argtypes = [ctypes.c_int]
            lib.mt_init.restype = ctypes.c_int
            lib.q8_matmul_mt.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_int, ctypes.c_int, ctypes.c_int]
            lib.q4_matmul_mt.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.has_mt_prefill = self.has_mt and hasattr(lib, "q8_matmul_rows4_mt")
        if self.has_mt_prefill:
            lib.q8_matmul_rows4_mt.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
            lib.q4_matmul_rows4_mt.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
        # Prompt processing on the decode pool too (HGAI_PREFILL_THREADS=1 keeps it on one thread).
        self.prefill_mt = os.environ.get("HGAI_PREFILL_THREADS", "") != "1"
        self.act_q8 = False
        self.has_act = hasattr(lib, "act_quant")
        if self.has_act:
            lib.act_quant.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            for name in ("q8a_matmul", "q4a_matmul", "q8a_matmul_mt", "q4a_matmul_mt"):
                getattr(lib, name).argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3
        self.has_q4 = hasattr(lib, "q4_matmul")
        if self.has_q4:
            lib.q4_matmul.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                      ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            lib.q4_matmul_rows4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            lib.q4_dequant.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]

    def q4_dequant(self, q4: np.ndarray, g: np.ndarray, out: np.ndarray) -> np.ndarray:
        O, half = q4.shape
        I = half * 2
        self.lib.q4_dequant(q4.ctypes.data, g.ctypes.data, out.ctypes.data, O, I, I // g.shape[1])
        return out

    def set_act_q8(self, on: bool) -> bool:
        """Decode with int8-quantized activations (per block of 32) and integer dot products.
        Faster on the Pi's cores, not bit-identical: measure against FP32 before enabling."""
        self.act_q8 = bool(on and self.has_act)
        return self.act_q8

    def _act(self, x: np.ndarray):
        T, I = x.shape
        xq = np.empty((T, I), dtype=np.int8)
        xd = np.empty((T, I // 32), dtype=np.float32)
        self.lib.act_quant(x.ctypes.data, xq.ctypes.data, xd.ctypes.data, T * I)
        return xq, xd

    def set_threads(self, n: int) -> int:
        """Decode matmuls on n threads (a persistent pool inside the library; the result is
        bit-identical to one thread: every output row is computed by exactly one thread)."""
        if self.has_mt and n and n > 1:
            self.threads = int(self.lib.mt_init(int(n)))
        return self.threads

    def q4_matmul(self, q4: np.ndarray, g: np.ndarray, x: np.ndarray, rows4: bool = False) -> np.ndarray:
        """q4: uint8 [O, I/2] packed nibbles, g: float32 [O, I/gs] group scales, x: [T, I] -> [T, O]."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        T, I = x.shape
        O = q4.shape[0]
        gs = I // g.shape[1]
        out = np.empty((T, O), dtype=np.float32)
        if rows4 and self.threads > 1 and self.has_mt_prefill and self.prefill_mt:
            self.lib.q4_matmul_rows4_mt(q4.ctypes.data, g.ctypes.data, x.ctypes.data, out.ctypes.data, T, O, I, gs)
        elif rows4:
            if 4 * I > self._rowbuf.size:
                self._rowbuf = np.empty(4 * I, dtype=np.float32)
            self.lib.q4_matmul_rows4(q4.ctypes.data, g.ctypes.data, x.ctypes.data, out.ctypes.data, T, O, I, gs,
                                     self._rowbuf.ctypes.data)
        elif self.act_q8 and gs == 32:
            xq, xd = self._act(x)
            f = self.lib.q4a_matmul_mt if self.threads > 1 else self.lib.q4a_matmul
            f(q4.ctypes.data, g.ctypes.data, xq.ctypes.data, xd.ctypes.data, out.ctypes.data, T, O, I)
        elif self.threads > 1:
            self.lib.q4_matmul_mt(q4.ctypes.data, g.ctypes.data, x.ctypes.data, out.ctypes.data, T, O, I, gs)
        else:
            self.lib.q4_matmul(q4.ctypes.data, g.ctypes.data, x.ctypes.data, out.ctypes.data, T, O, I, gs)
        return out

    def matmul(self, q: np.ndarray, s: np.ndarray, x: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """q: int8 [O, I] C-contiguous, s: float32 [O], x: float32 [T, I] -> [T, O]."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        T, I = x.shape
        O = q.shape[0]
        if out is None:
            out = np.empty((T, O), dtype=np.float32)
        if self.act_q8 and I % 32 == 0:
            xq, xd = self._act(x)
            f = self.lib.q8a_matmul_mt if self.threads > 1 else self.lib.q8a_matmul
            f(q.ctypes.data, s.ctypes.data, xq.ctypes.data, xd.ctypes.data, out.ctypes.data, T, O, I)
        elif self.threads > 1:
            self.lib.q8_matmul_mt(q.ctypes.data, s.ctypes.data, x.ctypes.data, out.ctypes.data, T, O, I)
        else:
            self.lib.q8_matmul(q.ctypes.data, s.ctypes.data, x.ctypes.data, out.ctypes.data, T, O, I)
        return out

    def matmul_rows4(self, q: np.ndarray, s: np.ndarray, x: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """Prompt-processing kernel: same result as matmul, rows widened once per call."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        T, I = x.shape
        O = q.shape[0]
        if out is None:
            out = np.empty((T, O), dtype=np.float32)
        if self.threads > 1 and self.has_mt_prefill and self.prefill_mt:
            self.lib.q8_matmul_rows4_mt(q.ctypes.data, s.ctypes.data, x.ctypes.data, out.ctypes.data, T, O, I)
            return out
        if 4 * I > self._rowbuf.size:
            self._rowbuf = np.empty(4 * I, dtype=np.float32)
        self.lib.q8_matmul_rows4(q.ctypes.data, s.ctypes.data, x.ctypes.data, out.ctypes.data, T, O, I,
                                 self._rowbuf.ctypes.data)
        return out

    def rows(self, q: np.ndarray, s: np.ndarray, ids) -> np.ndarray:
        ids = np.ascontiguousarray(ids, dtype=np.int64)
        out = np.empty((len(ids), q.shape[1]), dtype=np.float32)
        self.lib.q8_rows(q.ctypes.data, s.ctypes.data, ids.ctypes.data, out.ctypes.data, len(ids), q.shape[1])
        return out


def _self_check(k: Q8Kernel) -> bool:
    rng = np.random.default_rng(0)
    q = rng.integers(-127, 128, size=(37, 53), dtype=np.int8)
    s = rng.random(37, dtype=np.float32) / 100
    x = rng.standard_normal((3, 53)).astype(np.float32)
    ref = x @ (q.astype(np.float32) * s[:, None]).T
    got = k.matmul(q, s, x)
    rows = k.rows(q, s, [5, 0, 36])
    got4 = k.matmul_rows4(q, s, x)
    ok = bool(np.allclose(got, ref, rtol=1e-4, atol=1e-4) and np.allclose(got4, ref, rtol=1e-4, atol=1e-4)
              and np.allclose(rows, q[[5, 0, 36]].astype(np.float32) * s[[5, 0, 36], None]))
    if ok and k.has_q4:
        from .npmodel import dequant_q4, quant_q4
        w = rng.standard_normal((37, 96)).astype(np.float32)
        q4, g = quant_q4(w, 32)
        ref4 = x2 = rng.standard_normal((3, 96)).astype(np.float32)
        ref4 = x2 @ dequant_q4(q4, g).T
        ok = bool(np.allclose(k.q4_matmul(q4, g, x2), ref4, rtol=1e-4, atol=1e-4)
                  and np.allclose(k.q4_matmul(q4, g, x2, rows4=True), ref4, rtol=1e-4, atol=1e-4)
                  and np.allclose(k.q4_dequant(q4, g, np.empty((37, 96), dtype=np.float32)), dequant_q4(q4, g)))
    if ok and k.has_mt_prefill:   # the prefill job path (runs inline while no pool exists)
        x5 = rng.standard_normal((5, 53)).astype(np.float32)
        out5 = np.empty((5, 37), dtype=np.float32)
        k.lib.q8_matmul_rows4_mt(q.ctypes.data, s.ctypes.data, x5.ctypes.data, out5.ctypes.data, 5, 37, 53)
        ok = bool(np.allclose(out5, x5 @ (q.astype(np.float32) * s[:, None]).T, rtol=1e-4, atol=1e-4))
    if ok and k.has_act:
        x3 = rng.standard_normal((2, 64)).astype(np.float32)
        q3 = rng.integers(-127, 128, size=(9, 64), dtype=np.int8)
        s3 = rng.random(9, dtype=np.float32) / 100
        xq, xd = k._act(x3)
        xr = xq.astype(np.float32) * np.repeat(xd, 32, axis=1)
        ref3 = xr @ (q3.astype(np.float32) * s3[:, None]).T
        k.act_q8, saved = True, k.act_q8
        got3 = k.matmul(q3, s3, x3)
        k.act_q8 = saved
        ok = bool(np.allclose(got3, ref3, rtol=1e-4, atol=1e-4) and np.abs(xr - x3).max() <= np.abs(x3).max() / 127 + 1e-6)
    return ok


def load(lib_dir: str | Path | None = None) -> Q8Kernel | None:
    path = Path(lib_dir or default_dir()) / _tag()
    if not path.exists():
        return None
    try:
        k = Q8Kernel(ctypes.CDLL(str(path)))
        return k if _self_check(k) else None
    except OSError:
        return None
