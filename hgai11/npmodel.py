"""PyTorch-free inference backend (numpy only).

Why: installing PyTorch on a Raspberry Pi 3B (1 GB RAM) can exhaust memory
and drop the SSH connection. This backend needs only numpy and
sentencepiece, both available as Debian packages (python3-numpy,
python3-sentencepiece), so the Pi needs no pip install at all.

File format (`.npz`, written by `export_npz` on a machine that has torch):
  config.json, meta.json      model shape and checkpoint metadata
  tokenizer                   SentencePiece model proto (uint8)
  <name>.q  int8 weights + <name>.s  float32 per-output-row scales   (int8 export)
  <name>.q4 uint8 packed int4 + <name>.g4 float32 group scales     (int4 export: linear layers;
                              the embedding / tied output head stays int8)
  <name>                      float32 / float16 tensors (norm weights, or fp16 export)

Weights are symmetric per-row int8 (~4x smaller than fp32). At load time
`weights="fp32"` dequantizes once (fastest, ~4 bytes/param of RAM) and
`weights="int8"` keeps int8 in memory and rescales on the fly (~1 byte/param,
slower). The forward pass, KV cache and sampling mirror model.py/generate.py.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LINEAR = ("attn.qkv", "attn.proj", "ff.gate", "ff.up", "ff.down")
FORMAT = "hgai11-npz-1"


# ---------------------------------------------------------------- export (needs torch)

def _q8(w: np.ndarray):
    scale = np.abs(w).max(axis=1, keepdims=True) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32).ravel()


Q4_GROUP = 32


def quant_q4(w: np.ndarray, group: int = Q4_GROUP):
    """Symmetric group-wise int4: values -7..7 stored +8 in nibbles, two per byte
    (even index in the low nibble), one float32 scale per `group` weights of a row."""
    O, I = w.shape
    assert I % group == 0 and group % 16 == 0, (I, group)
    wg = w.reshape(O, I // group, group)
    g = np.abs(wg).max(axis=2) / 7.0
    g[g == 0] = 1.0
    q = (np.clip(np.rint(wg / g[:, :, None]), -7, 7).astype(np.int16) + 8).reshape(O, I).astype(np.uint8)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    return np.ascontiguousarray(packed), np.ascontiguousarray(g.astype(np.float32))


def dequant_q4(q4: np.ndarray, g: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    O, half = q4.shape
    I = half * 2
    w = out if out is not None else np.empty((O, I), dtype=np.float32)
    w[:, 0::2] = (q4 & 15).astype(np.int8) - 8
    w[:, 1::2] = (q4 >> 4).astype(np.int8) - 8
    w.reshape(O, g.shape[1], -1)[...] *= g[:, :, None]
    return w


def requant_int4(src, out) -> dict:
    """INT8 runtime file -> INT4 runtime file with numpy only (no PyTorch, runs on the Pi).

    Each int8 linear weight is dequantized (q * s) and quantized again group-wise; the embedding
    stays int8 as in export_npz. Rounding twice costs a little more than exporting INT4 from the
    checkpoint: measure it (scripts/quant_study.py) before using such a file."""
    out = Path(out)
    arrays = {}
    n4 = 0
    with np.load(src, allow_pickle=False) as z:
        for name in z.files:
            if name.endswith(".q") and not name.startswith("embed.") and z[name].ndim == 2 \
                    and z[name].shape[1] % Q4_GROUP == 0 and name[:-2] + ".s" in z.files:
                w = z[name].astype(np.float32) * z[name[:-2] + ".s"].astype(np.float32)[:, None]
                arrays[name[:-2] + ".q4"], arrays[name[:-2] + ".g4"] = quant_q4(w)
                n4 += 1
            elif name.endswith(".s") and name[:-2] + ".q" in z.files and name[:-2] + ".q4" in arrays:
                continue
            elif name == "meta.json":
                meta = json.loads(bytes(z[name]).decode())
                if meta.get("quant") != "int8":
                    raise ValueError(f"{src}: quant is {meta.get('quant')!r}, expected int8")
                meta |= {"quant": "int4", "requantized_from": "int8", "source_sha256_16": _sha16(src)}
                arrays[name] = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode(), dtype=np.uint8)
            else:
                arrays[name] = z[name]
    # .s entries seen before their .q4 replacement existed: drop them now
    for name in [k for k in arrays if k.endswith(".s") and k[:-2] + ".q4" in arrays]:
        del arrays[name]
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, out)
    return {"out": str(out), "int4_layers": n4, "bytes": out.stat().st_size}


def _sha16(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def export_npz(checkpoint, out, quant: str = "int8", extra_meta: dict | None = None) -> dict:
    """Convert a v11 torch checkpoint to the numpy runtime format."""
    import torch

    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = {k: v.float().numpy() for k, v in ck["model"].items()}
    arrays = {}
    for name, w in sd.items():
        if name == "head.weight":
            continue  # tied with embed.weight
        two_d = w.ndim == 2
        if quant == "int4" and two_d and name != "embed.weight" and w.shape[1] % Q4_GROUP == 0:
            arrays[name + ".q4"], arrays[name + ".g4"] = quant_q4(w)
        elif quant in ("int8", "int4") and two_d:
            arrays[name + ".q"], arrays[name + ".s"] = _q8(w)
        elif quant == "fp16" and two_d:
            arrays[name] = w.astype(np.float16)
        else:
            arrays[name] = w.astype(np.float32)
    meta = {k: ck.get(k) for k in ("version", "step", "mode", "best_val", "tokens_seen", "approved", "profile")}
    meta.update(extra_meta or {})
    meta["format"] = FORMAT
    meta["quant"] = quant
    arrays["config.json"] = np.frombuffer(json.dumps(ck["config"]).encode(), dtype=np.uint8)
    arrays["meta.json"] = np.frombuffer(json.dumps(meta, ensure_ascii=False, default=str).encode(), dtype=np.uint8)
    arrays["tokenizer"] = np.frombuffer(ck["tokenizer"], dtype=np.uint8)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        np.savez(f, **arrays)
    return {"out": str(out), "quant": quant, "mb": round(out.stat().st_size / 2**20, 2),
            "params": int(sum(v.size for k, v in sd.items() if k != "head.weight"))}


# ---------------------------------------------------------------- runtime

@dataclass
class NpConfig:
    vocab_size: int
    block_size: int
    n_embd: int
    n_head: int
    n_layer: int
    ffn_hidden: int
    rope_base: float = 10000.0


class _Scratch:
    """Reusable fp32 buffers: the int8 numpy path dequantizes into these instead of
    allocating (and page-faulting) a fresh weight-sized array for every matmul."""

    def __init__(self):
        self.bufs = {}

    def get(self, name, size):
        b = self.bufs.get(name)
        if b is None or b.size < size:
            b = self.bufs[name] = np.empty(size, dtype=np.float32)
        return b[:size]

    @property
    def nbytes(self):
        return sum(b.nbytes for b in self.bufs.values())


class _Linear:
    """y = x @ W.T for W [out, in].

    fp32:          W.T kept as float32 (one copy, made at load time).
    int8 + native: W kept int8 [out, in]; the C kernel widens rows in registers.
    int8 + numpy:  W kept int8 [out, in]; dequantized into a shared scratch buffer
                   per call (no persistent fp32 copy, no per-call allocation).
    """

    __slots__ = ("wt", "q", "s", "q4", "g4", "kernel", "scratch", "owner")

    def __init__(self, w=None, q=None, s=None, keep_int8=False, kernel=None, scratch=None, owner=None, q4=None, g4=None):
        self.kernel, self.scratch, self.owner = kernel, scratch, owner
        self.q4 = self.g4 = None
        if q4 is not None and keep_int8:
            # int4 kept packed in memory (half the bytes of int8)
            self.wt, self.q, self.s = None, None, None
            self.q4, self.g4 = np.ascontiguousarray(q4, dtype=np.uint8), np.ascontiguousarray(g4, dtype=np.float32)
            if kernel is not None and not getattr(kernel, "has_q4", False):
                self.kernel = None
            return
        if q4 is not None:
            w = dequant_q4(q4, g4)
        if keep_int8:
            self.wt, self.q, self.s = None, np.ascontiguousarray(q, dtype=np.int8), np.ascontiguousarray(s, dtype=np.float32)
        else:
            if w is None:
                w = q.astype(np.float32) * s[:, None]
            self.wt, self.q, self.s = np.ascontiguousarray(w.astype(np.float32).T), None, None

    def __call__(self, x):
        if self.wt is not None:
            return x @ self.wt
        if self.q4 is not None:
            if self.kernel is not None and x.shape[0] <= 2:
                return self.kernel.q4_matmul(self.q4, self.g4, x)
            if self.kernel is not None and getattr(self.owner, "prefill_kernel", "blas") == "native":
                return self.kernel.q4_matmul(self.q4, self.g4, x, rows4=True)
            O = self.q4.shape[0]
            buf = self.scratch.get("w", O * self.q4.shape[1] * 2).reshape(O, -1)
            w = self.kernel.q4_dequant(self.q4, self.g4, buf) if self.kernel is not None else dequant_q4(self.q4, self.g4, buf)
            return x @ w.T
        if self.kernel is not None and x.shape[0] <= 2:
            # Decode (one token): memory bound, the int8 kernel reads 4x fewer bytes.
            # Prompt processing (many tokens) is compute bound: dequantize once into
            # the scratch buffer and let BLAS do the matrix-matrix product.
            return self.kernel.matmul(self.q, self.s, x)
        if self.kernel is not None and getattr(self.owner, "prefill_kernel", "blas") == "native":
            # Prompt processing with the row-reuse kernel (chosen at load by timing both).
            return self.kernel.matmul_rows4(self.q, self.s, x)
        O, I = self.q.shape
        w = self.scratch.get("w", O * I).reshape(O, I)
        np.copyto(w, self.q, casting="unsafe")
        y = x @ w.T
        y *= self.s
        return y

    @property
    def nbytes(self):
        if self.q4 is not None:
            return self.q4.nbytes + self.g4.nbytes
        return self.wt.nbytes if self.wt is not None else self.q.nbytes + self.s.nbytes


class NpKVCache:
    """Per-layer K/V. With `capacity` the buffers are preallocated once
    ([H, capacity, D] per layer) and reused: no concatenate (O(T^2) copies) per token."""

    def __init__(self, n_layer, capacity: int = 0, n_head: int = 0, head_dim: int = 0):
        self.n_layer = n_layer
        self.k = [None] * n_layer
        self.v = [None] * n_layer
        self._len = 0
        self.capacity = capacity
        if capacity:
            self.kb = [np.empty((n_head, capacity, head_dim), dtype=np.float32) for _ in range(n_layer)]
            self.vb = [np.empty((n_head, capacity, head_dim), dtype=np.float32) for _ in range(n_layer)]

    def reset(self):
        self._len = 0
        self.k = [None] * self.n_layer
        self.v = [None] * self.n_layer
        return self

    @property
    def length(self):
        if self.capacity:
            return self._len
        return 0 if self.k[0] is None else self.k[0].shape[1]

    @property
    def nbytes(self):
        return 2 * sum(b.nbytes for b in self.kb) if self.capacity else 0

    def update(self, i, k, v):
        if self.capacity:
            start, T = self._len, k.shape[1]
            self.kb[i][:, start:start + T] = k
            self.vb[i][:, start:start + T] = v
            if i == self.n_layer - 1:
                self._len = start + T
            return self.kb[i][:, :start + T], self.vb[i][:, :start + T]
        if self.k[i] is not None:
            k = np.concatenate((self.k[i], k), 1)
            v = np.concatenate((self.v[i], v), 1)
        self.k[i], self.v[i] = k, v
        return k, v


class Utf8Mask:
    """Keeps byte-fallback tokens to valid UTF-8 (RFC 3629): after a lead byte only the
    right continuation bytes, and no stray continuation or invalid lead byte otherwise.
    A decoding constraint like top-k: it only removes choices that cannot be decoded."""

    def __init__(self, byte_tokens: dict, vocab: int):
        self.val = {int(t): int(b) for t, b in byte_tokens.items() if int(t) < vocab}
        ids = np.array(sorted(self.val), dtype=np.int64)
        vals = np.array([self.val[i] for i in ids], dtype=np.int64)
        self.ids, self.vals = ids, vals
        self.allowed_start = ids[(vals < 0x80) | ((vals >= 0xC2) & (vals <= 0xF4))]
        self.bad_start = np.setdiff1d(ids, self.allowed_start)
        self.vocab = vocab
        self.need = 0     # continuation bytes still required
        self.open = 0     # bytes of the unfinished character emitted so far
        self.lo, self.hi = 0x80, 0xBF

    def apply(self, z):
        if self.need == 0:
            z[self.bad_start] = -np.inf
            return
        keep = self.ids[(self.vals >= self.lo) & (self.vals <= self.hi)]
        saved = z[keep].copy()
        z[:] = -np.inf
        z[keep] = saved

    def push(self, t: int):
        b = self.val.get(int(t))
        if b is None:
            self.need = self.open = 0
            return
        if self.need:
            self.need -= 1
            self.open = 0 if self.need == 0 else self.open + 1
            self.lo, self.hi = 0x80, 0xBF
            return
        if b < 0x80:
            return
        self.need = 1 if b < 0xE0 else 2 if b < 0xF0 else 3
        self.open = 1
        self.lo, self.hi = {0xE0: (0xA0, 0xBF), 0xED: (0x80, 0x9F), 0xF0: (0x90, 0xBF),
                            0xF4: (0x80, 0x8F)}.get(b, (0x80, 0xBF))


class NumpyLM:
    def __init__(self, path, weights: str = "fp32", threads: int = 0, kernel: str = "auto"):
        """kernel: "auto" uses the native int8 kernel when it is built and passes
        its self-check (int8 weights only), "native" requires it, "numpy" never uses it."""
        if threads:
            _limit_threads(threads)
        keep = weights in ("int8", "int4")  # int4 files load with either name: packed weights stay packed
        self.weights = weights
        self.kernel = None
        if keep and kernel != "numpy":
            from .q8native import load
            self.kernel = load()
            if self.kernel is None and kernel == "native":
                raise RuntimeError("native int8 kernel not built: run_hgai11.py build-kernel")
        self.kernel_name = "native" if self.kernel is not None else "numpy"
        # Decode on several threads only when asked (HGAI_DECODE_THREADS): it changes nothing in
        # the results (each output row is computed by one thread) but whether it is faster
        # depends on the board, so the Pi default stays single-threaded until measured there.
        dt = int(os.environ.get("HGAI_DECODE_THREADS", "1") or 1)
        if self.kernel is not None and dt > 1:
            self.kernel.set_threads(dt)
        # Integer decode (activations int8 per block of 32): off unless HGAI_ACT_Q8=1, because it
        # changes the numbers; scripts/quant_study.py --act-q8 measures what it costs in agreement.
        if self.kernel is not None and os.environ.get("HGAI_ACT_Q8", "") == "1":
            self.kernel.set_act_q8(True)
        self.scratch = _Scratch()
        # HGAI_WEIGHTS_MMAP=1: weights are mapped from the npz (stored, uncompressed members) instead of
        # read into anonymous memory. Load is then a few page faults instead of a copy, and under memory
        # pressure the kernel drops clean file pages instead of writing them to swap.
        self.weights_mmap = os.environ.get("HGAI_WEIGHTS_MMAP", "") == "1"
        with (NpzMap(path) if self.weights_mmap else np.load(path, allow_pickle=False)) as z:
            self.cfg = NpConfig(**{k: v for k, v in json.loads(bytes(z["config.json"]).decode()).items()
                                   if k in NpConfig.__dataclass_fields__})
            self.meta = json.loads(bytes(z["meta.json"]).decode())
            self.tokenizer_proto = bytes(z["tokenizer"])

            def get(name):
                if name + ".q4" in z.files:
                    return None, (z[name + ".q4"], z[name + ".g4"]), None
                if name + ".q" in z.files:
                    return None, z[name + ".q"], z[name + ".s"]
                return z[name].astype(np.float32), None, None

            # Embedding (also the tied output head).
            w, q, s = get("embed.weight")
            if keep and q is not None:
                self.emb_q, self.emb_s, self.emb = q, s.astype(np.float32), None
            else:
                self.emb = w if w is not None else q.astype(np.float32) * s[:, None]
                self.emb_q = self.emb_s = None
            del w, q, s
            self.layers = []
            for i in range(self.cfg.n_layer):
                L = {"n1": z[f"blocks.{i}.n1.weight"].astype(np.float32),
                     "n2": z[f"blocks.{i}.n2.weight"].astype(np.float32)}
                for lin in LINEAR:
                    w, q, s = get(f"blocks.{i}.{lin}.weight")
                    q4 = g4 = None
                    if isinstance(q, tuple):
                        (q4, g4), q = q, None
                    L[lin] = _Linear(w, q, s, keep_int8=keep and (q is not None or q4 is not None), kernel=self.kernel,
                                     scratch=self.scratch, owner=self, q4=q4, g4=g4)
                self.layers.append(L)
            self.norm = z["norm.weight"].astype(np.float32)
        hd = self.cfg.n_embd // self.cfg.n_head
        half = hd // 2
        inv = 1.0 / (self.cfg.rope_base ** (np.arange(half, dtype=np.float32) / half))
        ang = np.outer(np.arange(self.cfg.block_size, dtype=np.float32), inv)
        self.cos, self.sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        self._cache = None
        self.last_perf = None
        # Prompt KV prefixes of recent requests (system prompt, earlier turns): a new prompt
        # that starts with the same tokens skips their prefill. Bounded by token count.
        self.prefix_cache: list[tuple[tuple, list, list]] = []
        self.prefix_cache_tokens = 384  # ~24.6 KB per token: about 9.4 MB
        self.prefill_kernel = "blas"
        self.prefill_calibration = None
        l0 = self.layers[0]["attn.qkv"]
        if l0.kernel is not None and (l0.q is not None or l0.q4 is not None):
            self.prefill_calibration = self.calibrate_prefill()
            # HGAI_PREFILL_KERNEL=native|blas fixes the path (the Pi bench's output-equality check runs native).
            forced = os.environ.get("HGAI_PREFILL_KERNEL", "")
            if forced in ("native", "blas"):
                self.prefill_kernel = forced
        self._logits_buf = np.empty(self.cfg.vocab_size, dtype=np.float32)

    def calibrate_prefill(self, T: int = 48) -> dict:
        """Time both prompt-processing paths on this machine with one real layer and keep
        the faster one. The answer differs by CPU and BLAS build (x86 + OpenBLAS: BLAS;
        a Pi with a slow or reference BLAS: the native kernel), so it is measured, not assumed."""
        lin = self.layers[0]["attn.qkv"]
        n_in = lin.q.shape[1] if lin.q is not None else lin.q4.shape[1] * 2
        x = np.random.default_rng(0).standard_normal((T, n_in)).astype(np.float32)
        res = {}
        for mode in ("blas", "native"):
            self.prefill_kernel = mode
            lin(x)  # warm-up (scratch allocation, page faults)
            t = time.perf_counter()
            for _ in range(2):
                lin(x)
            res[mode] = (time.perf_counter() - t) / 2
        self.prefill_kernel = min(res, key=res.get)
        return {"T": T, "seconds": {k: round(v, 5) for k, v in res.items()}, "chosen": self.prefill_kernel}

    # -- prefix KV cache
    def _prefix_lookup(self, prompt, cache) -> int:
        best, n_best = None, 0
        for entry in self.prefix_cache:
            toks = entry[0]
            n = 0
            for a, b in zip(toks, prompt):
                if a != b:
                    break
                n += 1
            if n > n_best:
                best, n_best = entry, n
        n_best = min(n_best, len(prompt) - 1)  # the last prompt token is always run: its logits are needed
        if best is None or n_best <= 0:
            return 0
        _, ks, vs = best
        for i in range(self.cfg.n_layer):
            cache.update(i, ks[i][:, :n_best], vs[i][:, :n_best])
        self.prefix_cache.remove(best)
        self.prefix_cache.append(best)  # most recently used last
        return n_best

    def cached_prefix(self, prompt) -> int:
        """Tokens of `prompt` the prefix cache would skip (read-only: no LRU update)."""
        n_best = 0
        for entry in self.prefix_cache:
            n = 0
            for a, b in zip(entry[0], prompt):
                if a != b:
                    break
                n += 1
            n_best = max(n_best, n)
        return max(0, min(n_best, len(prompt) - 1))

    def _prefix_store(self, prompt, cache):
        if not cache.capacity or not self.prefix_cache_tokens:
            return
        L = min(len(prompt), cache.length)
        if L < 8:
            return
        key = tuple(prompt[:L])
        self.prefix_cache = [e for e in self.prefix_cache if e[0][:L] != key and key[:len(e[0])] != e[0]]
        self.prefix_cache.append((key, [cache.kb[i][:, :L].copy() for i in range(self.cfg.n_layer)],
                                  [cache.vb[i][:, :L].copy() for i in range(self.cfg.n_layer)]))
        while sum(len(e[0]) for e in self.prefix_cache) > self.prefix_cache_tokens and len(self.prefix_cache) > 1:
            self.prefix_cache.pop(0)

    def clear_prefix_cache(self):
        self.prefix_cache = []

    def new_cache(self) -> NpKVCache:
        """The generation cache, allocated once and reused by every request."""
        if self._cache is None:
            c = self.cfg
            self._cache = NpKVCache(c.n_layer, c.block_size, c.n_head, c.n_embd // c.n_head)
        return self._cache.reset()

    # -- helpers
    def num_params(self) -> int:
        c = self.cfg
        per = 4 * c.n_embd * c.n_embd + 3 * c.n_embd * c.ffn_hidden + 2 * c.n_embd
        return c.vocab_size * c.n_embd + c.n_layer * per + c.n_embd

    def weight_bytes(self) -> int:
        emb = self.emb.nbytes if self.emb is not None else self.emb_q.nbytes + self.emb_s.nbytes
        return emb + sum(L[n].nbytes for L in self.layers for n in LINEAR)

    def runtime_bytes(self) -> dict:
        return {"weights": self.weight_bytes(), "scratch": self.scratch.nbytes,
                "kv_cache": self._cache.nbytes if self._cache is not None else 0,
                "prefix_cache": sum(sum(a.nbytes for a in e[1]) * 2 for e in self.prefix_cache),
                "logits": self._logits_buf.nbytes}

    @staticmethod
    def _rms(x, w, eps=1e-6):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w

    def _rope(self, x, start):
        T = x.shape[1]
        cos, sin = self.cos[start:start + T][None], self.sin[start:start + T][None]
        half = x.shape[-1] // 2
        a, b = x[..., :half], x[..., half:]
        return np.concatenate((a * cos - b * sin, a * sin + b * cos), -1)

    def _embed(self, ids):
        if self.emb is not None:
            return self.emb[ids]
        if self.kernel is not None:
            return self.kernel.rows(self.emb_q, self.emb_s, ids)
        return self.emb_q[ids].astype(np.float32) * self.emb_s[ids][:, None]

    def _logits(self, h):
        # matrix @ vector keeps the [vocab, dim] table contiguous (BLAS gemv);
        # h @ emb.T on a transposed view falls off the fast path in numpy.
        if self.emb is not None:
            return (self.emb @ h[0])[None]
        result = getattr(self, "_logits_buf", None)
        if result is None or result.size != len(self.emb_q):
            result = self._logits_buf = np.empty(len(self.emb_q), dtype=np.float32)
        if getattr(self, "kernel", None) is not None:
            self.kernel.matmul(self.emb_q, self.emb_s, h[:1], out=result.reshape(1, -1))
            return result.copy()[None]
        # Dequantize 2048 rows at a time into one reused 3 MiB buffer.
        V, D = self.emb_q.shape
        chunk = 2048
        if getattr(self, "scratch", None) is None:
            self.scratch = _Scratch()
        buf = self.scratch.get("emb", chunk * D)
        for start in range(0, V, chunk):
            n = min(chunk, V - start)
            w = buf[:n * D].reshape(n, D)
            np.copyto(w, self.emb_q[start:start + n], casting="unsafe")
            np.matmul(w, h[0], out=result[start:start + n])
        return (result * self.emb_s)[None]

    def forward(self, ids, cache: NpKVCache, all_positions: bool = False):
        """ids: list[int] (one sequence). Returns logits of the last position
        (or of every position, [T, vocab], with all_positions=True: perplexity)."""
        c = self.cfg
        start = cache.length
        T = len(ids)
        if start + T > c.block_size:
            raise ValueError(f"sequence {start + T} exceeds block_size {c.block_size}")
        H, D = c.n_head, c.n_embd // c.n_head
        x = self._embed(np.asarray(ids, dtype=np.int64)).astype(np.float32)
        for i, L in enumerate(self.layers):
            h = self._rms(x, L["n1"])
            qkv = L["attn.qkv"](h)
            q, k, v = (qkv[:, j * c.n_embd:(j + 1) * c.n_embd].reshape(T, H, D).transpose(1, 0, 2) for j in range(3))
            q, k = self._rope(q, start), self._rope(k, start)
            k, v = cache.update(i, k, v)
            S = k.shape[1]
            # np.sqrt(D) is a float64 scalar: dividing by it would silently turn the whole
            # residual stream into float64 and make every later matmul convert its weights.
            att = (q @ k.transpose(0, 2, 1)) * np.float32(1.0 / np.sqrt(D))
            if T > 1:
                mask = np.triu(np.ones((T, S), dtype=bool), k=S - T + 1)
                att = np.where(mask[None], -np.inf, att)
            att = att - att.max(-1, keepdims=True)
            att = np.exp(att)
            att /= att.sum(-1, keepdims=True)
            y = (att @ v).transpose(1, 0, 2).reshape(T, c.n_embd)
            x = x + L["attn.proj"](y)
            h = self._rms(x, L["n2"])
            g = L["ff.gate"](h)
            x = x + L["ff.down"]((g / (1.0 + np.exp(-g))) * L["ff.up"](h))
        assert x.dtype == np.float32, x.dtype
        if all_positions:
            h = self._rms(x, self.norm)
            if self.emb is not None:
                return h @ self.emb.T
            out = np.empty((h.shape[0], self.emb_q.shape[0]), dtype=np.float32)
            for start in range(0, self.emb_q.shape[0], 2048):
                out[:, start:start + 2048] = h @ self.emb_q[start:start + 2048].astype(np.float32).T
            return out * self.emb_s
        x = self._rms(x[-1:], self.norm)
        return self._logits(x)[0]

    def nll(self, ids) -> tuple[float, int, int]:
        """(summed negative log-likelihood, predicted tokens, top-1 hits) of a sequence."""
        ids = list(ids)[: self.cfg.block_size]
        if len(ids) < 2:
            return 0.0, 0, 0
        z = self.forward(ids[:-1], NpKVCache(self.cfg.n_layer), all_positions=True).astype(np.float64)
        m = z.max(-1, keepdims=True)
        logp = z - m - np.log(np.exp(z - m).sum(-1, keepdims=True))
        tgt = np.asarray(ids[1:])
        return float(-logp[np.arange(len(tgt)), tgt].sum()), len(tgt), int((z.argmax(-1) == tgt).sum())

    def generate(self, prompt, stop_ids, max_new_tokens=128, temperature=0.7, top_k=40, top_p=0.9,
                 repetition_penalty=1.1, seed=None, return_logprob=False, deadline=None, min_new_tokens=0,
                 on_token=None, cancel=None, no_repeat_ngram=0, prefill_chunk=16, use_prefix_cache=True,
                 avoid=None, avoid_ngram=0, byte_tokens=None, keep_whole=()):
        """Sample up to max_new_tokens after `prompt`.

        Deadline/cancel are checked between bounded chunks: the prompt is processed
        `prefill_chunk` tokens at a time, then one token per step. on_token(id) is called
        for every accepted token; returning False stops generation ("cancelled").
        no_repeat_ngram (0 = off, the plain sampler) bans a token that would repeat an n-gram
        already generated, and ends a run of 8 identical tokens ("repetition").
        last_perf["finish_reason"]: stop | length | deadline | cancelled | repetition | context_full.
        keep_whole: token sequences (project names, the ``` fence) that no_repeat_ngram counts as one
        unit: once begun they may always be finished, so a second "HGSoft" is not cut to "HGSoj".
        Repeating the unit itself, or a phrase around it, is still banned.
        avoid / avoid_ngram (off unless both are given): token sequences, e.g. the previous reply
        of the conversation, whose avoid_ngram-grams the output may not reproduce, so a new
        question cannot get a word-for-word copy of the last answer. A decoding rule like
        no_repeat_ngram: every token is still the model's own sample, nothing is replaced.
        byte_tokens ({token id: byte value}, None = off): byte-fallback tokens may only form
        valid UTF-8 (Utf8Mask), so the output never decodes to U+FFFD; an incomplete
        sequence left at the token limit is dropped (last_perf["dropped_bytes"]).
        """
        limit = self.cfg.block_size
        max_new_tokens = max(0, min(max_new_tokens, limit - 1))
        prompt = list(prompt)[-(limit - max_new_tokens):] if max_new_tokens else list(prompt)[-(limit - 1):]
        rng = np.random.default_rng(seed)
        cache = self.new_cache()
        t0 = time.monotonic()
        stopped = "max_tokens"

        def halted():
            if cancel is not None and cancel():
                return "cancelled"
            if deadline is not None and time.monotonic() > deadline:
                return "deadline"
            return None

        def result(out, logps, stopped, finish, t_prefill, t_first, cached):
            t_end = time.monotonic()
            decode = t_end - (t_first or t_prefill or t_end)
            self.last_perf = {"prompt_tokens": len(prompt), "cached_tokens": cached,
                              "prefill_s": round((t_prefill or t_end) - t0, 4),
                              "first_token_s": round(t_first - t0, 4) if t_first else None, "new_tokens": len(out),
                              "decode_s": round(decode, 4),
                              "tokens_per_s": round((len(out) - 1) / decode, 2) if len(out) > 1 and decode > 0 else None,
                              "total_s": round(t_end - t0, 4), "stopped": stopped, "finish_reason": finish,
                              "prefill_kernel": self.prefill_kernel if self.kernel is not None else "blas"}
            if return_logprob:
                return out, (sum(logps) / len(logps) if logps else float("-inf"))
            return out

        h = halted()
        if h:
            return result([], [], h + "_before_start", h, None, None, 0)
        cached = self._prefix_lookup(prompt, cache) if use_prefix_cache else 0
        rest = prompt[cached:]
        logits = None
        for i in range(0, len(rest), max(1, prefill_chunk)):
            h = halted()
            if h:
                return result([], [], h + "_in_prefill", h, None, None, cached)
            logits = self.forward(rest[i:i + prefill_chunk], cache)
        if use_prefix_cache:
            self._prefix_store(prompt, cache)
        t_prefill = time.monotonic()
        t_first = None
        out, logps = [], []
        finish = "length"
        stop_arr = np.array(sorted(stop_ids)) if stop_ids else None
        avoid_next = {}
        if avoid and avoid_ngram and avoid_ngram >= 2:
            for seq in avoid:
                seq = list(seq)
                for j in range(len(seq) - avoid_ngram + 1):
                    avoid_next.setdefault(tuple(seq[j:j + avoid_ngram - 1]), set()).add(seq[j + avoid_ngram - 1])
        self.last_avoided = 0
        u8 = Utf8Mask(byte_tokens, logits.shape[-1]) if byte_tokens else None
        grams = RepeatGuard(no_repeat_ngram, keep_whole) if no_repeat_ngram else None
        for _ in range(max_new_tokens):
            h = halted()
            if h:
                stopped, finish = h, h
                break
            z = logits.astype(np.float64)
            m = z.max()
            base_logp = z - m - np.log(np.exp(z - m).sum())
            z = z.copy()
            if len(out) < min_new_tokens and stop_arr is not None:  # see generate.generate
                z[stop_arr] = -np.inf
            if repetition_penalty and repetition_penalty != 1.0 and out:
                seen = np.array(sorted(set(out[-64:])))
                vals = z[seen]
                z[seen] = np.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
            if grams is not None:
                banned = grams.banned(out)
                if banned:
                    z[np.array(sorted(banned))] = -np.inf
            if avoid_next and len(out) >= avoid_ngram - 1:
                banned = avoid_next.get(tuple(out[len(out) - avoid_ngram + 1:]))
                if banned:
                    z[np.array(sorted(banned))] = -np.inf
                    self.last_avoided += 1
            if u8 is not None:
                u8.apply(z)
            if not np.isfinite(z).any():
                stopped = finish = "repetition"
                break
            if temperature <= 0:
                nxt = int(np.argmax(z))
            else:
                z = z / temperature
                if top_k:
                    kth = np.partition(z, -min(top_k, z.size))[-min(top_k, z.size)]
                    z[z < kth] = -np.inf
                p = np.exp(z - z.max())
                p /= p.sum()
                if 0 < top_p < 1:
                    order = np.argsort(-p, kind="stable")
                    sp = p[order]
                    cut = np.cumsum(sp) - sp > top_p
                    sp[cut] = 0
                    sp /= sp.sum()
                    nxt = int(order[rng.choice(sp.size, p=sp)])
                else:
                    nxt = int(rng.choice(p.size, p=p))
            logps.append(float(base_logp[nxt]))
            if t_first is None:
                t_first = time.monotonic()
            if nxt in stop_ids:
                stopped, finish = "stop_token", "stop"
                break
            out.append(nxt)
            if grams is not None:
                grams.push(out)
            if u8 is not None:
                u8.push(nxt)
            if no_repeat_ngram and len(out) >= 8 and len(set(out[-8:])) == 1:
                stopped = finish = "repetition"
                break
            if on_token is not None and on_token(nxt) is False:
                stopped = finish = "cancelled"
                break
            if len(out) >= max_new_tokens or cache.length >= limit:
                stopped = "max_tokens" if len(out) >= max_new_tokens else "context_full"
                finish = "length" if len(out) >= max_new_tokens else "context_full"
                break
            logits = self.forward([nxt], cache)
        if u8 is not None and u8.open:
            k = u8.open  # an unfinished multi-byte character (token limit): it would decode to U+FFFD
            out, logps = out[:-k], logps[:-k]
        res = result(out, logps, stopped, finish, t_prefill, t_first, cached)
        if u8 is not None:
            self.last_perf["dropped_bytes"] = u8.open
        return res


class RepeatGuard:
    """no_repeat_ngram over units: a token, or a whole keep_whole sequence. Without keep_whole
    this is the plain rule on tokens."""

    def __init__(self, n: int, keep_whole=()):
        self.n1 = n - 1
        self.keep = sorted({tuple(s) for s in keep_whole if len(s) >= 2}, key=len, reverse=True)
        self.units: list = []   # int (token) or tuple (a finished keep_whole sequence)

    def push(self, out):
        self.units.append(out[-1])
        for seq in self.keep:
            if len(out) >= len(seq) and tuple(out[-len(seq):]) == seq:
                left = len(seq)
                while left > 0:   # a shorter unit inside a longer one is swallowed by it
                    u = self.units[-1]
                    size = len(u) if isinstance(u, tuple) else 1
                    if size > left:
                        return
                    self.units.pop()
                    left -= size
                self.units.append(seq)
                return

    def banned(self, out) -> set:
        u, n1 = self.units, self.n1
        if len(u) < n1:
            return set()
        tail = u[-n1:] if n1 else []
        ban = {(x[0] if isinstance(x, tuple) else x) for x in
               (u[j + n1] for j in range(len(u) - n1) if u[j:j + n1] == tail)}
        if ban:
            for seq in self.keep:
                for k in range(1, len(seq)):
                    if seq[k] in ban and len(out) >= k and tuple(out[-k:]) == seq[:k]:
                        ban.discard(seq[k])
        return ban


class NpzMap:
    """Read-only view of an .npz whose members are numpy arrays: stored (uncompressed) members
    are returned as np.memmap views of the file itself (no copy, no extra disk); compressed
    members are read normally. Same `files` / `z[name]` interface as np.load for an npz."""

    def __init__(self, path):
        import zipfile
        self.path = str(path)
        self._zip = zipfile.ZipFile(self.path)
        self._info = {i.filename[:-4] if i.filename.endswith(".npy") else i.filename: i for i in self._zip.infolist()}
        self.files = list(self._info)
        self._f = open(self.path, "rb")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._zip.close()
        self._f.close()

    def __getitem__(self, name):
        import struct
        import zipfile
        info = self._info[name]
        if info.compress_type != zipfile.ZIP_STORED:
            with self._zip.open(info) as fh:
                return np.lib.format.read_array(fh, allow_pickle=False)
        self._f.seek(info.header_offset)
        local = self._f.read(30)
        n_name, n_extra = struct.unpack("<HH", local[26:30])
        start = info.header_offset + 30 + n_name + n_extra
        self._f.seek(start)
        version = np.lib.format.read_magic(self._f)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                                 else np.lib.format.read_array_header_2_0)(self._f)
        if dtype.hasobject:
            raise ValueError(f"{name}: object arrays are not supported")
        offset = self._f.tell()
        if int(np.prod(shape)) == 0 or dtype.itemsize == 0:
            return np.zeros(shape, dtype=dtype)
        return np.memmap(self.path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C")


def _limit_threads(n: int):
    """Best effort: BLAS thread pools are configured at import time via env vars."""
    import os
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, str(n))
    try:  # optional, present on many systems
        from threadpoolctl import threadpool_limits
        threadpool_limits(n)
    except Exception:
        pass


def benchmark(path, weights="fp32", prompt="안녕! 오늘 뭐 하고 놀까?", new_tokens=64, threads=0, kernel="auto") -> dict:
    """Load + one engine-sized prompt (system prompt included) + greedy decoding.
    Run one mode per process: VmHWM is a per-process high-water mark."""
    import platform
    import time

    from .chat_format import encode_dialogue
    from .langs import system_prompt
    from .tokenizer import Tokenizer

    def status(key):
        try:
            with open("/proc/self/status") as f:
                return next(int(l.split()[1]) / 1024 for l in f if l.startswith(key + ":"))
        except (OSError, StopIteration):
            return None

    rss0 = status("VmRSS")
    t0 = time.perf_counter()
    m = NumpyLM(path, weights=weights, threads=threads, kernel=kernel)
    load_s = time.perf_counter() - t0
    try:
        tok = Tokenizer(model_proto=m.tokenizer_proto)
        toks, _ = encode_dialogue(tok, [{"role": "user", "content": prompt}],
                                  system=system_prompt("ko", m.meta.get("profile")), add_generation_prompt=True)
    except Exception:  # noqa: BLE001  (test models carry no tokenizer)
        toks = [(7 * i + 3) % m.cfg.vocab_size for i in range(min(100, m.cfg.block_size // 2))]
    rss_loaded = status("VmRSS")
    m.generate(toks, set(), max_new_tokens=2, temperature=0)  # warm-up
    out = m.generate(toks, set(), max_new_tokens=new_tokens, temperature=0)
    perf = dict(m.last_perf)
    return {"backend": "numpy", "weights": weights, "kernel": m.kernel_name, "threads": threads,
            "load_s": round(load_s, 3), "prompt_tokens": len(toks), "prefill_s": perf["prefill_s"],
            "first_token_s": perf["first_token_s"], "new_tokens": len(out), "decode_s": perf["decode_s"],
            "tokens_per_s": perf["tokens_per_s"], "total_s": perf["total_s"],
            "weight_mb": round(m.weight_bytes() / 2**20, 1),
            "runtime_mb": {k: round(v / 2**20, 1) for k, v in m.runtime_bytes().items()},
            "rss_start_mb": rss0 and round(rss0, 1), "rss_loaded_mb": rss_loaded and round(rss_loaded, 1),
            "rss_mb": round(status("VmRSS") or 0, 1), "peak_rss_mb": round(status("VmHWM") or 0, 1),
            "machine": platform.machine(), "numpy": np.__version__}
