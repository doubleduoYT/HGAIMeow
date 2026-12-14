"""PyTorch-free inference backend (numpy only).

Why: installing PyTorch on a Raspberry Pi 3B (1 GB RAM) can exhaust memory
and drop the SSH connection. This backend needs only numpy and
sentencepiece, both available as Debian packages (python3-numpy,
python3-sentencepiece), so the Pi needs no pip install at all.

File format (`.npz`, written by `export_npz` on a machine that has torch):
  config.json, meta.json      model shape and checkpoint metadata
  tokenizer                   SentencePiece model proto (uint8)
  <name>.q  int8 weights + <name>.s  float32 per-output-row scales   (int8 export)
  <name>                      float32 / float16 tensors (norm weights, or fp16 export)

Weights are symmetric per-row int8 (~4x smaller than fp32). At load time
`weights="fp32"` dequantizes once (fastest, ~4 bytes/param of RAM) and
`weights="int8"` keeps int8 in memory and rescales on the fly (~1 byte/param,
slower). The forward pass, KV cache and sampling mirror model.py/generate.py.
"""
from __future__ import annotations

import json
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
        if quant == "int8" and two_d:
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


class _Linear:
    """y = x @ W.T for W [out, in]; int8 mode keeps W quantized."""

    __slots__ = ("wt", "q", "s")

    def __init__(self, w=None, q=None, s=None, keep_int8=False):
        if keep_int8:
            self.wt, self.q, self.s = None, np.ascontiguousarray(q.T), s.astype(np.float32)
        else:
            if w is None:
                w = q.astype(np.float32) * s[:, None]
            self.wt, self.q, self.s = np.ascontiguousarray(w.astype(np.float32).T), None, None

    def __call__(self, x):
        if self.wt is not None:
            return x @ self.wt
        return (x @ self.q.astype(np.float32)) * self.s

    @property
    def nbytes(self):
        return self.wt.nbytes if self.wt is not None else self.q.nbytes + self.s.nbytes


class NpKVCache:
    def __init__(self, n_layer):
        self.k = [None] * n_layer
        self.v = [None] * n_layer

    @property
    def length(self):
        return 0 if self.k[0] is None else self.k[0].shape[1]

    def update(self, i, k, v):
        if self.k[i] is not None:
            k = np.concatenate((self.k[i], k), 1)
            v = np.concatenate((self.v[i], v), 1)
        self.k[i], self.v[i] = k, v
        return k, v


class NumpyLM:
    def __init__(self, path, weights: str = "fp32", threads: int = 0):
        if threads:
            _limit_threads(threads)
        z = np.load(path, allow_pickle=False)
        self.cfg = NpConfig(**{k: v for k, v in json.loads(bytes(z["config.json"]).decode()).items()
                               if k in NpConfig.__dataclass_fields__})
        self.meta = json.loads(bytes(z["meta.json"]).decode())
        self.tokenizer_proto = bytes(z["tokenizer"])
        keep = weights == "int8"
        self.weights = weights

        def get(name):
            if name + ".q" in z:
                return None, z[name + ".q"], z[name + ".s"]
            return z[name].astype(np.float32), None, None

        # Embedding (also the tied output head).
        w, q, s = get("embed.weight")
        if keep and q is not None:
            self.emb_q, self.emb_s, self.emb = q, s.astype(np.float32), None
        else:
            self.emb = w if w is not None else q.astype(np.float32) * s[:, None]
            self.emb_q = self.emb_s = None
        self.layers = []
        for i in range(self.cfg.n_layer):
            L = {"n1": z[f"blocks.{i}.n1.weight"].astype(np.float32),
                 "n2": z[f"blocks.{i}.n2.weight"].astype(np.float32)}
            for lin in LINEAR:
                w, q, s = get(f"blocks.{i}.{lin}.weight")
                L[lin] = _Linear(w, q, s, keep_int8=keep and q is not None)
            self.layers.append(L)
        self.norm = z["norm.weight"].astype(np.float32)
        hd = self.cfg.n_embd // self.cfg.n_head
        half = hd // 2
        inv = 1.0 / (self.cfg.rope_base ** (np.arange(half, dtype=np.float32) / half))
        ang = np.outer(np.arange(self.cfg.block_size, dtype=np.float32), inv)
        self.cos, self.sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

    # -- helpers
    def num_params(self) -> int:
        c = self.cfg
        per = 4 * c.n_embd * c.n_embd + 3 * c.n_embd * c.ffn_hidden + 2 * c.n_embd
        return c.vocab_size * c.n_embd + c.n_layer * per + c.n_embd

    def weight_bytes(self) -> int:
        emb = self.emb.nbytes if self.emb is not None else self.emb_q.nbytes + self.emb_s.nbytes
        return emb + sum(L[n].nbytes for L in self.layers for n in LINEAR)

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
        return self.emb_q[ids].astype(np.float32) * self.emb_s[ids][:, None]

    def _logits(self, h):
        # matrix @ vector keeps the [vocab, dim] table contiguous (BLAS gemv);
        # h @ emb.T on a transposed view falls off the fast path in numpy.
        if self.emb is not None:
            return (self.emb @ h[0])[None]
        # Bound the temporary fp32 cast to ~1.5 MiB at d=384 on Pi.
        result = np.empty(len(self.emb_q), dtype=np.float32)
        for start in range(0, len(result), 1024):
            rows = slice(start, start + 1024)
            result[rows] = self.emb_q[rows].astype(np.float32) @ h[0]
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
            return (h @ self.emb_q.astype(np.float32).T) * self.emb_s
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
                 repetition_penalty=1.1, seed=None, return_logprob=False, deadline=None, min_new_tokens=0):
        limit = self.cfg.block_size
        max_new_tokens = min(max_new_tokens, limit - 1)
        prompt = list(prompt)[-(limit - max_new_tokens):]
        rng = np.random.default_rng(seed)
        cache = NpKVCache(self.cfg.n_layer)
        logits = self.forward(prompt, cache)
        out, logps = [], []
        for _ in range(max_new_tokens):
            if deadline is not None and time.monotonic() > deadline:
                break
            z = logits.astype(np.float64)
            m = z.max()
            base_logp = z - m - np.log(np.exp(z - m).sum())
            z = z.copy()
            if len(out) < min_new_tokens and stop_ids:  # see generate.generate
                z[np.array(sorted(stop_ids))] = -np.inf
            if repetition_penalty and repetition_penalty != 1.0 and out:
                seen = np.array(sorted(set(out[-64:])))
                vals = z[seen]
                z[seen] = np.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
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
            if nxt in stop_ids:
                break
            out.append(nxt)
            if len(out) >= max_new_tokens or cache.length >= limit:
                break
            logits = self.forward([nxt], cache)
        if return_logprob:
            return out, (sum(logps) / len(logps) if logps else float("-inf"))
        return out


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


def benchmark(path, weights="fp32", prompt="안녕! 오늘 뭐 하고 놀까?", new_tokens=64, threads=0) -> dict:
    import platform
    import resource
    import time

    from .chat_format import encode_dialogue
    from .tokenizer import Tokenizer

    t0 = time.perf_counter()
    m = NumpyLM(path, weights=weights, threads=threads)
    load_s = time.perf_counter() - t0
    tok = Tokenizer(model_proto=m.tokenizer_proto)
    toks, _ = encode_dialogue(tok, [{"role": "user", "content": prompt}], add_generation_prompt=True)
    m.generate(toks, set(), max_new_tokens=2, temperature=0)
    t0 = time.perf_counter()
    m.generate(toks, set(), max_new_tokens=1, temperature=0)
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = m.generate(toks, set(), max_new_tokens=new_tokens, temperature=0)
    dt = time.perf_counter() - t0
    # VmHWM belongs to this process image; ru_maxrss also keeps the high-water mark of
    # whatever ran before exec (e.g. a parent that had a training checkpoint loaded).
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KiB on Linux
    try:
        with open("/proc/self/status") as f:
            rss = next(int(l.split()[1]) / 1024 for l in f if l.startswith("VmHWM:"))
    except (OSError, StopIteration):
        pass
    return {"backend": "numpy", "weights": weights, "load_s": round(load_s, 3), "prompt_tokens": len(toks),
            "first_token_s": round(first, 4), "response_s": round(dt, 4), "new_tokens": len(out), "tokens_per_s": round(len(out) / dt, 2),
            "weight_mb": round(m.weight_bytes() / 2**20, 1), "peak_rss_mb": round(rss, 1),
            "machine": platform.machine(), "numpy": np.__version__}
