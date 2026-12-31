"""NumPy runtime for Track B checkpoints (grouped-query attention).

Same npz format and loader as hgai11.npmodel (export_npz is reused unchanged);
only the attention split and the KV cache shape differ: the cache holds
n_kv_head heads, which is where GQA saves memory on the Pi.
"""
from __future__ import annotations

import json
import os

import numpy as np

from hgai11.npmodel import NpKVCache, NumpyLM


class NumpyLM12(NumpyLM):
    default_decode_threads = 3

    def __init__(self, path, **kw):
        with np.load(path, allow_pickle=False) as z:
            raw = json.loads(bytes(z["config.json"]).decode())
        self.n_kv_head = int(raw.get("n_kv_head") or raw["n_head"])
        if not raw.get("tie_embeddings", True):
            raise NotImplementedError("untied output head: not supported by the numpy runtime yet")
        # Pi defaults for this model, chosen on the Raspberry Pi 3B (reports/nextgen105/PI_BENCH.md): INT8 weights,
        # decode on 3 threads, float activations (int8 activations were slower here). The environment still wins.
        unset = "HGAI_DECODE_THREADS" not in os.environ
        if unset:
            os.environ["HGAI_DECODE_THREADS"] = str(self.default_decode_threads)
        try:
            super().__init__(path, **kw)
        finally:
            if unset:   # only for this model: a 26M model loaded later keeps its own default
                os.environ.pop("HGAI_DECODE_THREADS", None)
        # Prompt KV prefixes of earlier requests: with 2 KV heads a token costs 10 KB here (E-gqa7: 10 layers x
        # 2 heads x 64 x K,V x 4 B), so 384 tokens are about 4 MB. HGAI_PREFIX_CACHE=0 turns it off.
        self.prefix_cache_tokens = 0 if os.environ.get("HGAI_PREFIX_CACHE", "") == "0" else 384

    def new_cache(self) -> NpKVCache:
        if self._cache is None:
            c = self.cfg
            self._cache = NpKVCache(c.n_layer, c.block_size, self.n_kv_head, c.n_embd // c.n_head)
        return self._cache.reset()

    def num_params(self) -> int:
        c = self.cfg
        hd = c.n_embd // c.n_head
        attn = c.n_embd * (c.n_head + 2 * self.n_kv_head) * hd + c.n_head * hd * c.n_embd
        per = attn + 3 * c.n_embd * c.ffn_hidden + 2 * c.n_embd
        return c.vocab_size * c.n_embd + c.n_layer * per + c.n_embd

    def forward(self, ids, cache: NpKVCache, all_positions: bool = False):
        c = self.cfg
        start = cache.length
        T = len(ids)
        if start + T > c.block_size:
            raise ValueError(f"sequence {start + T} exceeds block_size {c.block_size}")
        H, KV, D = c.n_head, self.n_kv_head, c.n_embd // c.n_head
        G = H // KV
        x = self._embed(np.asarray(ids, dtype=np.int64)).astype(np.float32)
        scale = np.float32(1.0 / np.sqrt(D))
        for i, L in enumerate(self.layers):
            h = self._rms(x, L["n1"])
            qkv = L["attn.qkv"](h)
            q = qkv[:, :H * D].reshape(T, H, D).transpose(1, 0, 2)
            k = qkv[:, H * D:(H + KV) * D].reshape(T, KV, D).transpose(1, 0, 2)
            v = qkv[:, (H + KV) * D:].reshape(T, KV, D).transpose(1, 0, 2)
            q, k = self._rope(q, start), self._rope(k, start)
            k, v = cache.update(i, k, v)
            S = k.shape[1]
            # [KV, G*T, D] @ [KV, D, S]: each KV head serves its G query heads without copying K/V.
            qg = q.reshape(KV, G * T, D)
            att = (qg @ k.transpose(0, 2, 1)) * scale
            if T > 1:
                mask = np.triu(np.ones((T, S), dtype=bool), k=S - T + 1)
                att = np.where(np.tile(mask, (G, 1))[None], -np.inf, att)
            att = att - att.max(-1, keepdims=True)
            att = np.exp(att)
            att /= att.sum(-1, keepdims=True)
            y = (att @ v).reshape(H, T, D).transpose(1, 0, 2).reshape(T, H * D)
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
            for s0 in range(0, self.emb_q.shape[0], 2048):
                out[:, s0:s0 + 2048] = h @ self.emb_q[s0:s0 + 2048].astype(np.float32).T
            return out * self.emb_s
        x = self._rms(x[-1:], self.norm)
        return self._logits(x)[0]
