"""Analytic size, memory and compute of Track B configurations (no torch needed).

Every number here is arithmetic on the configuration. The runtime numbers that
matter for the Raspberry Pi (RSS, latency) must be measured: see
scripts/arch_study_v12.py, which instantiates each model and checks these
counts against the real parameter tensors.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Arch:
    name: str
    n_embd: int
    n_layer: int
    n_head: int
    n_kv_head: int
    ffn_hidden: int
    vocab_size: int = 32000
    block_size: int = 1024
    tie_embeddings: bool = True

    @property
    def head_dim(self):
        return self.n_embd // self.n_head

    def model_kwargs(self):
        d = asdict(self)
        d.pop("name")
        return d


# Candidates near 100M parameters (32K vocabulary, tied embeddings unless noted).
CANDIDATES = [
    Arch("A-mha-768x12", 768, 12, 12, 12, 2048),
    Arch("B-gqa3-768x12", 768, 12, 12, 4, 2048),
    Arch("C-gqa5-640x16", 640, 16, 10, 2, 2048),
    Arch("D-gqa4-512x24", 512, 24, 8, 2, 1792),
    Arch("E-gqa7-896x10", 896, 10, 14, 2, 2176),   # head_dim 64, 7:1 groups
    Arch("F-untied-640x14", 640, 14, 10, 2, 2048, tie_embeddings=False),
]
# Reference: the deployed 26.45M model (hgai11 "pi" preset, 32K vocab, MHA, context 512).
V11_PI = Arch("v11-pi-26M", 384, 8, 6, 6, 1024, block_size=512)
# Next-generation direction comparison (separate research track; the deployed model is kept as the
# ultra-light line). The 24K vocabulary saves 8,000 x 384 = 3.07M embedding parameters, which are
# spent on two more layers of the same width (26.95M, +1.9% vs v11-pi-26M). The 100M candidate is
# the best pilot-1 architecture (E-gqa7-896x10). All use context 512 in the comparison.
NEXTGEN = [
    Arch("ng-24k-384x10", 384, 10, 6, 6, 1024, vocab_size=24000, block_size=512),
]


def params(a: Arch) -> dict:
    d, hd = a.n_embd, a.head_dim
    attn = d * (a.n_head + 2 * a.n_kv_head) * hd + a.n_head * hd * d
    ffn = 3 * d * a.ffn_hidden
    per_layer = attn + ffn + 2 * d
    emb = a.vocab_size * d
    total = emb + a.n_layer * per_layer + d + (0 if a.tie_embeddings else emb)
    return {"total": total, "embedding": emb, "per_layer": per_layer, "attention_per_layer": attn,
            "ffn_per_layer": ffn, "non_embedding": total - emb * (1 if a.tie_embeddings else 2)}


def weight_bytes(a: Arch, quant: str) -> int:
    """Bytes of the stored weights: per-output-row fp32 scales for int8/int4 (as in
    hgai11.npmodel), norms kept fp32. int4 packs two weights per byte (group size =
    row, the simplest scheme; finer groups add scale bytes)."""
    p = params(a)
    norms = (2 * a.n_layer + 1) * a.n_embd
    matrices = p["total"] - norms
    rows = (a.vocab_size * (1 if a.tie_embeddings else 2)
            + a.n_layer * ((a.n_head + 2 * a.n_kv_head) * a.head_dim + a.n_embd + 2 * a.ffn_hidden + a.n_embd))
    per = {"fp32": 4.0, "fp16": 2.0, "int8": 1.0, "int4": 0.5}[quant]
    scales = 0 if quant in ("fp32", "fp16") else rows * 4
    return int(matrices * per + scales + norms * 4)


def kv_cache_bytes(a: Arch, context: int, dtype_bytes: int = 4) -> int:
    return 2 * a.n_layer * a.n_kv_head * a.head_dim * context * dtype_bytes


def decode_buffers_bytes(a: Arch, prefill_chunk: int = 16) -> int:
    """fp32 working set of the numpy runtime for one prefill chunk: residual, qkv,
    ffn activations, attention scores over the full context, logits, and the
    int8 dequantization scratch (largest matrix)."""
    d, T, S = a.n_embd, prefill_chunk, a.block_size
    act = T * (2 * d + (a.n_head + 2 * a.n_kv_head) * a.head_dim + 3 * a.ffn_hidden)
    att = a.n_head * T * S
    logits = a.vocab_size
    scratch = max(a.ffn_hidden * d, (a.n_head + 2 * a.n_kv_head) * a.head_dim * d, 2048 * d)
    return 4 * (act + att + logits + scratch)


def flops_per_token_forward(a: Arch, context: int) -> int:
    """Matmul FLOPs (2 per multiply-add) for one token at position `context`."""
    p = params(a)
    dense = 2 * (p["total"] - (a.vocab_size * a.n_embd if not a.tie_embeddings else 0))  # head counted via tied emb
    attn = 2 * 2 * a.n_layer * a.n_head * a.head_dim * context                           # QK^T and AV
    return dense + attn


def training_flops(a: Arch, tokens: float) -> float:
    """~3x forward (forward + backward), average attention context = block/2."""
    return 3.0 * flops_per_token_forward(a, a.block_size // 2) * tokens


def summary(a: Arch, tokens: float = 2e9) -> dict:
    p = params(a)
    mb = lambda b: round(b / 2**20, 1)
    return {"name": a.name, "config": a.model_kwargs(), "params": p["total"], "non_embedding": p["non_embedding"],
            "embedding_share": round(p["embedding"] / p["total"], 3),
            "weights_mb": {q: mb(weight_bytes(a, q)) for q in ("fp32", "fp16", "int8", "int4")},
            "kv_cache_mb": {"fp32@512": mb(kv_cache_bytes(a, 512)), "fp32@1024": mb(kv_cache_bytes(a, 1024)),
                            "fp16@1024": mb(kv_cache_bytes(a, 1024, 2)), "fp16@2048": mb(kv_cache_bytes(a, 2048, 2))},
            "buffers_mb": mb(decode_buffers_bytes(a)),
            "forward_gflop_per_token@512": round(flops_per_token_forward(a, 512) / 1e9, 3),
            "training_pflop": round(training_flops(a, tokens) / 1e15, 1),
            "decode_bytes_read_per_token_int8_mb": mb(weight_bytes(a, "int8") + kv_cache_bytes(a, 512))}
