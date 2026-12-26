"""Random-weight Track B (hgai12, GQA) runtime files without PyTorch, for memory and
speed measurements on boards that cannot run torch (Raspberry Pi).

  python scripts/make_random_npz.py --arch C-gqa5-640x16 --quant int8 --tokenizer-from MODEL.npz --out c.int8.npz

The file has the exact names, shapes and quantization of `export_npz` on a real hgai12
checkpoint (checked by test_v12_quant against the torch export), so loading, RSS and
tokens/s match a trained model of that shape. Random weights say nothing about quality.
Peak memory while writing: one float32 tensor (the embedding) plus the quantized file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hgai11.npmodel import FORMAT, Q4_GROUP, _q8, quant_q4  # noqa: E402
from hgai12.archcalc import CANDIDATES, NEXTGEN, V11_PI  # noqa: E402


def shapes(arch):
    d, H, KV, F = arch.n_embd, arch.n_head, arch.n_kv_head, arch.ffn_hidden
    D = d // H
    out = [("embed.weight", (arch.vocab_size, d))]
    for i in range(arch.n_layer):
        p = f"blocks.{i}."
        out += [(p + "n1.weight", (d,)), (p + "attn.qkv.weight", ((H + 2 * KV) * D, d)), (p + "attn.proj.weight", (d, H * D)),
                (p + "n2.weight", (d,)), (p + "ff.gate.weight", (F, d)), (p + "ff.up.weight", (F, d)), (p + "ff.down.weight", (d, F))]
    return out + [("norm.weight", (d,))]


def config(arch):
    return {"vocab_size": arch.vocab_size, "block_size": arch.block_size, "n_embd": arch.n_embd, "n_head": arch.n_head,
            "n_kv_head": arch.n_kv_head, "n_layer": arch.n_layer, "ffn_hidden": arch.ffn_hidden, "dropout": 0.0,
            "rope_base": 10000.0, "tie_embeddings": True}


def make(arch, quant, tokenizer: bytes, out, seed=0):
    rng = np.random.default_rng(seed)
    arrays = {}
    for name, shp in shapes(arch):
        if len(shp) == 1:
            arrays[name] = np.ones(shp, dtype=np.float32)
            continue
        w = rng.standard_normal(shp, dtype=np.float32) * np.float32(0.02)
        if quant == "int4" and name != "embed.weight" and w.shape[1] % Q4_GROUP == 0:
            arrays[name + ".q4"], arrays[name + ".g4"] = quant_q4(w)
        else:
            arrays[name + ".q"], arrays[name + ".s"] = _q8(w)
        del w
    meta = {"version": "hgai12-random", "step": 0, "mode": "random", "approved": None, "format": FORMAT, "quant": quant,
            "note": "random weights: memory and speed only"}
    arrays["config.json"] = np.frombuffer(json.dumps(config(arch)).encode(), dtype=np.uint8)
    arrays["meta.json"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    arrays["tokenizer"] = np.frombuffer(tokenizer, dtype=np.uint8)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        np.savez(f, **arrays)
    return {"out": str(out), "arch": arch.name, "quant": quant, "mb": round(out.stat().st_size / 2**20, 2)}


def main():
    names = {a.name: a for a in CANDIDATES + [V11_PI] + NEXTGEN}
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=sorted(names))
    ap.add_argument("--quant", default="int8", choices=("int8", "int4"))
    ap.add_argument("--tokenizer-from", required=True, help="an existing .npz (its embedded tokenizer is copied)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arch = names[a.arch]
    if not arch.tie_embeddings:
        raise SystemExit("untied heads are not supported by the numpy runtime")
    with np.load(a.tokenizer_from, allow_pickle=False) as z:
        tok = bytes(z["tokenizer"])
    print(json.dumps(make(arch, a.quant, tok, a.out)))


if __name__ == "__main__":
    main()
