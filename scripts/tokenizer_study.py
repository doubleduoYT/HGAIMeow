"""16K / 24K / 32K tokenizer comparison on the same multilingual corpus (study only).

  python scripts/tokenizer_study.py --data work/build --out out/ [--chars-per-lang 4000000] [--vocabs 16000,24000,32000]

Training text: documents decoded from the packed pretraining corpus
(`pretrain.train.bin` + `pretrain.train.lang.bin`, packed with the current 32K tokenizer),
the same number of characters per language. Held-out text: `pretrain.val.texts.jsonl`
(raw validation documents, never in the training split).

Every vocabulary is trained with the same settings as the production tokenizer
(unigram, byte fallback, split digits, NFKC, special tokens); the 32K one is retrained
on this sample too, so the comparison is between vocabulary sizes, not corpora. The
production 32K tokenizer is reported alongside as the reference.

Reported per vocabulary and language: tokens per character, bytes per token, byte-fallback
share, weighted character coverage, the characters a 512-token context holds, and the
parameter split of the 26.45M model (and of a same-size model that spends the saved
embedding parameters on more layers).

A different tokenizer means a different model lineage: none of the existing checkpoints
can be continued with it (train.py refuses data packed with another tokenizer). This
script writes only new files under --out.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hgai11.langs import LANGS  # noqa: E402
from hgai11.tokaudit import audit_texts  # noqa: E402
from hgai11.tokenizer import Tokenizer, train_tokenizer  # noqa: E402

D, L, FFN, BLOCK = 384, 8, 1024, 512


def body_params(d=D, layers=L, ffn=FFN):
    per_layer = 4 * d * d + 3 * d * ffn + 2 * d   # attention q,k,v,o + SwiGLU + 2 RMSNorm
    return layers * per_layer + d                  # + final norm


def allocation(vocab, tied=True):
    emb = vocab * D
    body = body_params()
    total = emb * (1 if tied else 2) + body
    out = {"vocab": vocab, "tied": tied, "embedding": emb, "body": body, "total": total,
           "embedding_share": round(emb * (1 if tied else 2) / total, 3),
           "int8_mb": round(total / 2**20, 1)}
    return out


def same_size_layers(vocab, budget):
    """Layers of the same width that fit in `budget` params with this vocabulary (tied)."""
    per_layer = body_params(layers=1) - D
    return int((budget - vocab * D - D) // per_layer)


def sample_corpus(data: Path, chars_per_lang: int, tok: Tokenizer, seed=0):
    ids = np.memmap(data / "pretrain.train.bin", dtype=np.uint16, mode="r")
    lang = np.memmap(data / "pretrain.train.lang.bin", dtype=np.uint8, mode="r")
    assert len(ids) == len(lang)
    rng = np.random.default_rng(seed)
    got = {lg: [] for lg in LANGS}
    size = {lg: 0 for lg in LANGS}
    eos = tok.eos
    span = 400_000
    tries = 0
    while any(size[lg] < chars_per_lang for lg in LANGS) and tries < 4000:
        tries += 1
        start = int(rng.integers(0, max(1, len(ids) - span)))
        chunk = np.asarray(ids[start:start + span])
        lchunk = np.asarray(lang[start:start + span])
        cuts = np.flatnonzero(chunk == eos)
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a < 8:
                continue
            code = int(lchunk[a + 1])
            if code >= len(LANGS):
                continue
            lg = LANGS[code]
            if size[lg] >= chars_per_lang:
                continue
            text = tok.decode(chunk[a + 1:b].tolist())
            got[lg].append(text)
            size[lg] += len(text)
    return got, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory with pretrain.train.bin, .train.lang.bin, .val.texts.jsonl, hgai11_spm.model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocabs", default="16000,24000,32000")
    ap.add_argument("--chars-per-lang", type=int, default=4_000_000)
    ap.add_argument("--coverage", type=float, default=0.9999)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prod = Tokenizer(data / "hgai11_spm.model")
    t0 = time.time()
    corpus, size = sample_corpus(data, a.chars_per_lang, prod)
    print("sampled chars per language", size, f"{time.time() - t0:.0f}s", file=sys.stderr)
    held = {}
    for line in (data / "pretrain.val.texts.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        held.setdefault(r["lang"], []).append(r["text"])
    # the same number of characters per language goes into every tokenizer
    docs = [d for lg in LANGS for d in corpus[lg]]
    np.random.default_rng(1).shuffle(docs)
    report = {"sample_chars": size, "held_out_texts": {k: len(v) for k, v in held.items()},
              "production_tokenizer_sha256": hashlib.sha256(prod.proto).hexdigest(), "tokenizers": {}}
    toks = {"production-32000": prod}
    requested = {"production-32000": 32000}
    for v in map(int, a.vocabs.split(",")):
        t = time.time()
        path = train_tokenizer(docs, out / f"study_spm_{v}", vocab_size=v, character_coverage=a.coverage,
                               max_sentences=3_000_000)
        toks[f"retrained-{v}"] = Tokenizer(path)
        requested[f"retrained-{v}"] = v
        print(f"trained {v} in {time.time() - t:.0f}s", file=sys.stderr)
    budget = allocation(32000)["total"]
    for name, tok in toks.items():
        langs = {}
        for lg in LANGS:
            r = audit_texts(tok, held.get(lg, []))
            r["chars_in_context"] = round(BLOCK * r["chars_per_token"])
            langs[lg] = {k: r[k] for k in ("tokens", "chars", "tokens_per_char", "chars_per_token", "bytes_per_token",
                                           "byte_token_share", "coverage_weighted", "chars_in_context", "roundtrip_ok")}
        tot_tokens = sum(x["tokens"] for x in langs.values())
        v = tok.vocab_size
        report["tokenizers"][name] = {
            "vocab_size": v, "requested_vocab": requested[name], "held_out_tokens": tot_tokens, "languages": langs,
            "allocation_tied": allocation(v), "allocation_untied": allocation(v, tied=False),
            "same_26_45M_budget_layers": same_size_layers(v, budget)}
        print(name, v, "held-out tokens", tot_tokens,
              {lg: langs[lg]["tokens_per_char"] for lg in LANGS}, file=sys.stderr)
    base = report["tokenizers"]["retrained-32000"]["held_out_tokens"] if "retrained-32000" in report["tokenizers"] else None
    if base:
        for r in report["tokenizers"].values():
            r["tokens_vs_retrained_32k"] = round(r["held_out_tokens"] / base, 3)
    (out / "tokenizer_study.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    lines = ["| tokenizer | vocab | held-out tokens (× 32K retrained) | embedding share | layers at 26.45M | "
             + " | ".join(f"{lg} tok/char" for lg in LANGS) + " |", "|" + "---|" * (5 + len(LANGS))]
    for name, r in report["tokenizers"].items():
        lines.append(f"| {name} | {r['vocab_size']} | {r['held_out_tokens']} ({r.get('tokens_vs_retrained_32k')}) | "
                     f"{r['allocation_tied']['embedding_share']} | {r['same_26_45M_budget_layers']} | "
                     + " | ".join(str(r['languages'][lg]['tokens_per_char']) for lg in LANGS) + " |")
    (out / "tokenizer_study.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
