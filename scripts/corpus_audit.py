"""Quality and duplication audit of a packed pretraining corpus (<prefix>.train.bin, uint16 tokens; documents
separated by EOS=3; <prefix>.train.lang.bin gives each token's language).

    python scripts/corpus_audit.py --data work/build/pretrain --tokenizer work/build/hgai11_spm.model --out audit.json

Measures, overall and per language:
- documents, tokens, document length percentiles;
- exact duplicate documents (same tokens): extra copies and their token share;
- repeated 64-token spans: aligned 64-token chunks of a document that also occur elsewhere (boilerplate,
  templates, near-copies), as a share of all chunks;
- near-duplicate documents: MinHash (64 permutations, 5-token shingles, 16 bands x 4 rows) over a sample;
- held-out leakage: validation 64-token chunks that also occur in training;
- simple quality signals on a decoded sample per language: replacement characters, URLs, digit share,
  very short documents, repeated lines, characters of another script.
Read-only: it never changes the corpus.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hgai11.langs import LANGS  # noqa: E402

EOS = 3
CH = 64


def docs_of(tokens: np.ndarray):
    """(start, end) of each document."""
    ends = np.flatnonzero(tokens == EOS)
    starts = np.concatenate([[0], ends[:-1] + 1]) if len(ends) else np.array([0])
    if not len(ends) or ends[-1] != len(tokens) - 1:
        ends = np.concatenate([ends, [len(tokens)]])
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e > s]


def chunk_hashes(tokens, s, e):
    n = (e - s) // CH
    if n == 0:
        return np.zeros(0, dtype=np.uint64)
    a = np.asarray(tokens[s:s + n * CH], dtype=np.uint64).reshape(n, CH)
    # polynomial hash over the chunk, vectorized (collisions are negligible at 2^64)
    h = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(CH):
            h = h * np.uint64(1099511628211) + a[:, j] + np.uint64(1)
    return h


_P = (1 << 61) - 1


def minhash(tok, rng_a, rng_b):
    if len(tok) < 5:
        return None
    t = np.asarray(tok, dtype=np.uint64)
    with np.errstate(over="ignore"):
        sh = (t[:-4] * np.uint64(1000003) ** np.uint64(4) + t[1:-3] * np.uint64(1000003) ** np.uint64(3)
              + t[2:-2] * np.uint64(1000003) ** np.uint64(2) + t[3:-1] * np.uint64(1000003) + t[4:])
        sh = np.unique(sh % np.uint64(_P))
        v = (rng_a[:, None] * sh[None, :] + rng_b[:, None]) % np.uint64(_P)
    return v.min(axis=1)


URL = re.compile(r"https?://|www\.")
SCRIPTS = {"ko": r"[가-힣]", "ja": r"[\u3040-\u30ff\u4e00-\u9fff]", "zh-Hans": r"[\u4e00-\u9fff]", "zh-Hant": r"[\u4e00-\u9fff]",
           "ru": r"[а-яА-ЯёЁ]", "en": r"[A-Za-z]", "es": r"[A-Za-zñÑáéíóú]", "pt": r"[A-Za-zãõçÇáéíóú]"}


def quality(text: str, lang: str):
    n = max(1, len(text))
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    letters = re.findall(r"[^\W\d_]", text)
    own = len(re.findall(SCRIPTS.get(lang, r"\w"), text))
    return {"replacement": text.count("\ufffd") / n, "url": len(URL.findall(text)) / max(1, len(text.split())),
            "digits": sum(c.isdigit() for c in text) / n,
            "repeated_lines": (len(lines) - len(set(lines))) / max(1, len(lines)),
            "other_script": 1 - own / max(1, len(letters))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--minhash-docs", type=int, default=60000, help="documents sampled for near-duplicate search")
    ap.add_argument("--quality-docs", type=int, default=1500, help="decoded documents per language")
    a = ap.parse_args(argv)
    tr = np.memmap(f"{a.data}.train.bin", dtype=np.uint16, mode="r")
    va = np.memmap(f"{a.data}.val.bin", dtype=np.uint16, mode="r")
    lp = Path(f"{a.data}.train.lang.bin")
    lang = np.memmap(lp, dtype=np.uint8, mode="r") if lp.exists() else None
    name = lambda i: LANGS[i] if i < len(LANGS) else "?"
    docs = docs_of(tr)
    dl = np.array([e - s for s, e in docs])
    dlang = [name(int(lang[s])) if lang is not None else "?" for s, _ in docs]
    rep = {"tokens": int(len(tr)), "val_tokens": int(len(va)), "documents": len(docs),
           "doc_tokens_pct": {p: int(np.percentile(dl, p)) for p in (5, 25, 50, 75, 95, 99)}}
    by = defaultdict(lambda: Counter())
    for (s, e), L in zip(docs, dlang):
        by[L]["documents"] += 1
        by[L]["tokens"] += e - s
        by[L]["short_docs_lt32"] += (e - s) < 32

    # exact duplicate documents
    seen = {}
    for i, (s, e) in enumerate(docs):
        k = hash(tr[s:e].tobytes())
        if k in seen:
            by[dlang[i]]["exact_dup_docs"] += 1
            by[dlang[i]]["exact_dup_tokens"] += e - s
        else:
            seen[k] = i
    del seen
    print("exact done", file=sys.stderr, flush=True)

    # repeated 64-token chunks
    hs, owner = [], []
    for i, (s, e) in enumerate(docs):
        h = chunk_hashes(tr, s, e)
        hs.append(h)
        owner.append(np.full(len(h), i, dtype=np.int32))
    H = np.concatenate(hs) if hs else np.zeros(0, np.uint64)
    O = np.concatenate(owner) if owner else np.zeros(0, np.int32)
    del hs, owner
    order = np.argsort(H, kind="stable")
    Hs = H[order]
    dup = np.zeros(len(H), bool)
    if len(Hs) > 1:
        same = Hs[1:] == Hs[:-1]
        d = np.zeros(len(Hs), bool)
        d[1:] |= same
        d[:-1] |= same
        dup[order] = d
    Ls = np.array(dlang)[O] if len(O) else np.array([])
    for L in set(dlang):
        m = Ls == L
        by[L]["chunks64"] += int(m.sum())
        by[L]["repeated_chunks64"] += int((dup & m).sum())
    rep["repeated_chunks64_share"] = round(float(dup.mean()), 4) if len(dup) else 0.0
    # held-out leakage
    vdocs = docs_of(va)
    vh = np.concatenate([chunk_hashes(va, s, e) for s, e in vdocs]) if vdocs else np.zeros(0, np.uint64)
    rep["val_chunks64"] = int(len(vh))
    rep["val_chunks64_in_train"] = int(np.isin(vh, Hs).sum()) if len(vh) else 0
    del H, Hs, order, dup, O
    print("chunks done", file=sys.stderr, flush=True)

    # near-duplicates (MinHash LSH on a sample)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(docs), size=min(a.minhash_docs, len(docs)), replace=False)
    ra = rng.integers(1, _P, 64, dtype=np.uint64)
    rb = rng.integers(0, _P, 64, dtype=np.uint64)
    buckets = defaultdict(list)
    sig = {}
    for i in pick:
        s, e = docs[i]
        m = minhash(tr[s:min(e, s + 4096)], ra, rb)
        if m is None:
            continue
        sig[int(i)] = m
        for b in range(16):
            buckets[(b, m[b * 4:(b + 1) * 4].tobytes())].append(int(i))
    near = set()
    for ids in buckets.values():
        if len(ids) > 1:
            base = ids[0]
            for j in ids[1:]:
                if (sig[base] == sig[j]).mean() >= 0.8:
                    near.add(j)
    nd = Counter(dlang[i] for i in near)
    sampled = Counter(dlang[i] for i in sig)
    rep["near_dup_sample"] = {"documents": len(sig), "near_duplicates_jaccard_ge_0.8": len(near),
                              "share": round(len(near) / max(1, len(sig)), 4)}
    print("minhash done", file=sys.stderr, flush=True)

    # quality signals on decoded text
    qual = {}
    if a.tokenizer:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=a.tokenizer)
        idx = defaultdict(list)
        for i in rng.permutation(len(docs)):
            if len(idx[dlang[i]]) < a.quality_docs:
                idx[dlang[i]].append(int(i))
        for L, ids in idx.items():
            rows = [quality(sp.decode(tr[docs[i][0]:docs[i][1]].astype(int).tolist()), L) for i in ids]
            qual[L] = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
            qual[L]["docs_with_replacement_char"] = round(float(np.mean([r["replacement"] > 0 for r in rows])), 4)
            qual[L]["docs_other_script_gt_30pct"] = round(float(np.mean([r["other_script"] > 0.3 for r in rows])), 4)
            qual[L]["docs_repeated_lines_gt_30pct"] = round(float(np.mean([r["repeated_lines"] > 0.3 for r in rows])), 4)
    rep["by_lang"] = {}
    for L in sorted(by):
        c = by[L]
        rep["by_lang"][L] = {"documents": c["documents"], "tokens": c["tokens"],
                             "token_share": round(c["tokens"] / max(1, len(tr)), 4),
                             "short_docs_lt32": round(c["short_docs_lt32"] / max(1, c["documents"]), 4),
                             "exact_dup_docs": c["exact_dup_docs"],
                             "exact_dup_token_share": round(c["exact_dup_tokens"] / max(1, c["tokens"]), 4),
                             "repeated_chunks64_share": round(c["repeated_chunks64"] / max(1, c["chunks64"]), 4),
                             "near_dup_share_sample": round(nd[L] / max(1, sampled[L]), 4),
                             "quality_sample": qual.get(L)}
    rep["exact_dup_token_share"] = round(sum(by[L]["exact_dup_tokens"] for L in by) / max(1, len(tr)), 4)
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return rep


if __name__ == "__main__":
    main()
