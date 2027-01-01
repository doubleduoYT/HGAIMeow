"""How much of a newly fetched pretraining source is new text, measured against the packed corpus in use.

    python scripts/expansion_overlap.py --new data/external_pretrain/fineweb2.jsonl [more.jsonl ...] \
        --old work/build/pretrain --tokenizer work/build/hgai11_spm.model --out overlap.json

Alignment-free: every document is tokenized with the corpus tokenizer, and 16-token windows whose hash falls
in 1/8 of the hash space (content-defined, so the same text gives the same fingerprints wherever it starts)
are compared with the same fingerprints of the old corpus (train and validation). Per language it reports
documents, characters, tokens, the share of fingerprints already in the old corpus, documents that are mostly
old (>= 50% of their fingerprints), exact duplicate documents inside the new set, and the new tokens left
after both (the expansion a rebuild would add). Read-only for every input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

W = 16
MOD = 8
MUL = np.uint64(1099511628211)


def fingerprints(tokens: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """Hashes of the sampled 16-token windows of one token array (no window crosses an EOS of the array).
    keep: optional bool per token; only windows that start on a kept token count."""
    n = len(tokens) - W + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    t = tokens.astype(np.uint64)
    h = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(W):
            h = h * MUL + t[j:j + n] + np.uint64(1)
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    sel = (h % np.uint64(MOD)) == 0
    if keep is not None:
        sel &= keep[:n]
    return h[sel]


def old_set(prefix: str, step: int = 1 << 24, lang: str | None = None) -> np.ndarray:
    """Sorted unique fingerprints of the packed corpus. lang: only windows that start on that language's tokens
    (<prefix>.<split>.lang.bin, one code per token), so a one-language candidate needs a fraction of the memory."""
    code = None
    if lang:
        from hgai11.langs import LANGS
        code = LANGS.index(lang)
    out = []
    for split in ("train", "val"):
        p = Path(f"{prefix}.{split}.bin")
        if not p.exists() or p.stat().st_size == 0:
            continue
        a = np.memmap(p, dtype=np.uint16, mode="r")
        lp = Path(f"{prefix}.{split}.lang.bin")
        lg = np.memmap(lp, dtype=np.uint8, mode="r") if code is not None and lp.exists() else None
        for s in range(0, len(a), step):
            e = min(len(a), s + step + W - 1)
            keep = None if lg is None else (np.asarray(lg[s:e]) == code)
            if keep is not None and not keep.any():
                continue
            out.append(np.unique(fingerprints(np.asarray(a[s:e]), keep)))
    if not out:
        return np.zeros(0, dtype=np.uint64)
    # One sort in place and a mask, not np.unique on a second copy: the peak stays near twice the set's size.
    allf = np.concatenate(out)
    del out
    allf.sort()
    if len(allf) < 2:
        return allf
    return allf[np.concatenate(([True], allf[1:] != allf[:-1]))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", nargs="+", required=True)
    ap.add_argument("--old", required=True, help="packed corpus prefix (<prefix>.train.bin / .val.bin)")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--old-lang", default=None, help="compare only with this language's part of the old corpus")
    a = ap.parse_args(argv)
    from hgai11.tokenizer import Tokenizer
    tok = Tokenizer(a.tokenizer)
    old = old_set(a.old, lang=a.old_lang)
    seen_docs = set()
    st = defaultdict(lambda: defaultdict(float))
    for f in a.new:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            text, lang = r.get("text") or "", r.get("lang") or "?"
            if not text.strip():
                continue
            s = st[lang]
            ids = np.asarray(tok.encode(text), dtype=np.uint16)
            s["docs"] += 1
            s["chars"] += len(text)
            s["tokens"] += len(ids)
            key = hashlib.md5(text.encode("utf-8")).digest()
            if key in seen_docs:
                s["dup_docs_in_new"] += 1
                s["dup_tokens_in_new"] += len(ids)
                continue
            seen_docs.add(key)
            fp = fingerprints(ids)
            if len(fp):
                i = np.minimum(np.searchsorted(old, fp), max(0, len(old) - 1))
                hit = (old[i] == fp) if len(old) else np.zeros(len(fp), dtype=bool)
                s["fingerprints"] += len(fp)
                s["fingerprints_in_old"] += int(hit.sum())
                if hit.mean() >= 0.5:
                    s["mostly_old_docs"] += 1
                    s["mostly_old_tokens"] += len(ids)
                    continue
            s["new_tokens"] += len(ids)
    out = {"old_fingerprints": int(len(old)), "old_lang": a.old_lang, "window": W, "sample_one_in": MOD, "files": a.new, "by_lang": {}}
    for lang, s in sorted(st.items()):
        out["by_lang"][lang] = {"docs": int(s["docs"]), "chars": int(s["chars"]), "tokens": int(s["tokens"]),
                                "fingerprints_in_old_share": round(s["fingerprints_in_old"] / max(1, s["fingerprints"]), 4),
                                "mostly_old_docs": int(s["mostly_old_docs"]), "dup_docs_in_new": int(s["dup_docs_in_new"]),
                                "new_tokens": int(s["new_tokens"])}
    out["new_tokens_total"] = sum(v["new_tokens"] for v in out["by_lang"].values())
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
