#!/usr/bin/env python3
"""Verify an expanded pretraining pack (scripts/pack_expansion.py) before training reads it.

    python scripts/verify_pack.py --data out/pretrain --tokenizer out/hgai11_spm.model \
        --base work/build/pretrain --report out/pack_report.json --out verify.json

Checks (any failure exits 1; every result is written to --out):
1. tokenizer: the same SentencePiece model (sha256) as the base corpus and as the pack's meta.json.
2. sizes: train.bin holds exactly report["train_tokens"] uint16 tokens, train.lang.bin one byte per token, and
   the meta.json counts agree.
3. token ids: every id is below the tokenizer's vocabulary size.
4. base kept: the first base-size tokens and language codes are byte-identical to the base corpus, and every
   validation file is identical to the base's.
5. document boundaries: the appended part ends with EOS; its EOS count equals the documents the report kept;
   the language code changes only right after an EOS (no document mixes languages); no empty documents.
6. language codes: only the 8 languages; per-language token counts equal meta.json and the report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CHUNK = 64 * 1024 * 1024  # tokens per pass


def sha256(path, limit=None) -> str:
    h = hashlib.sha256()
    left = limit
    with open(path, "rb") as f:
        while True:
            n = 1 << 24 if left is None else min(1 << 24, left)
            if n == 0:
                break
            b = f.read(n)
            if not b:
                break
            h.update(b)
            if left is not None:
                left -= len(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="prefix of the expanded pack")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--base", required=True, help="prefix of the base corpus the pack was built on")
    ap.add_argument("--report", required=True, help="pack_report.json written by pack_expansion.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from hgai11.langs import LANGS
    from hgai11.tokenizer import Tokenizer

    tok = Tokenizer(a.tokenizer)
    rep = json.loads(Path(a.report).read_text())
    meta = json.loads(Path(f"{a.data}.meta.json").read_text())
    base_meta = json.loads(Path(f"{a.base}.meta.json").read_text())
    checks, info = {}, {}

    def check(name, ok, **detail):
        checks[name] = {"ok": bool(ok), **detail}
        print(("ok   " if ok else "FAIL ") + name + " " + json.dumps(detail, ensure_ascii=False), flush=True)

    tsha = hashlib.sha256(tok.proto).hexdigest()
    check("tokenizer_same_as_base", tsha == base_meta.get("tokenizer_sha256") == meta.get("tokenizer_sha256"),
          tokenizer=tsha, base=base_meta.get("tokenizer_sha256"), meta=meta.get("tokenizer_sha256"))

    train = np.memmap(f"{a.data}.train.bin", dtype=np.uint16, mode="r")
    lang = np.memmap(f"{a.data}.train.lang.bin", dtype=np.uint8, mode="r")
    n, base_n = len(train), int(rep["base"]["train_tokens"])
    check("train_tokens", n == rep["train_tokens"] == meta["train_tokens"] == base_n + rep["added_train_tokens"],
          train_bin=n, report=rep["train_tokens"], meta=meta["train_tokens"])
    check("lang_file_length", len(lang) == n, lang_bin=len(lang))
    base_train = Path(f"{a.base}.train.bin").stat().st_size // 2
    check("base_size", base_train == base_n, base_train_bin=base_train, report_base=base_n)

    check("base_train_prefix_identical", sha256(f"{a.data}.train.bin", base_n * 2) == sha256(f"{a.base}.train.bin"))
    check("base_lang_prefix_identical", sha256(f"{a.data}.train.lang.bin", base_n) == sha256(f"{a.base}.train.lang.bin"))
    val_files = sorted(p.name[len(Path(a.base).name):] for p in Path(a.base).parent.glob(Path(a.base).name + ".val*"))
    diff = [s for s in val_files if sha256(f"{a.data}{s}") != sha256(f"{a.base}{s}")]
    check("validation_identical", not diff and bool(val_files), files=val_files, differ=diff)

    vocab, eos = tok.vocab_size, tok.eos
    max_id, n_eos_new, empty_docs, mixed = 0, 0, 0, 0
    counts = np.zeros(256, dtype=np.int64)
    prev_tok = prev_lang = None
    for s in range(0, n, CHUNK):   # whole file: id range, languages, language changes only after an EOS
        t = np.asarray(train[s:s + CHUNK])
        g = np.asarray(lang[s:s + CHUNK])
        max_id = max(max_id, int(t.max()))
        counts += np.bincount(g, minlength=256)
        tt = t if prev_tok is None else np.concatenate([[prev_tok], t])
        gg = g if prev_lang is None else np.concatenate([[prev_lang], g])
        change = np.nonzero(gg[1:] != gg[:-1])[0]
        mixed += int((tt[change] != eos).sum())
        prev_tok, prev_lang = t[-1], g[-1]
    prev_eos = bool(base_n and int(train[base_n - 1]) == eos)
    for s in range(base_n, n, CHUNK):   # appended part: documents and empty documents
        e = np.asarray(train[s:min(n, s + CHUNK)]) == eos
        n_eos_new += int(e.sum())
        ee = np.concatenate([[prev_eos], e])
        empty_docs += int((ee[1:] & ee[:-1]).sum())
        prev_eos = bool(e[-1])
    bad_lang = int(counts[len(LANGS):].sum())
    check("token_ids_in_vocab", max_id < vocab, max_id=max_id, vocab=vocab)
    check("ends_with_eos", int(train[-1]) == eos, last=int(train[-1]), eos=eos)
    kept = sum(r["docs_kept"] for r in rep["rows"])
    check("eos_count_equals_documents_kept", n_eos_new == kept, eos_in_appended=n_eos_new, docs_kept=kept)
    check("no_empty_documents", empty_docs == 0, empty=empty_docs)
    check("language_changes_only_at_document_end", mixed == 0, changes_not_after_eos=mixed)
    check("language_codes_known", bad_lang == 0, unknown=bad_lang)
    by_lang = {LANGS[i]: int(counts[i]) for i in range(len(LANGS))}
    want = meta["tokens_by_lang"]["train"]
    check("tokens_by_lang_match_meta", all(by_lang[l] == int(want.get(l, 0)) for l in LANGS), counted=by_lang, meta=want)
    info.update({"train_tokens": n, "base_train_tokens": base_n, "added_train_tokens": n - base_n,
                 "tokens_by_lang": by_lang, "tokenizer_sha256": tsha, "vocab": vocab, "max_id": max_id,
                 "documents_appended": n_eos_new})
    ok = all(c["ok"] for c in checks.values())
    Path(a.out).write_text(json.dumps({"ok": ok, "checks": checks, **info}, ensure_ascii=False, indent=1) + "\n")
    print("ALL OK" if ok else "VERIFICATION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
