"""Same text, two tokenizers: data for the next-generation direction comparison (research only).

  python scripts/nextgen_data.py --data work/build --out work/ng [--chars-per-lang 12000000] [--val-chars-per-lang 60000]

Training text is decoded from the packed V12 pretraining corpus (the same sampler as
scripts/tokenizer_study.py), with the same number of characters per language. Held-out
text is `pretrain.val.texts.jsonl`, raw validation documents that are never in the
training split.

From that one text it writes two packed datasets, in the format hgai11.train.TokenBinData reads:
  <out>/t32k.*  the production 32K tokenizer (re-encoding the decoded text)
  <out>/t24k.*  (t<vocab/1000>k) a 24K unigram tokenizer trained here, on the training sample only,
                with the production settings (byte fallback, split digits, NFKC)

<out>/nextgen_data.json records, for each tokenizer, the UTF-8 bytes and tokens of the
training and held-out splits. Bits per byte, which compares models with different
vocabularies, needs exactly these counts.

A new tokenizer is a new model lineage. This script writes only under --out, and the
existing checkpoints cannot be continued on this data.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hgai11.langs import LANGS  # noqa: E402
from hgai11.tokenizer import Tokenizer, train_tokenizer  # noqa: E402
from tokenizer_study import sample_corpus  # noqa: E402


def pack(tok: Tokenizer, docs, prefix: Path, with_lang: bool):
    """docs: [(lang, text)]. Every document is followed by EOS, as in the production packer."""
    ids, langs = [], []
    nbytes = 0
    for lg, text in docs:
        t = tok.encode(text) + [tok.eos]
        ids.extend(t)
        langs.extend([LANGS.index(lg)] * len(t))
        nbytes += len(text.encode("utf-8"))
    arr = np.asarray(ids, dtype=np.uint16)
    assert tok.vocab_size <= 65535
    arr.tofile(f"{prefix}.bin")
    if with_lang:
        np.asarray(langs, dtype=np.uint8).tofile(f"{prefix}.lang.bin")
    return {"tokens": int(arr.size), "bytes": nbytes, "docs": len(docs),
            "bytes_per_token": round(nbytes / max(1, arr.size), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="V12 build dir: pretrain.train.bin, .train.lang.bin, .val.texts.jsonl, hgai11_spm.model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chars-per-lang", type=int, default=12_000_000)
    ap.add_argument("--val-chars-per-lang", type=int, default=60_000)
    ap.add_argument("--vocab", type=int, default=24000)
    a = ap.parse_args(argv)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prod = Tokenizer(data / "hgai11_spm.model")

    t0 = time.time()
    corpus, size = sample_corpus(data, a.chars_per_lang, prod)
    train = [(lg, d) for lg in LANGS for d in corpus[lg]]
    np.random.default_rng(1).shuffle(train)
    print("train chars per language", size, f"{time.time() - t0:.0f}s", file=sys.stderr)

    # A held-out document that also occurs in the training sample is dropped (and counted).
    tr_hash = {hashlib.sha1(t.strip().encode()).digest() for _, t in train}
    val, vsize, overlap = [], {lg: 0 for lg in LANGS}, 0
    for line in (data / "pretrain.val.texts.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        lg = r["lang"]
        if lg in vsize and vsize[lg] < a.val_chars_per_lang:
            if hashlib.sha1(r["text"].strip().encode()).digest() in tr_hash:
                overlap += 1
                continue
            val.append((lg, r["text"]))
            vsize[lg] += len(r["text"])

    t = time.time()
    path = train_tokenizer([d for _, d in train], out / f"spm_{a.vocab // 1000}k", vocab_size=a.vocab,
                           character_coverage=0.9999, max_sentences=3_000_000)
    new = Tokenizer(path)
    print(f"trained {a.vocab} in {time.time() - t:.0f}s (actual {new.vocab_size})", file=sys.stderr)

    rep = {"train_chars": size, "val_chars": vsize, "val_docs_dropped_as_in_train": overlap,
           "production_tokenizer_sha256": hashlib.sha256(prod.proto).hexdigest(), "tokenizers": {}}
    for name, tok, model_file in (("t32k", prod, data / "hgai11_spm.model"), (f"t{a.vocab // 1000}k", new, path)):
        tr = pack(tok, train, out / f"{name}.train", True)
        va = pack(tok, val, out / f"{name}.val", False)
        (out / f"{name}.spm.model").write_bytes(Path(model_file).read_bytes())
        rep["tokenizers"][name] = {"vocab_size": tok.vocab_size, "sha256": hashlib.sha256(tok.proto).hexdigest(),
                                   "train": tr, "val": va}
        print(name, json.dumps(rep["tokenizers"][name]), file=sys.stderr)
    (out / "nextgen_data.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
