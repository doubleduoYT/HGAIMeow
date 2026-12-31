"""Pack an expansion onto the packed corpus in use: new training documents only, validation unchanged.

    python scripts/pack_expansion.py --old work/build/pretrain --tokenizer work/build/hgai11_spm.model \
        --new exp/*.jsonl --out work/v13/pretrain --report work/v13/pack_report.json

Every new document (JSON lines: text, lang, optional source) is tokenized with the corpus tokenizer and kept
only when
1. its language is one of the eight and its text passes the corpus document filters again (hgai11.dataprep
   doc_reasons: quality and language share), and its 64-token spans do not repeat an evaluation prompt
   (every set in data/eval_release and hgai11.evalsets.protected_texts);
2. it is not an exact copy of a document already kept;
3. under half of its sampled 16-token fingerprints (scripts/expansion_overlap.py) are in the old corpus,
   and under half are in documents kept earlier in this run (near-duplicates across the new sources);
4. none of its fingerprints is in the old validation split, more than twice (validation stays held out).

The output starts with the old training tokens unchanged (so the run resuming on it sees the same order for
the tokens it has already been trained on) and appends the kept documents; the validation files are copied
as they are, so validation loss stays comparable across corpora. The report gives, per language and source,
documents and tokens read, kept and dropped by reason, the share of other scripts in kept text, and the
licenses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from expansion_overlap import fingerprints, old_set  # noqa: E402

LICENSES = {"fineweb2": "ODC-By 1.0 (HuggingFaceFW/fineweb-2)", "fineweb2_hq": "ODC-By 1.0 (epfml/FineWeb2-HQ)",
            "fineweb_en": "ODC-By 1.0 (HuggingFaceFW/fineweb)", "kowiki": "CC BY-SA 4.0 (Korean Wikipedia)",
            "kowikisource": "CC BY-SA 4.0 (Korean Wikisource)", "kowikibooks": "CC BY-SA 4.0 (Korean Wikibooks)"}
SCRIPT = {"ko": r"[가-힣]", "ja": r"[\u3040-\u30ff\u4e00-\u9fff]", "zh-Hans": r"[\u4e00-\u9fff]",
          "zh-Hant": r"[\u4e00-\u9fff]", "ru": r"[а-яА-ЯёЁ]", "en": r"[A-Za-z]", "es": r"[A-Za-zÀ-ÿ]", "pt": r"[A-Za-zÀ-ÿ]"}
BITS = 1 << 31


class Bitset:
    """Approximate set of fingerprints (one bit per hash bucket, 256 MB): kept documents so far."""

    def __init__(self):
        self.a = np.zeros(BITS // 8, dtype=np.uint8)

    def _ix(self, fp):
        b = (fp >> np.uint64(33)).astype(np.int64)
        return b >> 3, (b & 7).astype(np.uint8)

    def hits(self, fp):
        i, s = self._ix(fp)
        return (self.a[i] >> s) & 1

    def add(self, fp):
        i, s = self._ix(fp)
        np.bitwise_or.at(self.a, i, (np.uint8(1) << s))


def member(sorted_arr, fp):
    if not len(sorted_arr) or not len(fp):
        return np.zeros(len(fp), dtype=bool)
    i = np.minimum(np.searchsorted(sorted_arr, fp), len(sorted_arr) - 1)
    return sorted_arr[i] == fp


def foreign_share(text, lang):
    letters = re.findall(r"\w", text)
    if not letters or lang not in SCRIPT:
        return 0.0
    own = len(re.findall(SCRIPT[lang], text))
    digits = len(re.findall(r"[0-9_]", text))
    return max(0.0, 1 - own / max(1, len(letters) - digits))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--new", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--limit-docs", type=int, default=0, help="testing: stop after this many documents")
    a = ap.parse_args(argv)
    from hgai11.dataprep import OverlapIndex, doc_reasons
    from hgai11.evalsets import protected_texts
    from hgai11.langs import LANGS
    from hgai11.tokenizer import Tokenizer

    tok = Tokenizer(a.tokenizer)
    old_meta = json.loads(Path(f"{a.old}.meta.json").read_text())
    if old_meta.get("tokenizer_sha256") and old_meta["tokenizer_sha256"] != hashlib.sha256(tok.proto).hexdigest():
        raise SystemExit("the tokenizer is not the one the old corpus was packed with")
    old = old_set(a.old)
    val = np.zeros(0, dtype=np.uint64)
    if Path(f"{a.old}.val.bin").exists():
        v = np.memmap(f"{a.old}.val.bin", dtype=np.uint16, mode="r")
        val = np.unique(fingerprints(np.asarray(v)))
    evals = []
    for f in sorted((ROOT / "data" / "eval_release").glob("*.jsonl")):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            evals += [t for t in r.get("turns", []) if isinstance(t, str)]
    guard = OverlapIndex(stride=1)
    for t in protected_texts() + evals:
        guard.add(t)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Old files first: training tokens and their languages unchanged, validation copied.
    for suffix in [".train.bin", ".train.lang.bin", ".val.bin", ".val.texts.jsonl"] + [f".val.{l}.bin" for l in LANGS]:
        src = Path(f"{a.old}{suffix}")
        if src.exists():
            shutil.copyfile(src, f"{out}{suffix}")
    old_train = Path(f"{a.old}.train.bin").stat().st_size // 2
    has_lang = Path(f"{out}.train.lang.bin").exists()
    if not has_lang:
        raise SystemExit("the old corpus has no .train.lang.bin")
    ftrain = open(f"{out}.train.bin", "ab")
    flang = open(f"{out}.train.lang.bin", "ab")
    kept_fp = Bitset()
    seen = set()
    st = defaultdict(lambda: defaultdict(float))
    n = 0
    try:
        for f in a.new:
            source = Path(f).name.split(".")[0]
            import lzma
            fh = lzma.open(f, "rt", encoding="utf-8") if f.endswith(".xz") else open(f, encoding="utf-8")
            for line in fh:
                r = json.loads(line)
                text, lang = (r.get("text") or "").strip(), r.get("lang")
                src = r.get("source") or source
                s = st[(lang or "?", src)]
                if not text:
                    continue
                n += 1
                if a.limit_docs and n > a.limit_docs:
                    break
                s["docs_in"] += 1
                ids = np.asarray(tok.encode(text) + [tok.eos], dtype=np.uint16)
                s["tokens_in"] += len(ids)

                def drop(reason):
                    s["drop:" + reason] += 1
                    s["droptok:" + reason] += len(ids)

                if lang not in LANGS:
                    drop("language_not_supported")
                    continue
                reasons = doc_reasons(text, lang)
                if reasons:
                    drop(reasons[0])
                    continue
                if guard.hits(text):
                    drop("overlaps_eval")
                    continue
                key = hashlib.md5(text.encode("utf-8")).digest()
                if key in seen:
                    drop("exact_duplicate")
                    continue
                fp = np.unique(fingerprints(ids[:-1]))
                if len(fp):
                    if member(old, fp).mean() >= 0.5:
                        drop("mostly_in_old_corpus")
                        continue
                    if int(member(val, fp).sum()) > 2:
                        drop("overlaps_validation")
                        continue
                    if kept_fp.hits(fp).mean() >= 0.5:
                        drop("near_duplicate_new")
                        continue
                    kept_fp.add(fp)
                seen.add(key)
                ftrain.write(ids.tobytes())
                flang.write(bytes([LANGS.index(lang)]) * len(ids))
                s["docs_kept"] += 1
                s["tokens_kept"] += len(ids)
                s["chars_kept"] += len(text)
                if foreign_share(text, lang) > 0.3:
                    s["kept_foreign_over_30pct"] += 1
            fh.close()
            if a.limit_docs and n > a.limit_docs:
                break
    finally:
        ftrain.close()
        flang.close()

    added = sum(v["tokens_kept"] for v in st.values())
    total_train = old_train + int(added)
    assert Path(f"{out}.train.bin").stat().st_size // 2 == total_train
    by_lang_old = (old_meta.get("tokens_by_lang") or {}).get("train", {})
    by_lang_new = defaultdict(int)
    for (lang, _), v in st.items():
        by_lang_new[lang] += int(v["tokens_kept"])
    by_lang = {l: int(by_lang_old.get(l, 0)) + by_lang_new.get(l, 0) for l in LANGS}
    meta = dict(old_meta)
    meta.update({"train_tokens": total_train,
                 "tokens_by_lang": {"train": by_lang, "val": (old_meta.get("tokens_by_lang") or {}).get("val", {})},
                 "expansion": {"base_train_tokens": old_train, "added_train_tokens": int(added),
                               "validation": "unchanged from the base corpus"}})
    Path(f"{out}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    rows = []
    for (lang, src), v in sorted(st.items()):
        drops = {k[5:]: int(x) for k, x in v.items() if k.startswith("drop:")}
        rows.append({"lang": lang, "source": src, "license": LICENSES.get(src, "see data/sources/registry.json"),
                     "docs_in": int(v["docs_in"]), "tokens_in": int(v["tokens_in"]), "docs_kept": int(v["docs_kept"]),
                     "tokens_kept": int(v["tokens_kept"]), "chars_kept": int(v["chars_kept"]),
                     "kept_foreign_over_30pct_share": round(v["kept_foreign_over_30pct"] / max(1, v["docs_kept"]), 4),
                     "dropped": dict(sorted(drops.items(), key=lambda x: -x[1]))})
    total = sum(by_lang.values()) or 1
    report = {"base": {"train_tokens": old_train, "tokens_by_lang": by_lang_old},
              "added_train_tokens": int(added), "train_tokens": total_train,
              "train_share": {l: round(by_lang[l] / total, 4) for l in LANGS}, "train_tokens_by_lang": by_lang,
              "added_by_lang": dict(by_lang_new), "val_tokens": old_meta.get("val_tokens"), "rows": rows,
              "protected_eval_texts": len(evals), "old_fingerprints": int(len(old)), "val_fingerprints": int(len(val))}
    Path(a.report).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("added_train_tokens", "train_tokens", "train_share", "added_by_lang")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
