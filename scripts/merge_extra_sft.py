#!/usr/bin/env python3
"""Build one SFT variant of the A/B/C/D ablation from a built SFT directory, in place.

    python scripts/merge_extra_sft.py --sft-dir work/build/sft \
        --add data/sft_v12/inputs_20261218.jsonl:25000 --add data/sft_v12/state_20261218.jsonl:8000 \
        [--math-share 0.15] [--drop-foreign-identity] --out work/reports/variant_merge.json

1. Every row of train/val that overlaps an evaluation item is dropped (EvalGuard: all
   evaluation sets, the held-out input suite and the regression sets included).
2. --math-share: after the additions, math rows (category math/mathcode, source
   external-math) are sampled down so they make at most this share of train.jsonl.
3. --drop-foreign-identity: rows whose reply claims another assistant's identity
   ("I am ChatGPT", "Open Assistant", "as a language model") are dropped.
4. --add FILE[:N]: N rows (all when N is omitted) of a generated set are added, by
   dialogue group, after the same overlap filter; about 5% of the added groups go to
   val.jsonl so validation loss covers them too.

The selection is seeded and reported (counts per source and category, sha256 of the
inputs), so a variant can be rebuilt exactly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hgai11.evalguard import EvalGuard  # noqa: E402

FOREIGN = re.compile(r"\b(I am|I'm) (ChatGPT|an? (AI )?language model|Open ?Assistant|Claude|Bard|Gemini|LLaMA)|as an AI language model|"
                     r"OpenAI(?:'s)? (assistant|model)|Open Assistant|저는 ChatGPT|저는 (인공지능 )?언어 ?모델", re.I)


def read(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def write(p: Path, rows):
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def is_math(r) -> bool:
    return r.get("category") in ("math", "mathcode") or r.get("source") == "external-math"


def foreign(r) -> bool:
    return any(m["role"] == "assistant" and FOREIGN.search(m["content"]) for m in r["messages"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-dir", required=True)
    ap.add_argument("--add", action="append", default=[], help="FILE[:N]")
    ap.add_argument("--grow", default=None, help="HGAI Grow export directory (grow-v* versions, verified)")
    ap.add_argument("--math-share", type=float, default=None)
    ap.add_argument("--drop-foreign-identity", action="store_true")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    d = Path(a.sft_dir)
    g = EvalGuard()
    rep = {"sft_dir": str(d), "args": vars(a), "dropped": Counter(), "added": {}, "inputs_sha256": {}}
    sets = {}
    for name in ("train", "val"):
        kept = []
        for r in read(d / f"{name}.jsonl"):
            if g.messages_reason(r["messages"]):
                rep["dropped"][f"{name}:eval_overlap"] += 1
            elif a.drop_foreign_identity and foreign(r):
                rep["dropped"][f"{name}:foreign_identity"] += 1
            else:
                kept.append(r)
        sets[name] = kept
    for spec in a.add:
        path, _, n = spec.partition(":")
        p = Path(path)
        rep["inputs_sha256"][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        rows = [r for r in read(p) if not g.messages_reason(r["messages"])]
        rep["dropped"][f"{p.name}:eval_overlap"] += len(read(p)) - len(rows)
        rng.shuffle(rows)
        if n:
            rows = rows[:int(n)]
        groups = sorted({r["group"] for r in rows})
        val_groups = set(rng.sample(groups, max(1, int(len(groups) * a.val_frac)))) if groups else set()
        sets["train"] += [r for r in rows if r["group"] not in val_groups]
        sets["val"] += [r for r in rows if r["group"] in val_groups]
        rep["added"][p.name] = {"rows": len(rows), "val_rows": sum(r["group"] in val_groups for r in rows)}
    if a.grow:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from hgai_grow.dataset import load_sft
        grow, grep = load_sft(a.grow)
        rows = [r for r in grow if not g.messages_reason(r["messages"])]
        rep["dropped"]["grow:eval_overlap"] += len(grow) - len(rows)
        groups = sorted({r["group"] for r in rows})
        val_groups = set(rng.sample(groups, max(1, int(len(groups) * a.val_frac)))) if groups else set()
        sets["train"] += [r for r in rows if r["group"] not in val_groups]
        sets["val"] += [r for r in rows if r["group"] in val_groups]
        rep["added"]["grow"] = {"rows": len(rows), "val_rows": sum(r["group"] in val_groups for r in rows), **grep}
    if a.math_share is not None:
        train = sets["train"]
        math = [r for r in train if is_math(r)]
        other = [r for r in train if not is_math(r)]
        cap = int(a.math_share * len(other) / (1 - a.math_share))
        if len(math) > cap:
            rng.shuffle(math)
            rep["dropped"]["train:math_downsample"] = len(math) - cap
            math = math[:cap]
        sets["train"] = other + math
    rng.shuffle(sets["train"])
    for name, rows in sets.items():
        write(d / f"{name}.jsonl", rows)
    t = sets["train"]
    rep["train_rows"], rep["val_rows"] = len(t), len(sets["val"])
    rep["math_share"] = round(sum(is_math(r) for r in t) / max(1, len(t)), 4)
    rep["by_source"] = Counter(r.get("source") for r in t).most_common()
    rep["by_category"] = Counter(r.get("category") for r in t).most_common()
    rep["dropped"] = dict(rep["dropped"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("train_rows", "val_rows", "math_share", "dropped", "added")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
