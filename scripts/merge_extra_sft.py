#!/usr/bin/env python3
"""Build one SFT variant of the A/B/C/D ablation from a built SFT directory, in place.

    python scripts/merge_extra_sft.py --sft-dir work/build/sft \
        --add data/sft_v12/inputs_20261218.jsonl:25000 --add data/sft_v12/state_20261218.jsonl:8000 \
        [--math-share 0.15] [--drop-foreign-identity] --out work/reports/variant_merge.json

1. Every row of train/val that overlaps an evaluation item is dropped (EvalGuard: all
   evaluation sets, the held-out input suite and the regression sets included).
2. --math-share: after the additions, math rows (category math/mathcode, source
   external-math) are sampled down so they make at most this share of train.jsonl.
3b. --drop-direct-arith: rows that answer a calculation needing a carry, a borrow or a
   multi-digit product in one step are dropped (the working is taught by data/sft_rel/arith_steps_*).
3. --drop-foreign-identity: rows whose reply claims another assistant's identity
   ("I am ChatGPT", "Open Assistant", "as a language model") are dropped.
4. --add FILE[:N]: N rows (all when N is omitted) of a generated set are added, by
   dialogue group, after the same overlap filter; about 5% of the added groups go to
   val.jsonl so validation loss covers them too. An N larger than the file repeats whole
   copies of it (reported as added_repeats), so a hand-written set of a few dozen
   dialogues is not lost in a mix of tens of thousands.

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


def direct_arith(r) -> bool:
    """A user turn is one calculation that needs a carry, a borrow or a multi-digit product, and
    the reply gives the result in one step (at most one "="). A 26M model cannot carry in one step, so these rows
    teach a guess; data/sft_rel/arith_steps_* teaches the same calculations with the working."""
    from hgai11.arith import _PAIR_RE, _SYM_RE, _WORD, _WORD_RE
    if r.get("source") == "rel-arith-steps":
        return False
    ms = r["messages"]
    for i in range(len(ms) - 1):
        if ms[i]["role"] != "user" or ms[i + 1]["role"] != "assistant":
            continue
        q = ms[i]["content"]
        if re.search(r"\d{2,4}[-./]\d{1,2}[-./]\d{1,4}", q):
            continue   # a date, not a calculation
        m = _SYM_RE.search(q) or _WORD_RE.search(q) or _PAIR_RE.search(q)
        if not m or len(re.sub(r"\s", "", q.replace(m.group(0), ""))) > 24:
            continue   # the turn is a calculation, not a sentence that happens to contain one
        if m.re is _PAIR_RE:
            a, b, op = m.group(1), m.group(2), {"和": "+", "差": "-"}.get(m.group(3), "*")
        else:
            a, b, op = m.group(1), m.group(3), m.group(2)
            if m.re is _WORD_RE:
                op = next(o for w, o in _WORD if w.lower() == op.lower())
        if hard_arith(a, op, b) and ms[i + 1]["content"].count("=") < 2:
            return True
    return False


def hard_arith(a: str, op: str, b: str) -> bool:
    """Needs a carry, a borrow or a multi-digit product: what one-step answers get wrong."""
    try:
        x, y = abs(int(float(a))), abs(int(float(b)))
    except ValueError:
        return False
    if op == "+":
        return any(int(p) + int(q) >= 10 for p, q in zip(str(x).zfill(4)[::-1], str(y).zfill(4)[::-1]))
    if op in "-−":
        hi, lo = max(x, y), min(x, y)
        return any(int(p) < int(q) for p, q in zip(str(hi).zfill(4)[::-1], str(lo).zfill(4)[::-1]))
    if op in "*×xX":
        return x >= 10 and y >= 10 or x * y >= 100
    return False   # division answers are checked by the multiplication in the reply


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-dir", required=True)
    ap.add_argument("--add", action="append", default=[], help="FILE[:N]")
    ap.add_argument("--protect-arith", action="store_true", help="New training only. Preserve original mix on resume.")
    ap.add_argument("--grow-db", help="read-only server check of Grow exports")
    ap.add_argument("--grow", default=None, help="HGAI Grow export directory (grow-v* versions, verified)")
    ap.add_argument("--math-share", type=float, default=None)
    ap.add_argument("--drop-foreign-identity", action="store_true")
    ap.add_argument("--drop-direct-arith", action="store_true",
                    help="drop rows answering a carry/borrow/multi-digit calculation in one step (no working)")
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
            elif a.drop_direct_arith and direct_arith(r):
                rep["dropped"][f"{name}:direct_arith"] += 1
            else:
                kept.append(r)
        sets[name] = kept
    for spec in a.add:
        path, _, n = spec.partition(":")
        p = Path(path)
        rep["inputs_sha256"][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        rows = [r for r in read(p) if not g.messages_reason(r["messages"])]
        rep["dropped"][f"{p.name}:eval_overlap"] += len(read(p)) - len(rows)
        if a.drop_direct_arith:
            k = len(rows)
            rows = [r for r in rows if not direct_arith(r)]
            rep["dropped"][f"{p.name}:direct_arith"] += k - len(rows)
        rng.shuffle(rows)
        if n:
            n = int(n)
            if n > len(rows) and rows:
                # A hand-written set of a few dozen dialogues would otherwise be 0.5% of the mix
                # and leave no trace. Whole copies keep every group on one side of the val split.
                rep["added_repeats"] = {**rep.get("added_repeats", {}), p.name: round(n / len(rows), 2)}
                rows = (rows * (n // len(rows) + 1))[:n]
            else:
                rows = rows[:n]
        groups = sorted({r["group"] for r in rows})
        val_groups = set(rng.sample(groups, max(1, int(len(groups) * a.val_frac)))) if groups else set()
        sets["train"] += [r for r in rows if r["group"] not in val_groups]
        sets["val"] += [r for r in rows if r["group"] in val_groups]
        rep["added"][p.name] = {"rows": len(rows), "val_rows": sum(r["group"] in val_groups for r in rows)}
    if a.grow:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from hgai_grow.dataset import load_sft
        grow, grep = load_sft(a.grow)
        from scripts.grow_handover_check import check
        audit = check(a.grow, g, a.grow_db)
        if not audit["ok"] or any(audit[k] != v for k, v in grep.items()):
            raise ValueError("Grow handover rejected or changed during verification")
        rows = [r for r in grow if not g.messages_reason(r["messages"])]
        rep["dropped"]["grow:eval_overlap"] += len(grow) - len(rows)
        groups = sorted({r["group"] for r in rows})
        val_groups = set(rng.sample(groups, max(1, int(len(groups) * a.val_frac)))) if groups else set()
        sets["train"] += [r for r in rows if r["group"] not in val_groups]
        sets["val"] += [r for r in rows if r["group"] in val_groups]
        rep["added"]["grow"] = {"rows": len(rows), "val_rows": sum(r["group"] in val_groups for r in rows), **grep}
    if a.protect_arith or a.grow:
        from hgai11.arith_holdout import overlaps, reserved
        pairs = reserved()
        for split, rows in sets.items():
            sets[split] = [r for r in rows if not any(overlaps(r["messages"], pairs))]
            rep["dropped"][split + ":arith_holdout"] += len(rows) - len(sets[split])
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
