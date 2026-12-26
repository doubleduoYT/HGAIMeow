#!/usr/bin/env python3
"""Print real replies from two eval_v12.py reports side by side (for reading, not scoring).

    python scripts/print_eval_samples.py BASE.json CANDIDATE.json [--modes raw,guarded,hybrid] [--per-set 6]

Per mode and evaluation set: the items where the two disagree on `strict` first, then a
fixed random sample of the rest. Replies are printed exactly as generated (whitespace
collapsed, cut to --width), so failures stay visible.
"""
from __future__ import annotations

import argparse
import json
import random


def cut(s: str, w: int) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= w else s[: w - 1] + "…"


def mark(r) -> str:
    v = r.get("strict")
    return "OK " if v else ("-- " if v is None else "x  ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("candidate")
    ap.add_argument("--modes", default="raw,guarded,hybrid")
    ap.add_argument("--per-set", type=int, default=6)
    ap.add_argument("--width", type=int, default=160)
    a = ap.parse_args()
    b, c = json.load(open(a.base)), json.load(open(a.candidate))
    for mode in a.modes.split(","):
        if mode not in b.get("modes", {}) or mode not in c.get("modes", {}):
            continue
        bs, cs = b["modes"][mode]["summary"]["all"], c["modes"][mode]["summary"]["all"]
        print(f"\n================ {mode}: base {json.dumps(bs)}\n================ {mode}: cand {json.dumps(cs)}")
        bb = {r["id"]: r for r in b["modes"][mode]["rows"]}
        rows = [r for r in c["modes"][mode]["rows"] if r["id"] in bb]
        sets: dict = {}
        for r in rows:
            sets.setdefault(r.get("set", "answers_78"), []).append(r)
        rng = random.Random(0)
        for name, members in sorted(sets.items()):
            dis = [r for r in members if r.get("strict") != bb[r["id"]].get("strict")]
            rest = [r for r in members if r not in dis]
            pick = dis[: a.per_set]
            pick += rng.sample(rest, min(len(rest), max(0, a.per_set - len(pick))))
            print(f"\n######## [{mode}] {name}: {len(members)} items, disagree on {len(dis)}")
            for r in pick:
                o = bb[r["id"]]
                print(f"--- {r['id']} [{r['lang']}/{r['kind']}] {cut(r['prompt'], a.width)}")
                print(f"   base {mark(o)}{cut(o['reply'], a.width)}")
                print(f"   cand {mark(r)}{cut(r['reply'], a.width)}" + (f"   [{','.join(r['reasons'])}]" if r.get("reasons") else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
