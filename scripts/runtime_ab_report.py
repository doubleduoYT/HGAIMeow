"""Compact text report of a runtime A/B (scripts/runtime_ab.py compare output and replies):
strict accuracy per set and mode for both runtimes, abstentions, and every item whose strict
verdict flipped, with both replies. Read-only.

    python scripts/runtime_ab_report.py --items items.json --a old.jsonl --b new.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE / "scripts"))
    from eval_v12 import score_row
    from runtime_ab import _load
    items = {it["id"]: it for it in json.loads(Path(a.items).read_text(encoding="utf-8"))}
    A, B = _load(a.a), _load(a.b)
    for mode in sorted({m for m, _ in A}):
        agg = defaultdict(lambda: [0, 0, 0, 0, 0])   # n_scored, strict_a, strict_b, abstain_a, abstain_b
        flips = []
        for iid, it in items.items():
            ra, rb = A[(mode, iid)], B[(mode, iid)]
            sa = score_row(it, ra["reply"], ra["trace"])
            sb = score_row(it, rb["reply"], rb["trace"])
            for key in (it.get("set", "answers_78"), "ALL"):
                g = agg[key]
                g[3] += ra["trace"].get("source") == "abstain"
                g[4] += rb["trace"].get("source") == "abstain"
                if sa["strict"] is not None:
                    g[0] += 1
                    g[1] += bool(sa["strict"])
                    g[2] += bool(sb["strict"])
            if sa["strict"] is not None and sa["strict"] != sb["strict"]:
                flips.append((("GAINED" if sb["strict"] else "LOST"), it.get("set", "answers_78"), it["lang"], it["prompt"],
                              ra["reply"], rb["reply"], sb["reasons"]))
        print(f"== {mode}: set | n_scored | strict A -> B | abstain A -> B")
        for key, (n, x, y, ab_a, ab_b) in sorted(agg.items()):
            print(f"  {key:28s} {n:5d}  {x / max(n, 1):.3f} -> {y / max(n, 1):.3f}  ({x} -> {y})  abstain {ab_a} -> {ab_b}")
        for f in sorted(flips):
            print(f"  {f[0]} [{f[1]}] {f[2]} | {f[3]!r}\n      A: {f[4][:200]!r}\n      B: {f[5][:200]!r}  reasons={f[6]}")


if __name__ == "__main__":
    main()
