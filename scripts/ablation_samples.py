"""Side-by-side replies of the SFT ablation variants, for reading (not scoring).

  python scripts/ablation_samples.py EVALS_DIR [--mode raw] [--which best] [--per-set 6] [--width 150]

EVALS_DIR holds the ablation-eval-* artifacts of one sft_ablation_v12 run (eval.json, and for Raw
context.json). Prints, per evaluation set, the items where the variants disagree on `strict`
(then a fixed sample of the rest), each variant's reply cut to --width characters; then the
repro-session turns where a reply repeated the previous turn's reply word for word.
Replies are printed as generated (no cleaning), so failures stay visible.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load(root: Path, mode: str, which: str) -> dict:
    out = {}
    for d in sorted(root.iterdir()):
        name = d.name.removeprefix("ablation-eval-")
        if not name.endswith("-" + mode):
            continue
        label = name[: -len(mode) - 1]
        if label.startswith("base25k"):
            label = "base"
        elif not label.endswith("-" + which):
            continue
        else:
            label = label[: -len(which) - 1]
        ev, ctx = d / "eval.json", d / "context.json"
        if ev.exists():
            out[label] = {"rows": json.loads(ev.read_text())["modes"][mode]["rows"],
                          "context": json.loads(ctx.read_text()) if ctx.exists() else None}
    return out


def cut(s: str, w: int) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= w else s[: w - 1] + "…"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--mode", default="raw")
    ap.add_argument("--which", default="best")
    ap.add_argument("--per-set", type=int, default=6)
    ap.add_argument("--width", type=int, default=150)
    a = ap.parse_args()
    runs = load(Path(a.root), a.mode, a.which)
    labels = ["base"] + sorted(k for k in runs if k != "base")
    labels = [k for k in labels if k in runs]
    print("variants:", labels, "mode:", a.mode, "checkpoint:", a.which)
    by_id = {k: {r["id"]: r for r in v["rows"]} for k, v in runs.items()}
    ids = [r["id"] for r in runs[labels[0]]["rows"] if all(r["id"] in by_id[k] for k in labels)]
    sets = {}
    for i in ids:
        sets.setdefault(by_id[labels[0]][i]["set"], []).append(i)
    rng = random.Random(0)
    for name, members in sets.items():
        disagree = [i for i in members if len({by_id[k][i]["strict"] for k in labels}) > 1]
        rest = [i for i in members if i not in disagree]
        pick = disagree[: a.per_set] + rng.sample(rest, min(len(rest), max(0, a.per_set - len(disagree[: a.per_set]))))
        print(f"\n######## {name}: {len(members)} items, variants disagree on {len(disagree)}")
        for i in pick:
            r0 = by_id[labels[0]][i]
            print(f"\n--- {i} [{r0['lang']}/{r0['kind']}] {cut(r0['prompt'], a.width)}")
            for k in labels:
                r = by_id[k][i]
                flag = "OK " if r["strict"] else ("-- " if r["strict"] is None else "x  ")
                extra = ",".join(r.get("reasons") or [])
                print(f"  {k:>4} {flag}{cut(r['reply'], a.width)}" + (f"   [{extra}]" if extra else ""))
    print("\n######## repro session: replies identical to the previous turn (conversation, raw)")
    for k in labels:
        ctx = runs[k]["context"]
        if not ctx:
            continue
        for run, v in ctx["runs"].items():
            if not run.startswith("raw/"):
                continue
            rows = v["conversation"]
            for j in range(1, len(rows)):
                p, c = rows[j - 1], rows[j]
                if c["reply"].strip() == p["reply"].strip() and c["prompt"] != p["prompt"]:
                    print(f"  {k} {run} turn {j}: '{cut(p['prompt'], 60)}' -> '{cut(c['prompt'], 60)}' both: {cut(c['reply'], a.width)}")
    for k in labels:
        ctx = runs[k]["context"]
        if ctx:
            print(f"  {k}: " + ", ".join(f"{r}={v['identical_to_previous']}/fresh {v['identical_to_previous_fresh']}"
                                          for r, v in ctx["runs"].items()))


if __name__ == "__main__":
    main()
