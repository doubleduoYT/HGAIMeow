"""Read the core replies of a model comparison: why each model fails, per language, and the items one model
answered and another did not.

    python scripts/core_failures.py evals --mode raw --base REL11B --new REL12A --langs ja,ko --show 40

Input: the `models-<MODEL>-<mode>-core/eval.json` files of eval_models.yml. Output (stdout, markdown): per model
and language the strict rate and the failure reasons (wrong answer, language, check reasons), then the items
`--base` got strict and `--new` did not (and the reverse), with prompt and both replies, so that a person can read
them and check the scorer.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(root: Path, mode: str) -> dict[str, list[dict]]:
    out = {}
    for p in sorted(root.glob(f"models-*-{mode}-core/eval.json")):
        name = p.parent.name[len("models-"):-len(f"-{mode}-core")]
        rep = json.loads(p.read_text(encoding="utf-8"))
        out[name] = rep["modes"][mode]["rows"]
    return out


def why(r: dict) -> list[str]:
    w = []
    if r.get("empty"):
        w.append("empty")
    if r.get("correct") is False:
        w.append("wrong:" + r.get("kind", "?"))
    if r.get("lang_ok") is False:
        w.append("language")
    w += ["check:" + x for x in r.get("reasons") or []]
    return w or ["other:" + str(r.get("score_reason"))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--mode", default="raw")
    ap.add_argument("--base", default="")
    ap.add_argument("--new", default="")
    ap.add_argument("--langs", default="")
    ap.add_argument("--show", type=int, default=30)
    a = ap.parse_args(argv)
    data = load(a.root, a.mode)
    if not data:
        print(f"no core results for mode {a.mode}")
        return 0
    langs = a.langs.split(",") if a.langs else sorted({r["lang"] for rows in data.values() for r in rows})
    print(f"## core, {a.mode}: strict and failure reasons by language\n")
    for lang in langs:
        print(f"### {lang}\n\n| model | items | strict | top failure reasons | failed kinds |\n|---|---|---|---|---|")
        for name, rows in data.items():
            rs = [r for r in rows if r["lang"] == lang and r.get("strict") is not None]
            bad = [r for r in rs if not r["strict"]]
            reasons = Counter(x for r in bad for x in why(r))
            kinds = Counter(r["kind"] for r in bad)
            print(f"| {name} | {len(rs)} | {round(sum(r['strict'] for r in rs) / max(1, len(rs)), 3)} | "
                  f"{dict(reasons.most_common(6))} | {dict(kinds.most_common(5))} |")
        print()
    if a.base in data and a.new in data:
        base = {r["id"]: r for r in data[a.base]}
        for lang in langs:
            lost, won = [], []
            for r in data[a.new]:
                b = base.get(r["id"])
                if r["lang"] != lang or not b or r.get("strict") is None or b.get("strict") is None:
                    continue
                if b["strict"] and not r["strict"]:
                    lost.append((b, r))
                elif r["strict"] and not b["strict"]:
                    won.append((b, r))
            print(f"### {lang}: {a.base} strict, {a.new} not ({len(lost)}); the reverse: {len(won)}\n")
            sets = Counter(r["set"] + "/" + r["kind"] for _, r in lost)
            print("lost by set/kind:", dict(sets.most_common(10)))
            print("won by set/kind:", dict(Counter(r["set"] + "/" + r["kind"] for _, r in won).most_common(10)), "\n")
            for b, r in lost[: a.show]:
                print(f"- [{r['id']}] {r['prompt'][:90]!r}\n  - {a.base}: {b['reply'][:160]!r}\n"
                      f"  - {a.new}: {r['reply'][:160]!r} ({', '.join(why(r))})")
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
