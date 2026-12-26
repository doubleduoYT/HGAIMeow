#!/usr/bin/env python3
"""Candidates against the deployed model, on the same items, Raw and Hybrid apart.

    python scripts/compare_deployed.py evals --out compare_deployed.json

A candidate is "worse" when any metric falls behind the deployed model by more than TOL. Metrics
missing on either side are listed, never assumed. This file is a record: `auto_deploy` is always
false, and a candidate marked worse must not be packaged or approved.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.release_gate import measure  # noqa: E402

TOL = 0.02
# metric -> +1 higher is better, -1 lower is better
GATE = {"core_strict": 1, "greetings_strict": 1, "arithmetic_strict": 1, "unknown_input_strict": 1, "language_ok": 1,
        "severe_repetition_rate": -1, "persona_daily_strict": 1, "persona_identity": 1, "cat_voice_kept": 1,
        "plain_request_no_cat_style": 1, "markers_on_exact_tasks": -1}
REL9 = {"ko_nyang_rate": 1, "ko_natural_form": 1, "ko_nyang_and_natural": 1, "ko_yonyang_rate": -1, "broken_ending_rate": -1,
        "excessive_rate": -1, "loop_rate": -1, "salad_rate": -1, "empty_rate": -1, "context_correct": 1, "identity_correct": 1, "identity_confused": -1,
        "plain_no_cat": 1, "calc_no_cat": 1, "code_no_cat": 1, "translate_no_cat": 1,
        "calc_correct": 1, "code_correct": 1, "translate_correct": 1}


def metrics(d: Path, mode: str) -> dict:
    out = {}
    if (d / "eval.json").exists():
        s = json.loads((d / "eval.json").read_text(encoding="utf-8"))["modes"][mode]["summary"]
        m = measure({mode: s}, [], None, None, None)
        out |= {k: m.get(f"{mode}_{k}") for k in GATE}
        out |= {f"strict_{lg}": v.get("strict") for lg, v in s.get("by_lang", {}).items()}
    if (d / "rel9.json").exists():
        r = json.loads((d / "rel9.json").read_text(encoding="utf-8"))["modes"][mode]["summary"]
        out |= {k: r.get(k) for k in REL9}
    return out


def compare(cand: dict, ref: dict) -> dict:
    sign = GATE | REL9
    worse, better, missing = [], [], []
    for k in sorted(set(cand) | set(ref)):
        a, b = cand.get(k), ref.get(k)
        if a is None or b is None:
            missing.append(k)
            continue
        d = (a - b) * sign.get(k, 1)
        (worse if d < -TOL else better if d > TOL else []).append(k)
    return {"worse": worse, "better": better, "not_measured": missing}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("evals")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    table = {}
    for d in sorted(Path(a.evals).iterdir()):
        m = re.fullmatch(r"ablation-eval-(.+-(?:best|last|deployed))-(raw|hybrid)", d.name)
        if m:
            table.setdefault(m.group(1), {})[m.group(2)] = metrics(d, m.group(2))
    ref = next((k for k in table if k.endswith("-deployed")), None)
    res = {"tolerance": TOL, "reference": ref, "metrics": table, "verdict": {}, "auto_deploy": False}
    for k in table:
        if k == ref:
            continue
        v = {mode: compare(table[k].get(mode, {}), table.get(ref, {}).get(mode, {})) for mode in ("raw", "hybrid")}
        measured = ref is not None and all(set(v[m]["worse"]) | set(v[m]["better"]) or table[k].get(m) for m in v)
        gaps = [f"{m}:{x}" for m in v for x in v[m]["not_measured"]]
        v["not_worse_than_deployed"] = bool(measured and not gaps and not any(v[m]["worse"] for m in ("raw", "hybrid")))
        res["verdict"][k] = v
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    names = sorted(table, key=lambda x: (x != ref, x))
    for mode in ("raw", "hybrid"):
        print(f"### {mode} (reference: {ref})\n\n| metric | " + " | ".join(names) + " |\n|" + "---|" * (len(names) + 1))
        for k in sorted({k for n in names for k in table[n].get(mode, {})}):
            print(f"| {k} | " + " | ".join(str(table[n].get(mode, {}).get(k)) for n in names) + " |")
        print()
    for k, v in res["verdict"].items():
        print(f"- {k}: not worse than deployed: {v['not_worse_than_deployed']}; raw worse: {v['raw']['worse']}; hybrid worse: {v['hybrid']['worse']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
