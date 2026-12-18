#!/usr/bin/env python3
"""Compare two scripts/eval_v12.py reports (baseline vs candidate), mode by mode and
set by set. Prints a Markdown table and writes the numbers as JSON. Every item of
both reports is counted; nothing is selected.

    python scripts/compare_v12.py base.json cand.json --out compare.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

METRICS = ("strict", "partial", "lang_ok", "checks_ok", "empty", "stop_rate", "max_seconds")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("cand")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    b, c = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a.base, a.cand))
    out = {"base": b.get("label"), "candidate": c.get("label"), "modes": {}}
    lines = [f"### {c.get('label')} vs {b.get('label')}", "",
             "| mode | group | n | strict | partial | lang_ok | empty |", "|---|---|---|---|---|---|---|"]
    for mode in sorted(set(b["modes"]) & set(c["modes"])):
        sb, sc = b["modes"][mode]["summary"], c["modes"][mode]["summary"]
        groups = {"all": (sb["all"], sc["all"])}
        for key in ("by_set", "by_lang", "by_kind"):
            for g in sorted(set(sb.get(key, {})) & set(sc.get(key, {}))):
                groups[f"{key[3:]}:{g}"] = (sb[key][g], sc[key][g])
        res = {}
        for g, (x, y) in groups.items():
            res[g] = {m: {"base": x.get(m), "cand": y.get(m),
                          "delta": round(y[m] - x[m], 3) if isinstance(x.get(m), (int, float)) and isinstance(y.get(m), (int, float)) else None}
                      for m in METRICS}
            if g == "all" or g.startswith("set:"):
                def f(m):
                    d = res[g][m]
                    return "—" if d["cand"] is None else f"{d['base']} → **{d['cand']}**"
                lines.append(f"| {mode} | {g} | {y.get('n')} | {f('strict')} | {f('partial')} | {f('lang_ok')} | {f('empty')} |")
        out["modes"][mode] = res
    if "int8_vs_fp32" in c:
        out["int8_vs_fp32"] = c["int8_vs_fp32"]
        lines += ["", f"INT8 vs FP32 top-1 agreement (candidate): {c['int8_vs_fp32'].get('top1_agreement')}"]
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
