#!/usr/bin/env python3
"""Collect the SFT ablation evaluations (sft_ablation_v12.yml) into one table.

Each artifact directory is named ablation-eval-<variant>-<which>-<mode> and holds the
eval.json of scripts/eval_v12.py for that mode (and context.json for raw). Every row of
every report is counted; nothing is selected. Targets are development targets: a
variant that misses one is reported as missing it.

    python scripts/ablation_summary.py evals/ --out ablation_summary.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# development targets from the input-understanding upgrade request (not achieved results)
TARGETS = {"greeting": 0.95, "arithmetic": 0.90, "unknown": 0.90, "lang_ok": 0.98, "empty": 0.0, "severe_repetition": 0.01}
UNKNOWN = ("gibberish", "unknown_word", "fictional_place", "fictional_person", "single_letter")


def _rate(cat, names):
    rs = [cat[n] for n in names if n in cat and cat[n].get("strict") is not None]
    n = sum(r["n_strict_scored"] for r in rs)
    return round(sum(r["strict"] * r["n_strict_scored"] for r in rs) / n, 3) if n else None


def row(ev: dict) -> dict:
    out = {}
    for mode, v in ev["modes"].items():
        s = v["summary"]
        cat = s.get("by_input_category", {})
        d = s.get("input_defects", {})
        n = d.get("n") or 0
        out[mode] = {
            "all_strict": s["all"].get("strict"), "n": s["all"]["n"],
            "by_set": {k: x.get("strict") for k, x in s.get("by_set", {}).items()},
            "greeting": _rate(cat, ["greeting"]), "arithmetic": _rate(cat, ["arithmetic"]), "unknown": _rate(cat, UNKNOWN),
            "lang_ok": d.get("lang_ok"), "empty": round(d.get("empty", 0) / n, 3) if n else None,
            "severe_repetition": round(d.get("severe_repetition", 0) / n, 3) if n else None,
            "new_numbers": d.get("new_numbers"), "formula": d.get("formula"),
            "max_seconds": s["all"].get("max_seconds"),
        }
    return out


def context_summary(c: dict) -> dict:
    """Context defects (hgai11.checks.context_reasons) per mode over the repro conversations."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hgai11.checks import context_reasons
    out = {}
    for key, run in c.get("runs", {}).items():
        mode = key.split("/")[0]
        o = out.setdefault(mode, {"turns": 0, "context_defects": 0, "identical_to_previous": 0})
        hist = []
        for t in run["conversation"]:
            if hist:
                o["turns"] += 1
                o["context_defects"] += bool(context_reasons(t["prompt"], t["reply"], hist))
                o["identical_to_previous"] += bool(t["reply"].strip() and t["reply"].strip() == hist[-1]["content"].strip()
                                                    and t["prompt"].strip() != hist[-2]["content"].strip())
            hist += [{"role": "user", "content": t["prompt"]}, {"role": "assistant", "content": t["reply"]}]
    return out


def meets(m: dict) -> dict:
    res = {}
    for k, t in TARGETS.items():
        v = m.get(k)
        res[k] = None if v is None else (v <= t if k in ("empty", "severe_repetition") else v >= t)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("evals")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    table, ctx = {}, {}
    for d in sorted(Path(a.evals).iterdir()):
        m = re.fullmatch(r"ablation-eval-(.+)-(best|last|deployed)-(raw|guarded|hybrid)", d.name)
        if not m or not (d / "eval.json").exists():
            continue
        key = f"{m.group(1)} {m.group(2)}"
        ev = json.loads((d / "eval.json").read_text(encoding="utf-8"))
        table.setdefault(key, {}).update(row(ev))
        if (d / "context.json").exists():
            c = json.loads((d / "context.json").read_text(encoding="utf-8"))
            ctx[key] = context_summary(c)
    for key, modes in table.items():
        for mode, mrow in modes.items():
            mrow["meets_target"] = meets(mrow)
    Path(a.out).write_text(json.dumps({"targets": TARGETS, "table": table, "context": ctx}, ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8")
    lines = ["### SFT ablation (held-out; development targets in brackets)", "",
             "| variant | mode | all strict | greeting [≥.95] | arithmetic [≥.90] | unknown [≥.90] | lang [≥.98] | empty [0] | severe rep [<.01] | new numbers | formula |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(table):
        for mode in ("raw", "guarded", "hybrid"):
            r = table[key].get(mode)
            if r:
                lines.append(f"| {key} | {mode} | {r['all_strict']} | {r['greeting']} | {r['arithmetic']} | {r['unknown']} | {r['lang_ok']} | "
                             f"{r['empty']} | {r['severe_repetition']} | {r['new_numbers']} | {r['formula']} |")
    if ctx:
        lines += ["", "Conversation-state reproduction (raw):", ""] + [f"- {k}: {json.dumps(v, ensure_ascii=False)}" for k, v in sorted(ctx.items())]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
