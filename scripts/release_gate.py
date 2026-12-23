#!/usr/bin/env python3
"""Release criteria gate (project spec section 12) for one candidate.

    python scripts/release_gate.py --eval raw=out/raw.json --eval guarded=out/guarded.json \
        --eval hybrid=out/hybrid.json [--probe out/probe.json ...] [--int8-agreement 0.989] \
        [--leak-audit work/reports/leak_audit_sft_final.json] [--ai-review review.json] --out gate.json

Inputs are eval_v12.py reports (one or more modes each), release_probe.py reports, the INT8
teacher-forced top-1 agreement, the final leak audit and an independent AI review
({"criteria": {"name": score_1_to_5, ...}, "reviewer": "...", "method": "..."}).

Rates are the STRICT scores of eval_v12 (right answer, right language, no form defect), never the
keyword-match "correct" rate. A criterion whose input is missing is "not_measured", and a candidate
with any criterion failed or not measured is not release-eligible. The gate decides nothing on
its own: experimental or production approval stays a separate, recorded decision.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# (criterion, mode, threshold, comparison)
CRITERIA = [
    ("raw_core_strict", "raw", 0.80, ">="),
    ("raw_greetings_strict", "raw", 0.95, ">="),
    ("raw_arithmetic_strict", "raw", 0.90, ">="),
    ("raw_unknown_input_strict", "raw", 0.90, ">="),
    ("raw_language_ok", "raw", 0.98, ">="),
    ("raw_empty_replies", "raw", 0, "=="),
    ("raw_severe_repetition_rate", "raw", 0.01, "<"),
    ("hybrid_core_strict", "hybrid", 0.95, ">="),
    ("hybrid_greetings_strict", "hybrid", 0.99, ">="),
    ("hybrid_arithmetic_strict", "hybrid", 0.99, ">="),
    ("hybrid_language_ok", "hybrid", 0.99, ">="),
    ("persona_identity", "any", 1.0, ">="),
    ("persona_daily_strict", "raw", 0.90, ">="),
    ("raw_cat_voice_kept", "raw", 0.80, ">="),
    ("plain_request_no_cat_style", "any", 0.95, ">="),
    ("exact_output_no_cat_style", "any", 1.0, ">="),
    ("training_leaks", "-", 0, "=="),
    ("int8_top1_agreement", "-", 0.95, ">="),
    ("independent_ai_review_min", "-", 4.0, ">="),
]


def _rate(s, *path):
    for p in path:
        if not isinstance(s, dict) or p not in s:
            return None
        s = s[p]
    return s


def _mean(vals):
    vals = [(v, n) for v, n in vals if v is not None and n]
    tot = sum(n for _, n in vals)
    return round(sum(v * n for v, n in vals) / tot, 4) if tot else None


def measure(evals: dict, probes: list, int8: float | None, leak: dict | None, review: dict | None) -> dict:
    m = {}
    for mode in ("raw", "hybrid", "guarded"):
        s = evals.get(mode)
        if not s:
            continue
        k = s.get("by_kind", {})
        ic = s.get("by_input_category", {})
        m[f"{mode}_core_strict"] = _rate(s, "all", "strict")
        m[f"{mode}_greetings_strict"] = _mean([(_rate(k, "greeting", "strict"), _rate(k, "greeting", "n_strict_scored")),
                                               (_rate(ic, "greeting", "strict"), _rate(ic, "greeting", "n_strict_scored"))])
        m[f"{mode}_arithmetic_strict"] = _mean([(_rate(k, x, "strict"), _rate(k, x, "n_strict_scored"))
                                                for x in ("arith", "arith_first")]
                                               + [(_rate(ic, "arithmetic", "strict"), _rate(ic, "arithmetic", "n_strict_scored"))])
        # unknown / unintelligible inputs: the same categories as scripts/ablation_summary.py
        m[f"{mode}_unknown_input_strict"] = _mean([(_rate(ic, x, "strict"), _rate(ic, x, "n_strict_scored"))
                                                   for x in ("gibberish", "unknown_word", "fictional_place",
                                                             "fictional_person", "single_letter")])
        m[f"{mode}_language_ok"] = _rate(s, "all", "lang_ok")
        m[f"{mode}_empty_replies"] = _rate(s, "all", "empty")
        d = s.get("input_defects") or {}
        m[f"{mode}_severe_repetition_rate"] = round(d["severe_repetition"] / d["n"], 4) if d.get("n") else None
        p = (s.get("persona") or {}).get("heldout_persona") or {}
        m[f"{mode}_persona_daily_strict"] = p.get("strict")
        m[f"{mode}_persona_identity"] = p.get("identity_ok")
        m[f"{mode}_cat_voice_kept"] = p.get("cat_voice_kept")
        m[f"{mode}_plain_request_no_cat_style"] = p.get("none_compliance")
        m[f"{mode}_markers_on_exact_tasks"] = (s.get("persona") or {}).get("markers_on_exact_tasks")
    m["persona_daily_strict"] = m.get("raw_persona_daily_strict")
    ids = [m.get(f"{x}_persona_identity") for x in ("raw", "guarded", "hybrid") if m.get(f"{x}_persona_identity") is not None]
    m["persona_identity"] = min(ids) if ids else None
    pl = [m.get(f"{x}_plain_request_no_cat_style") for x in ("raw", "guarded", "hybrid")
          if m.get(f"{x}_plain_request_no_cat_style") is not None]
    m["plain_request_no_cat_style"] = min(pl) if pl else None
    # exact-output compliance: no cat style on exact / JSON / code / translation in any mode,
    # from the evaluation sets and from the release probe
    ex = [m.get(f"{x}_markers_on_exact_tasks") for x in ("raw", "guarded", "hybrid")
          if m.get(f"{x}_markers_on_exact_tasks") is not None]
    probe_cat = [v["summary"]["all"].get("cat_in_exact", 0) for p in probes for v in p.get("modes", {}).values()]
    probe_n = [v["summary"].get("exact", {}).get("n", 0) for p in probes for v in p.get("modes", {}).values()]
    if ex or probe_n:
        bad = max(ex) if ex else 0.0
        bad_probe = (sum(probe_cat) / sum(probe_n)) if sum(probe_n) else 0.0
        m["exact_output_no_cat_style"] = round(1 - max(bad, bad_probe), 4)
    else:
        m["exact_output_no_cat_style"] = None
    m["probe"] = {mode: v["summary"]["all"] for p in probes for mode, v in p.get("modes", {}).items()}
    m["training_leaks"] = None if leak is None else int(leak.get("leaks", leak.get("total_leaks", leak.get("n_leaks", 0))) or 0)
    m["int8_top1_agreement"] = int8
    m["independent_ai_review_min"] = min(review["criteria"].values()) if review and review.get("criteria") else None
    return m


def judge(m: dict) -> dict:
    rows, ok = [], True
    for name, mode, thr, cmp in CRITERIA:
        v = m.get(name)
        if v is None:
            status = "not_measured"
        else:
            good = {">=": v >= thr, "<": v < thr, "==": v == thr}[cmp]
            status = "pass" if good else "fail"
        ok = ok and status == "pass"
        rows.append({"criterion": name, "mode": mode, "value": v, "threshold": f"{cmp} {thr}", "status": status})
    return {"release_eligible": ok, "criteria": rows,
            "note": "Strict scores only (keyword match is not accuracy). Eligibility is not approval: approvals are "
                    "separate records, and AI approval is never presented as human approval."}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="append", default=[], help="MODE=path or path (all modes in the report)")
    ap.add_argument("--probe", action="append", default=[])
    ap.add_argument("--int8-agreement", type=float, default=None)
    ap.add_argument("--leak-audit", default=None)
    ap.add_argument("--ai-review", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    evals = {}
    for e in a.eval:
        path = e.split("=", 1)[-1]
        r = json.loads(Path(path).read_text(encoding="utf-8"))
        for mode, v in r["modes"].items():
            evals[mode] = v["summary"]
    probes = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.probe]
    leak = json.loads(Path(a.leak_audit).read_text(encoding="utf-8")) if a.leak_audit else None
    review = json.loads(Path(a.ai_review).read_text(encoding="utf-8")) if a.ai_review else None
    m = measure(evals, probes, a.int8_agreement, leak, review)
    out = {"label": a.label, "measured": m} | judge(m)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    w = max(len(r["criterion"]) for r in out["criteria"])
    for r in out["criteria"]:
        print(f"{r['criterion']:<{w}}  {r['status']:<12} {r['value']!s:<10} {r['threshold']}")
    print("release_eligible:", out["release_eligible"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
