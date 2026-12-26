#!/usr/bin/env python3
"""Detailed comparison of SFT candidates from the ablation evaluation artifacts
(directories ablation-eval-<variant>-<which>-<mode> with eval.json, probe.json, context.json).

    python scripts/rel_report.py evals/ --out rel_report.md [--json rel_report.json]

For every candidate and mode it reports, from the rows themselves (nothing is selected):
  - strict scores overall, per input category (greeting, arithmetic, unknown input), per kind
  - language: lang_ok, foreign-script replies, per language strict and lang_ok
  - personality: cat-expression rate, Korean 냥 rate, distinct expressions, fit to the expected
    feeling per feeling, cat style on exact / plain items, excessive and repeated expressions
  - hallucination proxies: invented numbers and formulas in replies to short inputs
  - conversation state: release-probe flags per kind (self-introduction, copies, code leaks)
  - replies side by side for the same prompts (Raw), per language
Strict = right answer, right language, no form defect; keyword matches are never accuracy.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

UNKNOWN = ("gibberish", "unknown_word", "fictional_place", "fictional_person", "single_letter")
LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")
NAME = re.compile(r"ablation-eval-(.+)-(best|last)-(raw|guarded|hybrid)$")


def load(root: Path):
    cands = defaultdict(dict)
    for d in sorted(root.iterdir()):
        m = NAME.match(d.name)
        if not m or not (d / "eval.json").exists():
            continue
        var, which, mode = m.groups()
        ev = json.loads((d / "eval.json").read_text(encoding="utf-8"))
        ent = {"eval": ev["modes"][mode], "utf8": ev.get("utf8_constraint", "on (default)")}
        for extra in ("probe", "context"):
            if (d / f"{extra}.json").exists():
                ent[extra] = json.loads((d / f"{extra}.json").read_text(encoding="utf-8"))
        cands[f"{var}-{which}"][mode] = ent
    return cands


def rate(rows, f):
    rows = list(rows)
    return round(sum(bool(f(r)) for r in rows) / len(rows), 3) if rows else None


def strict(rows):
    st = [r for r in rows if r.get("strict") is not None]
    return round(sum(r["strict"] for r in st) / len(st), 3) if st else None


def analyse(ent, items, mode=None):
    from hgai11.persona import excessive, find_markers, nyang_count, profile, suits
    rows = ent["eval"]["rows"]
    inp = [r for r in rows if r.get("input_category")]
    per = [r for r in rows if r["set"] == "heldout_persona"]
    out = {"n": len(rows), "all_strict": strict(rows),
           "greeting": strict([r for r in inp if r["input_category"] == "greeting"]),
           "arithmetic_inputs": strict([r for r in inp if r["input_category"] == "arithmetic"]),
           "arithmetic_items": strict([r for r in rows if r["kind"] in ("arith", "arith_first")]),
           "unknown_input": strict([r for r in inp if r["input_category"] in UNKNOWN]),
           "lang_ok": rate(rows, lambda r: r["lang_ok"]), "empty": sum(r["empty"] for r in rows),
           "inputs_new_numbers": rate(inp, lambda r: r.get("new_numbers")),
           "inputs_formula": rate(inp, lambda r: r.get("formula")),
           "inputs_severe_repetition": rate(inp, lambda r: r.get("repetition"))}
    profs = {r["id"]: profile(r["reply"], r["lang"]) for r in rows}
    out["cat_expression_rate"] = rate(rows, lambda r: profs[r["id"]]["markers"])
    ko = [r for r in rows if r["lang"] == "ko"]
    out["ko_nyang_rate"] = rate(ko, lambda r: nyang_count(r["reply"]) > 0)
    used = Counter(m.lower() for r in rows for m in profs[r["id"]]["markers"])
    out["distinct_expressions"] = len(used)
    out["top_expressions"] = used.most_common(8)
    feel = defaultdict(list)
    for r in per:
        c = (items.get(r["id"]) or {}).get("criteria") or {}
        if c.get("style") == "warm" or c.get("feeling"):
            feel[c.get("feeling") or "?"].append(r)
    out["persona_strict"] = strict(per)
    out["fit_by_feeling"] = {f: {"n": len(v), "any_expression": rate(v, lambda r: profs[r["id"]]["markers"]),
                                 "fits": rate(v, lambda r: suits(profs[r["id"]], f))} for f, v in sorted(feel.items())}
    none = [r for r in per if ((items.get(r["id"]) or {}).get("criteria") or {}).get("style") == "none"]
    exactish = [r for r in rows if r["kind"] in ("exact", "code", "code_exec", "translation")] + none
    out["cat_style_on_exact_or_plain"] = rate(exactish, lambda r: profs[r["id"]]["markers"] or nyang_count(r["reply"]))
    out["excessive"] = rate(rows, lambda r: excessive(profs[r["id"]], r["reply"]))
    out["by_lang"] = {lg: {"n": len(v), "strict": strict(v), "lang_ok": rate(v, lambda r: r["lang_ok"]),
                           "cat_expression": rate(v, lambda r: profs[r["id"]]["markers"]),
                           "persona_strict": strict([r for r in v if r["set"] == "heldout_persona"])}
                      for lg in LANGS for v in [[r for r in rows if r["lang"] == lg]] if v}
    if "probe" in ent:
        pm = ent["probe"]["modes"]
        v = pm.get(mode) if mode in pm else (next(iter(pm.values())) if len(pm) == 1 else None)
        if v:
            out["probe"] = dict(v["summary"])
            out["probe_rows"] = v["rows"]
    if "context" in ent:
        c = ent["context"]
        out["context_runs"] = {k: [x["reply"][:120] for x in v["conversation"]] for k, v in c.get("runs", {}).items()}
    return out


def fmt(v):
    return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def main(argv=None):
    from hgai11.evalsets import persona_eval_items
    ap = argparse.ArgumentParser()
    ap.add_argument("evals")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    items = {it["id"]: it for it in persona_eval_items()}
    cands = load(Path(a.evals))
    res = {c: {m: analyse(e, items, m) for m, e in modes.items()} for c, modes in cands.items()}
    L = [f"# SFT candidate comparison ({', '.join(sorted(res))})", ""]
    keys = ["all_strict", "greeting", "arithmetic_inputs", "arithmetic_items", "unknown_input", "lang_ok", "empty",
            "inputs_new_numbers", "inputs_formula", "inputs_severe_repetition", "persona_strict", "cat_expression_rate",
            "ko_nyang_rate", "distinct_expressions", "cat_style_on_exact_or_plain", "excessive"]
    for mode in ("raw", "guarded", "hybrid"):
        cs = [c for c in sorted(res) if mode in res[c]]
        if not cs:
            continue
        L += [f"## {mode}", "", "| metric | " + " | ".join(cs) + " |", "|---|" + "---|" * len(cs)]
        for k in keys:
            L.append(f"| {k} | " + " | ".join(fmt(res[c][mode].get(k)) for c in cs) + " |")
        pk = ["self_intro", "same_as_prev", "code_like", "new_numbers", "lang_bad", "foreign", "fffd", "cat", "cat_in_exact"]
        for kind in ("all", "context", "short", "halluc", "persona", "exact", "plain", "lang"):
            vals = [(res[c][mode].get("probe") or {}).get(kind) for c in cs]
            if any(vals):
                L.append(f"| probe {kind} (n={next(v['n'] for v in vals if v)}) | " + " | ".join(
                    ", ".join(f"{x}={v.get(x, 0)}" for x in pk if v and v.get(x)) or "0" if v else "-" for v in vals) + " |")
        L += ["", f"### {mode}: by language (strict / lang_ok / cat expression / persona strict)", "",
              "| lang | " + " | ".join(cs) + " |", "|---|" + "---|" * len(cs)]
        for lg in LANGS:
            L.append(f"| {lg} | " + " | ".join(
                "/".join(fmt((res[c][mode]["by_lang"].get(lg) or {}).get(x)) for x in ("strict", "lang_ok", "cat_expression", "persona_strict"))
                for c in cs) + " |")
        feelings = sorted({f for c in cs for f in res[c][mode]["fit_by_feeling"]})
        if feelings:
            L += ["", f"### {mode}: personality by expected feeling (any expression / fits the feeling)", "",
                  "| feeling | " + " | ".join(cs) + " |", "|---|" + "---|" * len(cs)]
            for f in feelings:
                L.append(f"| {f} | " + " | ".join(
                    "/".join(fmt((res[c][mode]["fit_by_feeling"].get(f) or {}).get(x)) for x in ("any_expression", "fits"))
                    for c in cs) + " |")
        L += ["", f"top expressions: " + "; ".join(f"{c}: {res[c][mode]['top_expressions']}" for c in cs), ""]
    # replies side by side (Raw): the probe turns, and per language two personality items
    cs = [c for c in sorted(res) if "raw" in res[c]]
    if cs:
        L += ["## Raw replies side by side", ""]
        base = res[cs[0]]["raw"].get("probe_rows") or []
        for i, r in enumerate(base):
            L.append(f"- **{r['id']} t{r['turn']}** `{r['prompt']}`")
            for c in cs:
                pr = res[c]["raw"].get("probe_rows") or []
                if i < len(pr):
                    L.append(f"  - {c}: {' '.join(str(pr[i]['reply']).split())[:200]}")
        rows = {c: {r["id"]: r for r in cands[c]["raw"]["eval"]["rows"]} for c in cs}
        for lg in LANGS:
            ids = [i for i, r in rows[cs[0]].items() if r["lang"] == lg and r["set"] == "heldout_persona"][:3]
            ids += [i for i, r in rows[cs[0]].items() if r["lang"] == lg and r.get("input_category") in ("greeting", "gibberish", "emotion")][:2]
            for i in ids:
                L.append(f"- **{lg} {i}** `{rows[cs[0]][i]['prompt']}`")
                for c in cs:
                    if i in rows[c]:
                        L.append(f"  - {c}: {' '.join(rows[c][i]['reply'].split())[:200]}")
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    if a.json:
        slim = {c: {m: {k: v for k, v in x.items() if k != "probe_rows"} for m, x in d.items()} for c, d in res.items()}
        Path(a.json).write_text(json.dumps(slim, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
