"""Answer-quality comparison of quantized variants of one model (eval_v12.py outputs).

  python scripts/quant_quality.py REF.json OTHER.json [OTHER.json ...] [--out report.json] [--samples 6]

REF is usually INT8 with float decode (the deployed setting). For each mode and set: strict,
partial, language, checks and severe repetition; item level: how many replies are identical to
REF, strict answers gained and lost (with an exact two-sided sign test on the discordant items),
and a few lost items with both replies, as generated.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def sign_test(a: int, b: int) -> float:
    """Two-sided exact binomial test p-value for a gained vs b lost (p = 0.5)."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def severe(row) -> bool:
    return bool({"repeated_phrase", "stutter", "repeated_word", "repetition"} & set(row.get("reasons") or [])) \
        or (row.get("repetition") or 0) >= 1 or row.get("finish_reason") == "repetition"


def compare(ref: dict, other: dict, mode: str, samples: int) -> dict:
    r_rows = {x["id"]: x for x in ref["modes"][mode]["rows"]}
    o_rows = {x["id"]: x for x in other["modes"][mode]["rows"]}
    ids = [i for i in r_rows if i in o_rows]
    sets = sorted({r_rows[i]["set"] for i in ids})
    out = {"label": other.get("label"), "mode": mode, "items": len(ids), "by_set": {}}

    def block(sel):
        n = len(sel)
        sc = [i for i in sel if r_rows[i]["strict"] is not None]
        gained = [i for i in sc if o_rows[i]["strict"] and not r_rows[i]["strict"]]
        lost = [i for i in sc if r_rows[i]["strict"] and not o_rows[i]["strict"]]
        f = lambda rows, k: round(sum(bool(rows[i][k]) for i in sel) / max(1, n), 3)
        g = lambda rows: round(sum(bool(rows[i]["strict"]) for i in sc) / max(1, len(sc)), 3)
        return {"n": n, "strict_ref": g(r_rows), "strict": g(o_rows),
                "partial_ref": round(sum(r_rows[i]["partial"] or 0 for i in sel) / max(1, n), 3),
                "partial": round(sum(o_rows[i]["partial"] or 0 for i in sel) / max(1, n), 3),
                "lang_ok_ref": f(r_rows, "lang_ok"), "lang_ok": f(o_rows, "lang_ok"),
                "checks_ok_ref": f(r_rows, "checks_ok"), "checks_ok": f(o_rows, "checks_ok"),
                "severe_rep_ref": sum(severe(r_rows[i]) for i in sel), "severe_rep": sum(severe(o_rows[i]) for i in sel),
                "identical_reply": round(sum(r_rows[i]["reply"] == o_rows[i]["reply"] for i in sel) / max(1, n), 3),
                "gained": len(gained), "lost": len(lost), "sign_test_p": round(sign_test(len(gained), len(lost)), 3),
                "_lost": lost}
    for s in sets:
        b = block([i for i in ids if r_rows[i]["set"] == s])
        b.pop("_lost")
        out["by_set"][s] = b
    allb = block(ids)
    out["all"] = {k: v for k, v in allb.items() if k != "_lost"}
    out["lost_samples"] = [{"id": i, "prompt": r_rows[i]["prompt"][:120], "ref": r_rows[i]["reply"][:160],
                            "other": o_rows[i]["reply"][:160]} for i in allb["_lost"][:samples]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("others", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--samples", type=int, default=6)
    a = ap.parse_args()
    ref = json.loads(Path(a.ref).read_text())
    report = {"ref": ref.get("label"), "comparisons": []}
    for p in a.others:
        other = json.loads(Path(p).read_text())
        for mode in ref["modes"]:
            if mode in other["modes"]:
                report["comparisons"].append(compare(ref, other, mode, a.samples))
    print(f"reference: {report['ref']}")
    print("| variant | mode | strict (ref → this) | partial | lang ok | checks ok | severe rep | identical replies | gained / lost (p) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c in report["comparisons"]:
        x = c["all"]
        print(f"| {c['label']} | {c['mode']} | {x['strict_ref']} → {x['strict']} | {x['partial_ref']} → {x['partial']} | "
              f"{x['lang_ok_ref']} → {x['lang_ok']} | {x['checks_ok_ref']} → {x['checks_ok']} | "
              f"{x['severe_rep_ref']} → {x['severe_rep']} | {x['identical_reply']} | {x['gained']} / {x['lost']} ({x['sign_test_p']}) |")
    if a.out:
        Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
