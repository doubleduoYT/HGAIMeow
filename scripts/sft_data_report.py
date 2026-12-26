#!/usr/bin/env python3
"""What one SFT run really trains on, external sets included: per family and per language the rows,
the sampling weight and the expected epochs; the 냥체 share; the leak audit; restyled samples.

    python scripts/sft_data_report.py --sft work/build/sft --merge variant_merge.json --leaks leak.json \
        --checkpoint init.pt --steps 12000 --batch 8 --out data_report.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")


def report(rows: list[dict], mix: dict, steps: int, batch: int) -> dict:
    from hgai11.gen.nyang_ko import polite_nyang, share
    from hgai11.sft_data import family_of
    fam, lang = Counter(), defaultdict(Counter)
    for r in rows:
        f = r.get("family") or family_of(r.get("source", "legacy"))
        fam[f] += 1
        lang[f][r.get("lang", "ko")] += 1
    tot = sum(mix.get(f, 0) for f in fam) or 1
    fams = {f: {"rows": n, "row_share": round(n / len(rows), 4), "weight": round(mix.get(f, 0) / tot, 4),
                "epochs": round(steps * batch * mix.get(f, 0) / tot / n, 2)} for f, n in fam.most_common()}
    seen = Counter()
    for f, c in lang.items():
        for lg, n in c.items():
            seen[lg] += fams[f]["weight"] * n / fam[f]
    return {"rows": len(rows), "families": fams, "external_rows": sum(n for f, n in fam.items() if f.startswith("external")),
            "external_weight": round(sum(v["weight"] for f, v in fams.items() if f.startswith("external")), 4),
            "unsampled": [f for f in fam if not mix.get(f)],
            "lang_rows": dict(Counter(r.get("lang", "ko") for r in rows).most_common()),
            "lang_weight": {k: round(v, 4) for k, v in seen.most_common()}, "korean_nyang": share(rows),
            "yonyang_replies": sum(polite_nyang(m["content"]) for r in rows for m in r["messages"] if m["role"] == "assistant")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--merge", required=True)
    ap.add_argument("--leaks", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = Path(a.sft)
    rows = [json.loads(l) for l in (d / "train.jsonl").open(encoding="utf-8")]
    rep = report(rows, json.loads((d / "mix.json").read_text(encoding="utf-8")), a.steps, a.batch)
    leak = json.loads(Path(a.leaks).read_text(encoding="utf-8"))
    rep["leak_audit"] = {"leaks": leak["leaks"], "sft": {k: {x: y for x, y in v.items() if x != "examples"} for k, v in leak["sft"].items()}}
    merge = json.loads(Path(a.merge).read_text(encoding="utf-8"))
    rep["dropped"], rep["ko_nyang"] = merge["dropped"], merge.get("ko_nyang")
    bad = [f"no weight: {f}" for f in rep["unsampled"]] + [f"no rows: {x}" for x in LANGS if not rep["lang_rows"].get(x)]
    if leak["leaks"]:
        bad.append(f"{leak['leaks']} leaks")
    if a.checkpoint:
        import torch
        c = torch.load(a.checkpoint, map_location="cpu", weights_only=False, mmap=True)
        emb = next(v for k, v in c["model"].items() if v.ndim == 2 and "emb" in k)
        seen, n = set(), 0
        for v in c["model"].values():          # tied weights share one storage and count once
            if v.data_ptr() not in seen:
                seen.add(v.data_ptr())
                n += v.numel()
        rep["model"] = {"params": n, "vocab": emb.shape[0], "init_step": int(c["step"])}
        if emb.shape[0] != 32000:
            bad.append(f"vocabulary {emb.shape[0]}")
    rep["problems"] = bad
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "families"}, ensure_ascii=False))
    print("| family | rows | row share | sampling weight | epochs |\n|---|---|---|---|---|")
    for f, v in rep["families"].items():
        print(f"| {f} | {v['rows']} | {v['row_share']:.2%} | {v['weight']:.2%} | {v['epochs']} |")
    ko = [(r["source"], m["content"]) for r in rows if r.get("lang", "ko") == "ko" and str(r.get("source")).startswith("external")
          for m in r["messages"] if m["role"] == "assistant" and re.search(r"[가-힣]", m["content"])]
    for src, t in random.Random(0).sample(ko, min(60, len(ko))):
        print("KO-SAMPLE", src, "|", t[:220].replace("\n", " / "))
    if bad:
        print("PROBLEMS:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
