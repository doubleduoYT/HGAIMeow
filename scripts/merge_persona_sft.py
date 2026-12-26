#!/usr/bin/env python3
"""Add the versioned personality SFT set to a built SFT directory, right before SFT.

    python scripts/merge_persona_sft.py --sft-dir work/build/sft \
        --persona data/sft_v12/persona_20261216.jsonl --out work/reports/persona_merge.json
    python scripts/merge_persona_sft.py --sft-dir work/build/sft_control --out ...   # filter only

The data build (build_v12_data.yml) made the SFT sets before the personality set and
its held-out benchmark existed. This step, run in both variants:

1. drops every row of train.jsonl / val.jsonl that overlaps an evaluation item, with
   the current evaluation guard (which now also covers the held-out personality and
   skill prompts) - so both variants are compared on the same unseen items;
2. with --persona (the improved variant only): appends the personality dialogues,
   about 5% of their groups to val.jsonl so validation loss sees them too.

The input directory is rewritten in place; the report lists every count.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hgai11.evalguard import EvalGuard  # noqa: E402


def read(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def write(p: Path, rows):
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-dir", required=True)
    ap.add_argument("--persona", default=None)
    ap.add_argument("--val-share", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = Path(a.sft_dir)
    if not (d / "train.jsonl").is_file():
        raise SystemExit(f"no SFT set at {d}/train.jsonl: the data artifact does not contain this variant")
    guard = EvalGuard()
    report = {"sft_dir": str(d), "persona": a.persona, "dropped": {}, "before": {}, "after": {}}
    data = {}
    for split in ("train", "val"):
        rows = read(d / f"{split}.jsonl")
        report["before"][split] = len(rows)
        kept, why = [], Counter()
        for r in rows:
            reason = guard.messages_reason(r["messages"])
            if reason:
                why[f"{reason}:{r.get('source')}"] += 1
            else:
                kept.append(r)
        report["dropped"][split] = dict(why)
        data[split] = kept
    if a.persona:
        p = Path(a.persona)
        rows = read(p)
        report["persona_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        bad = [r for r in rows if guard.messages_reason(r["messages"])]
        if bad:
            raise SystemExit(f"{len(bad)} personality rows overlap evaluation items: regenerate the set")
        to_val = [r for r in rows if int(hashlib.sha256(r["group"].encode()).hexdigest(), 16) % 1000 < a.val_share * 1000]
        to_train = [r for r in rows if r not in to_val]
        data["train"] += to_train
        data["val"] += to_val
        report["persona_added"] = {"train": len(to_train), "val": len(to_val),
                                   "by_lang": dict(Counter(r["lang"] for r in rows))}
    mix = d / "mix.json"
    if a.persona and mix.is_file():   # without a weight the persona family would never be sampled
        from hgai11.sft_data import added_mix
        report["mix"] = added_mix(data["train"], json.loads(mix.read_text(encoding="utf-8")))
        mix.write_text(json.dumps(report["mix"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split, rows in data.items():
        write(d / f"{split}.jsonl", rows)
        report["after"][split] = len(rows)
    tr = report["after"]["train"]
    if a.persona:
        report["persona_share_of_train"] = round(report["persona_added"]["train"] / max(1, tr), 4)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
