#!/usr/bin/env python3
"""Download the open SFT datasets listed in data/sources/registry.json.

Runs where Hugging Face is reachable (Colab, GitHub Actions). For each entry:
  1. read the license from the Hub (dataset card metadata)
  2. skip the dataset unless it matches expected_license
  3. convert to chat records {messages, context, source, license, ...}
  4. write data/external/<name>.jsonl and data/external/MANIFEST.json

    pip install datasets huggingface_hub
    python scripts/fetch_open_datasets.py [--only dolly_ko oasst2]

build_sft() picks these files up automatically if they exist.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import random
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data" / "external"


def hub_license(hf_id: str):
    from huggingface_hub import HfApi
    info = HfApi().dataset_info(hf_id)
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None) or {}
    lic = card.get("license") if isinstance(card, dict) else getattr(card, "license", None)
    if isinstance(lic, list):
        lic = lic[0] if lic else None
    return (lic or "").lower() or None


def ok_text(s: str, lo=8, hi=700) -> bool:
    return isinstance(s, str) and lo <= len(s.strip()) <= hi and "http" not in s


def conv_dolly(ds, entry, rng):
    keep = {"open_qa", "general_qa", "closed_qa", "brainstorming", "classification", "information_extraction"}
    for r in ds:
        if r.get("category") not in keep or not ok_text(r["instruction"], 4, 400) or not ok_text(r["response"]):
            continue
        ctx = r.get("context") or None
        if ctx and len(ctx) > 900:
            continue
        yield {"messages": [{"role": "user", "content": r["instruction"].strip()},
                            {"role": "assistant", "content": r["response"].strip()}],
               "context": ("- " + ctx.strip()) if ctx else None, "category": r.get("category")}


def conv_oasst(ds, entry, rng):
    langs = set(entry["lang"]) if isinstance(entry["lang"], list) else {entry["lang"]}
    msgs = {r["message_id"]: r for r in ds if r.get("lang") in langs and not r.get("deleted")
            and (r.get("review_result") is not False)}
    children = {}
    for m in msgs.values():
        children.setdefault(m.get("parent_id"), []).append(m)

    def best(pid, role):
        c = [m for m in children.get(pid, []) if m["role"] == role]
        c.sort(key=lambda m: (m.get("rank") is None, m.get("rank") or 0))
        return c[0] if c else None

    for root in children.get(None, []):
        if root["role"] != "prompter":
            continue
        turns, cur = [], root
        while cur is not None and len(turns) < 6:
            turns.append(cur)
            cur = best(cur["message_id"], "assistant" if cur["role"] == "prompter" else "prompter")
        if len(turns) % 2:
            turns = turns[:-1]
        if not turns or not all(ok_text(t["text"], 2, 900) for t in turns):
            continue
        yield {"messages": [{"role": "user" if t["role"] == "prompter" else "assistant", "content": t["text"].strip()}
                            for t in turns], "context": None, "lang": root.get("lang")}


def conv_mbpp(ds, entry, rng):
    for r in ds:
        code = r["code"].replace("\r\n", "\n").strip()
        if len(code) > 600:
            continue
        yield {"messages": [{"role": "user", "content": r["text"].strip()},
                            {"role": "assistant", "content": "```python\n" + code + "\n```"}], "context": None}


CONVERTERS = {"dolly": conv_dolly, "oasst": conv_oasst, "mbpp": conv_mbpp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from datasets import load_dataset
    reg = json.loads((BASE / "data/sources/registry.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    man_path = OUT / "MANIFEST.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    rng = random.Random(a.seed)
    for e in reg["datasets"]:
        if a.only and e["name"] not in a.only:
            continue
        rec = {"hf_id": e["hf_id"], "expected_license": e["expected_license"], "attribution": e["attribution"],
               "fetched": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
        try:
            lic = hub_license(e["hf_id"])
        except Exception as exc:  # noqa: BLE001
            rec.update(status="skipped", reason=f"license lookup failed: {exc!r}")
            manifest[e["name"]] = rec
            print(e["name"], rec["status"], rec["reason"], file=sys.stderr)
            continue
        rec["hub_license"] = lic
        if lic not in e["expected_license"]:
            rec.update(status="skipped", reason=f"license {lic!r} not in {e['expected_license']}")
            manifest[e["name"]] = rec
            print(e["name"], "skipped:", rec["reason"], file=sys.stderr)
            continue
        try:
            ds = load_dataset(e["hf_id"], e.get("config"), split="train")
            rows = list(CONVERTERS[e["kind"]](ds, e, rng))
        except Exception as exc:  # noqa: BLE001  one failing dataset must not stop the others
            reason = f"{type(exc).__name__}: {str(exc)[:300]}"
            if "gated" in str(exc).lower():
                reason = ("gated on the Hub: accept the dataset terms on huggingface.co with your account and "
                          "set HF_TOKEN (Colab secret) before running; " + reason)
            rec.update(status="skipped", reason=reason)
            manifest[e["name"]] = rec
            print(e["name"], "skipped:", reason, file=sys.stderr)
            continue
        rng.shuffle(rows)
        rows = rows[: e["max_examples"]]
        path = OUT / f"{e['name']}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                r.update(source=f"ext:{e['name']}", license=lic, id=f"{e['name']}-{i}",
                         lang=r.get("lang") or (e["lang"] if isinstance(e["lang"], str) else None))
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rec.update(status="ok", examples=len(rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        manifest[e["name"]] = rec
        print(e["name"], "ok", len(rows), lic)
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ok = [k for k, v in manifest.items() if v.get("status") == "ok"]
    print(f"datasets ready: {ok or 'none'}", file=sys.stderr)


if __name__ == "__main__":
    main()
