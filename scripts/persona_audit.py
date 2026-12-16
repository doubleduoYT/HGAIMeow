"""Measure HGAIM's cat personality in training data and model replies.

  python scripts/persona_audit.py --out reports/v12/persona_audit.json \
      --legacy --sft old=work/build/sft_control/train.jsonl --replies 25k=reports/v12/eval_v12_base25k.json

Per source and language: replies, share with any cat expression beyond the 냥 ending,
share of Korean replies ending in "다냥", emoticon share, distinct expressions, the most
used ones, expression kinds, and the share of replies with too much character.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hgai11.persona import excessive, profile  # noqa: E402


def _lang(text: str) -> str:
    from hgai11.langs import detect_lang
    return detect_lang(text) or "ko"


def legacy_replies():
    from build_dataset import parse_pairs
    for name in ("train.txt", "train_v10_extra.txt", "train_en.txt"):
        p = ROOT / name
        if p.exists():
            for _, a in parse_pairs(p.read_text(encoding="utf-8")):
                yield _lang(a), a
    for p in sorted((ROOT / "data/dialogues").glob("*.jsonl")):
        for line in p.open(encoding="utf-8"):
            d = json.loads(line)
            for m in d.get("messages", []):
                if m["role"] == "assistant":
                    yield d.get("lang") or _lang(m["content"]), m["content"]


def sft_replies(path):
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        for m in d.get("messages", []):
            if m["role"] == "assistant":
                yield d.get("lang") or _lang(m["content"]), m["content"]


def eval_replies(path, mode):
    r = json.load(open(path, encoding="utf-8"))
    for row in r["modes"][mode]["rows"]:
        yield row["lang"], row["reply"]


def summarize(pairs):
    by = defaultdict(list)
    for lang, text in pairs:
        by[lang].append(text)
    out = {}
    for lang, texts in sorted(by.items()):
        ps = [profile(t, lang) for t in texts]
        used = Counter(m for p in ps for m in p["markers"])
        kinds = Counter(k for p in ps for k, v in p["kinds"].items() for _ in range(v))
        n = len(texts)
        out[lang] = {
            "replies": n,
            "any_expression": round(sum(bool(p["markers"]) for p in ps) / n, 3),
            "nyang_share": round(sum(p["nyang"] > 0 for p in ps) / n, 3) if lang == "ko" else None,
            "danyang_end": round(sum(p["danyang_end"] for p in ps) / n, 3) if lang == "ko" else None,
            "emoticon_share": round(sum(p["emoticons"] > 0 for p in ps) / n, 3),
            "excessive": round(sum(excessive(p, t) for p, t in zip(ps, texts)) / n, 3),
            "distinct_expressions": len(used),
            "top": used.most_common(8),
            "kinds": dict(kinds),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--legacy", action="store_true", help="train*.txt and data/dialogues")
    ap.add_argument("--sft", action="append", default=[], help="name=path to an SFT train.jsonl")
    ap.add_argument("--replies", action="append", default=[], help="name=path to an eval_v12 report")
    a = ap.parse_args()
    report = {}
    if a.legacy:
        report["legacy"] = summarize(legacy_replies())
    for spec in a.sft:
        name, path = spec.split("=", 1)
        report["sft:" + name] = summarize(sft_replies(path))
    for spec in a.replies:
        name, path = spec.split("=", 1)
        for mode in json.load(open(path, encoding="utf-8"))["modes"]:
            report[f"model:{name}:{mode}"] = summarize(eval_replies(path, mode))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for src, langs in report.items():
        for lang, s in langs.items():
            print(f"{src:28s} {lang:8s} n={s['replies']:6d} expr={s['any_expression']:.3f} "
                  f"danyang={s['danyang_end']} emo={s['emoticon_share']:.3f} distinct={s['distinct_expressions']} "
                  f"top={[m for m, _ in s['top'][:4]]}")


if __name__ == "__main__":
    main()
