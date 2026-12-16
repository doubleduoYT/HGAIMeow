#!/usr/bin/env python3
"""Leakage audit: does any training row contain an evaluation question or reference answer?

Checks every SFT directory given (train.jsonl and val.jsonl) and, optionally, a
sample of the pretraining corpus, against all protected evaluation texts
(evalsets.protected_texts: website regression and robustness sets, the 78-item
answer set, held-out V12 skills, the multilingual and free-chat sets, FLORES) and
the website reference answers (evalsets.protected_answers):

  exact            a user turn equal to an evaluation prompt (whitespace/case ignored)
  span             a user turn containing a protected prompt, or sharing a 24-character span
  near_duplicate   character 3-gram Jaccard >= 0.7 with an evaluation prompt
  answer           an assistant turn containing a website reference answer

The training pipelines already remove all of these; this script proves it on the
built artifact and exits non-zero if anything is found.

    python scripts/leak_audit.py --sft work/build/sft work/build/sft_control [--corpus corpus.jsonl] --out leak.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    from hgai11.evalguard import EvalGuard
    from hgai11.evalsets import protected_answers
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", nargs="*", default=[])
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--corpus-every", type=int, default=25, help="check every n-th corpus document")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    guard = EvalGuard()
    texts = guard.texts
    report = {"protected_texts": len(texts), "protected_answers": len(protected_answers()), "sft": {}, "corpus": None}
    total = 0
    for d in a.sft:
        for split in ("train", "val"):
            p = Path(d) / f"{split}.jsonl"
            if not p.exists():
                continue
            counts = {"rows": 0, "exact": 0, "span": 0, "near_duplicate": 0, "answer": 0}
            examples = []
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                counts["rows"] += 1
                hit = guard.messages_reason(r["messages"])
                if hit:
                    counts[hit] += 1
                    total += 1
                    if len(examples) < 10:
                        examples.append({"why": hit, "source": r.get("source"), "user": r["messages"][0]["content"][:120]})
            report["sft"][f"{d}/{split}"] = counts | {"examples": examples}
    if a.corpus:
        n = hits = 0
        examples = []
        with open(a.corpus, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i % a.corpus_every:
                    continue
                t = json.loads(line)["text"]
                n += 1
                if guard.idx.hits(t) or guard.ans.hits(t):
                    hits += 1
                    if len(examples) < 10:
                        examples.append(t[:160])
        report["corpus"] = {"checked_documents": n, "every": a.corpus_every, "hits": hits, "examples": examples}
        total += hits
    report["leaks"] = total
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"leaks": total, "sft": {k: {x: v[x] for x in v if x != "examples"} for k, v in report["sft"].items()},
                      "corpus": report["corpus"] and {k: v for k, v in report["corpus"].items() if k != "examples"}},
                     ensure_ascii=False))
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
