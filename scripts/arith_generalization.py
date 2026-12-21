#!/usr/bin/env python3
"""Does the model compute, or recall? Raw arithmetic with source-overlap controls (REL-7).

    python scripts/arith_generalization.py --build            # data/eval_arith/arith_gen_v1.jsonl
    python scripts/arith_generalization.py --checkpoint X.npz --out gen.json [--label L]

Buckets (all Raw Neural, seeded, the UTF-8 constraint on as in every REL evaluation):

- **seen**: 96 prompts copied verbatim from data/sft_rel/arith_steps_20261221.jsonl, the training
  set. The memorisation ceiling.
- **unseen_same_range**: operand pairs in the training range absent from arith_steps with any
  operator. + and −: at least one operand 100–999; ×: a multiplier of 13–29 or a multiplicand of
  100–999 with one digit. Use source_screened to exclude pairs shared with other REL-7 SFT sources. 8 languages, short and sentence templates.
- **longer**: + and − with a 4-digit operand (1000–9999). The training data stops at 999, so
  this needs the column method carried one place further.
- **new_phrasing**: unseen same-range pairs in phrasings no training row uses
  ("345랑 678 합치면?", "Could you work out 345 + 678?").

What is measured per bucket:
- **final**: the last number of the reply is the result. The working may be anything; the scorer
  reads only the final number, like the held-out inputs.
- **steps_ok_when_working**: among the replies that show working, the share where every
  "a op b = c" and chain stated is right (arith.arithmetic_reasons).
- **shows_working**: the reply states at least two calculations.
- **copied**: the reply's working is identical to the working of a training row for a
  different calculation, i.e. recalled rather than computed.
- **process_ok**: the working computes the asked operands (hgai11/arith_process.py: column by
  column, long multiplication, a chain from one operand, the inverse product for ÷, or a direct
  one-digit fact) and any restated "a op b = c" gives the answer. True but unrelated equations
  do not count. **final_and_process**: the final number is right *and* process_ok, i.e. a right
  answer reached by a right computation.

Memorisation shows up as seen >> unseen_same_range; computing as unseen ≈ seen. Longer tests
whether the method extends past the trained length.

The items are generated once and committed. `data/eval_arith` is outside the release-probe glob,
so adding it does not change any SFT set already in use. Use --protect-arith for new merges.
The frozen source audit covers REL-7 SFT inputs, not the entire pretraining corpus.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRAIN = ROOT / "data" / "sft_rel" / "arith_steps_20261221.jsonl"
ITEMS = ROOT / "data" / "eval_arith" / "arith_gen_v1.jsonl"
LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")
NEW_PHRASING = {
    "ko": ["{a}랑 {b} 합치면?", "{a}에서 {b} 빼면 몇이야?", "{a}의 {b}배는 얼마야?"],
    "en": ["Could you work out {a} + {b}?", "Take {b} away from {a}. What's left?", "What do you get when you multiply {a} by {b}?"],
    "ja": ["{a}と{b}を合わせるといくつ？", "{a}から{b}を取るといくつ残る？", "{a}の{b}倍はいくつ？"],
    "zh-Hans": ["{a}和{b}合起来是多少？", "{a}拿走{b}还剩多少？", "{a}的{b}倍是多少？"],
    "zh-Hant": ["{a}和{b}合起來是多少？", "{a}拿走{b}還剩多少？", "{a}的{b}倍是多少？"],
    "ru": ["Сложи {a} и {b}, пожалуйста.", "Отними {b} от {a}.", "Чему равно произведение {a} и {b}?"],
    "es": ["¿Me sumas {a} y {b}?", "Quita {b} de {a}, ¿cuánto queda?", "¿{a} multiplicado por {b}?"],
    "pt": ["Junta {a} com {b}, quanto dá?", "Tira {b} de {a}, quanto sobra?", "{a} multiplicado por {b} dá quanto?"],
}
NEW_OP = ["+", "-", "×"]


def training_rows():
    return [json.loads(l) for l in TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()]


def pair_of(q: str):
    from hgai11.answerscore import numbers
    ns = [abs(int(x)) for x in numbers(q) if float(x).is_integer()]
    return frozenset(ns[:2]) if len(ns) >= 2 else None


def build(seed: int = 20261221):
    from hgai11.gen import arith_steps as A
    from hgai11.gen.inputs_banks import ARITH_TPL
    rng = random.Random(seed)
    rows = training_rows()
    seen_pairs = {pair_of(r["messages"][0]["content"]) for r in rows}
    seen_pairs |= A.eval_triples()            # never an evaluation calculation either
    items = []

    def unseen(op):
        while True:
            if op in "+-":
                a, b = rng.randint(100, 999), rng.randint(2, 999)
            else:
                a, b = (rng.randint(10, 99), rng.randint(13, 29)) if rng.random() < 0.6 else (rng.randint(100, 999), rng.randint(2, 9))
            if rng.random() < 0.5:
                a, b = b, a
            if frozenset((a, b)) not in seen_pairs:
                seen_pairs.add(frozenset((a, b)))   # each pair once in this set
                return a, b

    def add(bucket, lang, q, op, a, b):
        r = {"+": a + b, "-": a - b, "×": a * b}[op]
        items.append({"id": f"ag-{bucket}-{len(items)}", "bucket": bucket, "lang": lang, "prompt": q, "op": op,
                      "a": a, "b": b, "answer": r})

    for r in rng.sample([r for r in rows if r["op"] in "+-×"], 96):
        q = r["messages"][0]["content"]
        add("seen", r["lang"], q, r["op"], 0, 0)
        items[-1]["answer"] = r["answer_number"]
    for lang in LANGS:
        for i in range(24):
            op = NEW_OP[i % 3]
            a, b = unseen(op)
            sym = {"+": "+", "-": "-", "×": rng.choice(("×", "*"))}[op]
            q = rng.choice(ARITH_TPL[lang]).format(a=a, b=b, op=sym)
            add("unseen_same_range", lang, q, op, a, b)
        for i in range(6):
            op = "+-"[i % 2]
            a, b = rng.randint(1000, 9999), rng.randint(10, 999)
            q = rng.choice(ARITH_TPL[lang]).format(a=a, b=b, op=op)
            add("longer", lang, q, op, a, b)
        for i in range(6):
            op = NEW_OP[i % 3]
            a, b = unseen(op)
            q = NEW_PHRASING[lang][i % 3].format(a=a, b=b)
            add("new_phrasing", lang, q, op, a, b)
    # nothing here may be a training prompt (seen excepted) or a training pair
    train_q = {r["messages"][0]["content"] for r in rows}
    for it in items:
        if it["bucket"] != "seen":
            assert it["prompt"] not in train_q, it
    return items


def working_key(text: str) -> str:
    return " ".join(re.findall(r"\d+\s*[+\-×*]\s*\d+(?:\s*[+\-×*]\s*\d+)*\s*=\s*-?\d+", text))


def operands(it):
    """(a, b) of an item; the "seen" items copy a training prompt and record 0, 0."""
    if it.get("a") or it.get("b"):
        return [(it["a"], it["b"])]
    ns = [int(x) for x in re.findall(r"\d+", it["prompt"])][:2]
    return [tuple(ns), tuple(reversed(ns))] if len(ns) == 2 else []


def process_of(it, rep):
    from hgai11.arith_process import process
    best = None
    for a, b in operands(it):
        p = process(a, b, it["op"], int(it["answer"]), rep)
        if p["ok"]:
            return p
        best = best or p
    return best or {"method": None, "ok": False, "summary_ok": None, "n_steps": 0}


def score(items, replies, train_work):
    from hgai11.answerscore import numbers
    from hgai11.arith import arithmetic_reasons
    out = defaultdict(lambda: Counter())
    rows = []
    from hgai11.arith_holdout import slices
    sources = json.loads(ITEMS.with_name("rel7_sources.json").read_text(encoding="utf-8"))
    exposed = {i for src in sources.values() for i in src["excluded"]}
    for it, rep in zip(items, replies, strict=True):
        ns = numbers(rep)
        final = bool(ns) and ns[-1] == float(it["answer"])
        steps = len(re.findall(r"=", rep))
        wk = working_key(rep)
        copied = bool(wk) and wk in train_work and train_work[wk] != it["answer"]
        r = {"id": it["id"], "bucket": it["bucket"], "lang": it["lang"], "op": it["op"], "prompt": it["prompt"],
             "answer": it["answer"], "reply": rep, "final": final, "steps_ok": not arithmetic_reasons(rep),
             "shows_working": steps >= 2, "copied": copied}
        pr = process_of(it, rep)
        r |= {"process_ok": pr["ok"], "method": pr["method"], "final_and_process": final and pr["ok"]}
        rows.append(r)
        keys = [it["bucket"], f"{it['bucket']}:{it['op']}", f"{it['bucket']}:{it['lang']}"]
        if it["bucket"] != "seen" and "a" in it and "b" in it:
            r["source_overlap"] = it["id"] in exposed
            if not r["source_overlap"]:
                keys.append("source_screened")
                keys.extend("source_screened:" + tag for tag in slices(it))
        for key in keys:
            c = out[key]
            c["n"] += 1
            for f in ("final", "shows_working", "copied", "process_ok", "final_and_process"):
                c[f] += r[f]
            if r["shows_working"]:   # steps can only be right or wrong when there are steps
                c["steps_ok"] += r["steps_ok"]
    summary = {k: {"n": c["n"], **{f: round(c[f] / c["n"], 3)
                                    for f in ("final", "final_and_process", "process_ok", "shows_working", "copied")},
                   "steps_ok_when_working": round(c["steps_ok"] / c["shows_working"], 3) if c["shows_working"] else None}
               for k, c in sorted(out.items())}
    return summary, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--checkpoint")
    ap.add_argument("--out")
    ap.add_argument("--label", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.build:
        items = build()
        ITEMS.parent.mkdir(parents=True, exist_ok=True)
        ITEMS.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
        print(Counter(i["bucket"] for i in items))
        return
    os.environ.setdefault("HGAI_NO_TORCH", "1")
    os.environ["HGAI_UTF8_CONSTRAINT"] = "1"
    from hgai11.engine import HGAIEngineV11
    items = [json.loads(l) for l in ITEMS.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_work = {}
    for r in training_rows():
        k = working_key(r["messages"][1]["content"])
        if k:
            train_work.setdefault(k, r["answer_number"])
    eng = HGAIEngineV11(a.checkpoint, int8=True, neural="on", backend="numpy", threads=1, seed=a.seed,
                        max_seconds=60, max_new_tokens=160, max_prompt_tokens=192)
    replies = []
    for it in items:
        eng.reset()
        eng.rng.seed(a.seed)
        replies.append(eng.reply(it["prompt"], trace={}, mode="raw"))
    summary, rows = score(items, replies, train_work)
    rep = {"label": a.label, "checkpoint": a.checkpoint, "meta": eng.meta, "summary": summary, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for k in ("seen", "unseen_same_range", "longer", "new_phrasing", "source_screened",
              "source_screened:carry", "source_screened:borrow", "source_screened:negative", "source_screened:multi_digit"):
        if k in summary:
            print(k, summary[k])
    for k in sorted(summary):
        if ":" in k and k.split(":")[1] in "+-×":
            print(" ", k, summary[k])


if __name__ == "__main__":
    main()
