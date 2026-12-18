"""Reproduce input-understanding failures of a deployed checkpoint, locally.

Runs every prompt through the same engine the Pi service builds (numpy, int8,
threads 1, max_new_tokens 256, max_prompt_tokens 192, max_seconds 60, no-repeat
4-gram) in Raw, Guarded and Hybrid, each prompt in a fresh conversation, plus an
optional Raw decoding sweep (temperature / greedy / no-repeat n-gram) on the same
prompt tokens. Writes every reply verbatim with its source and finish reason.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HGAI_NO_TORCH", "1")

YEAR = re.compile(r"(?<!\d)(1[0-9]{3}|20[0-9]{2})\s*(년|年|year)?(?!\d)")
EQ = re.compile(r"\d\s*[-+*/×÷=]\s*\d|=")


def signals(prompt: str, reply: str) -> dict:
    from hgai11.langs import detect_lang
    pn = set(re.findall(r"\d+", prompt))
    rn = [n for n in re.findall(r"\d+", reply) if n not in pn]
    words = reply.split()
    rep = 0.0
    if len(words) >= 6:
        grams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
        rep = round(1 - len(set(grams)) / len(grams), 3)
    return {"chars": len(reply), "new_numbers": len(rn), "year_like": bool(YEAR.search(reply)) and not YEAR.search(prompt),
            "formula": bool(EQ.search(reply)) and not EQ.search(prompt), "repeat_3gram": rep,
            "reply_lang": detect_lang(reply)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prompts", required=True, help="jsonl with id, lang, prompt, category")
    ap.add_argument("--modes", default="raw,guarded,hybrid")
    ap.add_argument("--sweep", action="store_true", help="also Raw with greedy / T=0.3 / T=1.0 / no-repeat off")
    ap.add_argument("--samples", type=int, default=1, help="Raw samples per prompt at the serving temperature")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from hgai11.engine import HGAIEngineV11
    items = [json.loads(l) for l in Path(a.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    eng = HGAIEngineV11(a.checkpoint, int8=True, neural="on", backend="numpy", threads=1, seed=a.seed,
                        max_seconds=60, max_new_tokens=256, max_prompt_tokens=192)
    rows = []

    def ask(it, mode, temperature=0.7, tag=None, no_repeat=4):
        eng.history = []
        eng.last_lang = None
        eng.backend.no_repeat_ngram = no_repeat
        tr = {}
        t = time.monotonic()
        reply = eng.reply(it["prompt"], temperature=temperature, trace=tr, mode=mode)
        r = {"id": it["id"], "lang": it.get("lang"), "category": it.get("category"), "prompt": it["prompt"],
             "mode": mode, "setting": tag or f"T={temperature}", "reply": reply, "seconds": round(time.monotonic() - t, 2),
             "source": tr.get("source") or tr.get("route"), "finish_reason": tr.get("finish_reason"),
             "checks": tr.get("checks"), "validated": tr.get("validated")} | signals(it["prompt"], reply)
        rows.append(r)
        return r

    for it in items:
        for mode in a.modes.split(","):
            for s in range(a.samples if mode == "raw" else 1):
                ask(it, mode, tag=f"serving T=0.7 #{s}")
        if a.sweep:
            ask(it, "raw", 0.0, "greedy")
            ask(it, "raw", 0.3, "T=0.3")
            ask(it, "raw", 1.0, "T=1.0")
            ask(it, "raw", 0.7, "T=0.7 no-repeat off", no_repeat=0)
    eng.backend.no_repeat_ngram = 4
    summ = {}
    for r in rows:
        k = f"{r['mode']} | {r['setting'].split(' #')[0]}"
        s = summ.setdefault(k, {"n": 0, "new_numbers": 0, "year_like": 0, "formula": 0, "lang_mismatch": 0,
                                "long_200": 0, "repeat_gt_0.2": 0, "finish_length": 0})
        s["n"] += 1
        s["new_numbers"] += r["new_numbers"] > 0
        s["year_like"] += r["year_like"]
        s["formula"] += r["formula"]
        s["lang_mismatch"] += bool(r["lang"] and r["reply_lang"] and r["reply_lang"] != r["lang"]
                                   and not (r["lang"].startswith("zh") and str(r["reply_lang"]).startswith("zh")))
        s["long_200"] += r["chars"] > 200
        s["repeat_gt_0.2"] += r["repeat_3gram"] > 0.2
        s["finish_length"] += r["finish_reason"] == "length"
    out = {"checkpoint": str(a.checkpoint), "meta": eng.meta, "machine": os.uname().machine,
           "settings": {"max_new_tokens": 256, "max_prompt_tokens": 192, "threads": 1, "serving_temperature": 0.7,
                        "no_repeat_ngram": 4, "top_k": 40, "top_p": 0.9, "repetition_penalty": 1.1},
           "summary": summ, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
