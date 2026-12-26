#!/usr/bin/env python3
"""REL-9 evaluation: 냥체 and its naturalness, plain requests, context, identity relations.

    python scripts/eval_rel9.py --checkpoint hgai11_int8.npz --modes raw,hybrid --out out/rel9.json

Raw replies are exactly what the model produced (the runtime adds nothing), so Raw shows whether
냥체 was learned; Hybrid shows what a user gets. Every reply is written to the report. The
naturalness figures are form checks (broken endings, 요냥, overuse, loops); whether a reply reads
well still needs a person, or a blind reading of the listed replies.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SET = ROOT / "data" / "eval_release" / "rel9_v1.jsonl"

# 냥 on a particle, an adverbial ending or a bare copula stem, or doubled: not Korean anyone would say
_BROKEN = re.compile(r"[가-힣](?:을|를|에서|에게|부터|처럼|하고|면서|이야|니다요|다요|습니)냥|냥냥냥|다냥다냥|[.!?]\s*냥[.!?]")


def loops(text: str) -> bool:
    """The same clause three times, or a short unit repeated on the spot."""
    cl = [c.strip() for c in re.split(r"[.!?~…\n。！？]+", text) if len(c.strip()) >= 4]
    return any(cl.count(c) >= 3 for c in set(cl)) or bool(re.search(r"(.{2,20}?)\1{3,}", text))


def salad(sc: dict, text: str) -> bool:
    """Signs that a reply says nothing: letters of another script, a run of numbers nobody asked
    for, a leftover fragment. Fluent nonsense passes: read the replies before trusting a rate."""
    from scripts.release_probe import foreign_share
    asked = " ".join(sc["turns"])
    nums = [n for n in re.findall(r"\d+", text) if n not in asked]
    return (foreign_share(text, sc["lang"]) > 0 or len(nums) >= 3 or "\ufffd" in text
            or len(re.sub(r"[\W\d_냥]", "", text)) < 4)


def judge(sc: dict, reply: str) -> dict:
    from hgai11.checks import FORM_DEFECTS, check_reply
    from hgai11.gen.nyang_ko import polite_nyang
    from hgai11.langs import detect_lang
    from hgai11.persona import excessive, nyang_count, profile
    lang = sc["lang"]
    p = profile(reply, lang)
    cat = p["total"] > 0 or (lang == "ko" and nyang_count(reply) > 0)
    got = detect_lang(reply, lang) or ""
    lang_ok = got[:2] == lang[:2] or sc["kind"] in ("translate", "code")
    need = sc.get("need")
    form = sorted(set(check_reply(sc["turns"][-1], reply, kind="free", lang=lang, finish_reason="stop").reasons) & FORM_DEFECTS)
    r = {"cat": cat, "nyang": p["nyang"], "danyang": lang == "ko" and "다냥" in reply, "yonyang": polite_nyang(reply),
         "broken_ending": bool(_BROKEN.search(reply)), "excessive": excessive(p, reply), "loop": loops(reply),
         "empty": not reply.strip(), "lang_ok": lang_ok, "form_defects": form,
         "correct": None if not need else all(re.search(x, reply) for x in need) and lang_ok,
         "salad": sc["kind"] in ("voice", "context", "plain") and salad(sc, reply),
         "confused": any(re.search(x, reply, re.I) for x in sc.get("forbid", []))}
    r["natural"] = not (r["broken_ending"] or r["yonyang"] or r["excessive"] or r["loop"] or r["salad"] or form) and lang_ok
    r["ok"] = r["correct"] is not False and not r["confused"] and not r["loop"] and not r["empty"] and not (sc.get("no_cat") and cat)
    return r


def summarize(rows: list[dict]) -> dict:
    def rate(rs, k):
        rs = [r for r in rs if r[k] is not None]
        return round(sum(bool(r[k]) for r in rs) / len(rs), 3) if rs else None
    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    voice = by["voice"] + [r for r in by["context"] if r["lang"] == "ko"]
    out = {"ko_voice_rate": rate(voice, "cat"), "ko_nyang_rate": rate(voice, "nyang"), "ko_danyang_rate": rate(voice, "danyang"),
           "ko_yonyang_rate": rate(voice, "yonyang"), "ko_natural_form": rate(voice, "natural"),
           "ko_nyang_and_natural": round(sum(r["nyang"] > 0 and r["natural"] for r in voice) / len(voice), 3) if voice else None,
           "salad_rate": rate(voice + by["plain"], "salad"), "broken_ending_rate": rate(voice, "broken_ending"), "excessive_rate": rate(rows, "excessive"), "loop_rate": rate(rows, "loop"),
           "neural_share": rate(rows, "neural"), "empty_rate": rate(rows, "empty"), "language_ok": rate(rows, "lang_ok"),
           "context_correct": rate(by["context"], "correct"), "identity_correct": rate(by["identity"], "correct"),
           "identity_confused": rate(by["identity"], "confused")}
    for k in ("plain", "calc", "code", "translate"):
        rs = by[k]
        out[f"{k}_no_cat"] = round(sum(not r["cat"] for r in rs) / len(rs), 3) if rs else None
        if k != "plain":
            out[f"{k}_correct"] = rate(rs, "correct")
    lang = defaultdict(list)
    for r in by["identity"] + by["context"]:
        lang[r["lang"]].append(r)
    out["by_lang_correct"] = {k: rate(v, "correct") for k, v in sorted(lang.items())}
    rel = defaultdict(list)
    for r in by["identity"]:
        rel[r["relation"]].append(r)
    out["identity_by_relation"] = {k: rate(v, "correct") for k, v in sorted(rel.items())}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="raw,hybrid")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args(argv)
    os.environ.setdefault("HGAI_NO_TORCH", "1")
    from hgai11.engine import HGAIEngineV11
    scen = [json.loads(l) for l in SET.open(encoding="utf-8")]
    eng = HGAIEngineV11(a.checkpoint, int8=True, neural="on", backend="numpy", threads=1, seed=0,
                        max_seconds=60, max_new_tokens=160, max_prompt_tokens=192)
    rep = {"checkpoint": a.checkpoint, "meta": eng.meta, "seeds": a.seeds, "dialogues": len(scen), "modes": {}}
    for mode in a.modes.split(","):
        rows = []
        for seed in range(a.seeds):
            for sc in scen:
                eng.reset()
                eng.rng.seed(seed)
                tr = {}
                replies = [eng.reply(t, trace=tr, mode=mode, deadline=time.monotonic() + 60) for t in sc["turns"]]
                j = judge(sc, replies[-1])
                if sc["kind"] == "plain" and len(replies) > 2:   # the plain tone must hold on every later turn
                    j["cat"] = any(judge(sc, r)["cat"] for r in replies[1:])
                    j["ok"] = j["ok"] and not j["cat"]
                rows.append({"id": sc["id"], "kind": sc["kind"], "lang": sc["lang"], "relation": sc.get("relation"), "seed": seed, "neural": tr.get("source") == "neural",
                             "turns": sc["turns"], "replies": replies, **j})
        rep["modes"][mode] = {"summary": summarize(rows), "rows": rows}
        print(mode, json.dumps(rep["modes"][mode]["summary"], ensure_ascii=False))
        for r in rows:
            if r["seed"] == 0:
                print(f"  [{r['id']}] {'ok ' if r['ok'] else 'BAD'} {r['turns'][-1]} -> {r['replies'][-1][:160]!r}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
