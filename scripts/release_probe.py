#!/usr/bin/env python3
"""Diagnostic probe for the problems seen in real use (context fixation, hallucination,
short inputs, language mixing, U+FFFD, personality, exact-output requests).

Each scenario of data/eval_release/probe_v1.jsonl is a fresh conversation; its turns are
sent in order through the same engine session, in Raw, Guarded and Hybrid. Every reply is
kept exactly as generated. Per reply it records measurable defects only:

  fffd            U+FFFD characters in the reply
  lang_ok         reply language matches the question (hgai11.langs.detect_lang)
  foreign_script  share of letters in a script the question's language does not use
  self_intro      reply introduces HGAIM/HGSoft/DoubDu although the turn is not an identity question
  new_numbers     digit groups (incl. years) in the reply that appear nowhere in the conversation
  code_like       code markers in a reply to a non-code turn
  same_as_prev    reply identical to the previous reply of the conversation
  cat_markers     cat expressions found (hgai11.persona lexicon), and whether a cat word was
                  inserted into an exact-output request

This is a diagnostic, not a quality score: it does not say whether an answer is right.

    python scripts/release_probe.py --checkpoint hgai11_int8.npz --out reports/release/probe_100k_c.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROBE = ROOT / "data" / "eval_release" / "probe_v1.jsonl"
ID_RE = re.compile(r"HGAIM|HGAI|HGSoft|덥듀|DoubDu|Doubleduo|고양이\s*AI|cat AI", re.I)
CODE_RE = re.compile(r"```|\bdef |\bprint\(|\bimport |\bfunction\b|</?\w+>|\{\s*\"", re.M)
# cat emoticons (":3", "«:3»", ";w;", "-w-", "TwT") are not numbers or code
EMOTE_RE = re.compile(r"[:;]3|[;:\-TQ]w[;:\-TQ]|[OU]w[OU]", re.I)
NUM_RE = re.compile(r"\d+")
SCRIPTS = {"ko": "hangul", "ja": "kana_han", "zh-Hans": "han", "zh-Hant": "han", "ru": "cyrillic",
           "en": "latin", "es": "latin", "pt": "latin"}


def script_of(ch: str) -> str | None:
    o = ord(ch)
    if 0xAC00 <= o <= 0xD7A3 or 0x3131 <= o <= 0x318E:
        return "hangul"
    if 0x3040 <= o <= 0x30FF:
        return "kana"
    if 0x4E00 <= o <= 0x9FFF:
        return "han"
    if 0x0400 <= o <= 0x04FF:
        return "cyrillic"
    if ch.isalpha() and o < 0x250:
        return "latin"
    return None


def foreign_share(text: str, lang: str) -> float:
    ok = {"hangul": {"hangul"}, "kana_han": {"kana", "han"}, "han": {"han"}, "cyrillic": {"cyrillic"},
          "latin": {"latin"}}[SCRIPTS[lang]]
    if lang == "ko":
        ok = ok | {"han"}  # hanja is rare but legitimate
    letters = [s for s in (script_of(c) for c in text) if s]
    # Latin inside non-Latin replies is allowed for short technical tokens (HGAIM, API, Python)
    bad = [s for s in letters if s not in ok and not (s == "latin" and SCRIPTS[lang] != "latin")]
    return round(len(bad) / len(letters), 3) if letters else 0.0


def analyse(sc: dict, turn: str, reply: str, prev: str | None, convo_text: str) -> dict:
    from hgai11.langs import detect_lang
    from hgai11.persona import find_markers
    lang = sc["lang"]
    got = detect_lang(reply, default=None) if reply.strip() else None
    same_lang = got == lang or (lang.startswith("zh") and (got or "").startswith("zh"))
    # identity words are expected when the turn itself asks about HGSoft or one of its projects
    identity_turn = sc["kind"] == "identity" or bool(
        re.search(r"누구|who are you|made you|만들었|HGSoft|HGAI|UniBlocks|ArenaSaw", turn, re.I))
    plain = EMOTE_RE.sub(" ", reply)
    nums = [n for n in NUM_RE.findall(plain) if n not in convo_text]
    markers = [m[0] for m in find_markers(reply, lang)]
    code_turn = bool(re.search(r"코드|code|파이썬|python|JSON|리스트|튜플", turn, re.I))
    return {
        "fffd": reply.count("\ufffd"),
        "empty": not reply.strip(),
        "lang": got, "lang_ok": same_lang, "foreign_script": foreign_share(reply, lang),
        "self_intro": bool(ID_RE.search(reply)) and not identity_turn,
        "new_numbers": nums,
        "code_like": bool(CODE_RE.search(plain)) and not code_turn,
        "same_as_prev": prev is not None and reply.strip() == prev.strip(),
        "cat_markers": markers,
        "cat_in_exact": bool(sc.get("expect_no_cat")) and bool(markers),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="raw,guarded,hybrid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe", default=str(PROBE))
    ap.add_argument("--utf8", choices=("on", "off"), default="on",
                    help="UTF-8 byte constraint in the sampler (off = the runtime before 2026-12-20)")
    a = ap.parse_args(argv)
    os.environ.setdefault("HGAI_NO_TORCH", "1")
    os.environ["HGAI_UTF8_CONSTRAINT"] = "1" if a.utf8 == "on" else "0"
    from hgai11.engine import HGAIEngineV11
    scen = [json.loads(l) for l in open(a.probe, encoding="utf-8") if l.strip()]
    eng = HGAIEngineV11(a.checkpoint, int8=True, neural="on", backend="numpy", threads=1, seed=a.seed,
                        max_seconds=60, max_new_tokens=160, max_prompt_tokens=192)
    report = {"checkpoint": a.checkpoint, "meta": eng.meta, "probe": Path(a.probe).name, "utf8_constraint": a.utf8,
              "modes": {}}
    for mode in a.modes.split(","):
        rows = []
        for sc in scen:
            eng.reset()
            eng.rng.seed(a.seed)
            prev, convo = None, ""
            for i, t in enumerate(sc["turns"]):
                tr = {}
                t0 = time.monotonic()
                r = eng.reply(t, trace=tr, mode=mode, deadline=time.monotonic() + 60)
                convo += " " + t
                row = {"id": sc["id"], "kind": sc["kind"], "turn": i, "prompt": t, "reply": r,
                       "source": tr.get("source"), "seconds": round(time.monotonic() - t0, 2)}
                row |= analyse(sc, t, r, prev, convo)
                rows.append(row)
                prev, convo = r, convo + " " + r
        agg = defaultdict(Counter)
        for r in rows:
            for k in ("all", r["kind"]):
                c = agg[k]
                c["n"] += 1
                c["fffd"] += r["fffd"] > 0
                c["empty"] += r["empty"]
                c["lang_bad"] += not r["lang_ok"]
                c["foreign"] += r["foreign_script"] > 0.05
                c["self_intro"] += r["self_intro"]
                c["new_numbers"] += bool(r["new_numbers"])
                c["code_like"] += r["code_like"]
                c["same_as_prev"] += r["same_as_prev"]
                c["cat"] += bool(r["cat_markers"])
                c["cat_in_exact"] += r["cat_in_exact"]
        report["modes"][mode] = {"summary": {k: dict(v) for k, v in agg.items()}, "rows": rows}
        print(mode, json.dumps(dict(agg["all"])), file=sys.stderr)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
