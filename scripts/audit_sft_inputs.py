"""Audit an SFT set for the input-understanding failures seen on the website.

Questions it answers with counts (not guesses):
  * How many rows have short / unintelligible / emotional / single-symbol user turns,
    and what do their target replies look like?
  * What share of all target replies carry numbers, formulas, code or numbered
    lists, by source and category? (Candidate cause of "math for everything".)
  * Which reply openings dominate (template collapse)?
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NUM = re.compile(r"\d")
FORMULA = re.compile(r"\d\s*[-+*/×÷]\s*\d|\d\s*=\s*\d|=\s*\d")
CODE = re.compile(r"```|\bdef \w+\(|\breturn\b|\bprint\(|#include|public static|console\.log|SELECT ", re.I)
LIST = re.compile(r"(^|\n)\s*\d+[.)]\s")
YEAR = re.compile(r"(?<!\d)(1[5-9]\d\d|20\d\d)(?!\d)")
JAMO = re.compile(r"^[\u3131-\u318e\s]+$")
PUNCT = re.compile(r"^[\W_]+$")
EMO = re.compile(r"ㅠ|ㅜ|ㅋㅋ|ㅎㅎ|😢|😭|T_T|TT|:\(|:\)|흑흑|슬퍼|힘들|우울|つらい|難過|难过|грустно|triste", re.I)
GREET = re.compile(r"^(안녕|하이|hi|hello|hey|helo|good (morning|evening)|こんにちは|おはよう|你好|您好|привет|здравствуй|hola|buenos|olá|oi|bom dia)\b", re.I)


def user_kind(u: str) -> str:
    s = u.strip()
    if PUNCT.match(s):
        return "punctuation"
    if JAMO.match(s):
        return "jamo_only"
    if len(s) == 1:
        return "single_char"
    if GREET.match(s):
        return "greeting"
    if EMO.search(s) and len(s) <= 20:
        return "emotion_short"
    if len(s) <= 6 or len(s.split()) == 1 and len(s) <= 12:
        return "short_other"
    return "normal"


def reply_flags(u: str, a: str) -> dict:
    un = set(re.findall(r"\d+", u))
    return {"new_number": any(n not in un for n in re.findall(r"\d+", a)), "formula": bool(FORMULA.search(a)),
            "code": bool(CODE.search(a)), "numbered_list": bool(LIST.search(a)),
            "year": bool(YEAR.search(a)) and not YEAR.search(u)}


def opening(a: str) -> str:
    w = re.sub(r"\s+", " ", a.strip()).split(" ")[:3]
    return re.sub(r"\d+", "N", " ".join(w))[:40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sft", nargs="+", help="train.jsonl files")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = {}
    for path in a.sft:
        kinds = collections.Counter()
        kind_examples = collections.defaultdict(list)
        flags_all = collections.Counter()
        by_cat = collections.defaultdict(collections.Counter)
        openings = collections.Counter()
        n = 0
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            msgs = r["messages"]
            u = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
            ans = msgs[-1]["content"] if msgs[-1]["role"] == "assistant" else ""
            n += 1
            k = user_kind(u)
            kinds[k] += 1
            if k != "normal" and len(kind_examples[k]) < 8:
                kind_examples[k].append({"user": u[:60], "assistant": ans[:100], "source": r.get("source")})
            f = reply_flags(u, ans)
            cat = f"{r.get('source')}/{r.get('category')}"
            by_cat[cat]["rows"] += 1
            for key, v in f.items():
                if v:
                    flags_all[key] += 1
                    by_cat[cat][key] += 1
            openings[opening(ans)] += 1
        top_cats = sorted(by_cat.items(), key=lambda kv: -kv[1]["rows"])[:40]
        rep[path] = {
            "rows": n,
            "user_kinds": dict(kinds),
            "user_kind_examples": kind_examples,
            "reply_flag_share": {k: round(v / n, 4) for k, v in flags_all.items()},
            "by_source_category": {c: {"rows": v["rows"], **{k: round(v[k] / v["rows"], 3) for k in
                                                               ("new_number", "formula", "code", "numbered_list", "year")}}
                                   for c, v in top_cats},
            "top_openings": [[o, c, round(c / n, 4)] for o, c in openings.most_common(30)],
        }
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    for p, r in rep.items():
        print(p, r["rows"], r["user_kinds"], r["reply_flag_share"])
        print(" top openings:", r["top_openings"][:12])


if __name__ == "__main__":
    main()
