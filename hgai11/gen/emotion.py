"""Situational emotion SFT set: 4-turn cat-persona dialogues in 8 languages.

  python -m hgai11.gen.emotion [--out data/sft_rel/emotion_20261221.jsonl] [--stats]

Sources: the hand-written banks in hgai11/gen/emotion_banks.py and the 27 reviewed pilot
dialogues in research/persona/dialogues.jsonl. Every dialogue must pass `check`:
  - emotional situations: at least one assistant reply carries an expression made for the
    expected feeling (persona.suits), no reply is excessive (persona.excessive);
  - restraint / plain / switch: the last reply has no cat expression and no 냥;
  - no reply introduces HGAIM or its developer (no self-introduction in daily talk);
  - no form or context defect (checks.check_reply against the turn's history);
  - each reply is in the dialogue's language (code and bare names exempt);
  - no overlap with evaluation items (EvalGuard).
Rows that fail are reported and left out; nothing is rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "sft_rel" / "emotion_20261221.jsonl"
PILOT = ROOT / "research" / "persona" / "dialogues.jsonl"
GENERATOR = "hgai11.gen.emotion v1"
LICENSE = ("project-original (HGSoft / DoubDu): hand-written dialogues (AI-assisted drafting) and the reviewed "
           "research/persona pilot; no external dataset text")
SELF = ("HGAIM", "DoubDu", "덥듀", "HGSoft")
EMOTIONAL = {"joy", "comfort", "surprise", "curious", "sleepy", "playful"}


def _rows():
    from .emotion_banks import BANKS
    for lang, bank in BANKS.items():
        for i, (sit, feeling, u1, a1, u2, a2) in enumerate(bank):
            yield {"lang": lang, "situation": sit, "feeling": feeling, "origin": "bank", "idx": i,
                   "messages": [{"role": "user", "content": u1}, {"role": "assistant", "content": a1},
                                {"role": "user", "content": u2}, {"role": "assistant", "content": a2}]}
    if PILOT.exists():
        for line in PILOT.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            sit = r["situation"]
            yield {"lang": r["lang"], "situation": sit, "feeling": sit if sit in EMOTIONAL else None,
                   "origin": "pilot", "idx": r["group"], "messages": r["messages"]}


def check(r, guard) -> str | None:
    from ..checks import CONTEXT_DEFECTS, FORM_DEFECTS, check_reply, context_reasons
    from ..persona import excessive, profile, suits
    from ..langs import detect_lang
    msgs, lang, sit = r["messages"], r["lang"], r["situation"]
    if [m["role"] for m in msgs] != ["user", "assistant"] * (len(msgs) // 2):
        return "roles"
    replies = [(msgs[i - 1]["content"], m["content"], [(msgs[j]["content"], msgs[j + 1]["content"]) for j in range(0, i - 1, 2)])
               for i, m in enumerate(msgs) if m["role"] == "assistant"]
    profs = [profile(a, lang) for _, a, _ in replies]
    for n, ((q, a, hist), p) in enumerate(zip(replies, profs)):
        # restraint: the user asks for the same thing again without the cat voice, so the last
        # reply may repeat earlier content (copied_history) and may be a bare name or code
        requested_repeat = sit == "restraint" and n == len(replies) - 1
        # translate: every reply is the requested translation, so it is in the target language
        requested_repeat = requested_repeat or sit == "translate"
        if any(s.lower() in a.lower() for s in SELF):
            return "self_introduction"
        if excessive(p, a):
            return "excessive"
        is_code = a.lstrip().startswith("```")
        res = check_reply(q, a, kind="free", lang=lang)
        bad = set(res.reasons) & (FORM_DEFECTS | CONTEXT_DEFECTS)
        bad |= set(context_reasons(q, a, hist, saw_history=bool(hist))) & CONTEXT_DEFECTS if hist else set()
        if requested_repeat:
            bad -= {"copied_history", "language_mismatch"}
        if bad and not is_code:
            return "defect:" + ",".join(sorted(bad))
        letters = sum(ch.isalpha() for ch in a)
        if not is_code and not requested_repeat and letters >= 8:
            d = detect_lang(a, lang) or ""
            if not (d == lang or (d[:2] == lang[:2]) or (lang.startswith("zh") and d.startswith("zh"))):
                return f"language:{d}"
    if sit in EMOTIONAL:
        if not any(suits(p, r["feeling"]) for p in profs):
            return "no_fitting_expression"
    else:
        last = profs[-1]
        if last["markers"] or last["nyang"]:
            return "cat_style_where_not_wanted"
    for g in guard:
        why = g.messages_reason(msgs)
        if why:
            return "eval_overlap:" + why
    return None


def build(out=OUT, write=True):
    from ..evalguard import EvalGuard
    from ..evalsets import holdout_eval
    guard = (EvalGuard(), EvalGuard(texts=[r["prompt"] for r in holdout_eval()], answers=[]))
    kept, dropped = [], Counter()
    seen = set()
    for r in _rows():
        key = json.dumps(r["messages"], ensure_ascii=False)
        if key in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(key)
        why = check(r, guard)
        if why:
            dropped[why] += 1
            print(f"drop {r['lang']} {r['origin']}:{r['idx']} {why}", file=sys.stderr)
            continue
        h = hashlib.sha1(key.encode()).hexdigest()[:20]
        kept.append({"messages": r["messages"], "source": "rel-emotion", "group": f"emo-{h}", "lang": r["lang"],
                     "context": None, "category": "emotion", "situation": r["situation"], "feeling": r["feeling"],
                     "origin": "generated", "generator": GENERATOR, "license": LICENSE,
                     "checked": "emotion:suits+excess+self+form+context+lang+eval",
                     "review": "AI-reviewed (not native-speaker approved)", "from": r["origin"]})
    stats = {"rows": len(kept), "by_lang": dict(Counter(r["lang"] for r in kept)),
             "by_situation": dict(Counter(r["situation"] for r in kept)), "dropped": dict(dropped)}
    if write:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
        Path(out).write_text(data, encoding="utf-8")
        stats["sha256"] = hashlib.sha256(data.encode()).hexdigest()
    return kept, stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--stats", action="store_true", help="validate only, write nothing")
    a = ap.parse_args(argv)
    _, stats = build(a.out, write=not a.stats)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
