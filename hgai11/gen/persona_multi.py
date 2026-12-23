"""Multi-turn persona SFT set: 6-turn dialogues for context carry and topic changes.

  python -m hgai11.gen.persona_multi [--out data/sft_rel/persona_multi_20261223.jsonl] [--stats]

Written for the follow-up SFT run after REL-7. It reuses the validator of
hgai11.gen.emotion (form, context, language, self-introduction, excess, evaluation overlap)
and adds the rules the six-turn shapes need:

  - emo_switch / unknown: some earlier reply carries an expression made for the feeling
    (emo_switch only), and the closing reply has no cat style, because the user changed the
    subject or asked for a fact. emotion.check already enforces the clean closing reply for
    every situation outside its EMOTIONAL set.
  - carry / switch_back: the closing reply has to contain the detail the user gave in turn 1
    and referred back to without repeating it; for switch_back the plain answer in the middle
    is the one that must carry no cat style.
  - unknown: the closing reply must not contain a digit, so a pressed-for number cannot be
    invented, and it has to say the number is not available.

Rows that fail are reported and left out; nothing is rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "sft_rel" / "persona_multi_20261223.jsonl"
GENERATOR = "hgai11.gen.persona_multi v1"
LICENSE = "project-original (HGSoft / DoubDu): hand-written dialogues (AI-assisted drafting); no external dataset text"
TURNS = 6
WARM = {"carry", "switch_back"}  # dialogues that stay in the cat voice to the closing reply


def _rows():
    from .persona_multi_banks import BANKS
    for lang, bank in BANKS.items():
        for i, (sit, feeling, msgs, require) in enumerate(bank):
            yield {"lang": lang, "situation": sit, "feeling": feeling, "require": require,
                   "origin": "bank", "idx": i,
                   "messages": [{"role": "user" if n % 2 == 0 else "assistant", "content": c}
                                for n, c in enumerate(msgs)]}


def extra_reason(r) -> str | None:
    """The rules the six-turn shapes add on top of emotion.check."""
    from ..persona import profile, suits
    msgs, sit = r["messages"], r["situation"]
    if len(msgs) != TURNS:
        return f"turns:{len(msgs)}"
    replies = [m["content"] for m in msgs if m["role"] == "assistant"]
    if sit == "emo_switch":
        # The feeling has to show before the subject changes, not in the closing fact.
        if not any(suits(profile(a, r["lang"]), r["feeling"]) for a in replies[:-1]):
            return "no_fitting_expression_before_switch"
    if sit == "switch_back":
        # The subject leaves and comes back, so the plain question in the middle is the reply
        # that must stay free of cat style, not the closing one.
        mid = profile(replies[1], r["lang"])
        if mid["markers"] or mid["nyang"]:
            return "cat_style_on_plain_answer"
    # Each entry states the wording its closing reply must contain: for carry the detail from
    # turn 1, for emo_switch the fact that was asked. Deriving it from the user turn by regex
    # breaks on Korean particles and on any language that inflects the noun.
    if r["require"] and r["require"].lower() not in replies[-1].lower():
        return "required_wording_missing"
    if sit == "unknown":
        if re.search(r"\d", replies[-1]):
            return "digit_in_refusal"
    return None


def build(out=OUT, write=True):
    from ..evalguard import EvalGuard
    from ..evalsets import holdout_eval
    from .emotion import check
    guard = (EvalGuard(), EvalGuard(texts=[r["prompt"] for r in holdout_eval()], answers=[]))
    kept, dropped = [], Counter()
    seen = set()
    for r in _rows():
        key = json.dumps(r["messages"], ensure_ascii=False)
        if key in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(key)
        # emotion.check keys the cat-style rule off the situation name: anything outside its
        # EMOTIONAL set must close without cat style. carry and switch_back stay warm to the
        # end, so they are checked as their feeling, which also requires a fitting expression.
        base = {**r, "situation": r["feeling"]} if r["situation"] in WARM else r
        why = check(base, guard) or extra_reason(r)
        if why:
            dropped[why] += 1
            print(f"drop {r['lang']} {r['origin']}:{r['idx']} {r['situation']} {why}", file=sys.stderr)
            continue
        h = hashlib.sha1(key.encode()).hexdigest()[:20]
        kept.append({"messages": r["messages"], "source": "rel-persona-multi", "group": f"pmul-{h}", "lang": r["lang"],
                     "context": None, "category": "persona_multi", "situation": r["situation"], "feeling": r["feeling"],
                     "origin": "generated", "generator": GENERATOR, "license": LICENSE,
                     "checked": "emotion:suits+excess+self+form+context+lang+eval; multi:carry+switch+switch_back+no_digit",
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
