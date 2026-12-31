"""REL-14 SFT data: data/sft_v12/rel14_20261231.jsonl.

    python -m hgai11.gen.rel14 --write

What REL-13 showed (reports/release/rel13/RESULTS.md, core_failures on Korean) and what this set does about it:

- Context: with ten fixed values per kind, no model recalled a value asked in new words; the reply template
  was learned without the value. `context3` draws a new value for nearly every dialogue (generated names,
  numbers, generated places, things), sometimes two facts of the same kind to tell apart (two pets), with
  0-3 turns in between and a plain tone in a fifth of them.
- Korean keyboard mash: REL13T answered jamo-only input ("ㅡㅈㅣㅣㄱㅊ") with canned chat replies learned
  elsewhere ("좋아! 더 이야기하고 싶은 게 있으면 말해 줘."). `clarify_ko` covers jamo runs, jamo with a syllable,
  and punctuation alone, with ten clarifying replies.
- Korean identity and tone: identity replay ("누가 널 개발했어?" answered "모른다냥" by REL13T), plain and
  formal tone that holds for several turns, and Korean everyday dialogues in the cat voice, more in Korean.
- What REL-13 improved is kept as replay: short named functions, reading programs, Japanese clarification,
  language switches, projects, stories and abilities.

The reply quality filters (Korean broken endings, 요냥, too much character; one reply at most N times across
the whole mix) are merge options (scripts/merge_extra_sft.py --ko-quality --reply-cap), applied to every set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from ..rel10 import Reject, reason, voice_stats
from ..rel11 import D
from ..rel13 import Gen13
from . import bank as B

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "sft_v12" / "rel14_20261231.jsonl"
EVAL = ROOT / "data" / "eval_release" / "rel14_v1.jsonl"
GENERATOR = "hgai11.gen.rel14 v1"
LICENSE = ("project-original (HGSoft / DoubDu): composed by rule-based code from hand-written banks in this "
           "repository (hgai11/gen/rel10..rel14); no external dataset text; AI-assisted source authoring")
REPLY_CAP = 8
PLAN = {"context3": 200, "clarify": 30, "clarify_ko": 0, "who": 15, "plain_chat": 30, "formal_chat": 20, "formal2": 25,
        "ko_cat": 0, "code_fn": 40, "code_read": 25, "arith_fact": 20, "lang": 25, "projects": 15, "story": 25, "ability": 20}
LANG_WEIGHT = {"ko": {"context3": 1.3, "who": 4.0, "plain_chat": 2.5, "formal_chat": 2.5, "formal2": 1.6},
               "ja": {"clarify": 1.5, "context3": 1.2}}
KO_ONLY = {"clarify_ko": 160, "ko_cat": 320}
SOURCE = {"context3": "rel14-context", "clarify": "rel14-input", "clarify_ko": "rel14-input", "who": "rel14-identity",
          "plain_chat": "rel14-tone", "formal_chat": "rel14-tone", "formal2": "rel14-tone", "ko_cat": "rel14-tone",
          "code_fn": "rel14-code", "code_read": "rel14-code", "arith_fact": "rel14-arith",
          "lang": "rel14-keep", "projects": "rel14-keep", "story": "rel14-keep", "ability": "rel14-keep"}
NO_REASON = ("arith_fact", "code_fn", "code_read")


def eval_values() -> set[str]:
    """Values the REL-14 evaluation asks for: never in training."""
    if not EVAL.exists():
        return set()
    out = set()
    for line in EVAL.open(encoding="utf-8"):
        it = json.loads(line)
        out.update(it.get("values", []))
    return out


class Gen14(Gen13):
    def make(self, kind, lang):
        if kind == "context3":
            return self.context3(lang)
        if kind == "clarify_ko":
            return self.clarify_ko()
        return Gen13.make(self, kind, lang)

    def context3(self, lang):
        rng, d = self.rng, D(self, lang)
        plain = rng.random() < 0.2
        tone = "none" if plain else "cat"
        if plain:
            self.plain_on(d, lang)
        species = B.SPECIES[lang].split(";")
        facts = []
        if rng.random() < 0.25:      # two pets: the question names one of them
            s1, s2 = rng.sample(species, 2)
            for s in (s1, s2):
                facts.append(("pet", s, B.name(lang, rng)))
        else:
            for k in rng.sample(sorted(B.KINDS), 2 if rng.random() < 0.35 else 1):
                facts.append((k, rng.choice(species), B.VALUE[k](lang, rng)))
        if len({f[2] for f in facts}) < len(facts):
            raise Reject("same_value")
        for k, s, x in facts:
            st = rng.choice(B.KINDS[k]["S"])[lang]
            ack = rng.choice(B.ACK[lang].split(";"))
            d.add(B.fmt(st, lang, s=s, x=x), B.fmt(ack, lang, x=x), tone, "curious")
        for _ in range(rng.choice((0, 1, 1, 2, 3))):     # turns in between
            f, sc = self.scene(lang)
            if sc[0] in (m["content"] for m in d.msgs):
                raise Reject("same_scene")
            d.add(sc[0], rng.choice(sc[1:3]), tone, f)
        k, s, x = rng.choice(facts)
        q = rng.choice(B.KINDS[k]["Q"])[lang]
        a = rng.choice(B.KINDS[k]["A"])[lang]
        return d.add(B.fmt(q, lang, s=s), B.fmt(a, lang, x=x), tone, "content")

    def clarify_ko(self):
        rng, d = self.rng, D(self, "ko")
        if rng.random() < 0.4:
            f, sc = self.scene("ko")
            d.add(sc[0], rng.choice(sc[1:3]), "cat", f)
        if rng.random() < 0.25:
            d.add(rng.choice(B.PUNCT), rng.choice(B.KO_CLARIFY_PUNCT), rng.choice(("none", "light")), "curious")
        else:
            d.add(B.jamo_mash(rng), rng.choice(B.KO_CLARIFY), rng.choice(("none", "light")), "curious")
        return d


def build(seed: int = 20261231, scale: float = 1.0, langs=B.L) -> tuple[list, dict]:
    from ...evalguard import EvalGuard
    from ...langs import SYSTEM_ML
    guard = EvalGuard()
    held = eval_values()
    g = Gen14(seed)
    g.rng = g.voice.rng = random.Random(seed)
    rows, seen, dropped, replies = [], set(), Counter(), Counter()
    for old in ("rel10_20261227.jsonl", "rel11_20261228.jsonl", "rel12_20261229.jsonl", "rel13_20261230.jsonl"):
        p = ROOT / "data" / "sft_v12" / old
        if p.exists():
            seen.update(json.dumps(json.loads(line)["messages"], ensure_ascii=False) for line in p.open(encoding="utf-8"))
    # tone-change acknowledgements come from a small bank by design ("응, 담백하게 말할게."): not capped
    acks = {x[lg] for k in ("plain_ack", "formal_ack", "cat_ack") for x in g.b["phrases"].get(k, []) for lg in x}
    for lang in langs:
        plan = dict(PLAN)
        if lang == "ko":
            plan.update(KO_ONLY)
        for kind, n in plan.items():
            w = LANG_WEIGHT.get(lang, {})
            want, got, tries = int(round(n * scale * w.get(kind, 1.0))), 0, 0
            while got < want and tries < want * 20:
                tries += 1
                try:
                    d = g.make(kind, lang)
                except Reject as e:
                    dropped[f"{kind}:{e}"] += 1
                    continue
                key = json.dumps(d.msgs, ensure_ascii=False)
                if key in seen:
                    dropped["duplicate"] += 1
                    continue
                if held and any(v in m["content"] for m in d.msgs for v in held):
                    dropped["eval_value"] += 1
                    continue
                answers = [m["content"] for m in d.msgs if m["role"] == "assistant" and m["content"] not in acks]
                if any(replies[a] >= REPLY_CAP for a in answers):
                    dropped["reply_cap"] += 1
                    continue
                tones = d.tones
                d.tones = [("none" if t == "keep" else t, lg) for t, lg in tones]
                if kind in NO_REASON:
                    r = guard.messages_reason(d.msgs)
                    why = "eval:" + r if r else None
                else:
                    why = reason(d, guard)
                if why:
                    dropped[f"{kind}:{why}"] += 1
                    continue
                seen.add(key)
                replies.update(answers)
                got += 1
                r = {"messages": d.msgs, "source": SOURCE[kind], "group": "r14-" + hashlib.sha1(key.encode()).hexdigest()[:20],
                     "lang": lang, "context": None, "category": "arithmetic" if kind.startswith("arith") else "rel14_" + kind,
                     "situation": kind, "tones": [t for t, _ in tones], "origin": "generated", "generator": GENERATOR,
                     "license": LICENSE,
                     "checked": {"arith_fact": "arith", "code_fn": "code_exec", "code_read": "code_run"}.get(
                         kind, "rel14:tone+form+language+identity+eval"),
                     "system": SYSTEM_ML[lang]}
                if d.reply_lang and d.reply_lang != lang:
                    r["reply_lang"] = d.reply_lang
                rows.append(r)
            if got < want:
                dropped[f"short:{lang}:{kind}"] = want - got
    n_ans = sum(replies.values())
    top = replies.most_common(6)
    return rows, {"rows": len(rows), "by_kind": dict(Counter(r["situation"] for r in rows)),
                  "by_source": dict(Counter(r["source"] for r in rows)), "by_lang": dict(Counter(r["lang"] for r in rows)),
                  "turn_tones": dict(Counter(t for r in rows for t in r["tones"])), "replies": n_ans,
                  "unique_replies": round(len(replies) / max(1, n_ans), 3),
                  "top6_reply_share": round(sum(c for _, c in top) / max(1, n_ans), 4), "reply_cap": REPLY_CAP,
                  "held_eval_values": len(held), "dropped": dict(dropped.most_common()), **voice_stats(rows)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--langs", default=",".join(B.L))
    a = ap.parse_args(argv)
    rows, st = build(scale=a.scale, langs=a.langs.split(","))
    if a.write:
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        p = Path(a.out or OUT)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(data, encoding="utf-8")
        st["sha256"] = hashlib.sha256(data.encode()).hexdigest()
        p.with_suffix(".stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
