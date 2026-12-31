"""REL-15 SFT data: data/sft_v12/rel15_20260101.jsonl.

    python -m hgai11.gen.rel15 --write

What REL-14 showed (reports/release/rel14/RESULTS.md) and the data-path audit (scripts/audit_copy_pipeline.py,
reports/release/rel15/README.md):

- The Pi serves with --max-prompt-tokens 192 and the system prompt takes 105-152 of them. Only 40 (ru) to 87
  (zh) tokens are left for the conversation: in REL-14's context rows the value was still in the serving
  prompt in 41% (91% one turn back, 7% three turns back), and 7 of the 24 REL-14 evaluation items asked for a
  value the prompt no longer held. Training (block 512) always showed it. A model can only learn to copy
  what it sees, and learns to guess when it was never shown the case where the value is gone.
- So the copy curriculum starts where serving keeps the value and grows step by step:
    s0 the value and the question in one message; s1 the value in the turn right before; s2 one turn in
    between; s3 a second value (another kind, or the same kind: two pets) to tell apart; s4 two turns in
    between and a same-kind distractor.
  Values are new in every dialogue: generated names, places, numbers and codes ("K7Q-24"), never the
  evaluation's. s0-s2 rows are kept only if they fit the serving budget of their language (estimated from
  the measured characters per token); s3-s4 may not (they teach longer copies for a larger window).
- notsaid: a question about something never said gets "I haven't heard that yet, tell me again", so a value
  that is not in the prompt is not guessed.
- tonetask: a tone change and a real task in one message ("고양이 말투 빼고 평범하게 말해 줘. 램은 무슨 역할을
  해?"): the reply does the task in the new tone, with no acknowledgement, and the next one or two turns keep it.
- Korean and the everyday cat voice come first: Korean weights are higher, and the mix replays REL-14's Korean
  cat chat, clarification, code and Japanese (sft_data.REL15_MIX).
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
from ..rel14 import Gen14
from ..rel14 import bank as B14
from . import bank as B

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "sft_v12" / "rel15_20260101.jsonl"
EVAL = ROOT / "data" / "eval_release" / "rel15_v1.jsonl"
GENERATOR = "hgai11.gen.rel15 v1"
LICENSE = ("project-original (HGSoft / DoubDu): composed by rule-based code from hand-written banks in this "
           "repository (hgai11/gen/rel10..rel15); no external dataset text; AI-assisted source authoring")
REPLY_CAP = 8
# Serving budget: tokens of the conversation the Pi keeps (192 minus the system prompt and chat markers), and the
# characters per token of each language (measured on the REL-14 rows with the 32K tokenizer, 2026-12-31).
SERVE_PROMPT = 192
SYSTEM_TOKENS = {"ko": 110, "en": 115, "ja": 114, "zh-Hans": 105, "zh-Hant": 105, "ru": 152, "es": 127, "pt": 125}
CHARS_PER_TOKEN = {"ko": 1.58, "en": 2.83, "ja": 1.35, "zh-Hans": 1.24, "zh-Hant": 1.22, "ru": 2.46, "es": 2.82, "pt": 2.92}
STAGES = {"s0": 0.15, "s1": 0.30, "s2": 0.20, "s3": 0.20, "s4": 0.15}
PLAN = {"copy": 260, "notsaid": 30, "tonetask": 70}
LANG_WEIGHT = {"ko": {"copy": 1.3, "notsaid": 1.3, "tonetask": 2.5}, "ja": {"copy": 1.1}}
SOURCE = {"copy": "rel15-copy", "notsaid": "rel15-copy", "tonetask": "rel15-tone"}


def est_tokens(msgs, lang: str) -> int:
    """Conversation tokens of the serving prompt (all turns but the final reply), estimated: 3 markers a turn."""
    chars = sum(len(m["content"]) for m in msgs[:-1])
    return int(chars / CHARS_PER_TOKEN[lang] * 1.1) + 3 * (len(msgs) - 1) + 1


def fits(msgs, lang: str) -> bool:
    return est_tokens(msgs, lang) <= SERVE_PROMPT - SYSTEM_TOKENS[lang]


def eval_values() -> set[str]:
    out = set(B14_eval_values())
    if EVAL.exists():
        for line in EVAL.open(encoding="utf-8"):
            out.update(json.loads(line).get("values", []))
    return out


def B14_eval_values():
    from ..rel14 import eval_values as v14
    return v14()


class Gen15(Gen14):
    def make(self, kind, lang):
        if kind == "copy":
            return self.copy(lang)
        if kind == "notsaid":
            return self.notsaid(lang)
        if kind == "tonetask":
            return self.tonetask(lang)
        return Gen14.make(self, kind, lang)

    def stage(self):
        if getattr(self, "next_stage", None):   # build() fills the stage shares (a rejected long draft is redrawn at its stage)
            return self.next_stage
        r, acc = self.rng.random(), 0.0
        for s, w in STAGES.items():
            acc += w
            if r < acc:
                return s
        return "s4"

    def fact(self, lang, k=None, species=None):
        rng = self.rng
        k = k or rng.choice(sorted(B.KINDS))
        s = species or rng.choice(B14.SPECIES[lang].split(";"))
        return k, s, B.VALUE[k](lang, rng)

    def copy(self, lang):
        rng, d = self.rng, D(self, lang)
        st = self.stage()
        plain = rng.random() < 0.2
        tone = "none" if plain else "cat"
        if plain:
            self.plain_on(d, lang)
        sp = B14.SPECIES[lang].split(";")
        if st == "s3" and rng.random() < 0.5 or st == "s4":
            s1, s2 = rng.sample(sp, 2)
            k = "pet" if rng.random() < 0.6 else rng.choice(("number", "string", "place"))
            facts = [self.fact(lang, k, s1), self.fact(lang, k, s2)]
            if k != "pet":   # two values of one kind: the question cannot tell them apart; ask for the last one said
                facts = facts[:1] + [self.fact(lang, rng.choice([x for x in sorted(B.KINDS) if x != k]))]
        elif st == "s3":
            k1, k2 = rng.sample(sorted(B.KINDS), 2)
            facts = [self.fact(lang, k1), self.fact(lang, k2)]
        else:
            facts = [self.fact(lang)]
        if len({f[2] for f in facts}) < len(facts):
            raise Reject("same_value")
        kq, sq, x = rng.choice(facts)
        q = B14.fmt(rng.choice(B.KINDS[kq]["Q"])[lang], lang, s=sq)
        a = B14.fmt(rng.choice(B.KINDS[kq]["A"])[lang], lang, x=x)
        if st == "s0":
            k, s, v = facts[0]
            said = B14.fmt(rng.choice(B.KINDS[k]["S"])[lang], lang, s=s, x=v)
            d.add(B.SAME_TURN[lang].replace("{s}", said.rstrip(".。!！")), a, tone, "content")
        else:
            for k, s, v in facts:
                said = B14.fmt(rng.choice(B.KINDS[k]["S"])[lang], lang, s=s, x=v)
                ack = B14.fmt(rng.choice(B14.ACK[lang].split(";")), lang, x=v)
                d.add(said, ack, tone, "curious")
            between = {"s1": 0, "s2": 1, "s3": rng.choice((0, 1)), "s4": 2}[st]
            for _ in range(between):
                f, sc = self.scene(lang)
                if sc[0] in (m["content"] for m in d.msgs):
                    raise Reject("same_scene")
                d.add(sc[0], rng.choice(sc[1:3]), tone, f)
            d.add(q, a, tone, "content")
        if st in ("s0", "s1", "s2") and not fits(d.msgs, lang):
            raise Reject("over_serving_budget")
        d.stage, d.value = st, x
        return d

    def notsaid(self, lang):
        rng, d = self.rng, D(self, lang)
        tone = "cat" if rng.random() < 0.8 else "none"
        k, s, v = self.fact(lang)
        said = B14.fmt(rng.choice(B.KINDS[k]["S"])[lang], lang, s=s, x=v)
        d.add(said, B14.fmt(rng.choice(B14.ACK[lang].split(";")), lang, x=v), tone, "curious")
        other = rng.choice([x for x in sorted(B.KINDS) if x not in (k, "pet")])
        q = B14.fmt(rng.choice(B.KINDS[other]["Q"])[lang], lang, s=s)
        d.add(q, rng.choice(B.NOT_SAID[lang].split(";")), tone, "curious")
        d.stage = "notsaid"
        return d

    def tonetask(self, lang):
        from ..rel10 import cap_sentences
        rng, d = self.rng, D(self, lang)
        if rng.random() < 0.35:      # often the conversation already ran in the cat voice
            f, sc = self.scene(lang)
            d.add(sc[0], rng.choice(sc[1:3]), "cat", f)
        want = rng.choices(("plain", "formal", "cat"), (0.5, 0.25, 0.25))[0]
        if want == "cat" and not d.msgs:
            self.plain_on(d, lang)
        formal = want == "formal"
        q, a = self.explain_item(lang, formal=formal)
        tone = "cat" if want == "cat" else "none"
        req = rng.choice(B.TONE_WITH_TASK[want][lang].split(";"))
        d.add(req.replace("{q}", q), cap_sentences(a, lang), tone, "curious")
        used = {q}
        for _ in range(rng.choice((1, 1, 2))):   # the next turns keep the tone without being asked again
            q2, a2 = self.explain_item(lang, formal=formal)
            if q2 in used:
                continue
            used.add(q2)
            if lang in ("ko", "ja", "zh-Hans", "zh-Hant") and rng.random() < 0.5:
                q2 = B.FOLLOW[lang].replace("{q}", q2)
            d.add(q2, cap_sentences(a2, lang), tone, "curious")
        d.stage = "tone:" + want
        return d


def build(seed: int = 20260101, scale: float = 1.0, langs=B.L) -> tuple[list, dict]:
    from ...evalguard import EvalGuard
    from ...langs import SYSTEM_ML
    guard = EvalGuard()
    held = eval_values()
    g = Gen15(seed)
    g.rng = g.voice.rng = random.Random(seed)
    rows, seen, dropped, replies = [], set(), Counter(), Counter()
    for old in ("rel10_20261227.jsonl", "rel11_20261228.jsonl", "rel12_20261229.jsonl", "rel13_20261230.jsonl", "rel14_20261231.jsonl"):
        p = ROOT / "data" / "sft_v12" / old
        if p.exists():
            seen.update(json.dumps(json.loads(line)["messages"], ensure_ascii=False) for line in p.open(encoding="utf-8"))
    acks = {x[lg] for k in ("plain_ack", "formal_ack", "cat_ack") for x in g.b["phrases"].get(k, []) for lg in x}
    acks |= {t for lg in B.L for t in B.NOT_SAID[lg].split(";")}   # the honest reply is one sentence by design
    stages = Counter()
    for lang in langs:
        for kind, n in PLAN.items():
            w = LANG_WEIGHT.get(lang, {})
            want, got, tries = int(round(n * scale * w.get(kind, 1.0))), 0, 0
            by_stage, fails = Counter(), Counter()
            while got < want and tries < want * 30:
                tries += 1
                # the stage furthest below its share; one that almost never fits this language's budget is given up
                open_ = [x for x in STAGES if fails[x] < 40 + 10 * by_stage[x]] or ["s0"]
                g.next_stage = max(open_, key=lambda x: STAGES[x] * (got + 1) - by_stage[x]) if kind == "copy" else None
                try:
                    d = g.make(kind, lang)
                except Reject as e:
                    dropped[f"{kind}:{e}"] += 1
                    if str(e) == "over_serving_budget":
                        fails[g.next_stage] += 1
                    continue
                key = json.dumps(d.msgs, ensure_ascii=False)
                if key in seen:
                    dropped["duplicate"] += 1
                    continue
                if held and any(v in m["content"] for m in d.msgs for v in held):
                    dropped["eval_value"] += 1
                    continue
                answers = [m["content"] for m in d.msgs if m["role"] == "assistant" and m["content"] not in acks]
                if kind != "copy" and any(replies[a] >= REPLY_CAP for a in answers):
                    dropped["reply_cap"] += 1
                    continue
                tones = d.tones
                d.tones = [("none" if t == "keep" else t, lg) for t, lg in tones]
                why = reason(d, guard)
                if why:
                    dropped[f"{kind}:{why}"] += 1
                    continue
                seen.add(key)
                replies.update(answers)
                got += 1
                stages[d.stage] += 1
                by_stage[d.stage] += 1
                rows.append({"messages": d.msgs, "source": SOURCE[kind], "group": "r15-" + hashlib.sha1(key.encode()).hexdigest()[:20],
                             "lang": lang, "context": None, "category": "rel15_" + kind, "situation": kind, "stage": d.stage, "value": getattr(d, "value", None),
                             "serve_tokens_est": est_tokens(d.msgs, lang) + SYSTEM_TOKENS[lang],
                             "tones": [t for t, _ in tones], "origin": "generated", "generator": GENERATOR, "license": LICENSE,
                             "checked": "rel15:tone+form+language+eval", "system": SYSTEM_ML[lang]})
            if got < want:
                dropped[f"short:{lang}:{kind}"] = want - got
    n_ans = sum(replies.values())
    return rows, {"rows": len(rows), "by_kind": dict(Counter(r["situation"] for r in rows)), "by_stage": dict(sorted(stages.items())),
                  "by_source": dict(Counter(r["source"] for r in rows)), "by_lang": dict(Counter(r["lang"] for r in rows)),
                  "turn_tones": dict(Counter(t for r in rows for t in r["tones"])), "replies": n_ans,
                  "unique_replies": round(len(replies) / max(1, n_ans), 3), "reply_cap": REPLY_CAP, "held_eval_values": len(held),
                  "within_serving_budget": round(sum(r["serve_tokens_est"] <= SERVE_PROMPT for r in rows if r["situation"] == "copy")
                                                 / max(1, sum(r["situation"] == "copy" for r in rows)), 3),
                  "dropped": dict(dropped.most_common()), **voice_stats(rows)}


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
