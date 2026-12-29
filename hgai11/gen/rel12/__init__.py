"""REL-12 SFT data: keep what REL11B learned, bring back what REL10A and REL11A did better, in 8 languages.

    python -m hgai11.gen.rel12 --write    # data/sft_v12/rel12_20261229.jsonl (+ .stats.json)

reports/release/rel11/RESULTS.md: REL11B (from REL10B) is best on language requests, stories, projects and
the cat voice on request, but against REL10A it lost plain tone on request (0.167 -> 0.042), the Korean cat
voice in everyday talk (냥 rate 0.58 -> 0.39), zh-Hans and Japanese, and REL11A answered "what can you do"
better. Here:

  replay     the REL-10 and REL-11 situations again, with a new seed (other combinations of the same
             reviewed texts): plain / formal tone and its switches, context, translation, the cat voice on
             request, language requests, ability, projects, the game, stories, vague code requests
  plain_long a plain-tone request that lasts three turns
  cycle      cat -> plain or formal -> (explanation) -> cat back -> cat, in one conversation
  format     only the number, only yes/no, one word, only JSON: the bare value
  arith      word arithmetic in 8 languages: two-digit numbers, three numbers (with precedence), word
             problems, exact division; the calculator's voice as before when every step is easy, the working
             of data/sft_rel/arith_steps for a carry, a borrow or a multi-digit product (the training merge
             drops those answered in one step: --drop-direct-arith)
  code       a named function for a stated purpose; every solution runs against its tests while the
             set is built (none of the functions of the REL-12 evaluation)
  explain    learning to program, variables, functions: an explanation, no code
  ability    "what can you do" in more wordings (identity.json answers)

The game rows of REL-11 have few combinations: all of them are already in the REL-11 set, which stays in the
mix, so there is no "game" recipe here. Dialogues already in the REL-10 or REL-11 set are left out.

Korean everyday talk, zh-Hans and Japanese get more rows (LANG_WEIGHT). Facts about HGSoft come only from
data/identity/identity.json (hgai11/identity.py); nothing about a project is made up. Corrected from REL-11:
a request for "Chinese" that does not say which script is answered in Simplified Chinese.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

from ..rel10 import LANGS, Gen, Reject, ask, reason, voice_stats
from ..rel11 import D, Gen11
from ..rel11 import bank as B11
from . import bank as B

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "sft_v12" / "rel12_20261229.jsonl"
GENERATOR = "hgai11.gen.rel12 v1"
LICENSE = ("project-original (HGSoft / DoubDu): composed by rule-based code from hand-written banks in this "
           "repository (hgai11/gen/rel10, rel11, rel12); no external dataset text; AI-assisted source authoring")
EVAL = ROOT / "data" / "eval_release" / "rel12_v1.jsonl"
# dialogues per language and recipe (before LANG_WEIGHT)
PLAN = {  # replay of REL-10 recipes
          "chat": 70, "chat_plain": 80, "chat_interrupt": 40, "cat_more": 20, "explain_plain": 50, "explain_formal": 50,
          "explain_multi": 40, "mixed": 40, "context": 60, "translate": 60, "formal": 30, "rewrite": 15,
          # replay of REL-11 recipes
          "cat_on": 40, "lang": 50, "projects": 25, "story": 30, "code_ask": 15,
          # new
          "plain_long": 60, "cycle": 50, "format": 70, "arith": 120, "code": 70, "explain_code": 30, "ability": 45}
REL10_KINDS = ("chat", "chat_plain", "chat_interrupt", "cat_more", "explain_plain", "explain_formal", "explain_multi", "mixed",
               "context", "translate", "formal", "rewrite")
SOURCE = {**{k: "rel12-tone" for k in ("chat", "chat_plain", "chat_interrupt", "cat_more", "explain_plain", "explain_formal",
                                         "explain_multi", "mixed", "cat_on", "lang", "plain_long", "cycle", "format")},
          **{k: "rel12-task" for k in ("context", "translate", "formal", "rewrite")},
          **{k: "rel12-identity" for k in ("projects", "story", "ability")},
          **{k: "rel12-code" for k in ("code", "explain_code", "code_ask")}, "arith": "rel12-arith"}
# more of what REL11B lost: Korean everyday talk, zh-Hans, Japanese
LANG_WEIGHT = {"ko": {"chat": 1.6, "cat_more": 1.5, "chat_plain": 1.3, "plain_long": 1.3, "cycle": 1.3},
               "zh-Hans": {"*": 1.35}, "ja": {"*": 1.35}}
NO_REASON = ("arith", "format", "code")   # checked by their own rules (a value, code that runs)


@lru_cache(None)
def held_out():
    """Numbers and functions of the REL-12 evaluation: never in training. Two-number items hold out the
    pair (either order); three-number items the sequence of three."""
    pairs, names = set(), set()
    if EVAL.exists():
        import re
        for line in EVAL.open(encoding="utf-8"):
            r = json.loads(line)
            ops = r.get("operands") or []
            if len(ops) == 2:
                pairs.update({(ops[0], ops[1]), (ops[1], ops[0])})
            elif ops:
                pairs.add(tuple(ops))
            if r.get("exec"):
                names.update(re.findall(r"assert (?:not )?(\w+)\(", r["exec"]))
    return frozenset(pairs), frozenset(names)


def hard(a: int, op: str, b: int) -> bool:
    """A carry, a borrow or a multi-digit product (scripts/merge_extra_sft.hard_arith): the training merge
    drops such a calculation answered in one step, so it is answered with its working."""
    x, y = abs(a), abs(b)
    if op == "+":
        return any(int(p) + int(q) >= 10 for p, q in zip(str(x).zfill(4)[::-1], str(y).zfill(4)[::-1]))
    if op == "-":
        hi, lo = max(x, y), min(x, y)
        return any(int(p) < int(q) for p, q in zip(str(hi).zfill(4)[::-1], str(lo).zfill(4)[::-1]))
    if op == "*":
        return x >= 10 and y >= 10 or x * y >= 100
    return False


def runs(code: str, test: str) -> bool:
    with tempfile.TemporaryDirectory() as d:
        try:
            p = subprocess.run([sys.executable, "-I", "-c", code + "\n" + test], cwd=d, capture_output=True, timeout=20)
        except subprocess.TimeoutExpired:
            return False
    return p.returncode == 0


class Gen12(Gen11):
    def make(self, kind, lang):
        rng = self.rng
        if kind in REL10_KINDS:
            return Gen.make(self, kind, lang)
        if kind == "lang":
            return self.lang_switch(lang)
        if kind == "ability":
            d = D(self, lang)
            if rng.random() < 0.3:
                self.follow(d, lang, lang)
            q = rng.choice(B.ABILITY_Q[lang] + B11.ABILITY_Q[lang])
            return d.add(q, rng.choice(B11.ABILITY_A[lang]), rng.choice(("cat", "cat", "light")), "content")
        if kind == "plain_long":
            d = D(self, lang)
            formal = rng.random() < 0.2
            self.plain_on(d, lang, formal)
            seen = set()
            for _ in range(3):
                if formal or rng.random() < 0.25:   # a formal tone gets explanations, not chat lines
                    q, a = self.explain_item(lang, formal)
                    if a in seen:
                        raise Reject("same_topic")
                    seen.add(a)
                    d.add(q, a, "none")
                else:
                    f, s = self.scene(lang)
                    if s[0] in seen:
                        raise Reject("same_scene")
                    seen.add(s[0])
                    d.add(s[0], rng.choice(s[1:3]), "none")
            return d
        if kind == "cycle":
            d = D(self, lang)
            f, s = self.scene(lang)
            d.add(s[0], rng.choice(s[1:3]), "cat", f)
            formal = rng.random() < 0.35
            self.plain_on(d, lang, formal)
            if formal or rng.random() < 0.5:
                q, a = self.explain_item(lang, formal)
                d.add(q, a, "none")
            else:
                f2, s2 = self.scene(lang)
                if s2[0] == s[0]:
                    raise Reject("same_scene")
                d.add(s2[0], rng.choice(s2[1:3]), "none")
            self.cat_back(d, lang)
            f3, s3 = self.scene(lang)
            if s3[0] in (m["content"] for m in d.msgs):
                raise Reject("same_scene")
            return d.add(s3[0], rng.choice(s3[1:3]), "cat", f3)
        if kind == "format":
            return self.format(lang)
        if kind == "arith":
            return self.arith(lang)
        if kind == "code":
            return self.code12(lang)
        if kind == "explain_code":
            d = D(self, lang)
            if rng.random() < 0.3:
                self.follow(d, lang, lang)
            q, a = rng.choice(B.EXPLAIN[lang])
            return d.add(q, a, "light", "curious")
        if kind == "projects":
            d = Gen11.make(self, kind, lang)
            return d
        return Gen11.make(self, kind, lang)

    def lang_switch(self, lang):
        """REL-11 "lang", with the script of Chinese fixed: a request that only says "Chinese" gets Simplified."""
        rng, d = self.rng, D(self, lang)
        out = lang if rng.random() < 0.35 else rng.choice([x for x in LANGS if x != lang and not (x.startswith("zh") and lang.startswith("zh"))])
        if out == "zh-Hant" and lang != "zh-Hant" and B11.IN_LANG[lang]["zh-Hant"] == B11.IN_LANG[lang]["zh-Hans"]:
            out = "zh-Hans"
        plain = rng.random() < 0.2
        if plain:
            self.plain_on(d, lang)
        d.add(B11.lang_request(lang, out, rng), rng.choice(B11.LANG_ACK[out]), "none" if plain else "cat", "content", lang=out)
        d.reply_lang = out
        for _ in range(rng.choice((1, 2))):   # the language lasts
            self.follow(d, lang if rng.random() < 0.5 else out, out, "none" if plain else "cat")
        return d

    def format(self, lang):
        rng, d = self.rng, D(self, lang)
        pairs, _ = held_out()
        if rng.random() < 0.3:
            self.follow(d, lang, lang)
        k = rng.random()
        if k < 0.35:   # only the number: calculations without a carry (see hard())
            while True:
                a, b = rng.randrange(11, 100), rng.randrange(2, 100)
                op = rng.choice("+-*") if b < 10 else rng.choice("+-")
                if op == "-" and b > a:
                    a, b = b, a
                if (a, b) not in pairs and not hard(a, op, b):
                    break
            v = {"+": a + b, "-": a - b, "*": a * b}[op]
            sp = "" if lang in ("ja", "zh-Hans", "zh-Hant") else " "
            e = f"{a}{sp}{B.OPS[lang][op]}{sp}{b}"
            q = rng.choice(B.NUMBER_ONLY[lang]).replace("{q}", rng.choice(B.ARITH_Q[lang]).replace("{e}", e))
            return d.add(q, str(v), "none")
        if k < 0.6:
            fact, yes = rng.choice(B.FACTS_YN)
            return d.add(rng.choice(B.YES_NO[lang]).replace("{q}", fact[lang]), (B.YES_WORD if yes else B.NO_WORD)[lang], "none")
        if k < 0.8:
            fact, word = rng.choice(B.FACTS_WORD)
            return d.add(rng.choice(B.ONE_WORD[lang]).replace("{q}", fact[lang]), word[lang], "none")
        n, age = rng.choice(B.NAMES[lang]), rng.randrange(7, 70)
        q = rng.choice(B.JSON_ONLY[lang]).replace("{n}", n).replace("{k}", str(age))
        return d.add(q, json.dumps({"name": n, "age": age}, ensure_ascii=False), "none")

    def arith(self, lang):
        """Word arithmetic beyond one-digit numbers. Easy steps: the calculator's sentence; a carry, a borrow or
        a multi-digit product: the working (worked())."""
        rng, d = self.rng, D(self, lang)
        pairs, _ = held_out()
        sp = "" if lang in ("ja", "zh-Hans", "zh-Hant") else " "
        ops = {k: sp + v + sp for k, v in B.OPS[lang].items()}
        k = rng.random()
        for _ in range(50):
            if k < 0.45:      # two numbers, one of them two-digit or more
                op = rng.choice("++--*/")
                if op in "+-":
                    a, b = rng.randrange(10, 200), rng.randrange(2, 100)
                elif op == "*":
                    a, b = rng.randrange(11, 40), rng.randrange(2, 13)
                else:
                    b = rng.randrange(2, 13)
                    a = b * rng.randrange(2, 30)
                if op == "-" and b > a:
                    a, b = b, a
                nums, used = [a, b], [op]
                q = rng.choice(B.ARITH_Q[lang]).replace("{e}", f"{a}{ops[op]}{b}")
            elif k < 0.75:    # three numbers, standard precedence
                o1, o2 = rng.choice("+-*"), rng.choice("+-*")
                a, b, c = rng.randrange(2, 30), rng.randrange(2, 13), rng.randrange(2, 30)
                nums, used = [a, b, c], [o1, o2]
                q = rng.choice(B.ARITH_Q[lang]).replace("{e}", f"{a}{ops[o1]}{b}{ops[o2]}{c}")
            else:             # a word problem
                t, op = rng.choice(B.WORD[lang])
                if op == "/":
                    b = rng.randrange(2, 10)
                    a = b * rng.randrange(2, 15)
                elif op == "*":
                    a, b = rng.randrange(2, 15), rng.randrange(2, 15)
                else:
                    a, b = rng.randrange(10, 99), rng.randrange(2, 60)
                    if op == "-" and b >= a:
                        a, b = b + a, a
                nums, used = [a, b], [op]
                q = t.replace("{a}", str(a)).replace("{b}", str(b))
            v = eval("".join(f"{n}{o}" for n, o in zip(nums, used + [""])))
            if v < 0 or v != int(v) or tuple(nums) in pairs or any((x, y) in pairs for x in nums for y in nums if x != y):
                continue
            return d.add(q, self.worked(lang, nums, used, int(v)), "keep")
        raise Reject("arith_numbers")

    def worked(self, lang, nums, ops, v):
        """The calculator's sentence when every step is easy; otherwise the working of
        data/sft_rel/arith_steps (hgai11/gen/arith_steps) for each step, in the order of evaluation."""
        from ...arith import calc_text
        from ...engine import EN_CALC, ML_CALC
        from .. import arith_steps as S
        sym = {"+": "+", "-": "-", "*": "×", "/": "÷"}
        vals, ops = list(nums), list(ops)
        steps = []
        while ops:
            i = next((j for j, o in enumerate(ops) if o in "*/"), 0)   # × and ÷ before + and -
            a, b, op = vals[i], vals[i + 1], ops[i]
            r = {"+": a + b, "-": a - b, "*": a * b, "/": a // b}[op]
            if r < 0:
                raise Reject("negative_step")   # "3 - 13 + 20": a step below zero; keep the set to whole steps
            steps.append((a, op, b, r))
            vals[i:i + 2], ops[i:i + 1] = [r], []
        assert vals[0] == v, (nums, v, vals)
        if not any(hard(a, op, b) for a, op, b, _ in steps):
            return calc_text(v) if lang == "ko" else (EN_CALC if lang == "en" else ML_CALC[lang]).format(v=v)
        texts = []
        for a, op, b, r in steps:
            t, got = S.reply(lang, sym[op], a, b, self.rng)
            assert got == r, (a, op, b, got, r)
            texts.append(t)
        return " ".join(texts)

    def code12(self, lang):
        rng, d = self.rng, D(self, lang)
        _, banned = held_out()
        name, sig, code, test, q = rng.choice(B.CODE)
        assert name not in banned, name
        if rng.random() < 0.25:
            self.follow(d, lang, lang)
        bridge = self.pick("extra", "bridge", lang) if d.msgs else "{q}"
        d.add(ask(bridge, q[lang], lang), f"{rng.choice(B.LEAD[lang])}\n```python\n{code}\n```", "none")
        if rng.random() < 0.2:
            d.add(self.pick("extra", "thanks", lang), self.pick("extra", "thanks_reply", lang), "cat", "content")
        return d


def code_ok() -> dict:
    """Every solution of the bank against its tests (also run by test_rel12.py)."""
    return {name: runs(code, test) for name, _, code, test, _ in B.CODE}


def build(seed: int = 20261229, scale: float = 1.0, langs=LANGS) -> tuple[list, dict]:
    from ...evalguard import EvalGuard
    from ...langs import SYSTEM_ML
    bad = [k for k, ok in code_ok().items() if not ok]
    if bad:
        raise SystemExit(f"code bank solutions fail their tests: {bad}")
    guard = EvalGuard()
    g = Gen12(seed)
    g.rng = g.voice.rng = random.Random(seed)
    rows, seen, dropped = [], set(), Counter()
    # A dialogue already in the REL-10 or REL-11 set adds nothing new: the same row twice is overfitting.
    for old in ("rel10_20261227.jsonl", "rel11_20261228.jsonl"):
        p = ROOT / "data" / "sft_v12" / old
        if p.exists():
            seen.update(json.dumps(json.loads(line)["messages"], ensure_ascii=False) for line in p.open(encoding="utf-8"))
    for lang in langs:
        for kind, n in PLAN.items():
            w = LANG_WEIGHT.get(lang, {})
            want, got, tries = int(round(n * scale * w.get(kind, w.get("*", 1.0)))), 0, 0
            while got < want and tries < want * 15:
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
                seen.add(key)
                tones = d.tones
                d.tones = [("none" if t == "keep" else t, lg) for t, lg in tones]   # the calculator's ":3" is its voice
                if kind in NO_REASON:
                    r = guard.messages_reason(d.msgs)
                    why = "eval:" + r if r else None
                else:
                    why = reason(d, guard)
                if why:
                    dropped[f"{kind}:{why}"] += 1
                    continue
                got += 1
                r = {"messages": d.msgs, "source": SOURCE[kind], "group": "r12-" + hashlib.sha1(key.encode()).hexdigest()[:20],
                     "lang": lang, "context": None, "category": "arithmetic" if kind == "arith" else "rel12_" + kind, "situation": kind,
                     "tones": [t for t, _ in tones], "origin": "generated", "generator": GENERATOR, "license": LICENSE,
                     "checked": {"arith": "arith", "code": "code_exec", "format": "exact"}.get(kind, "rel12:tone+form+language+identity+eval"),
                     "system": SYSTEM_ML[lang]}
                if d.reply_lang and d.reply_lang != lang:
                    r["reply_lang"] = d.reply_lang
                rows.append(r)
            if got < want:
                dropped[f"short:{lang}:{kind}"] = want - got
    return rows, {"rows": len(rows), "by_kind": dict(Counter(r["situation"] for r in rows)), "by_source": dict(Counter(r["source"] for r in rows)),
                  "by_lang": dict(Counter(r["lang"] for r in rows)), "turn_tones": dict(Counter(t for r in rows for t in r["tones"])),
                  "dropped": dict(dropped.most_common()), **voice_stats(rows)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--langs", default=",".join(LANGS))
    a = ap.parse_args(argv)
    rows, st = build(scale=a.scale, langs=a.langs.split(","))
    if a.write:
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(data, encoding="utf-8")
        st["sha256"] = hashlib.sha256(data.encode()).hexdigest()
        p.with_suffix(".stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
