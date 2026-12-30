"""REL-13 SFT data, from what REL12A got wrong (reports/release/rel13/README.md), in 8 languages.

    python -m hgai11.gen.rel13 --write          # data/sft_v12/rel13_20261230.jsonl (+ .stats.json)
    python -m hgai11.gen.rel13 --write --tool   # data/sft_v12/rel13t_20261230.jsonl: the tool-intent experiment

What the REL12A replies showed, and what this set does about it:

  canned replies  The REL-12 set repeats its acknowledgements: 78 assistant replies stand more than 12 times (3,537 of
                  22,564 replies, 16%; "わかりました。猫の表現は使いません。" 97 times), and REL12A says them where they
                  do not fit ("(ふみふみ)にゃ~にゃ!猫の表現は使いません。" to a compliment). Here no assistant reply may
                  stand more than REPLY_CAP times in the set (build()).
  clarify         Japanese core fell 0.293 -> 0.251 mostly on gibberish (15 of the 22 items lost): REL12A answers
                  "ほゆぬふ" with "おやすみ!". The input set that taught asking back went from 0.08 (REL-9) to
                  0.03 of the batches. Here: gibberish and pseudo-words in all languages (Japanese twice), also
                  after an ordinary turn, answered with a question back; and "who are you?" answered from
                  identity.json, not with an acknowledgement.
  context2        REL-10's context bank has eight fact kinds (pet, job, food, ...) with one answer template each;
                  the model learned those eight, not to carry a fact. Here: eight other kinds, one to three
                  intervening turns, sometimes two facts.
  formal2         letters and notices with slots (day, time): absence, a request, a resident notice, moving a
                  meeting, a late reply, thanks after an event.
  ko_cat          Korean everyday talk with the cat voice (REL-10 scenes, new seed; the Voice picks endings and
                  markers so no two turns of a dialogue share one).
  arith_fact      the one-digit facts REL12A gets wrong ("7+6=14"): every pair of 0-9 for + and ×, and the
                  matching subtractions, in 8 languages, in the calculator's voice ("계산하면 13다냥 :3"); with
                  "plain" or "only the number" in the same message, the instruction wins.
  arith2          two-digit calculations without a carry (calculator's voice) and with one (the working, as REL-12).
  code_fn         short functions in nine families with programmatically chosen names (add_seven, count_q, ...):
                  REL12A wrote memorised functions under the wrong name. Every solution runs against its tests.
  code_read       "what does this print?": the output is found by running the program.
  code_err        "why does this raise an error?": the exception is found by running the program.
  keep            REL-11/12 strengths in small replays: language requests, projects, stories, ability.

The tool-intent set (--tool, variant REL13T) answers arithmetic with a call, <calc>53+19</calc>, which the Hybrid
engine evaluates with the verified calculator (hgai11/tools.py). Raw never executes it: the Raw score is the
model's own, the tool score is reported apart.

Nothing about HGSoft is made up: identity answers come from data/identity/identity.json (hgai11/identity.py).
Evaluation items (data/eval_release/rel13_v1.jsonl, hgai11/gen/rel13/evalset.py) are held out by construction
(EVAL_HELD) and by EvalGuard.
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
from pathlib import Path

from ..rel10 import LANGS, Gen, Reject, fill, reason, voice_stats, yours
from ..rel11 import D
from ..rel12 import Gen12, hard, held_out
from . import bank as B

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "sft_v12" / "rel13_20261230.jsonl"
OUT_TOOL = ROOT / "data" / "sft_v12" / "rel13t_20261230.jsonl"
GENERATOR = "hgai11.gen.rel13 v1"
LICENSE = ("project-original (HGSoft / DoubDu): composed by rule-based code from hand-written banks in this "
           "repository (hgai11/gen/rel10..rel13); no external dataset text; AI-assisted source authoring")
REPLY_CAP = 12      # one assistant reply at most this many times in the set
PLAN = {"clarify": 70, "who": 25, "context2": 130, "formal2": 70, "ko_cat": 0, "arith_fact": 110, "arith2": 70,
        "code_fn": 90, "code_read": 60, "code_err": 45, "plain_chat": 40, "formal_chat": 30,
        "lang": 25, "projects": 15, "story": 25, "ability": 20}
LANG_WEIGHT = {"ko": {"ko_cat": 1.0}, "ja": {"clarify": 2.0, "context2": 1.4, "formal2": 1.4, "plain_chat": 1.4, "formal_chat": 1.4}}
KO_CAT = 260   # Korean everyday dialogues with the cat voice (ko only)
SOURCE = {"clarify": "rel13-input", "who": "rel13-input", "context2": "rel13-context", "formal2": "rel13-tone", "ko_cat": "rel13-tone",
          "plain_chat": "rel13-tone", "formal_chat": "rel13-tone", "arith_fact": "rel13-arith", "arith2": "rel13-arith",
          "code_fn": "rel13-code", "code_read": "rel13-code", "code_err": "rel13-code",
          "lang": "rel13-keep", "projects": "rel13-keep", "story": "rel13-keep", "ability": "rel13-keep",
          "tool": "rel13-tool"}
NO_REASON = ("arith_fact", "arith2", "code_fn", "code_read", "code_err", "tool")
SP = {"ja": "", "zh-Hans": "", "zh-Hant": ""}


# ---------------------------------------------------------------- held out for the REL-13 evaluation
EVAL_HELD = {
    "context_last": True,        # the last value of every CONTEXT kind is evaluation only
    "time": "17",                # formal notices at 17:00 are evaluation only
    "code_family": "count_over", # the whole family
    "code_n": (11, 12),          # add_eleven / times_twelve ...: numbers past NUMW
}


# two-digit operands of the REL-13 evaluation (hgai11/gen/rel13/evalset.py), either order; one-digit facts are trained
# (all of them: they are what is learned) and asked there in wordings training does not use
EVAL13_PAIRS = frozenset({(43, 25), (25, 43), (38, 47), (47, 38)})


def ctx_values(kind: str, lang: str, train: bool = True) -> list[str]:
    xs = B.CONTEXT[kind]["X"][lang].split(";")
    return xs[:-1] if train else xs[-1:]


def runs(code: str, test: str = "") -> tuple[bool, str, str]:
    """(ok, stdout, exception name) of a program run in a fresh isolated interpreter."""
    with tempfile.TemporaryDirectory() as d:
        try:
            p = subprocess.run([sys.executable, "-I", "-c", code + "\n" + test], cwd=d, capture_output=True, timeout=20, text=True)
        except subprocess.TimeoutExpired:
            return False, "", "Timeout"
    exc = ""
    if p.returncode:
        last = (p.stderr.strip().splitlines() or [""])[-1]
        exc = last.split(":")[0].strip()
    return p.returncode == 0, p.stdout, exc


def calc_voice(lang: str, v) -> str:
    from ...arith import calc_text
    from ...engine import EN_CALC, ML_CALC
    return calc_text(v) if lang == "ko" else (EN_CALC if lang == "en" else ML_CALC[lang]).format(v=v)


class Gen13(Gen12):
    def __init__(self, seed):
        super().__init__(seed)
        self.tool = False

    def make(self, kind, lang):
        rng = self.rng
        if kind == "clarify":
            return self.clarify(lang)
        if kind == "who":
            return self.who(lang)
        if kind == "context2":
            return self.context2(lang)
        if kind == "formal2":
            return self.formal2(lang)
        if kind == "ko_cat":
            d = Gen.make(self, rng.choice(("chat", "chat", "cat_more")), lang)
            return d
        if kind == "plain_chat":     # a plain tone, then two or three ordinary turns that keep it
            return Gen12.make(self, "plain_long", lang)
        if kind == "formal_chat":
            d = D(self, lang)
            self.plain_on(d, lang, True)
            for _ in range(rng.choice((1, 2))):
                q, a = self.explain_item(lang, True)
                if a in (m["content"] for m in d.msgs):
                    raise Reject("same_topic")
                d.add(q, a, "none")
            return d
        if kind == "arith_fact":
            return self.arith_fact(lang)
        if kind == "arith2":
            return self.arith2(lang)
        if kind == "code_fn":
            return self.code_fn(lang)
        if kind == "code_read":
            return self.code_read(lang)
        if kind == "code_err":
            return self.code_err(lang)
        if kind == "tool":
            return self.tool_call(lang)
        return Gen12.make(self, kind, lang)

    # ------------------------------------------------------------ inputs
    def clarify(self, lang):
        from .. import inputs as I
        from ..inputs_banks import CLARIFY_OUT
        rng, d = self.rng, D(self, lang)
        if rng.random() < 0.4:     # after an ordinary turn: the earlier topic is no answer to gibberish
            f, s = self.scene(lang)
            d.add(s[0], rng.choice(s[1:3]), "cat", f)
        q = I.mash(lang, rng) if rng.random() < 0.6 else I.pseudo_word(lang, rng)
        a = rng.choice(CLARIFY_OUT[lang] + B.CLARIFY[lang])
        d.add(q, a, rng.choice(("none", "light")), "curious")
        return d

    def who(self, lang):
        """Identity questions, after an ordinary turn half the time (REL-10 identity bank; the short "who are
        you?" wordings are evaluation prompts, which EvalGuard keeps out)."""
        return Gen.make(self, self.rng.choice(("identity", "identity_multi")), lang)

    # ------------------------------------------------------------ context and tone
    def context2(self, lang):
        rng, d = self.rng, D(self, lang)
        plain = rng.random() < 0.2
        tone = "none" if plain else "cat"
        if plain:
            self.plain_on(d, lang)
        kinds = rng.sample(sorted(B.CONTEXT), 2 if rng.random() < 0.4 else 1)
        xs = []
        for k in kinds:
            t = B.CONTEXT[k]
            x = rng.choice(ctx_values(k, lang))
            xs.append(x)
            d.add(fill(t["S"][lang], x, lang), fill(t["R"][lang], x, lang), tone, "curious")
        for _ in range(rng.choice((1, 1, 2, 3))):     # turns in between
            f, s = self.scene(lang)
            if s[0] in (m["content"] for m in d.msgs):
                raise Reject("same_scene")
            d.add(s[0], rng.choice(s[1:3]), tone, f)
        i = rng.randrange(len(kinds))
        t = B.CONTEXT[kinds[i]]
        return d.add(rng.choice(t["Q"])[lang], fill(t["A"][lang], yours(xs[i], lang), lang), tone, "content")

    def formal2(self, lang):
        from ..rel10 import cap_sentences
        rng, d = self.rng, D(self, lang)
        if rng.random() < 0.3:
            f, s = self.scene(lang)
            d.add(s[0], rng.choice(s[1:3]), "cat", f)
        k = rng.choice(sorted(B.FORMAL))
        q, a = B.FORMAL[k]
        day = rng.choice(B.DAYS[lang].split(";"))
        tm = rng.choice(B.TIMES)
        sub = lambda t: t.replace("{d}", day).replace("{t}", tm)
        d.add(sub(q[lang]), cap_sentences(sub(a[lang]), lang), "none")
        if rng.random() < 0.25:
            self.cat_back(d, lang)
        return d

    # ------------------------------------------------------------ arithmetic
    def facts(self):
        pairs, _ = held_out()
        out = []
        for a in range(10):
            for b in range(10):
                out.append((a, "+", b))
                out.append((a, "*", b))
                out.append((a + b, "-", b))
        return [x for x in out if (x[0], x[2]) not in pairs]

    def fact_q(self, lang, a, op, b):
        return B.ko_num(self.rng.choice(B.FACT_Q[lang][op]), a=a, b=b)

    def arith_fact(self, lang):
        rng, d = self.rng, D(self, lang)
        a, op, b = rng.choice(self.facts())
        v = {"+": a + b, "-": a - b, "*": a * b}[op]
        q = self.fact_q(lang, a, op, b)
        r = rng.random()
        if r < 0.15:     # "only the number" / "no cat talk": the instruction wins over the calculator's voice
            i = rng.randrange(2)
            q = B.PLAIN_CALC[lang][i].replace("{q}", q)
            sym = {"+": "+", "-": "-", "*": "×"}[op]
            a_ = str(v) if i == 1 else B.PLAIN_CALC_A[lang].replace("{e}", f"{a} {sym} {b}").replace("{v}", str(v))
            return d.add(q, a_, "none")
        if r < 0.3:      # two facts in one conversation
            d.add(q, calc_voice(lang, v), "keep")
            a, op, b = rng.choice(self.facts())
            v = {"+": a + b, "-": a - b, "*": a * b}[op]
            q = self.fact_q(lang, a, op, b)
        if self.tool:
            return d.add(q, f"<calc>{a}{op}{b}</calc>", "keep")
        return d.add(q, calc_voice(lang, v), "keep")

    def arith2(self, lang):
        rng, d = self.rng, D(self, lang)
        pairs, _ = held_out()
        for _ in range(50):
            op = rng.choice("++-*")
            if op == "*":
                a, b = rng.randrange(11, 40), rng.randrange(2, 10)
            else:
                a, b = rng.randrange(10, 100), rng.randrange(10, 100)
                if op == "-" and b > a:
                    a, b = b, a
            if (a, b) in pairs or (a, b) in EVAL13_PAIRS:
                continue
            if rng.random() < 0.6 and hard(a, op, b):   # more no-carry items than chance gives
                continue
            sp = SP.get(lang, " ")
            q = self.fact_q(lang, a, op, b)
            v = {"+": a + b, "-": a - b, "*": a * b}[op]
            if self.tool:
                return d.add(q, f"<calc>{a}{op}{b}</calc>", "keep")
            return d.add(q, self.worked(lang, [a, b], [op], v), "keep")
        raise Reject("arith_numbers")

    def tool_call(self, lang):
        """REL13T only: word problems and three-number expressions answered with the call."""
        from ..rel12 import bank as B12
        rng, d = self.rng, D(self, lang)
        pairs, _ = held_out()
        sp = SP.get(lang, " ")
        ops = {k: sp + v + sp for k, v in B12.OPS[lang].items()}
        for _ in range(50):
            if rng.random() < 0.5:
                o1, o2 = rng.choice("+-*"), rng.choice("+-*")
                a, b, c = rng.randrange(2, 60), rng.randrange(2, 20), rng.randrange(2, 60)
                expr = f"{a}{o1}{b}{o2}{c}"
                q = rng.choice(B12.ARITH_Q[lang]).replace("{e}", f"{a}{ops[o1]}{b}{ops[o2]}{c}")
                nums = (a, b, c)
            else:
                t, op = rng.choice(B12.WORD[lang])
                a, b = rng.randrange(10, 99), rng.randrange(2, 60)
                if op == "/":
                    b = rng.randrange(2, 10)
                    a = b * rng.randrange(2, 15)
                if op == "-" and b >= a:
                    a, b = a + b, a
                expr = f"{a}{op}{b}"
                q = t.replace("{a}", str(a)).replace("{b}", str(b))
                nums = (a, b)
            if eval(expr) < 0 or tuple(nums) in pairs or tuple(nums[:2]) in EVAL13_PAIRS:
                continue
            return d.add(q, f"<calc>{expr}</calc>", "keep")
        raise Reject("arith_numbers")

    # ------------------------------------------------------------ code
    def code_fn(self, lang):
        rng, d = self.rng, D(self, lang)
        fam = rng.choice([k for k in B.CODE_FAMILY if k != EVAL_HELD["code_family"]])
        pat, sig, body, test, req = B.CODE_FAMILY[fam]
        n = rng.randrange(2, 11)
        c = rng.choice("abcdefghijklmnopqrstuvwxyz")
        name = pat.replace("{w}", B.NUMW[n]).replace("{c}", c)
        fill_ = lambda t: (t.replace("{f}", name).replace("{n1}", str(1 + n)).replace("{n3}", str(3 * n))
                           .replace("{n}", str(n)).replace("{c}", c))
        code = f"def {name}({sig}):\n    {fill_(body)}"
        ok, _, _ = runs(code, fill_(test))
        if not ok:
            raise Reject("code_test")
        if rng.random() < 0.2:
            self.follow(d, lang, lang)
        return d.add(fill_(req[lang]), f"{rng.choice(B.LEAD[lang])}\n```python\n{code}\n```", "none")

    def program(self):
        rng = self.rng
        k = rng.randrange(8)
        a, b, c = rng.randrange(1, 10), rng.randrange(1, 10), rng.randrange(2, 5)
        word = rng.choice(["cat", "meow", "python", "hello", "sun", "river", "apple", "code"])
        if k == 0:
            return f"x = {a}\nx = x + {b}\nprint(x * {c})"
        if k == 1:
            return f'print(len("{word}"))'
        if k == 2:
            items = [rng.randrange(1, 20) for _ in range(4)]
            return f"items = {items}\nprint(items[{rng.randrange(4)}])"
        if k == 3:
            return f"total = 0\nfor i in range({c + 2}):\n    total += i\nprint(total)"
        if k == 4:
            return f'print("{word[:2]}" * {c})'
        if k == 5:
            return f'word = "{word}"\nprint(word.upper())'
        if k == 6:
            return f"a = {a}\nb = {b}\nprint(a if a > b else b)"
        items = [rng.randrange(1, 10) for _ in range(rng.randrange(3, 6))]
        return f"nums = {items}\nprint(sum(nums))"

    def code_read(self, lang):
        rng, d = self.rng, D(self, lang)
        code = self.program()
        ok, out, _ = runs(code)
        out = out.strip()
        if not ok or "\n" in out or not out:
            raise Reject("code_run")
        return d.add(B.READ_Q[lang].replace("{code}", code), B.READ_A[lang].replace("{out}", out), "none")

    def code_err(self, lang):
        rng, d = self.rng, D(self, lang)
        n = rng.randrange(2, 30)
        v = rng.choice(["count", "total", "score", "price", "value"])
        k = rng.choice(sorted(B.ERR_A))
        code = {"ZeroDivisionError": f"a = {n}\nb = 0\nprint(a / b)",
                "NameError": f"{v} = {n}\nprint({v[:-1] + v[-1] * 2} + 1)",
                "TypeError": f"{v} = {n}\nprint(\"{v}: \" + {v})",
                "IndexError": f"items = {list(range(1, n % 4 + 2))}\nprint(items[{n % 4 + 1}])",
                "KeyError": f"ages = {{\"mimi\": {n}}}\nprint(ages[\"nabi\"])"}[k]
        ok, _, exc = runs(code)
        if ok or exc != k:
            raise Reject("code_err")
        return d.add(B.ERR_Q[lang].replace("{code}", code), B.ERR_A[k][lang], "none")


def build(seed: int = 20261230, scale: float = 1.0, langs=LANGS, tool: bool = False) -> tuple[list, dict]:
    from ...evalguard import EvalGuard
    from ...langs import SYSTEM_ML
    guard = EvalGuard()
    g = Gen13(seed)
    g.rng = g.voice.rng = random.Random(seed + (7 if tool else 0))
    g.tool = tool
    rows, seen, dropped, replies = [], set(), Counter(), Counter()
    for old in ("rel10_20261227.jsonl", "rel11_20261228.jsonl", "rel12_20261229.jsonl"):
        p = ROOT / "data" / "sft_v12" / old
        if p.exists():
            seen.update(json.dumps(json.loads(line)["messages"], ensure_ascii=False) for line in p.open(encoding="utf-8"))
    plan = {"tool": 90, "arith_fact": 60, "arith2": 40} if tool else PLAN
    for lang in langs:
        for kind, n in plan.items():
            w = LANG_WEIGHT.get(lang, {})
            n = KO_CAT if kind == "ko_cat" and lang == "ko" else n
            want, got, tries = int(round(n * scale * w.get(kind, w.get("*", 1.0)))), 0, 0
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
                answers = [m["content"] for m in d.msgs if m["role"] == "assistant"]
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
                r = {"messages": d.msgs, "source": "rel13-tool" if tool else SOURCE[kind], "group": "r13-" + hashlib.sha1(key.encode()).hexdigest()[:20],
                     "lang": lang, "context": None, "category": "arithmetic" if kind.startswith("arith") else "rel13_" + kind,
                     "situation": kind, "tones": [t for t, _ in tones], "origin": "generated", "generator": GENERATOR, "license": LICENSE,
                     "checked": {"arith_fact": "arith", "arith2": "arith", "tool": "calc_tool", "code_fn": "code_exec",
                                 "code_read": "code_run", "code_err": "code_run"}.get(kind, "rel13:tone+form+language+identity+eval"),
                     "system": SYSTEM_ML[lang]}
                if d.reply_lang and d.reply_lang != lang:
                    r["reply_lang"] = d.reply_lang
                rows.append(r)
            if got < want:
                dropped[f"short:{lang}:{kind}"] = want - got
    n_ans = sum(replies.values())
    top = replies.most_common(6)
    return rows, {"rows": len(rows), "by_kind": dict(Counter(r["situation"] for r in rows)), "by_source": dict(Counter(r["source"] for r in rows)),
                  "by_lang": dict(Counter(r["lang"] for r in rows)), "turn_tones": dict(Counter(t for r in rows for t in r["tones"])),
                  "replies": n_ans, "unique_replies": round(len(replies) / max(1, n_ans), 3),
                  "top6_reply_share": round(sum(c for _, c in top) / max(1, n_ans), 4), "reply_cap": REPLY_CAP,
                  "dropped": dict(dropped.most_common()), **voice_stats(rows)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--tool", action="store_true", help="the tool-intent set (REL13T)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--langs", default=",".join(LANGS))
    a = ap.parse_args(argv)
    rows, st = build(scale=a.scale, langs=a.langs.split(","), tool=a.tool)
    if a.write:
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        p = Path(a.out or (OUT_TOOL if a.tool else OUT))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(data, encoding="utf-8")
        st["sha256"] = hashlib.sha256(data.encode()).hexdigest()
        p.with_suffix(".stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
