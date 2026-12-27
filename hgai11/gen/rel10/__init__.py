"""REL-10 SFT data: the tone that fits the situation, in 8 languages.

    python -m hgai11.gen.rel10 --write    # data/sft_v12/rel10_20261227.jsonl (+ .stats.json)
    python -m hgai11.gen.rel10 --stats

REL-9 taught 냥체 by putting it on every reply, and the model then used it where it does not belong.
Here the same content appears in several situations and only the situation decides the tone:

- everyday talk            cat voice in varied forms (냥체, sounds, purring, actions, emoticons)
- a technical or factual question   the facts first, at most one light cat expression
- code, translation, formal text, a polite rewrite   none
- the user asks for a plain or formal tone   none, until the cat voice is asked back
- the user asks for more cat       the cat voice, also on an explanation

and the tone changes inside a conversation (chat -> task -> chat). Two more sets: the relations of
HGAIM, HGAI, HGSoft, HG Company and DoubDu, and details the user gave earlier (one of two, after other
topics). The texts are the hand-written banks next to this file (`ko|en|ja|zh-Hans|ru|es|pt`; the
zh-Hant cells in zh_hant.json were converted from zh-Hans). Each reply is checked on its own and
against the rule of its situation; every user turn passes EvalGuard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "data" / "sft_v12" / "rel10_20261227.jsonl"
GENERATOR = "hgai11.gen.rel10 v1"
LICENSE = ("project-original (HGSoft / DoubDu): composed by rule-based code from hand-written banks in this "
           "repository (hgai11/gen/rel10); no external dataset text; AI-assisted source authoring")
COLS = ("ko", "en", "ja", "zh-Hans", "ru", "es", "pt")
LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")
FEELING = {"tired": ("sleepy", "comfort"), "compliment": ("joy", "content"), "thanks": ("content", "joy")}
CODE_NAME = {"py": {"ko": "파이썬", "en": "Python"}, "js": {"ko": "자바스크립트", "en": "JavaScript"},
             "sh": {"ko": "리눅스", "en": "Linux"}, "sql": {"en": "SQL"}, "html": {"en": "HTML"}, "css": {"en": "CSS"}}
NAME = "Mеоw"   # stands for the Meow of the name "HGAI Meow" (Cyrillic е and о) while the voice is put on
FENCE = {"py": "python", "js": "javascript", "sh": "bash", "sql": "sql", "html": "html", "css": "css"}
# dialogues per language and recipe
PLAN = {"chat": 420, "chat_plain": 130, "chat_switch": 110, "chat_interrupt": 90, "cat_more": 60,
        "explain": 200, "explain_plain": 170, "explain_formal": 130, "explain_cat": 100, "explain_multi": 130,
        "mixed": 330, "context": 330,
        "code": 130, "translate": 330, "formal": 150, "rewrite": 80,
        "identity": 170, "identity_multi": 130, "identity_plain": 50}
SOURCE = {**{k: "rel10-tone" for k in PLAN}, **{k: "rel10-task" for k in ("code", "translate", "formal", "rewrite")},
          **{k: "rel10-identity" for k in PLAN if k.startswith("identity")}}


@lru_cache(None)
def _zh_hant() -> dict:
    return json.loads((HERE / "zh_hant.json").read_text(encoding="utf-8"))


def _cells(line: str) -> dict:
    c = line.split("|")
    if len(c) != len(COLS):
        raise ValueError(f"{len(c)} columns: {line[:80]}")
    d = dict(zip(COLS, (x.replace("\\n", "\n").strip() for x in c)))
    d["zh-Hant"] = _zh_hant()[c[3]].replace("\\n", "\n").strip()
    return d


def _blocks(name: str) -> list[tuple[str, list[str]]]:
    out = []
    for line in (HERE / f"{name}.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("# ") and "|" not in line:
            out.append((line[2:].strip(), []))
        elif line.strip():
            out[-1][1].append(line) if out else out.append(("", [line]))
    return out


@lru_cache(None)
def banks() -> dict:
    b = {k: {n: [_cells(x) for x in ls] for n, ls in _blocks(k)} for k in ("phrases", "inline", "slots", "extra", "rewrite")}
    b["chat"] = [(n, [_cells(x) for x in ls]) for n, ls in _blocks("chat")]
    b["explain"] = [(n, [_cells(x) for x in ls[:3]], ls[3].strip()) for n, ls in _blocks("explain")]
    b["formal"] = [(n, [_cells(x) for x in ls]) for n, ls in _blocks("formal")]
    b["words"] = [_cells(x) for _, ls in _blocks("words") for x in ls]
    code = _blocks("code")
    b["lead"] = [_cells(x) for n, ls in code if n == "LEAD" for x in ls]
    b["code"] = [(n, _cells(ls[0]), "\n".join(ls[1:-1]).replace("\\n", "\n"), ls[-1]) for n, ls in code if n != "LEAD"]
    for k in ("identity", "context"):
        b[k] = []
        for n, ls in _blocks(k):
            d = defaultdict(list)
            for x in ls:
                d[x[0]].append(_cells(x[2:]))
            b[k].append((n, dict(d)))
    return b


# ------------------------------------------------------------------ rendering

def ko_fill(tpl: str, x: str) -> str:
    """{x} with the Korean particle the word needs."""
    from ..common import has_batchim, josa
    b = has_batchim(x)
    for a, c in (("이야", "야"), ("이라고", "라고"), ("이라니", "라니"), ("이구나", "구나"), ("이잖아", "잖아")):
        tpl = re.sub(r"\{x\}(?:%s|%s)" % (a, c), "{x}" + (a if b else c), tpl)
    tpl = re.sub(r"\{x\}으?로(?=\s)", lambda m: josa(x, "으로/로"), tpl)
    for a, c in (("은", "는"), ("을", "를"), ("이", "가")):
        tpl = re.sub(r"\{x\}(?:%s|%s)(?=\s)" % (a, c), "{x}" + (a if b else c), tpl)
    return tpl.replace("{x}", x)


def code_ask(tpl: str, name: str, lang: str) -> str:
    if lang == "ko":
        from ..common import josa
        tpl = re.sub(r"\{L\}으?로(?=\s)", lambda m: josa(name, "으로/로"), tpl)
    return tpl.replace("{L}", name)


def fill(tpl: str, x: str, lang: str) -> str:
    t = ko_fill(tpl, x) if lang == "ko" else tpl.replace("{x}", x)
    if lang in ("en", "ru", "es", "pt"):
        t = re.sub(r"^([¡¿«]?)(\w)", lambda m: m.group(1) + m.group(2).upper(), t)
    return t


def yours(x: str, lang: str) -> str:
    """"call my mom" said back to the user: "call your mom"."""
    for a, b in {"en": (("my", "your"),), "es": (("mi", "tu"),), "pt": (("minha", "sua"), ("meu", "seu"))}.get(lang, ()):
        x = re.sub(rf"\b{a}\b", b, x)
    return x


def ask(tpl: str, q: str, lang: str) -> str:
    """A question inside a carrier ("By the way, what does ...")."""
    head = tpl.split("{q}")[0]
    if head.endswith((", ", "，", "、")) and lang in ("en", "ru", "es", "pt") and not re.match(r"[A-Z]{2}|I\b|I'", q):
        q = re.sub(r"^([¿¡]?)(\w)", lambda m: m.group(1) + m.group(2).lower(), q)
    if tpl.startswith("{q}") and len(tpl) > 3 and not re.search(r"[.!?。！？]$", q):
        q += {"ja": "。", "zh-Hans": "。", "zh-Hant": "。"}.get(lang, ".")
    return tpl.replace("{q}", q)


class Voice:
    """Puts the cat voice on a neutral reply, a different way each time."""

    def __init__(self, rng):
        self.rng, self.used = rng, defaultdict(Counter)

    def cat(self, core: str, lang: str, feeling: str, avoid: set) -> str:
        from ...persona import excessive, find_markers, profile
        from ..common import cat
        from ..nyang_ko import ko_nyang, polite_nyang
        from ..persona import dress
        rng = self.rng
        if "```" in core or "\n" in core:
            raise ValueError("a block takes no cat voice")
        feeling = rng.choice(FEELING.get(feeling, (feeling,)))
        core = core.replace("Meow", NAME)
        for n in range(12):
            mode = rng.choices(("end", "dress", "both"), (30, 30, 40) if lang == "ko" else (25, 40, 35))[0]
            t = core
            if mode != "dress":
                t = ko_nyang(core, second=rng.random() < 0.4) if lang == "ko" else cat(core, lang)
            if mode != "end" or t == core:
                t, _ = dress(t, lang, feeling, "warm" if n < 6 else "light", rng, self.used[lang], avoid)
            p = profile(t, lang)
            if p["total"] and not excessive(p, t) and not polite_nyang(t) and not repeats(t):
                avoid.update(m for m, k, _ in find_markers(t, lang) if k != "ending" and m not in ("냥", "にゃ", "喵", "meow", "мяу", "miau"))
                return t.replace(NAME, "Meow")
        raise Reject("voice")

    def light(self, core: str, lang: str, feeling: str, avoid: set) -> str:
        """Facts first: two of three explanations carry nothing, the third one small touch."""
        from ...persona import excessive, profile
        from ..common import cat
        from ..nyang_ko import ko_nyang
        r = self.rng.random()
        if r < 0.62 or "\n" in core:
            return core
        core = core.replace("Meow", NAME)
        t = (ko_nyang(core) if lang == "ko" else cat(core, lang)) if r < 0.87 else core + " " + self.rng.choice((":3", "«:3»", ":3", "OwO"))
        p = profile(t, lang)
        return (core if excessive(p, t) or p["total"] > 1 else t).replace(NAME, "Meow")


class Reject(Exception):
    pass


def repeats(t: str) -> bool:
    from ...checks import repetition_reasons
    return bool(repetition_reasons(t))


class Dialogue:
    def __init__(self, g, lang):
        self.g, self.lang, self.msgs, self.tones, self.avoid, self.reply_lang = g, lang, [], [], set(), None

    def add(self, q: str, a: str, tone: str, feeling: str = "content", lang: str | None = None):
        v = self.g.voice
        if tone == "cat":
            a = v.cat(a, self.lang, feeling, self.avoid)
        elif tone == "light":
            a = v.light(a, self.lang, feeling, self.avoid)
        self.msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        self.tones.append((tone, lang or self.lang))
        return self


# ------------------------------------------------------------------ recipes

class Gen:
    def __init__(self, seed=20261227):
        self.rng = random.Random(seed)
        self.voice = Voice(self.rng)
        self.b = banks()

    def pick(self, bank, name, lang):
        return self.rng.choice(self.b[bank][name])[lang]

    def scene(self, lang, feelings=None):
        return self.rng.choice([(f, [c[lang] for c in ls]) for f, ls in self.b["chat"] if not feelings or f in feelings])

    def explain_item(self, lang, formal=False):
        _, (q1, q2, a), ko_formal = self.rng.choice(self.b["explain"])
        return self.rng.choice((q1, q2))[lang], ko_formal if formal and lang == "ko" else a[lang]

    def task(self, d, lang, kind=None):
        """One task turn, always without the cat voice (an explanation: light)."""
        rng = self.rng
        kind = kind or rng.choice(("code", "translate", "formal", "explain", "rewrite", "explain"))
        bridge = self.pick("extra", "bridge", lang) if d.msgs and kind in ("explain", "code") else "{q}"
        if kind == "explain":
            q, a = self.explain_item(lang)
            return d.add(ask(bridge, q, lang), a, "light", "curious")
        if kind == "code":
            name, q, code, _ = rng.choice(self.b["code"])
            k = name.split()[0]
            ln = CODE_NAME[k].get(lang) or CODE_NAME[k]["en"]
            lead = rng.choice(self.b["lead"])[lang]
            return d.add(ask(bridge, code_ask(q[lang], ln, lang), lang), f"{lead}\n```{FENCE[k]}\n{code}\n```", "none")
        if kind == "formal":
            q, a = self.rng.choice(self.b["formal"])[1]
            i, j = rng.randrange(5), rng.randrange(5)
            f = lambda s: (s[lang].replace("{dayn}", self.b["slots"]["dayn"][i][lang]).replace("{day}", self.b["slots"]["day"][i][lang])
                           .replace("{time}", self.b["slots"]["time"][j][lang]))
            return d.add(f(q), cap_sentences(f(a), lang), "none")
        if kind == "rewrite":
            ps = self.b["rewrite"]["pairs"]
            i = rng.randrange(len(ps) // 2)
            return d.add(self.pick("rewrite", "ask", lang).replace("{s}", ps[2 * i][lang]), ps[2 * i + 1][lang], "none")
        return self.translation(d, lang)

    def translation(self, d, lang):
        from ...translate import CHINESE_NAMES, LANG_NAME, translate_request
        rng = self.rng
        tgt = rng.choices([x for x in LANGS if x != lang],
                          [3 if x in ("ko", "en") else 1 for x in LANGS if x != lang])[0]
        r = rng.random()
        if r < 0.3:
            pair = rng.choice(self.b["words"])
        else:   # the user lines of the chat scenes say the same thing in every language
            pair = rng.choice([ls[i] for _, ls in self.b["chat"] for i in (0, 3) if "김밥" not in ls[i]["ko"]])
        # the text to translate is in the user's language, or (one in four) comes from another one into it
        src, out = (tgt, lang) if rng.random() < 0.25 else (lang, tgt)
        s, a = pair[src], pair[out]
        if rng.random() < 0.6:
            q = translate_request(s, lang, out, rng)
        else:
            quote = {"en": '"%s"', "ko": "'%s'", "ja": "「%s」", "zh-Hans": "“%s”", "zh-Hant": "「%s」"}.get(lang, "«%s»")
            name = LANG_NAME[lang][out]
            if out.startswith("zh-"):
                name = CHINESE_NAMES[lang][int(out == "zh-Hant")]
            t0, t1 = name if lang == "ru" else (name, name)
            q = self.pick("extra", "tr", lang).replace("{s}", quote % s).replace("{T0}", t0).replace("{T1}", t1).replace("{T}", t0)
        d.reply_lang = out if not d.msgs else None
        if lang == "ko":
            q = re.sub(r"([가-힣]+어(?: 간체| 번체)?)으로", r"\1로", q)
        return d.add(q, a, "none", lang=out)

    def plain_on(self, d, lang, formal=False):
        k = "formal" if formal else "plain"
        return d.add(self.pick("phrases", k + "_on", lang), self.pick("phrases", k + "_ack", lang), "none")

    def cat_back(self, d, lang):
        return d.add(self.pick("phrases", "cat_back", lang), self.pick("phrases", "cat_ack", lang), "cat", "joy")

    def make(self, kind, lang):
        rng, d = self.rng, Dialogue(self, lang)
        if kind == "chat":
            f, (u1, r1, r1b, u2, r2) = self.scene(lang)
            d.add(u1, rng.choice((r1, r1b)), "cat", f)
            if rng.random() < 0.65:
                d.add(u2, r2, "cat", f)
        elif kind == "chat_plain":
            f, (u1, r1, r1b, u2, r2) = self.scene(lang)
            self.plain_on(d, lang).add(u1, rng.choice((r1, r1b)), "none")
            if rng.random() < 0.6:
                d.add(u2, r2, "none")
            if rng.random() < 0.55:
                self.cat_back(d, lang)
                if len(d.msgs) < 8:
                    f, s = self.scene(lang)
                    d.add(s[0], rng.choice(s[1:3]), "cat", f)
        elif kind == "chat_switch":
            f, s = self.scene(lang)
            d.add(s[0], rng.choice(s[1:3]), "cat", f)
            f2, s2 = self.scene(lang)
            if s2[0] == s[0]:
                raise Reject("same_scene")
            d.add(s2[0], rng.choice(s2[1:3]), "cat", f2).add(s2[3], s2[4], "cat", f2)
        elif kind == "chat_interrupt":
            f, (u1, r1, r1b, u2, r2) = self.scene(lang)
            d.add(u1, rng.choice((r1, r1b)), "cat", f)
            self.plain_on(d, lang).add(u2, r2, "none")
        elif kind == "cat_more":
            if rng.random() < 0.5:
                f, s = self.scene(lang)
                d.add(s[0], rng.choice(s[1:3]), "cat", f)
            d.add(self.pick("phrases", "more_cat", lang), self.pick("phrases", "more_ack", lang), "cat", rng.choice(("playful", "content", "joy")))
        elif kind == "explain":
            self.task(d, lang, "explain")
        elif kind in ("explain_plain", "explain_formal", "explain_cat"):
            k = kind.split("_")[1]
            q, a = self.explain_item(lang, formal=k == "formal")
            if k != "cat" and rng.random() < 0.4:
                self.plain_on(d, lang, k == "formal").add(q, a, "none")
            else:
                d.add(ask(self.pick("inline", k, lang), q, lang), a, "cat" if k == "cat" else "none", "curious")
        elif kind == "explain_multi":     # cat chat, serious stretch, and back
            formal = rng.random() < 0.4
            self.plain_on(d, lang, formal)
            for _ in range(rng.choice((1, 2))):
                q, a = self.explain_item(lang, formal)
                if any(m["content"] == a for m in d.msgs):
                    raise Reject("same_topic")
                d.add(q, a, "none")
            self.cat_back(d, lang)
        elif kind == "mixed":
            f, s = self.scene(lang)
            d.add(s[0], rng.choice(s[1:3]), "cat", f)
            self.task(d, lang)
            d.add(self.pick("extra", "thanks", lang), self.pick("extra", "thanks_reply", lang), "cat", rng.choice(("content", "joy")))
            if rng.random() < 0.3:
                self.task(d, lang)
        elif kind in ("code", "translate", "formal", "rewrite"):
            self.task(d, lang, kind)
            r = rng.random()
            if r < 0.25:
                d.add(self.pick("extra", "thanks", lang), self.pick("extra", "thanks_reply", lang), "cat", "content")
            elif r < 0.4 and kind in ("code", "translate"):
                self.task(d, lang, kind)
                if d.msgs[0] == d.msgs[2]:
                    raise Reject("same_task")
        elif kind == "context":
            self.context(d, lang)
        else:
            self.identity(d, lang, kind)
        return d

    def context(self, d, lang):
        rng = self.rng
        facts = rng.sample(self.b["context"], 2 if rng.random() < 0.55 else 1)
        plain = rng.random() < 0.15
        tone = "none" if plain else "cat"
        if plain:
            self.plain_on(d, lang)
        xs = []
        for n, t in facts:
            x = rng.choice(t["X"][0][lang].split(";"))
            xs.append(x)
            d.add(fill(t["S"][0][lang], x, lang), fill(t["R"][0][lang], x, lang), tone, "curious")
        if rng.random() < 0.5 and len(d.msgs) < 6:
            f, s = self.scene(lang)
            d.add(s[0], rng.choice(s[1:3]), tone, f)
        i = rng.randrange(len(facts))
        t = facts[i][1]
        d.add(rng.choice(t["Q"])[lang], fill(t["A"][0][lang], yours(xs[i], lang), lang), tone, "content")

    def identity(self, d, lang, kind):
        rng = self.rng
        n = rng.choice((2, 2, 3)) if kind == "identity_multi" else 1
        plain = kind == "identity_plain"
        if plain and rng.random() < 0.5:
            self.plain_on(d, lang)
            inline = False
        else:
            inline = plain
        if kind == "identity_multi" and rng.random() < 0.3:
            f, s = self.scene(lang, ("greet", "curious", "playful", "joy"))
            d.add(s[0], rng.choice(s[1:3]), "cat", f)
        for _, t in rng.sample(self.b["identity"], n):
            q = rng.choice(t["Q"])[lang]
            d.add(ask(self.pick("inline", "plain", lang), q, lang) if inline else q, rng.choice(t["A"])[lang],
                  "none" if plain else rng.choice(("cat", "cat", "light")), rng.choice(("curious", "content", "playful")))


def cap_sentences(t: str, lang: str) -> str:
    """"в понедельник" at the start of a line of a letter becomes "В понедельник"."""
    if lang not in ("en", "ru", "es", "pt"):
        return t
    return re.sub(r"(^|\n|[.!?] )([a-zа-яё])", lambda m: m.group(1) + m.group(2).upper(), t)


# ------------------------------------------------------------------ checks

_NAMES = re.compile(r"(?<![A-Za-z])(HGAI[A-Za-z]*|Doub[A-Za-z]*|HGS[A-Za-z]*)")
WRONG = re.compile(r"(?i)HGAI(?!M)[^.!?。！？\n]{0,12}(?:회사야|is a company|是公司[^的]|会社だよ)|"
                   r"HGSoft[^.!?。！？\n]{0,6}(?:사람이야|is a person)|DoubDu[^.!?。！？\n]{0,6}(?:회사야|is a company)")


def reason(d: Dialogue, guard) -> str | None:
    from ...checks import FORM_DEFECTS, check_reply
    from ...langs import detect_lang, zh_marked
    from ...outputmode import decat
    from ...persona import excessive, profile
    from ..nyang_ko import nyang_count, polite_nyang
    turns = [(d.msgs[i]["content"], d.msgs[i + 1]["content"]) for i in range(0, len(d.msgs), 2)]
    if len({q for q, _ in turns}) < len(turns) or len({a for _, a in turns}) < len(turns):
        return "repeated_turn"
    for (q, a), (tone, lang) in zip(turns, d.tones):
        if re.search(r"\{\w+\}", q + re.sub(r"```.*?```", " ", a, flags=re.S)):
            return "slot"
        body = re.sub(r"```.*?```", " ", a, flags=re.S).replace("Meow", NAME)
        p = profile(body, lang)
        if tone == "none" and (p["total"] or decat(body, lang) != re.sub(r"\s{2,}", " ", body).strip()):
            return "cat_in_clean"
        if tone == "light" and p["total"] > 1 or tone == "cat" and (not p["total"] or excessive(p, a)):
            return "tone"
        if lang == "ko" and polite_nyang(a) or tone != "cat" and nyang_count(body) > 1:
            return "polite_nyang"
        if "```" not in a:
            if len(a) >= 12 and (detect_lang(a, lang) or lang)[:2] != lang[:2]:
                return "language"
            if lang.startswith("zh") and zh_marked(a) not in (None, lang):
                return "zh_variant"
        if "\n" not in a and lang == d.lang:
            bad = sorted(set(check_reply(q, a, kind="free", lang=lang, finish_reason="stop").reasons) & FORM_DEFECTS)
            if bad:
                return "form:" + bad[0]
        names = {m.group(1) for m in _NAMES.finditer(a)}
        if names - {"HGAIM", "HGAI", "HGSoft", "DoubDu", "Doubleduo"} or WRONG.search(a):
            return "identity"
    r = guard.messages_reason(d.msgs)
    return "eval:" + r if r else None


def build(seed: int = 20261227, scale: float = 1.0, langs=LANGS) -> tuple[list, dict]:
    from ...evalguard import EvalGuard
    from ...evalsets import holdout_eval
    from ...langs import SYSTEM_ML
    guard = EvalGuard()
    held = EvalGuard(texts=[r["prompt"] for r in holdout_eval()], answers=[])
    cache = {}

    class Both:
        @staticmethod
        def messages_reason(ms):
            for m in ms:
                k = (m["role"], m["content"])
                if k not in cache:
                    cache[k] = guard.messages_reason([m]) or held.messages_reason([m])
                if cache[k]:
                    return cache[k]
    g = Gen(seed)
    rows, seen, dropped = [], set(), Counter()
    for lang in langs:
        for kind, n in PLAN.items():
            want, got, tries = int(n * scale), 0, 0
            while got < want and tries < want * 12:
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
                why = reason(d, Both)
                if why:
                    dropped[f"{kind}:{why}"] += 1
                    continue
                got += 1
                r = {"messages": d.msgs, "source": SOURCE[kind], "group": "r10-" + hashlib.sha1(key.encode()).hexdigest()[:20],
                     "lang": lang, "context": None, "category": "rel10_" + kind, "situation": kind, "tones": [t for t, _ in d.tones],
                     "origin": "generated", "generator": GENERATOR, "license": LICENSE,
                     "checked": "rel10:tone+form+language+identity+eval", "system": SYSTEM_ML[lang]}
                if d.reply_lang:
                    r["reply_lang"] = d.reply_lang
                rows.append(r)
            if got < want:
                dropped[f"short:{lang}:{kind}"] = want - got
    return rows, {"rows": len(rows), "by_kind": dict(Counter(r["situation"] for r in rows)), "by_source": dict(Counter(r["source"] for r in rows)),
                  "by_lang": dict(Counter(r["lang"] for r in rows)), "turn_tones": dict(Counter(t for r in rows for t in r["tones"])),
                  "dropped": dict(dropped.most_common()), **voice_stats(rows)}


def voice_stats(rows) -> dict:
    from ...persona import profile
    from ..nyang_ko import nyang_count
    kinds, n, ny, marks = defaultdict(Counter), Counter(), Counter(), defaultdict(Counter)
    for r in rows:
        for i, t in enumerate(r["tones"]):
            if t != "cat":
                continue
            p, a = profile(r["messages"][2 * i + 1]["content"], r["lang"]), r["messages"][2 * i + 1]["content"]
            n[r["lang"]] += 1
            ny[r["lang"]] += bool(nyang_count(a))
            for k in p["kinds"]:
                kinds[r["lang"]][k] += 1
            marks[r["lang"]].update(p["markers"])
    return {"cat_turns": dict(n), "ko_nyang_share": round(ny["ko"] / max(1, n["ko"]), 3),
            "expression_kinds": {k: dict(v.most_common()) for k, v in kinds.items()},
            "distinct_expressions": {k: len(v) for k, v in marks.items()}, "top_expressions": {k: dict(v.most_common(12)) for k, v in marks.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--stats", action="store_true")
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
