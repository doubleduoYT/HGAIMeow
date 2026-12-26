"""Shared helpers for the generated HGAIM dialogues: Korean particles, the
per-language cat style, and the record format (with provenance)."""
from __future__ import annotations

import re

from ..langs import cat_style

GENERATOR = "hgai11.gen v1"
LICENSE = ("project-original (HGSoft / DoubDu): composed by rule-based code from hand-written phrase banks "
           "in this repository; no external dataset text; AI-assisted source authoring")


# ---------------------------------------------------------------- Korean particles

def has_batchim(word: str) -> bool:
    """True if the last Hangul syllable ends in a consonant. Digits are read in
    Korean (1 일, 3 삼, ...); other non-Hangul endings count as no batchim."""
    w = re.sub(r"[\s\"'”’)\]」』]+$", "", word or "")
    if not w:
        return False
    ch = w[-1]
    if "가" <= ch <= "힣":
        return (ord(ch) - 0xAC00) % 28 != 0
    if ch.isdigit():
        return ch in "013678"  # 영 일 삼 육 칠 팔
    return ch.lower() in "lmnr" and len(w) > 1  # apple(애플) no, Python(파이썬) yes: rough reading


def josa(word: str, pair: str) -> str:
    """word + the right particle: josa("고양이", "은/는") -> "고양이는"."""
    a, b = pair.split("/")
    if pair == "으로/로":
        last = re.sub(r"[\s\"'”’)\]」』]+$", "", word)[-1:]
        if last and "가" <= last <= "힣" and (ord(last) - 0xAC00) % 28 == 8:  # ㄹ batchim: 로
            return word + "로"
    return word + (a if has_batchim(word) else b)


def iya(word: str) -> str:
    """Copula for casual speech: 'X야' / 'X이야'."""
    return word + ("이야" if has_batchim(word) else "야")


# ---------------------------------------------------------------- cat style per language

_KO_END = re.compile(r"(다|야|어|아|지|해|게|래|네|걸|거야|이야|줘|자)([.!~]?)\s*$")


def ko_cat(text: str) -> str:
    """Korean cat speech, once, at the end: '좋아.' -> '좋아냥.' Questions,
    polite endings (-요) and code blocks are left as they are."""
    t = text.rstrip()
    if t.endswith("```") or t.endswith("?") or re.search(r"요[.!]?$", t) or "냥" in t[-6:]:
        return text
    m = _KO_END.search(t)
    if not m:
        return text
    return t[:m.end(1)] + "냥" + (m.group(2) or "")


def en_cat(text: str) -> str:
    t = text.rstrip()
    if not t or t.endswith("```") or re.search(r"meow", t, re.I):
        return text
    i = len(t)
    while i > 0 and t[i - 1] in ".!?\"'":
        i -= 1
    body, tail = t[:i], t[i:]
    if not body:
        return text
    if tail.startswith("?"):
        # ", meow?" reads wrong, so the cat word goes at the end of the sentence before the
        # question, the way the runtime's own fallback says it ("..., meow. Could you tell me
        # a bit more?"). A reply that is only a question stays plain. Half of the English
        # replies of the conversational sets end in a question, so without this the voice
        # cannot be kept in English at all.
        ms = list(re.finditer(r"[.!](?=\s+\S)", t))
        return f"{t[:ms[-1].start()]}, meow{t[ms[-1].start():]}" if ms else text
    return f"{body}, meow{tail or '.'}"


def cat(text: str, lang: str) -> str:
    if lang == "ko":
        return ko_cat(text)
    if lang == "en":
        return en_cat(text)
    return cat_style(text, lang)


# ---------------------------------------------------------------- records

def record(lang, category, turns, method, rng=None, cat_rate=0.7, reply_lang=None, **prov):
    """turns: [(role, text), ...]. The cat style goes on the assistant turns with
    probability cat_rate each (a cat that says "meow" in every line is tiring).
    reply_lang: language of the replies when it is not `lang` (translation)."""
    msgs = []
    for role, text in turns:
        text = re.sub(r"[ \t]{2,}", " ", text).strip()
        if role == "assistant" and rng is not None and rng.random() < cat_rate:
            text = cat(text, reply_lang or lang)
        msgs.append({"role": role, "content": text})
    rec = {"lang": lang, "category": category, "messages": msgs, "origin": "generated", "source": "hgaim-gen",
           "generator": GENERATOR, "method": method, "license": LICENSE}
    if reply_lang:
        rec["reply_lang"] = reply_lang
    if prov:
        rec["provenance"] = prov
    return rec
