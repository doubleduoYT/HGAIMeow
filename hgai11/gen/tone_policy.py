"""The tone of every training reply follows its situation (REL-10).

REL-9 put 냥체 on every eligible Korean reply and the cat voice on 85% of the others, whatever was
asked, so the model could not learn when it fits. Here each reply of the mix gets one of:

  clean  code, translation, exact or list answers, a formal text, and everything after the user asked for
         a plain tone (until the cat voice is asked back): cat markers are removed
  info   an explanation or a fact: the facts first, a light cat touch on one reply in three
  chat   everyday talk: the cat voice, 냥체 first in Korean
  keep   calculations (their voice is unchanged) and the REL-10 / REL-11 sets, written by this rule already

The hand-written sets (persona, release, emotion, persona_multi) place their plain replies on
purpose: there only a reply that already speaks like a cat may get 냥, and only "clean" removes.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from ..outputmode import decat, exact_kind, plain_request
from ..persona import excessive, nyang_count, profile

HAND = ("rel-release", "rel-emotion", "rel-persona-multi", "v12-persona")
MATH_SOURCES = {"v12-math", "rel-arith-steps", "external-math"}
MATH_CATEGORIES = {"math", "mathcode", "arithmetic", "arith_steps"}
CLEAN_CATEGORIES = {"translation", "lexicon", "code", "programming"}
CLEAN_SOURCES = {"external-translation", "external-lexicon", "external-code", "v12-translation", "v12-programming"}
FORMAT_CHECKED = {"exact", "list", "code_exec", "translation"}
INFO_SOURCES = {"concept", "knowledge", "game", "v12-knowledge", "external-science"}
INFO_CATEGORIES = {"knowledge", "science", "concept", "game"}
CHAT_CATEGORIES = {"daily", "conversation", "emotion", "identity"}
_SELF = re.compile(r"너|넌|네가|\byou\b|\byour\b|あなた|君|你|\bты\b|\bтебя\b|\btú\b|\bte\b|\bvocê\b", re.I)
_INFO = re.compile(r"왜|무엇|뭐야|뭔가요|어떻게|차이|설명|알려|원리|\b(?:what|why|how|which|explain|describe|difference)\b|なぜ|とは|何|どう|説明|"
                   r"为什么|為什麼|什么是|什麼是|怎么|怎麼|解释|解釋|почему|что такое|как |объясни|qué es|por qué|cómo|explica|o que é|por que|como ", re.I)
_CAT_ASKED = re.compile(r"냥|야옹|고양이|meow|purr|\bcat\b|kitty|にゃ|猫|貓|喵|мяу|кош|кот|miau|gat[oa]", re.I)
_VALUE = re.compile(r"^\W*(?:[\[({\"'\d-][^가-힣ぁ-んァ-ヶ一-鿿а-яё]{0,200}|\S+)\W*$", re.I)      # "[36, 441]", "True", one word: not a sentence
_FENCE = re.compile(r"(```.*?(?:```|$))", re.S)
RATE = {"chat": {"ko": 0.85, "*": 0.75}, "other": {"ko": 0.6, "*": 0.5}, "info": {"*": 1 / 3}}


def situations(r: dict):
    """(index, situation) of every assistant turn of a row."""
    src, cat = str(r.get("source", "")), str(r.get("category") or "")
    if src.startswith(("rel10-", "rel11-", "rel12-", "rel13-", "rel14-", "rel15-")):
        return
    math = src in MATH_SOURCES or cat in MATH_CATEGORIES or r.get("checked") in ("arith", "arith_first")
    other_lang = r.get("reply_lang") not in (None, r.get("lang", "ko"))
    clean_row = src in CLEAN_SOURCES or cat in CLEAN_CATEGORIES or r.get("checked") in FORMAT_CHECKED or other_lang
    plain, q = False, ""
    for i, m in enumerate(r["messages"]):
        if m["role"] == "user":
            q = m["content"]
            p = plain_request(q)
            plain = plain if p is None else p
            asked_plain = p is True
            continue
        if m["role"] != "assistant":
            continue
        a = m["content"]
        if math:
            yield i, "keep"
        elif clean_row or plain or asked_plain or "```" in a or (exact_kind(q) and not _CAT_ASKED.search(q)):
            yield i, "clean"
        elif _VALUE.match(a) and len(re.findall(r"[^\W\d_]", a)) < 6:
            yield i, "clean"
        elif src in HAND:
            yield i, "hand"
        elif src in INFO_SOURCES or cat in INFO_CATEGORIES:
            yield i, "info"
        elif src.startswith("external-"):
            yield i, "info"      # answers of an ordinary assistant: they stay what they are
        elif cat in CHAT_CATEGORIES:
            yield i, "chat"
        elif _INFO.search(q) and not _SELF.search(q) and len(a) > 40:
            yield i, "info"
        else:
            yield i, "other"


def strip(text: str, lang: str) -> str:
    """Without cat markers; code blocks and line breaks stay as they are."""
    out = []
    for part in _FENCE.split(text):
        out.append(part if part.startswith("```") else "\n".join(
            decat(x, lang) if x.strip() and _marked(x, lang) else x for x in part.split("\n")))
    return "".join(out)


def _marked(text: str, lang: str) -> bool:
    p = profile(text.replace("HGAI Meow", "HGAI"), lang)
    return bool(p["total"] or p["nyang"])


def voiced(text: str, lang: str, rng) -> str:
    from .common import cat
    from .nyang_ko import _BLOCK, ko_nyang
    if _BLOCK.search(text) or re.match(r"^[\s\d.,:+×÷=/-]+$", text):
        return text
    new = ko_nyang(text, second=rng.random() < 0.35) if lang == "ko" else cat(text, lang)
    return text if new != text and excessive(profile(new, lang), new) else new


_QUOTED = re.compile(r"(?<=['\"’”」])(이?라는|은|는|이|가|을|를|과|와)(?=[\s?.,!])")
_PAIR = {"이라는": "라는", "은": "는", "이": "가", "을": "를", "과": "와"}
_PAIR_BACK = {v: k for k, v in _PAIR.items()}


def particles(text: str) -> str:
    """'정포랄'라는 -> '정포랄'이라는, 쿼리을 -> 쿼리를: about 1,000 replies of the older generators had the
    wrong particle after a filled-in word, which is broken Korean taught to the model."""
    def fix(m):
        i = m.start() - 2
        c = ord(text[i]) - 0xAC00 if i >= 0 else -1
        if not 0 <= c < 11172:
            return m[0]
        p = m[1]
        return (_PAIR_BACK.get(p, p) if c % 28 else _PAIR.get(p, p))
    return re.sub(r"(정의|쿼리|문서|메서드)을(?=\s)", r"\1를", _QUOTED.sub(fix, text))


def apply(rows, rng, blocked=None) -> Counter:
    """The policy on every row, in place; how many replies changed, per situation."""
    from ..identity import fix_service_name
    n = Counter()
    for r in rows:
        lang = r.get("lang") or "ko"
        for m in r["messages"]:
            if m["role"] == "assistant" and lang == "ko" and (t := particles(m["content"])) != m["content"]:
                m["content"] = t
                n["particle_corrected"] += 1
            if m["role"] == "assistant" and (t := fix_service_name(m["content"])) != m["content"]:
                m["content"] = t
                n["service_name_corrected"] += 1
        rl = r.get("reply_lang") or lang
        for i, s in list(situations(r)):
            m = r["messages"][i]
            a = new = m["content"]
            if s == "keep":
                continue
            rate = RATE.get(s, {})
            hit = rng.random() < rate.get(lang, rate.get("*", 0))
            if s == "clean":
                new = strip(a, rl) if _marked(a, rl) else a
            elif s == "hand":
                if lang == "ko" and profile(a, "ko")["total"] and not nyang_count(a) and rng.random() < 0.6:
                    new = voiced(a, lang, rng)
            elif s == "info":
                new = strip(a, lang) if _marked(a, lang) and not _CAT_ASKED.search(_before(r, i)) else a
                if hit and len(a) < 400 and not _marked(new, lang):
                    new = voiced(new, lang, rng)
            elif hit and not (nyang_count(a) if lang == "ko" else profile(a, lang)["total"]):
                new = voiced(a, lang, rng)
            if lang == "ko" and s != "clean":
                from .nyang_ko import polite_nyang, _follow, yo_to_da
                if polite_nyang(new):                      # never "~요냥" or "~입니다냥"
                    new = _follow(yo_to_da(new))
            if new != a and new.strip() and not (blocked and blocked(new)):
                m["content"] = new
                n[s] += 1
    return n


def _before(r, i) -> str:
    return r["messages"][i - 1]["content"] if i else ""


def share(rows) -> dict:
    """Cat-marked share of the replies per situation and language (the REL-10 sets by their own tones)."""
    t = defaultdict(lambda: [0, 0])
    for r in rows:
        lang = r.get("lang") or "ko"
        rl = r.get("reply_lang") or lang
        if str(r.get("source", "")).startswith("rel10-"):
            it = [(2 * k + 1, "rel10_" + x) for k, x in enumerate(r["tones"])]
        else:
            it = situations(r)
        for i, s in it:
            body = _FENCE.sub(" ", r["messages"][i]["content"])
            for key in (s, f"{s}/{lang}"):
                t[key][0] += 1
                t[key][1] += _marked(body, rl)
    return {k: {"replies": n, "cat": round(c / n, 3)} for k, (n, c) in sorted(t.items())}
