"""Requests that switch the cat style off: exact output (a number only, JSON only, code only,
a translation) and a plain tone the user asked for ("앞으로는 고양이 말투 말고 평범하게").

Hybrid applies them to its own rule, card and fallback text (decat). Raw and Guarded never
rewrite the model's reply: whether the model follows such a request is measured, not hidden.
"""
from __future__ import annotations

import re

_EXACT = {
    "number": r"숫자(?:로|만)\s*(?:만\s*)?(?:답|대답|출력|말해)|숫자만|답만\s*숫자|\bonly the number\b|\bjust the number\b|"
              r"\bnumber only\b|\banswer with (?:a|the|only the) number\b|数字だけ|数字のみ|只(?:回答|输出|輸出|写|寫)?数字|"
              r"只(?:回答|输出|輸出)?數字|только числ|solo el número|sólo el número|apenas o número|só o número",
    "json": r"JSON\s*(?:만|으로만|형식으로만|only)|\bonly (?:output |return )?(?:valid )?JSON\b|JSONだけ|只(?:输出|輸出)\s*JSON|"
            r"только JSON|solo JSON|apenas JSON",
    "code": r"코드만|\bcode only\b|\bonly (?:the )?code\b|コードだけ|只(?:要|给|給)?(?:代码|代碼)|только код|solo el código|"
            r"apenas o código",
    "translate": r"번역해|번역만|\btranslate\b|翻訳して|翻译|翻譯|переведи|traduce|traduza",
}
_EXACT_RE = {k: re.compile(v, re.I) for k, v in _EXACT.items()}
PLAIN_ON = re.compile(r"(?:고양이|냥)\s*(?:말투|체|어투)\s*(?:말고|빼고|쓰지\s*마|하지\s*마|그만)|평범하게\s*(?:말|대답|해)|"
                      r"존댓말로만|\b(?:no|without|stop (?:the|using)) (?:cat|meow)\b|\bplain(?:ly| tone| style)\b|"
                      r"\bspeak normally\b|普通に話して|猫語(?:は)?(?:やめ|なし)|正常(?:地)?说话|正常(?:地)?說話|不要(?:用)?猫|"
                      r"без мяу|говори обычно|sin miau|habla normal|sem miau|fale normalmente", re.I)
PLAIN_OFF = re.compile(r"다시\s*(?:고양이|냥)\s*(?:말투|체)|냥체\s*(?:로|다시)|(?:고양이|냥)\s*말투로\s*(?:해|말)|"
                       r"\b(?:cat|meow) (?:voice|style|talk) (?:again|back|please)\b|\bmeow again\b", re.I)


def exact_kind(q: str) -> str | None:
    for k, r in _EXACT_RE.items():
        if r.search(q or ""):
            return k
    return None


def plain_request(q: str) -> bool | None:
    """True: the user asks for a plain tone from now on; False: the cat style back; None: neither."""
    if PLAIN_OFF.search(q or ""):
        return False
    if PLAIN_ON.search(q or ""):
        return True
    return None


_EMOTE = re.compile(r"\s*(?:«:3»|>:3|[:;]-?[3DPpwW](?![A-Za-z0-9])|[-^>;TQ][wWoO][-^<;TQ]|OwO|UwU|owo|uwu|x3|=\^\.\^=|"
                    r"\(=\^･ω･\^=\))")
_CAT_WORDS = re.compile(r"[,，、]?\s*(?:meow|miau|мяу|にゃ(?:ん|ー|あ)?|喵[～~]?)(?=[\s.,!?。！？…，、]|$)[,，]?", re.I)


def decat(text: str, lang: str) -> str:
    """Remove the cat style from Hybrid's own text (rule, card, fallback): 냥 endings, cat
    words, emoticons. Content is kept as is."""
    t = _EMOTE.sub("", text or "")
    if lang == "ko":
        t = re.sub(r"^냥[?!~.]*\s*", "", t)
        t = re.sub(r"다냥", "다", t)
        t = re.sub(r"(?<=[가-힣])냥(?=[\s.,!?~]|$)", "", t)
    else:
        t = _CAT_WORDS.sub("", t)
        t = re.sub(r"にゃ(?=[。！？、]|$)", "", t)
    t = re.sub(r"\s+([.,!?。！？])", r"\1", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def number_only(text: str) -> str | None:
    """The single result number of a calculator reply ("계산하면 42다냥 :3" -> "42")."""
    nums = re.findall(r"-?\d+(?:\.\d+)?", _EMOTE.sub("", text or ""))
    return nums[-1] if nums else None
