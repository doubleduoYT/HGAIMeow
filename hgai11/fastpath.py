"""Fast answers that never wait for the transformer.

On a Raspberry Pi 3B one neural reply costs seconds; a greeting, a bare
project name or keyboard noise must not. Every reply here is a fixed,
reviewed sentence (trace route "rule" or "knowledge"), so diagnostics never
count it as model output.

  meaningless(q)        "aaaa", "ㅁㅁㅁㅁ", "?!?!", "sdfgh"  -> CLARIFY[lang]
  greeting(q, lang)     "안녕!", "hi", "hola", "こんにちは"   -> GREETINGS[lang]
  bare_entity(q)        "HGSoft", "HGAIM", "덥듀"            -> identity intent name
"""
from __future__ import annotations

import re

CLARIFY = {
    "ko": "음, 무슨 뜻인지 잘 모르겠다냥. 조금 더 자세히 말해줄래냥?",
    "en": "Hmm, I couldn't tell what you meant, meow. Could you say a bit more?",
    "ja": "ごめんにゃ、どういう意味かよく分からなかったにゃ。もう少し詳しく教えてくれるかにゃ？",
    "zh-Hans": "抱歉喵，我没太明白你的意思。可以再说详细一点吗？喵",
    "zh-Hant": "抱歉喵，我沒太明白你的意思。可以再說詳細一點嗎？喵",
    "ru": "Мяу, я не совсем поняла, что ты имеешь в виду. Можешь написать подробнее?",
    "es": "Miau, no entendí bien lo que quisiste decir. ¿Puedes explicarlo un poco más?",
    "pt": "Miau, não entendi bem o que você quis dizer. Pode explicar um pouco mais?",
}

GREETINGS = {
    "ko": ["안녕이다냥! 만나서 반갑다냥 :3", "안녕이다냥! 오늘은 무슨 이야기를 해볼까냥?"],
    "en": ["Hi there, meow! Nice to see you :3", "Hello, meow! What shall we talk about today?"],
    "ja": ["こんにちはにゃ！会えてうれしいにゃ。"],
    "zh-Hans": ["你好喵！很高兴见到你。"],
    "zh-Hant": ["你好喵！很高興見到你。"],
    "ru": ["Привет, мяу! Рада тебя видеть."],
    "es": ["¡Hola, miau! Me alegra verte."],
    "pt": ["Olá, miau! Que bom te ver."],
}

# The whole message must be a greeting (optionally addressed to the cat), not a
# greeting followed by a real question ("안녕, 파이썬 알려줘" goes on to the model).
_ADDR = r"(?:\s*(?:hgaim|hgai|냥이|고양이|야옹|냥|야|아|님|there|everyone|all|friend|cat|kitty))?"
_END = r"[\s!！~.。?？,，:3)^ㅎㅋ]*"
_GREET = {
    "ko": r"(?:안녕(?:하세요|하십니까|하세여|ㅎ+)?|안뇽|하이|헬로|반가워(?:요)?|반갑(?:다|습니다|네요)|좋은\s*(?:아침|저녁|밤)(?:이야)?)",
    "en": r"(?:hi|hello|hey|hiya|howdy|yo|greetings|good\s+(?:morning|afternoon|evening))",
    "ja": r"(?:こんにちは|こんばんは|おはよう(?:ございます)?|はじめまして|やあ)",
    "zh-Hans": r"(?:你好|您好|嗨|早上好|晚上好|哈喽)",
    "zh-Hant": r"(?:你好|您好|嗨|早安|晚安|哈囉)",
    "ru": r"(?:привет|здравствуй(?:те)?|добрый\s+(?:день|вечер)|доброе\s+утро)",
    "es": r"(?:hola|buenos\s+d[ií]as|buenas(?:\s+(?:tardes|noches))?)",
    "pt": r"(?:ol[aá]|oi|bom\s+dia|boa\s+(?:tarde|noite))",
}
_GREET_RE = {k: re.compile(r"^\s*" + v + _ADDR + _END + r"$", re.I) for k, v in _GREET.items()}

_ENTITY = [
    (re.compile(r"^\s*(?:HG\s*Soft|HGSoft|HG\s*Company|HG\s*컴퍼니|HG\s*소프트|에이치지\s*소프트)\s*[?？!.。]*\s*$", re.I), "org"),
    (re.compile(r"^\s*HGAI\s*[?？!.。]*\s*$", re.I), "service"),
    (re.compile(r"^\s*(?:HGAIM|HGAI\s*Meow)\s*[?？!.。]*\s*$", re.I), "who_are_you"),
    (re.compile(r"^\s*(?:DoubDu|Doubleduo|덥듀)\s*[?？!.。]*\s*$", re.I), "who_made_you"),
]

_LAUGH_OR_FEELING = set("ㅋㅎㅠㅜ")
_LETTER = re.compile(r"[^\W\d_]", re.U)
_VOWELS = set("aeiouyAEIOUY")


def meaningless(q: str) -> bool:
    """Keyboard noise or a message with nothing to answer. Laughing/crying jamo
    (ㅋㅋㅋ, ㅠㅠ) and emoji-only messages are left to the normal routes."""
    t = re.sub(r"\s+", "", q or "")
    if not t:
        return False
    letters = _LETTER.findall(t)
    if not letters and not re.search(r"\d", t):
        # punctuation only ("?!?!", "..."); emoji-only messages are left to the other routes
        return bool(re.fullmatch(r"[\W_]+", t)) and not re.search(r"[\U0001F300-\U0001FAFF☀-➿]", t)
    if len(t) >= 3 and len(set(t.lower())) == 1 and t[0] not in _LAUGH_OR_FEELING:
        return True  # aaaa, ㅁㅁㅁㅁ, ....
    word = t.lower()
    if re.fullmatch(r"[a-z]{4,}", word) and not (set(word) & _VOWELS):
        return True  # sdfgh, qwrt
    if re.fullmatch(r"[a-z]{6,}", word) and len(set(word)) <= 2:
        return True  # asasas, ababab
    if re.fullmatch(r"(?:asdf|qwer|zxcv|jkl;?|hjkl|ㅁㄴㅇㄹ|ㅂㅈㄷㄱ)+\w*", word):
        return True
    if re.fullmatch(r"[ㄱ-ㅎㅏ-ㅣ]{2,}", t) and not (set(t) <= _LAUGH_OR_FEELING | {"ㄷ", "ㅇ"}):
        return True  # ㅁㄴㅇㄹ ; ㅇㅇ (yes), ㄷㄷ (shock) and ㅋㅋ/ㅠㅠ stay meaningful
    return False


def greeting(q: str, lang: str) -> bool:
    r = _GREET_RE.get(lang)
    if r and r.match(q or ""):
        return True
    # A Korean or English greeting inside another language's turn ("hi" after Japanese).
    return any(_GREET_RE[k].match(q or "") for k in ("ko", "en"))


def bare_entity(q: str) -> str | None:
    for r, name in _ENTITY:
        if r.match(q or ""):
            return name
    return None
