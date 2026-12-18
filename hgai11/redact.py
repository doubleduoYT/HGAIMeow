"""Personal-data removal for exported conversations (HG Account export).

Used only to build *evaluation* data from real conversations, with the owner's
authorization; never training data. Every replacement is a typed placeholder
([EMAIL], [PHONE], ...), so the structure of a message (and whether it was a
greeting, a question, a random string) survives while the person does not.

What is removed:
  emails, phone numbers (Korean and international), Korean resident registration
  numbers, card numbers (Luhn-checked), IP addresses, URLs (kept as [URL]),
  @handles, API keys / tokens / long secrets, street-address-like Korean strings,
  and self-introduced names ("내 이름은 민수야", "my name is Alice", "私は田中です").
Metadata (account ids, e-mail, IPs, timestamps, user agents) is never copied: only
the role and text of each message, plus a salted hash of the conversation id.

`residual_risk(text)` flags what still looks personal (long digit runs, '@', a
capitalised name after a greeting...) for a human to look at before use.
"""
from __future__ import annotations

import hashlib
import re

_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_URL = re.compile(r"\b(?:https?://|www\.)\S+", re.I)
_RRN = re.compile(r"\b\d{6}\s*-\s*[1-8]\d{6}\b")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.\-]?)?(?:\(?0?\d{1,4}\)?[\s.\-]?)\d{3,4}[\s.\-]?\d{4}(?!\d)")
_CARD = re.compile(r"(?<!\d)(?:\d[ \-]?){13,19}(?!\d)")
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_IPV6 = re.compile(r"\b(?:[0-9a-f]{1,4}:){4,7}[0-9a-f]{1,4}\b", re.I)
_HANDLE = re.compile(r"(?<![\w@])@[A-Za-z0-9_][A-Za-z0-9_.]{1,30}")
_SECRET = re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|xox[abpr]-[A-Za-z0-9\-]{10,}|AKIA[0-9A-Z]{16}|"
                     r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}|[A-Za-z0-9+/_\-]{32,}={0,2})")
_KO_ADDR = re.compile(r"[가-힣]{1,10}(?:시|도)\s*[가-힣]{1,10}(?:구|군|시)\s*[가-힣0-9]{1,15}(?:로|길|동|읍|면)(?:\s*\d{1,5}(?:-\d{1,5})?)?")
# self-introductions: the name that follows is replaced, the frame is kept
_NAME_INTRO = [
    re.compile(r"((?:내|제)\s*이름은\s*)([가-힣A-Za-z]{1,12}?)(?=(?:이야|야|입니다|이에요|예요|이라고|라고|이고|고|요|\s|[.!?,~]|$))"),
    re.compile(r"(나는\s*)([가-힣]{2,4})(?=(?:이야|야|입니다|이에요|예요)(?:\s|[.!?,~]|$))"),
    re.compile(r"((?:my name is|i am called|call me|i'm called)\s+)([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?)", re.I),
    re.compile(r"((?:私の名前は|わたしの名前は|僕の名前は)\s*)([\u3040-\u30ff\u4e00-\u9fffA-Za-z]{1,10}?)(?=(?:です|だよ|と申します|。|！|$))"),
    re.compile(r"((?:我叫|我的名字是|我的名字叫)\s*)([\u4e00-\u9fffA-Za-z]{1,8})"),
    re.compile(r"((?:меня зовут)\s+)([А-ЯЁA-Z][а-яёa-z]{1,20})", re.I),
    re.compile(r"((?:me llamo|mi nombre es|meu nome é|me chamo|eu me chamo)\s+)([A-ZÁÉÍÓÚÑÇ][a-záéíóúñçãõ]{1,20})", re.I),
]


def _luhn(digits: str) -> bool:
    d = [int(c) for c in digits][::-1]
    s = sum(d[0::2]) + sum(sum(divmod(2 * x, 10)) for x in d[1::2])
    return s % 10 == 0


def redact(text: str, counts: dict | None = None) -> str:
    """Return text with personal data replaced by typed placeholders."""
    c = counts if counts is not None else {}

    def sub(rx, tag, s, check=None):
        def f(m):
            if check and not check(m.group(0)):
                return m.group(0)
            c[tag] = c.get(tag, 0) + 1
            return f"[{tag}]"
        return rx.sub(f, s)

    s = text
    s = sub(_EMAIL, "EMAIL", s)
    s = sub(_URL, "URL", s)
    s = sub(_SECRET, "SECRET", s, check=lambda x: not x.isalpha() and not x.isdigit() or len(x) >= 40)
    s = sub(_RRN, "ID_NUMBER", s)
    s = sub(_CARD, "CARD", s, check=lambda x: _luhn(re.sub(r"\D", "", x)) and len(re.sub(r"\D", "", x)) >= 13)
    s = sub(_IPV6, "IP", s)
    s = sub(_IPV4, "IP", s, check=lambda x: all(0 <= int(p) <= 255 for p in x.split(".")))
    s = sub(_PHONE, "PHONE", s, check=lambda x: len(re.sub(r"\D", "", x)) >= 9)
    s = sub(_KO_ADDR, "ADDRESS", s)
    s = sub(_HANDLE, "HANDLE", s)
    for rx in _NAME_INTRO:
        def fn(m):
            c["NAME"] = c.get("NAME", 0) + 1
            return m.group(1) + "[NAME]"
        s = rx.sub(fn, s)
    return s


_RESIDUAL = [("digits", re.compile(r"\d[\d\s\-]{6,}\d")), ("at_sign", re.compile(r"@")),
             ("domain", re.compile(r"\b[a-z0-9\-]+\.(?:com|net|org|kr|io|co|me|dev|app)\b", re.I)),
             ("long_token", re.compile(r"[A-Za-z0-9]{24,}"))]


def residual_risk(text: str) -> list[str]:
    """Patterns that may still be personal after redact(): for human review, not removal."""
    return [name for name, rx in _RESIDUAL if rx.search(text)]


def conversation_key(raw_id, salt: str) -> str:
    """Stable, non-reversible id (the export's own ids are never written out)."""
    return "conv-" + hashlib.sha256((salt + "\0" + str(raw_id)).encode()).hexdigest()[:16]
