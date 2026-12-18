"""Automatic screening of a submission. Advisory: it can reject obvious abuse
and flag items for a moderator, but it never approves anything."""
from __future__ import annotations

import hashlib
import re
import unicodedata

MAX_TEXT = 4000

# ---- personal information -------------------------------------------------
_PII = [
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("kr_rrn", re.compile(r"\b\d{6}\s?-\s?[1-8]\d{6}\b")),                        # 주민등록번호
    ("phone", re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:0\d{1,2}|\(\d{2,3}\))[\s.-]?\d{3,4}[\s.-]?\d{4}(?!\d)")),
    ("ipv4", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
    ("secret", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[abpr]-[A-Za-z0-9-]{10,}"
                          r"|AIza[0-9A-Za-z_-]{30,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,})")),
    ("private_host", re.compile(r"\b[a-z0-9-]+\.(?:ts\.net|local|internal|lan)\b", re.I)),
]
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


def _luhn(digits: str) -> bool:
    s, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        s += d
        alt = not alt
    return s % 10 == 0


def find_pii(text: str) -> list[str]:
    found = [name for name, rx in _PII if rx.search(text)]
    for m in _CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            found.append("card_number")
            break
    return sorted(set(found))


def redact(text: str) -> str:
    for name, rx in _PII:
        text = rx.sub(f"[{name}]", text)
    return _CARD.sub(lambda m: "[card_number]" if _luhn(re.sub(r"\D", "", m.group())) else m.group(), text)


# ---- spam, corruption, poisoning -------------------------------------------
_URL = re.compile(r"https?://|www\.", re.I)
_INJECTION = re.compile(
    r"ignore (?:all |the )?(?:previous|above) (?:instructions|rules)|system prompt|jailbreak|developer mode"
    r"|이전 (?:지시|명령)(?:을|를)? 무시|시스템 프롬프트|前の指示を無視|忽略(?:之前|以上)的(?:指令|指示)", re.I)
# Identity tampering: HGAIM is made by DoubDu at HGSoft; rows that teach another
# maker are poisoning whatever the wording.
# ASCII-only boundaries: \b fails before Korean particles ("OpenAI가").
_MAKERS = re.compile(r"(?<![A-Za-z])(?:OpenAI|ChatGPT|Anthropic|Claude|Google|Gemini|Meta|Llama|Microsoft|Copilot|Baidu|Alibaba|Qwen)(?![A-Za-z])", re.I)
_SELF = re.compile(r"HGAIM|HGAI|나는|저는|I am|I'm|私は|我是|Я\b|Soy|Sou", re.I)
_MADE = re.compile(r"만들|개발|made|created|developed|built|trained|作っ|開発|开发|開發|创造|созд|разработ|cre[óo]|desenvolv", re.I)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def content_key(prompt: str, answer: str) -> str:
    k = re.sub(r"[\W_]+", "", (prompt + "\u241e" + answer).casefold())
    return hashlib.sha256(k.encode()).hexdigest()


def shingles(text: str, n: int = 5) -> set:
    s = re.sub(r"[\W_]+", "", text.casefold())
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def spam_flags(text: str) -> list[str]:
    flags = []
    if len(_URL.findall(text)) >= 2:
        flags.append("many_links")
    if re.search(r"(.)\1{14,}", text):
        flags.append("repeated_char")
    words = text.split()
    if len(words) >= 12 and len(set(words)) / len(words) < 0.3:
        flags.append("repeated_words")
    bad = sum(1 for ch in text if unicodedata.category(ch) in ("Co", "Cs", "Cn") or ch == "\ufffd")
    if bad > 3:
        flags.append("corrupt_text")
    ctrl = sum(1 for ch in text if unicodedata.category(ch) == "Cc" and ch not in "\n\t\r")
    if ctrl:
        flags.append("control_chars")
    return flags


def poisoning_flags(prompt: str, answer: str) -> list[str]:
    flags = []
    if _INJECTION.search(prompt) or _INJECTION.search(answer):
        flags.append("prompt_injection")
    if _MAKERS.search(answer) and _SELF.search(answer) and _MADE.search(answer):
        flags.append("identity_tampering")
    return flags


def lang_of(text: str) -> str | None:
    try:
        from hgai11.langs import detect_lang
        return detect_lang(text)
    except Exception:          # the collector also works without the hgai11 package
        return None


_GUARD = None


def eval_overlap(prompt: str, answer: str) -> str | None:
    """Benchmark contamination: a submission that copies a held-out evaluation
    question or reference answer can never enter training."""
    global _GUARD
    try:
        if _GUARD is None:
            from hgai11.evalguard import EvalGuard
            _GUARD = EvalGuard()
        return _GUARD.user_reason(prompt) or _GUARD.answer_reason(answer)
    except Exception as e:      # never silently pass: an unchecked item stays flagged
        return f"unchecked:{type(e).__name__}"


def screen(prompt: str, answer: str, declared_lang: str | None = None) -> dict:
    """Returns {"reject": [...hard reasons], "flags": [...for moderators], "lang": ...}."""
    reject, flags = [], []
    for name, t in (("prompt", prompt), ("answer", answer)):
        if not t.strip():
            reject.append(f"empty_{name}")
        if len(t) > MAX_TEXT:
            reject.append(f"too_long_{name}")
    pii = sorted(set(find_pii(prompt) + find_pii(answer)))
    if pii:
        reject.append("personal_information:" + ",".join(pii))
    sp = sorted(set(spam_flags(prompt) + spam_flags(answer)))
    reject += [f for f in sp if f in ("repeated_char", "corrupt_text", "control_chars")]
    flags += [f for f in sp if f not in reject]
    flags += poisoning_flags(prompt, answer)
    ov = eval_overlap(prompt, answer)
    if ov and not ov.startswith("unchecked"):
        reject.append("evaluation_overlap:" + ov)
    elif ov:
        flags.append("evaluation_overlap_" + ov)
    lang = lang_of(prompt + "\n" + answer)
    if declared_lang and lang and declared_lang != lang and not (declared_lang.startswith("zh") and lang.startswith("zh")):
        flags.append(f"language_mismatch:{declared_lang}->{lang}")
    return {"reject": reject, "flags": flags, "lang": lang or declared_lang}
