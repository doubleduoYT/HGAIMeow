"""Data quality for the multilingual profile (pretraining text and SFT examples).

Every filter returns a reason code so the pipeline can report how much each
dataset lost and why (MANIFEST.json, stats.json):

  pii              e-mail, phone number, Korean resident number, card number, IP
  too_short / too_long
  low_letters      mostly symbols or digits
  repetitive       repeated lines, n-grams or characters
  boilerplate      cookie/login/copyright/navigation text
  mojibake         replacement characters, broken encodings
  truncated        cut-off text: ends mid-sentence, open code fence or bracket, "..."
  missing_context  "the passage above" with no passage
  wrong_language   not the declared/target language
  duplicate        exact duplicate after normalization
  near_duplicate   MinHash similarity above the threshold
  overlaps_eval    shares long text with the evaluation set
  overlaps_sft     pretraining text that contains SFT text (kept separate)
"""
from __future__ import annotations

import hashlib
import re
import zlib
from collections import Counter, defaultdict

import numpy as np

from .langs import detect_lang, lang_share, normalize, zh_marked

# ---------------------------------------------------------------- PII

PII = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "phone": re.compile(r"(?<!\d)(?:\+?\d{1,3}[ .-]?)?(?:\(?0?\d{2,3}\)?[ .-]?)\d{3,4}[ .-]\d{4}(?!\d)"),
    "rrn": re.compile(r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)"),
    "card": re.compile(r"(?<!\d)(?:\d{4}[ -]){3}\d{4}(?!\d)"),
    "ip": re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)"),
}
URL = re.compile(r"https?://\S+|www\.\S+")


def pii_kinds(text: str) -> list[str]:
    return [k for k, p in PII.items() if p.search(text)]


def mask_pii(text: str) -> str:
    for k, p in PII.items():
        text = p.sub(f"<{k.upper()}>", text)
    return URL.sub("<URL>", text)


# ---------------------------------------------------------------- quality

_BOILER = re.compile(r"cookie|javascript|log ?in|sign ?up|subscribe|all rights reserved|copyright ©|privacy policy|"
                     r"terms of (use|service)|lorem ipsum|로그인|회원가입|무단 ?전재|저작권자|개인정보처리방침|"
                     r"ログイン|利用規約|版权所有|版權所有|登录|登入|隐私政策|隱私權|войти|регистрац|политика конфиденциальности|"
                     r"iniciar sesión|política de privacidad|todos los derechos|fazer login|política de privacidade|"
                     r"todos os direitos", re.I)
_LETTER = re.compile(r"[^\W\d_]", re.U)
# Dates and years ("1905년", "6월 25일", "2016年4月", "1873 г.", "March 3, 1905", bare 1000-2099).
_DATE = re.compile(r"\d{1,4}\s?(?:년|월|일|年|月|日)|\b(?:1[0-9]|20)\d\d\b")


def date_heavy(text: str, min_dates: int = 12, per_chars: int = 70) -> bool:
    """Chronology-style text (lists of years and dates with little prose): the source
    of replies that wander into unrelated years and dates. A date every `per_chars`
    characters on average, at least `min_dates` of them."""
    n = len(_DATE.findall(text))
    return n >= min_dates and n * per_chars > len(text)
_TERMINAL = tuple(".!?。！？…\"'”’」』)）]】>》~～") + ("냥", "meow", "miau", "мяу", "喵", "にゃ")
_KO_END = re.compile(r"(다|요|죠|까|음|함|임|냐|네|지|게|자|라|해|야|어|아)$")
_CONTEXT_REF = re.compile(r"위 글|위의 글|다음 글|아래 글|주어진 (글|텍스트|문단)|본문에서|the (passage|text|paragraph|article) "
                          r"(above|below)|(given|following|provided) (passage|text|paragraph|article)|"
                          r"based on the (passage|text|paragraph)|上記の文章|以下の文章|上面的(文章|段落)|下面的(文章|段落)|"
                          r"上面的(文章|段落)|приведённ(ый|ого) текст|del (texto|pasaje) (anterior|siguiente)|"
                          r"do texto (acima|abaixo)", re.I)


def quality_reasons(text: str, *, min_chars: int = 20, max_chars: int = 20000, kind: str = "doc") -> list[str]:
    """Generic text checks. kind: "doc" (pretraining) or "reply" (assistant turn)."""
    out = []
    t = text.strip()
    if len(t) < min_chars:
        out.append("too_short")
    if len(t) > max_chars:
        out.append("too_long")
    if not t:
        return out
    letters = len(_LETTER.findall(t))
    if letters < (0.5 if kind == "doc" else 0.2) * len(re.sub(r"\s", "", t)) and "```" not in t:
        out.append("low_letters")
    if "�" in t or re.search(r"Ã.|â€|ì\x9d|ï¿½", t):
        out.append("mojibake")
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    if len(lines) >= 4 and len(set(lines)) < 0.7 * len(lines):
        out.append("repetitive")
    elif re.search(r"(.{4,40}?)\1{3,}", t):
        out.append("repetitive")
    else:
        words = t.split()
        if len(words) >= 30:
            grams = Counter(" ".join(words[i:i + 3]) for i in range(len(words) - 2))
            if grams.most_common(1)[0][1] >= max(4, len(words) // 15):
                out.append("repetitive")
    if kind == "doc":
        hits = len(_BOILER.findall(t))
        if hits >= 3 or (hits and len(t) < 400):
            out.append("boilerplate")
        if lines and sum(len(l) < 25 for l in lines) > 0.6 * len(lines) and len(lines) >= 5:
            out.append("boilerplate")
        if date_heavy(t):
            out.append("date_heavy")
    return out


def truncation_reasons(text: str, *, final: bool = True) -> list[str]:
    """Text that was cut off. final=True: the text should end a thought (reply, document)."""
    t = text.rstrip()
    out = []
    if t.count("```") % 2:
        out.append("truncated")
    elif any(t.count(a) - t.count(b) >= 2 for a, b in ("()", "[]", "{}", "（）", "「」")):
        out.append("truncated")
    elif final and t and len(t) >= 40:
        last = t.splitlines()[-1].strip()
        is_list = bool(re.match(r"^([-*•]|\d+[.)])\s", last))
        if re.search(r"(\.\.\.|…)$", t) and not re.search(r"(etc|등|等)\W*$", t):
            out.append("truncated")
        elif (not t.endswith(_TERMINAL) and not is_list and not _KO_END.search(t)
              and len(last) > 60 and not re.search(r"[.!?。！？;:]", last[-30:])):
            # A long last line that stops without any sentence end: cut off mid-sentence.
            out.append("truncated")
    return out


def missing_context(prompt: str, context: str | None) -> bool:
    return bool(_CONTEXT_REF.search(prompt)) and not (context and context.strip())


def language_reasons(text: str, lang: str | None, min_share: float = 0.5) -> list[str]:
    if not lang or len(_LETTER.findall(text)) < 8:
        return []  # "80 × 0,25 = 20" has no language to check
    d = detect_lang(text)
    if d is None:
        return []
    if d.startswith("zh") and lang.startswith("zh"):
        marked = zh_marked(text)
        same = marked in (None, lang)
    else:
        same = d == lang
    if not same or lang_share(text, lang) < min_share:
        return ["wrong_language"]
    return []


def sft_reasons(messages: list[dict], context: str | None, lang: str | None,
                max_reply_chars: int = 1500) -> list[str]:
    """All checks for one chat example."""
    out = []
    users = [m["content"] for m in messages if m["role"] == "user"]
    replies = [m["content"] for m in messages if m["role"] == "assistant"]
    if not users or not replies:
        return ["too_short"]
    text = "\n".join(users + replies) + ("\n" + context if context else "")
    if pii_kinds(text):
        out.append("pii")
    if URL.search("\n".join(replies)):
        out.append("pii")  # links in answers: usually references the model cannot verify
    for r in replies:
        out += quality_reasons(r, min_chars=2, max_chars=max_reply_chars, kind="reply")
        out += truncation_reasons(r)
    for u in users:
        if len(u.strip()) < 2:
            out.append("too_short")
    if missing_context(users[0], context):
        out.append("missing_context")
    out += language_reasons(" ".join(replies), lang)
    return list(dict.fromkeys(out))


def doc_reasons(text: str, lang: str | None) -> list[str]:
    out = quality_reasons(text, min_chars=200, max_chars=50000, kind="doc")
    out += language_reasons(text, lang, min_share=0.6)
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------- dedup

def _key(text: str) -> str:
    t = re.sub(r"[\W_]+", "", normalize(text).lower())
    return hashlib.blake2b(t.encode("utf-8"), digest_size=12).hexdigest()


_P = np.uint64((1 << 61) - 1)


class MinHashDedup:
    """Near-duplicate detector: MinHash over character 5-grams with LSH banding.

    Works for every script (no word splitting needed for CJK). `add` returns
    True when the text is new; the caller drops it otherwise.
    """

    def __init__(self, num_perm: int = 64, bands: int = 16, threshold: float = 0.8, seed: int = 0,
                 ngram: int = 5, max_shingles: int = 600):
        rng = np.random.default_rng(seed)
        # a, b < 2^31 and h < 2^32: a*h + b < 2^63 never overflows uint64.
        self.a = rng.integers(1, 1 << 31, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, 1 << 31, size=num_perm, dtype=np.uint64)
        self.bands, self.rows = bands, num_perm // bands
        self.threshold, self.ngram, self.max_shingles = threshold, ngram, max_shingles
        self.buckets = [dict() for _ in range(bands)]
        self.sigs = []
        self.exact = set()

    def signature(self, text: str) -> np.ndarray:
        t = re.sub(r"\s+", " ", normalize(text).lower())
        n = self.ngram
        idx = range(max(1, len(t) - n + 1))
        if len(idx) > self.max_shingles:  # evenly spaced sample keeps long documents cheap
            idx = np.linspace(0, len(t) - n, self.max_shingles).astype(int)
        h = np.array([zlib.crc32(t[i:i + n].encode("utf-8")) for i in idx], dtype=np.uint64)
        return ((np.outer(h, self.a) + self.b) % _P).min(axis=0)

    def add(self, text: str) -> str | None:
        """None if new, else "duplicate" or "near_duplicate"."""
        k = _key(text)
        if k in self.exact:
            return "duplicate"
        sig = self.signature(text)
        cands = set()
        for i in range(self.bands):
            band = sig[i * self.rows:(i + 1) * self.rows].tobytes()
            cands.update(self.buckets[i].get(band, ()))
        for c in cands:
            if float(np.mean(self.sigs[c] == sig)) >= self.threshold:
                return "near_duplicate"
        self.exact.add(k)
        j = len(self.sigs)
        self.sigs.append(sig)
        for i in range(self.bands):
            self.buckets[i].setdefault(sig[i * self.rows:(i + 1) * self.rows].tobytes(), []).append(j)
        return None


# ---------------------------------------------------------------- overlap (train vs eval, pretrain vs SFT)

class OverlapIndex:
    """Long substring overlap: every `n`-character window (after removing spaces
    and punctuation) of the protected texts is indexed; a candidate is checked
    at a stride, which still finds any shared span of length >= n + stride.
    Protected texts shorter than `n` (evaluation prompts) are matched as whole
    substrings."""

    def __init__(self, n: int = 24, stride: int = 4):
        self.n, self.stride = n, stride
        self.keys = set()
        self.short = []
        self.whole = set()   # very short protected texts ("너는 누구야?"): equal after normalizing

    @staticmethod
    def _norm(t: str) -> str:
        return re.sub(r"[\W_]+", "", normalize(t).lower())

    def add(self, text: str, whole_if_short: bool = True):
        t = self._norm(text)
        if len(t) < self.n:
            if whole_if_short and len(t) >= 6:
                self.short.append(t)
            elif whole_if_short and len(t) >= 2:
                self.whole.add(t)
            return
        for i in range(len(t) - self.n + 1):
            self.keys.add(hash(t[i:i + self.n]))

    def hits(self, text: str) -> bool:
        t = self._norm(text)
        if t in self.whole or any(s in t for s in self.short):
            return True
        if len(t) < self.n:
            return False
        for i in list(range(0, len(t) - self.n + 1, self.stride)) + [len(t) - self.n]:
            if hash(t[i:i + self.n]) in self.keys:
                return True
        return False

    def __len__(self):
        return len(self.keys) + len(self.short) + len(self.whole)


def similar_prompt(a: str, b: str, n: int = 3) -> float:
    """Character n-gram Jaccard of two short prompts."""
    def grams(s):
        s = re.sub(r"[\W_]+", "", normalize(s).lower())
        return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}
    x, y = grams(a), grams(b)
    return len(x & y) / max(1, len(x | y))


# ---------------------------------------------------------------- report

class Tally:
    """Kept examples per language and dropped examples per (first) reason."""

    def __init__(self):
        self.kept = Counter()
        self.dropped = Counter()

    def keep(self, lang):
        self.kept[lang or "?"] += 1

    def drop(self, reasons):
        self.dropped[reasons[0] if reasons else "unknown"] += 1

    def as_dict(self):
        return {"kept": dict(self.kept), "kept_total": sum(self.kept.values()),
                "dropped": dict(self.dropped), "dropped_total": sum(self.dropped.values())}
