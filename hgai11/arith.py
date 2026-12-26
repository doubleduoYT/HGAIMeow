"""Arithmetic written in words, in all eight languages, plus a check that a reply's
own arithmetic is right.

v10's calculator only understands symbols ("137+86"). "137 더하기 86은?",
"What is 137 plus 86?" or "137と86の和は？" fell through to the model or to a
retrieved answer for some other calculation (a real case answered "45"). These
are deterministic and exact, so they are answered by rule before the model.
"""
from __future__ import annotations

import re

from hgai_core import safe_eval

_NUM = r"(-?\d+(?:\.\d+)?)"
# word -> operator; longest first so "multiplied by" wins over "by"
_OPS = {
    "+": ["더하기", "플러스", "plus", "added to", "加上", "加", "плюс", "más", "mas", "mais"],
    "-": ["빼기", "마이너스", "minus", "减去", "減去", "减", "減", "минус", "menos"],
    "*": ["곱하기", "times", "multiplied by", "乘以", "乘", "умножить на", "умноженное на", "multiplicado por",
          "por", "vezes"],
    "/": ["나누기", "divided by", "除以", "разделить на", "делённое на", "деленное на", "dividido por",
          "dividido entre"],
}
_WORD = sorted(((w, op) for op, ws in _OPS.items() for w in ws), key=lambda x: -len(x[0]))
_WORD_RE = re.compile(_NUM + r"\s*(" + "|".join(re.escape(w) for w, _ in _WORD) + r")\s*" + _NUM, re.I)
_SYM_RE = re.compile(_NUM + r"\s*([+\-*/×÷xX])\s*" + _NUM)
# 137と86の和 / 差 / 積 ; 137和86的和 / 差 / 积
_PAIR_RE = re.compile(_NUM + r"\s*(?:と|和|與|与|및|와|과)\s*" + _NUM + r"\s*(?:の|的)?\s*(和|差|積|积|商)")
_PAIR_OP = {"和": "+", "差": "-", "積": "*", "积": "*", "商": "/"}


def _fmt(v) -> str:
    if isinstance(v, float):
        v = round(v, 6)
        if v.is_integer():
            v = int(v)
    return str(v)


def word_arithmetic(q: str):
    """The value of a single "a <op> b" question written with words, or None."""
    m = _PAIR_RE.search(q)
    if m:
        a, b, op = m.group(1), m.group(2), _PAIR_OP[m.group(3)]
    else:
        m = _WORD_RE.search(q)
        if not m:
            return None
        word = m.group(2).lower()
        op = next(o for w, o in _WORD if w.lower() == word)
        a, b = m.group(1), m.group(3)
        if op == "*" and word in ("por",) and not re.search(r"multiplica|cuánto es|cuanto es|quanto é", q, re.I):
            return None  # "por" alone is too common in es/pt to mean "times"
    if op == "/" and float(b) == 0:
        return None
    v = safe_eval(f"{a}{op}{b}")
    return None if v is None else _fmt(v)


def calc_text(v: str) -> str:
    """The v10 calculator's sentence, so every existing localisation applies."""
    return f"계산하면 {v}다냥 :3"


_CHAIN_RE = re.compile(r"(?<![\d.])(-?\d+(?:\.\d+)?(?:\s*[+\-*/×÷xX]\s*\d+(?:\.\d+)?)+)\s*=\s*" + _NUM)


def arithmetic_reasons(text: str) -> list[str]:
    """Reject a reply that states wrong arithmetic ("137 ÷ 8 = 24")."""
    # The whole chain left of "=" is one expression: "1+1+1=3" and "1×8+3=11" are right,
    # reading only the last two operands ("1+3", "8+3") would call them wrong.
    for m in _CHAIN_RE.finditer(text):
        expr, c = m.group(1), m.group(2)
        expr = re.sub(r"[×xX]", "*", expr).replace("÷", "/")
        if re.search(r"/\s*0+(?:\.0+)?(?![\d.])", expr):
            return ["wrong_arithmetic"]
        v = safe_eval(re.sub(r"\s+", "", expr))
        if v is None:
            continue
        op = "/" if "/" in expr else ""
        if abs(float(v) - float(c)) > 1e-6 * max(1.0, abs(float(v))) and not (
                op == "/" and abs(round(float(v), 2) - float(c)) < 0.011):
            return ["wrong_arithmetic"]
    return []


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text or ""))


def foreign_numbers(answer: str, q: str, history: str = "") -> bool:
    """True when the question has numbers and a canned/retrieved answer states a
    number that is in neither the question nor the conversation: that answer
    belongs to some other question ("137 더하기 86은?" -> "계산하면 45다냥")."""
    asked = _numbers(q)
    if not asked:
        return False
    v = word_arithmetic(q)          # the right result of the question itself is fine
    return bool(_numbers(answer) - asked - _numbers(history) - ({v} if v else set()))


def proper_names(text: str) -> set[str]:
    """Capitalised Latin words after the first word (Canada, Ottawa, Python)."""
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text or "")
    return {w.lower() for w in words[1:] if w[0].isupper() and w not in ("I", "HGAIM", "HGAI")}
