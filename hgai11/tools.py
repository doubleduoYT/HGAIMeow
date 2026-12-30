"""Tool calls a model may write in a reply, and their execution (REL-13 tool-intent experiment, variant REL13T).

A reply may contain <calc>EXPR</calc>, EXPR built from integers, + - * / × ÷ and parentheses. Only Hybrid executes
it, with the verified calculator below (an AST walk, no eval): the call becomes the calculator's sentence
("계산하면 42다냥 :3"), or the bare number when the user asked for only the number, or plain words when the user
asked for a plain tone. Raw and Guarded never execute a call: in Raw the reply is the model's own text.

Recorded apart (scripts/tool_intent.py): `intent` says whether the expression the model wrote has the right value
(model-only), `executed` whether Hybrid's final reply has it (with the tool).
"""
from __future__ import annotations

import ast
import operator
import re
from fractions import Fraction

CALL = re.compile(r"<calc>\s*([0-9+\-*/×÷().\s]{1,80}?)\s*</calc>")
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def evaluate(expr: str):
    """The value of an arithmetic expression (int, or a short decimal), None when it is not one."""
    e = expr.replace("×", "*").replace("÷", "/").strip()
    if not e or len(e) > 80:
        return None
    try:
        tree = ast.parse(e, mode="eval")
    except SyntaxError:
        return None

    def walk(n):
        if isinstance(n, ast.Expression):
            return walk(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
            if abs(n.value) > 10 ** 9:
                raise ValueError
            return Fraction(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -walk(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = walk(n.left), walk(n.right)
            if isinstance(n.op, ast.Div) and b == 0:
                raise ZeroDivisionError
            return _OPS[type(n.op)](a, b)
        raise ValueError
    try:
        v = walk(tree)
    except (ValueError, ZeroDivisionError, RecursionError):
        return None
    if v.denominator == 1:
        return int(v)
    return float(round(float(v), 6))


def first_call(text: str):
    """(expression, value) of the first call in a reply, or None."""
    m = CALL.search(text or "")
    if not m:
        return None
    return m.group(1).strip(), evaluate(m.group(1))


def call_allowed(q: str) -> bool:
    """A call is executed only for a question with a number in it that is not a code request: in daily chat
    or while writing code the calculator never runs (the call is removed and recorded as not run)."""
    from .calc_words import CODE
    from .outputmode import exact_kind
    return bool(q and re.search(r"\d", q) and not CODE.search(q) and exact_kind(q) not in ("code", "json", "translate"))


def run_calls(text: str, lang: str, plain: bool = False, number_only: bool = False, execute: bool = True):
    """The reply with its calls executed, and what was run: (text, [{"expr", "value", "ran"}]).
    A call whose expression is not arithmetic, or one not allowed (execute=False), is left out of the reply
    (never shown as a tag). Calls inside a code block are never run: they are code, not requests."""
    from .arith import calc_text
    from .engine import EN_CALC, ML_CALC
    done = []

    def say(m):
        expr = m.group(1).strip()
        if not execute:
            done.append({"expr": expr, "value": None, "ran": False})
            return ""
        v = evaluate(m.group(1))
        done.append({"expr": expr, "value": v, "ran": v is not None})
        if v is None:
            return ""
        if number_only:
            return str(v)
        if plain:
            return f"{expr} = {v}"
        return calc_text(v) if lang == "ko" else (EN_CALC if lang == "en" else ML_CALC.get(lang, EN_CALC)).format(v=v)
    parts = re.split(r"(```.*?(?:```|$))", text or "", flags=re.S)
    out = "".join(p if p.startswith("```") else CALL.sub(say, p) for p in parts)
    return re.sub(r"[ \t]{2,}", " ", out).strip(), done
