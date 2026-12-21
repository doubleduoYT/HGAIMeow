"""Is the stated working the computation that was asked for? (REL-7 arithmetic process check)

`arith.arithmetic_reasons` checks that every stated equation is true. That is not enough: a reply
can state true but unrelated equations ("2+2=4, 3+3=6") and still end on the right number. Here
the steps must compute the asked operands, in one of two accepted methods:

- **column**: one step per column from the ones, as in data/sft_rel/arith_steps (the trained
  format). Addition: a_i + b_i (+ carry); subtraction: (a_i, a_i+10, a_i-1 or a_i+9) - b_i; a
  multiplication by one digit m: a_i × m (+ carry). The result's digits, assembled from the steps
  (last digit of each step, the whole value of the last), must be the answer.
- **chain**: start from one operand and add/subtract parts of the other, each step starting where
  the last ended, parts summing to that operand, ending on the answer ("956+100=1056, 1056+38=1094").

A final summary "a op b = c" is not a step; if stated, c must be the answer.
"""
from __future__ import annotations

import re

_STEP = re.compile(r"(\d+)\s*([+\-−×*x÷/])\s*(\d+)(?:\s*([+\-])\s*(\d+))?\s*=\s*(-?\d+)")
_OPS = {"+": "+", "-": "-", "−": "-", "×": "×", "*": "×", "x": "×", "÷": "÷", "/": "÷"}


def steps_of(reply: str):
    """[(x, op, y, extra, r)] for every 'x op y [± z] = r' in order (extra = ±z or 0)."""
    out = []
    for m in _STEP.finditer(reply or ""):
        x, op, y, eop, z, r = m.groups()
        extra = 0 if z is None else (int(z) if eop == "+" else -int(z))
        out.append((int(x), _OPS[op], int(y), extra, int(r)))
    return out


def _digits(n: int, k: int):
    s = str(n).rjust(k, "0")
    return [int(c) for c in reversed(s)]


def column_ok(a: int, b: int, op: str, answer: int, steps) -> bool:
    if op == "×":
        if b > 9 and a <= 9:
            a, b = b, a
        if b > 9:
            return False
    k = max(len(str(a)), len(str(b)) if op != "×" else 0)
    if len(steps) != k:
        return False
    da, db = _digits(a, k), (_digits(b, k) if op != "×" else None)
    pieces = []
    for i, (x, sop, y, extra, r) in enumerate(steps):
        if sop != op or op_eval(x, sop, y) + extra != r:
            return False
        if op == "+" and sorted((x, y)) != sorted((da[i], db[i])):
            return False
        if op == "+" and extra not in (0, 1):
            return False
        if op == "-" and not (y == db[i] and x in (da[i], da[i] + 10, da[i] - 1, da[i] + 9)):
            return False
        if op == "×" and not ({x, y} == {da[i], b} and extra >= 0):
            return False
        last = i == k - 1
        pieces.append(str(r) if last else str(r % 10))
    assembled = "".join(reversed(pieces)).lstrip("0") or "0"
    return int(assembled) == answer


def op_eval(x: int, op: str, y: int) -> int:
    if op == "÷":
        return x // y if y and x % y == 0 else None
    return x + y if op == "+" else x - y if op == "-" else x * y


def chain_ok(a: int, b: int, op: str, answer: int, steps) -> bool:
    if op not in "+-" or not steps:
        return False
    for start, other in ((a, b), (b, a)) if op == "+" else ((a, b),):
        cur, used, ok = start, 0, True
        for x, sop, y, extra, r in steps:
            if x != cur or sop != op or extra or op_eval(x, sop, y) != r:
                ok = False
                break
            used += y
            cur = r
        if ok and used == other and cur == answer:
            return True
    return False


def long_mult_ok(a: int, b: int, answer: int, steps) -> bool:
    """a × b with a two-digit multiplier b (or multiplicand): a × units by columns, a × tens·10
    stated, then the two partial products added by columns (the trained format)."""
    if b < 10:
        a, b = b, a
    if not 10 <= b <= 99:
        return False
    b0, b1 = b % 10, b // 10
    p1, p2 = a * b0, a * b1 * 10
    k1 = len(str(a))
    if b0 == 0:   # "63×2: 3×2=6, 6×2=12 → 126, ×10 = 1260"; ×10 itself needs no steps
        return (b1 == 1 and not steps) or column_ok(a, b1, "×", a * b1, steps)
    seg1, rest = steps[:k1], steps[k1:]
    if not rest or not column_ok(a, b0, "×", p1, seg1):
        return False
    x, op, y, extra, r = rest[0]
    if op == "×" and {x, y} == {a, b1 * 10} and not extra and r == p2:      # "77×10 = 770"
        return column_ok(p1, p2, "+", answer, rest[1:])
    # "27×2: 7×2=14, 2×2+1=5 → 54, ×10 = 540": a × tens by columns, then shifted
    return column_ok(a, b1, "×", a * b1, rest[:k1]) and column_ok(p1, p2, "+", answer, rest[k1:])


def _method(a, b, op, answer, steps):
    if op == "-" and answer < 0:
        if column_ok(b, a, "-", -answer, steps) or chain_ok(b, a, "-", -answer, steps):
            return "column"
        return None
    if column_ok(a, b, op, answer, steps):
        return "column"
    if op == "×" and long_mult_ok(a, b, answer, steps):
        return "long"
    if chain_ok(a, b, op, answer, steps):
        return "chain"
    if op == "÷" and len(steps) == 1 and steps[0][1] == "×" and not steps[0][3] \
            and sorted((steps[0][0], steps[0][2])) == sorted((b, answer)) and steps[0][4] == a:
        return "inverse"   # "4 × 11 = 44, so 44 ÷ 4 = 11"
    return None


def process(a: int, b: int, op: str, answer: int, reply: str) -> dict:
    """{'method': 'direct'|'column'|'long'|'chain'|'inverse'|None, 'ok', 'summary_ok', 'n_steps'}.

    direct: both operands are one digit (a table fact) and the answer is the last number, no steps.
    Subtraction with a negative result may compute b - a and negate (the trained format)."""
    op = _OPS.get(op, op)
    all_steps = steps_of(reply)
    summary = [s for s in all_steps if {s[0], s[2]} == {a, b} and s[1] == op and not s[3]]
    # "b - a" restated when a < b: part of the method, not the summary
    summary_ok = None
    if summary:
        summary_ok = all(s[4] == answer or (op == "-" and (s[0], s[2]) == (b, a) and s[4] == -answer) for s in summary)
    method = None
    # a restated "b - a" may also be the first column ("11-4=7, 0-0=0" for 4 - 11): try both readings
    for steps in ([s for s in all_steps if s not in summary], [s for s in all_steps if (s[0], s[2]) != (a, b)]):
        method = _method(a, b, op, answer, steps)
        if method:
            break
    nums = re.findall(r"-?\d+", reply or "")
    if method is None and not steps and max(a, b) < 10 and summary_ok is not False and nums and int(nums[-1]) == answer:
        method = "direct"
    return {"method": method, "ok": method is not None and summary_ok is not False, "summary_ok": summary_ok,
            "n_steps": len(steps)}
