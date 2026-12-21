"""Arithmetic with the working shown, in 8 languages (REL-6).

    python -m hgai11.gen.arith_steps --write   # data/sft_rel/arith_steps_20261221.jsonl (+ .stats.json)
    python -m hgai11.gen.arith_steps --stats

Why (reports/release/REL6_ARITH.md):
- The 100K C model answers in Raw with the right form ("답은 24야.") and a wrong number. It gets
  0.005 strict on the held-out arithmetic inputs.
- The v12 SFT data teaches one-step answers ("164 + 191 = 355") for two-digit operands. A 26M
  model cannot produce a carry in one step.
- The tokenizer splits every digit, so the model can learn the column method if the replies
  show it.

What each reply contains:
- Column-by-column working from the ones place, as plain arithmetic.
  - Carries are added explicitly ("1+1+1=3").
  - Borrows show the reduced digit ("12-8=4", then "4-3=1").
  - A multiplication is done by its partial products, then their column addition.
- The full result at the end, as the last number in the reply.

General coverage, not the benchmark's numbers:
- Operands are spread over 0-999 for + and -, any multiplicand up to 999 with a one-digit
  multiplier, two-digit by 10-29, and exact division by 2-12.
- Any (a, op, b) that an evaluation item asks is skipped, and every row goes through EvalGuard.

Every reply is checked by code before it is written:
- each "a op b = c" and chain in it is right (arith.arithmetic_reasons);
- the last number is the result;
- checks.check_reply finds no form or context defect (the strict-score defects);
- the language is right.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from .common import iya, josa
from .v12 import ARITH_Q, style
from .inputs_banks import ARITH_TPL

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "sft_rel" / "arith_steps_20261221.jsonl"
GENERATOR = "hgai11.gen.arith_steps v1"
LICENSE = ("project-original (HGSoft / DoubDu): generated arithmetic with code-checked working; "
           "no external dataset text; AI-assisted source authoring")
LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")
PER_LANG = 1500
SEED = 20261221

# sentence frames: {steps} = working, {expr} = "a op b", {r} = result
FRAME = {
    "ko": ["일의 자리부터 계산하면 {steps}. 그래서 {expr} = {r_iya}.", "자리별로 계산해 보면 {steps}. 따라서 {expr} = {r_iya}.",
           "{steps}. 그러니까 {expr} = {r_iya}."],
    "en": ["Column by column from the ones: {steps}. So {expr} = {r}.", "Working it out: {steps}. That gives {expr} = {r}.",
           "{steps}. So {expr} = {r}."],
    "ja": ["一の位から計算すると、{steps}。だから{expr} = {r}です。", "位ごとに計算すると、{steps}。答えは{expr} = {r}です。"],
    "zh-Hans": ["从个位算起：{steps}。所以{expr} = {r}。", "按位计算：{steps}。所以{expr} = {r}。"],
    "zh-Hant": ["從個位算起：{steps}。所以{expr} = {r}。", "按位計算：{steps}。所以{expr} = {r}。"],
    "ru": ["Считаем по разрядам с единиц: {steps}. Значит, {expr} = {r}.", "Решение: {steps}. Ответ: {expr} = {r}."],
    "es": ["Por columnas, desde las unidades: {steps}. Así que {expr} = {r}.",
           "Calculo cada columna desde las unidades: {steps}. El resultado es {expr} = {r}.",
           "Vamos columna por columna desde las unidades: {steps}. Así que el resultado es {expr} = {r}.",
           "Por columnas: {steps}. Así que {expr} = {r}."],
    "pt": ["Por colunas, a partir das unidades: {steps}. Então {expr} = {r}.",
           "Calculando cada coluna a partir das unidades: {steps}. Portanto, {expr} = {r}.",
           "Vamos coluna por coluna, começando pelas unidades: {steps}. Então o resultado é {expr} = {r}.",
           "Por colunas: {steps}. Então {expr} = {r}."],
}
# a - b with b > a: compute b - a, then the sign
NEG = {"ko": "{b}이(가) 더 크니까 {b} - {a}를 계산하면 {steps}. 그래서 {expr} = {r_iya}.",
       "en": "{b} is larger, so compute {b} - {a}: {steps}. So {expr} = {r}.",
       "ja": "{b}のほうが大きいので{b} - {a}を計算すると、{steps}。だから{expr} = {r}です。",
       "zh-Hans": "{b}更大，先算{b} - {a}：{steps}。所以{expr} = {r}。",
       "zh-Hant": "{b}更大，先算{b} - {a}：{steps}。所以{expr} = {r}。",
       "ru": "{b} больше, поэтому считаем {b} - {a}: {steps}. Значит, {expr} = {r}.",
       "es": "{b} es mayor, así que calculamos {b} - {a}: {steps}. Así que {expr} = {r}.",
       "pt": "{b} é maior, então calculamos {b} - {a}: {steps}. Logo {expr} = {r}."}
# exact division: the multiplication that checks it, then the quotient last
DIV = {"ko": "{b} × {q} = {a}이니까, 나누면 {a} ÷ {b} = {q_iya}.", "en": "{b} × {q} = {a}, so {a} ÷ {b} = {q}.",
       "ja": "{b} × {q} = {a}なので、{a} ÷ {b} = {q}です。", "zh-Hans": "因为{b} × {q} = {a}，所以{a} ÷ {b} = {q}。",
       "zh-Hant": "因為{b} × {q} = {a}，所以{a} ÷ {b} = {q}。", "ru": "{b} × {q} = {a}, значит, {a} ÷ {b} = {q}.",
       "es": "{b} × {q} = {a}, así que {a} ÷ {b} = {q}.", "pt": "{b} × {q} = {a}, então {a} ÷ {b} = {q}."}
SMALL = {"ko": "{expr} = {r_iya}.", "en": "{expr} = {r}.", "ja": "{expr} = {r}です。", "zh-Hans": "{expr}，等于{r}。",
         "zh-Hant": "{expr}，等於{r}。", "ru": "Ответ: {expr} = {r}.", "es": "Es fácil: {expr} = {r}.", "pt": "É fácil: {expr} = {r}."}


LONG = 110   # held-out arithmetic inputs count a reply over 120 characters as not clean


def digits(n: int) -> list[int]:
    return [int(c) for c in reversed(str(n))]


def add_steps(a: int, b: int) -> list[str]:
    da, db = digits(a), digits(b)
    steps, carry = [], 0
    for i in range(max(len(da), len(db))):
        x, y = (da[i] if i < len(da) else 0), (db[i] if i < len(db) else 0)
        s = x + y + carry
        steps.append(f"{x}+{y}+1={s}" if carry else f"{x}+{y}={s}")
        carry = s // 10
    return steps


def sub_steps(a: int, b: int) -> list[str]:
    """a >= b, column subtraction with the borrowed digit shown."""
    da, db = digits(a), digits(b)
    steps, borrow = [], 0
    for i in range(len(da)):
        x = da[i] - borrow
        y = db[i] if i < len(db) else 0
        if x < y:
            steps.append(f"{x + 10}-{y}={x + 10 - y}")
            borrow = 1
        else:
            steps.append(f"{x}-{y}={x - y}")
            borrow = 0
    return steps


def mul1_steps(a: int, m: int) -> list[str]:
    """a × one digit m, column by column with the carry added."""
    steps, carry = [], 0
    for x in digits(a):
        p = x * m + carry
        steps.append(f"{x}×{m}+{carry}={p}" if carry else f"{x}×{m}={p}")
        carry = p // 10
    return steps


def working(op: str, a: int, b: int) -> tuple[str, int] | None:
    """(steps text, result) for a op b, or None when no working is needed."""
    if op == "+":
        return (None if a < 10 and b < 10 else ", ".join(add_steps(a, b))), a + b
    if op == "-":
        hi, lo = max(a, b), min(a, b)
        return (None if hi < 10 else ", ".join(sub_steps(hi, lo))), a - b
    if op == "×":
        if a < 10 and b < 10:
            return None, a * b
        if b < 10:
            return ", ".join(mul1_steps(a, b)) + f" → {a * b}", a * b
        if a < 10:
            a, b = b, a
            return ", ".join(mul1_steps(a, b)) + f" → {a * b}", a * b
        t, u = divmod(b, 10)
        p1, p2 = a * u, a * t * 10
        parts = []
        if u:
            parts.append(f"{a}×{u}: " + ", ".join(mul1_steps(a, u)) + f" → {p1}")
        parts.append(f"{a}×{t * 10} = {p2}" if t == 1 else f"{a}×{t}: " + ", ".join(mul1_steps(a, t)) + f" → {a * t}, ×10 = {p2}")
        if u:
            parts.append(f"{p1}+{p2}: " + ", ".join(add_steps(p1, p2)))
        return "; ".join(parts), a * b
    raise ValueError(op)


def operands(op: str, rng: random.Random) -> tuple[int, int]:
    def num():
        k = rng.choice((1, 2, 2, 3, 3))
        return rng.randint(0 if k == 1 else 10 ** (k - 1), 10 ** k - 1)
    if op in "+-":
        return num(), num()
    if op == "×":
        kind = rng.random()
        if kind < 0.45:
            return rng.randint(2, 999), rng.randint(2, 9)
        if kind < 0.85:
            return rng.randint(10, 99), rng.randint(10, 29)
        return rng.randint(2, 9), rng.randint(2, 9)
    b = rng.randint(2, 12)
    return b * rng.randint(1, 50), b


PROMPT_SYM = {"+": ("+",), "-": ("-",), "×": ("×", "*", "x"), "÷": ("÷", "/")}
OPKEY = {"+": "add", "-": "sub", "×": "mul", "÷": "div"}


def prompt(lang: str, op: str, a: int, b: int, rng: random.Random) -> str:
    if rng.random() < 0.55:
        sym = rng.choice(PROMPT_SYM[op])
        return rng.choice(ARITH_TPL[lang]).format(a=a, b=b, op=sym)
    t = rng.choice(ARITH_Q[lang][OPKEY[op]])
    return t.format(a=a, b=b, a_eul=josa(str(a), "을/를"), b_eun=josa(str(b), "은/는"), b_eul=josa(str(b), "을/를"))


def reply(lang: str, op: str, a: int, b: int, rng: random.Random) -> tuple[str, int]:
    if op == "÷":
        q = a // b
        return DIV[lang].format(a=a, b=b, q=q, q_iya=iya(str(q))), q
    steps, r = working(op, a, b)
    expr = f"{a} {op} {b}"
    fmt = {"expr": expr, "r": r, "r_iya": iya(str(r)), "a": a, "b": b, "steps": steps}
    if steps is None:
        return SMALL[lang].format(**fmt), r
    if op == "-" and b > a:
        t = NEG[lang]
        if lang == "ko":
            t = t.replace("{b}이(가)", josa(str(b), "이/가")).replace("{b} - {a}를", f"{b} - " + josa(str(a), "을/를"))
        return t.format(**fmt), r
    text = rng.choice(FRAME[lang]).format(**fmt)
    if len(text) > LONG:   # long working (two-digit multipliers): the shortest frame of the language
        text = min((f.format(**fmt) for f in FRAME[lang]), key=len)
    return text, r


def eval_triples() -> set:
    """(a, op, b) of every arithmetic evaluation item, so the same calculation is never trained."""
    from ..answerscore import numbers
    out = set()
    for f in list((ROOT / "data").glob("eval*/*.jsonl")):
        if f.parent.name == "eval_arith":
            continue   # the generalization set is built from this set's complement (scripts/arith_generalization.py)
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            q = r.get("prompt") or r.get("q") or ""
            m = re.search(r"(\d+)\s*([+\-*/×÷xX]|더하기|빼기|곱하기|나누기|plus|minus|times|divided by)\s*(\d+)", q)
            if m:
                out.add(frozenset((int(m.group(1)), int(m.group(3)))))
    from .inputs_eval import build as _b  # the held-out input suite is generated, not stored
    try:
        for it in _b():
            if it.get("category") == "arithmetic":
                ns = [int(x) for x in numbers(it["prompt"])]
                if len(ns) >= 2:
                    out.add(frozenset(map(abs, ns[:2])))
    except Exception:
        pass
    return out


def check(lang: str, q: str, text: str, r: int) -> str | None:
    from ..answerscore import numbers
    from ..arith import arithmetic_reasons
    from ..checks import CONTEXT_DEFECTS, FORM_DEFECTS, check_reply
    if arithmetic_reasons(text):
        return "wrong_arithmetic"
    ns = numbers(text)
    if not ns or ns[-1] != float(r):
        return "last_number"
    res = check_reply(q, text, lang=lang)
    # the defects that make a reply not strict; the grounding heuristics (invented numbers,
    # off topic) flag every intermediate number of a worked answer and are not used for arithmetic
    bad = sorted(set(res.reasons) & (FORM_DEFECTS | CONTEXT_DEFECTS))
    if bad:
        return "check:" + ",".join(bad)
    return None


def build(per_lang: int = PER_LANG, seed: int = SEED):
    from ..evalguard import EvalGuard
    rng = random.Random(seed)
    guard = EvalGuard()
    banned = eval_triples()
    rows, drops, seen = [], Counter(), set()
    ops = ["+"] * 35 + ["-"] * 30 + ["×"] * 25 + ["÷"] * 10
    for lang in LANGS:
        made = tries = 0
        while made < per_lang and tries < per_lang * 6:
            tries += 1
            op = rng.choice(ops)
            a, b = operands(op, rng)
            if frozenset((a, b)) in banned:
                drops["eval_operands"] += 1
                continue
            q = prompt(lang, op, a, b, rng)
            text, r = reply(lang, op, a, b, rng)
            if len(text) <= LONG - 10:
                text = style(text, lang, rng, 0.3)
            if (lang, q) in seen:
                drops["duplicate"] += 1
                continue
            bad = check(lang, q, text, r)
            msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": text}]
            if not bad and guard.messages_reason(msgs):
                bad = "eval_overlap"
            if bad:
                drops[bad.split(":")[0]] += 1
                continue
            seen.add((lang, q))
            gid = "arith-" + hashlib.sha1(f"{lang}|{q}".encode()).hexdigest()[:20]
            rows.append({"messages": msgs, "source": "rel-arith-steps", "group": gid, "lang": lang, "context": None,
                         "category": "arith_steps", "situation": "arith_steps", "op": op, "origin": "generated",
                         "generator": GENERATOR, "license": LICENSE, "checked": "arith:code+check_reply+eval",
                         "answer_number": r})
            made += 1
    return rows, drops


def stats(rows, drops):
    by = Counter((r["lang"], r["op"]) for r in rows)
    lens = sorted(len(r["messages"][1]["content"]) for r in rows)
    return {"rows": len(rows), "drops": dict(drops), "by_lang_op": {f"{k[0]} {k[1]}": v for k, v in sorted(by.items())},
            "reply_chars_median": lens[len(lens) // 2], "reply_chars_p95": lens[int(len(lens) * 0.95)],
            "generator": GENERATOR, "seed": SEED}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args(argv)
    rows, drops = build()
    st = stats(rows, drops)
    if a.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        st["sha256"] = hashlib.sha256(OUT.read_bytes()).hexdigest()
        OUT.with_suffix(".stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()
