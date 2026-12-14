"""Check final numeric answers independently from the rendered questions."""

import json
import re
from collections import Counter

from ..langs import lang_share


def correct(kind, q, a):
    numbers = lambda s: list(map(int, re.findall(r"\d+", s)))
    x, y = numbers(q), numbers(a)
    if kind == "clock":
        h, m, d = x
        return y[-2:] == list(divmod(h * 60 + m + d, 60))
    if kind == "units":
        n = x[0]
        if n >= 60:
            return y[-2:] == list(divmod(n, 60))
        return y[-1] == n * (1000 if "킬로그램" in q or "kilogram" in q else 100)
    if kind == "change":
        p, k, pay = x[-3:]
        return y[-1] == pay - p * k
    if kind == "percent":
        pct = int(re.search(r"(\d+)%", q)[1])
        x.remove(pct)
        discount = any(
            word in q
            for word in (
                "할인",
                "off",
                "引き",
                "原价",
                "原價",
                "Скидка",
                "descuento",
                "desconto",
            )
        )
        return y[-1] * 100 == x[0] * (100 - pct if discount else pct)
    if kind == "order":
        u, v, w = x
        expected = (u + v) * w if "(" in q else u + (-1 if " - " in q else 1) * v * w
        return y[-1] == expected
    if kind == "average":
        return y[-1] * 3 == sum(x)
    u, v = x[:2]
    if kind == "rect":
        return y[-1] == (2 * (u + v) if "(" in a else u * v)
    if kind == "equation":
        return y[-1] + u == v if "+" in q else y[-1] * u == v
    if kind == "div":
        return y[-1] * min(u, v) == max(u, v)
    return y[-1] == {"add": u + v, "mul": u * v, "sub": u - v}[kind]


def audit(rows):
    prompts, answers, shapes = Counter(), Counter(), Counter()
    langs, cats, errors = Counter(), Counter(), Counter()
    for r in rows:
        m = r["messages"]
        q, a = m[0]["content"], m[-1]["content"]
        lang, cat = r["lang"], r["category"]
        langs[lang] += 1
        cats[cat] += 1
        prompts[re.sub(r"\s+", "", q.casefold())] += 1
        shapes[re.sub(r"\d+", "#", q)] += 1
        answers[a] += 1
        if cat == "math" and not correct(r["method"].split(":")[1], q, a):
            errors[r["method"] + lang] += 1
        if lang_share(q.splitlines()[0], lang) < 0.45:
            errors["prompt_script:" + lang] += 1
        if (
            cat not in ("coding", "logic", "math")
            and lang_share(a, r.get("reply_lang", lang)) < 0.45
        ):
            errors["answer_script:" + lang] += 1
    return dict(
        rows=len(rows),
        languages=langs,
        categories=cats,
        duplicate_prompt_rate=1 - len(prompts) / len(rows),
        distinct_answers=len(answers),
        numeric_shapes=len(shapes),
        max_shape=max(shapes.values()),
        checks_flagged=errors,
    )


if __name__ == "__main__":
    from .build import build

    print(json.dumps(audit(build()), indent=2))
