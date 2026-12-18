"""Reproducible pi-ml candidates. Keep aligned translations in one split."""

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from . import banks_en, banks_ko
from .common import record
from .math_gen import make_math
from ..translate import translate_request

LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")
CODE = (
    "이 Python 식의 값은?",
    "What does this Python expression return?",
    "このPython式の値は？",
    "这个 Python 表达式的值是多少？",
    "這個 Python 運算式的值是多少？",
    "Чему равно это выражение в Python?",
    "¿Qué devuelve esta expresión de Python?",
    "Qual é o valor desta expressão em Python?",
)
LOGIC = (
    "참인지 거짓인지 판단해 줘.",
    "Is the following statement true or false?",
    "次の命題は真か偽か？",
    "下列命题是真是假？",
    "下列命題是真是假？",
    "Истинно или ложно следующее утверждение?",
    "¿Es verdadera o falsa esta proposición?",
    "Esta proposição é verdadeira ou falsa?",
)
BOOL = [
    ("거짓", "참"),
    ("false", "true"),
    ("偽", "真"),
    ("假", "真"),
    ("假", "真"),
    ("ложно", "истинно"),
    ("falso", "verdadero"),
    ("falso", "verdadeiro"),
]


def pair(lang, category, q, a, method, rng=None, **kw):
    return record(
        lang,
        category,
        [("user", q), ("assistant", a)],
        method,
        rng,
        cat_rate=0.28,
        **kw,
    )


def aligned(rng):
    lines = (
        Path(__file__).with_name("parallel.txt").read_text(encoding="utf8").splitlines()
    )
    for i, line in enumerate(lines):
        if line.startswith("#"):
            category, turns = line[2:], []
            continue
        row = dict(zip(LANGS, line.split("|"), strict=True))
        turns.append(row)
        for lang, text in row.items():
            for target, answer in row.items():
                if (
                    lang == target
                    or lang.startswith("zh-")
                    and target.startswith("zh-")
                ):
                    continue
                q = translate_request(text, lang, target, rng)
                yield pair(
                    lang,
                    "translation",
                    q,
                    answer,
                    "parallel",
                    reply_lang=target,
                    concept=i if category == "phrases" else i - len(turns) + 1,
                )
            if category != "phrases" and len(turns) == 4:
                yield record(
                    lang,
                    category,
                    [
                        ("user" if j % 2 == 0 else "assistant", t[lang])
                        for j, t in enumerate(turns)
                    ],
                    "context",
                    rng,
                    cat_rate=0.2,
                    concept=i - 3,
                )


def original(lang, bank, rng):
    for topic, block in bank.DAILY.items():
        for q, a in zip(block["q"], block["a"]):
            yield pair(lang, "daily", q, a, "daily:" + topic, rng)
    for qs, a in bank.KNOWLEDGE:
        for q in qs:
            yield pair(lang, "knowledge", q, a, "fact", rng)
    for topic, block in bank.EMOTIONS.items():
        for s, r in block["sits"]:
            q = block["u"][0].format(s=s)
            a = " ".join(rng.choice(block[k]).format(r=r) for k in ("e", "s"))
            yield pair(lang, "emotion", q, a, "emotion:" + topic)
    for topic in ("who", "maker", "name", "dev"):
        for q in bank.IDENTITY_Q[topic]:
            a = " ".join(rng.choice(opts) for opts in bank.IDENTITY_A[topic]).strip()
            yield pair(lang, "identity", q, a, "identity:" + topic, rng)


def exercises(i, lang, rng):
    for _ in range(1400):
        kind, q, a = make_math(lang, rng)
        yield pair(lang, "math", q, a, "math:" + kind, rng)
    for _ in range(16):
        x = rng.sample(range(-15, 30), 6)
        n = rng.randrange(2, 5)
        # Each expression is paired with a separately computed reference.
        for expr, ref in [
            (f"{x}[::-1]", list(reversed(x))),
            (f"{x}[1::2]", [x[1], x[3], x[5]]),
            (f"{x}[-{n}:]", x[len(x) - n :]),
            (f"{x}[:{n}]", x[:n]),
            (f"sorted({x})", sorted(x)),
            (f"list(enumerate({x}))", list(enumerate(x))),
            (f"sum({x})", sum(x)),
            (f"min({x}), max({x})", (min(x), max(x))),
            (f"divmod({x[0]}, {n})", (x[0] // n, x[0] % n)),
            (f"[v for v in {x} if v > 0]", [v for v in x if v > 0]),
            (f"[abs(v) for v in {x}]", list(map(abs, x))),
            (f"[v**2 for v in {x}]", [v * v for v in x]),
            (f"list(zip({x}[:3], {x}[3:]))", list(zip(x[:3], x[3:]))),
            (f"list(range({x[0]}, {x[0] + 12}, {n}))", list(range(x[0], x[0] + 12, n))),
            (f"{x}.index({x[n]})", n),
            (f"{x} + [{n}]", x + [n]),
            (f"[v % {n} for v in {x}]", [v % n for v in x]),
            (f"sorted({x}, reverse=True)", sorted(x, reverse=True)),
            (f"{x}[{n}:] + {x}[:{n}]", x[n:] + x[:n]),
            (f"list(map(str, {x}))", list(map(str, x))),
        ]:
            yield pair(lang, "coding", CODE[i] + "\n" + expr, repr(ref), "python")
    for _ in range(40):
        a, b, c = rng.sample(range(1, 51), 3)
        left, right = f"{a} < {b}", f"{b} < {c}"
        for op, truth in [
            ("∧", a < b < c),
            ("∨", a < b or b < c),
            ("⇒", a >= b or b < c),
            ("⇔", (a < b) == (b < c)),
        ]:
            q = f"{LOGIC[i]}\n({left}) {op} ({right})"
            no, yes = BOOL[i]
            atext = f"{BOOL[i][a < b]} {op} {BOOL[i][b < c]} = {yes if truth else no}"
            yield pair(lang, "logic", q, atext, "logic:" + op)


def build(seed=11):
    rng = random.Random(seed)
    rows, seen, counts = [], set(), Counter()

    def add(r):
        q = r["messages"][0]["content"]
        key = re.sub(r"\s+", "", q.casefold())
        shape = re.sub(r"\d+", "#", key)
        if key in seen or counts[shape] >= 28:
            return
        counts[shape] += 1
        seen.add(key)
        concept = r.get("provenance", {}).get("concept")
        group = str(concept) if concept is not None else r["messages"][-1]["content"]
        r["context"] = None
        r["group"] = "gen-" + hashlib.sha256(group.encode()).hexdigest()[:20]
        rows.append(r)

    for r in aligned(rng):
        add(r)
    for i, lang in enumerate(LANGS):
        if i < 2:
            for r in original(lang, (banks_ko, banks_en)[i], rng):
                add(r)
        for r in exercises(i, lang, rng):
            add(r)
    return rows


if __name__ == "__main__":
    for row in build():
        print(json.dumps(row, ensure_ascii=False))
