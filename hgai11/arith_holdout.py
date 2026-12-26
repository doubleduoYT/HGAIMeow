"""Protect v1 probe operands across languages, operators and operand order."""
import json
import re
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "data/eval_arith/arith_gen_v1.jsonl"


def pair(item):
    return tuple(sorted((item["a"], item["b"])))


def reserved():
    pairs = {pair(i) for i in map(json.loads, ITEMS.read_text(encoding="utf-8").splitlines()) if i["bucket"] != "seen"}
    if len(pairs) != 288:
        raise ValueError("Incomplete arithmetic holdout")
    return pairs


def overlaps(messages, pairs):
    for m in messages:
        if m["role"] == "user":
            ns = sorted(int(n[-4:]) for n in re.findall(r"\d+", m["content"]) if len(n.lstrip("0")) <= 4)
            for p in combinations(ns, 2):
                if p in pairs:
                    yield p


def slices(item):
    a, b = item["a"], item["b"]
    if item["answer"] < 0:
        yield "negative"
    if max(a, b) >= 10:
        yield "multi_digit"
    if item["op"] == "-" and a < b:
        a, b = b, a  # magnitude subtraction
    place = 10
    while place <= 10 * max(a, b):
        if item["op"] == "+" and a % place + b % place >= place:
            yield "carry"
            break
        if item["op"] == "-" and a % place < b % place:
            yield "borrow"
            break
        place *= 10
