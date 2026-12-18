"""One leakage rule for every training-data path (SFT build, V12 generator, audit).

A training row is rejected when a user turn
  * equals an evaluation prompt (whitespace and case ignored; also catches "ㄴ", "???");
    the short input-understanding prompts (evalsets.protected_short) are protected this
    way and by near-duplicate only,
  * contains one, or shares a 24-character span with one (dataprep.OverlapIndex), or
  * is a near-duplicate of one: character 3-gram Jaccard >= 0.7,
or when an assistant turn contains a website reference answer.
"""
from __future__ import annotations

import re

NEAR_DUP = 0.7


def grams(s: str, n: int = 3) -> set:
    s = re.sub(r"[\W_]+", "", s.casefold())
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def _exact_key(s: str) -> str:
    return re.sub(r"\s+", "", s.casefold())


class EvalGuard:
    def __init__(self, texts=None, answers=None, skills: bool = True):
        from .dataprep import OverlapIndex
        from .evalsets import protected_answers, protected_texts
        self.texts = [t for t in (texts if texts is not None else protected_texts(skills=skills)) if t]
        self.idx = OverlapIndex(stride=1)
        for t in self.texts:
            self.idx.add(t)
        self.ans = OverlapIndex(stride=1)
        for t in (answers if answers is not None else protected_answers()):
            self.ans.add(t)
        short = []
        if texts is None:
            from .evalsets import protected_short
            short = [t for t in protected_short() if t]
        self.exact = {_exact_key(t) for t in self.texts + short}
        self.buckets = {}
        for t in self.texts + [t for t in short if len(t) >= 8]:
            if 4 <= len(t) <= 200:
                g = grams(t)
                for x in g:
                    self.buckets.setdefault(x, []).append((g, t))

    def near(self, q: str) -> str | None:
        if len(q) > 200:
            return None
        g = grams(q)
        seen = set()
        for x in g:
            for h, t in self.buckets.get(x, ()):
                if t in seen:
                    continue
                seen.add(t)
                if len(g & h) / len(g | h) >= NEAR_DUP:
                    return t
        return None

    def user_reason(self, text: str) -> str | None:
        if _exact_key(text) in self.exact:
            return "exact"
        if self.idx.hits(text):
            return "span"
        if self.near(text):
            return "near_duplicate"
        return None

    def answer_reason(self, text: str) -> str | None:
        return "answer" if self.ans.hits(text) else None

    def messages_reason(self, messages) -> str | None:
        for m in messages:
            r = self.user_reason(m["content"]) if m["role"] == "user" else self.answer_reason(m["content"])
            if r:
                return r
        return None
