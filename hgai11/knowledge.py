"""Reviewed knowledge cards (data/knowledge/*.jsonl) and a small matcher.

The v10 character-trigram retriever confuses near-identical strings
("한국의 수도는?" -> 영국). Here a question matches a card only if the
question's content words (weighted by rarity across cards) are found in the
card's questions or answer, as substrings so particles and compounds still
match ("한국" in "대한민국", "재귀함수가" -> "재귀").
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from .checks import _KO_STOP

BASE_DIR = Path(__file__).resolve().parent.parent
_EN_STOP = {"the", "a", "an", "is", "are", "was", "were", "what", "who", "how", "why", "when", "where", "which", "do",
            "does", "did", "of", "in", "on", "to", "and", "for", "it", "its", "me", "tell", "about", "can", "you",
            "your", "i", "my", "there", "this", "that", "with", "from", "s", "whats", "what's", "many", "much"}
_Q_STOP = _KO_STOP | {"제일", "가장", "얼마", "무슨", "어느", "몇도", "몇개", "몇살", "만들", "했어", "하는", "알려", "궁금"}


SYNONYMS = {"우리나라": "대한민국", "제일": "가장", "젤": "가장", "biggest": "largest", "highest": "tallest"}


def content_terms(text: str) -> set[str]:
    for a, b in SYNONYMS.items():
        text = text.replace(a, b)
    ko = {w[:2] for w in re.findall(r"[가-힣]{2,}", text)} - _Q_STOP
    en = {w for w in re.findall(r"[a-z][a-z0-9+#]{1,}", text.lower())} - _EN_STOP
    nums = set(re.findall(r"\d+", text))  # "1차" vs "2차 세계대전"
    return ko | en | nums


@dataclass
class Card:
    id: str
    lang: str
    questions: list
    answer: str
    q_text: str
    a_text: str


@dataclass
class KnowledgeHit:
    card: Card
    score: float


class KnowledgeIndex:
    def __init__(self, directory: Path | None = None):
        directory = Path(directory or BASE_DIR / "data" / "knowledge")
        self.cards: list[Card] = []
        for p in sorted(directory.glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("reviewed") is False:
                    continue
                self.cards.append(Card(r["id"], r["lang"], r["questions"], r["answer"],
                                       " ".join(r["questions"]).lower(), r["answer"].lower()))
        n = max(1, len(self.cards))
        df = {}
        for c in self.cards:
            for t in content_terms(c.q_text + " " + c.a_text):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log((n + 1) / (d + 0.5)) for t, d in df.items()}
        self.unknown_idf = math.log((n + 1) / 0.5)

    def search(self, q: str, lang: str | None = None, k: int = 3) -> list[KnowledgeHit]:
        terms = content_terms(q)
        if not terms:
            return []
        weight = {t: self.idf.get(t, self.unknown_idf) for t in terms}
        total = sum(weight.values())
        hits = []
        for c in self.cards:
            if lang and c.lang != lang:
                continue
            got = 0.0
            q_hits = 0
            q_text = c.q_text
            for v in SYNONYMS.items():
                q_text = q_text.replace(*v)
            for t, w in weight.items():
                if t in q_text:
                    got += w
                    q_hits += 1
                elif t in c.a_text:
                    got += 0.6 * w
            if q_hits == 0:
                continue
            # Reverse coverage: how much of the closest card question the user's words cover,
            # so "가장 큰 행성" beats "가장 작은 행성" for "제일 큰 행성".
            back = max((len(content_terms(v) & terms) / max(1, len(content_terms(v))) for v in c.questions), default=0)
            hits.append(KnowledgeHit(c, (got / total) * (0.75 + 0.25 * back)))
        hits.sort(key=lambda h: -h.score)
        return hits[:k]

    def best(self, q: str, lang: str | None = None, min_score: float = 0.62, margin: float = 0.05):
        """The single matching card, or None if nothing matches well or two cards tie."""
        hits = self.search(q, lang, k=2)
        if not hits or hits[0].score < min_score:
            return None
        if len(hits) > 1 and hits[0].score - hits[1].score < margin and hits[1].score >= min_score:
            # Prefer the card whose questions cover more of the question words.
            return hits[0] if _q_cover(q, hits[0].card) > _q_cover(q, hits[1].card) else None
        return hits[0]


def _q_cover(q, card):
    return sum(t in card.q_text for t in content_terms(q))
