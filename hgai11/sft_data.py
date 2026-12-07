"""Build chat SFT data for v11.

Differences from the v10 pair dataset:
- No prefix-spam paraphrases ("궁금한데 ...") and no calculator pairs
  (arithmetic is handled by the rule engine, not the language model).
- At most `max_q_per_answer` questions per identical answer (v10 repeated
  some answers 100+ times).
- Grounded examples: the <|context|> holds the correct reference card in a
  *plain* style plus distractor cards; the target is the cat-styled answer.
  The model learns to pick the right card and restyle it, not to copy.
- Abstention examples: the context does not contain the asked detail, so the
  target says it cannot confirm it.
- Multi-turn: hand-written dialogues and stitched conversations.
- Reviewed teacher/human data from data/review/accepted.jsonl only.
- Validation split by answer group, so val answers are unseen in training.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from .corpus import BASE_DIR, _strip_nyang

GAME_KO = {"Minecraft": "마인크래프트", "Roblox": "로블록스", "ADOFAI": "얼불춤", "Terraria": "테라리아",
           "Stardew Valley": "스타듀 밸리", "Undertale": "언더테일", "Deltarune": "델타룬",
           "Hollow Knight": "할로우 나이트", "Celeste": "셀레스트", "Tetris": "테트리스",
           "Among Us": "어몽어스", "Cuphead": "컵헤드", "DOOM": "둠", "Factorio": "팩토리오",
           "Subnautica": "서브노티카", "Geometry Dash": "지오메트리 대시", "Portal 2": "포탈 2",
           "Slay the Spire": "슬레이 더 스파이어", "The Sims 4": "심즈 4"}
UNKNOWN_ASKS_KO = ["{g} 출시일 정확히 언제야?", "{g} 가격 얼마야?", "{g} 개발자는 몇 살이야?",
                   "{g} 성우는 누구야?", "{g} 판매량 몇 장이야?"]
UNKNOWN_ASKS_EN = ["What is the exact release date of {g}?", "How much does {g} cost?",
                   "How old is the developer of {g}?", "Who is the voice actor in {g}?",
                   "How many copies has {g} sold?"]
UNKNOWN_KO = ["지금 가진 자료에는 그 내용이 없어서 확인해 줄 수 없다냥. 공식 출처를 알려주면 같이 볼 수 있다냥.",
              "그건 확실한 근거가 없어서 지어내지 않을게다냥. 공식 사이트나 스토어 페이지를 확인하는 게 좋겠다냥.",
              "음, 그 정보는 내 자료에 없다냥. 틀린 걸 말하는 것보다 모른다고 하는 게 낫다냥."]
UNKNOWN_EN = ["I don't have a verified source for that detail, meow. An official page would be the safest place to check.",
              "That isn't in my reference material, so I won't guess, meow."]
CONCEPT_ASKS_KO = ["{t}가 뭐야?", "{t} 쉽게 설명해줘", "{t}에 대해 알려줘", "{t}는 어디에 써?"]


def _group(text: str) -> str:
    return hashlib.md5(re.sub(r"\W+", "", text.lower()).encode()).hexdigest()


def _rec(messages, source, context=None, group=None):
    final = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), "")
    return {"messages": messages, "context": context, "source": source, "group": group or _group(final)}


def _single(q, a, source, context=None, group=None):
    return _rec([{"role": "user", "content": q}, {"role": "assistant", "content": a}], source, context, group)


def legacy_examples(max_q_per_answer: int = 2, rng: random.Random | None = None):
    from build_dataset import is_obsolete_pair, parse_pairs

    rng = rng or random.Random(0)
    by_answer = defaultdict(list)
    for name in ("train.txt", "train_v10_extra.txt", "train_en.txt"):
        p = BASE_DIR / name
        if not p.exists():
            continue
        for q, a in parse_pairs(p.read_text(encoding="utf-8")):
            if a.startswith("계산하면") or is_obsolete_pair(q, a) or re.fullmatch(r"[\d\s+\-*/×÷x^().=?]+", q) \
                    or (re.search(r"\d+\D+\d+", q) and re.search(r"\d", a)):
                continue
            if q not in by_answer[a]:
                by_answer[a].append(q)
    out = []
    for a, qs in by_answer.items():
        rng.shuffle(qs)
        for q in qs[:max_q_per_answer]:
            out.append(_single(q, a, "legacy"))
    return out


def card_line(game: str | None, text: str) -> str:
    return f"[{game}] {text}" if game else f"- {text}"


def _context(cards: list[str], rng: random.Random) -> str:
    cards = list(dict.fromkeys(cards))
    rng.shuffle(cards)
    return "\n".join(cards)


def game_examples(rng: random.Random, distractors: int = 2):
    from nyang_style_v14 import nyangify

    facts = json.loads((BASE_DIR / "game_facts_v13.json").read_text(encoding="utf-8"))
    out = []
    for item in facts:
        group = f"game:{item['game']}:{item['id']}"
        for lang in ("ko", "en"):
            others = [f for f in facts if f is not item]
            cards = [card_line(item["game"], item["a_" + lang])]
            cards += [card_line(f["game"], f["a_" + lang]) for f in rng.sample(others, distractors)]
            answer = nyangify(item["a_" + lang], lang)
            out.append(_single(item["q_" + lang], answer, "game-grounded", _context(cards, rng), group))
    games = sorted({f["game"] for f in facts})
    for game in games:
        same = [f for f in facts if f["game"] == game]
        for lang, asks, replies in (("ko", UNKNOWN_ASKS_KO, UNKNOWN_KO), ("en", UNKNOWN_ASKS_EN, UNKNOWN_EN)):
            name = GAME_KO.get(game, game) if lang == "ko" else game
            for ask in rng.sample(asks, 2):
                cards = [card_line(f["game"], f["a_" + lang]) for f in same[:2]]
                out.append(_single(ask.format(g=name), rng.choice(replies), "abstain",
                                   _context(cards, rng), f"abstain:{lang}:{rng.randrange(3)}"))
    return out


def concept_examples(rng: random.Random, context_prob: float = 0.6, distractors: int = 2):
    from build_dataset import CURATED_FACTS

    terms = list(CURATED_FACTS)
    out = []
    for term, answer in CURATED_FACTS.items():
        group = "concept:" + _group(answer)
        for ask in rng.sample(CONCEPT_ASKS_KO, 2):
            q = ask.format(t=term)
            if rng.random() < context_prob:
                cards = [card_line(None, _strip_nyang(answer))]
                cards += [card_line(None, _strip_nyang(CURATED_FACTS[t]))
                          for t in rng.sample([t for t in terms if t != term], distractors)]
                out.append(_single(q, answer, "concept-grounded", _context(cards, rng), group))
            else:
                out.append(_single(q, answer, "concept", None, group))
    knowledge = json.loads((BASE_DIR / "knowledge.json").read_text(encoding="utf-8"))
    for q, a in knowledge.get("required_answers", {}).items():
        out.append(_single(q, a if "냥" in a else a + "냥", "identity"))
    return out


def jsonl_examples(path: Path, source: str):
    out = []
    if not path.exists():
        return out
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("reviewed") is False:
            continue
        out.append(_rec(rec["messages"], source, rec.get("context"), rec.get("group") or f"{path.stem}:{i}"))
    return out


def dialogue_examples():
    out = []
    for p in sorted((BASE_DIR / "data" / "dialogues").glob("*.jsonl")):
        out += jsonl_examples(p, "dialogue")
    out += jsonl_examples(BASE_DIR / "data" / "review" / "accepted.jsonl", "reviewed")
    return out


def stitch(examples, rng: random.Random, n: int):
    """Join unrelated context-free exchanges into multi-turn conversations."""
    pool = [e for e in examples if not e["context"] and len(e["messages"]) == 2]
    out = []
    for _ in range(n if pool else 0):
        k = rng.choice((2, 3))
        parts = rng.sample(pool, min(k, len(pool)))
        msgs = [m for p in parts for m in p["messages"]]
        out.append(_rec(msgs, "stitched", None, parts[-1]["group"]))
    return out


def build_sft(seed: int = 0, val_pct: int = 5, stitch_ratio: float = 0.25, dialogue_repeat: int = 4):
    rng = random.Random(seed)
    base = legacy_examples(rng=rng) + game_examples(rng) + concept_examples(rng) + dialogue_examples()
    val_groups = {g for g in {e["group"] for e in base}
                  if int(hashlib.md5(g.encode()).hexdigest()[:8], 16) % 100 < val_pct}
    # Grounded examples stay in training: they test card selection, not memorization.
    is_val = lambda e: e["group"] in val_groups and e["source"] in ("legacy", "concept", "dialogue")
    train = [e for e in base if not is_val(e)]
    val = [e for e in base if is_val(e)]
    train += stitch(train, rng, int(len(train) * stitch_ratio))
    # Hand-written / reviewed multi-turn dialogues are few but carry the
    # natural conversational style: oversample them.
    train += [e for e in train if e["source"] in ("dialogue", "reviewed")] * (dialogue_repeat - 1)
    rng.shuffle(train)
    stats = defaultdict(int)
    for e in train:
        stats[e["source"]] += 1
    return train, val, dict(stats)


def write_jsonl(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
