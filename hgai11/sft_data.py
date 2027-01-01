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

v12 data balance (see stats.json written next to train.jsonl):
- Reviewed knowledge cards (data/knowledge/*.jsonl): grounded + closed-book QA.
- Open datasets from scripts/fetch_open_datasets.py (data/external/*.jsonl),
  only those whose license was verified at download time.
- No duplication-based oversampling: each source gets a sampling weight
  (mix.json), so a few hand-written dialogues no longer appear 4x.
- Caps: the same assistant answer at most `max_same_answer` times and the
  same sentence at most `max_same_sentence` times across training.
- Style: emoticons mostly removed and "냥" kept mainly at the end of a reply.
  The runtime adds the cat style anyway (nyang_style_v14), so the model can
  spend its capacity on content instead of repeating stock phrases.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from .corpus import BASE_DIR, _strip_nyang
from .langs import LANGS as _ML_LANGS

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
UNKNOWN_KO = ["지금 가진 자료에는 그 내용이 없어서 확인해 줄 수 없다냥. 공식 출처를 알려주면 같이 볼 수 있다.",
              "그건 확실한 근거가 없어서 지어내지 않을게. 공식 사이트나 스토어 페이지를 확인하는 게 좋겠다냥.",
              "음, 그 정보는 내 자료에 없다. 틀린 걸 말하는 것보다 모른다고 하는 게 낫다냥.",
              "{g}의 그 부분은 내가 가진 자료로는 확인이 안 된다냥.",
              "그건 정확한 기록을 못 찾았어. 추측으로 말하면 틀릴 수 있어서 넘어갈게냥.",
              "{g}에 대한 자료는 있지만 그 질문에 대한 내용은 없다냥.",
              "아쉽지만 그건 모르겠다. 공식 발표를 확인해 보는 게 제일 정확하다냥.",
              "내 자료에는 그 숫자가 없어. 대충 짐작해서 말하진 않을게냥.",
              "확인된 정보가 없어서 답하기 어렵다냥. 개발사 공지를 찾아보는 걸 추천해.",
              "그건 나도 모른다냥. 대신 {g}의 다른 건 알려줄 수 있어."]
UNKNOWN_EN = ["I don't have a verified source for that detail, meow. An official page would be the safest place to check.",
              "That isn't in my reference material, so I won't guess, meow.",
              "I couldn't find that in my notes about {g}, so I'd rather not make it up.",
              "I'm not sure about that one. The developer's official announcements would know, meow.",
              "My notes on {g} don't cover that detail, meow.",
              "I don't know that, and guessing could be wrong. Check an official source, meow."]
EMOTICON = re.compile(r"\s*(?:[:;]-?[3DPpwW]|[-^>;][wWoO][-^<;]|OwO|UwU|>w<|-w-|;w;|\^w\^|ㅠㅠ|ㅜㅜ)(?=\s|$|냥|[.!?])")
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
                out.append(_single(ask.format(g=name), rng.choice(replies).format(g=name), "abstain",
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
        out.append(_rec(msgs, "stitched", None, parts[-1]["group"]) | {"lang": parts[0].get("lang")})
    return out


def knowledge_examples(rng: random.Random, grounded_prob: float = 0.6, distractors: int = 2):
    """Reviewed knowledge cards: grounded (card + distractors in context) and closed-book."""
    out = []
    cards_by_lang = defaultdict(list)
    rows = []
    for p in sorted((BASE_DIR / "data" / "knowledge").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("reviewed", True):
                    rows.append(r)
                    cards_by_lang[r["lang"]].append(r)
    for r in rows:
        group = "knowledge:" + r["id"]
        answer = light_nyang(r["answer"], r["lang"])
        for q in r["questions"]:
            if rng.random() < grounded_prob:
                others = [o for o in cards_by_lang[r["lang"]] if o is not r]
                cards = [card_line(None, r["answer"])] + [card_line(None, o["answer"])
                                                         for o in rng.sample(others, min(distractors, len(others)))]
                out.append(_single(q, answer, "knowledge-grounded", _context(cards, rng), group))
            else:
                out.append(_single(q, answer, "knowledge", None, group))
    return out


def external_examples(max_per_source: int | None = None, dirs=("data/external",), langs=None, task_families=False):
    """Open datasets fetched with a verified license (scripts/fetch_open_datasets.py).

    task_families (pi-ml): rows with a task (math, science, translation, lexicon,
    code) get their own mix family, so a large set of one kind cannot crowd out
    the conversations of its language."""
    out = []
    files = []
    for d in dirs:
        files += sorted((BASE_DIR / d).glob("*.jsonl"))
    for p in files:
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
            if max_per_source and i >= max_per_source:
                break
            if not line.strip():
                continue
            r = json.loads(line)
            lang = r.get("lang") or "ko"
            if langs is not None and lang not in langs:
                continue
            src = f"external-{r['task']}" if task_families and r.get("task") in TASK_FAMILIES else f"external-{lang}"
            out.append(_rec(r["messages"], src, r.get("context"), f"{p.stem}:{i}")
                       | {"license": r.get("license"), "lang": lang, "origin": r.get("source"),
                          "reply_lang": r.get("reply_lang")})
    return out


def ml_dialogue_examples(path=None):
    """Hand-written multilingual HGAIM dialogues (scripts/multilingual_src.py)."""
    p = Path(path or BASE_DIR / "data" / "ml" / "dialogues_ml.jsonl")
    out = []
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("reviewed") is False:
                continue
            out.append(_rec(r["messages"], "hgaim-ml", r.get("context"), r["id"])
                       | {"lang": r["lang"], "category": r.get("category")})
    return out


def remove_eval_overlap(examples, texts=None):
    """Drop training examples whose user turns contain an evaluation prompt
    (or share a long span with one). Returns (kept, dropped_count)."""
    from .dataprep import OverlapIndex
    from .evalsets import neural_eval_prompts
    idx = OverlapIndex(stride=1)
    for t in (texts if texts is not None else neural_eval_prompts()):
        idx.add(t)
    kept, dropped = [], 0
    for e in examples:
        if any(idx.hits(m["content"]) for m in e["messages"] if m["role"] == "user"):
            dropped += 1
        else:
            kept.append(e)
    return kept, dropped


def light_nyang(text: str, lang: str = "ko") -> str:
    """Keep the cat style but only once, at the end (the runtime styles replies anyway)."""
    if lang != "ko":
        return text
    t = _strip_nyang(text).rstrip()
    if not t:
        return text
    end = t[-1] if t[-1] in ".!?" else ""
    body = t[:-1] if end else t
    if re.search(r"[가-힣]$", body):
        body += "냥"
    return body + (end or "")


def tone_down(text: str, rng: random.Random, emoticon_keep: float = 0.15, nyang_light: float = 0.5) -> str:
    if rng.random() > emoticon_keep:
        text = EMOTICON.sub("", text).strip()
    if rng.random() < nyang_light and "냥" in text:
        text = light_nyang(text)
    return re.sub(r"\s{2,}", " ", text).strip()


_SENT = re.compile(r"(?<=[.!?])\s+|(?<=냥)\s+")


def _sentences(text: str):
    return [x for x in (re.sub(r"[\s.!?~,]+|냥|meow", "", s.lower()) for s in _SENT.split(text)) if len(x) >= 5]


def cap_repetition(examples, max_same_answer: int = 3, max_same_sentence: int = 6, protect=("dialogue", "reviewed")):
    """Drop examples whose final answer or sentences are already over-represented.
    Hand-written/reviewed dialogues are never dropped, only counted."""
    ans, sent = defaultdict(int), defaultdict(int)
    kept, dropped = [], defaultdict(int)
    order = sorted(range(len(examples)), key=lambda i: examples[i]["source"] not in protect)
    for i in order:
        e = examples[i]
        final = e["messages"][-1]["content"]
        key = re.sub(r"\W+", "", final.lower())
        ss = [x for m in e["messages"] if m["role"] == "assistant" for x in _sentences(m["content"])]
        if e["source"] not in protect and (ans[key] >= max_same_answer or any(sent[x] >= max_same_sentence for x in ss)):
            dropped[e["source"]] += 1
            continue
        ans[key] += 1
        for x in ss:
            sent[x] += 1
        kept.append(e)
    return kept, dict(dropped)


# Sampling weights per source family (renormalized over the families present).
DEFAULT_MIX = {"dialogue": 0.20, "knowledge": 0.16, "game": 0.10, "legacy": 0.12, "concept": 0.05,
               "stitched": 0.05, "external-ko": 0.20, "external-en": 0.12}
FAMILY = {"dialogue": "dialogue", "reviewed": "dialogue", "knowledge": "knowledge", "knowledge-grounded": "knowledge",
          "game-grounded": "game", "abstain": "game", "legacy": "legacy", "concept": "concept",
          "concept-grounded": "concept", "identity": "concept", "stitched": "stitched",
          "external-ko": "external-ko", "external-en": "external-en"}


# Multilingual profile: the pi families keep their relative weights (scaled to 55%),
# the rest goes to the new languages and the hand-written multilingual dialogues.
ML_MIX = {**{k: round(v * 0.55, 4) for k, v in DEFAULT_MIX.items()},
          "hgaim-ml": 0.12, "external-ja": 0.06, "external-zh-Hans": 0.06, "external-zh-Hant": 0.03,
          "external-ru": 0.06, "external-es": 0.06, "external-pt": 0.06}
FAMILY["hgaim-ml"] = "hgaim-ml"
# pi-ml task families (external_examples(task_families=True)); shares taken from the
# language families above in proportion, so the total stays 1.
TASK_FAMILIES = ("math", "science", "translation", "lexicon", "code")
TASK_MIX = {"external-math": 0.03, "external-science": 0.02, "external-translation": 0.05,
            "external-lexicon": 0.02, "external-code": 0.02}
ML_MIX = {k: round(v * (1 - sum(TASK_MIX.values())), 4) for k, v in ML_MIX.items()} | TASK_MIX
for _t in TASK_FAMILIES:
    FAMILY[f"external-{_t}"] = f"external-{_t}"


FAMILY["hgaim-gen"] = "hgaim-gen"
ML_MIX = {k: v * .88 for k,v in ML_MIX.items()} | {"hgaim-gen": .12}

# V12 skill dialogues (hgai11/gen/v12.py): one family per category. With v12=True the
# earlier families keep their relative weights in the remaining share.
V12_MIX = {"v12-math": 0.10, "v12-instruction": 0.10, "v12-knowledge": 0.03, "v12-identity": 0.02,
           "v12-uncertainty": 0.04, "v12-translation": 0.03, "v12-programming": 0.03, "v12-multiturn": 0.04,
           "v12-conversation": 0.01}
for _k in V12_MIX:
    FAMILY[_k] = _k
ML_MIX_V12 = {k: v * (1 - sum(V12_MIX.values())) for k, v in ML_MIX.items()} | V12_MIX


# Sets added to a built SFT directory by the merge scripts. Until 2026-12-26 these sources had
# no family: family_of() filed them under "legacy", whose weight was planned for ~1,900 rows. In
# REL-8 53,748 of 99,530 rows shared 3.9% of the batches (0.07 epochs in 12,000 steps), so the
# persona, release, arithmetic and input sets were hardly trained at all.
# Values: share of the batches each set gets when it is present (reports/release/rel9/README.md).
ADDED_MIX = {"v12-persona": 0.08, "rel-release": 0.08, "rel-emotion": 0.015, "rel-persona-multi": 0.015,
             "rel-arith-steps": 0.04, "v12-inputs": 0.08, "v12-halluc": 0.05, "v12-state": 0.05,
             "hgai-grow": 0.03}
# REL-10 (reports/release/rel10): the situation sets, and less of the sets built from few templates.
REL10_MIX = {"rel10-tone": 0.18, "rel10-task": 0.10, "rel10-identity": 0.04,
             "v12-persona": 0.05, "rel-release": 0.04, "rel-emotion": 0.01, "rel-persona-multi": 0.01,
             "rel-arith-steps": 0.03, "v12-inputs": 0.04, "v12-halluc": 0.03, "v12-state": 0.03, "hgai-grow": 0.03}
# REL-11 (reports/release/rel11): the requests the web chat got wrong after REL-10.
REL11_MIX = REL10_MIX | {"rel10-tone": 0.15, "rel10-task": 0.09,
                         "rel11-tone": 0.05, "rel11-identity": 0.02, "rel11-task": 0.02, "rel11-arith": 0.01}
# REL-12 (reports/release/rel12): the new sets get 0.16 of the batches; the REL-10 / REL-11 sets stay (what
# REL11B learned), a little smaller; the base families keep ~0.30 (REL-11: 0.35) against forgetting.
REL12_MIX = REL11_MIX | {"rel10-tone": 0.12, "rel10-task": 0.07, "rel10-identity": 0.03, "rel11-tone": 0.04,
                         "v12-persona": 0.04, "rel-release": 0.03, "v12-inputs": 0.03, "hgai-grow": 0.02,
                         "rel12-tone": 0.06, "rel12-task": 0.025, "rel12-identity": 0.025, "rel12-code": 0.025, "rel12-arith": 0.025}
# REL-13 (reports/release/rel13): the REL-13 sets get 0.185 of the batches. The input set goes back from 0.03 to 0.05:
# REL12A lost Japanese gibberish handling as its share fell (REL-9 0.08). The REL-10..12 sets stay as replay, a
# little smaller; the base families keep 0.27 (REL-12: 0.32) against forgetting. rel13-tool (the tool-intent experiment, REL13T)
# is present only in that variant's data.
REL13_MIX = REL12_MIX | {"rel10-tone": 0.08, "rel10-task": 0.05, "rel10-identity": 0.025, "rel11-tone": 0.03, "v12-inputs": 0.05,
                         "rel-arith-steps": 0.025, "v12-halluc": 0.025, "v12-state": 0.025,
                         "rel12-tone": 0.03, "rel12-task": 0.015, "rel12-identity": 0.02, "rel12-code": 0.015, "rel12-arith": 0.015,
                         "rel13-input": 0.03, "rel13-context": 0.035, "rel13-tone": 0.035, "rel13-arith": 0.04, "rel13-code": 0.03,
                         "rel13-keep": 0.015, "rel13-tool": 0.04}
# REL-14 (reports/release/rel14): the REL-14 sets get 0.165 of the batches. Sets built from few templates get less
# (v12-inputs: 73.5% of its Korean replies stand more than 5 times; v12-state: 64.7%), the REL-13 context set of fixed
# values gives way to rel14-context (random values), and the one-digit fact drill, which did not take at 26M, stays only
# as replay. The base families keep 0.255 (REL-13: 0.27) against forgetting. No tool rows: REL-14 is scored in Raw first and the tool experiment is reported apart.
REL14_MIX = REL13_MIX | {"v12-inputs": 0.02, "v12-state": 0.015, "rel10-identity": 0.03, "rel10-tone": 0.07, "rel12-tone": 0.025,
                         "rel10-task": 0.04, "rel11-tone": 0.025, "rel12-task": 0.01, "rel-release": 0.025, "v12-persona": 0.035,
                         "rel13-input": 0.025, "rel13-context": 0.02, "rel13-tone": 0.02, "rel13-arith": 0.015, "rel13-code": 0.02,
                         "rel13-keep": 0.015, "rel13-tool": 0.0,
                         "rel14-context": 0.045, "rel14-input": 0.025, "rel14-identity": 0.02, "rel14-tone": 0.04,
                         "rel14-code": 0.015, "rel14-arith": 0.005, "rel14-keep": 0.015}
# REL-15: the copy curriculum and tone-with-task rows; REL-14's Korean cat chat, clarification, identity, code
# and Japanese kept as replay (Korean first); REL-14's context rows give way to the curriculum.
REL15_MIX = REL14_MIX | {"rel14-context": 0.02, "rel14-tone": 0.05, "rel15-copy": 0.06, "rel15-tone": 0.04}
# REL15B (reports/release/rel15b): REL15A@3000 won copy and context but lost greetings, code and the Korean cat voice
# that REL12A had; a short round on REL12A's own mix as replay, with the REL-15 copy and tone rows kept smaller.
REL15B_MIX = REL12_MIX | {"rel15-copy": 0.03, "rel15-tone": 0.02}
MIX_PRESETS = {"rel9": ADDED_MIX, "rel10": REL10_MIX, "rel11": REL11_MIX, "rel12": REL12_MIX, "rel13": REL13_MIX, "rel14": REL14_MIX,
               "rel15": REL15_MIX, "rel15b": REL15B_MIX}
for _k in ADDED_MIX | REL15_MIX:
    FAMILY[_k] = _k
# HGSoft knowledge SFT (a separate experiment, reports/release/kbsft/PLAN.md): the REL-12 mix of the deployed REL12A
# with the verified knowledge rows (data/hgsoft_kb/sft_candidates_*.jsonl, source "hgsoft-kb") at 1, 3 or 6% of
# the batches, to measure what each share teaches and what it costs the general skills.
FAMILY["hgsoft-kb"] = "hgsoft-kb"
for _pct in (1, 3, 6):
    MIX_PRESETS[f"kb{_pct}"] = REL12_MIX | {"hgsoft-kb": _pct / 100}


def added_mix(train, base: dict, max_oversample: float = 8.0, preset: str = "rel9") -> dict:
    """mix.json for a built set after rows of ADDED_MIX sources joined it: the added families
    get their share, the families of the build keep their relative weights in the rest."""
    present = {family_of(e["source"]) for e in train}
    shares = MIX_PRESETS[preset]
    extra = {k: v for k, v in shares.items() if k in present}
    old = {k: v for k, v in base.items() if k not in ADDED_MIX | REL15_MIX | {"hgsoft-kb": 0}}
    rest = (1 - sum(extra.values())) / (sum(old.values()) or 1.0)
    mix = {k: v * rest for k, v in old.items()} | extra
    lost = present - set(mix)
    if lost:
        raise ValueError(f"SFT families without a sampling weight would never be trained: {sorted(lost)}")
    return mix_weights(train, mix, max_oversample)


def family_of(source: str) -> str:
    if source in FAMILY:
        return FAMILY[source]
    if source.startswith("external-") and source[len("external-"):] in _ML_LANGS:
        return source
    return "external-ko" if source.startswith("external") else "legacy"


def cap_shares(weights: dict, caps: dict) -> dict:
    """Normalize weights to shares, limit each share to caps[k] and give the
    excess to the uncapped families in proportion to their weights (water
    filling: a family that hits its cap stays fixed). If every family is
    capped, the data cannot fill the plan: shares are proportional to the caps
    (each family is then repeated equally beyond its limit)."""
    w = {k: v for k, v in weights.items() if v > 0}
    fixed = {}
    while True:
        free = {k: v for k, v in w.items() if k not in fixed}
        rest = 1.0 - sum(fixed.values())
        if not free or rest <= 0:
            t = sum(fixed.values()) or 1.0
            return {k: fixed.get(k, 0.0) / t for k in w}
        ft = sum(free.values())
        share = {k: v / ft * rest for k, v in free.items()}
        over = {k for k, v in share.items() if k in caps and v > caps[k] + 1e-12}
        if not over:
            return {**fixed, **share}
        for k in over:
            fixed[k] = caps[k]


def mix_weights(train, mix=None, max_oversample: float = 8.0) -> dict:
    """Sampling weight per source family.

    The mix asks for a share of batches per family, but a family with few examples
    (3 Korean OASST threads, say) would then be repeated hundreds of times. A family
    is therefore never sampled more than `max_oversample` times its natural share.
    (train.py adds a second limit from the planned number of samples: --max-epochs.)
    """
    mix = dict(mix or DEFAULT_MIX)
    counts = defaultdict(int)
    for e in train:
        counts[family_of(e["source"])] += 1
    n = sum(counts.values()) or 1
    w = {k: v for k, v in mix.items() if counts.get(k)}
    for _ in range(10):
        total = sum(w.values()) or 1.0
        norm = {k: v / total for k, v in w.items()}
        capped = {k: min(v, max_oversample * counts[k] / n) for k, v in norm.items()}
        if all(abs(capped[k] - norm[k]) < 1e-9 for k in norm):
            break
        w = capped
    total = sum(w.values()) or 1.0
    return {k: round(v / total, 4) for k, v in w.items()}


def sft_stats(examples) -> dict:
    n = ny = emo = 0
    sent = defaultdict(int)
    finals = set()
    for e in examples:
        for m in e["messages"]:
            if m["role"] != "assistant":
                continue
            n += 1
            ny += m["content"].count("냥")
            emo += bool(EMOTICON.search(m["content"]))
            for x in _sentences(m["content"]):
                sent[x] += 1
        finals.add(e["messages"][-1]["content"])
    top = sorted(sent.items(), key=lambda kv: -kv[1])[:10]
    return {"examples": len(examples), "assistant_turns": n, "nyang_per_turn": round(ny / max(1, n), 2),
            "emoticon_share": round(emo / max(1, n), 3), "distinct_final_answers": len(finals),
            "max_sentence_repeats": top[0][1] if top else 0, "top_sentences": top}


def apply_ml_identity(examples):
    """pi-ml only: the cat AI is HGAIM (HGAI is the service). Older project data
    says "HGAI" for the cat; rewrite those self-references and give ko/en examples
    the pi-ml system prompt. The pi profile keeps its data and prompts as they are."""
    from .identity import normalize_self_name
    from .langs import SYSTEM_ML
    for e in examples:
        for m in e["messages"]:
            if m["role"] == "assistant":
                m["content"] = normalize_self_name(m["content"])
        if e.get("context"):
            e["context"] = normalize_self_name(e["context"])
        if e.get("lang") in ("ko", "en"):
            e["system"] = SYSTEM_ML[e["lang"]]


def disjoint_validation(train, val):
    """Exclude complete validation records sharing a user turn with training."""
    import unicodedata

    def keys(row):
        for m in row["messages"]:
            if m["role"] == "user":
                # Keep math operators, accents, and code punctuation significant.
                yield " ".join(unicodedata.normalize("NFKC", m["content"]).casefold().split())

    seen = {q for row in train for q in keys(row)}
    return [row for row in val if seen.isdisjoint(keys(row))]


def build_sft(seed: int = 0, val_pct: int = 5, stitch_ratio: float = 0.15, mix: dict | None = None,
              max_same_answer: int = 3, max_same_sentence: int = 6, tone: bool = True, with_stats: bool = False,
              max_oversample: float = 8.0, profile: str = "pi", v12: bool = False):
    from .profiles import profile as get_profile
    prof = get_profile(profile)
    rng = random.Random(seed)
    base = (legacy_examples(rng=rng) + game_examples(rng) + concept_examples(rng) + dialogue_examples()
            + knowledge_examples(rng) + external_examples(dirs=prof["sft_dirs"], langs=set(prof["langs"]),
                                                         task_families=prof["ml_dialogues"]))
    if prof["ml_dialogues"]:
        base += ml_dialogue_examples()
        from .gen.build import build
        base.extend(build())
        if v12:
            from .gen.v12 import build_v12
            base.extend(build_v12()[0])
        mix = mix or (ML_MIX_V12 if v12 else ML_MIX)
    # Evaluation prompts never appear in training (free-chat and multilingual held-out sets).
    from .evalsets import protected_texts, flores_texts
    base, eval_overlap = remove_eval_overlap(base, protected_texts() if prof["ml_dialogues"] else None)
    if prof["ml_dialogues"]:
        from .dataprep import OverlapIndex
        idx = OverlapIndex(stride=1)
        for text in flores_texts():
            idx.add(text)
        from .evalsets import protected_answers
        for text in protected_answers():  # reference answers of the website regression set
            idx.add(text)
        before_filter = len(base)
        base = [e for e in base if not any(idx.hits(m["content"]) for m in e["messages"]
                                           if m["role"] == "assistant") and not idx.hits(e.get("context") or "")]
        eval_overlap += before_filter - len(base)
    if prof["ml_dialogues"]:
        # the same leakage rule as scripts/leak_audit.py: exact, span, near-duplicate, reference answer
        from .evalguard import EvalGuard
        guard = EvalGuard()
        before_guard = len(base)
        base = [e for e in base if not guard.messages_reason(e["messages"])]
        eval_overlap += before_guard - len(base)
    from .chat_format import is_english
    for e in base:  # the project's own ko/en data: label by script (system prompt stays SYSTEM_KO/EN)
        if not e.get("lang"):
            e["lang"] = "en" if is_english(e["messages"][0]["content"]) else "ko"
    if profile == "pi-ml":
        apply_ml_identity(base)
    before = sft_stats(base) if with_stats else None
    val_groups = {g for g in {e["group"] for e in base}
                  if int(hashlib.md5(g.encode()).hexdigest()[:8], 16) % 100 < val_pct}
    # Grounded examples stay in training: they test card selection, not memorization.
    held = ("legacy", "concept", "dialogue", "knowledge", "hgaim-ml", "hgaim-gen")
    is_val = lambda e: e["group"] in val_groups and (e["source"] in held or e["source"].startswith(("external-", "v12-")))
    train = [e for e in base if not is_val(e)]
    val = [e for e in base if is_val(e)]
    if tone:
        for e in train + val:
            if e["source"] in ("legacy", "concept", "identity", "stitched", "dialogue", "reviewed"):
                for m in e["messages"]:
                    if m["role"] == "assistant":
                        m["content"] = tone_down(m["content"], rng)
    # V12 answers are short by design ("Yes", "7", a list): the prompts carry the variety.
    protect = ("dialogue", "reviewed") + tuple(V12_MIX)
    train, dropped = cap_repetition(train, max_same_answer, max_same_sentence, protect=protect)
    if profile != "pi-ml":
        train += stitch(train, rng, int(len(train) * stitch_ratio))
    # Stitched conversations reuse sentences; cap again (stitched ones are dropped first).
    train, dropped2 = cap_repetition(train, max_same_answer + 1, max_same_sentence, protect=protect)
    for k, v in dropped2.items():
        dropped[k] = dropped.get(k, 0) + v
    val_overlap = 0
    if prof["ml_dialogues"]:
        before_val = len(val)
        val = disjoint_validation(train, val)
        val_overlap = before_val - len(val)
    rng.shuffle(train)
    weights = mix_weights(train, mix, max_oversample)
    for e in train:
        e["family"] = family_of(e["source"])
    stats = defaultdict(int)
    for e in train:
        stats[e["source"]] += 1
    stats = dict(stats)
    if with_stats:
        by_lang = defaultdict(int)
        for e in train:
            by_lang[e.get("lang") or "?"] += 1
        return train, val, stats, {"mix": weights, "dropped_by_cap": dropped, "before": before,
                                   "after": sft_stats(train), "profile": profile,
                                   "removed_val_overlap": val_overlap, "removed_eval_overlap": eval_overlap, "examples_by_lang": dict(by_lang)}
    return train, val, stats


def write_mix(directory, info: dict):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    (d / "mix.json").write_text(json.dumps(info["mix"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (d / "stats.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
