"""Evaluation prompts kept out of training (no torch import, so data tools can use it).

`protected_texts()` is what the data pipeline must never train on: the
regression questions, the free-chat prompts and the multilingual held-out set.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

FREE_PROMPTS_KO = ["안녕! 오늘 기분 어때?", "심심한데 뭐 하고 놀까?", "요즘 잠이 잘 안 와", "고양이는 왜 상자를 좋아해?",
                   "너는 무슨 음식 좋아해?", "오늘 비가 와서 우울해", "코딩 공부 어떻게 시작하면 좋을까?",
                   "친구랑 싸웠어", "주말에 뭐 하면 좋을까?", "너는 꿈이 뭐야?", "시험 망한 것 같아",
                   "재미있는 얘기 해줘", "게임 추천해줘", "나 오늘 칭찬받았어!", "배고프다", "너는 누구야?",
                   "고마워", "잘 자", "새로운 취미를 찾고 싶어", "피곤해 죽겠어"]
FREE_PROMPTS_EN = ["Hi! How are you today?", "I'm bored, what should we do?", "Tell me something fun.",
                   "I had a rough day.", "What do you like to eat?", "Who are you?",
                   "Can you recommend a game?", "Good night!", "Thanks for the help!", "What's your dream?"]


def ml_eval(path=None) -> list[dict]:
    p = Path(path or BASE / "data" / "ml" / "eval_ml.jsonl")
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def regression_questions() -> list[str]:
    p = BASE / "eval_tests.json"
    if not p.exists():
        return []
    return [t["q"] for t in json.loads(p.read_text(encoding="utf-8")) if t.get("q")]


FLORES_PATH = BASE / "data" / "eval_ml" / "flores200_devtest.jsonl"


def flores_rows(path=None) -> list[dict]:
    """FLORES-200 devtest rows ({"id", "ko", "en", ...}) fetched by
    scripts/fetch_open_datasets.py. Evaluation only: never training data."""
    p = Path(path or FLORES_PATH)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def flores_texts(path=None) -> list[str]:
    return [v for r in flores_rows(path) for k, v in r.items() if k != "id"]


def protected_texts(skills: bool = True) -> list[str]:
    """Texts no training row may overlap: evaluation prompts and FLORES-200 (if fetched).
    skills=False leaves out the held-out skill prompts (the V12 generator, which holds
    them out by construction, compares against everything else)."""
    from .skills_eval import prompts
    return (prompts() + regression_questions() + FREE_PROMPTS_KO + FREE_PROMPTS_EN + [r["prompt"] for r in ml_eval()]
            + flores_texts() + [r["prompt"] for r in answer_eval()] + [r["prompt"] for r in web_eval()]
            + ([r["prompt"] for r in skills_eval_items()] + [r["prompt"] for r in persona_eval_items()] if skills else []))


def protected_short() -> list[str]:
    """Input-understanding prompts ("ㅠㅠ", "hi", "print(", ...). Most are one or two words that
    ordinary training text contains everywhere, so they are protected by exact match (and,
    from 8 characters, near-duplicate), never by containment or shared spans."""
    return ([r["prompt"] for r in input_regression_eval()] + [r["prompt"] for r in input_eval_items()]
            + [t for r in context_regression_eval() for t in r["turns"]] + private_regression_user_turns()
            + release_probe_turns())


def release_probe_turns() -> list[str]:
    """User turns of the release diagnostic probe (data/eval_release/*.jsonl), evaluation only.
    Turns under 8 characters ("응", "Hi", ":3", "Hello", "thanks", "asdfgh") are everyday inputs
    that training must keep covering: protecting them would remove them from every SFT set."""
    out = []
    for p in sorted((BASE / "data" / "eval_release").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out += [t for t in json.loads(line).get("turns", []) if len(re.sub(r"\s+", "", t)) >= 8]
    return out


def private_regression_user_turns() -> list[str]:
    """User turns of the redacted real-conversation regression set (data/private/, gitignored;
    scripts/transcript_regression.py). Present only where the owner prepared it; protected
    so that no locally built training set can contain them."""
    out = []
    for p in sorted((BASE / "data" / "private").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out += [t["text"] for t in r.get("turns", []) if t.get("role") == "user" and t.get("text", "").strip()]
    return out


def context_regression_eval(path=None) -> list[dict]:
    """Conversation-state failures reported on the website (2026-12-18), evaluation only."""
    p = Path(path or BASE / "data" / "eval_v12" / "context_regression_20261218.jsonl")
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def input_regression_eval(path=None) -> list[dict]:
    """Input-understanding failures of the deployed model (2026-12-18), evaluation only."""
    p = Path(path or BASE / "data" / "eval_v12" / "input_regression_20261218.jsonl")
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def input_eval_items(path=None) -> list[dict]:
    """Independent held-out input-understanding benchmark (hgai11/gen/inputs_eval.py), 8 languages."""
    p = Path(path or BASE / "data" / "eval_v12" / "heldout_inputs.jsonl")
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def skills_eval_items(path=None) -> list[dict]:
    """Held-out V12 skill items (unseen templates and entities; hgai11/gen/v12.py)."""
    p = Path(path or BASE / "data" / "eval_v12" / "heldout_skills.jsonl")
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def persona_eval_items(path=None) -> list[dict]:
    """Held-out personality items (8 languages; hgai11/gen/persona.py)."""
    p = Path(path or BASE / "data" / "eval_v12" / "heldout_persona.jsonl")
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def protected_answers() -> list[str]:
    """Reference answers of the answer-level sets: no assistant turn may contain them.
    (The observed wrong website replies are never training targets either: they are
    only in the evaluation files.)"""
    return ([r["expected"] for r in web_eval() if r.get("expected")]
            + [r["reference"] for r in persona_eval_items() if r.get("reference")])


WEB_SETS = ("web_raw_failures_20261216.jsonl", "web_robustness_20261216.jsonl")


HOLDOUT_SETS = ("rt2_holdout_20261221.jsonl", "rt2_holdout_v2_20261221.jsonl")


def holdout_eval(names=HOLDOUT_SETS) -> list[dict]:
    """Independent held-out items written after the runtime work and never used to develop or
    tune a runtime (RT2 overfitting check). 8 languages; evaluation only, never training.
    Not part of protected_texts(): adding it there would silently change SFT files already
    built and in training. New generators check it themselves (hgai11/gen/emotion.py); the
    existing sets were checked against it when it was written (no exact or near match).
    It lives in data/holdout/, outside the data/eval*/ glob of hgai11/gen/arith_steps.py, for
    the same reason; its few small calculations (8x7, 72/8, ...) do occur in that arithmetic
    set, so they measure the runtime on the deployed weights, not arithmetic generalization."""
    rows = []
    for n in names:
        p = BASE / "data" / "holdout" / n
        if p.exists():
            rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


def web_eval(names=WEB_SETS) -> list[dict]:
    """Failures observed on the deployed website (Raw Neural, rt4): the 30-question
    regression set and the robustness fragments. Evaluation only."""
    rows = []
    for n in names:
        p = BASE / "data" / "eval_v12" / n
        if p.exists():
            rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


def answer_eval(path=None) -> list[dict]:
    """V12 answer-level held-out set: 8 languages, expected answers for arithmetic,
    facts and identity; daily/unknown items are judged by the checks only."""
    p = Path(path or BASE / "data" / "eval_v12" / "answers.jsonl")
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def neural_eval_prompts() -> list[str]:
    """Prompts that measure the model itself; SFT data must not contain them.
    (eval_tests.json checks the whole engine - cards and rules - and its facts
    are meant to be in the knowledge data, so it is not listed here.)"""
    return FREE_PROMPTS_KO + FREE_PROMPTS_EN + [r["prompt"] for r in ml_eval()]
