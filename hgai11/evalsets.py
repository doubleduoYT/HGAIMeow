"""Evaluation prompts kept out of training (no torch import, so data tools can use it).

`protected_texts()` is what the data pipeline must never train on: the
regression questions, the free-chat prompts and the multilingual held-out set.
"""
from __future__ import annotations

import json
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


def protected_texts() -> list[str]:
    """Texts no training row may overlap: evaluation prompts and FLORES-200 (if fetched)."""
    from .skills_eval import prompts
    return (prompts() + regression_questions() + FREE_PROMPTS_KO + FREE_PROMPTS_EN + [r["prompt"] for r in ml_eval()]
            + flores_texts() + [r["prompt"] for r in answer_eval()])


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
