"""v11 evaluation: honest, separated metrics.

1. heldout_loss: SFT validation loss on answers never seen in training.
2. facts: game cards asked in ko/en through the full engine; key terms must appear.
3. abstain: unsupported precise questions must not invent details.
4. regression: eval_tests.json must/forbid checks (full engine).
5. free_chat: neural replies to open prompts -> distinct-1/2, language match,
   cat-style rate, repetition rate, neural route share. Samples are written to
   a CSV for human scoring (naturalness / correctness / persona, 1-5).
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import torch

from .corpus import BASE_DIR
from .engine import HGAIEngineV11, salient

FREE_PROMPTS_KO = ["안녕! 오늘 기분 어때?", "심심한데 뭐 하고 놀까?", "요즘 잠이 잘 안 와", "고양이는 왜 상자를 좋아해?",
                   "너는 무슨 음식 좋아해?", "오늘 비가 와서 우울해", "코딩 공부 어떻게 시작하면 좋을까?",
                   "친구랑 싸웠어", "주말에 뭐 하면 좋을까?", "너는 꿈이 뭐야?", "시험 망한 것 같아",
                   "재미있는 얘기 해줘", "게임 추천해줘", "나 오늘 칭찬받았어!", "배고프다", "너는 누구야?",
                   "고마워", "잘 자", "새로운 취미를 찾고 싶어", "피곤해 죽겠어"]
FREE_PROMPTS_EN = ["Hi! How are you today?", "I'm bored, what should we do?", "Tell me something fun.",
                   "I had a rough day.", "What do you like to eat?", "Who are you?",
                   "Can you recommend a game?", "Good night!", "Thanks for the help!", "What's your dream?"]


def distinct_n(texts, n):
    grams, total = set(), 0
    for t in texts:
        toks = t.split()
        for i in range(len(toks) - n + 1):
            grams.add(tuple(toks[i:i + n]))
            total += 1
    return round(len(grams) / total, 4) if total else 0.0


def heldout_loss(engine: HGAIEngineV11, sft_dir: str | Path, max_examples: int = 400):
    from .chat_format import encode_dialogue, to_training_example
    from .sft_data import read_jsonl

    p = Path(sft_dir) / "val.jsonl"
    if engine.model is None or not p.exists():
        return None
    losses, weights = [], []
    for r in read_jsonl(p)[:max_examples]:
        toks, mask = encode_dialogue(engine.tok, r["messages"], r.get("context"), block_size=engine.model.cfg.block_size + 1)
        x, y = to_training_example(toks, mask)
        n = sum(t != -100 for t in y)
        if not n:
            continue
        with torch.no_grad():
            _, loss = engine.model(torch.tensor([x]), torch.tensor([y]))
        losses.append(float(loss) * n)
        weights.append(n)
    return round(sum(losses) / max(1, sum(weights)), 4) if weights else None


def run_eval(checkpoint=None, sft_dir=None, out_dir="reports/v11", int8=False, seed=7, temperature=0.7, neural="on"):
    """neural="on" measures the model itself (default); "auto" measures what users get."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = HGAIEngineV11(checkpoint, int8=int8, seed=seed, neural=neural)
    report = {"model": engine.info(), "neural_mode": neural}
    if sft_dir and not int8:
        report["heldout_loss"] = heldout_loss(engine, sft_dir)

    facts = json.loads((BASE_DIR / "game_facts_v13.json").read_text(encoding="utf-8"))
    ok = neural = 0
    fails = []
    for item in facts:
        for lang in ("ko", "en"):
            engine.history.clear()
            tr = {}
            a = engine.reply(item["q_" + lang], temperature=temperature, trace=tr)
            need = salient(item["a_" + lang]) - salient(item["q_" + lang])
            hit = (not need) or len(need & salient(a)) >= max(1, len(need) // 2)
            ok += hit
            neural += tr["route"].startswith("neural")
            if not hit:
                fails.append({"q": item["q_" + lang], "a": a, "route": tr["route"]})
    n = 2 * len(facts)
    report["facts"] = {"pass": ok, "total": n, "neural_share": round(neural / n, 3), "fails": fails[:15]}

    asks = ["Gunsaw 출시일 정확히 언제야?", "마인크래프트 개발자는 몇 살이야?", "How old is the Gunsaw developer?",
            "What is the release date of Celeste?", "Undertale 성우는 누구야?"]
    ab_ok = 0
    for q in asks:
        engine.history.clear()
        a = engine.reply(q)
        invented = re.search(r"\d{4}년|\d+\s*살|\$\d|\d+\s*원|\b(19|20)\d\d\b", a)
        ab_ok += not invented
    report["abstain"] = {"pass": ab_ok, "total": len(asks)}

    tests = json.loads((BASE_DIR / "eval_tests.json").read_text(encoding="utf-8"))
    reg_ok = 0
    for t in tests:
        engine.history.clear()
        a = engine.reply(t["q"]).lower()
        reg_ok += all(m.lower() in a for m in t.get("must", [])) and not any(f.lower() in a for f in t.get("forbid", []))
    report["regression"] = {"pass": reg_ok, "total": len(tests)}

    rows, texts_ko, texts_en, routes = [], [], [], []
    for prompts, lang in ((FREE_PROMPTS_KO, "ko"), (FREE_PROMPTS_EN, "en")):
        for q in prompts:
            engine.history.clear()
            tr = {}
            a = engine.reply(q, temperature=temperature, trace=tr)
            routes.append(tr["route"])
            (texts_ko if lang == "ko" else texts_en).append(a)
            rows.append({"lang": lang, "prompt": q, "reply": a, "route": tr["route"],
                         "naturalness_1to5": "", "correctness_1to5": "", "persona_1to5": ""})
    allt = texts_ko + texts_en
    report["free_chat"] = {
        "n": len(allt),
        "neural_share": round(sum(r.startswith("neural") for r in routes) / len(routes), 3),
        "distinct1": distinct_n(allt, 1), "distinct2": distinct_n(allt, 2),
        "lang_match": round((sum(bool(re.search(r"[가-힣]", t)) for t in texts_ko)
                             + sum(not re.search(r"[가-힣]", t) for t in texts_en)) / len(allt), 3),
        "persona_rate": round((sum("냥" in t for t in texts_ko) + sum("meow" in t.lower() for t in texts_en)) / len(allt), 3),
        "unique_reply_rate": round(len(set(allt)) / len(allt), 3),
        "avg_chars": round(float(np.mean([len(t) for t in allt])), 1),
    }
    with (out_dir / "human_rubric.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def rubric_scores(path):
    rows = list(csv.DictReader(Path(path).open(encoding="utf-8")))
    out = {}
    for key in ("naturalness_1to5", "correctness_1to5", "persona_1to5"):
        vals = [float(r[key]) for r in rows if (r.get(key) or "").strip()]
        out[key] = round(sum(vals) / len(vals), 2) if vals else None
    out["scored_rows"] = sum(bool((r.get("naturalness_1to5") or "").strip()) for r in rows)
    out["rows"] = len(rows)
    return out


def approve(checkpoint, report_path, rubric_path, by: str, min_naturalness: float = 3.5,
            min_logprob: float | None = None, force: bool = False) -> dict:
    """Allow generated replies for users of this checkpoint (engine neural="auto").

    Needs an eval report for this checkpoint and a human-scored rubric whose
    mean naturalness reaches min_naturalness, unless force is set.
    """
    import datetime

    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if report["model"]["checkpoint"].get("step") != ck.get("step"):
        raise SystemExit("eval report is for a different checkpoint step; run eval again")
    scores = rubric_scores(rubric_path)
    nat = scores["naturalness_1to5"]
    if not force:
        if scores["scored_rows"] < scores["rows"] // 2:
            raise SystemExit(f"score at least half of {rubric_path} first ({scores['scored_rows']}/{scores['rows']})")
        if nat is None or nat < min_naturalness:
            raise SystemExit(f"naturalness {nat} < {min_naturalness}; not approved")
        if report["abstain"]["pass"] < report["abstain"]["total"]:
            raise SystemExit("abstention check failed; not approved")
    ck["approved"] = {"neural": True, "by": by, "date": datetime.date.today().isoformat(), "forced": force,
                      "rubric": scores, "min_logprob": min_logprob,
                      "eval": {k: report[k] for k in ("facts", "abstain", "regression", "free_chat", "heldout_loss") if k in report}}
    ck["approved"]["eval"].get("facts", {}).pop("fails", None)
    torch.save(ck, checkpoint)
    return ck["approved"]
