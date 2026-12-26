#!/usr/bin/env python3
"""Answer-level evaluation, Raw Neural and Hybrid scored separately, on the held-out
set data/eval_v12/answers.jsonl (8 languages; excluded from all training data by
evalsets.protected_texts). Every item is asked in a fresh conversation. Nothing is
cherry-picked: all items, all replies are written to the report.

    python scripts/eval_v12.py --checkpoint hgai11_int8.npz --out reports/v12/eval_25k.json \
        [--fp32-pt hgai11_fp16.pt]   # adds INT8-vs-FP32 next-token agreement (needs PyTorch; not on the Pi)

Metrics per mode and language:
  correct       expected answer present (arith / fact / identity items)
  lang_ok       reply in the question's language (zh-Hans vs zh-Hant told apart)
  checks_ok     reply passes the quality checks (for Raw: how often the bare model would pass)
  empty         empty replies (must be 0)
  neural_share  Hybrid only: answers that came from the model
  abstain_share Guarded only: honest "I don't know" replies after validation failed
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from hgai11.answerscore import score  # noqa: E402


# Defects of form that make an otherwise right answer not count as strict. The Hybrid
# gate's content heuristics (ungrounded_info, invented_names_or_numbers, off_topic, ...)
# are not used here: they also flag correct short answers ("The answer is 42").
from hgai11.checks import FORM_DEFECTS  # noqa: E402  (shared with Guarded Neural)


def correct(reply: str, expect) -> bool | None:
    if not expect:
        return None
    r = (reply or "").casefold()
    return any(e.casefold() in r for e in expect)


def lang_ok(reply: str, lang: str) -> bool:
    from hgai11.langs import detect_lang
    got = detect_lang(reply or "", lang) or ""
    if lang.startswith("zh"):
        # characters shared by both scripts ("答案是42") count for either variant
        from hgai11.langs import to_variant
        return got == lang or (got.startswith("zh") and to_variant(reply, lang) == reply)
    return got[:2] == lang[:2]


def score_row(it, reply, tr, dt=0.0):
    """One evaluation row from an item, the reply and the engine trace (also used to
    re-score replies produced by another runtime, scripts/runtime_ab.py)."""
    from hgai11.checks import check_reply
    res = check_reply(it["prompt"], reply, kind="free", lang=it["lang"], finish_reason=tr.get("finish_reason"))
    sc = score(it, reply)
    crit = it.get("criteria") or {}
    lok = (lang_ok(reply, it["lang"]) or it["kind"] in ("translation", "exact", "code")
           or crit.get("exact") is not None or crit.get("json") is not None)
    clean = not (set(res.reasons) & FORM_DEFECTS)
    return ({"id": it["id"], "set": it.get("set", "answers_78"), "lang": it["lang"], "kind": it["kind"],
             "prompt": it["prompt"], "reply": reply,
             # strict: the answer is right, in the right language, and the reply passes the checks
             "strict": None if sc["strict"] is None else bool(sc["strict"] and lok and clean),
             "partial": sc["partial"], "score_reason": sc["reason"],
             "correct": correct(reply, it["expect_any"]), "lang_ok": lang_ok(reply, it["lang"]),
             "checks_ok": not res.reasons, "reasons": res.reasons, "empty": not reply.strip(),
             "source": tr.get("source"), "route": tr.get("route"), "finish_reason": tr.get("finish_reason"),
             "seconds": round(dt, 3)}
            | ({"input_category": crit.get("input"), "new_numbers": sc.get("new_numbers"), "formula": sc.get("formula"),
                "repetition": sc.get("repetition")} if it["kind"] == "input" else {}))


def run(engine, items, mode, seed, lang_hint=False):
    rows = []
    for it in items:
        engine.reset()
        if lang_hint:
            # what the server does with the website's interface language (lang/locale field)
            engine.last_lang = it["lang"]
        engine.rng.seed(seed)
        tr = {}
        t = time.monotonic()
        reply = engine.reply(it["prompt"], trace=tr, mode=mode, deadline=time.monotonic() + 90)
        rows.append(score_row(it, reply, tr, time.monotonic() - t))
    return rows


def summarize(rows):
    def agg(rs):
        scored = [r for r in rs if r["correct"] is not None]
        st = [r for r in rs if r.get("strict") is not None]
        return {"n": len(rs), "correct": round(sum(r["correct"] for r in scored) / len(scored), 3) if scored else None,
                "n_scored": len(scored),
                "strict": round(sum(r["strict"] for r in st) / len(st), 3) if st else None,
                "partial": round(sum(bool(r["partial"]) for r in st) / len(st), 3) if st else None,
                "n_strict_scored": len(st),
                "stop_rate": round(sum(r["finish_reason"] == "stop" for r in rs) / len(rs), 3), "lang_ok": round(sum(r["lang_ok"] for r in rs) / len(rs), 3),
                "checks_ok": round(sum(r["checks_ok"] for r in rs) / len(rs), 3), "empty": sum(r["empty"] for r in rs),
                "neural_share": round(sum(r["source"] == "neural" for r in rs) / len(rs), 3),
                "abstain_share": round(sum(r["source"] == "abstain" for r in rs) / len(rs), 3),
                "max_seconds": max(r["seconds"] for r in rs)}
    by_lang, by_set, by_kind = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        by_lang[r["lang"]].append(r)
        by_set[r["set"]].append(r)
        by_kind[r["kind"]].append(r)
    by_input = defaultdict(list)
    for r in rows:
        if r.get("input_category"):
            by_input[r["input_category"]].append(r)
    inp = [r for r in rows if r.get("input_category")]
    extra = {"by_input_category": {k: agg(v) for k, v in sorted(by_input.items())},
             "input_defects": {"n": len(inp), "new_numbers": sum(bool(r["new_numbers"]) for r in inp),
                               "formula": sum(bool(r["formula"]) for r in inp), "severe_repetition": sum(bool(r["repetition"]) for r in inp),
                               "empty": sum(r["empty"] for r in inp), "lang_ok": round(sum(r["lang_ok"] for r in inp) / len(inp), 3) if inp else None}} if inp else {}
    return extra | {"all": agg(rows), "by_set": {k: agg(v) for k, v in sorted(by_set.items())},
            "by_lang": {k: agg(v) for k, v in sorted(by_lang.items())},
            "by_kind": {k: agg(v) for k, v in sorted(by_kind.items())}}


def int8_agreement(npz, pt, prompts, new_tokens=24):
    """Teacher-forced top-1 agreement: the FP32 model's greedy continuation is fed to
    both models, and at every generated position their most likely next token is
    compared (INT8 numpy runtime vs the FP32 PyTorch model)."""
    import numpy as np
    import torch

    from hgai11.chat_format import encode_dialogue
    from hgai11.npmodel import NumpyLM
    from hgai11.train import load_checkpoint
    model, tok, _ = load_checkpoint(pt, "cpu")
    model.float().eval()
    q8 = NumpyLM(npz, weights="int8", threads=1)

    def fp32_logits(seq):  # every position (targets make the model return all logits)
        x = torch.tensor([seq])
        logits, _ = model(x, targets=torch.zeros_like(x))
        return logits[0].float()

    agree = total = 0
    for p in prompts:
        ids, _ = encode_dialogue(tok, [{"role": "user", "content": p}], add_generation_prompt=True)
        seq = list(ids)
        with torch.no_grad():
            for _ in range(new_tokens):
                seq.append(int(fp32_logits(seq)[-1].argmax()))
            ref = fp32_logits(seq).argmax(-1).numpy()
        qtop = np.asarray(q8.forward(seq, q8.new_cache(), all_positions=True)).argmax(-1)
        span = slice(len(ids) - 1, len(seq) - 1)
        agree += int((ref[span] == qtop[span]).sum())
        total += len(seq) - len(ids)
    return {"positions": total, "top1_agreement": round(agree / max(1, total), 4), "new_tokens_per_prompt": new_tokens}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="hybrid,raw,guarded")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp32-pt", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--lang-hint", action="store_true",
                    help="give the engine the item's language as the interface language (server lang/locale field)")
    ap.add_argument("--sets", default="answers,web,skills,persona",
                    help="answers (78 held-out), web (website regression + robustness), skills (unseen V12 skill paraphrases), "
                         "persona (held-out personality items, 8 languages), "
                         "inputs (held-out input understanding, 1009 items, 8 languages)")
    ap.add_argument("--utf8", choices=("on", "off"), default="on",
                    help="UTF-8 byte constraint in the sampler (off = the runtime before 2026-12-20)")
    a = ap.parse_args(argv)
    os.environ.setdefault("HGAI_NO_TORCH", "0" if a.fp32_pt else "1")
    os.environ["HGAI_UTF8_CONSTRAINT"] = "1" if a.utf8 == "on" else "0"
    from hgai11.engine import HGAIEngineV11
    from hgai11.evalsets import answer_eval, input_eval_items, persona_eval_items, skills_eval_items, web_eval
    items = []
    for name in a.sets.split(","):
        items += {"answers": answer_eval, "web": web_eval, "skills": skills_eval_items,
                  "persona": persona_eval_items, "inputs": input_eval_items}[name]()
    eng = HGAIEngineV11(a.checkpoint, int8=True, neural="on", backend="numpy", threads=1, seed=a.seed,
                        max_seconds=60, max_new_tokens=256, max_prompt_tokens=192)
    report = {"label": a.label, "utf8_constraint": a.utf8, "checkpoint": str(a.checkpoint), "meta": eng.meta, "items": len(items),
              "machine": os.uname().machine, "modes": {}}
    for mode in a.modes.split(","):
        rows = run(eng, items, mode, a.seed, lang_hint=a.lang_hint)
        from hgai11.persona import persona_summary
        report["modes"][mode] = {"summary": summarize(rows) | {"persona": persona_summary(rows, {it["id"]: it for it in items})},
                                 "rows": rows}
        s = report["modes"][mode]["summary"]["all"]
        print(f"{mode}: strict {s['strict']} partial {s['partial']} correct {s['correct']} lang_ok {s['lang_ok']} checks_ok {s['checks_ok']} empty {s['empty']} "
              f"neural_share {s['neural_share']}", file=sys.stderr)
    if a.fp32_pt:
        report["int8_vs_fp32"] = int8_agreement(a.checkpoint, a.fp32_pt, [it["prompt"] for it in items])
        print("int8 agreement", report["int8_vs_fp32"], file=sys.stderr)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
