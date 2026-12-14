"""Multilingual evaluation (`run_hgai11.py eval-ml`).

1. perplexity per language on held-out text: token perplexity (own tokenizer)
   and bits per character (comparable between models with different
   tokenizers, e.g. pi vs pi-ml)
2. dialogue quality per language on the held-out prompts (data/ml/eval_ml.jsonl
   plus the ko/en free-chat prompts). The raw neural reply (first attempt,
   before any check) and the final reply (after checks / fallback) are scored
   separately: language match, check pass, repetition, cat-style rate,
   distinct-2, latency
3. ko/en regression against a baseline checkpoint (e.g. the v11 run 2 model):
   eval_tests.json pass rate and ko/en bits per character
4. fp32 vs int8 (numpy runtime): top-1 agreement, perplexity change, speed,
   memory, measured in separate processes

All numbers are measurements of this machine; Raspberry Pi speed must be
measured on the Pi (`run_hgai11.py bench`).
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .corpus import BASE_DIR
from .evalsets import FREE_PROMPTS_EN, FREE_PROMPTS_KO, ml_eval
from .langs import CAT_WORD, LANGS, detect_lang, zh_marked

# ---------------------------------------------------------------- scoring backends


class Scorer:
    """nll of token sequences with a .pt (PyTorch) or .npz (numpy) model."""

    def __init__(self, path, weights="fp32"):
        self.path = str(path)
        if self.path.endswith(".npz"):
            from .npmodel import NumpyLM
            from .tokenizer import Tokenizer
            self.np = NumpyLM(path, weights=weights)
            self.tok = Tokenizer(model_proto=self.np.tokenizer_proto)
            self.block = self.np.cfg.block_size
            self.kind = f"numpy-{weights}"
        else:
            from .train import load_checkpoint
            self.np = None
            self.model, self.tok, _ = load_checkpoint(path)
            self.model.eval()
            self.block = self.model.cfg.block_size
            self.kind = "torch-fp32"

    def nll(self, ids):
        ids = list(ids)[: self.block]
        if len(ids) < 2:
            return 0.0, 0, 0
        if self.np is not None:
            return self.np.nll(ids)
        import torch
        with torch.no_grad():
            x = torch.tensor([ids[:-1]])
            y = torch.tensor([ids[1:]])
            logits, loss = self.model(x, y)
            hits = int((logits[0].argmax(-1) == y[0]).sum())
        return float(loss) * (len(ids) - 1), len(ids) - 1, hits

    def logits(self, ids):
        ids = list(ids)[: self.block]
        if self.np is not None:
            from .npmodel import NpKVCache
            return self.np.forward(ids, NpKVCache(self.np.cfg.n_layer), all_positions=True)
        import torch
        with torch.no_grad():
            x = torch.tensor([ids])
            return self.model(x, torch.zeros_like(x))[0][0].float().numpy()


def perplexity(scorer: Scorer, texts_by_lang: dict, max_texts: int = 60) -> dict:
    out = {}
    for lang, texts in texts_by_lang.items():
        nll = ntok = nchar = hits = 0
        for t in texts[:max_texts]:
            body = scorer.tok.encode(t)[: scorer.block - 1]
            ids = [scorer.tok.eos] + body
            n, k, h = scorer.nll(ids)
            nll += n
            ntok += k
            hits += h
            nchar += len(scorer.tok.decode(body))
        if ntok:
            out[lang] = {"texts": min(len(texts), max_texts), "tokens": ntok, "chars": nchar,
                         "token_ppl": round(math.exp(nll / ntok), 2),
                         "bits_per_char": round(nll / max(1, nchar) / math.log(2), 4),
                         "chars_per_token": round(nchar / ntok, 3), "top1_acc": round(hits / ntok, 4)}
    return out


def heldout_texts(files=(), per_lang: int = 60) -> dict:
    """{lang: [text]} from JSONL files: {"text","lang"} (pretraining held-out docs)
    or {"messages", "lang"} (SFT validation: assistant replies)."""
    out = defaultdict(list)
    for f in files:
        f = Path(f)
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "text" in r:
                texts = [r["text"]]
            else:
                texts = [m["content"] for m in r.get("messages", []) if m["role"] == "assistant"]
            for t in texts:
                lang = r.get("lang") if r.get("lang") in LANGS else detect_lang(t)
                if lang in LANGS and len(out[lang]) < per_lang and len(t) >= 8:
                    out[lang].append(t[:3000])
    return dict(out)


# ---------------------------------------------------------------- dialogue quality

def lang_ok(text: str, lang: str) -> bool:
    d = detect_lang(text)
    if d is None:
        return bool(text.strip())
    if d.startswith("zh") and lang.startswith("zh"):
        return zh_marked(text) in (None, lang)
    return d == lang


def cat_marked(text: str, lang: str) -> bool:
    word = {"ko": "냥", "en": "meow"}.get(lang) or CAT_WORD.get(lang, "")
    return bool(word) and word.lower() in text.lower()


def distinct2(texts):
    grams, total = set(), 0
    for t in texts:
        s = t.replace(" ", "")
        g = [s[i:i + 2] for i in range(len(s) - 1)]
        grams.update(g)
        total += len(g)
    return round(len(grams) / max(1, total), 3)


def eval_prompts():
    items = [{"id": r["id"], "lang": r["lang"], "category": r.get("category"), "prompt": r["prompt"]} for r in ml_eval()]
    items += [{"id": f"free-ko-{i}", "lang": "ko", "category": "free", "prompt": q} for i, q in enumerate(FREE_PROMPTS_KO)]
    items += [{"id": f"free-en-{i}", "lang": "en", "category": "free", "prompt": q} for i, q in enumerate(FREE_PROMPTS_EN)]
    return items


def dialogue_quality(engine, prompts, temperature=0.7) -> tuple[dict, list]:
    from .checks import repetition_reasons
    rows = []
    for p in prompts:
        engine.reset()
        tr = {}
        t0 = time.perf_counter()
        final = engine.reply(p["prompt"], temperature=temperature, trace=tr)
        dt = time.perf_counter() - t0
        att = tr.get("attempts") or []
        raw = att[0]["text"] if att else None
        rows.append({**p, "route": tr.get("route"), "fallback": tr.get("fallback"), "raw_neural": raw,
                     "raw_reasons": att[0]["reasons"] if att else None, "final": final, "seconds": round(dt, 3),
                     "time_budget_hit": any("time_budget" in (a.get("reasons") or []) for a in att)})
    by = defaultdict(list)
    for r in rows:
        by[r["lang"]].append(r)
    summary = {}
    for lang, rs in sorted(by.items()):
        raws = [r["raw_neural"] for r in rs if r["raw_neural"] is not None]
        neural_final = [r for r in rs if (r["route"] or "").startswith("neural")]
        fb = [r for r in rs if not (r["route"] or "").startswith("neural")]
        summary[lang] = {
            "prompts": len(rs),
            "neural_raw": {
                "generated": len(raws),
                "lang_match": round(sum(lang_ok(t, lang) for t in raws) / max(1, len(raws)), 3) if raws else None,
                "passed_checks": round(len(neural_final) / max(1, len(raws)), 3) if raws else None,
                "repetitive": round(sum(bool(repetition_reasons(t)) for t in raws) / max(1, len(raws)), 3) if raws else None,
                "cat_style": round(sum(cat_marked(t, lang) for t in raws) / max(1, len(raws)), 3) if raws else None,
                "distinct2": distinct2(raws) if raws else None,
                "fail_reasons": dict(Counter(x for r in rs for x in (r["raw_reasons"] or [])).most_common(6)),
            },
            "final": {
                "neural_share": round(len(neural_final) / len(rs), 3),
                "fallback_share": round(len(fb) / len(rs), 3),
                "fallback_kinds": dict(Counter(r["fallback"] or r["route"] for r in fb)),
                "lang_match": round(sum(lang_ok(r["final"], lang) for r in rs) / len(rs), 3),
                "lang_match_neural": round(sum(lang_ok(r["final"], lang) for r in neural_final) / len(neural_final), 3)
                if neural_final else None,
                "lang_match_fallback": round(sum(lang_ok(r["final"], lang) for r in fb) / len(fb), 3) if fb else None,
                "cat_style": round(sum(cat_marked(r["final"], lang) for r in rs) / len(rs), 3),
                "mean_seconds": round(sum(r["seconds"] for r in rs) / len(rs), 3),
                "max_seconds": round(max(r["seconds"] for r in rs), 3),
                "time_budget_hits": sum(r["time_budget_hit"] for r in rs),
            },
        }
    return summary, rows


def regression(engine) -> dict:
    tests = json.loads((BASE_DIR / "eval_tests.json").read_text(encoding="utf-8"))
    ok, fails = 0, []
    for t in tests:
        engine.reset()
        a = engine.reply(t["q"], temperature=0.0)
        good = all(m in a for m in t.get("must", [])) and not any(f in a for f in t.get("forbid", []))
        ok += good
        if not good:
            fails.append({"q": t["q"], "a": a})
    return {"tests": len(tests), "passed": ok, "pass_rate": round(ok / max(1, len(tests)), 4), "failures": fails[:10]}


# ---------------------------------------------------------------- fp32 vs int8

def _bench_subprocess(npz, weights, threads):
    code = ("import json,sys; sys.path.insert(0, %r); from hgai11.npmodel import benchmark; "
            "print(json.dumps(benchmark(%r, weights=%r, threads=%d)))" % (str(BASE_DIR), str(npz), weights, threads))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": (r.stderr or r.stdout)[-300:]}


def quantization_report(fp32_npz, int8_npz, texts_by_lang, threads=0, max_texts=20) -> dict:
    """fp32_npz: export with --quant fp32; int8_npz: the runtime file (per-row int8)."""
    fp = Scorer(fp32_npz, "fp32")
    q8 = Scorer(int8_npz, "int8")
    agree = total = 0
    for texts in texts_by_lang.values():
        for t in texts[:max_texts]:
            ids = [fp.tok.eos] + fp.tok.encode(t)[: fp.block - 1]
            a = fp.logits(ids).argmax(-1)
            b = q8.logits(ids).argmax(-1)
            agree += int((a == b).sum())
            total += len(a)
    ppl_fp = perplexity(fp, texts_by_lang, max_texts)
    ppl_q8 = perplexity(q8, texts_by_lang, max_texts)
    delta = {l: round(ppl_q8[l]["bits_per_char"] - ppl_fp[l]["bits_per_char"], 4) for l in ppl_fp if l in ppl_q8}
    return {"top1_agreement": round(agree / max(1, total), 4), "positions": total,
            "bits_per_char_fp32": {l: v["bits_per_char"] for l, v in ppl_fp.items()},
            "bits_per_char_int8": {l: v["bits_per_char"] for l, v in ppl_q8.items()},
            "bits_per_char_delta_int8_minus_fp32": delta,
            "speed_memory": {"fp32": _bench_subprocess(fp32_npz, "fp32", threads),
                             "int8": _bench_subprocess(int8_npz, "int8", threads)},
            "file_mb": {"fp32": round(Path(fp32_npz).stat().st_size / 2**20, 1),
                        "int8": round(Path(int8_npz).stat().st_size / 2**20, 1)}}


# ---------------------------------------------------------------- translation (FLORES-200, evaluation only)

def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    """chrF (Popovic 2015): character n-gram F-score, n = 1..6, beta = 2, spaces removed."""
    from collections import Counter as _C
    h, r = re.sub(r"\s+", "", hyp or ""), re.sub(r"\s+", "", ref or "")
    precs, recs = [], []
    for k in range(1, n + 1):
        hc = _C(h[i:i + k] for i in range(len(h) - k + 1))
        rc = _C(r[i:i + k] for i in range(len(r) - k + 1))
        if not hc or not rc:
            continue
        match = sum((hc & rc).values())
        precs.append(match / sum(hc.values()))
        recs.append(match / sum(rc.values()))
    if not precs:
        return 0.0
    p, rr = sum(precs) / len(precs), sum(recs) / len(recs)
    return 0.0 if p + rr == 0 else 100 * (1 + beta ** 2) * p * rr / (beta ** 2 * p + rr)


FLORES_DIRECTIONS = (("ko", "en"), ("en", "ko"), ("en", "ja"), ("en", "zh-Hans"), ("en", "zh-Hant"),
                     ("en", "ru"), ("en", "es"), ("en", "pt"), ("ja", "ko"))


def flores_eval(engine, per_direction: int = 20, max_new_tokens: int = 80, seed: int = 7) -> dict:
    """Raw model translation quality on FLORES-200 devtest (never trained on).
    The request is worded in the source language, as in training; temperature 0."""
    from .evalsets import flores_rows
    rows = flores_rows()
    if not rows or engine.backend is None:
        return {"skipped": "FLORES-200 not fetched (scripts/fetch_open_datasets.py --profile pi-ml)"
                if not rows else "no model"}
    import random as _r
    import sys as _s
    from .langs import system_prompt
    _s.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from extra_sources import translate_request
    rng = _r.Random(seed)
    sample = rng.sample(rows, min(per_direction, len(rows)))
    out = {}
    for src, tgt in FLORES_DIRECTIONS:
        scores, ok = [], 0
        for r in sample:
            q = translate_request(r[src], src, tgt, rng)
            engine.history.clear()
            g, _ = engine._generate(q, [], 0.0, max_new_tokens, system=system_prompt(src, engine.profile)
                                    if src not in ("ko", "en") else engine._system_koen(src))
            scores.append(chrf(g, r[tgt]))
            ok += lang_ok(g, tgt)
        out[f"{src}>{tgt}"] = {"chrf": round(sum(scores) / len(scores), 2), "target_lang_rate": round(ok / len(sample), 3),
                               "n": len(sample)}
    out["mean_chrf"] = round(sum(v["chrf"] for k, v in out.items() if isinstance(v, dict)) / len(FLORES_DIRECTIONS), 2)
    return out


# ---------------------------------------------------------------- driver

def run_eval_ml(checkpoint, out_dir, heldout=(), baseline=None, npz_fp32=None, npz_int8=None, neural="on",
                max_seconds=12.0,
                max_new_tokens=80, seed=7, threads=0, skip_quant=False, max_texts=60) -> dict:
    from .engine import HGAIEngineV11
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    texts = heldout_texts(heldout, per_lang=max_texts)
    rep = {"checkpoint": str(checkpoint), "heldout_texts": {k: len(v) for k, v in texts.items()},
           "settings": {"neural": neural, "max_seconds": max_seconds, "max_new_tokens": max_new_tokens}}
    sc = Scorer(checkpoint)
    rep["perplexity"] = perplexity(sc, texts, max_texts)
    del sc
    eng = HGAIEngineV11(checkpoint, seed=seed, neural=neural, max_seconds=max_seconds, max_new_tokens=max_new_tokens,
                        threads=threads)
    rep["dialogue"], rows = dialogue_quality(eng, eval_prompts())
    rep["regression"] = regression(eng)
    rep["translation_flores200"] = flores_eval(eng, max_new_tokens=max_new_tokens)
    with (out_dir / "eval_ml_samples.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if baseline:
        bsc = Scorer(baseline)
        base_ppl = perplexity(bsc, {k: v for k, v in texts.items() if k in ("ko", "en")}, max_texts)
        del bsc
        beng = HGAIEngineV11(baseline, seed=seed, neural=neural, max_seconds=max_seconds,
                             max_new_tokens=max_new_tokens, threads=threads)
        base_dlg, _ = dialogue_quality(beng, [p for p in eval_prompts() if p["lang"] in ("ko", "en")])
        base_reg = regression(beng)
        cmp = {}
        for lang in ("ko", "en"):
            c, b = rep["perplexity"].get(lang), base_ppl.get(lang)
            if c and b:
                cmp[lang] = {"bits_per_char": {"candidate": c["bits_per_char"], "baseline": b["bits_per_char"],
                                               "change_pct": round(100 * (c["bits_per_char"] / b["bits_per_char"] - 1), 2)}}
            for k in ("lang_match", "neural_share"):
                cmp.setdefault(lang, {})[k] = {"candidate": rep["dialogue"].get(lang, {}).get("final", {}).get(k),
                                               "baseline": base_dlg.get(lang, {}).get("final", {}).get(k)}
        worse_bpc = [l for l, v in cmp.items() if v.get("bits_per_char", {}).get("change_pct", 0) > 5]
        rep["ko_en_regression"] = {
            "baseline": str(baseline), "by_lang": cmp,
            "regression_tests": {"candidate": rep["regression"]["pass_rate"], "baseline": base_reg["pass_rate"]},
            "degraded": bool(worse_bpc) or rep["regression"]["pass_rate"] < base_reg["pass_rate"],
            "degraded_reasons": [f"{l} bits/char +{cmp[l]['bits_per_char']['change_pct']}%" for l in worse_bpc]
            + (["eval_tests pass rate dropped"] if rep["regression"]["pass_rate"] < base_reg["pass_rate"] else []),
        }
    if not skip_quant:
        if str(checkpoint).endswith(".pt"):
            from .npmodel import export_npz
            tmp = Path(tempfile.mkdtemp())
            if npz_fp32 is None:
                npz_fp32 = tmp / "fp32.npz"
                export_npz(checkpoint, npz_fp32, quant="fp32")
            if npz_int8 is None:
                npz_int8 = tmp / "int8.npz"
                export_npz(checkpoint, npz_int8, quant="int8")
        if npz_fp32 and npz_int8:
            rep["quantization"] = quantization_report(npz_fp32, npz_int8, texts, threads=threads)
    (out_dir / "eval_ml_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rep
