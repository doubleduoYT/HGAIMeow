#!/usr/bin/env python3
"""V12 data report: sources and licenses, filtering and deduplication per source,
characters and tokens per language against the target shares, SFT counts.

    python scripts/v12_data_report.py --work work --config V12_DATA.json --out work/reports/v12_data_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    w = Path(a.work)
    cfg = load(a.config)
    meta = load(w / "build/pretrain.meta.json", {})
    corpus = load(w / "reports/corpus_stats.json", {})
    ext = load(w / "reports/external_report.json", {})
    sft = load(w / "build/sft/stats.json", {})
    reg = {e["name"]: e for e in load(ROOT / "data/sources/registry.json")["datasets"]}

    train = (meta.get("tokens_by_lang") or {}).get("train", {})
    total = sum(train.values()) or 1
    target = cfg.get("token_share_target", {})
    share = {k: round(v / total, 4) for k, v in sorted(train.items())}
    sources = {}
    for name, rec in (ext.get("datasets") or {}).items():
        e = reg.get(name, {})
        sources[name] = {"status": rec.get("status"), "use": e.get("use"), "hf_id": e.get("hf_id"),
                         "license": e.get("license") or e.get("expected_license"),
                         "attribution": e.get("attribution"), "commercial": e.get("commercial"),
                         "examples": rec.get("examples"), "by_lang": rec.get("by_lang"), "scale": rec.get("scale"),
                         "reason": rec.get("reason")}
    sources["kowiki"] = {"status": "ok", "use": "pretrain", "license": "CC BY-SA 4.0 / GFDL",
                         "attribution": "Korean Wikipedia contributors (dumps.wikimedia.org)"}
    report = {
        "purpose": "V12 continued pretraining of the 26.45M pi-ml model (same architecture, same 32K tokenizer)",
        "tokenizer_sha256": meta.get("tokenizer_sha256"), "vocab_size": meta.get("vocab_size"),
        "total_tokens": meta.get("train_tokens"), "val_tokens": meta.get("val_tokens"),
        "tokens_by_lang": train, "token_share": share, "target_share": target,
        "share_error": {k: round(share.get(k, 0) - v, 4) for k, v in target.items()},
        "char_budget": cfg.get("lang_budget"), "limited_by": corpus.get("limited_by"),
        "corpus_chars_by_lang": {k: v.get("kept_chars") for k, v in (corpus.get("by_lang") or {}).items()},
        "available_chars_by_lang": {k: v.get("available_chars") for k, v in (corpus.get("by_lang") or {}).items()},
        "documents": corpus.get("documents"), "kept_by_source": corpus.get("kept_by_source"),
        "filtering_and_dedup_by_source": corpus.get("filter_by_source"),
        "sft": {k: sft.get(k) for k in ("examples", "train", "val", "by_family", "by_lang", "profile") if k in sft} or sft,
        "sources": sources,
        "policy": ["Only sources in data/sources/registry.json with recorded licenses are fetched.",
                   "No private user conversations are used (none are collected; sessions live in memory only).",
                   "Documents overlapping evaluation prompts or SFT answers are removed (eval_idx / sft_idx).",
                   "Near-duplicates are removed with MinHash; PII (emails, phone numbers, ...) is masked.",
                   "Documents are never repeated to fill a language share (exact mode shrinks the corpus instead)."],
        "steps_tokens": {"tokens_per_step": 8 * 512,
                         "milestones": {str(s): s * 8 * 512 for s in (50000, 100000, 150000, 200000)},
                         "epochs_at_milestones_from_25k": {
                             str(s): round((s - 25000) * 8 * 512 / max(1, meta.get("train_tokens") or 1), 2)
                             for s in (50000, 100000, 150000, 200000)}},
    }
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("total_tokens", "token_share", "target_share", "limited_by")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
