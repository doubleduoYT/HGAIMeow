"""Print a compact, reviewable digest of a pi-ml evaluation directory to stdout.

Job logs are readable where artifacts are not (blocked hosts, expired retention),
so evaluation workflows print this digest into the log as well as saving it.
Usage: python scripts/digest_pi_ml.py work/reports [--out digest.json]
"""
import json
import sys
from pathlib import Path


def _read(root: Path, name: str):
    p = root / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None


def digest(root: Path) -> dict:
    out = {}
    for name in ("pretrain_progress.json", "sft_progress.json"):
        d = _read(root, name)
        if d:
            out[name.split(".")[0]] = {k: d.get(k) for k in ("step", "total_steps", "tokens_seen", "best_val", "complete")}
    out["quality_gate"] = _read(root, "quality_gate.json")
    diag = _read(root, "raw_diagnostic.json") or {}
    out["raw_diagnostic"] = {k: v for k, v in diag.items() if k != "rows"}
    rows = diag.get("rows") or []
    out["raw_diagnostic_rows"] = [{k: (str(v)[:120] if isinstance(v, str) else v) for k, v in r.items()
                                   if k in ("category", "lang", "raw_decoded", "forced_decoded", "first_stop_prob", "whitespace_only")}
                                  for r in rows]
    sk = _read(root, "skills.json") or {}
    out["skills_summary"] = sk.get("summary")
    out["skills_rows"] = [f"{r['track']}|{r['category']}|{r['lang']}|{r['source']}|hit={int(r['hit'])}|"
                          f"rep={int(r['repetitive'])}|{r['answer'][:100]!r}" for r in sk.get("rows", [])]
    ml = _read(root, "eval_ml_report.json") or {}
    out["perplexity"] = {l: {k: v.get(k) for k in ("bits_per_char", "token_ppl", "top1_acc")}
                         for l, v in (ml.get("perplexity") or {}).items()}
    out["flores200"] = ml.get("translation_flores200")
    out["ko_en_regression"] = ml.get("ko_en_regression")
    q = ml.get("quantization") or {}
    out["quantization"] = {k: q.get(k) for k in ("top1_agreement", "bits_per_char_delta_int8_minus_fp32", "file_mb",
                                                 "speed_memory")}
    out["dialogue_final"] = {l: {k: v.get("final", {}).get(k) for k in ("neural_share", "lang_match", "fallback_kinds")}
                             for l, v in (ml.get("dialogue") or {}).items()}
    samples = root / "eval_ml_samples.jsonl"
    if samples.exists():
        lines = [json.loads(x) for x in samples.read_text(encoding="utf-8").splitlines() if x.strip()]
        out["dialogue_samples"] = [{k: (str(v)[:120] if isinstance(v, str) else v) for k, v in r.items()}
                                   for r in lines[:40]]
    out["eval_report"] = _read(root, "eval_report.json")
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    d = digest(root)
    text = json.dumps(d, ensure_ascii=False, indent=1, default=str)
    if "--out" in sys.argv:
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text(text + "\n", encoding="utf-8")
    print("=== PI-ML DIGEST BEGIN ===")
    print(text)
    print("=== PI-ML DIGEST END ===")
