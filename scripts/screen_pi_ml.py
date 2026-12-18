"""Machine quality screening; does not create human approval or publish anything."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
def read(name):
    return json.loads((root / name).read_text(encoding="utf-8"))

progress = read("pretrain_progress.json")
status = read("status.json")
ml = read("eval_ml_report.json")
skills = read("skills.json")
diag = read("raw_diagnostic.json")
raw = skills["summary"]["raw"]
langs = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")
checks = {
    "pretraining_target_reached": progress["step"] >= progress["total_steps"] and progress["tokens_seen"] >= 40000000,
    "sft_target_reached": bool(read("sft_progress.json")["complete"]),
    "raw_nonempty_all": raw["total"] == 48 and raw["empty"] == 0 and diag["empty_raw_count"] == 0,
    "raw_skill_keyword_screen": raw["total"] == 48 and raw["hits"] / 48 >= 0.70,
    "all_languages_final_match": all(ml.get("dialogue", {}).get(l, {}).get("final", {}).get("lang_match", 0) >= 0.95 for l in langs),
    "ko_en_not_degraded": ml.get("ko_en_regression", {}).get("degraded") is False and all(
        ml.get("ko_en_regression", {}).get("by_lang", {}).get(l, {}).get("bits_per_char", {}).get("change_pct", 999) <= 5 for l in ("ko","en")),
    "quant_top1_agreement": ml.get("quantization", {}).get("top1_agreement", 0) >= 0.95,
    "translation_nonzero": ml.get("translation_flores200", {}).get("mean_chrf", 0) > 0,
    "human_approved": status.get("deploy_allowed") is True,
}
result = {"checks": checks, "automated_screen_passed": all(v for k, v in checks.items() if k != "human_approved"),
          "deploy_allowed": all(checks.values()), "published": False,
          "note": "Keyword and language screening is not human quality review. No forced approval or release."}
(root / "quality_gate.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
