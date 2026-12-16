"""Fail-closed evidence validation for AI review; never publishes or edits a model."""
import hashlib
import math
import re
from pathlib import Path

LANGS = {"ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt"}

def validate(evidence, artifact, expected_commit):
    errors = []
    def require(condition, label):
        if not condition:
            errors.append(label)
    def score(value, minimum, maximum):
        return type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum
    try:
        require(evidence["reviewer_type"] == "ai" and bool(evidence["reviewer"].strip()), "reviewer")
        require(evidence["forced"] is False, "forced")
        require(bool(re.fullmatch(r"[0-9a-f]{40}", expected_commit)) and evidence["source_commit"] == expected_commit, "commit")
        h = hashlib.sha256()
        with Path(artifact).open("rb") as f:
            for chunk in iter(lambda: f.read(1048576), b""):
                h.update(chunk)
        require(h.hexdigest() == evidence["artifact_sha256"], "artifact")
        require(evidence["params"] == 26450304 and evidence["vocab_size"] == 32000, "architecture")
        for key in ("training_complete", "automated_checks_passed", "ko_en_no_regression", "fp32_int8_generation_compared", "security_tests_passed", "service_tests_passed"):
            require(evidence[key] is True, key)
        require(type(evidence["raw_empty"]) is int and evidence["raw_empty"] == 0, "raw_empty")
        require(score(evidence["raw_accuracy"], .8, 1), "raw_accuracy")
        require(score(evidence["int8_top1"], .95, 1), "int8_top1")
        rates = evidence["language_match"]
        require(set(rates) == LANGS and all(score(v, .95, 1) for v in rates.values()), "language_match")
        samples = evidence["independent_samples"]
        require(isinstance(samples, list) and len(samples) >= 48, "sample_count")
        require({s["lang"] for s in samples} == LANGS, "sample_languages")
        require(len({(s["lang"], s["prompt"]) for s in samples}) == len(samples), "duplicate_samples")
        for s in samples:
            require(all(isinstance(s[k], str) and s[k].strip() for k in ("prompt", "fp32_reply", "int8_reply", "rationale")), "sample_text")
        for k in ("naturalness", "correctness", "persona"):
            require(bool(samples) and all(score(s[k], 1, 5) for s in samples) and sum(s[k] for s in samples)/len(samples) >= 4, k)
    except (KeyError, TypeError, ValueError, AttributeError, OSError, ZeroDivisionError):
        errors.append("missing_or_invalid_evidence")
    return {"reviewer_type": "ai", "evidence_valid": not errors, "errors": errors, "deploy_allowed": False}
