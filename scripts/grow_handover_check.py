"""Check an HGAI Grow export directory before it is handed over for training.

Run it on the server (or wherever the export is), on the directory that holds the
grow-vNNNN/ versions:

  python scripts/grow_handover_check.py /var/lib/hgai-grow/exports [--json report.json]

It prints counts and hashes only, never submission text, so the output can be pasted
into an issue or chat. It fails (exit 1) when any of these holds:
  - a version's sft.jsonl does not match its manifest hash (edited after export)
  - a row lacks reviewer, consent version, licence or source "hgai-grow"
  - a row has a consent version other than the current one
  - a row overlaps an evaluation item (EvalGuard: exact and near-duplicate user turns,
    reference answers, release probes)  -> those rows would be dropped by merge_extra_sft
    anyway; here they are reported so the moderator can see why
  - a row still contains personal-data patterns after redaction (e-mail, phone, card,
    long tokens, ...): such rows need a human look before training
Withdrawn ids listed in any manifest are dropped first, exactly as training does.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hgai_grow.dataset import GrowDataError, load_sft  # noqa: E402
from hgai_grow.store import CONSENT_VERSION  # noqa: E402
from hgai11.evalguard import EvalGuard  # noqa: E402
from hgai11.redact import redact, residual_risk  # noqa: E402


def check(root: str | Path, guard: EvalGuard | None = None) -> dict:
    rep: dict = {"root_versions": 0, "ok": False, "problems": []}
    try:
        rows, meta = load_sft(root)
    except GrowDataError as e:
        rep["problems"].append(f"load: {e}")
        return rep
    rep.update(meta)
    rep["root_versions"] = len(meta["versions"])
    g = guard or EvalGuard()
    by_lang, by_cat, by_lic = Counter(), Counter(), Counter()
    overlap, pii, consent_old = Counter(), Counter(), 0
    usable = 0
    for r in rows:
        by_lang[r.get("lang") or "?"] += 1
        by_cat[r.get("category") or "?"] += 1
        by_lic[r.get("license") or "?"] += 1
        if r.get("consent") != CONSENT_VERSION:
            consent_old += 1
        why = g.messages_reason(r["messages"])
        if why:
            overlap[why.split(":")[0]] += 1
            continue
        risk = set()
        for m in r["messages"]:
            c = {}
            redact(m["content"], c)
            risk |= {k for k, v in c.items() if v} | set(residual_risk(m["content"]))
        if risk:
            for k in risk:
                pii[k] += 1
            continue
        usable += 1
    rep.update({"by_lang": dict(by_lang), "by_category": dict(by_cat), "by_license": dict(by_lic),
                "eval_overlap": dict(overlap), "personal_data_patterns": dict(pii),
                "old_consent_version": consent_old, "usable_rows": usable})
    if consent_old:
        rep["problems"].append(f"{consent_old} rows carry a consent version other than {CONSENT_VERSION}")
    if pii:
        rep["problems"].append(f"{sum(pii.values())} personal-data pattern hits: review those rows by hand")
    rep["ok"] = not rep["problems"]
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="directory holding grow-vNNNN/ export versions")
    ap.add_argument("--json", help="also write the report here")
    a = ap.parse_args()
    rep = check(a.root)
    txt = json.dumps(rep, ensure_ascii=False, indent=1)
    print(txt)
    if a.json:
        Path(a.json).write_text(txt + "\n", encoding="utf-8")
    raise SystemExit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
