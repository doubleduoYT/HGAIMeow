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
import sqlite3
from contextlib import closing
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hgai_grow.dataset import GrowDataError, load_sft  # noqa: E402
from hgai_grow.store import CONSENT_VERSION, DEFAULT_LICENSE  # noqa: E402
from hgai11.evalguard import EvalGuard  # noqa: E402
from hgai11.redact import redact, residual_risk  # noqa: E402


def verify_server(root, db_path, rows, versions):
    """Compare the full export chain with one read-only server snapshot."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        manifests = {v: json.loads(m) for v, m in db.execute("SELECT version, manifest FROM exports")}
        if set(manifests) != {v["version"] for v in versions}:
            return False
        for name, expected in manifests.items():
            if Path(name).name != name or not name.startswith("grow-v"):
                return False
            path = Path(root) / name / "manifest.json"
            if json.loads(path.read_text(encoding="utf-8")) != expected:
                return False
        approved = dict((i, tuple(fields)) for i, *fields in db.execute("""
            SELECT id, exported_in, decided_by, consent_version, license FROM submissions
            WHERE status='approved' AND exported_in IS NOT NULL
            AND NOT EXISTS (SELECT 1 FROM withdrawals WHERE grow_id=submissions.id)
        """))
        return all(approved.get(r["grow_id"]) ==
                   (r["grow_version"], r["reviewed_by"], r["consent"], r["license"]) for r in rows)


def check(root: str | Path, guard: EvalGuard | None = None, db_path=None) -> dict:
    rep: dict = {"root_versions": 0, "ok": False, "problems": []}
    try:
        rows, meta = load_sft(root)
    except GrowDataError as e:
        rep["problems"].append(f"load: {e}")
        return rep
    rep.update(meta)
    rep["server_verified"] = None
    if db_path is not None:
        rep["server_verified"] = verify_server(root, db_path, rows, meta["versions"])
        if not rep["server_verified"]:
            rep["problems"].append("Export chain or current approvals disagree with server")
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
            continue
        if r["license"] != DEFAULT_LICENSE:
            rep["problems"].append("Non-default license requires review")
            continue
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
    if overlap:
        rep["problems"].append("Evaluation overlap requires review")
    if consent_old:
        rep["problems"].append(f"{consent_old} rows carry a consent version other than {CONSENT_VERSION}")
    if pii:
        rep["problems"].append(f"{sum(pii.values())} personal-data pattern hits: review those rows by hand")
    rep["ok"] = not rep["problems"]
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="directory holding grow-vNNNN/ export versions")
    ap.add_argument("--db", help="read-only Grow SQLite database for live approval and withdrawal checks")
    ap.add_argument("--json", help="also write the report here")
    a = ap.parse_args()
    rep = check(a.root, db_path=a.db)
    txt = json.dumps(rep, ensure_ascii=False, indent=1)
    print(txt)
    if a.json:
        Path(a.json).write_text(txt + "\n", encoding="utf-8")
    raise SystemExit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
