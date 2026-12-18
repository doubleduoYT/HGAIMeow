"""Read HGAI Grow dataset versions for training (the only way Grow data reaches SFT).

A version directory (grow-v0001, ...) is accepted only if its manifest's sha256 matches
the file on disk; every row must carry a moderator (reviewed_by), a consent version and
a license. Items withdrawn by their contributors after export are listed in later
manifests and dropped here from every older version.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


class GrowDataError(ValueError):
    pass


def load_sft(root: str | Path) -> tuple[list[dict], dict]:
    root = Path(root)
    versions = sorted(p for p in root.glob("grow-v*") if (p / "manifest.json").exists())
    if not versions:
        raise GrowDataError(f"no grow-v* dataset versions in {root}")
    rows, withdrawn, rep = [], set(), {"versions": [], "dropped_withdrawn": 0, "rows": 0}
    for v in versions:
        man = json.loads((v / "manifest.json").read_text(encoding="utf-8"))
        f = v / "sft.jsonl"
        data = f.read_bytes() if f.exists() else b""
        want = man.get("files", {}).get("sft.jsonl", {}).get("sha256")
        if want != hashlib.sha256(data).hexdigest():
            raise GrowDataError(f"{v.name}: sft.jsonl does not match its manifest (edited after export?)")
        withdrawn |= set(man.get("withdrawn", []))
        vr = [json.loads(l) for l in data.decode("utf-8").splitlines() if l.strip()]
        for r in vr:
            if not (r.get("reviewed_by") and r.get("consent") and r.get("license") and r.get("source") == "hgai-grow"):
                raise GrowDataError(f"{v.name}: row {r.get('grow_id')} lacks review, consent or license")
            r.setdefault("group", f"grow-{r['grow_id']}")
        rows += vr
        rep["versions"].append({"version": man["version"], "rows": len(vr), "sha256": want})
    kept = [r for r in rows if r["grow_id"] not in withdrawn]
    rep["dropped_withdrawn"] = len(rows) - len(kept)
    rep["withdrawn_ids"] = len(withdrawn)
    rep["rows"] = len(kept)
    return kept, rep
