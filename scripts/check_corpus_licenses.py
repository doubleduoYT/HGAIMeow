#!/usr/bin/env python3
"""License manifest of a packed corpus: every source in the pack report must be in data/corpus/<v>/LICENSES.json.

    python scripts/check_corpus_licenses.py --report out/pack_report.json --licenses data/corpus/v13/LICENSES.json \
        --out licenses.json

Prints a table (tokens and license per source) and whether the pack may be published: only when every source,
the base corpus included, is "yes...". Exit 1 on a source missing from the manifest."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--licenses", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rep = json.loads(Path(a.report).read_text())
    lic = json.loads(Path(a.licenses).read_text())["sources"]
    tokens = defaultdict(int)
    tokens["v12_base"] = int(rep["base"]["train_tokens"])
    for r in rep["rows"]:
        tokens[r["source"].split(":", 1)[-1]] += int(r["tokens_kept"])
    missing = sorted(s for s in tokens if s not in lic)
    rows = [{"source": s, "tokens": n, **lic.get(s, {})} for s, n in sorted(tokens.items(), key=lambda x: -x[1])]
    public_ok = not missing and all(str(r.get("public_release", "")).startswith("yes") for r in rows)
    blocking = [r["source"] for r in rows if not str(r.get("public_release", "")).startswith("yes")]
    out = {"public_release_allowed": public_ok, "blocking_sources": blocking, "missing_from_manifest": missing,
           "blocking_tokens": sum(r["tokens"] for r in rows if r["source"] in blocking), "rows": rows}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print("| source | tokens | license | public release |")
    print("|---|---|---|---|")
    for r in rows:
        print(f"| {r['source']} | {r['tokens']:,} | {r.get('license', 'MISSING')} | {r.get('public_release', 'MISSING')} |")
    print(f"\npublic release allowed: {public_ok}; blocking: {', '.join(blocking) or 'none'}")
    if missing:
        print(f"sources missing from {a.licenses}: {missing}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
