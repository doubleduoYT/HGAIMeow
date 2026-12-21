"""Build a conservative REL-7 exclusion list from the frozen base and generated SFT sources."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hgai11.arith_holdout import ITEMS, overlaps, pair, reserved


def audit(base, data):
    sources = [base / "train.jsonl", base / "val.jsonl"]
    for folder, names in [("sft_v12", ("persona_20261216", "inputs_20261218", "state_20261218",
                                      "halluc_20261218")), ("sft_rel", ("release_20261221", "arith_steps_20261221"))]:
        sources.extend(data / folder / (name + ".jsonl") for name in names)
    protected = reserved()
    items = [i for i in map(json.loads, ITEMS.read_text().splitlines()) if i["bucket"] != "seen"]
    report = {}
    for path in sources:
        raw = path.read_bytes()
        hits = set()
        for line in raw.splitlines():
            if line.strip():
                hits.update(overlaps(json.loads(line)["messages"], protected))
        report[path.name] = {"sha256": hashlib.sha256(raw).hexdigest(),
                             "excluded": sorted(i["id"] for i in items if pair(i) in hits)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.base, args.data), indent=2))
