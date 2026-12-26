#!/usr/bin/env python3
"""Print a release_probe.py report: the summary per mode and every reply (one line each), so
the replies can be read in a CI job log."""
import json
import sys


def main(path):
    r = json.load(open(path, encoding="utf-8"))
    for mode, v in r["modes"].items():
        print(f"== {mode} summary", json.dumps(v["summary"]["all"], ensure_ascii=False))
        for row in v["rows"]:
            flags = [k for k in ("fffd", "empty", "self_intro", "code_like", "same_as_prev", "cat_in_exact") if row.get(k)]
            if not row.get("lang_ok"):
                flags.append(f"lang:{row.get('lang')}")
            if row.get("new_numbers"):
                flags.append("nums:" + ",".join(row["new_numbers"][:3]))
            reply = " ".join(str(row["reply"]).split())[:160]
            print(f"PROBE {mode} {row['id']} t{row['turn']} [{row.get('source')}] {row['prompt'][:40]!r} => {reply!r} {flags if flags else ''}")


if __name__ == "__main__":
    main(sys.argv[1])
