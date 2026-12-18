"""Apply exact-text changes to the website code deployed on the Pi, safely (dry run by default).

The website on the Pi may differ from any repository, so changes are written as a small JSON spec
of exact replacements, prepared after reading deploy/pi/web_diag.py's report:

  {"description": "...",
   "changes": [{"file": "src/chat.js", "old": "session: \\"website\\"", "new": "session: sessionKey", "count": 1}]}

  python3 deploy/pi/web_patch.py --root /path/to/site --spec fix.json            # dry run: diff only
  python3 deploy/pi/web_patch.py --root /path/to/site --spec fix.json --apply    # back up, then write
  python3 deploy/pi/web_patch.py --root /path/to/site --revert /path/to/site/.hgaim-patch-backup-<time>

Rules: every `old` must occur exactly `count` times (default 1) in its file, or nothing at all is
written; files must stay inside --root (no absolute paths, no ".."); each changed file is copied
to <root>/.hgaim-patch-backup-<time>/ first, with a manifest (sha256 before/after). The tool
never restarts a service, never touches Caddy or other configuration outside --root: restarting
the website after a review is the owner's step.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def inside(root: Path, rel: str) -> Path:
    if os.path.isabs(rel) or ".." in Path(rel).parts:
        raise SystemExit(f"refused: {rel!r} must be a relative path inside the root")
    p = (root / rel).resolve()
    if root not in p.parents:
        raise SystemExit(f"refused: {rel!r} resolves outside the root")
    return p


def plan(root: Path, spec: dict) -> dict:
    files: dict[Path, str] = {}
    problems = []
    for i, c in enumerate(spec.get("changes", [])):
        p = inside(root, c["file"])
        if not p.is_file():
            problems.append(f"change {i}: {c['file']} not found")
            continue
        text = files.get(p)
        if text is None:
            text = p.read_text(encoding="utf-8")
        want = int(c.get("count", 1))
        n = text.count(c["old"])
        if n != want:
            problems.append(f"change {i}: {c['file']}: expected {want} occurrence(s) of the old text, found {n}")
            continue
        files[p] = text.replace(c["old"], c["new"])
    return {"files": files, "problems": problems}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--spec")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--revert", help="a backup directory written by --apply")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    if a.revert:
        b = Path(a.revert).resolve()
        man = json.loads((b / "manifest.json").read_text())
        for f in man["files"]:
            dst = inside(root, f["file"])
            cur = sha(dst.read_bytes()) if dst.exists() else None
            if cur != f["sha256_after"]:
                print(f"skip {f['file']}: changed since the patch (sha {cur and cur[:12]})", file=sys.stderr)
                continue
            shutil.copy2(b / "files" / f["file"], dst)
            print(f"restored {f['file']}")
        return
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    r = plan(root, spec)
    if r["problems"]:
        print("nothing written:\n  " + "\n  ".join(r["problems"]), file=sys.stderr)
        raise SystemExit(1)
    for p, new in r["files"].items():
        old = p.read_text(encoding="utf-8")
        sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                   f"a/{p.relative_to(root)}", f"b/{p.relative_to(root)}"))
    if not a.apply:
        print(f"\n[dry run] {len(r['files'])} file(s) would change; add --apply to write them (with a backup).")
        return
    b = root / f".hgaim-patch-backup-{time.strftime('%Y%m%d-%H%M%S')}"
    (b / "files").mkdir(parents=True)
    man = {"description": spec.get("description", ""), "created": time.time(), "files": []}
    for p, new in r["files"].items():
        rel = str(p.relative_to(root))
        (b / "files" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, b / "files" / rel)
        before = p.read_bytes()
        tmp = p.with_name(p.name + ".hgaim-tmp")
        tmp.write_text(new, encoding="utf-8")
        shutil.copymode(p, tmp)
        os.replace(tmp, p)
        man["files"].append({"file": rel, "sha256_before": sha(before), "sha256_after": sha(p.read_bytes())})
    (b / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    print(f"\n[applied] {len(man['files'])} file(s); backup and manifest in {b}\n"
          f"revert: python3 {sys.argv[0]} --root {root} --revert {b}\n"
          "The website process was not restarted: restart it yourself after checking the change.")


if __name__ == "__main__":
    main()
