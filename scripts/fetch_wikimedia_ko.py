"""Korean Wikimedia text for pretraining: Wikipedia, Wikisource and Wikibooks article dumps (CC BY-SA 4.0).

    python scripts/fetch_wikimedia_ko.py --out out/wikimedia_ko.jsonl --report out/wikimedia_ko.json \
        [--projects kowiki kowikisource kowikibooks] [--max-docs N]

The pages-articles dumps come from dumps.wikimedia.org (the build already reads kowiki from there). Every
article goes through the same document filters as the web sources (scripts/fetch_open_datasets.py: quality,
language share, protected evaluation texts, SFT answers, near-duplicates) and personal data masking. The
build used only the first 100,000 Wikipedia articles (max_wiki_docs); this reads them all, and the packer
drops what the corpus already holds.

License: text of Wikimedia projects is CC BY-SA 4.0 (Wikimedia Terms of Use, section 7); attribution is
the project and the article title, kept in each record ("source", "title"). Wikinews is left out: its
license differs by language edition and was not checked for Korean.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

PROJECTS = {
    "kowiki": "Korean Wikipedia",
    "kowikisource": "Korean Wikisource",
    "kowikibooks": "Korean Wikibooks",
}
LICENSE = "CC BY-SA 4.0"
LICENSE_URL = "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use"
URL = "https://dumps.wikimedia.org/{p}/latest/{p}-latest-pages-articles.xml.bz2"


def download(project: str, work: Path) -> Path | None:
    path = work / f"{project}.xml.bz2"
    if not path.exists() or path.stat().st_size == 0:
        r = subprocess.run(["wget", "--tries=3", "--timeout=60", "-c", "-q", "-O", str(path), URL.format(p=project)])
        if r.returncode != 0 or not path.exists() or path.stat().st_size == 0:
            path.unlink(missing_ok=True)
            return None
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--projects", nargs="+", default=list(PROJECTS))
    ap.add_argument("--work", default="work/wikimedia")
    ap.add_argument("--max-docs", type=int, default=0, help="per project (0 = all)")
    a = ap.parse_args(argv)
    from fetch_open_datasets import Filters
    from hgai11.corpus import iter_wiki_dump
    from hgai11.dataprep import mask_pii
    from hgai11.evalsets import protected_texts

    # Every evaluation set in data/eval_release is protected too (the HGSoft knowledge set included).
    extra = []
    for f in sorted((ROOT / "data" / "eval_release").glob("*.jsonl")):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            extra += [t for t in r.get("turns", []) if isinstance(t, str)] + ([r["prompt"]] if isinstance(r.get("prompt"), str) else [])
    filters = Filters(protected_texts() + extra, seed=0)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"license": LICENSE, "license_url": LICENSE_URL, "protected_texts": len(extra), "projects": {}}
    with out.open("w", encoding="utf-8") as fh:
        for p in a.projects:
            path = download(p, work)
            if path is None:
                report["projects"][p] = {"error": "dump not available"}
                continue
            kept, dropped = 0, Counter()
            for doc in iter_wiki_dump(path, max_docs=a.max_docs or None):
                title, _, body = doc.partition("\n")
                reasons = filters.doc(doc, "ko")
                if reasons:
                    dropped.update(reasons)
                    continue
                fh.write(json.dumps({"text": mask_pii(doc), "lang": "ko", "source": p, "title": title,
                                     "license": LICENSE}, ensure_ascii=False) + "\n")
                kept += 1
            report["projects"][p] = {"name": PROJECTS.get(p, p), "dump": URL.format(p=p), "bytes": path.stat().st_size,
                                     "kept": kept, "dropped": dict(dropped.most_common())}
            print(p, json.dumps(report["projects"][p], ensure_ascii=False), flush=True)
            path.unlink()   # the runner's disk
    Path(a.report).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
