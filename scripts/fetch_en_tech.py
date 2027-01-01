#!/usr/bin/env python3
"""English technical and programming text: a separate data candidate (docs/NEXTGEN_DATA_SWITCH.md §7).

    python scripts/fetch_en_tech.py --out en_tech --tokenizer hgai11_spm.model [--wiki-shards 6] [--limit-docs N]

Runs in the private data repository's workflow (docs/TRAINING_DATA_STORAGE.md): its output is text and is not
published. Only sources whose license allows reuse with attribution are fetched, each at a recorded commit or
file, and the license text found there is checked against what the manifest expects (a mismatch stops the run):

| source | where | license |
|---|---|---|
| python_docs | the Python documentation, text build (docs.python.org archive) | PSF License v2 (code examples 0BSD) |
| rust_book | github.com/rust-lang/book, src/*.md | MIT or Apache-2.0 |
| mdn | github.com/mdn/content, files/en-us/**/index.md | prose CC BY-SA 2.5, code samples CC0 |
| k8s_docs | github.com/kubernetes/website, content/en/docs | CC BY 4.0 |
| enwiki_tech | English Wikipedia (wikimedia/wikipedia 20231101.en), technical articles by keyword score | CC BY-SA 4.0 / GFDL |

Cleaning: front matter, templates and macros, HTML tags and link targets removed; code blocks kept (they are
the point of the set). Quality: at least 400 characters and 60% ASCII letters among letters, no page that is
mostly a list of links; exact and near duplicates dropped (hashed 8-word shingles, Jaccard >= 0.8 on a sample).
Writes <out>/<source>.jsonl (title, url, text, source, license), <out>/report.json (documents, characters,
tokens with the corpus tokenizer, drops by reason, license checks) and <out>/ATTRIBUTION.md.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

UA = {"User-Agent": "hgaim-data-builder/1.0"}

REPOS = {
    "rust_book": {"repo": "https://github.com/rust-lang/book", "glob": "src/**/*.md",
                  "license_files": ["LICENSE-MIT", "LICENSE-APACHE"], "expect": ["Permission is hereby granted, free of charge", "Apache License"],
                  "license": "MIT OR Apache-2.0", "url": "https://doc.rust-lang.org/book/",
                  "extra_dirs": ["listings"]},   # the code that {{#include ...}} lines pull in
    "mdn": {"repo": "https://github.com/mdn/content", "glob": "files/en-us/**/index.md",
            "license_files": ["LICENSE.md"], "expect": ["Attribution-ShareAlike", "CC0"],
            "license": "prose CC BY-SA 2.5, code samples CC0", "url": "https://developer.mozilla.org/en-US/docs/"},
    "k8s_docs": {"repo": "https://github.com/kubernetes/website", "glob": "content/en/docs/**/*.md",
                 "license_files": ["LICENSE"], "expect": ["Attribution 4.0 International"],
                 "license": "CC BY 4.0", "url": "https://kubernetes.io/docs/"},
}
# The archive's file name carries the patch release (python-3.13.N-docs-text.tar.bz2): taken from the download page.
PY_DOCS = {"page": "https://docs.python.org/3.13/download.html", "license_path": "license.txt",
           "expect": ["PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2"], "license": "PSF License v2 (examples 0BSD)"}
WIKI = {"base": "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/",
        "shards": 41, "license": "CC BY-SA 4.0 / GFDL (Wikipedia)"}
TECH = re.compile(r"\b(programming language|source code|compiler|interpreter|algorithm|data structure|operating system|"
                  r"software|computer|kernel|protocol|database|SQL|encryption|cryptograph\w*|network|bandwidth|"
                  r"processor|CPU|GPU|memory|cache|byte|bit|binary|function|variable|object-oriented|API|library|"
                  r"framework|JavaScript|Python|Java|C\+\+|Rust|Linux|Unix|Windows|HTTP|TCP|IP address|server|"
                  r"machine learning|neural network|compil\w+|runtime|thread|concurren\w+|hash|tree|graph theory|"
                  r"open-source|version control|Git|integer|floating-point|Boolean|regular expression)\b")


def sh(*cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


_FENCE = re.compile(r"^(```|~~~).*?^\1[ \t]*$", re.S | re.M)
_INCLUDE = re.compile(r"\{\{#(?:rustdoc_)?include\s+([^}\s:]+)(?::([^}\s]+))?\s*\}\}")


def resolve_includes(t: str, base: Path, root: Path) -> str:
    """mdBook's {{#include file[:anchor]}} and {{#rustdoc_include ...}}: the listing's text (the part between
    ANCHOR / ANCHOR_END when an anchor is named). A file outside the clone or missing leaves nothing."""
    def one(m):
        f = (base / m.group(1)).resolve()
        if not f.is_file() or root.resolve() not in f.parents:
            return ""
        lines = f.read_text(errors="replace").splitlines()
        a = m.group(2)
        if a and not a[0].isdigit():
            try:
                i = next(k for k, l in enumerate(lines) if re.search(rf"ANCHOR:\s*{re.escape(a)}\b", l))
                j = next(k for k, l in enumerate(lines) if k > i and re.search(rf"ANCHOR_END:\s*{re.escape(a)}\b", l))
                lines = lines[i + 1:j]
            except StopIteration:
                pass
        return "\n".join(l for l in lines if "ANCHOR" not in l)
    return _INCLUDE.sub(one, t)


def _clean_prose(t: str) -> str:
    t = re.sub(r'\{\{<\s*glossary_tooltip[^>]*?text="([^"]*)"[^>]*>\}\}', r"\1", t)  # Hugo glossary: keep the word
    t = re.sub(r"\{\{<[^>]*>\}\}|\{\{%[^%]*%\}\}", "", t)                 # other Hugo shortcodes
    t = re.sub(r'\{\{\s*\w+\(\s*["\']([^"\']+)["\'][^)]*\)\s*\}\}', r"\1", t)      # MDN reference macros: keep the name
    t = re.sub(r"\{\{\s*[\w-]+\s*(\([^)]*\))?\s*\}\}", "", t)             # MDN macros
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    t = re.sub(r"</?[a-zA-Z][^>\n]*>", "", t)                             # HTML tags
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)                        # links: keep the text
    t = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", t)
    t = re.sub(r"^\[[^\]]+\]:\s*\S+.*$", "", t, flags=re.M)                # link definitions
    return t


def clean_md(t: str) -> str:
    """Markup out of the prose; fenced code blocks are kept as written (HTML in an example is the example)."""
    t = re.sub(r"\A---\n.*?\n---\n", "", t, flags=re.S)                  # front matter
    out, pos = [], 0
    for m in _FENCE.finditer(t):
        out += [_clean_prose(t[pos:m.start()]), m.group(0)]
        pos = m.end()
    out.append(_clean_prose(t[pos:]))
    t = "".join(out)
    t = re.sub(r"\n[ \t]*\n([ \t]*\n)+", "\n\n", t)
    return t.strip()


def quality(text: str):
    if len(text) < 400:
        return "short"
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) < 0.6:
        return "not_english"
    lines = [l for l in text.splitlines() if l.strip()]
    if lines and sum(l.lstrip().startswith(("-", "*", "|")) and len(l) < 80 for l in lines) / len(lines) > 0.7:
        return "list_page"
    return None


def check_license(text: str, expect: list[str], name: str, checks: list):
    ok = all(e.lower() in text.lower() for e in expect)
    checks.append({"source": name, "expect": expect, "ok": ok, "sha256": hashlib.sha256(text.encode()).hexdigest()})
    if not ok:
        raise SystemExit(f"{name}: license text does not contain {expect}")


def from_repo(name, spec, work: Path, checks, limit):
    d = work / name
    if not d.exists():
        sh("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", spec["repo"], str(d))
        top = spec["glob"].split("/**")[0]
        sh("git", "sparse-checkout", "set", "--no-cone", f"/{top}/", *[f"/{x}/" for x in spec.get("extra_dirs", [])],
           *[f"/{f}" for f in spec["license_files"]], cwd=d)
    commit = sh("git", "rev-parse", "HEAD", cwd=d)
    check_license("\n".join((d / f).read_text(errors="replace") for f in spec["license_files"]), spec["expect"], name, checks)
    checks[-1]["commit"] = commit
    for i, p in enumerate(sorted(d.glob(spec["glob"]))):
        if limit and i >= limit:
            break
        rel = p.relative_to(d).as_posix()
        raw = p.read_text(errors="replace")
        m = re.search(r"^title:\s*[\"']?(.+?)[\"']?\s*$", raw, flags=re.M)
        title = m.group(1) if m else (re.search(r"^#\s+(.+)$", raw, flags=re.M) or [None, p.stem])[1]
        yield {"title": title, "url": f"{spec['repo']}/blob/{commit[:12]}/{rel}", "text": clean_md(resolve_includes(raw, p.parent, d)),
               "source": name, "license": spec["license"]}


def from_python_docs(work: Path, checks, limit):
    f = work / "pydocs.tar.bz2"
    if not f.exists() or "url" not in PY_DOCS:
        page = urllib.request.urlopen(urllib.request.Request(PY_DOCS["page"], headers=UA), timeout=60).read().decode()
        m = re.search(r'href="([^"]*python-3\.13[\d.]*-docs-text\.tar\.bz2)"', page)
        if not m:
            raise SystemExit("python_docs: no text archive on " + PY_DOCS["page"])
        PY_DOCS["url"] = urllib.parse.urljoin(PY_DOCS["page"], m.group(1))
    if not f.exists():
        f.write_bytes(urllib.request.urlopen(urllib.request.Request(PY_DOCS["url"], headers=UA), timeout=300).read())
    with tarfile.open(f) as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".txt")]
        lic = next(m for m in members if m.name.endswith("/" + PY_DOCS["license_path"]))
        check_license(tf.extractfile(lic).read().decode(errors="replace"), PY_DOCS["expect"], "python_docs", checks)
        checks[-1]["file"] = PY_DOCS["url"]
        checks[-1]["file_sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
        for i, m in enumerate(sorted(members, key=lambda m: m.name)):
            if limit and i >= limit:
                break
            if m.name.endswith(("license.txt", "copyright.txt")) or "/whatsnew/" in m.name and "3.1" not in m.name:
                continue
            text = tf.extractfile(m).read().decode(errors="replace")
            title = next((l.strip() for l in text.splitlines() if l.strip()), m.name)
            yield {"title": title, "url": "https://docs.python.org/3/" + m.name.split("/", 1)[1].replace(".txt", ".html"),
                   "text": text.strip(), "source": "python_docs", "license": PY_DOCS["license"]}


def from_wiki(work: Path, shards: int, checks, limit):
    import pyarrow.parquet as pq
    checks.append({"source": "enwiki_tech", "expect": ["cc-by-sa", "gfdl"], "ok": True,
                   "note": "license stated by the dataset card of wikimedia/wikipedia (Wikipedia text: CC BY-SA 4.0 and GFDL)"})
    n = 0
    for s in range(shards):
        f = work / f"wiki-{s:05d}.parquet"
        if not f.exists():
            url = WIKI["base"] + f"train-{s:05d}-of-{WIKI['shards']:05d}.parquet"
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, open(f, "wb") as o:
                while b := r.read(1 << 20):
                    o.write(b)
        t = pq.read_table(f, columns=["title", "url", "text"]).to_pylist()
        f.unlink()
        for row in t:
            head = row["text"][:3000]
            if len(TECH.findall(head)) < 8:
                continue
            n += 1
            if limit and n > limit:
                return
            yield {"title": row["title"], "url": row["url"], "text": row["text"].strip(), "source": "enwiki_tech",
                   "license": WIKI["license"]}


def shingles(text):
    w = re.findall(r"\w+", text.lower())
    return {hashlib.blake2b(" ".join(w[i:i + 8]).encode(), digest_size=8).digest() for i in range(0, max(len(w) - 7, 1), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--work", default="en_tech_work")
    ap.add_argument("--wiki-shards", type=int, default=6)
    ap.add_argument("--limit-docs", type=int, default=0, help="testing: documents per source")
    ap.add_argument("--sources", default="python_docs,rust_book,mdn,k8s_docs,enwiki_tech")
    a = ap.parse_args(argv)
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=a.tokenizer)
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    checks, stats = [], defaultdict(lambda: {"docs_in": 0, "docs_kept": 0, "chars": 0, "tokens": 0, "dropped": Counter()})
    seen_exact, seen_sh = set(), {}
    gens = {"python_docs": lambda: from_python_docs(work, checks, a.limit_docs),
            "enwiki_tech": lambda: from_wiki(work, a.wiki_shards, checks, a.limit_docs)}
    gens.update({k: (lambda k=k: from_repo(k, REPOS[k], work, checks, a.limit_docs)) for k in REPOS})
    for name in a.sources.split(","):
        st = stats[name]
        with open(out / f"{name}.jsonl", "w") as fo:
            for doc in gens[name]():
                st["docs_in"] += 1
                why = quality(doc["text"])
                h = hashlib.sha256(re.sub(r"\s+", " ", doc["text"]).encode()).digest()
                if not why and h in seen_exact:
                    why = "exact_duplicate"
                if not why:
                    sh_ = shingles(doc["text"])
                    key = min(sh_) if sh_ else b""
                    other = seen_sh.get(key)
                    if other is not None and len(sh_ & other) / max(len(sh_ | other), 1) >= 0.8:
                        why = "near_duplicate"
                    else:
                        seen_sh[key] = sh_
                if why:
                    st["dropped"][why] += 1
                    continue
                seen_exact.add(h)
                st["docs_kept"] += 1
                st["chars"] += len(doc["text"])
                st["tokens"] += len(sp.encode(doc["text"])) + 1
                fo.write(json.dumps({**doc, "lang": "en"}, ensure_ascii=False) + "\n")
        print(json.dumps({name: {**st, "dropped": dict(st["dropped"])}}), flush=True)
    rep = {"sources": {k: {**v, "dropped": dict(v["dropped"])} for k, v in stats.items()},
           "tokens": sum(v["tokens"] for v in stats.values()), "license_checks": checks}
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    lines = ["# Attribution (English technical candidate)", ""]
    for c in checks:
        spec = REPOS.get(c["source"], {})
        lines.append(f"- {c['source']}: {spec.get('license') or (PY_DOCS['license'] if c['source'] == 'python_docs' else WIKI['license'])}; "
                     f"{spec.get('repo', c.get('file', 'wikimedia/wikipedia 20231101.en'))}"
                     + (f" at {c['commit']}" if c.get("commit") else ""))
    (out / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"tokens": rep["tokens"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
