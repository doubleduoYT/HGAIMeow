"""Open sources outside the Hugging Face `datasets` loader, plus GSM8K / ARC converters.

Used by scripts/fetch_open_datasets.py (entries with "source": "url" in
data/sources/registry.json). Every source here was checked for access and
license first (scripts/probe_candidates.py -> reports/v11/sources/):

  tatoeba     Tatoeba sentence pairs (CC BY 2.0 FR)          -> SFT, translation
  kaikki      Wiktionary entries via kaikki.org (CC BY-SA)  -> SFT, word meanings
  gutenberg   Project Gutenberg public-domain books          -> pretraining text
  pydocs      CPython tutorial text (PSF License v2)         -> pretraining text
  flores      FLORES-200 devtest (CC BY-SA 4.0)              -> EVALUATION ONLY

FLORES-200 is never written to a training directory: it goes to
data/eval_ml/flores200_devtest.jsonl, is added to the protected texts (any
training row overlapping it is dropped) and is read only by eval-ml.
"""
from __future__ import annotations

import bz2
import csv
import io
import json
import re
import sys
import tarfile
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
from hgai11.translate import LANG_NAME, TRANSLATE_TEMPLATES, translate_request  # noqa: E402,F401
CACHE = BASE / "data" / "cache"
FLORES_OUT = BASE / "data" / "eval_ml" / "flores200_devtest.jsonl"
UA = "hgaim-data-fetch/1.0 (open-data research; small, rate-limited)"

TATOEBA_CODES = {"kor": "ko", "eng": "en", "jpn": "ja", "cmn": "zh", "rus": "ru", "spa": "es", "por": "pt"}
FLORES_CODES = {"kor_Hang": "ko", "eng_Latn": "en", "jpn_Jpan": "ja", "zho_Hans": "zh-Hans", "zho_Hant": "zh-Hant",
                "rus_Cyrl": "ru", "spa_Latn": "es", "por_Latn": "pt"}


# ---------------------------------------------------------------- HTTP

def http_open(url, headers=None, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310  fixed https URLs from the registry


def download(url, name=None, retries=3) -> Path:
    """Download once into data/cache (not committed)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / (name or url.rstrip("/").split("/")[-1])
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with http_open(url, timeout=300) as r, tmp.open("wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            tmp.replace(dest)
            return dest
        except Exception:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return dest


def head_ok(url) -> dict:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
            return {"status": r.status, "bytes": int(r.headers.get("Content-Length") or 0)}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}


# ---------------------------------------------------------------- GSM8K / ARC (Hugging Face rows)

_CALC = re.compile(r"<<[^<>]*>>")


def conv_gsm8k(ds, entry):
    """Grade-school word problems with worked solutions (MIT). The calculator
    annotations (<<48/2=24>>) are removed and the final '#### 72' becomes a sentence."""
    for r in ds:
        sol = _CALC.sub("", r["answer"]).strip()
        m = re.search(r"\n?####\s*(.+)$", sol)
        if not m:
            continue
        steps = sol[:m.start()].strip()
        final = m.group(1).strip()
        if len(steps) > 900:
            continue
        yield {"messages": [{"role": "user", "content": r["question"].strip()},
                            {"role": "assistant", "content": f"{steps}\nThe answer is {final}."}],
               "context": None, "lang_hint": "en", "task": "math"}


def conv_arc(ds, entry):
    """Grade-school science multiple choice (CC BY-SA 4.0)."""
    for r in ds:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if r["answerKey"] not in labels or len(labels) < 3:
            continue
        opts = "\n".join(f"{lab}. {t}" for lab, t in zip(labels, texts))
        ans = texts[labels.index(r["answerKey"])]
        yield {"messages": [{"role": "user", "content": f"{r['question'].strip()}\n{opts}"},
                            {"role": "assistant", "content": f"The answer is {r['answerKey']}: {ans}."}],
               "context": None, "lang_hint": "en", "task": "science"}




# ---------------------------------------------------------------- Tatoeba

def _tatoeba_sentences(code, url_tpl):
    path = download(url_tpl.format(c=code), f"tatoeba_{code}_sentences.tsv.bz2")
    out = {}
    with bz2.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                out[int(parts[0])] = parts[2].strip()
    return out


def fetch_tatoeba(entry, filters, rng, scale, resolve_lang, scaled):
    """Human-written sentence pairs. Request language = source language (the
    asker knows the source) or English; the reply is the target sentence."""
    from hgai11.dataprep import Tally
    sents, lang_of = {}, {}
    for code, lang in TATOEBA_CODES.items():
        s = _tatoeba_sentences(code, entry["sentences_url"])
        for k, v in s.items():
            sents[k] = v
            lang_of[k] = lang
    links = download(entry["links_url"], "tatoeba_links.tar.bz2")
    pairs = defaultdict(list)
    with tarfile.open(links, "r:bz2") as tf:
        for m in tf:
            if not m.isfile():
                continue
            f = tf.extractfile(m)
            for line in io.TextIOWrapper(f, encoding="utf-8"):
                a, _, b = line.strip().partition("\t")
                if not b:
                    continue
                a, b = int(a), int(b)
                if a in lang_of and b in lang_of and a < b and lang_of[a] != lang_of[b]:
                    pairs[(lang_of[a], lang_of[b])].append((a, b))
    per_pair = scaled(entry["max_per_pair"], scale)
    cap = scaled(entry["max_examples"], scale)
    tally, kept, extra = Tally(), [], {"pairs_available": {f"{x}-{y}": len(v) for (x, y), v in pairs.items()}}
    got = Counter()
    order = list(pairs)
    rng.shuffle(order)
    for key in order:
        cand = pairs[key]
        rng.shuffle(cand)
        for a, b in cand:
            if len(kept) >= cap or got[key] >= per_pair:
                break
            if rng.random() < 0.5:
                a, b = b, a
            sa, sb = sents[a], sents[b]
            la = resolve_lang(lang_of[a], sa) if lang_of[a] == "zh" else lang_of[a]
            lb = resolve_lang(lang_of[b], sb) if lang_of[b] == "zh" else lang_of[b]
            if not (3 <= len(sa) <= 200 and 2 <= len(sb) <= 200):
                tally.drop(["length"])
                continue
            req = la if rng.random() < 0.7 else "en"
            if req == lb:
                req = la
            r = {"messages": [{"role": "user", "content": translate_request(sa, req, lb, rng)},
                              {"role": "assistant", "content": sb}],
                 "context": None, "lang": req, "reply_lang": lb, "task": "translation",
                 "pair": f"{la}>{lb}", "tatoeba_ids": [a, b]}
            reasons = filters.sft(r)
            if reasons:
                tally.drop(reasons)
                continue
            filters.note_sft(r)
            tally.keep(req)
            got[key] += 1
            kept.append(r)
    extra["kept_by_pair"] = {f"{x}-{y}": n for (x, y), n in got.items()}
    if not kept:
        raise LookupError("no Tatoeba pairs kept: " + json.dumps(tally.as_dict()["dropped"]))
    return kept, tally, extra


# ---------------------------------------------------------------- Wiktionary (kaikki.org)

KAIKKI_LANGS = {"Korean": "ko", "Japanese": "ja", "Chinese": "zh", "Russian": "ru", "Spanish": "es", "Portuguese": "pt"}
WORD_Q = {
    "ko": ["'{w}'는 영어로 뭐야?", "'{w}'가 무슨 뜻이야?"],
    "ja": ["「{w}」は英語で何ですか？", "「{w}」ってどういう意味？"],
    "zh-Hans": ["“{w}”是什么意思？", "“{w}”用英语怎么说？"],
    "zh-Hant": ["「{w}」是什麼意思？", "「{w}」用英文怎麼說？"],
    "ru": ["Что значит слово «{w}»?", "Как будет «{w}» по-английски?"],
    "es": ["¿Qué significa «{w}»?", "¿Cómo se dice «{w}» en inglés?"],
    "pt": ["O que significa «{w}»?", "Como se diz «{w}» em inglês?"],
}
WORD_A = {
    "ko": "'{w}'는 영어로 \"{g}\"라는 뜻이야.",
    "ja": "「{w}」は英語で \"{g}\" という意味です。",
    "zh-Hans": "“{w}”的意思是英语的 \"{g}\"。",
    "zh-Hant": "「{w}」的意思是英文的 \"{g}\"。",
    "ru": "«{w}» по-английски значит \"{g}\".",
    "es": "«{w}» significa \"{g}\" en inglés.",
    "pt": "«{w}» significa \"{g}\" em inglês.",
}
POS = {"noun", "verb", "adj", "adv", "name", "intj", "pron", "num"}
POS_EN = {"noun": "noun", "verb": "verb", "adj": "adjective", "adv": "adverb", "name": "name", "intj": "interjection",
          "pron": "pronoun", "num": "number"}


def _first_gloss(entry):
    for s in entry.get("senses") or []:
        tags = set(s.get("tags") or [])
        if tags & {"form-of", "alt-of", "abbreviation", "obsolete", "archaic", "vulgar", "derogatory", "slang"}:
            continue
        for g in s.get("glosses") or []:
            g = re.sub(r"\([^()]*\)", "", g).strip(" ;,.")
            if 1 <= len(g) <= 60 and not re.search(r"[<>{}\[\]|]|form of|alternative|romanization|abbreviation", g, re.I):
                return g
    return None


def _kaikki_sample(url, rng, want, chunks=60, chunk_bytes=96_000):
    """Random parts of a large JSONL file by HTTP range requests (the files are
    sorted alphabetically, so reading only the start would be biased)."""
    with http_open(url, headers={"Range": "bytes=0-0"}) as r:
        rng_ok = r.status == 206
        size = int((r.headers.get("Content-Range") or "/0").split("/")[-1] or 0)
    rows = []
    if rng_ok and size:
        for _ in range(chunks):
            start = rng.randrange(0, max(1, size - chunk_bytes))
            with http_open(url, headers={"Range": f"bytes={start}-{start + chunk_bytes}"}) as r:
                lines = r.read().decode("utf-8", errors="replace").split("\n")[1:-1]
            rows += lines
            if len(rows) > want * 20:
                break
            time.sleep(0.2)
    else:  # no ranges: read the start of the file only
        with http_open(url) as r:
            for i, line in enumerate(io.TextIOWrapper(r, encoding="utf-8")):
                rows.append(line)
                if i > want * 20:
                    break
    return rows, rng_ok


def fetch_kaikki(entry, filters, rng, scale, resolve_lang, scaled):
    from hgai11.dataprep import Tally
    per_lang = scaled(entry["max_per_lang"], scale)
    tally, kept, extra = Tally(), [], {"range_requests": {}}
    for name, lang in KAIKKI_LANGS.items():
        url = entry["url_template"].format(L=name)
        try:
            lines, ranged = _kaikki_sample(url, rng, per_lang)
        except Exception as exc:  # noqa: BLE001
            extra["range_requests"][name] = f"error: {type(exc).__name__}: {str(exc)[:120]}"
            continue
        extra["range_requests"][name] = ranged
        seen, n = set(), 0
        rng.shuffle(lines)
        for line in lines:
            if n >= per_lang:
                break
            try:
                e = json.loads(line)
            except ValueError:
                continue
            w = (e.get("word") or "").strip()
            if e.get("pos") not in POS or not w or len(w) > 12 or w in seen or " " in w and lang in ("ja", "zh"):
                continue
            g = _first_gloss(e)
            if not g:
                continue
            seen.add(w)
            wl = resolve_lang("zh", w) if lang == "zh" else lang
            if rng.random() < 0.7:  # asked in the word's language
                q = rng.choice(WORD_Q[wl]).format(w=w)
                a = WORD_A[wl].format(w=w, g=g)
                rl = wl
            else:  # asked in English
                q = f"What does the {name} word \"{w}\" mean?"
                a = f"\"{w}\" is a {name} {POS_EN[e['pos']]} meaning \"{g}\"."
                rl = "en"
            r = {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                 "context": None, "lang": rl, "task": "lexicon", "word_lang": wl}
            reasons = filters.sft(r)
            if reasons:
                tally.drop(reasons)
                continue
            filters.note_sft(r)
            tally.keep(rl)
            kept.append(r)
            n += 1
    if not kept:
        raise LookupError("no Wiktionary entries kept: " + json.dumps(extra["range_requests"]))
    return kept, tally, extra


# ---------------------------------------------------------------- Project Gutenberg

_START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n", re.I)
_END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK", re.I)
_YEARS = re.compile(r"(\d{3,4})\??\s*-\s*(\d{3,4})\??")


def author_death_years(authors: str):
    """'Austen, Jane, 1775-1817; Doe, John, 1800-1880' -> [1817, 1880]; None if any
    author has no recorded death year (not provably public domain)."""
    out = []
    for a in [x for x in (authors or "").split(";") if x.strip()]:
        m = _YEARS.search(a)
        if not m:
            if re.search(r"BCE|\bB\.C\.|-\d{3}\b|\d{1,3}\s*BCE", a):
                out.append(0)
                continue
            return None
        out.append(int(m.group(2)))
    return out or None


def gutenberg_candidates(catalog_csv, langs, max_death_year, rng):
    by_lang = defaultdict(list)
    with open(catalog_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("Type") != "Text":
                continue
            lang = (row.get("Language") or "").strip()
            if lang not in langs:
                continue
            years = author_death_years(row.get("Authors") or "")
            if not years or max(years) > max_death_year:
                continue
            by_lang[langs[lang]].append({"id": int(row["Text#"]), "title": row.get("Title", "")[:120],
                                         "authors": row.get("Authors", "")[:160], "death": max(years)})
    for v in by_lang.values():
        rng.shuffle(v)
    return by_lang


def strip_gutenberg(text: str) -> str | None:
    m, e = _START.search(text), _END.search(text)
    if not m or not e or e.start() <= m.end():
        return None
    body = text[m.end():e.start()]
    return body.replace("\r\n", "\n").strip()


def chunks_of(text, size=2500, rng=None, limit=20, keep_lines=False):
    """Paragraph-aligned chunks. Prose (books) is re-flowed; keep_lines keeps
    line breaks and indentation (code in the Python tutorial)."""
    paras = [(p.strip("\n") if keep_lines else p.strip().replace("\n", " "))
             for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, cur = [], ""
    for p in paras:
        if len(cur) + len(p) > size and cur:
            out.append(cur)
            cur = ""
        cur = (cur + "\n\n" + p) if cur else p
    if cur:
        out.append(cur)
    out = out[2:-2] if len(out) > 8 else out  # front/back matter: contents, notes, colophons
    if rng is not None and len(out) > limit:
        out = rng.sample(out, limit)
    return out[:limit]


def fetch_gutenberg(entry, filters, rng, scale, resolve_lang, scaled):
    from hgai11.dataprep import Tally, mask_pii
    cat = download(entry["catalog_url"], "pg_catalog.csv")
    cands = gutenberg_candidates(cat, entry["languages"], entry["max_author_death_year"], rng)
    tally, kept, extra = Tally(), [], {"candidates": {k: len(v) for k, v in cands.items()}, "books": []}
    for lang, want in entry["books_per_lang"].items():
        want = scaled(want, scale)
        got = 0
        for b in cands.get(lang, [])[: want * 3]:
            if got >= want:
                break
            try:
                with http_open(entry["book_url"].format(n=b["id"])) as r:
                    raw = r.read().decode("utf-8", errors="replace")
            except Exception as exc:  # noqa: BLE001
                tally.drop(["download_error"])
                extra.setdefault("errors", []).append(f"{b['id']}: {type(exc).__name__}")
                continue
            finally:
                time.sleep(1.0)  # be polite to gutenberg.org
            body = strip_gutenberg(raw)
            if not body:
                tally.drop(["no_gutenberg_markers"])
                continue
            n = 0
            for ch in chunks_of(body, rng=rng, limit=entry.get("chunks_per_book", 20)):
                reasons = filters.doc(ch, lang)
                if reasons:
                    tally.drop(reasons)
                    continue
                kept.append({"text": mask_pii(ch), "lang": lang, "gutenberg_id": b["id"], "title": b["title"],
                             "authors": b["authors"]})
                tally.keep(lang)
                n += 1
            if n:
                got += 1
                extra["books"].append({"id": b["id"], "lang": lang, "title": b["title"], "authors": b["authors"],
                                       "author_died": b["death"], "chunks": n})
    if not kept:
        raise LookupError("no Gutenberg text kept: " + json.dumps(tally.as_dict()["dropped"]))
    return kept, tally, extra


# ---------------------------------------------------------------- Python tutorial (CPython docs)

def rst_to_text(rst: str) -> str:
    t = re.sub(r"^\.\. [^\n]*(\n[ \t]+[^\n]*)*", "", rst, flags=re.M)        # directives and their options
    t = re.sub(r":[a-z:]+:`~?([^`<]+?)(?:\s*<[^>]+>)?`", r"\1", t)          # :role:`text <target>`
    t = re.sub(r"``([^`]+)``", r"\1", t)
    t = re.sub(r"\s*\[#[^\]]*\]_", "", t)                                     # footnote marks
    t = re.sub(r"`([^`<]+?)\s*<[^>]+>`_+", r"\1", t)
    t = re.sub(r"^[=\-~^\"'*#+]{3,}\s*$", "", t, flags=re.M)               # heading underlines
    t = re.sub(r"\s+::\s*$", "", t, flags=re.M)                              # "text. ::" -> "text."
    t = re.sub(r"::\s*$", ":", t, flags=re.M)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def fetch_pydocs(entry, filters, rng, scale, resolve_lang, scaled):
    from hgai11.dataprep import Tally
    tally, kept, extra = Tally(), [], {"files": {}}
    for name in entry["files"]:
        url = entry["url_template"].format(f=name)
        try:
            with http_open(url) as r:
                text = rst_to_text(r.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            extra["files"][name] = f"error: {type(exc).__name__}"
            continue
        n = 0
        for ch in chunks_of(text, size=2500, limit=40, keep_lines=True):
            reasons = filters.doc(ch, "en")
            if reasons:
                tally.drop(reasons)
                continue
            kept.append({"text": ch, "lang": "en", "doc": f"tutorial/{name}"})
            tally.keep("en")
            n += 1
        extra["files"][name] = n
    if not kept:
        raise LookupError("no tutorial text kept: " + json.dumps(extra["files"]))
    return kept, tally, extra


# ---------------------------------------------------------------- FLORES-200 (evaluation only)

def fetch_flores(entry, out=FLORES_OUT) -> dict:
    """devtest sentences of the 8 languages, aligned by line, for eval-ml only."""
    path = download(entry["url"], "flores200_dataset.tar.gz")
    cols = {}
    with tarfile.open(path, "r:gz") as tf:
        for m in tf:
            name = m.name.rsplit("/", 1)[-1]
            if "/devtest/" in m.name and name.endswith(".devtest"):
                code = name[:-len(".devtest")]
                if code in FLORES_CODES:
                    cols[FLORES_CODES[code]] = tf.extractfile(m).read().decode("utf-8").splitlines()
    missing = sorted(set(FLORES_CODES.values()) - set(cols))
    if missing:
        raise LookupError(f"FLORES-200 devtest files missing for {missing}")
    n = len(next(iter(cols.values())))
    if not n or any(len(v) != n or not all(s.strip() for s in v) for v in cols.values()):
        raise ValueError("empty or misaligned FLORES-200 devtest data")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({"id": i, **{k: cols[k][i].strip() for k in cols}}, ensure_ascii=False) + "\n")
    return {"sentences": n, "languages": sorted(cols), "file": str(out.relative_to(BASE))}


def flores_texts(path=FLORES_OUT) -> list[str]:
    from hgai11.evalsets import flores_texts as _ft
    return _ft(path)
