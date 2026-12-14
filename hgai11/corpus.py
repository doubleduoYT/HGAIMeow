"""Pretraining corpus: Korean Wikipedia dump streaming parser + local text sources.

Licensing: Wikipedia text is CC BY-SA 4.0. Models trained on it can be shared;
keep attribution in MODEL_CARD. Non-commercial corpora (e.g. NamuWiki CC BY-NC-SA)
are intentionally not wired in by default.
"""
from __future__ import annotations

import bz2
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable, Iterator
from xml.etree import ElementTree as ET

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
KOWIKI_URL = "https://dumps.wikimedia.org/kowiki/latest/kowiki-latest-pages-articles.xml.bz2"

_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_TABLE = re.compile(r"\{\|.*?\|\}", re.S)
_REF = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.S | re.I)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_TAG = re.compile(r"<[^>]+>")
_FILE_LINK = re.compile(r"\[\[(?:파일|File|그림|Image|분류|Category):[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", re.I)
_LINK = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
_EXT_LINK = re.compile(r"\[https?://\S+\s*([^\]]*)\]")
_HEADING = re.compile(r"^=+\s*(.*?)\s*=+$")
_HANGUL = re.compile(r"[가-힣]")


def clean_wikitext(text: str) -> str:
    text = _COMMENT.sub("", text)
    text = _REF.sub("", text)
    for _ in range(6):  # nested templates
        new = _TEMPLATE.sub("", text)
        if new == text:
            break
        text = new
    text = _TABLE.sub("", text)
    text = _FILE_LINK.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _EXT_LINK.sub(r"\1", text)
    text = _TAG.sub("", text)
    text = text.replace("'''", "").replace("''", "").replace("&nbsp;", " ")
    paragraphs = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("*", "#", ":", ";", "|", "!", "{", "}", "[[", "__")):
            continue
        h = _HEADING.match(line)
        if h:
            if h.group(1) in {"각주", "같이 보기", "외부 링크", "참고 문헌", "관련 항목"}:
                break
            continue
        if len(line) < 40 or len(_HANGUL.findall(line)) < len(line) * 0.3:
            continue
        paragraphs.append(re.sub(r"\s+", " ", line))
    return "\n".join(paragraphs)


def iter_wiki_dump(path: str | Path, max_docs: int | None = None, min_chars: int = 200) -> Iterator[str]:
    """Stream articles from a MediaWiki pages-articles .xml(.bz2) dump."""
    path = Path(path)
    fh = bz2.open(path, "rb") if path.suffix == ".bz2" else open(path, "rb")
    n = 0
    with fh:
        ns_val = title = text = None
        for event, el in ET.iterparse(fh, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "ns":
                ns_val = el.text
            elif tag == "title":
                title = el.text
            elif tag == "text":
                text = el.text or ""
            elif tag == "page":
                if ns_val == "0" and text and not text.lstrip().lower().startswith(("#redirect", "#넘겨주기")):
                    body = clean_wikitext(text)
                    if len(body) >= min_chars:
                        yield f"{title}\n{body}" if title else body
                        n += 1
                        if max_docs and n >= max_docs:
                            return
                ns_val = title = text = None
                el.clear()


def _strip_nyang(text: str) -> str:
    """Plain declarative form used for reference-style corpus lines."""
    text = re.sub(r"다냥", "다", text)
    text = re.sub(r"냥(?=[\s.!?,]|$)", "", text)
    return re.sub(r"\s+", " ", text).strip(" :3")


def local_documents() -> Iterator[str]:
    """Reviewed text shipped in this repository (facts, persona answers, dialogues)."""
    from build_dataset import curated_pairs, parse_pairs

    seen = set()

    def emit(text):
        text = text.strip()
        if text and text not in seen:
            seen.add(text)
            return True
        return False

    for name in ("train.txt", "train_v10_extra.txt", "train_en.txt"):
        p = BASE_DIR / name
        if p.exists():
            for q, a in parse_pairs(p.read_text(encoding="utf-8")):
                if a.startswith("계산하면"):
                    continue
                if emit(a):
                    yield a
    for q, a in curated_pairs():
        if emit(a):
            yield a
            plain = _strip_nyang(a)
            if emit(plain):
                yield plain
    facts = json.loads((BASE_DIR / "game_facts_v13.json").read_text(encoding="utf-8"))
    for item in facts:
        for key in ("a_ko", "a_en"):
            if emit(item[key]):
                yield item[key]
    for p in sorted((BASE_DIR / "data" / "dialogues").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                text = "\n".join(m["content"] for m in rec["messages"])
                if emit(text):
                    yield text


def text_files(directory: str | Path) -> Iterator[str]:
    """User-provided plain-text corpus (one document per blank-line block)."""
    for p in sorted(Path(directory).rglob("*.txt")):
        block = []
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                block.append(line.strip())
            elif block:
                yield "\n".join(block)
                block = []
        if block:
            yield "\n".join(block)


def dedupe(docs: Iterable[str]) -> Iterator[str]:
    seen = set()
    for d in docs:
        h = hashlib.blake2b(d.encode("utf-8"), digest_size=12).digest()
        if h not in seen:
            seen.add(h)
            yield d


def write_corpus(docs: Iterable[str], out_path: str | Path) -> dict:
    """Write documents as JSONL. Deduplicate sources with dedupe() before calling."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = chars = 0
    with out_path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
            n += 1
            chars += len(d)
    return {"documents": n, "characters": chars, "path": str(out_path)}


def read_corpus(path: str | Path) -> Iterator[str]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)["text"]


def pack_tokens(tok, docs: Iterable, out_prefix: str | Path, val_every: int = 200) -> dict:
    """Tokenize documents into uint16 train/val .bin files separated by EOS.

    About 1/`val_every` of documents go to validation, chosen by content hash,
    so repeated copies of a document always land in the same split.

    `docs` yields strings, or (text, lang) pairs (multilingual profile). With
    languages, a parallel uint8 `.train.lang.bin` holds the language of every
    token (index in langs.LANGS, 255 = unknown) so training can count the real
    tokens it sees per language, and each language also gets its own
    `.val.<lang>.bin` for per-language perplexity.
    """
    from .langs import LANGS
    assert tok.vocab_size < 65535
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "val": 0}
    by_lang = {"train": {}, "val": {}}
    files = {k: open(f"{out_prefix}.{k}.bin", "wb") for k in counts}
    lang_file = None
    lang_val = {}
    val_texts, heldout = {}, None
    try:
        for d in docs:
            text, lang = (d, None) if isinstance(d, str) else d
            h = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)
            split = "val" if val_every and h % val_every == 0 else "train"
            ids = np.asarray(tok.encode(text) + [tok.eos], dtype=np.uint16)
            files[split].write(ids.tobytes())
            counts[split] += len(ids)
            if lang is not None or lang_file is not None:
                if lang_file is None:
                    lang_file = open(f"{out_prefix}.train.lang.bin", "wb")
                    lang_file.write(bytes([255]) * counts["train"] if split == "val" else
                                    bytes([255]) * (counts["train"] - len(ids)))
                code = LANGS.index(lang) if lang in LANGS else 255
                key = lang or "?"
                by_lang[split][key] = by_lang[split].get(key, 0) + len(ids)
                if split == "train":
                    lang_file.write(bytes([code]) * len(ids))
                elif lang in LANGS:
                    if lang not in lang_val:
                        lang_val[lang] = open(f"{out_prefix}.val.{lang}.bin", "wb")
                    lang_val[lang].write(ids.tobytes())
                    if val_texts.get(lang, 0) < 200:  # held-out text for eval-ml (bits per character)
                        if heldout is None:
                            heldout = open(f"{out_prefix}.val.texts.jsonl", "w", encoding="utf-8")
                        heldout.write(json.dumps({"text": text[:3000], "lang": lang}, ensure_ascii=False) + "\n")
                        val_texts[lang] = val_texts.get(lang, 0) + 1
    finally:
        for f in list(files.values()) + list(lang_val.values()) + [x for x in (lang_file, heldout) if x]:
            f.close()
    meta = {"train_tokens": counts["train"], "val_tokens": counts["val"], "vocab_size": tok.vocab_size,
            "tokenizer_sha256": hashlib.sha256(tok.proto).hexdigest()}
    if lang_file is not None:
        meta["tokens_by_lang"] = by_lang
        meta["lang_codes"] = list(LANGS)
    Path(f"{out_prefix}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
