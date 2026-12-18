"""Pretraining corpus for the multilingual profile.

Sources: Korean Wikipedia (as in the pi profile), the project's own reviewed
text (facts and persona answers; NOT the SFT dialogues, which stay SFT-only),
and the cleaned web text fetched into data/external_pretrain/.

Every document is checked again here (quality, language, PII masking,
near-duplicates, overlap with evaluation prompts and with SFT answers), then
each language is limited to its share of the character budget. Documents are
never repeated to fill a share. Output: JSONL {"text", "lang", "source"} and a
stats JSON with available/kept documents and characters per language.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .corpus import BASE_DIR, iter_wiki_dump
from .dataprep import MinHashDedup, OverlapIndex, Tally, doc_reasons, mask_pii
from .evalsets import protected_answers, protected_texts
from .langs import LANGS, detect_lang, normalize


def local_reviewed_documents():
    """Facts and persona answers from the repository (no dialogue files)."""
    from build_dataset import curated_pairs, parse_pairs
    seen = set()
    for name in ("train.txt", "train_v10_extra.txt", "train_en.txt"):
        p = BASE_DIR / name
        if p.exists():
            for q, a in parse_pairs(p.read_text(encoding="utf-8")):
                if not a.startswith("계산하면") and a not in seen:
                    seen.add(a)
                    yield a
    for q, a in curated_pairs():
        if a not in seen:
            seen.add(a)
            yield a
    facts = json.loads((BASE_DIR / "game_facts_v13.json").read_text(encoding="utf-8"))
    for item in facts:
        for key in ("a_ko", "a_en"):
            if item[key] not in seen:
                seen.add(item[key])
                yield item[key]


def sft_answer_index(sft_dirs) -> OverlapIndex:
    idx = OverlapIndex(n=48, stride=8)
    for d in sft_dirs:
        for p in sorted(Path(d).glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    for m in json.loads(line).get("messages", []):
                        if m["role"] == "assistant" and len(m["content"]) >= 60:
                            idx.add(m["content"], whole_if_short=False)
    return idx


def build_ml_corpus(out_path, *, wiki=None, max_wiki_docs=None, pretrain_dirs=("data/external_pretrain",),
                    sft_dirs=("data/external", "data/external_ml", "data/ml"), budget=None, max_chars=0,
                    local_repeat=1, seed=0, budget_mode="cap"):
    """budget_mode "cap": a language keeps at most its share of all available text (a
    language with little text stays small). "exact": the corpus is sized so every
    language reaches its share; the largest corpus for which that holds (the scarcest
    language, relative to its share, decides the total)."""
    out_path = Path(out_path)
    tmp = out_path.with_suffix(".pool")
    tmp.mkdir(parents=True, exist_ok=True)
    eval_idx = OverlapIndex(stride=1)
    for t in protected_texts():
        eval_idx.add(t)
    for t in protected_answers():   # website reference answers stay out of pretraining text too
        eval_idx.add(t)
    sft_idx = sft_answer_index([BASE_DIR / d if not Path(d).is_absolute() else Path(d) for d in sft_dirs])
    dedup = MinHashDedup(seed=seed + 1, max_shingles=400)
    tally = defaultdict(Tally)
    avail_chars, avail_docs = Counter(), Counter()
    pools = {}

    def offer(text, lang, source, check=True):
        text = normalize(text)
        if not check and eval_idx.hits(text):   # reviewed local text: exempt from web filters, not from eval
            tally[source].drop(["overlaps_eval"])
            return
        if check:
            reasons = doc_reasons(text, lang)
            if not reasons and eval_idx.hits(text):
                reasons = ["overlaps_eval"]
            if not reasons and sft_idx.hits(text):
                reasons = ["overlaps_sft"]
            if not reasons:
                d = dedup.add(text)
                reasons = [d] if d else []
            if reasons:
                tally[source].drop(reasons)
                return
            text = mask_pii(text)
        tally[source].keep(lang)
        if lang not in pools:
            pools[lang] = (tmp / f"{lang}.jsonl").open("w", encoding="utf-8")
        pools[lang].write(json.dumps({"text": text, "lang": lang, "source": source}, ensure_ascii=False) + "\n")
        avail_chars[lang] += len(text)
        avail_docs[lang] += 1

    if wiki:
        for doc in iter_wiki_dump(wiki, max_docs=max_wiki_docs):
            offer(doc, "ko", "kowiki")
    for _ in range(max(1, local_repeat)):
        for doc in local_reviewed_documents():
            # Short reviewed answers are exempt from the web-text length filter.
            offer(doc, detect_lang(doc, "ko") or "ko", "hgaim-local", check=False)
    for d in pretrain_dirs:
        d = BASE_DIR / d if not Path(d).is_absolute() else Path(d)
        for p in sorted(d.glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("lang") in LANGS:
                        offer(r["text"], r["lang"], f"web:{p.stem}")
    for f in pools.values():
        f.close()

    # Budget: language l keeps at most share_l * total characters; nothing is repeated.
    budget = budget or {}
    if budget:  # shares of the languages that actually have text
        present = sum(budget.get(l, 0.0) for l in avail_chars) or 1.0
        budget = {l: budget.get(l, 0.0) / present for l in avail_chars}
    total = max_chars or sum(avail_chars.values())
    limited_by = None
    if budget and budget_mode == "exact":
        fits = {l: avail_chars[l] / budget[l] for l in budget if budget[l] > 0 and avail_chars[l]}
        limited_by = min(fits, key=fits.get)
        total = min(total, int(fits[limited_by]))
    rng = random.Random(seed)
    kept_chars, kept_docs, kept_by_source = Counter(), Counter(), Counter()
    order = []
    for lang in sorted(pools):
        cap = int(budget.get(lang, 1.0) * total) if budget else total
        docs = [json.loads(l) for l in (tmp / f"{lang}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        # Local reviewed text first (small, persona/facts), then a seeded shuffle of the rest.
        docs.sort(key=lambda r: (r["source"] != "hgaim-local",
                                 hashlib.md5((str(seed) + r["text"][:200]).encode()).hexdigest()))
        for r in docs:
            if kept_chars[lang] + len(r["text"]) > cap and kept_chars[lang] > 0:
                continue
            kept_chars[lang] += len(r["text"])
            kept_docs[lang] += 1
            kept_by_source[r["source"]] += 1
            order.append(r)
    rng.shuffle(order)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in order:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for p in tmp.glob("*.jsonl"):
        p.unlink()
    tmp.rmdir()
    total_kept = sum(kept_chars.values()) or 1
    stats = {"path": str(out_path), "documents": len(order), "characters": sum(kept_chars.values()),
             "budget_mode": budget_mode, "limited_by": limited_by,
             "by_lang": {l: {"available_docs": avail_docs[l], "available_chars": avail_chars[l],
                             "kept_docs": kept_docs[l], "kept_chars": kept_chars[l],
                             "share": round(kept_chars[l] / total_kept, 4),
                             "target_share": budget.get(l)} for l in sorted(avail_chars)},
             "kept_by_source": dict(kept_by_source),
             "filter_by_source": {k: v.as_dict() for k, v in tally.items()}}
    Path(str(out_path) + ".stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    return stats


def read_corpus_records(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                yield r["text"], r.get("lang")


def balanced_sentences(path, max_sentences: int, alpha: float = 0.5, min_share: float = 0.05):
    """Sentences for tokenizer training with language shares flattened
    (share ~ chars^alpha, at least `min_share`), so Korean Wikipedia does not
    decide the whole vocabulary."""
    chars = Counter()
    for text, lang in read_corpus_records(path):
        chars[lang or "?"] += len(text)
    w = {l: c ** alpha for l, c in chars.items()}
    s = sum(w.values()) or 1
    share = {l: max(min_share, v / s) for l, v in w.items()}
    s = sum(share.values())
    quota = {l: int(max_sentences * v / s) for l, v in share.items()}
    used = Counter()
    for text, lang in read_corpus_records(path):
        l = lang or "?"
        for line in text.splitlines():
            line = line.strip()
            if line and used[l] < quota[l]:
                used[l] += 1
                yield line
    balanced_sentences.last = {"chars": dict(chars), "quota": quota, "used": dict(used)}
