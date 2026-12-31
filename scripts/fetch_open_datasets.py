#!/usr/bin/env python3
"""Download and clean the open datasets listed in data/sources/registry.json.

Runs where Hugging Face is reachable (Colab, GitHub Actions), never on the Pi.

For each dataset of the chosen profile:
  1. probe the Hub: license, gated flag, configs, dataset card keywords
  2. skip it unless the license matches expected_license (and, for optional
     gated sets such as Korean Dolly, unless HF_TOKEN is set)
  3. convert to chat records (SFT) or documents (pretraining)
  4. filter: PII, quality, cut-off text, wrong language, exact/near duplicates
     (MinHash, across all datasets), overlap with evaluation prompts, and for
     pretraining text also overlap with SFT text
  5. sample per language and write
       SFT       data/external/<name>.jsonl      (datasets of the pi profile)
                 data/external_ml/<name>.jsonl   (datasets only in pi-ml)
       pretrain  data/external_pretrain/<name>.jsonl
     plus MANIFEST.json in each directory (kept/dropped counts per reason and
     language, license, original source, commercial-use note).

    pip install datasets huggingface_hub
    python scripts/fetch_open_datasets.py                       # pi profile (as before)
    python scripts/fetch_open_datasets.py --profile pi-ml       # multilingual experiment
    python scripts/fetch_open_datasets.py --profile pi-ml --probe   # access/license report only
    python scripts/fetch_open_datasets.py --profile pi-ml --scale 0.02  # small CI run

No HF_TOKEN is needed: the only gated dataset (dolly_ko) is optional and skipped.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from hgai11.dataprep import (MinHashDedup, OverlapIndex, Tally, doc_reasons, mask_pii,  # noqa: E402
                             sft_reasons, truncation_reasons)
from hgai11.evalsets import protected_texts  # noqa: E402
from hgai11.langs import chinese_variant, detect_lang, normalize, zh_marked  # noqa: E402

sys.path.insert(0, str(BASE / "scripts"))

CARD_FLAGS = ["deepl", "gpt-4", "gpt-3.5", "chatgpt", "openai", "sharegpt", "non-commercial", "noncommercial",
              "research purposes only", "research only", "cc-by-nc"]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def hf_token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def load_registry(path=None):
    return json.loads(Path(path or BASE / "data/sources/registry.json").read_text(encoding="utf-8"))


def entries_for(reg, profile, only=None):
    return [e for e in reg["datasets"] if profile in e.get("profiles", ["pi"]) and (not only or e["name"] in only)]


def sft_dir(entry) -> Path:
    return BASE / ("data/external" if "pi" in entry.get("profiles", ["pi"]) else "data/external_ml")


def out_dir(entry) -> Path:
    if entry.get("use") == "eval":
        return BASE / "data/eval_ml"
    return BASE / "data/external_pretrain" if entry.get("use") == "pretrain" else sft_dir(entry)


# ---------------------------------------------------------------- Hub probe

def probe_url(entry) -> dict:
    """Sources outside the Hub: reachable URLs; the license is the one the source
    publishes (registry "license", "license_url"), checked by hand and recorded."""
    from extra_sources import head_ok
    rec = {"urls": {u: head_ok(u) for u in entry.get("probe_urls", [])}}
    bad = {u: r for u, r in rec["urls"].items() if r.get("status") not in (200, 206)}
    rec.update(accessible=not bad, hub_license=entry.get("license"), license_url=entry.get("license_url"))
    if bad:
        rec["error"] = "unreachable: " + json.dumps(bad)[:300]
    return rec


def probe(entry) -> dict:
    """What the Hub says about a dataset, without downloading it."""
    if entry.get("source") == "url":
        return probe_url(entry)
    from huggingface_hub import HfApi
    rec = {"hf_id": entry["hf_id"]}
    try:
        info = HfApi().dataset_info(entry["hf_id"])
    except Exception as exc:  # noqa: BLE001
        rec.update(accessible=False, error=f"{type(exc).__name__}: {str(exc)[:200]}")
        return rec
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None) or {}
    lic = card.get("license") if isinstance(card, dict) else getattr(card, "license", None)
    if isinstance(lic, list):
        lic = lic[0] if lic else None
    rec.update(accessible=True, hub_license=(lic or "").lower() or None, gated=getattr(info, "gated", None) or False,
               last_modified=str(getattr(info, "last_modified", "") or ""))
    try:  # card text: look for words that change what the data may be used for
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(entry["hf_id"], "README.md", repo_type="dataset")
        text = Path(p).read_text(encoding="utf-8", errors="replace").lower()
        rec["card_mentions"] = sorted({w for w in CARD_FLAGS if w in text})
    except Exception as exc:  # noqa: BLE001
        rec["card_mentions_error"] = type(exc).__name__
    if entry.get("configs"):
        try:
            from datasets import get_dataset_config_names
            names = set(get_dataset_config_names(entry["hf_id"]))
            rec["configs_present"] = sorted(c for c in entry["configs"] if c in names)
            rec["configs_missing"] = sorted(c for c in entry["configs"] if c not in names)
        except Exception as exc:  # noqa: BLE001
            rec["configs_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return rec


def usable(entry, pr) -> str | None:
    """None if the dataset may be used, else the reason it is skipped."""
    if entry.get("requires_hf_token") and not hf_token():
        return "optional dataset skipped: HF_TOKEN is not set (it is gated on the Hub)"
    if not pr.get("accessible"):
        err = pr.get("error", "")
        if entry.get("source") == "url":
            return "not accessible: " + err
        if "gated" in err.lower() or "401" in err or "403" in err:
            return "gated on the Hub: accept the terms with your account and set HF_TOKEN; " + err
        return "not accessible: " + err
    if pr.get("hub_license") not in entry["expected_license"]:
        return f"license {pr.get('hub_license')!r} not in {entry['expected_license']}"
    if entry.get("configs") and "configs_present" in pr and not pr["configs_present"]:
        return "none of the configs exist: " + ", ".join(entry["configs"])
    return None


# ---------------------------------------------------------------- converters (SFT)

def ok_len(s, lo=2, hi=1500):
    return isinstance(s, str) and lo <= len(s.strip()) <= hi


def conv_dolly(ds, entry):
    keep = {"open_qa", "general_qa", "closed_qa", "brainstorming", "classification", "information_extraction"}
    for r in ds:
        if r.get("category") not in keep or not ok_len(r["instruction"], 4, 400) or not ok_len(r["response"], 8, 900):
            continue
        ctx = r.get("context") or None
        if ctx and len(ctx) > 900:
            continue
        yield {"messages": [{"role": "user", "content": r["instruction"].strip()},
                            {"role": "assistant", "content": r["response"].strip()}],
               "context": ("- " + ctx.strip()) if ctx else None, "category": r.get("category"),
               "lang_hint": entry["lang"]}


def conv_oasst(ds, entry):
    langs = set(entry["lang"]) if isinstance(entry["lang"], list) else {entry["lang"]}
    msgs = {r["message_id"]: r for r in ds if r.get("lang") in langs and not r.get("deleted")
            and (r.get("review_result") is not False)}
    children = {}
    for m in msgs.values():
        children.setdefault(m.get("parent_id"), []).append(m)

    def best(pid, role):
        c = [m for m in children.get(pid, []) if m["role"] == role]
        c.sort(key=lambda m: (m.get("rank") is None, m.get("rank") or 0))
        return c[0] if c else None

    for root in children.get(None, []):
        if root["role"] != "prompter":
            continue
        turns, cur = [], root
        while cur is not None and len(turns) < 6:
            turns.append(cur)
            cur = best(cur["message_id"], "assistant" if cur["role"] == "prompter" else "prompter")
        if len(turns) % 2:
            turns = turns[:-1]
        if not turns or not all(ok_len(t["text"], 2, 900) for t in turns):
            continue
        lang = root.get("lang")
        yield {"messages": [{"role": "user" if t["role"] == "prompter" else "assistant", "content": t["text"].strip()}
                            for t in turns], "context": None,
               "lang_hint": {"pt-BR": "pt", "zh": "zh"}.get(lang, lang)}


def conv_mbpp(ds, entry):
    for r in ds:
        code = r["code"].replace("\r\n", "\n").strip()
        if len(code) > 600:
            continue
        yield {"messages": [{"role": "user", "content": r["text"].strip()},
                            {"role": "assistant", "content": "```python\n" + code + "\n```"}], "context": None,
               "lang_hint": "en"}


def conv_aya(ds, entry):
    codes = entry["aya_codes"]
    for r in ds:
        lang = codes.get(r.get("language_code"))
        if not lang or not ok_len(r.get("inputs"), 4, 600) or not ok_len(r.get("targets"), 2, 1200):
            continue
        yield {"messages": [{"role": "user", "content": r["inputs"].strip()},
                            {"role": "assistant", "content": r["targets"].strip()}], "context": None,
               "lang_hint": lang, "annotation_type": r.get("annotation_type")}


def id_prefix(i) -> str:
    m = re.match(r"[A-Za-z]+", str(i or ""))
    return m.group(0).lower() if m else "?"


def conv_kullm(ds, entry, seen_prefixes: Counter):
    keep = tuple(entry["keep_id_prefixes"])
    for r in ds:
        p = id_prefix(r.get("id"))
        seen_prefixes[p] += 1
        if p not in keep or not ok_len(r.get("instruction"), 4, 400) or not ok_len(r.get("output"), 8, 900):
            continue
        ctx = (r.get("input") or "").strip()
        if len(ctx) > 900:
            continue
        yield {"messages": [{"role": "user", "content": r["instruction"].strip()},
                            {"role": "assistant", "content": r["output"].strip()}],
               "context": ("- " + ctx) if ctx else None, "lang_hint": "ko", "orig_id": r.get("id")}


def resolve_lang(hint, text):
    """Target language label of an example; "zh" is split into Hans/Hant by the script."""
    if hint == "zh":
        d = detect_lang(text)
        if d and d.startswith("zh"):
            return zh_marked(text) or chinese_variant(text)
        return d  # wrong language: the language check will drop it
    return hint


# ---------------------------------------------------------------- shared filters

class Filters:
    def __init__(self, eval_texts, seed=0):
        self.eval = OverlapIndex(stride=1)
        for t in eval_texts:
            self.eval.add(t)
        self.sft_dedup = MinHashDedup(seed=seed)
        self.doc_dedup = MinHashDedup(seed=seed + 1, max_shingles=400)
        self.sft_text = OverlapIndex(n=48, stride=8)  # pretraining text must not contain SFT answers

    def sft(self, rec) -> list[str]:
        msgs = rec["messages"]
        # translation rows answer in the target language (reply_lang), not the asker's
        reasons = sft_reasons(msgs, rec.get("context"), rec.get("reply_lang") or rec.get("lang"))
        if reasons:
            return reasons
        if any(self.eval.hits(m["content"]) for m in msgs if m["role"] == "user"):
            return ["overlaps_eval"]
        d = self.sft_dedup.add("\n".join(m["content"] for m in msgs[:2]))
        return [d] if d else []

    def note_sft(self, rec):
        for m in rec["messages"]:
            if m["role"] == "assistant" and len(m["content"]) >= 60:
                self.sft_text.add(m["content"], whole_if_short=False)

    def doc(self, text, lang) -> list[str]:
        reasons = doc_reasons(text, lang)
        reasons += [r for r in truncation_reasons(text) if r not in reasons]
        if reasons:
            return reasons
        if self.eval.hits(text):
            return ["overlaps_eval"]
        if self.sft_text.hits(text):
            return ["overlaps_sft"]
        d = self.doc_dedup.add(text)
        return [d] if d else []


def preload(filters, skip_names):
    """Existing outputs of datasets not fetched in this run still count for dedup."""
    for d in ("data/external", "data/external_ml"):
        for p in sorted((BASE / d).glob("*.jsonl")):
            if p.stem in skip_names:
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    filters.sft_dedup.add("\n".join(m["content"] for m in r["messages"][:2]))
                    filters.note_sft(r)


# ---------------------------------------------------------------- fetch one dataset

def scaled(n, scale):
    return max(1, int(round(n * scale))) if n else n


URL_KINDS = ("tatoeba", "kaikki", "gutenberg", "pydocs")


def fetch_url(entry, filters, rng, scale):
    import extra_sources as xs
    fn = {"tatoeba": xs.fetch_tatoeba, "kaikki": xs.fetch_kaikki, "gutenberg": xs.fetch_gutenberg,
          "pydocs": xs.fetch_pydocs}[entry["kind"]]
    return fn(entry, filters, rng, scale, resolve_lang, scaled)


def fetch_sft(entry, filters, rng, scale):
    from datasets import load_dataset
    configs = entry.get("configs_sft") or [entry.get("config")]
    parts = [load_dataset(entry["hf_id"], c, split="train") for c in configs]
    if len(parts) == 1:
        ds = parts[0]
    else:
        from datasets import concatenate_datasets
        ds = concatenate_datasets(parts)
    extra = {}
    if entry["kind"] == "kullm":
        prefixes = Counter()
        raw = list(conv_kullm(ds, entry, prefixes))
        extra["id_prefixes_seen"] = dict(prefixes.most_common(20))
        if not raw:
            raise LookupError("no rows with id prefix " + "/".join(entry["keep_id_prefixes"])
                              + f"; prefixes seen: {dict(prefixes.most_common(10))}")
    else:
        from extra_sources import conv_arc, conv_gsm8k
        raw = list({"dolly": conv_dolly, "oasst": conv_oasst, "mbpp": conv_mbpp, "aya": conv_aya, "gsm8k": conv_gsm8k,
                    "arc": conv_arc}[entry["kind"]](ds, entry))
    rng.shuffle(raw)
    cap = scaled(entry["max_examples"], scale)
    per_lang = scaled(entry.get("max_per_lang"), scale) if entry.get("max_per_lang") else None
    tally, kept = Tally(), []
    full = Counter()
    for r in raw:
        if len(kept) >= cap:
            break
        replies = " ".join(m["content"] for m in r["messages"] if m["role"] == "assistant")
        r["lang"] = resolve_lang(r.pop("lang_hint", None), replies)
        if per_lang and full[r["lang"]] >= per_lang:
            continue
        if entry.get("task"):
            r["task"] = entry["task"]
        reasons = filters.sft(r)
        if reasons:
            tally.drop(reasons)
            continue
        filters.note_sft(r)
        tally.keep(r["lang"])
        full[r["lang"]] += 1
        kept.append(r)
    extra["converted"] = len(raw)
    return kept, tally, extra


def web_rows(repo, config):
    """Read only text/url synchronously. Avoid leaving native Arrow scanner
    workers holding Python file objects after an early quota break."""
    try:
        from datasets import load_dataset_builder
        from pyarrow.parquet import ParquetFile
        import fsspec
    except ImportError:
        from datasets import load_dataset
        yield from load_dataset(repo, name=config, split="train", streaming=True)
        return
    builder = load_dataset_builder(repo, name=config)
    files = (builder.config.data_files or {}).get("train", [])
    if not files or not all(str(f).endswith(".parquet") for f in files):
        yield from builder.as_streaming_dataset(split="train")
        return
    for path in files:
        with fsspec.open(str(path), "rb") as stream:
            with ParquetFile(stream, pre_buffer=False) as pf:
                for batch in pf.iter_batches(batch_size=256, columns=["text", "url"], use_threads=False):
                    yield from batch.to_pylist()


def fetch_web(entry, filters, rng, scale, present=None, selected=None):
    cap = scaled(entry["max_docs_per_lang"], scale)
    tally, kept, extra = Tally(), [], {"configs": {}}
    for config, lang in entry["configs"].items():
        if selected is not None and config not in selected:
            extra["configs"][config] = "not selected (--configs)"
            continue
        if present is not None and config not in present:
            extra["configs"][config] = "missing"
            continue
        hant = max(1, int(cap * entry.get("zh_hant_ratio", 0.5)))
        quota = {"zh-Hans": cap, "zh-Hant": hant} if lang == "zh" else {lang: cap}
        got = Counter()
        scanned = 0
        try:
            for row in web_rows(entry["hf_id"], config):
                scanned += 1
                if scanned > entry.get("max_scan_factor", 4) * sum(quota.values()) or all(
                        got[k] >= v for k, v in quota.items()):
                    break
                text = normalize(row.get("text") or "")
                dl = resolve_lang(lang, text) if lang == "zh" else lang
                if dl not in quota:
                    tally.drop(["wrong_language"])
                    continue
                if got[dl] >= quota[dl]:
                    continue
                reasons = filters.doc(text, dl)
                if reasons:
                    tally.drop(reasons)
                    continue
                text = mask_pii(text)
                url = row.get("url") or ""
                kept.append({"text": text, "lang": dl, "url_domain": re.sub(r"^https?://([^/]+).*$", r"\1", url),
                             "config": config})
                got[dl] += 1
                tally.keep(dl)
        except Exception as exc:  # noqa: BLE001  one config must not stop the others
            extra["configs"][config] = f"error: {type(exc).__name__}: {str(exc)[:200]}"
            continue
        extra["configs"][config] = {"scanned": scanned, "kept": dict(got)}
    if not kept:
        raise LookupError("no documents kept after filtering; dropped: " + json.dumps(tally.as_dict()["dropped"])
                          + "; configs: " + json.dumps(extra["configs"], ensure_ascii=False)[:300])
    return kept, tally, extra


def write_out(entry, rows, lic):
    d = out_dir(entry)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{entry['name']}.jsonl"
    chars = Counter()
    with path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            r.update(source=f"ext:{entry['name']}", license=lic, id=f"{entry['name']}-{i}")
            if "messages" in r:
                chars[r["lang"]] += sum(len(m["content"]) for m in r["messages"])
            else:
                chars[r["lang"]] += len(r["text"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path, dict(chars)


def update_manifest(directory: Path, name, rec):
    directory.mkdir(parents=True, exist_ok=True)
    p = directory / "MANIFEST.json"
    m = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    m[name] = rec
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def describe(entry):
    keys = ("hf_id", "source", "license", "license_url", "expected_license", "use", "profiles", "original_source", "commercial", "attribution",
            "effective_license", "optional")
    return {k: entry[k] for k in keys if k in entry}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="pi", choices=["pi", "pi-ml"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--probe", action="store_true", help="only check access, license and configs")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every size limit (CI: 0.02)")
    ap.add_argument("--scale-for", action="append", default=[], metavar="NAME=FACTOR",
                    help="per-dataset scale instead of --scale (e.g. fineweb_en=1.0); repeatable")
    ap.add_argument("--zh-hant-ratio", type=float, default=None,
                    help="Traditional Chinese quota as a fraction of the Simplified one (registry default 0.5)")
    ap.add_argument("--no-pretrain", action="store_true")
    ap.add_argument("--configs", nargs="*", default=None,
                    help="web datasets: only these configs (e.g. kor_Hang), so one language can be fetched per job")
    ap.add_argument("--report", default=None, help="also write the combined report here")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    reg = load_registry()
    todo = [e for e in entries_for(reg, a.profile, a.only) if e["name"] not in a.skip
            and not (a.no_pretrain and e.get("use") == "pretrain")]
    scale_for = {k: float(v) for k, v in (x.split("=", 1) for x in a.scale_for)}
    if a.zh_hant_ratio is not None:
        for e in todo:
            e["zh_hant_ratio"] = a.zh_hant_ratio
    report = {"profile": a.profile, "scale": a.scale, "scale_for": scale_for, "zh_hant_ratio": a.zh_hant_ratio,
              "time": now(), "hf_token": bool(hf_token()), "datasets": {}}
    if a.probe:
        for e in todo:
            pr = probe(e)
            pr["usable"] = usable(e, pr) is None
            pr["skip_reason"] = usable(e, pr)
            report["datasets"][e["name"]] = describe(e) | pr
            print(e["name"], "usable" if pr["usable"] else f"skipped: {pr['skip_reason']}", file=sys.stderr)
        report["excluded"] = reg.get("excluded", [])
        out = Path(a.report or BASE / "data/external_ml/PROBE.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return report
    rng = random.Random(a.seed)
    # Evaluation-only sources (FLORES-200) first: their sentences join the protected
    # texts, so no training row of this run can overlap them.
    for e in [e for e in todo if e.get("use") == "eval"]:
        rec = describe(e) | {"fetched": now(), "probe": probe(e), "use": "eval", "training": False}
        why = usable(e, rec["probe"])
        if why is None:
            try:
                from extra_sources import fetch_flores
                rec.update(status="ok", **fetch_flores(e))
            except Exception as exc:  # noqa: BLE001
                why = f"{type(exc).__name__}: {str(exc)[:300]}"
        if why is not None:
            rec.update(status="skipped", reason=why)
        print(e["name"], rec["status"], rec.get("sentences", rec.get("reason")), file=sys.stderr)
        update_manifest(out_dir(e), e["name"], rec)
        report["datasets"][e["name"]] = rec
    todo = [e for e in todo if e.get("use") != "eval"]
    filters = Filters(protected_texts(), seed=a.seed)
    preload(filters, {e["name"] for e in todo})
    # SFT first: pretraining documents are then checked against the SFT answers.
    todo.sort(key=lambda e: e.get("use") == "pretrain")
    for e in todo:
        sc = scale_for.get(e["name"], a.scale)
        rec = describe(e) | {"fetched": now(), "scale": sc}
        pr = probe(e)
        rec["probe"] = pr
        why = usable(e, pr)
        if why is None:
            try:
                if e["kind"] in URL_KINDS:
                    rows, tally, extra = fetch_url(e, filters, rng, sc)
                elif e.get("use") == "pretrain":
                    rows, tally, extra = fetch_web(e, filters, rng, sc, set(pr.get("configs_present") or e["configs"]),
                                                   set(a.configs) if a.configs else None)
                else:
                    rows, tally, extra = fetch_sft(e, filters, rng, sc)
                if not rows:
                    why = "no examples survived preprocessing"
            except Exception as exc:  # noqa: BLE001  one failing dataset must not stop the others
                why = f"{type(exc).__name__}: {str(exc)[:300]}"
                if "gated" in str(exc).lower():
                    why = "gated on the Hub: accept the dataset terms and set HF_TOKEN; " + why
        if why is not None:
            rec.update(status="skipped", reason=why)
            print(e["name"], "skipped:", why, file=sys.stderr)
        else:
            path, chars = write_out(e, rows, pr["hub_license"])
            rec.update(status="ok", examples=len(rows), chars_by_lang=chars, filter=tally.as_dict(), **extra,
                       file=str(path.relative_to(BASE)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            print(e["name"], "ok", len(rows), tally.as_dict()["kept"], file=sys.stderr)
        update_manifest(out_dir(e), e["name"], rec)
        report["datasets"][e["name"]] = rec
    report["excluded"] = reg.get("excluded", [])
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ok = [k for k, v in report["datasets"].items() if v.get("status") == "ok"]
    print(f"datasets ready: {ok or 'none'}", file=sys.stderr)
    return report


if __name__ == "__main__":
    main()
