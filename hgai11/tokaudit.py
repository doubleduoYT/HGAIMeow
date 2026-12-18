"""Tokenizer audit per language: character coverage, compression, byte fallback.

For each language sample set:
  chars_per_token     higher = better compression
  bytes_per_token     UTF-8 bytes per token (comparable across scripts)
  tokens_per_char
  byte_token_share    share of tokens that are <0xNN> byte-fallback pieces
  char_coverage       share of distinct characters that the vocabulary covers
                      without byte fallback (weighted by frequency: `coverage_weighted`)
  unk_share           share of <unk> (0 when byte_fallback is on)
  roundtrip_ok        decode(encode(x)) == x after the tokenizer's normalization

Works with a .model file, a training checkpoint (.pt) or a runtime file (.npz),
because the latter two embed the tokenizer.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .langs import LANGS, detect_lang, normalize
from .tokenizer import Tokenizer


def load_tokenizer(path) -> Tokenizer:
    path = Path(path)
    if path.suffix == ".model":
        return Tokenizer(path)
    if path.suffix == ".npz":
        import numpy as np
        with np.load(path) as z:
            return Tokenizer(model_proto=bytes(z["tokenizer"]))
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return Tokenizer(model_proto=ck["tokenizer"])


def tokenizer_info(tok: Tokenizer) -> dict:
    try:
        from sentencepiece import sentencepiece_model_pb2 as pb  # type: ignore  (needs protobuf)
    except ImportError:
        sp = tok.sp
        n_byte = sum(1 for i in range(tok.vocab_size) if sp.is_byte(i))
        return {"vocab_size": tok.vocab_size, "byte_fallback": n_byte == 256, "byte_pieces": n_byte,
                "note": "protobuf not installed: trainer settings not read"}
    m = pb.ModelProto()
    m.ParseFromString(tok.proto)
    ts, ns = m.trainer_spec, m.normalizer_spec
    n_byte = sum(1 for p in m.pieces if p.type == pb.ModelProto.SentencePiece.BYTE)
    return {"vocab_size": tok.vocab_size, "model_type": pb.TrainerSpec.ModelType.Name(ts.model_type),
            "byte_fallback": bool(ts.byte_fallback), "byte_pieces": n_byte,
            "character_coverage": round(ts.character_coverage, 6), "normalization": ns.name,
            "split_digits": bool(ts.split_digits)}


def audit_texts(tok: Tokenizer, texts: list[str]) -> dict:
    sp = tok.sp
    byte_ids = {i for i in range(tok.vocab_size) if sp.is_byte(i)}
    unk = sp.unk_id()
    chars = nbytes = ntok = nbyte = nunk = 0
    char_freq, char_bytefb = Counter(), Counter()
    roundtrip = 0
    for t in texts:
        t = normalize(t)
        if not t:
            continue
        ids = sp.encode(t, out_type=int)
        chars += len(t)
        nbytes += len(t.encode("utf-8"))
        ntok += len(ids)
        nbyte += sum(i in byte_ids for i in ids)
        nunk += sum(i == unk for i in ids)
        ref = sp.normalize(t).replace("\u2581", " ").strip() if hasattr(sp, "normalize") else t
        roundtrip += sp.decode(ids) == ref
        for ch in set(t):
            if ch.isspace():
                continue
            char_freq[ch] += t.count(ch)
            pieces = sp.encode(ch, out_type=int)
            if any(i in byte_ids or i == unk for i in pieces):
                char_bytefb[ch] += t.count(ch)
    distinct = len(char_freq)
    total = sum(char_freq.values()) or 1
    return {"texts": len(texts), "chars": chars, "tokens": ntok,
            "chars_per_token": round(chars / max(1, ntok), 3),
            "bytes_per_token": round(nbytes / max(1, ntok), 3),
            "tokens_per_char": round(ntok / max(1, chars), 3),
            "byte_token_share": round(nbyte / max(1, ntok), 4),
            "unk_share": round(nunk / max(1, ntok), 4),
            "char_coverage": round(1 - len(char_bytefb) / max(1, distinct), 4),
            "coverage_weighted": round(1 - sum(char_bytefb.values()) / total, 4),
            "distinct_chars": distinct,
            "uncovered_examples": "".join(c for c, _ in char_bytefb.most_common(20)),
            "roundtrip_ok": round(roundtrip / max(1, len(texts)), 3)}


def audit(tok: Tokenizer, samples: dict[str, list[str]]) -> dict:
    out = {"tokenizer": tokenizer_info(tok), "languages": {}}
    for lang in LANGS:
        if samples.get(lang):
            out["languages"][lang] = audit_texts(tok, samples[lang])
    return out


def samples_from_files(paths, per_lang: int = 300) -> dict[str, list[str]]:
    """Collect text per language from JSONL files ({text} or {messages}) or plain text."""
    out = {k: [] for k in LANGS}
    for p in paths:
        p = Path(p)
        files = sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
        for f in files:
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    r = {"text": line}
                texts = [r["text"]] if "text" in r else [m["content"] for m in r.get("messages", [])]
                for t in texts:
                    lang = r.get("lang") if "text" in r and r.get("lang") in LANGS else detect_lang(t)
                    if lang in out and len(out[lang]) < per_lang:
                        out[lang].append(t[:2000])
    return out


def verdict(report: dict, min_coverage: float = 0.98, max_byte_share: float = 0.05) -> dict:
    """Per language: ok / weak (falls back to bytes too often)."""
    v = {}
    for lang, r in report["languages"].items():
        weak = r["coverage_weighted"] < min_coverage or r["byte_token_share"] > max_byte_share
        v[lang] = "weak" if weak else "ok"
    return v
