"""SentencePiece subword tokenizer with chat special tokens.

Korean is agglutinative ("고양이는/고양이가/고양이를"), so whole-word tokens
(as in v10) explode the vocabulary. A Unigram subword model with byte
fallback never produces <unk> and shares stems across particles and endings.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable

SPECIAL_TOKENS = ["<|system|>", "<|context|>", "<|user|>", "<|assistant|>", "<|end|>"]


def _spm():
    try:
        import sentencepiece as spm
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError("sentencepiece가 필요하다냥: pip install sentencepiece") from exc
    return spm


def train_tokenizer(texts: Iterable[str], out_prefix: str | Path, vocab_size: int = 16000,
                    model_type: str = "unigram", max_sentences: int = 2_000_000,
                    character_coverage: float = 0.9995) -> Path:
    """Train from an iterable of documents. Returns the .model path."""
    spm = _spm()
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    def sentences():
        for doc in texts:
            for line in doc.splitlines():
                line = line.strip()
                if line:
                    yield line

    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=sentences(),
        model_writer=model,
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        byte_fallback=True,
        split_digits=True,
        user_defined_symbols=SPECIAL_TOKENS,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        input_sentence_size=max_sentences,
        shuffle_input_sentence=True,
        hard_vocab_limit=False,
        normalization_rule_name="nfkc",
        remove_extra_whitespaces=True,
        max_sentence_length=8192,
        num_threads=4,
        minloglevel=2,
    )
    path = out_prefix.with_suffix(".model")
    path.write_bytes(model.getvalue())
    return path


class Tokenizer:
    def __init__(self, model_path: str | Path | None = None, model_proto: bytes | None = None):
        spm = _spm()
        if model_proto is None:
            model_proto = Path(model_path).read_bytes()
        self.proto = model_proto
        self.sp = spm.SentencePieceProcessor(model_proto=model_proto)
        self.pad = self.sp.pad_id()
        self.bos = self.sp.bos_id()
        self.eos = self.sp.eos_id()
        self.special = {t: self.sp.piece_to_id(t) for t in SPECIAL_TOKENS}
        self.end = self.special["<|end|>"]

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, text: str) -> list[int]:
        return self.sp.encode(text, out_type=int)

    def decode(self, ids: Iterable[int]) -> str:
        return self.sp.decode([int(i) for i in ids])

    def token(self, name: str) -> int:
        return self.special[name]

    def byte_tokens(self) -> dict[int, int]:
        """Byte-fallback pieces ("<0xE2>") -> byte value."""
        return {i: int(self.sp.id_to_piece(i)[3:5], 16) for i in range(self.vocab_size) if self.sp.is_byte(i)}
