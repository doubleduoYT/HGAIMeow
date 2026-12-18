"""Training profiles.

pi     the existing Pi 20M profile: Korean/English, 16k tokenizer, preset "pi".
       Its data, tokenizer settings and prompts are unchanged, so its
       checkpoints and tokenizer stay compatible.
pi-ml  multilingual experiment (ko, en, ja, zh-Hans, zh-Hant, ru, es, pt).
       The 16k Korean-trained tokenizer covers Japanese, Chinese and Russian
       poorly (tokaudit: up to 51% byte-fallback tokens for Simplified Chinese),
       so this profile trains a NEW 32k tokenizer. That is an incompatible change:
       pi checkpoints cannot be continued with it (train.py refuses mismatched
       tokenizer/data), and pi-ml checkpoints are a separate model line.
       Same architecture as pi (8 layers, 384 wide): ~26.5M parameters at 32k
       vocabulary (int8 file ~28 MB), still within the Pi 3B memory budget.
"""
from __future__ import annotations

from .langs import LANGS

PROFILES = {
    "pi": {
        "preset": "pi", "vocab": 16000, "langs": ("ko", "en"),
        "sft_dirs": ("data/external",), "ml_dialogues": False, "pretrain_dirs": (),
        "character_coverage": 0.9995, "balanced_tokenizer": False, "sft_max_epochs": 0.0,
    },
    "pi-ml": {
        "preset": "pi", "vocab": 32000, "langs": LANGS,
        "sft_dirs": ("data/external", "data/external_ml"), "ml_dialogues": True,
        "pretrain_dirs": ("data/external_pretrain",),
        # CJK needs more characters in the vocabulary than Korean/English alone.
        "character_coverage": 0.9999, "balanced_tokenizer": True,
        # Pretraining character budget per language (shares of the corpus; a language
        # with less text keeps all of it, nothing is repeated).
        "lang_budget": {"ko": 0.30, "en": 0.15, "ja": 0.10, "zh-Hans": 0.10, "zh-Hant": 0.05,
                        "ru": 0.10, "es": 0.10, "pt": 0.10},
        # SFT: no example is expected to be seen more than this many times.
        "sft_max_epochs": 6.0,
    },
}


def profile(name: str) -> dict:
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; choose from {sorted(PROFILES)}")
    return PROFILES[name]


def profile_of_vocab(vocab_size: int) -> str | None:
    """The profile whose tokenizer has this many pieces (pi 16k, pi-ml 32k)."""
    for name, p in PROFILES.items():
        if p["vocab"] == int(vocab_size):
            return name
    return None
