#!/usr/bin/env python3
"""Streaming integrity check: in every mode, the text deltas the engine emits must
(1) contain no U+FFFD, (2) concatenate to exactly the final reply, and (3) each be valid
UTF-8 as sent (they are str, so a split multi-byte character shows up as U+FFFD).

Runs every user turn of data/eval_release/probe_v1.jsonl plus extra multilingual and
emoji prompts, several seeds each, through HGAIEngineV11.reply(on_delta=...). It checks
the engine side only (the server forwards each delta as one JSON line); the website and
API relays live in other repositories.

    python scripts/stream_fffd_check.py --checkpoint hgai11_int8.npz --out reports/release/stream_100k_c.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXTRA = ["고양이 이모지랑 같이 인사해줘 😺", "日本語で猫について話して", "用中文介绍一下猫", "用中文介紹一下貓",
         "Расскажи про кошек", "Háblame de los gatos", "Fale sobre gatos", "한글 자모 ㄱㄴㄷ 설명해줘",
         "🐱🐾✨", "emoji only please 🎉"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="raw,guarded,hybrid")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args(argv)
    os.environ.setdefault("HGAI_NO_TORCH", "1")
    from hgai11.engine import HGAIEngineV11
    probe = ROOT / "data" / "eval_release" / "probe_v1.jsonl"
    prompts = [t for l in probe.read_text(encoding="utf-8").splitlines() if l.strip()
               for t in json.loads(l)["turns"]] + EXTRA
    eng = HGAIEngineV11(a.checkpoint, int8=True, neural="on", backend="numpy", threads=1, seed=0,
                        max_seconds=60, max_new_tokens=96, max_prompt_tokens=192)
    out = {"checkpoint": a.checkpoint, "prompts": len(prompts), "seeds": a.seeds, "modes": {}}
    for mode in a.modes.split(","):
        n = fffd_delta = fffd_final = mismatch = deltas_total = 0
        bad = []
        for seed in range(a.seeds):
            for p in prompts:
                eng.reset()
                eng.rng.seed(seed)
                got = []
                r = eng.reply(p, trace={}, mode=mode, deadline=time.monotonic() + 60, on_delta=got.append)
                n += 1
                deltas_total += len(got)
                fd = sum("\ufffd" in d for d in got)
                fffd_delta += fd
                fffd_final += "\ufffd" in r
                mm = "".join(got) != r
                mismatch += mm
                if fd or mm or "\ufffd" in r:
                    bad.append({"seed": seed, "prompt": p, "reply": r, "joined": "".join(got)})
        out["modes"][mode] = {"replies": n, "deltas": deltas_total, "deltas_with_fffd": fffd_delta,
                              "replies_with_fffd": fffd_final, "joined_ne_reply": mismatch, "bad": bad[:20]}
        print(mode, {k: v for k, v in out["modes"][mode].items() if k != "bad"}, file=sys.stderr)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
