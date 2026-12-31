#!/usr/bin/env python3
"""Prompt-window cost on this machine: prefill, first token, reply time and memory for prompts of
192 / 256 / 320 / 384 tokens (the serving model, numpy INT8 runtime, no PyTorch, no server).

    python3 scripts/bench_context.py --checkpoint hgai11_int8.npz [--lengths 192,256,320,384] [--new 64]

For each length, three cases, as a conversation meets them on the device:
  cold    nothing cached (first request after a restart, or a different conversation)
  system  the system prompt is cached (a new conversation; the usual case for a first turn)
  turn    everything but the newest user turn is cached (the next turn of the same conversation)
The prompt is real text (the probe conversation of the health check, repeated) cut to the length.
Weights are those of the checkpoint: this measures speed and memory, not reply quality.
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
os.environ.setdefault("HGAI_NO_TORCH", "1")


def rss_mb(field="VmRSS"):
    try:
        for line in open("/proc/self/status"):
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--lengths", default="192,256,320,384")
    ap.add_argument("--new", type=int, default=64, help="tokens generated after each prompt")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--kernel", default="auto")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from hgai11.chat_format import encode_dialogue
    from hgai11.engine import load_backend
    from hgai11.langs import SYSTEM_COMPACT, SYSTEM_ML
    from run_hgai11 import CONTEXT_PROBE

    t0 = time.monotonic()
    be = load_backend(a.checkpoint, backend="numpy", int8=True, threads=a.threads, kernel=a.kernel)
    load_s = time.monotonic() - t0
    m, tok = be.model, be.tok
    rss_load = rss_mb()
    stop = [tok.token("<|end|>")]
    lengths = [int(x) for x in a.lengths.split(",")]
    rows = []
    text = " ".join(CONTEXT_PROBE[:3]) * 8
    for system_name, system in (("full", SYSTEM_ML["ko"]), ("compact", SYSTEM_COMPACT["ko"])):
        head, _ = encode_dialogue(tok, [{"role": "user", "content": "안녕"}], system=system)
        head = head[: head.index(tok.token("<|user|>"))]   # system prompt with its markers
        for L in lengths:
            body = tok.encode(text)
            U, A, E = tok.token("<|user|>"), tok.token("<|assistant|>"), tok.token("<|end|>")
            prompt = (head + [U] + body)[: L - 2] + [E, A]
            last_turn = 40   # tokens of the newest user turn (not cached in the "turn" case)
            for case in ("cold", "system", "turn"):
                best = None
                for _ in range(a.repeats):
                    m.clear_prefix_cache()
                    if case == "system":
                        m.generate(head + [U], stop, max_new_tokens=1, temperature=0.0, seed=0)
                    elif case == "turn":
                        m.generate(prompt[: L - last_turn], stop, max_new_tokens=1, temperature=0.0, seed=0)
                    m.generate(prompt, [], max_new_tokens=a.new, temperature=0.0, seed=0, min_new_tokens=a.new)
                    p = dict(m.last_perf)
                    if best is None or p["total_s"] < best["total_s"]:
                        best = p
                rows.append({"system": system_name, "system_tokens": len(head), "prompt_tokens": L, "case": case,
                             "cached_tokens": best.get("cached_tokens"), "prefill_s": best.get("prefill_s"),
                             "first_token_s": best.get("first_token_s"), "decode_tokens_per_s": best.get("tokens_per_s"),
                             "reply_s": best.get("total_s"), "new_tokens": best.get("new_tokens"),
                             "rss_mb": round(rss_mb() or 0, 1), "peak_rss_mb": round(rss_mb("VmHWM") or 0, 1)})
                print(json.dumps(rows[-1]), flush=True)
    import platform
    out = {"machine": platform.machine(), "cpu": platform.processor() or platform.machine(), "threads": a.threads,
           "kernel": getattr(be, "kernel", None), "prefill": getattr(m, "prefill_calibration", None),
           "load_s": round(load_s, 2), "rss_after_load_mb": round(rss_load or 0, 1), "new_tokens": a.new,
           "prefix_cache_tokens": m.prefix_cache_tokens, "rows": rows}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print("\n| system | prompt | case | cached | prefill s | first token s | decode tok/s | reply s | peak RSS MB |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['system']} | {r['prompt_tokens']} | {r['case']} | {r['cached_tokens']} | {r['prefill_s']} | "
              f"{r['first_token_s']} | {r['decode_tokens_per_s']} | {r['reply_s']} | {r['peak_rss_mb']} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
