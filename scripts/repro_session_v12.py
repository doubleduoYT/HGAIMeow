"""Reproduce and isolate conversation-state failures (fixation on an earlier reply).

Runs one conversation through the layers this repository owns, on a deployed
checkpoint, and records every reply verbatim:

  server   HGAIServer.handle_text with a session key (what the Unix socket calls),
           Raw / Guarded / Hybrid, each mode in its own session
  fresh    the same prompts, each in a NEW session (no history): separates what the
           history does from what the model does with the prompt alone
  isolate  two sessions interleaved (A gets the conversation, B only greetings):
           B must never see A's turns
  cache    for every prompt of the Raw conversation, greedy decoding with and without
           the prefix KV cache: tokens must be identical, max |logit diff| reported
  weights  greedy Raw conversation with int8 and with an fp32 reference export
  prompt   the exact token prompt of each turn, decoded back, to check that the
           latest user message is in it and how much history it carries

The website frontend and its backend live in another repository; they are not run here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HGAI_NO_TORCH", "1")

DEFAULT_CONVERSATION = ["Afgwv", "hello", "안녕", "what is your name?", "너 이름이 뭐야?", "what model are you?",
                        "What is UniBlocks?"]


def engine(path, seed):
    from hgai11.engine import HGAIEngineV11
    return HGAIEngineV11(path, int8=path.endswith("int8.npz"), neural="on", backend="numpy", threads=1, seed=seed,
                         max_seconds=60, max_new_tokens=256, max_prompt_tokens=192)


def server(eng):
    from hgai11.server import HGAIServer
    return HGAIServer(eng, "/nonexistent/repro.sock", temperature=eng_temperature, log=lambda *a: None)


eng_temperature = 0.7


def ask(srv, text, session, mode):
    t = time.monotonic()
    reply, extra = srv.handle_text(text, session=session, mode=mode)
    return {"prompt": text, "reply": reply, "mode": mode, "session": session, "seconds": round(time.monotonic() - t, 2)}


def same_as_previous(rows):
    n = 0
    for a, b in zip(rows, rows[1:]):
        if a["reply"].strip() == b["reply"].strip() and a["prompt"] != b["prompt"]:
            n += 1
    return n


def main():
    global eng_temperature
    ap = argparse.ArgumentParser()
    ap.add_argument("--int8", required=True, help="hgai11_int8.npz (tokenizer next to it)")
    ap.add_argument("--fp32", help="fp32 export of the same checkpoint (optional)")
    ap.add_argument("--conversation", help="json list of user messages")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    eng_temperature = a.temperature
    conv = json.loads(Path(a.conversation).read_text()) if a.conversation else DEFAULT_CONVERSATION
    out = {"conversation": conv, "temperature": a.temperature, "runs": {}}

    for seed in range(a.seeds):
        eng = engine(a.int8, seed)
        srv = server(eng)
        for mode in ("raw", "guarded", "hybrid"):
            rows = [ask(srv, q, f"conv-{mode}-{seed}", mode) for q in conv]
            fresh = [ask(srv, q, f"fresh-{mode}-{seed}-{i}", mode) for i, q in enumerate(conv)]
            out["runs"][f"{mode}/seed{seed}"] = {"conversation": rows, "fresh": fresh,
                                                  "identical_to_previous": same_as_previous(rows),
                                                  "identical_to_previous_fresh": same_as_previous(fresh)}
    # session isolation
    eng = engine(a.int8, 0)
    srv = server(eng)
    iso = []
    for q in conv:
        iso.append(ask(srv, q, "user-A", "raw"))
        iso.append(ask(srv, "hello", "user-B", "raw"))
    b_hist = srv.sessions.states.get("user-B", {}).get("history", [])
    out["isolation"] = {"rows": iso, "user_B_history_prompts": [u for u, _ in b_hist],
                        "leak": any(u != "hello" for u, _ in b_hist)}

    # prompt contents, cache equivalence, int8 vs fp32 (greedy, Raw)
    def greedy_conversation(path, use_cache):
        e = engine(path, 0)
        e.backend.model.prefix_cache_tokens = 384 if use_cache else 0
        seen = []
        gen = e.backend.model.generate

        def spy(prompt, *args, **kw):
            seen.append(list(prompt))
            return gen(prompt, *args, **kw)
        e.backend.model.generate = spy
        rows = []
        for q in conv:
            seen.clear()
            r = e.reply(q, temperature=0.0, trace={}, mode="raw")
            perf = getattr(e.backend.model, "last_perf", None) or {}
            toks = seen[-1] if seen else []
            text = e.tok.decode(toks)
            rows.append({"prompt": q, "reply": r, "prompt_tokens": len(toks), "cached_tokens": perf.get("cached_tokens"),
                         "latest_message_in_prompt": q in text, "user_turns_in_prompt": text.count(q),
                         "decoded_prompt": text})
        return rows

    cached = greedy_conversation(a.int8, True)
    uncached = greedy_conversation(a.int8, False)
    out["cache"] = {"cached": cached, "uncached": uncached,
                    "replies_identical": [c["reply"] == u["reply"] for c, u in zip(cached, uncached)]}
    if a.fp32:
        fp = greedy_conversation(a.fp32, False)
        out["weights"] = {"fp32": fp, "int8_uncached": uncached,
                          "replies_identical": [c["reply"] == u["reply"] for c, u in zip(fp, uncached)]}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in out["runs"].items():
        print(k, "identical-to-previous:", v["identical_to_previous"], "fresh:", v["identical_to_previous_fresh"])
        for r in v["conversation"]:
            print("   ", repr(r["prompt"]), "->", repr(r["reply"][:110]))
    print("isolation leak:", out["isolation"]["leak"])
    print("cache identical:", out["cache"]["replies_identical"])
    if a.fp32:
        print("fp32==int8:", out["weights"]["replies_identical"])


if __name__ == "__main__":
    main()
