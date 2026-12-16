#!/usr/bin/env python3
"""Measure a running HGAIM server through its socket: Hybrid and Raw streaming, first-delta
latency, total time, finish reason, empty replies, deadline overruns, and that the deltas add
up to the final reply. Read-only (it only asks questions); safe on the live Pi.

    python3 scripts/hgaim_stream_check.py --socket /home/doubleduo/bot/hgaimeow-v10-preview/hgaim.sock \
        [--modes hybrid,raw] [--deadline 90] > stream_check.json

Run it as the socket's owner (mode 600). Results are for the machine it runs against.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time

PROMPTS = [
    ("ko", "안녕!"), ("ko", "1+1은?"), ("ko", "고양이는 왜 잠을 많이 자?"), ("ko", "오늘 저녁 뭐 먹을까?"),
    ("en", "Hello"), ("en", "What is 1+1?"), ("en", "Why do cats sleep so much?"),
    ("ja", "猫はなぜよく寝るの？"), ("zh-Hans", "猫为什么睡这么多？"), ("zh-Hant", "貓為什麼睡這麼多？"),
    ("ru", "Почему кошки много спят?"), ("es", "¿Por qué los gatos duermen tanto?"),
    ("pt", "Por que os gatos dormem tanto?"),
]


def ask(path, prompt, mode, timeout):
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(timeout)
    t0 = time.monotonic()
    s.connect(path)
    s.sendall((json.dumps({"prompt": prompt, "mode": mode, "stream": True, "request_id": "check"},
                          ensure_ascii=False) + "\n").encode())
    buf, events, first = b"", [], None
    try:
        while not (events and events[-1].get("done")):
            c = s.recv(65536)
            if not c:
                break
            buf += c
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                ev = json.loads(line)
                if not ev.get("done") and first is None:
                    first = time.monotonic() - t0
                events.append(ev)
    except socket.timeout:
        pass
    finally:
        s.close()
    total = time.monotonic() - t0
    done = events[-1] if events and events[-1].get("done") else None
    deltas = "".join(e.get("delta", "") for e in events if not e.get("done"))
    return {"prompt": prompt, "mode": mode, "first_delta_s": round(first, 3) if first is not None else None,
            "total_s": round(total, 3), "deltas": sum(1 for e in events if not e.get("done")),
            "complete": done is not None, "reply": done.get("reply") if done else None,
            "deltas_match_reply": bool(done) and deltas == done.get("reply"),
            "empty": not (done and (done.get("reply") or "").strip()),
            **({k: done.get(k) for k in ("finish_reason", "route", "source", "fallback_reason", "checks")} if done else {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--modes", default="hybrid,raw")
    ap.add_argument("--deadline", type=float, default=90.0, help="the server's --request-timeout")
    a = ap.parse_args()
    rows = []
    for mode in a.modes.split(","):
        for lang, q in PROMPTS:
            r = ask(a.socket, q, mode, a.deadline + 30)
            r["lang"] = lang
            r["overrun"] = r["total_s"] > a.deadline
            rows.append(r)
            print(json.dumps(r, ensure_ascii=False), file=sys.stderr)
    summary = {}
    for mode in a.modes.split(","):
        rs = [r for r in rows if r["mode"] == mode]
        summary[mode] = {"n": len(rs), "empty": sum(r["empty"] for r in rs), "incomplete": sum(not r["complete"] for r in rs),
                         "overruns": sum(r["overrun"] for r in rs),
                         "deltas_match": sum(r["deltas_match_reply"] for r in rs),
                         "max_total_s": max((r["total_s"] for r in rs), default=None),
                         "finish_reasons": {k: sum(r.get("finish_reason") == k for r in rs)
                                            for k in sorted({r.get("finish_reason") for r in rs if r.get("finish_reason")})}}
    print(json.dumps({"socket": a.socket, "summary": summary, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
