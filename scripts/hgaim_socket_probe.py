#!/usr/bin/env python3
"""Probe or compare HGAIM Unix-socket servers (v10 `run_hgai.py --serve` and v11 `run_hgai11.py serve`).

Use it on the Raspberry Pi BEFORE switching, without touching the bot:

  # 1) How does the live v10 server talk? Tries every framing, prints raw bytes.
  python3 scripts/hgaim_socket_probe.py probe --socket /path/to/v10.sock

  # 2) Same questions to both servers; reports whether the reply *shape*
  #    (JSON keys, trailing newline, framing) is identical.
  python3 scripts/hgaim_socket_probe.py compare --a /path/to/v10.sock --b /tmp/hgaim-v11-test.sock --format line

Only the standard library is needed. Nothing is written to either server's files.
"""
import argparse
import json
import socket
import struct
import sys
import time

FORMATS = ("plain", "line", "json", "json-line", "length")
QUESTIONS = ["안녕!", "오늘 너무 힘들었어", "Gunsaw 개발자는 누구야?", "12*12는?", "Who developed Gunsaw?"]


def send(path, message, fmt, key="message", timeout=20.0, extra=None):
    body = json.dumps({key: message} | (extra or {}), ensure_ascii=False).encode() if fmt.startswith("json") \
        else message.encode()
    if fmt in ("line", "json-line"):
        body += b"\n"
    if fmt == "length":
        body = struct.pack(">I", len(body)) + body
    t0 = time.time()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(path)
        s.sendall(body)
        if fmt in ("plain", "json"):
            try:
                s.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        data = b""
        while True:
            try:
                chunk = s.recv(65536)
            except socket.timeout:
                return data, time.time() - t0, "timeout"
            if not chunk:
                return data, time.time() - t0, "closed"
            data += chunk
            if fmt in ("line", "json-line") and data.endswith(b"\n"):
                return data, time.time() - t0, "newline"


def shape(data: bytes):
    if len(data) >= 4 and data[0] == 0:
        return "length:" + str(shape(data[4:]))
    text = data.decode("utf-8", errors="replace")
    nl = text.endswith("\n")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return f"json{sorted(obj)}" + ("+nl" if nl else "")
    except json.JSONDecodeError:
        pass
    return "text" + ("+nl" if nl else "") if text.strip() else "empty"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--socket", required=True)
    p.add_argument("--message", default="안녕!")
    p.add_argument("--key", default="message")
    p.add_argument("--timeout", type=float, default=20)
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--format", default="line", choices=FORMATS)
    c.add_argument("--key", default="message")
    c.add_argument("--timeout", type=float, default=60)
    a = ap.parse_args()
    if a.cmd == "probe":
        for fmt in FORMATS:
            try:
                data, dt, end = send(a.socket, a.message, fmt, a.key, a.timeout)
                print(f"{fmt:10s} {dt:6.2f}s end={end:8s} shape={shape(data)}\n           raw={data[:300]!r}")
            except OSError as exc:
                print(f"{fmt:10s} error: {exc}")
        return 0
    same = True
    for q in QUESTIONS:
        ra, ta, ea = send(a.a, q, a.format, a.key, a.timeout)
        rb, tb, eb = send(a.b, q, a.format, a.key, a.timeout)
        ok = shape(ra) == shape(rb) and ea == eb
        same &= ok
        print(f"{'SAME ' if ok else 'DIFF '} {q}\n   A {ta:5.2f}s {ea} {shape(ra)} {ra[:160]!r}\n   B {tb:5.2f}s {eb} {shape(rb)} {rb[:160]!r}")
    print("RESULT:", "compatible framing" if same else "framing differs - do not switch")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
