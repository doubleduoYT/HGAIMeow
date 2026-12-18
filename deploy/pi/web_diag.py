"""Read-only diagnosis of how the deployed website talks to HGAIM (run on the Raspberry Pi).

The website code on the Pi may differ from any GitHub repository, so this looks at what is
actually deployed:

1. where the code is: running services (systemd WorkingDirectory / ExecStart) plus WEB_ROOT
   directories you name, and files that mention the HGAIM socket or "hgaim";
2. in those files, the lines that decide what reaches the model: socket path, session key,
   history / transcript handling, mode (raw/guarded/hybrid), interface language, caching of
   replies, and the memory / API notice text;
3. optionally (--probe) a few questions over the socket with fresh session keys, to separate
   "the service repeats itself" from "the website sends the same thing / shares one session".

It changes nothing: no file is written outside its output directory, no service is touched.
Secrets are masked in the snippets (key/token/password assignments, long hex/base64 strings,
IP addresses, e-mail addresses, *.ts.net / *.local names); read the result before sharing it.

  python3 deploy/pi/web_diag.py [--root DIR ...] [--probe] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import socket
import subprocess
import tarfile
import time
from pathlib import Path

SKIP_DIRS = {"node_modules", ".git", "venv", ".venv", "__pycache__", "dist", "build", ".next", ".cache", "site-packages",
             "vendor", "coverage", ".npm", "models", "checkpoints"}
CODE_EXT = {".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".py", ".php", ".html", ".htm", ".vue", ".svelte", ".json",
            ".go", ".rb", ".sh", ".env.example", ".yml", ".yaml", ".toml", ".ini", ".conf"}
MAX_FILE = 1_500_000
CATEGORIES = {
    "socket": r"hgaim\.sock|HGAIM_SOCKET|socketPath|createConnection|AF_UNIX|net\.connect|unix:|\.sock\b",
    "session": r"session_id|sessionId|conversation_id|conversationId|chat_id|chatId|[\"']?\bsession[\"']?\s*[:=]|user_id",
    "history": r"history|transcript|messages\s*[:=\[]|context\s*[:=]|previous|prev(ious)?Messages|\.join\(\s*[\"']\\n",
    "mode": r"[\"'](raw|guarded|hybrid)[\"']|\bmode\b",
    "lang": r"\blang\b|locale|ui_lang|language",
    "cache": r"cache|memo|lastReply|last_reply|lastAnswer|lru|Map\(\)|dedup",
    "stream": r"stream|delta",
    "notice": r"기억|memory|remember|저장되지|30분|API",
    "reset": r"reset|new_chat|newChat|새 대화",
}
SECRET_PATTERNS = [
    (re.compile(r"(?i)((api[_-]?key|token|secret|passw(or)?d|auth|bearer|cookie|private[_-]?key)\s*[\"']?\s*[:=]\s*)([^\s,;]+)"), r"\1<masked>"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+"), "Bearer <masked>"),
    (re.compile(r"\b[A-Fa-f0-9]{24,}\b"), "<hex>"),
    (re.compile(r"\b[A-Za-z0-9+/_\-]{32,}={0,2}"), "<b64>"),
    (re.compile(r"\b\d{1,3}(\.\d{1,3}){3}\b"), "<ip>"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "<email>"),
    (re.compile(r"\b[\w-]+(\.[\w-]+)*\.(ts\.net|local|lan|internal)\b"), "<host>"),
    (re.compile(r"https?://[^\s\"'`]+"), "<url>"),
]


def mask(s: str) -> str:
    for rx, rep in SECRET_PATTERNS:
        s = rx.sub(rep, s)
    return s


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def socket_path() -> str:
    for line in Path("/etc/hgaim-v11.conf").read_text(errors="replace").splitlines() if Path("/etc/hgaim-v11.conf").exists() else []:
        m = re.match(r"\s*HGAIM_SOCKET\s*=\s*(\S+)", line)
        if m:
            return m.group(1).strip("\"'")
    ex = sh(["systemctl", "show", "-p", "ExecStart", "--value", "hgaim-v11"])
    m = re.search(r"--socket\s+(\S+)", ex)
    return m.group(1) if m else "/tmp/hgaim.sock"


def service_roots() -> list[dict]:
    """Running services that look like a web app (node, python, php, ...), except hgaim itself."""
    out = []
    units = sh(["systemctl", "list-units", "--type=service", "--state=running", "--no-legend", "--plain"]).split("\n")
    for line in units:
        unit = line.split(" ")[0]
        if not unit.endswith(".service") or unit.startswith(("hgaim-v11", "systemd-", "dbus", "ssh", "cron", "getty")):
            continue
        props = sh(["systemctl", "show", unit, "-p", "WorkingDirectory", "-p", "ExecStart", "-p", "User"])
        wd = re.search(r"^WorkingDirectory=(.*)$", props, re.M)
        ex = re.search(r"argv\[\]=([^;]*)", props)
        exe = ex.group(1).strip() if ex else ""
        if not re.search(r"node|npm|python|gunicorn|uvicorn|php|deno|bun|flask|next|express", exe):
            continue
        cands = [wd.group(1).strip()] if wd and wd.group(1).strip() not in ("", "/", "!") else []
        cands += [p for p in exe.split() if p.startswith("/") and not p.startswith(("/usr/", "/bin/"))]
        for c in cands:
            p = Path(c)
            root = p if p.is_dir() else p.parent
            if root.is_dir() and str(root) not in ("/", "/tmp"):
                out.append({"unit": unit, "root": str(root), "exec": mask(exe)[:200]})
    return out


def walk(root: Path, limit: int = 6000):
    n = 0
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in SKIP_DIRS and not d.startswith(".hgaim-patch-backup")]
        if dp.count(os.sep) - str(root).count(os.sep) > 6:
            dns[:] = []
        for fn in fns:
            p = Path(dp) / fn
            if p.suffix.lower() in CODE_EXT or fn in (".env.example", "Procfile"):
                try:
                    if p.stat().st_size <= MAX_FILE:
                        yield p
                        n += 1
                except OSError:
                    continue
            if n >= limit:
                return


def scan(roots: list[Path], sock: str) -> dict:
    relevant_rx = re.compile(r"hgaim|HGAIM|hgai11|" + re.escape(sock), re.I)
    cats = {k: re.compile(v) for k, v in CATEGORIES.items()}
    files = []
    for ri, root in enumerate(roots):
        for p in walk(root):
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if not relevant_rx.search(text):
                continue
            hits = {}
            for i, line in enumerate(text.splitlines(), 1):
                if len(line) > 400:
                    line = line[:400]
                for k, rx in cats.items():
                    if rx.search(line):
                        hits.setdefault(k, []).append({"line": i, "code": mask(line.strip())[:200]})
            files.append({"root": f"ROOT{ri}", "file": str(p.relative_to(root)), "bytes": p.stat().st_size,
                          "mtime": time.strftime("%Y-%m-%d", time.localtime(p.stat().st_mtime)),
                          "hits": {k: v[:25] for k, v in hits.items()}, "counts": {k: len(v) for k, v in hits.items()}})
    return {"files": files}


def ask(sock: str, obj: dict, timeout: float = 40.0) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    t = time.monotonic()
    try:
        s.connect(sock)
        s.sendall(json.dumps(obj, ensure_ascii=False).encode() + b"\n")
        s.shutdown(socket.SHUT_WR)
        buf = b""
        while True:
            d = s.recv(65536)
            if not d:
                break
            buf += d
        r = json.loads(buf.decode("utf-8", errors="replace") or "{}")
        return {"reply": r.get("reply", ""), "source": r.get("source"), "seconds": round(time.monotonic() - t, 2)}
    except (OSError, ValueError) as e:
        return {"error": type(e).__name__, "seconds": round(time.monotonic() - t, 2)}
    finally:
        s.close()


def probe(sock: str, modes: list[str], lang: str) -> dict:
    """Fixed questions (no user data) with fresh session keys; one request at a time."""
    conv = ["Afgwv", "안녕", "고양이는 왜 상자를 좋아해?", "너는 누구야?", "Afgwv", "오늘 기분 어때?"]
    out = {"conversation": conv, "runs": {}}
    for mode in modes:
        key = "webdiag-" + secrets.token_hex(4)
        rows = []
        for q in conv:
            rows.append({"q": q} | ask(sock, {"message": q, "session": key, "mode": mode, "lang": lang}))
            time.sleep(0.5)
        fresh = []
        for q in conv[:4]:
            fresh.append({"q": q} | ask(sock, {"message": q, "mode": mode, "lang": lang}))
            time.sleep(0.5)
        ask(sock, {"cmd": "reset", "session": key}, timeout=10)
        same = sum(1 for a, b in zip(rows, rows[1:]) if a.get("reply") and a.get("reply") == b.get("reply") and a["q"] != b["q"])
        out["runs"][mode] = {"with_session": rows, "stateless": fresh, "identical_to_previous_turn": same}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", default=[], help="website code directory (repeatable); also WEB_ROOT")
    ap.add_argument("--socket", help="HGAIM socket path (default: from /etc/hgaim-v11.conf or the service)")
    ap.add_argument("--probe", action="store_true", help="also ask a few fixed questions over the socket")
    ap.add_argument("--modes", default="hybrid,raw")
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--out", default=f"/tmp/hgaim-webdiag-{time.strftime('%Y%m%d-%H%M%S')}")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    sock = a.socket or socket_path()
    svc = service_roots()
    roots = [Path(r) for r in a.root + [x for x in (os.environ.get("WEB_ROOT") or "").split(":") if x]]
    roots += [Path(s["root"]) for s in svc]
    for extra in ("/var/www", "/srv"):
        if Path(extra).is_dir():
            roots.append(Path(extra))
    seen, uniq = set(), []
    for r in roots:
        rr = r.resolve() if r.exists() else None
        if rr and rr not in seen and not any(str(rr).startswith(str(s) + os.sep) for s in seen):
            seen.add(rr)
            uniq.append(rr)
    report = {"socket": sock, "socket_exists": Path(sock).exists(), "services": svc,
              "roots": {f"ROOT{i}": str(r) for i, r in enumerate(uniq)}}
    report |= scan(uniq, sock)
    report["summary"] = {
        "files_mentioning_hgaim": len(report["files"]),
        "files_with_session_key": sum(1 for f in report["files"] if f["counts"].get("session")),
        "files_with_history": sum(1 for f in report["files"] if f["counts"].get("history")),
        "files_with_reply_cache": sum(1 for f in report["files"] if f["counts"].get("cache")),
        "files_sending_lang": sum(1 for f in report["files"] if f["counts"].get("lang")),
    }
    if a.probe:
        if not report["socket_exists"]:
            report["probe"] = {"error": "socket not found"}
        else:
            report["probe"] = probe(sock, [m for m in a.modes.split(",") if m in ("raw", "guarded", "hybrid")], a.lang)
    (out / "web_diag.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    lines = [f"socket: {sock} (exists: {report['socket_exists']})", f"roots: {report['roots']}",
             f"services: {[s['unit'] for s in svc]}", f"summary: {report['summary']}", ""]
    for f in report["files"]:
        lines.append(f"== {f['root']}/{f['file']}  ({f['bytes']} B, {f['mtime']})  {f['counts']}")
        for k in ("socket", "session", "history", "cache", "mode", "lang", "reset", "notice"):
            for h in f["hits"].get(k, [])[:8]:
                lines.append(f"   {k:8} L{h['line']}: {h['code']}")
    if a.probe and "runs" in report.get("probe", {}):
        lines.append("")
        for mode, r in report["probe"]["runs"].items():
            lines.append(f"-- probe {mode}: identical to previous turn = {r['identical_to_previous_turn']}")
            for row in r["with_session"]:
                lines.append(f"   [session] {row['q']} -> {str(row.get('reply', row.get('error')))[:120]}")
            for row in r["stateless"]:
                lines.append(f"   [no key ] {row['q']} -> {str(row.get('reply', row.get('error')))[:120]}")
    (out / "web_diag.txt").write_text("\n".join(lines) + "\n")
    tgz = str(out) + ".tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(out, arcname=out.name)
    os.chmod(tgz, 0o600)
    print("\n".join(lines[:60]))
    print(f"\n[web_diag] written: {out}/web_diag.txt and {tgz}; nothing was changed. Read it before sharing.")


if __name__ == "__main__":
    main()
