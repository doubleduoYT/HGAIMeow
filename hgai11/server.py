"""Unix-socket server for HGAI v11, a drop-in for the v10 `run_hgai.py --serve`.

The v10 server on the Raspberry Pi is a local customization that is not in
this repository, so this server accepts every framing a small bot client
commonly uses and answers in the same framing it was asked in:

  plain text      "안녕"                     -> "안녕이다냥!"            (no newline added)
  line            "안녕\\n"                   -> "안녕이다냥!\\n"
  JSON            {"message": "안녕", ...}    -> {"reply": ..., "response": ..., "answer": ..., "text": ..., "ok": true}
  length prefix   4-byte big-endian length + payload (plain or JSON inside)

A request ends at a newline, at EOF (client shut down its write side) or
after `idle` seconds without new bytes. By default the connection is closed
after the reply (one request per connection); `--keep-alive` serves several
newline-delimited requests on one connection.

JSON requests may carry a session key (user / user_id / author_id /
channel_id / session); each key keeps its own conversation history. Control
messages: {"cmd": "ping"} / {"cmd": "info"} / {"cmd": "reset"}.

Verify against the live v10 socket before switching:
    python scripts/hgaim_socket_probe.py compare --a /path/v10.sock --b /path/v11.sock
"""
from __future__ import annotations

import ctypes
import gc
import json
import os
import resource
import socket
import struct
import threading
import time
from collections import OrderedDict
from pathlib import Path

TEXT_KEYS = ("message", "text", "prompt", "content", "query", "q", "input", "question", "msg")
SESSION_KEYS = ("session", "session_id", "user", "user_id", "author", "author_id", "channel", "channel_id")
REPLY_KEYS = ("reply", "response", "answer", "text")
MAX_REQUEST = 64 * 1024
BUSY = {"ko": "지금 다른 질문에 답하는 중이라 조금 바쁘다냥. 잠시 후에 다시 물어봐줄래냥?",
        "en": "I'm answering another question right now, meow. Could you ask again in a moment?"}


def parse_request(raw: bytes):
    """-> (framing, kind, text, session, control, request_obj)."""
    framing = "plain"
    if len(raw) >= 4 and raw[0] == 0 and struct.unpack(">I", raw[:4])[0] == len(raw) - 4:
        framing, raw = "length", raw[4:]
    elif raw.endswith(b"\n"):
        framing = "line"
    s = raw.decode("utf-8", errors="replace").strip()
    obj = None
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            obj = None
    if isinstance(obj, dict):
        control = str(obj.get("cmd") or obj.get("command") or obj.get("type") or "").lower() or None
        text = next((str(obj[k]) for k in TEXT_KEYS if isinstance(obj.get(k), (str, int, float))), "")
        session = next((str(obj[k]) for k in SESSION_KEYS if obj.get(k) not in (None, "")), None)
        if control in ("chat", "message", "ask", "reply"):
            control = None
        return framing, "json", text, session, control, obj
    return framing, "text", s, None, None, None


def encode_reply(framing: str, kind: str, reply: str, request_obj=None, extra=None) -> bytes:
    if kind == "json":
        out = {k: reply for k in REPLY_KEYS}
        out["ok"] = True
        for k in ("id", "request_id", "nonce"):
            if request_obj and k in request_obj:
                out[k] = request_obj[k]
        out.update(extra or {})
        body = json.dumps(out, ensure_ascii=False).encode()
    else:
        body = reply.encode()
    if framing == "length":
        return struct.pack(">I", len(body)) + body
    if framing == "line":
        return body + b"\n"
    return body


class SessionStore:
    """One engine, many conversations: swap history in and out per session key."""

    def __init__(self, engine, max_sessions=64):
        self.engine = engine
        self.max = max_sessions
        self.states: OrderedDict[str, dict] = OrderedDict()
        self.active = None

    def _save(self):
        e = self.engine
        self.states[self.active] = {"history": list(e.history), "user_name": e.user_name,
                                    "v10_history": list(e.v10.history), "v10_user": getattr(e.v10, "user_name", None)}
        self.states.move_to_end(self.active)
        while len(self.states) > self.max:
            self.states.popitem(last=False)

    def switch(self, key):
        key = key or "_default"
        if key == self.active:
            return
        if self.active is not None:
            self._save()
        st = self.states.get(key)
        e = self.engine
        e.history = list(st["history"]) if st else []
        e.user_name = st["user_name"] if st else None
        e.v10.history = list(st["v10_history"]) if st else []
        if st and st["v10_user"]:
            e.v10.user_name = st["v10_user"]
        elif hasattr(e.v10, "user_name"):
            del e.v10.user_name
        self.active = key

    def reset(self, key):
        self.switch(key)
        self.engine.reset()


class HGAIServer:
    def __init__(self, engine, socket_path, keep_alive=False, idle=0.3, socket_mode=0o660, temperature=0.7,
                 soft_memory_mb=0, log=print, request_timeout=0.0, read_timeout=10.0):
        """request_timeout: seconds from receiving a request to sending its reply. The
        model only gets what is left after the queue wait (minus the fallback reserve);
        a request that cannot get the model in time is answered by the fast routes or
        with a short "busy" reply. 0 disables the bound (tests, offline tools)."""
        self.engine = engine
        self.sessions = SessionStore(engine)
        self.path = Path(socket_path)
        self.keep_alive = keep_alive
        self.idle = idle
        self.mode = socket_mode
        self.temperature = temperature
        self.soft_memory_mb = soft_memory_mb
        self.lock = threading.Lock()
        self.log = log
        self.request_timeout = float(request_timeout or 0)
        self.read_timeout = float(read_timeout or 0)
        self.stats = {"requests": 0, "errors": 0, "fallbacks": 0, "neural": 0, "busy": 0, "quick": 0,
                      "memory_guard": 0, "started": time.time(), "max_seconds": 0.0, "last": []}
        self._guard_logged = 0.0
        self._stop = threading.Event()
        self.sock = None

    # -- request handling
    def handle_text(self, text, session=None, control=None, received=None):
        received = received if received is not None else time.monotonic()
        if control in ("ping", "health", "healthcheck"):
            return "pong", {"status": "ok"}
        if control == "info":
            # No model lock: info must answer even while a reply is being generated.
            info = self.engine.info() | {"stats": self.stats, "rss_mb": rss_mb(), "peak_rss_mb": peak_rss_mb(),
                                         "request_timeout": self.request_timeout,
                                         "soft_memory_mb": self.soft_memory_mb, "busy": self.lock.locked()}
            return json.dumps(info, ensure_ascii=False), {"info": info}
        deadline = received + self.request_timeout if self.request_timeout > 0 else None
        if not self.lock.acquire(blocking=False):
            # Another request holds the model. Greetings, arithmetic and identity are
            # answered right away (stateless); anything else waits, but only as long as
            # its own deadline allows.
            if control is None:
                quick = self._quick(text, received)
                if quick is not None:
                    return quick
            wait = -1 if deadline is None else max(0.0, deadline - time.monotonic() - self.engine.fallback_reserve)
            if not self.lock.acquire(timeout=wait):
                return self._busy(text, received)
        try:
            if control == "reset":
                self.sessions.reset(session)
                return "기억을 정리했다냥", {}
            self.sessions.switch(session)
            tr = {}
            try:
                reply = self.engine.reply(text, temperature=self.temperature, trace=tr, deadline=deadline)
            except Exception as exc:  # never drop the bot's request
                self.stats["errors"] += 1
                self.log(f"error: {exc!r}")
                reply = "앗, 잠깐 생각이 꼬였다냥. 다시 말해줄래냥?"
                tr["route"] = "error"
            if not (reply or "").strip():  # never send an empty reply
                self.stats["errors"] += 1
                reply = "음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥?"
                tr["route"] = "error-empty"
            self.stats["requests"] += 1
            self.stats["neural" if tr.get("route", "").startswith("neural") else "fallbacks"] += 1
            self._note(tr, received)
            self._memory_guard()
            return reply, {"route": tr.get("route"), "source": tr.get("source"), "seconds": tr.get("seconds")}
        finally:
            self.lock.release()

    def _quick(self, text, received):
        tr = {}
        try:
            reply = self.engine.quick_reply(text, trace=tr)
        except Exception as exc:  # noqa: BLE001
            self.log(f"error (quick): {exc!r}")
            reply = None
        if not reply:
            return None
        self.stats["quick"] += 1
        self._note(tr | {"route": tr.get("route", "rule") + "-quick"}, received)
        return reply, {"route": tr.get("route"), "source": tr.get("source"), "queued": True}

    def _busy(self, text, received):
        """The model stayed busy for the whole wait this request could afford."""
        quick = self._quick(text, received)
        if quick is not None:
            return quick
        tr = {}
        from hgai11.langs import query_lang
        try:
            tr["lang"] = query_lang(text)
        except Exception:  # noqa: BLE001
            pass
        self.stats["busy"] += 1
        lang = tr.get("lang")
        self._note({"route": "busy", "source": "fallback"}, received)
        return BUSY["en" if lang == "en" else "ko"], {"route": "busy", "source": "fallback", "queued": True}

    def _note(self, tr, received):
        sec = round(time.monotonic() - received, 3)
        self.stats["max_seconds"] = max(self.stats["max_seconds"], sec)
        item = {"route": tr.get("route"), "source": tr.get("source"), "seconds": sec}
        if tr.get("perf"):
            item["perf"] = tr["perf"]
        self.stats["last"] = (self.stats["last"] + [item])[-20:]

    def _memory_guard(self):
        """Above the soft RSS limit: drop other conversations, collect garbage and give
        freed heap back to the OS (malloc_trim). Logged when it starts and at most every
        10 minutes while it lasts. systemd MemoryMax stays the hard limit."""
        if not self.soft_memory_mb:
            return
        before = rss_mb()
        if before <= self.soft_memory_mb:
            if self._guard_logged:
                self.log(f"memory guard: rss {before:.0f} MB back under {self.soft_memory_mb} MB")
                self._guard_logged = 0.0
            return
        keep = self.sessions.active
        for k in list(self.sessions.states):
            if k != keep:
                del self.sessions.states[k]
        gc.collect()
        _malloc_trim()
        after = rss_mb()
        self.stats["memory_guard"] += 1
        now = time.monotonic()
        if not self._guard_logged or now - self._guard_logged > 600:
            self._guard_logged = now
            self.log(f"memory guard: rss {before:.0f} -> {after:.0f} MB (soft limit {self.soft_memory_mb} MB); "
                     f"sessions cleared, heap trimmed")

    def _read_request(self, conn, buf: bytes, first: bool = True):
        """Read one request. Returns (request_bytes, rest, eof). A client that connects
        and sends nothing is dropped after `read_timeout` (it cannot hold a thread
        forever); between keep-alive requests the connection may stay idle as before."""
        conn.settimeout((self.read_timeout or None) if first else None)
        while True:
            if len(buf) >= 4 and buf[0] == 0:
                need = 4 + struct.unpack(">I", buf[:4])[0]
                if len(buf) >= need:
                    return buf[:need], buf[need:], False
            elif b"\n" in buf:
                i = buf.index(b"\n") + 1
                return buf[:i], buf[i:], False
            if len(buf) > MAX_REQUEST:
                return buf, b"", False
            if buf:
                conn.settimeout(self.idle)
            try:
                chunk = conn.recv(65536)
            except socket.timeout:
                return buf, b"", not buf
            if not chunk:
                return buf, b"", True
            buf += chunk

    def handle_conn(self, conn):
        buf = b""
        first = True
        try:
            while True:
                req, buf, eof = self._read_request(conn, buf, first)
                first = False
                if not req.strip():
                    return
                received = time.monotonic()
                framing, kind, text, session, control, obj = parse_request(req)
                reply, extra = self.handle_text(text, session, control, received=received)
                conn.sendall(encode_reply(framing, kind, reply, obj, extra if kind == "json" else None))
                if eof or not (self.keep_alive and framing in ("line", "length")):
                    return
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    # -- lifecycle
    def bind(self):
        if self.path.exists() or self.path.is_symlink():
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(str(self.path))
                probe.close()
                raise RuntimeError(f"{self.path} is in use by another server (stop it first)")
            except (ConnectionRefusedError, FileNotFoundError):
                self.path.unlink(missing_ok=True)  # stale socket file
            except OSError:
                self.path.unlink(missing_ok=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(str(self.path))
        os.chmod(self.path, self.mode)
        self.sock.listen(16)

    def serve_forever(self, ready=None):
        if self.sock is None:
            self.bind()
        self.log(f"HGAI v11 serving on {self.path} ({json.dumps(self.engine.info(), ensure_ascii=False)})")
        _sd_notify("READY=1")
        if ready:
            ready.set()
        self.sock.settimeout(0.5)
        try:
            while not self._stop.is_set():
                try:
                    conn, _ = self.sock.accept()
                except socket.timeout:
                    _sd_notify("WATCHDOG=1")
                    continue
                threading.Thread(target=self.handle_conn, args=(conn,), daemon=True).start()
        finally:
            self.close()

    def stop(self):
        self._stop.set()

    def close(self):
        if self.sock:
            self.sock.close()
            self.sock = None
            self.path.unlink(missing_ok=True)


def rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def peak_rss_mb() -> float | None:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def _malloc_trim():
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _sd_notify(msg: str):
    """systemd Type=notify support without the systemd python package."""
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr:
        return
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.connect(addr)
            s.sendall(msg.encode())
    except OSError:
        pass


def request(path, message, fmt="plain", timeout=30.0, key="message", extra: dict | None = None,
            raise_on_timeout: bool = False) -> bytes:
    """Small client used by tests, the health check and the probe script.
    raise_on_timeout: raise TimeoutError instead of returning what arrived so far
    (the health check must tell "no answer in time" from "empty answer")."""
    if fmt == "json":
        payload = json.dumps({key: message} | (extra or {}), ensure_ascii=False).encode()
    else:
        payload = message.encode()
    if fmt == "line" or (fmt == "json-line"):
        payload = (json.dumps({key: message} | (extra or {}), ensure_ascii=False).encode() if fmt == "json-line"
                   else payload) + b"\n"
    if fmt == "length":
        payload = struct.pack(">I", len(payload)) + payload
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(path))
        s.sendall(payload)
        if fmt in ("plain", "json"):
            s.shutdown(socket.SHUT_WR)
        data = b""
        while True:
            try:
                chunk = s.recv(65536)
            except socket.timeout:
                if raise_on_timeout:
                    raise TimeoutError(f"no complete reply within {timeout:g}s ({len(data)} bytes received)")
                break
            if not chunk:
                break
            data += chunk
            if fmt in ("line", "json-line") and data.endswith(b"\n"):
                break
            if fmt == "length" and len(data) >= 4 and len(data) >= 4 + struct.unpack(">I", data[:4])[0]:
                break
    return data
