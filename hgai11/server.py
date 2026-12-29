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

Streaming (JSON only): {"prompt": "Hello", "mode": "hybrid" | "raw" | "guarded", "stream": true}
is answered with JSON lines (each one length-prefixed under length framing):
  {"delta": "Hello", "done": false, "source": "neural", ...}
  {"done": true, "reply": "Hello there!", "finish_reason": "stop", ...}
Hybrid (the default mode) streams only validated text: the finished, checked reply
sentence by sentence ("buffered": true). Raw streams the model's tokens as they are
generated ("validated": false); it is experimental and unchecked. The done line holds
the authoritative full reply; concatenated deltas equal it.

JSON requests may carry a session key (session_id / conversation_id / chat_id / user_id /
author_id / channel_id / session); each key keeps its own conversation history in memory
only (never written to disk), bounded to the last 8 turns, and dropped after `session_ttl`
idle seconds or when more than `max_sessions` are open (least recently used first). A
request WITHOUT a key is answered statelessly: no history from or for anyone else (the
website and the plain-text v10 framing send none, so visitors never see each other's
conversation). `--shared-default-session` restores the old shared "_default" history.
Control messages: {"cmd": "ping"} / {"cmd": "info"} / {"cmd": "reset"} / {"cmd": "new_chat"}.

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
SESSION_KEYS = ("session", "session_id", "conversation_id", "chat_id", "user", "user_id", "author", "author_id",
                "channel", "channel_id")
REPLY_KEYS = ("reply", "response", "answer", "text")
ID_KEYS = ("id", "request_id", "nonce", "session_id", "conversation_id")
# The website accepts messages up to 65,536 characters (up to 4 bytes each in UTF-8).
MAX_TEXT_CHARS = 65536
MAX_REQUEST = 4 * MAX_TEXT_CHARS + 4096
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
        text = next((str(obj[k]) for k in TEXT_KEYS if isinstance(obj.get(k), (str, int, float))), "")[:MAX_TEXT_CHARS]
        session = next((str(obj[k]) for k in SESSION_KEYS if obj.get(k) not in (None, "")), None)
        if control in ("chat", "message", "ask", "reply"):
            control = None
        return framing, "json", text, session, control, obj
    return framing, "text", s, None, None, None


_LOCALE = {"ko": "ko", "en": "en", "ja": "ja", "ru": "ru", "es": "es", "pt": "pt", "zh-hans": "zh-Hans", "zh-hant": "zh-Hant",
           "zh-cn": "zh-Hans", "zh-sg": "zh-Hans", "zh": "zh-Hans", "zh-tw": "zh-Hant", "zh-hk": "zh-Hant", "zh-mo": "zh-Hant"}


def lang_hint_of(obj) -> str | None:
    """The client's interface language ("lang", "locale", "ui_lang": "pt-BR", "zh-TW", ...) as one of
    LANGS, or None. Only a default: a message in a clear language is answered in that language."""
    if not isinstance(obj, dict):
        return None
    v = next((obj[k] for k in ("lang", "locale", "ui_lang", "language") if isinstance(obj.get(k), str)), None)
    if not v:
        return None
    v = v.strip().replace("_", "-").lower()
    return _LOCALE.get(v) or _LOCALE.get(v[:7]) or _LOCALE.get(v.split("-")[0] if not v.startswith("zh") else v[:5]) \
        or _LOCALE.get(v.split("-")[0])


def encode_reply(framing: str, kind: str, reply: str, request_obj=None, extra=None) -> bytes:
    if kind == "json":
        out = {k: reply for k in REPLY_KEYS}
        out["ok"] = True
        for k in ID_KEYS:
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
    """One engine, many conversations: swap history in and out per session key.
    Called only while the server holds the model lock (one request at a time)."""

    ANON = None  # a request without a session key: stateless

    def __init__(self, engine, max_sessions=64, ttl=1800.0, shared_default=False):
        self.engine = engine
        self.max = max_sessions
        self.ttl = float(ttl or 0)
        self.shared_default = shared_default
        self.states: OrderedDict[str, dict] = OrderedDict()
        self.active = None
        self.expired = 0

    def _save(self):
        if self.active is self.ANON:
            return  # stateless requests leave nothing behind
        e = self.engine
        self.states[self.active] = {"history": list(e.history), "user_name": e.user_name,
                                    "v10_history": list(e.v10.history), "v10_user": getattr(e.v10, "user_name", None),
                                    "last_lang": e.last_lang, "context_excluded": list(e.context_excluded),
                                    # requests that last for the conversation: tone and answer language
                                    "plain_tone": bool(getattr(e, "plain_tone", False)),
                                    "output_lang": getattr(e, "output_lang", None),
                                    "seen": time.monotonic()}
        self.states.move_to_end(self.active)
        while len(self.states) > self.max:
            self.states.popitem(last=False)

    def _expire(self):
        if not self.ttl:
            return
        now = time.monotonic()
        for k in [k for k, st in self.states.items() if now - st["seen"] > self.ttl]:
            del self.states[k]
            self.expired += 1

    def switch(self, key):
        key = key or ("_default" if self.shared_default else self.ANON)
        if key == self.active and key is not self.ANON:
            return
        # The active conversation was stored by done() right after its last request.
        self._expire()
        st = self.states.get(key) if key is not self.ANON else None
        e = self.engine
        e.history = list(st["history"]) if st else []
        e.user_name = st["user_name"] if st else None
        e.v10.history = list(st["v10_history"]) if st else []
        if st and st["v10_user"]:
            e.v10.user_name = st["v10_user"]
        elif hasattr(e.v10, "user_name"):
            del e.v10.user_name
        e.last_lang = st.get("last_lang") if st else None
        e.context_excluded = list(st.get("context_excluded", [])) if st else []
        e.plain_tone = bool(st.get("plain_tone")) if st else False
        e.output_lang = st.get("output_lang") if st else None
        self.active = key

    def done(self):
        """After each request: store the active session now (TTL counts from here)."""
        if self.active is not self.ANON:
            self._save()

    def reset(self, key):
        self.switch(key)
        self.engine.reset()
        if self.active is not self.ANON:
            self.states.pop(self.active, None)

    def snapshot(self):
        return {"open": len(self.states), "max": self.max, "ttl_s": self.ttl, "expired": self.expired,
                "shared_default": self.shared_default}


class HGAIServer:
    def __init__(self, engine, socket_path, keep_alive=False, idle=0.3, socket_mode=0o660, temperature=0.7,
                 soft_memory_mb=0, log=print, request_timeout=0.0, read_timeout=10.0, session_ttl=1800.0,
                 max_sessions=64, shared_default_session=False):
        """request_timeout: seconds from receiving a request to sending its reply. The
        model only gets what is left after the queue wait (minus the fallback reserve);
        a request that cannot get the model in time is answered by the fast routes or
        with a short "busy" reply. 0 disables the bound (tests, offline tools)."""
        self.engine = engine
        self.sessions = SessionStore(engine, max_sessions=max_sessions, ttl=session_ttl,
                                     shared_default=shared_default_session)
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
        from .audit import RequestAudit
        self.audit = RequestAudit.from_env()     # HGAI_REQUEST_AUDIT: request shapes only, off by default
        self._stop = threading.Event()
        self.sock = None

    # -- request handling
    def handle_text(self, text, session=None, control=None, received=None, mode="hybrid", on_delta=None,
                    cancel=None, max_new_tokens=None, lang_hint=None):
        """-> (reply, extra). on_delta(text, source, validated) streams the reply (see the
        module doc); without it the reply comes back whole, as before."""
        received = received if received is not None else time.monotonic()
        m = str(mode or "").lower()
        mode = ("raw" if m in ("raw", "raw-neural", "neural") else
                "guarded" if m in ("guarded", "guarded-neural") else "hybrid")
        if control in ("ping", "health", "healthcheck"):
            return "pong", {"status": "ok"}
        if control == "info":
            # No model lock: info must answer even while a reply is being generated.
            info = self.engine.info() | {"stats": self.stats, "rss_mb": rss_mb(), "peak_rss_mb": peak_rss_mb(),
                                         "sessions": self.sessions.snapshot(),
                                         "request_timeout": self.request_timeout,
                                         "soft_memory_mb": self.soft_memory_mb, "busy": self.lock.locked()}
            return json.dumps(info, ensure_ascii=False), {"info": info}
        deadline = received + self.request_timeout if self.request_timeout > 0 else None
        if not self.lock.acquire(blocking=False):
            # Another request holds the model. Greetings, arithmetic and identity are
            # answered right away (stateless); anything else waits, but only as long as
            # its own deadline allows.
            if control is None and mode == "hybrid":
                quick = self._quick(text, received)
                if quick is not None:
                    return self._emit_whole(quick, on_delta)
            wait = -1 if deadline is None else max(0.0, deadline - time.monotonic() - self.engine.fallback_reserve)
            if not self.lock.acquire(timeout=wait):
                return self._emit_whole(self._busy(text, received), on_delta)
        try:
            if control in ("reset", "new_chat", "new", "clear"):
                self.sessions.reset(session)
                return "기억을 정리했다냥", {"reset": True}
            self.sessions.switch(session)
            if lang_hint and not self.engine.last_lang:
                # first message of a conversation: the interface language decides inputs that
                # carry no language of their own ("vywzwgr", "<p>", "?"), as an earlier turn would
                self.engine.last_lang = lang_hint
            tr = {}
            sent = []

            def delta(d):
                sent.append(d)
                if on_delta is not None:
                    on_delta(d, "neural" if mode == "raw" else tr.get("source"), mode != "raw")
            try:
                reply = self.engine.reply(text, temperature=self.temperature, trace=tr, deadline=deadline, mode=mode,
                                          on_delta=delta if on_delta is not None else None, cancel=cancel,
                                          max_new_tokens=max_new_tokens)
            except Exception as exc:  # never drop the bot's request
                self.stats["errors"] += 1
                self.log(f"error: {exc!r}")
                reply = "앗, 잠깐 생각이 꼬였다냥. 다시 말해줄래냥?"
                tr["route"] = "error"
            if not (reply or "").strip():  # never send an empty reply
                self.stats["errors"] += 1
                reply = "음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥?"
                tr["route"] = "error-empty"
            if on_delta is not None and "".join(sent) != reply:
                # The streamed text and the final reply differ (error replacement, a
                # detokenizer resync): send what is missing when it extends the stream;
                # the done line always carries the full reply.
                done = "".join(sent)
                if reply.startswith(done) and reply[len(done):]:
                    on_delta(reply[len(done):], tr.get("source"), mode != "raw")
            self.sessions.done()
            self.stats["requests"] += 1
            self.stats["neural" if tr.get("route", "").startswith("neural") else "fallbacks"] += 1
            self._note(tr, received)
            self._memory_guard()
            extra = {"route": tr.get("route"), "source": tr.get("source"), "seconds": tr.get("seconds"),
                     "mode": mode, "finish_reason": tr.get("finish_reason", "stop")}
            if mode == "guarded":
                extra["validated"] = tr.get("validated", False)
                extra["attempts"] = [{k: a[k] for k in ("temperature", "finish_reason", "rejected", "seconds")}
                                     for a in tr.get("attempts", [])]
            for k in ("fallback_reason", "checks"):
                if tr.get(k):
                    extra[k] = tr[k]
            return reply, extra
        finally:
            self.lock.release()

    @staticmethod
    def _emit_whole(result, on_delta):
        reply, extra = result
        extra = dict(extra, mode="hybrid", finish_reason="stop")
        if on_delta is not None and reply:
            on_delta(reply, extra.get("source"), True)
        return reply, extra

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
        if tr.get("finish_reason"):
            item["finish_reason"] = tr["finish_reason"]
        if tr.get("mode") and tr["mode"] != "hybrid":
            item["mode"] = tr["mode"]
        if sec > self.request_timeout > 0:
            self.stats["overruns"] = self.stats.get("overruns", 0) + 1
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
                if kind == "json" and obj.get("stream") is True and control is None:
                    reply = self._stream(conn, framing, text, session, obj, received)
                else:
                    reply, extra = self.handle_text(text, session, control, received=received,
                                                    mode=(obj or {}).get("mode") or "hybrid",
                                                    max_new_tokens=self._max_tokens(obj), lang_hint=lang_hint_of(obj))
                    conn.sendall(encode_reply(framing, kind, reply, obj, extra if kind == "json" else None))
                if self.audit is not None and control not in ("ping", "health", "healthcheck", "info"):
                    self.audit.record(framing=framing, kind=kind, text=text, session=session, control=control, obj=obj,
                                      reply=reply, note=(self.stats["last"] or [None])[-1])
                if eof or not (self.keep_alive and framing in ("line", "length")):
                    return
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _max_tokens(self, obj):
        """A request may ask for fewer new tokens than the server's limit, never more."""
        try:
            n = int((obj or {}).get("max_tokens") or (obj or {}).get("max_new_tokens") or 0)
        except (TypeError, ValueError):
            return None
        return max(1, min(n, self.engine.max_new_tokens)) if n > 0 else None

    def _stream(self, conn, framing, text, session, obj, received):
        ids = {k: obj[k] for k in ID_KEYS if k in obj}
        state = {"gone": False, "checked": 0.0}

        def send(event):
            if state["gone"]:
                return
            body = json.dumps(ids | event, ensure_ascii=False).encode() + b"\n"
            if framing == "length":
                body = struct.pack(">I", len(body)) + body
            try:
                conn.sendall(body)
            except OSError:
                state["gone"] = True

        def cancel():
            """True once the client has gone (send failed or the socket hung up)."""
            if state["gone"]:
                return True
            now = time.monotonic()
            if now - state["checked"] >= 0.2:
                state["checked"] = now
                try:
                    import select
                    p = select.poll()
                    p.register(conn, select.POLLHUP | select.POLLERR)
                    if p.poll(0):
                        state["gone"] = True
                except (OSError, ValueError):
                    pass
            return state["gone"]

        def on_delta(d, source, validated):
            if d:
                send({"delta": d, "done": False, "source": source or "fallback", "validated": bool(validated),
                      "buffered": bool(validated)})

        reply, extra = self.handle_text(text, session, None, received=received, mode=obj.get("mode") or "hybrid",
                                        on_delta=on_delta, cancel=cancel, max_new_tokens=self._max_tokens(obj),
                                        lang_hint=lang_hint_of(obj))
        if state["gone"]:
            self.stats["cancelled"] = self.stats.get("cancelled", 0) + 1
            return None
        send({"done": True, "ok": True, **{k: reply for k in REPLY_KEYS}, **extra})
        return reply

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
