"""Opt-in request audit for the socket server: the SHAPE of what the website sends, no content.

Turned on with HGAI_REQUEST_AUDIT=/path/file.jsonl (off when unset). One JSON line per request:
field names (never values), message length and line count, whether the message looks like a
pasted transcript ("user: ... / assistant: ..." lines), lengths of list-valued fields (history /
messages arrays), whether a session key was sent and a salted hash of it (so one can see whether
every visitor shares one key), mode, interface language, stream flag, and whether the reply
equals the previous reply in the same session or overall (salted hashes; the salt lives only in
memory, so hashes cannot be matched to text and change on every restart). The reply source
(neural / fast route / fallback) and time come from the server's own note.

No message text, reply text, session key or address is written. The file is created 0600 and
the audit stops by itself at HGAI_REQUEST_AUDIT_MAX_MB (default 5).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time

ROLE_LINE = re.compile(r"^\s*(user|assistant|system|human|ai|bot|hgaim|hgai|me|you|사용자|나|고양이|냥이|q|a)\s*[:：]",
                       re.I | re.M)


class RequestAudit:
    def __init__(self, path: str, max_mb: float = 5.0):
        self.path, self.max_bytes = path, int(max_mb * 1024 * 1024)
        self.salt = secrets.token_bytes(16)
        self.lock = threading.Lock()
        self.prev_reply: dict[str, str] = {}
        self.prev_prompt: dict[str, str] = {}
        self.last_reply = None
        self.stopped = False
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        os.close(fd)

    @classmethod
    def from_env(cls):
        p = os.environ.get("HGAI_REQUEST_AUDIT")
        if not p:
            return None
        try:
            return cls(p, float(os.environ.get("HGAI_REQUEST_AUDIT_MAX_MB") or 5))
        except (OSError, ValueError):
            return None

    def _h(self, s: str) -> str:
        return hmac.new(self.salt, s.encode("utf-8", "replace"), hashlib.sha256).hexdigest()[:10]

    def record(self, *, framing, kind, text, session, control, obj, reply, note=None):
        if self.stopped:
            return
        obj = obj if isinstance(obj, dict) else {}
        skey = self._h("s:" + session) if session else None
        rh = self._h("r:" + (reply or "").strip()) if reply is not None else None
        ph = self._h("p:" + (text or "").strip())
        k = skey or "-"
        rec = {"t": int(time.time()), "framing": framing, "kind": kind, "control": control,
               "fields": sorted(str(x)[:32] for x in obj)[:40],
               "list_fields": {str(x)[:32]: len(v) for x, v in obj.items() if isinstance(v, list)},
               "msg_chars": len(text or ""), "msg_lines": (text or "").count("\n") + 1 if text else 0,
               "msg_role_lines": len(ROLE_LINE.findall(text or "")),
               "session": skey, "mode": obj.get("mode") if isinstance(obj.get("mode"), str) else None,
               "lang": next((str(obj[x])[:12] for x in ("lang", "locale", "ui_lang", "language") if obj.get(x)), None),
               "stream": obj.get("stream") is True,
               "same_prompt_as_prev_in_session": self.prev_prompt.get(k) == ph,
               "same_reply_as_prev_in_session": rh is not None and self.prev_reply.get(k) == rh,
               "same_reply_as_prev_any": rh is not None and self.last_reply == rh,
               "reply_chars": len(reply or "")}
        if note:
            rec |= {x: note.get(x) for x in ("route", "source", "seconds", "finish_reason") if note.get(x) is not None}
        with self.lock:
            if rh is not None:
                self.prev_reply[k], self.last_reply = rh, rh
            self.prev_prompt[k] = ph
            if len(self.prev_reply) > 512:
                self.prev_reply.clear()
                self.prev_prompt.clear()
            try:
                if os.path.getsize(self.path) > self.max_bytes:
                    self.stopped = True
                    return
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except OSError:
                self.stopped = True
