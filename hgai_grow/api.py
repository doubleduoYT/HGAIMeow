"""HGAI Grow HTTP API (WSGI, standard library only).

Public:
  GET    /grow/v1/consent                   consent text version and license
  POST   /grow/v1/submissions               submit (JSON); returns id + receipt
  GET    /grow/v1/submissions/<id>          status (header X-Grow-Receipt)
  DELETE /grow/v1/submissions/<id>          withdraw (header X-Grow-Receipt)
  GET    /grow/v1/stats                     public training statistics
  GET    /grow/                             contributor web page (hgai_grow/web/index.html)
Signed-in contributors (header X-HG-Account: token minted by the website backend, see account.py):
  POST   /grow/v1/submissions               (same, with the header) links the submission to the account
  GET    /grow/v1/me/submissions            contribution history: texts, review status, dataset versions
  DELETE /grow/v1/me/submissions/<id>       withdraw one contribution
  POST   /grow/v1/me/claim                  {"id", "receipt"}: link an anonymous submission to the account
  POST   /grow/v1/me/withdraw-consent       withdraw training consent for everything contributed
Moderators (Authorization: Bearer <token>; tokens configured as name:sha256 pairs):
  GET    /grow/v1/admin/queue?status=pending&kind=&limit=
  POST   /grow/v1/admin/submissions/<id>/decision   {"decision": "approved"|"rejected", "note", "edited"}
  POST   /grow/v1/admin/export              writes the next dataset version under the export directory

Run behind the existing reverse proxy, bound to localhost:
  HGAI_GROW_ADMIN_TOKENS="alice:<sha256 of token>" python -m hgai_grow.api --db grow.sqlite --export-dir grow_exports
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
from urllib.parse import parse_qs

from pathlib import Path

from . import account as hga
from .store import CONSENT_VERSION, DEFAULT_LICENSE, GrowError, Store

MAX_BODY = 32 * 1024
WEB = Path(__file__).with_name("web") / "index.html"
CONSENT = {
    "version": CONSENT_VERSION,
    "license": DEFAULT_LICENSE,
    "text": {
        "ko": "제출한 질문과 답변이 검토를 거쳐 HGAIM 학습 데이터로 쓰이는 데 동의합니다. 직접 쓴 글(또는 공유 권한이 있는 글)이며, "
              "개인정보를 넣지 않았습니다. 승인된 글은 CC BY 4.0으로 공개 데이터셋에 포함될 수 있고, 영수증으로 언제든 철회할 수 있습니다.",
        "en": "I agree that this question and answer may be used, after review, as HGAIM training data. I wrote it (or may share it) "
              "and it contains no personal information. Approved text may be published in a dataset under CC BY 4.0; "
              "I can withdraw it at any time with my receipt.",
    },
}


def _admins() -> dict:
    out = {}
    for pair in filter(None, (os.environ.get("HGAI_GROW_ADMIN_TOKENS") or "").split(",")):
        name, _, digest = pair.strip().partition(":")
        if name and re.fullmatch(r"[0-9a-f]{64}", digest):
            out[digest] = name
    return out


class App:
    def __init__(self, store: Store, export_dir: str, trust_proxy: bool = False, allowed_origin: str | None = None):
        self.store, self.export_dir = store, export_dir
        self.trust_proxy, self.allowed_origin = trust_proxy, allowed_origin

    def client(self, env) -> str:
        if self.trust_proxy and env.get("HTTP_X_FORWARDED_FOR"):
            return env["HTTP_X_FORWARDED_FOR"].split(",")[-1].strip()   # the hop our own proxy appended
        return env.get("REMOTE_ADDR", "?")

    def moderator(self, env) -> str:
        auth = env.get("HTTP_AUTHORIZATION", "")
        if not auth.startswith("Bearer "):
            raise GrowError("unauthorized", "moderator token required", 401)
        digest = hashlib.sha256(auth[7:].strip().encode()).hexdigest()
        for d, name in _admins().items():
            if hmac.compare_digest(d, digest):
                return name
        raise GrowError("unauthorized", "moderator token required", 401)

    def account(self, env, required: bool = True) -> str | None:
        """Salted account hash from a verified X-HG-Account token."""
        tok = env.get("HTTP_X_HG_ACCOUNT", "")
        if not tok and not required:
            return None
        return self.store.account_hash(hga.verify(tok, os.environ.get("HGAI_GROW_ACCOUNT_SECRET")))

    @staticmethod
    def body(env) -> dict:
        if not (env.get("CONTENT_TYPE") or "").startswith("application/json"):
            raise GrowError("bad_content_type", "send application/json", 415)
        try:
            n = int(env.get("CONTENT_LENGTH") or 0)
        except ValueError:
            n = 0
        if n > MAX_BODY:
            raise GrowError("too_large", "request body too large", 413)
        try:
            d = json.loads(env["wsgi.input"].read(n) or b"{}")
        except (ValueError, UnicodeDecodeError):
            raise GrowError("bad_json", "invalid JSON")
        if not isinstance(d, dict):
            raise GrowError("bad_json", "a JSON object is required")
        return d

    def route(self, env):
        m, path = env["REQUEST_METHOD"], env.get("PATH_INFO", "")
        qs = {k: v[-1] for k, v in parse_qs(env.get("QUERY_STRING", "")).items()}
        s = self.store
        if path == "/grow/v1/consent" and m == "GET":
            return 200, CONSENT
        if path == "/grow/v1/stats" and m == "GET":
            return 200, s.stats()
        if path == "/grow/v1/submissions" and m == "POST":
            return 201, s.submit(self.body(env), self.client(env), account=self.account(env, required=False))
        if path.startswith("/grow/v1/me/"):
            acc = self.account(env)
            if path == "/grow/v1/me/submissions" and m == "GET":
                return 200, s.my_submissions(acc)
            md = re.fullmatch(r"/grow/v1/me/submissions/(\d+)", path)
            if md and m == "DELETE":
                return 200, s.delete_mine(acc, int(md.group(1)))
            if path == "/grow/v1/me/claim" and m == "POST":
                b = self.body(env)
                try:
                    sid = int(b.get("id"))
                except (TypeError, ValueError):
                    raise GrowError("bad_request", "id is required")
                return 200, s.claim(acc, sid, str(b.get("receipt") or ""))
            if path == "/grow/v1/me/withdraw-consent" and m == "POST":
                b = self.body(env)
                if b.get("confirm") is not True:
                    raise GrowError("confirm_required", "send {\"confirm\": true}")
                return 200, s.withdraw_consent(acc)
        mm = re.fullmatch(r"/grow/v1/submissions/(\d+)", path)
        if mm and m in ("GET", "DELETE"):
            receipt = env.get("HTTP_X_GROW_RECEIPT", "")
            fn = s.status_of if m == "GET" else s.delete_own
            return 200, fn(int(mm.group(1)), receipt)
        if path.startswith("/grow/v1/admin/"):
            who = self.moderator(env)
            if path == "/grow/v1/admin/queue" and m == "GET":
                return 200, {"items": s.queue(qs.get("status", "pending"), min(200, int(qs.get("limit", 50))), qs.get("kind"))}
            md = re.fullmatch(r"/grow/v1/admin/submissions/(\d+)/decision", path)
            if md and m == "POST":
                b = self.body(env)
                return 200, s.decide(int(md.group(1)), b.get("decision"), who, str(b.get("note") or ""), b.get("edited"))
            if path == "/grow/v1/admin/export" and m == "POST":
                return 200, s.export(self.export_dir, who)
        raise GrowError("not_found", "no such endpoint", 404)

    @staticmethod
    def page(start_response):
        data = WEB.read_bytes()
        start_response("200 OK", [("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(data))),
                                  ("Cache-Control", "no-cache"), ("X-Content-Type-Options", "nosniff"),
                                  ("Referrer-Policy", "no-referrer"), ("X-Frame-Options", "DENY"),
                                  ("Content-Security-Policy", "default-src 'none'; script-src 'self' 'unsafe-inline'; "
                                   "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")])
        return [data]

    def preflight(self, env, start_response):
        """CORS preflight for a website on another origin: a JSON POST, a DELETE or the receipt
        header makes the browser ask first. Answered only for the configured origin; moderator
        routes additionally allow the Authorization header."""
        origin = env.get("HTTP_ORIGIN", "")
        if not self.allowed_origin or origin != self.allowed_origin:
            start_response("403 Forbidden", [("Content-Length", "0"), ("Cache-Control", "no-store")])
            return [b""]
        allow = "Content-Type, X-Grow-Receipt, X-HG-Account"
        if env.get("PATH_INFO", "").startswith("/grow/v1/admin/"):
            allow += ", Authorization"
        start_response("204 No Content", [("Access-Control-Allow-Origin", self.allowed_origin), ("Vary", "Origin"),
                                          ("Access-Control-Allow-Methods", "GET, POST, DELETE"),
                                          ("Access-Control-Allow-Headers", allow), ("Access-Control-Max-Age", "600"),
                                          ("Content-Length", "0"), ("Cache-Control", "no-store")])
        return [b""]

    def __call__(self, env, start_response):
        if env.get("REQUEST_METHOD") == "OPTIONS":
            return self.preflight(env, start_response)
        if env.get("PATH_INFO") in ("/grow", "/grow/") and env.get("REQUEST_METHOD") == "GET":
            return self.page(start_response)
        try:
            status, payload = self.route(env)
        except GrowError as e:
            status, payload = e.status, {"error": {"code": e.code, "message": str(e)}}
        except Exception:     # never leak internals
            status, payload = 500, {"error": {"code": "internal", "message": "internal error"}}
        data = json.dumps(payload, ensure_ascii=False).encode()
        headers = [("Content-Type", "application/json; charset=utf-8"), ("Content-Length", str(len(data))),
                   ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff")]
        if self.allowed_origin:
            headers += [("Access-Control-Allow-Origin", self.allowed_origin), ("Vary", "Origin")]
        reason = {200: "OK", 201: "Created", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found", 409: "Conflict",
                  413: "Payload Too Large", 415: "Unsupported Media Type", 429: "Too Many Requests", 500: "Internal Server Error"}
        start_response(f"{status} {reason.get(status, '')}", headers)
        return [data]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--trust-proxy", action="store_true", help="use the last X-Forwarded-For hop (only behind your own proxy)")
    ap.add_argument("--allowed-origin")
    a = ap.parse_args()
    from wsgiref.simple_server import make_server
    if not os.environ.get("HGAI_GROW_SALT"):
        raise SystemExit("set HGAI_GROW_SALT (a long random secret) so client hashes survive restarts")
    app = App(Store(a.db), a.export_dir, a.trust_proxy, a.allowed_origin)
    make_server(a.host, a.port, app).serve_forever()


if __name__ == "__main__":
    main()
