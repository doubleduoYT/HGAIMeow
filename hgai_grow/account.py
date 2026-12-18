"""HG Account linking for HGAI Grow.

Grow never sees HG Account passwords or sessions. The website backend, which already knows
who is signed in, mints a short-lived signed token and the browser sends it as the
X-HG-Account header. Grow checks the signature with the shared secret
HGAI_GROW_ACCOUNT_SECRET and stores only a salted hash of the account id.

Token: "hga1.<account id, base64url>.<expiry unix seconds>.<HMAC-SHA256, base64url>"
Mint it on the website server only (never in the browser):
    python -m hgai_grow.account mint <account-id>      (reads HGAI_GROW_ACCOUNT_SECRET)
or call mint(account_id, secret) from the website's own code.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import sys
import time

from .store import GrowError

PREFIX = "hga1"
MAX_TTL = 3600


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _sig(secret: str, msg: str) -> str:
    return _b64(hmac.new(secret.encode(), msg.encode(), hashlib.sha256).digest())


def mint(account_id: str, secret: str, ttl: int = 900, now: float | None = None) -> str:
    if not account_id or len(account_id) > 128:
        raise ValueError("account id must be 1-128 characters")
    if len(secret) < 32:
        raise ValueError("secret must be at least 32 characters")
    exp = int((time.time() if now is None else now) + min(ttl, MAX_TTL))
    msg = f"{PREFIX}.{_b64(account_id.encode())}.{exp}"
    return f"{msg}.{_sig(secret, msg)}"


def verify(token: str, secret: str | None, now: float | None = None) -> str:
    """Return the account id, or raise GrowError(401)."""
    bad = GrowError("unauthorized", "a valid HG Account token is required", 401)
    if not secret or len(secret) < 32 or not token:
        raise bad
    parts = token.strip().split(".")
    if len(parts) != 4 or parts[0] != PREFIX:
        raise bad
    msg = ".".join(parts[:3])
    if not hmac.compare_digest(_sig(secret, msg), parts[3]):
        raise bad
    try:
        exp = int(parts[2])
        account = _unb64(parts[1]).decode()
    except (ValueError, UnicodeDecodeError):
        raise bad
    now = time.time() if now is None else now
    if exp < now or exp > now + MAX_TTL + 60 or not account:
        raise bad
    return account


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 2 or a[0] != "mint":
        raise SystemExit("usage: python -m hgai_grow.account mint <account-id>")
    secret = os.environ.get("HGAI_GROW_ACCOUNT_SECRET")
    if not secret:
        raise SystemExit("set HGAI_GROW_ACCOUNT_SECRET")
    print(mint(a[1], secret))


if __name__ == "__main__":
    main()
