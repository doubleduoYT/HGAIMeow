"""SQLite store, moderation workflow and versioned export for HGAI Grow."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from pathlib import Path

from . import checks

KINDS = ("example", "correction", "rating", "comparison", "persona")
LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")
STATUSES = ("pending", "approved", "rejected")
CONSENT_VERSION = "grow-consent-1"
DEFAULT_LICENSE = "CC-BY-4.0"
NEAR_DUP = 0.8

SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created REAL NOT NULL,
  kind TEXT NOT NULL,
  lang TEXT,
  payload TEXT NOT NULL,            -- JSON: prompt, answer, model_answer, answer_b, preferred, rating, turns
  content_key TEXT NOT NULL,
  consent_version TEXT NOT NULL,
  license TEXT NOT NULL,
  attribution TEXT,                 -- display name, only when the contributor opted in
  client_hash TEXT NOT NULL,        -- salted hash of the client address (rate limiting only)
  receipt_hash TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  auto_review TEXT NOT NULL,        -- JSON: reject reasons, flags, recommendation
  decided REAL,
  decided_by TEXT,
  decision_note TEXT,
  exported_in TEXT
);
CREATE INDEX IF NOT EXISTS sub_status ON submissions(status);
CREATE INDEX IF NOT EXISTS sub_key ON submissions(content_key);
CREATE TABLE IF NOT EXISTS events (client_hash TEXT NOT NULL, ts REAL NOT NULL);
CREATE INDEX IF NOT EXISTS ev_client ON events(client_hash, ts);
CREATE TABLE IF NOT EXISTS audit (ts REAL NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL, detail TEXT);
CREATE TABLE IF NOT EXISTS exports (version TEXT PRIMARY KEY, created REAL NOT NULL, manifest TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS withdrawals (grow_id INTEGER PRIMARY KEY, exported_in TEXT NOT NULL, ts REAL NOT NULL);
CREATE TABLE IF NOT EXISTS accounts (account_hash TEXT PRIMARY KEY, consent_withdrawn REAL, consent_given REAL);
"""


class GrowError(ValueError):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.status = code, status


def _h(x: str) -> str:
    return hashlib.sha256(x.encode()).hexdigest()


class Store:
    def __init__(self, path: str | Path, salt: str | None = None, per_hour: int = 20, per_day: int = 100):
        self.path = str(path)
        self.salt = salt or os.environ.get("HGAI_GROW_SALT") or secrets.token_hex(16)
        self.per_hour, self.per_day = per_hour, per_day
        self.db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(submissions)")}
        if "account_hash" not in cols:   # databases created before account linking
            self.db.execute("ALTER TABLE submissions ADD COLUMN account_hash TEXT")
        self.db.execute("CREATE INDEX IF NOT EXISTS sub_account ON submissions(account_hash)")

    # ---------------------------------------------------------------- intake
    def client_hash(self, client: str) -> str:
        return hmac.new(self.salt.encode(), client.encode(), hashlib.sha256).hexdigest()[:32]

    def account_hash(self, account_id: str) -> str:
        """Salted hash of an HG Account id: the id itself is never stored."""
        return hmac.new(self.salt.encode(), b"account:" + account_id.encode(), hashlib.sha256).hexdigest()[:32]

    def _rate_limit(self, ch: str, now: float):
        self.db.execute("DELETE FROM events WHERE ts < ?", (now - 86400,))
        hour = self.db.execute("SELECT COUNT(*) FROM events WHERE client_hash=? AND ts>=?", (ch, now - 3600)).fetchone()[0]
        day = self.db.execute("SELECT COUNT(*) FROM events WHERE client_hash=? AND ts>=?", (ch, now - 86400)).fetchone()[0]
        if hour >= self.per_hour or day >= self.per_day:
            raise GrowError("rate_limited", "too many submissions; try again later", 429)
        self.db.execute("INSERT INTO events VALUES (?,?)", (ch, now))

    @staticmethod
    def _validate(body: dict) -> tuple[str, dict, str, str]:
        if body.get("consent") is not True or body.get("consent_version") != CONSENT_VERSION:
            raise GrowError("consent_required", f"explicit training-data consent ({CONSENT_VERSION}) is required")
        if body.get("license_confirmed") is not True:
            raise GrowError("license_required", "confirm that you wrote the text (or may share it) and license it for training")
        kind = body.get("kind")
        if kind not in KINDS:
            raise GrowError("bad_kind", f"kind must be one of {KINDS}")
        lang = body.get("lang")
        if lang is not None and lang not in LANGS:
            raise GrowError("bad_lang", f"lang must be one of {LANGS}")
        s = lambda k: checks.normalize(str(body.get(k) or ""))
        p = {"prompt": s("prompt")}
        if kind in ("example", "persona"):
            p["answer"] = s("answer")
        elif kind == "correction":
            p["model_answer"], p["answer"] = s("model_answer"), s("answer")
            if not p["model_answer"]:
                raise GrowError("missing_field", "a correction needs the model's answer and the corrected answer")
        elif kind == "rating":
            p["answer"] = s("answer")
            r = body.get("rating")
            if not isinstance(r, int) or not 1 <= r <= 5:
                raise GrowError("bad_rating", "rating must be an integer 1..5")
            p["rating"] = r
        elif kind == "comparison":
            p["answer"], p["answer_b"] = s("answer"), s("answer_b")
            if body.get("preferred") not in ("a", "b", "tie"):
                raise GrowError("bad_preferred", "preferred must be a, b or tie")
            p["preferred"] = body["preferred"]
        turns = body.get("context") or []
        if not isinstance(turns, list) or len(turns) > 8:
            raise GrowError("bad_context", "context: at most 8 earlier turns")
        p["context"] = [{"role": t["role"], "content": checks.normalize(str(t["content"]))[:checks.MAX_TEXT]}
                        for t in turns if isinstance(t, dict) and t.get("role") in ("user", "assistant") and t.get("content")]
        attribution = None
        if body.get("attribution") is True:
            name = checks.normalize(str(body.get("display_name") or ""))[:40]
            if name and not checks.find_pii(name):
                attribution = name
        return kind, p, lang, attribution

    def _near_dup(self, p: dict, lang) -> int | None:
        sh = checks.shingles(p["prompt"] + " " + p.get("answer", ""))
        rows = self.db.execute("SELECT id, payload FROM submissions WHERE status != 'rejected' AND (lang IS ? OR lang = ?) "
                               "ORDER BY id DESC LIMIT 2000", (lang, lang)).fetchall()
        for r in rows:
            q = json.loads(r["payload"])
            if checks.jaccard(sh, checks.shingles(q["prompt"] + " " + q.get("answer", ""))) >= NEAR_DUP:
                return r["id"]
        return None

    def submit(self, body: dict, client: str, now: float | None = None, account: str | None = None) -> dict:
        """account: an HG Account hash (from a verified token), or None for an anonymous
        submission that only its receipt can find again."""
        now = time.time() if now is None else now
        kind, p, lang, attribution = self._validate(body)
        if account:
            # a new submission carries fresh, explicit consent (checked in _validate): it ends an
            # earlier withdrawal for this account from now on; withdrawn items stay withdrawn
            self.db.execute("INSERT INTO accounts (account_hash, consent_given) VALUES (?,?) ON CONFLICT(account_hash) "
                            "DO UPDATE SET consent_given=excluded.consent_given, consent_withdrawn=NULL", (account, now))
        ch = self.client_hash(client)
        self._rate_limit(ch, now)
        texts = [p["prompt"], p.get("answer", "")] + [t["content"] for t in p["context"]]
        sc = checks.screen(p["prompt"], "\n".join(x for x in texts[1:] if x) + ("\n" + p.get("answer_b", "") if p.get("answer_b") else ""), lang)
        key = checks.content_key(p["prompt"], p.get("answer", "") + p.get("answer_b", ""))
        dup = self.db.execute("SELECT id FROM submissions WHERE content_key=? AND status != 'rejected'", (key,)).fetchone()
        if dup:
            sc["reject"].append(f"duplicate_of:{dup['id']}")
        elif not sc["reject"]:
            nd = self._near_dup(p, sc["lang"])
            if nd:
                sc["flags"].append(f"near_duplicate_of:{nd}")
        rec = "reject" if sc["reject"] else ("needs_attention" if sc["flags"] else "looks_ok")
        auto = {"reject": sc["reject"], "flags": sc["flags"], "recommendation": rec, "checked": now}
        receipt = secrets.token_urlsafe(18)
        status = "rejected" if sc["reject"] else "pending"
        cur = self.db.execute(
            "INSERT INTO submissions (created, kind, lang, payload, content_key, consent_version, license, attribution,"
            " client_hash, receipt_hash, status, auto_review, decided, decided_by, account_hash)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (now, kind, sc["lang"], json.dumps(p, ensure_ascii=False), key, CONSENT_VERSION,
             str(body.get("license") or DEFAULT_LICENSE), attribution, ch, _h(receipt), status, json.dumps(auto),
             now if sc["reject"] else None, "auto-screen" if sc["reject"] else None, account))
        return {"id": cur.lastrowid, "receipt": receipt, "status": status,
                "reasons": [r.split(":")[0] for r in sc["reject"]]}

    def status_of(self, sid: int, receipt: str) -> dict:
        r = self.db.execute("SELECT * FROM submissions WHERE id=?", (sid,)).fetchone()
        if r is None or not hmac.compare_digest(r["receipt_hash"], _h(receipt or "")):
            raise GrowError("not_found", "unknown submission or receipt", 404)
        auto = json.loads(r["auto_review"])
        return {"id": sid, "kind": r["kind"], "status": r["status"], "created": r["created"], "decided": r["decided"],
                "reasons": [x.split(":")[0] for x in auto["reject"]], "exported_in": r["exported_in"]}

    def _remove(self, sid: int, exported_in: str | None, actor: str, now: float | None) -> None:
        if exported_in:
            # Already in a dataset version: remember the id (and nothing else) so every later
            # export lists it as withdrawn and the training merge drops it from older versions.
            self.db.execute("INSERT OR REPLACE INTO withdrawals VALUES (?,?,?)",
                            (sid, exported_in, time.time() if now is None else now))
        self.db.execute("DELETE FROM submissions WHERE id=?", (sid,))
        self._audit(actor, "withdraw", {"id": sid}, now)

    def delete_own(self, sid: int, receipt: str, now: float | None = None) -> dict:
        """Contributors can withdraw consent: the row is removed (and left out of later exports)."""
        st = self.status_of(sid, receipt)
        self._remove(sid, st["exported_in"], "contributor", now)
        return {"id": sid, "deleted": True}

    # ------------------------------------------------------------- accounts
    @staticmethod
    def _mine_row(r) -> dict:
        auto = json.loads(r["auto_review"])
        p = json.loads(r["payload"])
        return {"id": r["id"], "kind": r["kind"], "lang": r["lang"], "status": r["status"], "created": r["created"],
                "decided": r["decided"], "exported_in": r["exported_in"], "license": r["license"],
                "attribution": r["attribution"], "reasons": [x.split(":")[0] for x in auto["reject"]],
                "prompt": p.get("prompt", ""), "answer": p.get("answer", "")}

    def my_submissions(self, account: str) -> dict:
        """Contribution history of one account: own texts, review status, dataset version."""
        rows = [self._mine_row(r) for r in self.db.execute(
            "SELECT * FROM submissions WHERE account_hash=? ORDER BY id DESC LIMIT 500", (account,))]
        a = self.db.execute("SELECT * FROM accounts WHERE account_hash=?", (account,)).fetchone()
        withdrawn = self.db.execute("SELECT COUNT(*) FROM audit WHERE actor=? AND action='withdraw'",
                                    ("account:" + account[:12],)).fetchone()[0]
        summary = {}
        for r in rows:
            summary[r["status"]] = summary.get(r["status"], 0) + 1
        return {"items": rows, "summary": summary, "in_datasets": sorted({r["exported_in"] for r in rows if r["exported_in"]}),
                "consent_given": a["consent_given"] if a else None, "consent_withdrawn": a["consent_withdrawn"] if a else None,
                "withdrawn_items": withdrawn}

    def delete_mine(self, account: str, sid: int, now: float | None = None) -> dict:
        r = self.db.execute("SELECT exported_in FROM submissions WHERE id=? AND account_hash=?", (sid, account)).fetchone()
        if r is None:
            raise GrowError("not_found", "unknown submission", 404)
        self._remove(sid, r["exported_in"], "account:" + account[:12], now)
        return {"id": sid, "deleted": True}

    def claim(self, account: str, sid: int, receipt: str) -> dict:
        """Attach an anonymous submission (proved by its receipt) to the account."""
        self.status_of(sid, receipt)
        r = self.db.execute("SELECT account_hash FROM submissions WHERE id=?", (sid,)).fetchone()
        if r["account_hash"] and r["account_hash"] != account:
            raise GrowError("conflict", "this submission belongs to another account", 409)
        self.db.execute("UPDATE submissions SET account_hash=? WHERE id=?", (account, sid))
        return {"id": sid, "linked": True}

    def withdraw_consent(self, account: str, now: float | None = None) -> dict:
        """Withdraw training consent for everything this account contributed: pending, approved,
        rejected and exported items are deleted; exported ids are recorded so every later export
        and the training merge (hgai_grow.dataset.load_sft) drop them from older versions too."""
        now = time.time() if now is None else now
        rows = self.db.execute("SELECT id, exported_in FROM submissions WHERE account_hash=?", (account,)).fetchall()
        exported = 0
        for r in rows:
            exported += bool(r["exported_in"])
            self._remove(r["id"], r["exported_in"], "account:" + account[:12], now)
        self.db.execute("INSERT INTO accounts (account_hash, consent_withdrawn) VALUES (?,?) ON CONFLICT(account_hash) "
                        "DO UPDATE SET consent_withdrawn=excluded.consent_withdrawn", (account, now))
        return {"withdrawn": len(rows), "already_in_datasets": exported,
                "note": "removed now; items already in a dataset version are excluded from every later export and from training"}

    # ------------------------------------------------------------ moderation
    def _audit(self, actor, action, detail, now=None):
        self.db.execute("INSERT INTO audit VALUES (?,?,?,?)", (time.time() if now is None else now, actor, action,
                                                              json.dumps(detail, ensure_ascii=False)))

    def queue(self, status: str = "pending", limit: int = 50, kind: str | None = None) -> list[dict]:
        if status not in STATUSES:
            raise GrowError("bad_status", f"status must be one of {STATUSES}")
        q = "SELECT * FROM submissions WHERE status=?" + (" AND kind=?" if kind else "") + " ORDER BY id LIMIT ?"
        args = (status, kind, limit) if kind else (status, limit)
        return [{"id": r["id"], "kind": r["kind"], "lang": r["lang"], "created": r["created"],
                 "payload": json.loads(r["payload"]), "auto_review": json.loads(r["auto_review"]),
                 "attribution": r["attribution"], "decided_by": r["decided_by"], "decision_note": r["decision_note"]}
                for r in self.db.execute(q, args)]

    def decide(self, sid: int, decision: str, moderator: str, note: str = "", edited: dict | None = None,
               now: float | None = None) -> dict:
        if decision not in ("approved", "rejected"):
            raise GrowError("bad_decision", "decision must be approved or rejected")
        if not moderator:
            raise GrowError("moderator_required", "a named moderator is required")
        r = self.db.execute("SELECT * FROM submissions WHERE id=?", (sid,)).fetchone()
        if r is None:
            raise GrowError("not_found", "unknown submission", 404)
        auto = json.loads(r["auto_review"])
        if decision == "approved" and any(not x.startswith("duplicate_of") for x in auto["reject"]) and not edited:
            raise GrowError("auto_rejected", "this item failed hard checks; edit it (re-screened) or leave it rejected", 409)
        payload = json.loads(r["payload"])
        if edited:
            payload.update({k: checks.normalize(str(v)) for k, v in edited.items() if k in ("prompt", "answer")})
            sc = checks.screen(payload["prompt"], payload.get("answer", ""), r["lang"])
            if sc["reject"]:
                raise GrowError("edit_rejected", "the edited text still fails: " + ", ".join(sc["reject"]), 409)
        now = time.time() if now is None else now
        self.db.execute("UPDATE submissions SET status=?, decided=?, decided_by=?, decision_note=?, payload=? WHERE id=?",
                        (decision, now, moderator, note[:500], json.dumps(payload, ensure_ascii=False), sid))
        self._audit(moderator, decision, {"id": sid, "note": note[:500], "edited": bool(edited)}, now)
        return {"id": sid, "status": decision}

    # ---------------------------------------------------------------- export
    def export(self, out_dir: str | Path, moderator: str, now: float | None = None) -> dict:
        """Write approved, not yet exported items as a new dataset version. Items are
        re-screened against the current evaluation sets at export time."""
        now = time.time() if now is None else now
        n = self.db.execute("SELECT COUNT(*) FROM exports").fetchone()[0] + 1
        version = f"grow-v{n:04d}"
        out = Path(out_dir) / version
        out.mkdir(parents=True, exist_ok=False)
        sft, prefs, skipped, ids = [], [], [], []
        for r in self.db.execute("SELECT * FROM submissions WHERE status='approved' AND exported_in IS NULL ORDER BY id"):
            p = json.loads(r["payload"])
            ov = checks.eval_overlap(p["prompt"], p.get("answer", ""))
            if ov:
                skipped.append({"id": r["id"], "reason": "evaluation_overlap:" + ov})
                continue
            # re-screened at export: personal data (patterns may be newer than the submission) and
            # the consent / licence the contributor gave; any failure keeps the item out of the export
            texts = [p.get(k) or "" for k in ("prompt", "answer", "answer_b", "model_answer")]
            texts += [m.get("content") or "" for m in p.get("context") or []]
            pii = sorted({x for t in texts for x in checks.find_pii(t)})
            if pii:
                skipped.append({"id": r["id"], "reason": "personal_information:" + ",".join(pii)})
                continue
            if not str(r["consent_version"] or "").startswith("grow-consent-") or not r["license"]:
                skipped.append({"id": r["id"], "reason": "consent_or_license"})
                continue
            meta = {"source": "hgai-grow", "grow_id": r["id"], "grow_version": version, "lang": r["lang"],
                    "license": r["license"], "consent": r["consent_version"], "origin": "community",
                    "reviewed_by": r["decided_by"], "attribution": r["attribution"]}
            msgs = p["context"] + [{"role": "user", "content": p["prompt"]}]
            if r["kind"] in ("example", "persona", "correction"):
                sft.append({"messages": msgs + [{"role": "assistant", "content": p["answer"]}], "category": f"grow-{r['kind']}",
                            "group": f"grow-{r['id']}", **meta})
            if r["kind"] == "correction":
                prefs.append({"prompt": msgs, "chosen": p["answer"], "rejected": p["model_answer"], **meta})
            elif r["kind"] == "comparison" and p["preferred"] != "tie":
                a, b = (p["answer"], p["answer_b"]) if p["preferred"] == "a" else (p["answer_b"], p["answer"])
                prefs.append({"prompt": msgs, "chosen": a, "rejected": b, **meta})
            elif r["kind"] == "rating":
                prefs.append({"prompt": msgs, "answer": p["answer"], "rating": p["rating"], **meta})
            ids.append(r["id"])
        files = {}
        for name, rows in (("sft.jsonl", sft), ("preferences.jsonl", prefs)):
            data = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode()
            (out / name).write_bytes(data)
            files[name] = {"rows": len(rows), "sha256": hashlib.sha256(data).hexdigest()}
        prev = self.db.execute("SELECT version FROM exports ORDER BY created DESC LIMIT 1").fetchone()
        manifest = {"version": version, "created": now, "exported_by": moderator, "previous": prev[0] if prev else None,
                    "items": ids, "skipped": skipped, "files": files, "consent_version": CONSENT_VERSION,
                    "withdrawn": [r[0] for r in self.db.execute("SELECT grow_id FROM withdrawals ORDER BY grow_id")],
                    "note": "Approved community submissions only. For periodic continued SFT on external infrastructure; "
                            "never for online weight updates. Re-checked against the evaluation sets at export time."}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
        if ids:
            self.db.executemany("UPDATE submissions SET exported_in=? WHERE id=?", [(version, i) for i in ids])
        self.db.execute("INSERT INTO exports VALUES (?,?,?)", (version, now, json.dumps(manifest)))
        self._audit(moderator, "export", {"version": version, "items": len(ids)}, now)
        return manifest

    # ----------------------------------------------------------------- stats
    def stats(self) -> dict:
        q = lambda sql: {r[0]: r[1] for r in self.db.execute(sql)}
        return {"by_status": q("SELECT status, COUNT(*) FROM submissions GROUP BY status"),
                "approved_by_lang": q("SELECT lang, COUNT(*) FROM submissions WHERE status='approved' GROUP BY lang"),
                "approved_by_kind": q("SELECT kind, COUNT(*) FROM submissions WHERE status='approved' GROUP BY kind"),
                "dataset_versions": [r[0] for r in self.db.execute("SELECT version FROM exports ORDER BY created")],
                "withdrawn_after_export": self.db.execute("SELECT COUNT(*) FROM withdrawals").fetchone()[0],
                "contributors_credited": self.db.execute(
                    "SELECT COUNT(DISTINCT attribution) FROM submissions WHERE status='approved' AND attribution IS NOT NULL").fetchone()[0]}
