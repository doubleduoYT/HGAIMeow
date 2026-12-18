#!/usr/bin/env python3
"""Real conversations (HG Account export) as an independent regression evaluation.

Evaluation only, never training (the owner authorized evaluation use after
personal-data removal). The output lives under data/private/, which is gitignored:
this repository is public, so even redacted conversations are not committed.

  prepare  read an export (JSON or JSONL, several layouts), drop all metadata,
           redact personal data (hgai11/redact.py), write conversations as
           {"id", "turns": [{"role", "text"}]}; a separate report holds only counts
           and the ids of conversations a human should look at (residual risk).
  run      replay the user turns of every conversation through HGAIServer, one
           session per conversation, in Raw / Guarded / Hybrid, and score the
           replies AND the replies recorded in the export (what the website said)
           with the same checks: context defects (copied history, stale subject,
           identity misattribution), identical reply to a different message,
           reply language, empty, severe repetition.

    python scripts/transcript_regression.py prepare --export export.json --out data/private/hgaccount.jsonl
    python scripts/transcript_regression.py run --data data/private/hgaccount.jsonl --int8 hgai11_int8.npz \\
        --out data/private/hgaccount_eval.json
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HGAI_NO_TORCH", "1")

USER = {"user", "human", "you", "me", "customer", "visitor", "사용자"}
ASSISTANT = {"assistant", "bot", "ai", "hgaim", "hgai", "model", "system_reply", "cat", "고양이"}
SEVERE = {"repeated_chars", "repeated_phrase", "repeated_sentence", "repeated_word", "repeated_clause", "stutter"}


def _text(m: dict) -> str | None:
    for k in ("content", "text", "message", "body", "msg"):
        v = m.get(k)
        if isinstance(v, str):
            return v
        if isinstance(v, list):  # [{"type": "text", "text": ...}]
            return "".join(x.get("text", "") for x in v if isinstance(x, dict))
    return None


def _role(m: dict) -> str | None:
    for k in ("role", "sender", "author", "from", "speaker", "type"):
        v = m.get(k)
        if isinstance(v, dict):
            v = v.get("role") or v.get("name")
        if isinstance(v, str):
            v = v.strip().lower()
            if v in USER:
                return "user"
            if v in ASSISTANT:
                return "assistant"
    if m.get("is_user") is True or m.get("isUser") is True:
        return "user"
    if m.get("is_user") is False or m.get("isUser") is False:
        return "assistant"
    return None


def _turns(conv) -> list[dict]:
    if isinstance(conv, dict):
        for k in ("messages", "turns", "history", "chat", "dialogue", "log"):
            if isinstance(conv.get(k), list):
                conv = conv[k]
                break
        else:
            if any(k in conv for k in ("user", "question", "prompt")):
                conv = [conv]
    out = []
    for m in conv if isinstance(conv, list) else []:
        if not isinstance(m, dict):
            continue
        q = m.get("user") or m.get("question") or m.get("prompt")
        a = m.get("assistant") or m.get("bot") or m.get("reply") or m.get("answer") or m.get("response")
        if isinstance(q, str) and (a is None or isinstance(a, str)) and _role(m) is None:
            out.append({"role": "user", "text": q})
            if a is not None:
                out.append({"role": "assistant", "text": a})
            continue
        r, t = _role(m), _text(m)
        if r and isinstance(t, str):
            out.append({"role": r, "text": t})
    return out


def load_export(path: Path) -> list[tuple[str, list[dict]]]:
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
        rows = None
    except json.JSONDecodeError:
        data, rows = None, [json.loads(l) for l in raw.splitlines() if l.strip()]
    convs = []
    if rows is not None:
        grouped = {}
        for r in rows:
            cid = next((r.get(k) for k in ("conversation_id", "conversationId", "session_id", "sessionId", "chat_id", "id")
                        if r.get(k) is not None), "single")
            if _role(r) and _text(r) is not None:
                grouped.setdefault(str(cid), []).append(r)
            else:
                convs.append((str(cid), _turns(r)))
        for cid, msgs in grouped.items():
            msgs.sort(key=lambda m: str(m.get("created_at") or m.get("timestamp") or m.get("time") or ""))
            convs.append((cid, _turns(msgs)))
        return convs
    if isinstance(data, dict):
        for k in ("conversations", "chats", "sessions", "data", "items"):
            if isinstance(data.get(k), list):
                data = data[k]
                break
        else:
            data = [data]
    for i, c in enumerate(data):
        cid = next((c.get(k) for k in ("id", "conversation_id", "conversationId", "session_id", "uuid") if isinstance(c, dict) and c.get(k)), i)
        convs.append((str(cid), _turns(c)))
    return convs


def prepare(a):
    from hgai11.langs import detect_lang
    from hgai11.redact import conversation_key, redact, residual_risk
    out = Path(a.out).resolve()
    private = (ROOT / "data" / "private").resolve()
    if ROOT in out.parents and private not in out.parents:
        sys.exit(f"refusing to write conversations inside the repository outside {private} (gitignored)")
    salt_file = Path(a.salt_file) if a.salt_file else out.with_suffix(".salt")
    if not salt_file.exists():
        salt_file.parent.mkdir(parents=True, exist_ok=True)
        salt_file.write_text(secrets.token_hex(16))
        os.chmod(salt_file, 0o600)
    salt = salt_file.read_text().strip()
    counts, langs, flagged = Counter(), Counter(), []
    kept = []
    for cid, turns in load_export(Path(a.export)):
        turns = [t for t in turns if t["text"].strip()]
        if not any(t["role"] == "user" for t in turns):
            counts["skipped_no_user_turn"] += 1
            continue
        c = {}
        red = [{"role": t["role"], "text": redact(t["text"], c)} for t in turns][: a.max_turns]
        counts.update({f"redacted:{k}": v for k, v in c.items()})
        key = conversation_key(cid, salt)
        risk = sorted({r for t in red for r in residual_risk(t["text"])})
        if risk:
            flagged.append({"id": key, "residual": risk})
        first = next(t["text"] for t in red if t["role"] == "user")
        lang = detect_lang(first, None) or "unknown"
        langs[lang] += 1
        kept.append({"id": key, "lang": lang, "turns": red, "source": "hgaccount-export", "use": "evaluation only"})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    os.chmod(out, 0o600)
    rep = {"conversations": len(kept), "user_turns": sum(t["role"] == "user" for r in kept for t in r["turns"]),
           "languages": dict(langs), "counts": dict(counts), "needs_review": flagged,
           "note": "Redacted for evaluation only; review the flagged conversations before sharing or using them."}
    Path(a.report or out.with_suffix(".report.json")).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "needs_review"} | {"needs_review": len(flagged)}, ensure_ascii=False))


def _lang_ok(reply, lang):
    from hgai11.langs import detect_lang, to_variant
    got = detect_lang(reply or "", lang) or ""
    if lang.startswith("zh"):
        return got == lang or (got.startswith("zh") and to_variant(reply, lang) == reply)
    return got[:2] == lang[:2]


def score_dialogue(pairs):
    """pairs: [(user, reply)] in order. Same checks for the website's and the engine's replies."""
    from hgai11.checks import check_reply, context_reasons
    from hgai11.langs import detect_lang
    s = Counter()
    hist = []
    for i, (q, r) in enumerate(pairs):
        if r is None:
            continue
        s["replies"] += 1
        r = r or ""
        if not r.strip():
            s["empty"] += 1
        lang = detect_lang(q, None)
        if lang and len(q.strip()) >= 4:
            s["lang_scored"] += 1
            s["lang_ok"] += _lang_ok(r, lang)
        if set(check_reply(q, r, kind="free", lang=lang or "en").reasons) & SEVERE:
            s["severe_repetition"] += 1
        if hist:
            reasons = context_reasons(q, r, hist)
            s["context_defect"] += bool(reasons)
            for x in reasons:
                s[f"context:{x}"] += 1
            prev_q, prev_r = hist[-2]["content"], hist[-1]["content"]
            s["identical_to_previous_different_prompt"] += bool(r.strip() and r.strip() == prev_r.strip()
                                                                and q.strip() != prev_q.strip())
        hist += [{"role": "user", "content": q}, {"role": "assistant", "content": r}]
    return s


def _rates(c: Counter) -> dict:
    n = c["replies"] or 1
    out = {k: v for k, v in c.items()}
    out |= {"rate:" + k: round(c[k] / n, 4) for k in ("empty", "severe_repetition", "context_defect",
                                                       "identical_to_previous_different_prompt")}
    out["rate:lang_ok"] = round(c["lang_ok"] / c["lang_scored"], 4) if c["lang_scored"] else None
    return out


def run(a):
    from hgai11.engine import HGAIEngineV11
    from hgai11.server import HGAIServer
    convs = [json.loads(l) for l in Path(a.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        convs = convs[: a.limit]
    eng = HGAIEngineV11(a.int8, int8=True, neural="on", backend="numpy", threads=1, seed=0, max_seconds=60,
                        max_new_tokens=256, max_prompt_tokens=192)
    srv = HGAIServer(eng, "/nonexistent/regression.sock", temperature=a.temperature, log=lambda *x: None)
    website = Counter()
    modes = {m: Counter() for m in a.modes.split(",")}
    per_conv = []
    t0 = time.monotonic()
    for c in convs:
        turns = c["turns"]
        users = [t["text"] for t in turns if t["role"] == "user"]
        # the website's recorded replies: the assistant turn that follows each user turn
        rec = []
        for i, t in enumerate(turns):
            if t["role"] == "user":
                nxt = turns[i + 1] if i + 1 < len(turns) and turns[i + 1]["role"] == "assistant" else None
                rec.append((t["text"], nxt["text"] if nxt else None))
        website.update(score_dialogue(rec))
        row = {"id": c["id"], "lang": c.get("lang"), "website": dict(score_dialogue(rec))}
        for m in modes:
            pairs = [(q, srv.handle_text(q, session=f"{c['id']}-{m}", mode=m)[0]) for q in users]
            sc = score_dialogue(pairs)
            modes[m].update(sc)
            row[m] = dict(sc)
            if a.keep_replies:
                row[m + "_replies"] = [r for _, r in pairs]
        per_conv.append(row)
    res = {"conversations": len(convs), "seconds": round(time.monotonic() - t0, 1), "checkpoint": Path(a.int8).name,
           "website_recorded": _rates(website), "engine": {m: _rates(v) for m, v in modes.items()}, "per_conversation": per_conv,
           "note": "Evaluation only. Website column scores the replies recorded in the export with the same checks."}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    cols = ["website_recorded"] + list(modes)
    print("| metric | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for k in ("rate:context_defect", "rate:identical_to_previous_different_prompt", "rate:lang_ok", "rate:severe_repetition", "rate:empty"):
        vals = [res["website_recorded"].get(k)] + [res["engine"][m].get(k) for m in modes]
        print(f"| {k[5:]} | " + " | ".join(str(v) for v in vals) + " |")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--export", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--report", default=None)
    p.add_argument("--salt-file", default=None)
    p.add_argument("--max-turns", type=int, default=40)
    p.set_defaults(fn=prepare)
    p = sub.add_parser("run")
    p.add_argument("--data", required=True)
    p.add_argument("--int8", required=True)
    p.add_argument("--modes", default="raw,guarded,hybrid")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--keep-replies", action="store_true")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=run)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
