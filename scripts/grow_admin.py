"""HGAI Grow moderation from a shell on the server (direct database access).

  python scripts/grow_admin.py --db grow.sqlite queue [--status pending] [--kind example]
  python scripts/grow_admin.py --db grow.sqlite approve ID --moderator NAME [--note ..]
  python scripts/grow_admin.py --db grow.sqlite reject ID --moderator NAME [--note ..]
  python scripts/grow_admin.py --db grow.sqlite export --out DIR --moderator NAME
  python scripts/grow_admin.py --db grow.sqlite stats
Access control is the database file's permissions (keep it 0600, owned by the service user).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hgai_grow.store import GrowError, Store  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("queue")
    q.add_argument("--status", default="pending")
    q.add_argument("--kind")
    q.add_argument("--limit", type=int, default=20)
    for name in ("approve", "reject"):
        p = sub.add_parser(name)
        p.add_argument("id", type=int)
        p.add_argument("--moderator", required=True)
        p.add_argument("--note", default="")
    e = sub.add_parser("export")
    e.add_argument("--out", required=True)
    e.add_argument("--moderator", required=True)
    sub.add_parser("stats")
    a = ap.parse_args()
    if not Path(a.db).exists():
        raise SystemExit(f"{a.db} does not exist")
    s = Store(a.db, salt="admin-cli")   # the salt only matters for intake
    try:
        if a.cmd == "queue":
            out = s.queue(a.status, a.limit, a.kind)
        elif a.cmd in ("approve", "reject"):
            out = s.decide(a.id, "approved" if a.cmd == "approve" else "rejected", a.moderator, a.note)
        elif a.cmd == "export":
            out = s.export(a.out, a.moderator)
        else:
            out = s.stats()
    except GrowError as err:
        raise SystemExit(f"{err.code}: {err}")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
