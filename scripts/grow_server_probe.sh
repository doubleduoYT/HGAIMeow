#!/usr/bin/env bash
# Read-only probe of the HGAI Grow deployment on the server. Changes nothing, prints no
# submission text, no tokens, no account ids: only paths, unit states and counts.
#
#   sudo bash scripts/grow_server_probe.sh [/path/to/grow.sqlite]
#
# It answers: where Grow's database and exports live, whether approved items exist,
# whether they were exported, and whether any export reached a training directory.
set -u
DB="${1:-}"
echo "== Grow services"
systemctl list-units --all --no-legend 2>/dev/null | grep -i grow || echo "(no unit with 'grow' in its name)"
for u in $(systemctl list-unit-files --no-legend 2>/dev/null | awk '{print $1}' | grep -i grow); do
  echo "-- $u"; systemctl cat "$u" 2>/dev/null | grep -E '^(ExecStart|WorkingDirectory|User|Environment(File)?)=' \
    | sed -E '/^Environment=/ { s/^Environment=//; s/"//g; s/([A-Za-z_][A-Za-z0-9_]*)=[^ ]*/\1=<hidden>/g; s/^/Environment=/ }; s/(TOKEN|SECRET|SALT|KEY|PASS)[A-Za-z_-]*[= ][^ ]*/\1…=<hidden>/Ig'
done
echo "== Listening on the documented Grow port (8790)"
(ss -ltnp 2>/dev/null || netstat -ltnp 2>/dev/null) | grep -E ':8790\b' || echo "(nothing on 8790)"
echo "== Reverse-proxy routes mentioning grow (paths only)"
grep -rIl -i grow /etc/caddy /etc/nginx 2>/dev/null || echo "(none found)"
if [ -z "$DB" ]; then
  for c in /var/lib/hgai-grow/grow.sqlite /var/lib/hgai/grow.sqlite /opt/hgai*/grow.sqlite /srv/hgai*/grow.sqlite; do
    [ -f "$c" ] && DB="$c" && break
  done
fi
if [ -z "$DB" ]; then
  echo "== Searching for Grow databases (*.sqlite / *.db with a 'submissions' table)"
  for f in $(find / -xdev \( -name '*.sqlite' -o -name '*.sqlite3' -o -name '*.db' \) -size -2G 2>/dev/null | grep -v -E '^/(proc|sys|usr/share)'); do
    if command -v sqlite3 >/dev/null && sqlite3 -readonly "$f" ".tables" 2>/dev/null | grep -qw submissions; then echo "candidate: $f"; DB="${DB:-$f}"; fi
  done
fi
echo "== Database: ${DB:-not found}"
if [ -n "$DB" ] && [ -f "$DB" ]; then
  ls -l "$DB"
  python3 - "$DB" <<'PY'
import json, sqlite3, sys
db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
out = {"tables": tables}
def q(sql):
    try: return [list(r) for r in db.execute(sql)]
    except sqlite3.Error as e: return f"n/a ({e})"
if "submissions" in tables:
    cols = [r[1] for r in db.execute("PRAGMA table_info(submissions)")]
    out["submission_columns"] = cols
    out["by_status"] = q("SELECT status, COUNT(*) FROM submissions GROUP BY status")
    if "exported_in" in cols:
        out["approved_not_exported"] = q("SELECT COUNT(*) FROM submissions WHERE status='approved' AND exported_in IS NULL")
        out["approved_by_export_version"] = q("SELECT exported_in, COUNT(*) FROM submissions WHERE status='approved' GROUP BY exported_in")
    for c in ("lang", "kind", "consent_version", "license"):
        if c in cols:
            out[f"approved_by_{c}"] = q(f"SELECT {c}, COUNT(*) FROM submissions WHERE status='approved' GROUP BY {c}")
if "exports" in tables:
    out["exports"] = q("SELECT version, datetime(created,'unixepoch') FROM exports ORDER BY created")
if "withdrawals" in tables:
    out["withdrawn_after_export"] = q("SELECT COUNT(*) FROM withdrawals")
print(json.dumps(out, ensure_ascii=False, indent=1))
PY
fi
echo "== Export directories (grow-v*/manifest.json)"
find / -xdev -path '*/grow-v*/manifest.json' 2>/dev/null | head -50 | while read -r m; do
  python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); print(sys.argv[1], m.get("version"), "items", len(m.get("items",[])), "sft_rows", m.get("files",{}).get("sft.jsonl",{}).get("rows"), "withdrawn", len(m.get("withdrawn",[])))' "$m"
done
echo "== Done (read-only). Paste this output back; it holds no submission text or secrets."
