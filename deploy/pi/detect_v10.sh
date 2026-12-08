#!/bin/bash
# Read-only: shows how the running v10 server is set up (service, socket path, user).
# Use the printed socket path as HGAIM_SOCKET in /etc/hgaim-v11.conf.
set -uo pipefail
SVC="${1:-hgaim.service}"
echo "== $SVC"; systemctl cat "$SVC" 2>/dev/null | grep -E '^(ExecStart|User|Group|WorkingDirectory|Environment)' || echo "(not found)"
echo "== state"; systemctl is-active "$SVC" 2>/dev/null
echo "== listening Unix sockets owned by python"; ss -xlp 2>/dev/null | grep -i python || echo "(none found; try: sudo ss -xlp)"
echo "== bots that may use it"; for b in bot.service botpro.service; do systemctl cat "$b" 2>/dev/null | grep -E '^(ExecStart|User)' | sed "s/^/$b: /"; done
echo "== memory"; free -m; echo "== python"; python3 --version; uname -m
