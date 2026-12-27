#!/usr/bin/env bash
# fetch_eval_model.sh '{"run": N, "artifact": "...", "file": "hgai11_int8.last.npz", "sha256": "..."}' DIR
# Downloads one candidate of an earlier run; DIR/path.txt holds the absolute path of its npz.
# With "sha256" exactly those bytes are required; without it the hash is only recorded.
set -euo pipefail
M=$1; D=$2
gh run download "$(jq -r .run <<< "$M")" -R "$GITHUB_REPOSITORY" -n "$(jq -r .artifact <<< "$M")" -D "$D"
S=$(jq -r '.sha256 // empty' <<< "$M")
if [ -n "$S" ]; then
  N=$(sha256sum "$D"/checkpoints/*.npz | awk -v s="$S" '$1 == s {print $2}' | head -1)
else
  N=$D/checkpoints/$(jq -r '.file' <<< "$M")
fi
test -f "$N"
cp "$D/build/hgai11_spm.model" "$D/checkpoints/" 2>/dev/null || true
sha256sum "$N"
realpath "$N" > "$D/path.txt"
