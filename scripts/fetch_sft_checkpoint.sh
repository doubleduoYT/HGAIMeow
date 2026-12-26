#!/usr/bin/env bash
# Newest saved SFT checkpoint of one variant in one run -> <dir>.
#   scripts/fetch_sft_checkpoint.sh <run id> <variant> <dir>      (needs GH_TOKEN, GITHUB_REPOSITORY)
# Sessions save ablation-<variant>-s<n><a|b>-unapproved; ablation-<variant>-unapproved is the final copy
# (and the only one in runs before REL-9). Exit 3: that run holds no usable checkpoint.
set -euo pipefail
RUN=$1 V=$2 DIR=$3
names=$(for page in 1 2 3; do
  gh api "repos/$GITHUB_REPOSITORY/actions/runs/$RUN/artifacts?per_page=100&page=$page" \
    --jq '.artifacts[] | select(.expired == false) | .name'
done | { grep -E "^ablation-$V(-s[0-9]+[ab])?-unapproved$" || true; } |
  sed -E "s/^(ablation-$V-s([0-9]+)([ab])-unapproved)$/\2 \3 \1/; s/^(ablation-$V-unapproved)$/99 z \1/" |
  sort -k1,1nr -k2,2r | awk '{print $3}' | uniq)
for name in $names; do
  rm -rf "$DIR"
  if gh run download "$RUN" -R "$GITHUB_REPOSITORY" -n "$name" -D "$DIR" &&
     [ -s "$DIR/checkpoints/hgai11_sft.last.pt" ] && [ -s "$DIR/reports/sft_log.jsonl" ]; then
    echo "checkpoint: run $RUN artifact $name"
    exit 0
  fi
  echo "unusable artifact $name, trying an older one"
done
rm -rf "$DIR"
exit 3
