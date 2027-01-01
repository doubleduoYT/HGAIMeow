#!/bin/bash
# Download one release of the private data repository (docs/TRAINING_DATA_STORAGE.md) and extract it into DEST:
#   scripts/fetch_private_release.sh TAG DEST
# Needs TRAINING_DATA_TOKEN (read-only, that repository only); TRAINING_DATA_REPO names the repository.
# Checks the parts against <TAG>.SHA256SUMS and every extracted file against <TAG>.files.sha256.
# Exit 3 when there is no token or no such release (the caller falls back); any other failure stops the job.
set -euo pipefail
TAG="$1"; DEST="$2"
REPO="${TRAINING_DATA_REPO:-doubleduoYT/HGAIM-TrainingData}"
[ -n "${TRAINING_DATA_TOKEN:-}" ] || exit 3
export GH_TOKEN="$TRAINING_DATA_TOKEN"
gh release view "$TAG" -R "$REPO" >/dev/null 2>&1 || exit 3
D=$(mktemp -d)
gh release download "$TAG" -R "$REPO" -D "$D" -p "$TAG.*"
# the list covers the parts (and, for releases copied from HGAIMeow, the joined tar)
(cd "$D" && cat "$TAG".tar.part* > "$TAG.tar" && sha256sum -c --quiet "$TAG.SHA256SUMS" && rm "${TAG:?}".tar.part*)
mkdir -p "$DEST"
tar -C "$DEST" -xf "$D/$TAG.tar"
if [ -f "$D/$TAG.files.sha256" ]; then
  (cd "$DEST" && sha256sum -c --quiet "$D/$TAG.files.sha256")
  echo "$TAG: $(wc -l < "$D/$TAG.files.sha256") files match"
fi
rm -rf "${D:?}"
echo "$TAG from the private data repository -> $DEST"
