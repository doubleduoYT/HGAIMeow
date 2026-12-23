# Moving the Pi to the REL-7 RSA model (release rt2)

Status: release published and verified in CI; **not yet verified on the Raspberry Pi** — this
work has no SSH access to it. The command in section 3 is what the owner runs.

The model stays **experimental**. `production_approved` is `false`, `deploy_allowed` is
`false`, and the automatic release gate fails every criterion (see
`reports/release/rel7/SEGMENT3.md`). Nothing here approves it for production.

## 1. Why the Pi could not reach this model

`hgaim-experimental-update.sh` chose its target by listing the last 30 releases, keeping those
matching one `TAG_RE`, and taking the highest trailing `rtN`. Two things followed:

- The regex defaulted to the `49477336808` (25k) lineage, so no other lineage was ever visible.
- Even with the regex widened, `rtN` is a runtime revision *inside* one lineage. The RSA
  release was `-rt1` while the installed C release was `-rt2`, so the "newest" rule would have
  refused to move: it reads `rt1 < rt2` as going backwards.

`enable_experimental_autoupdate_v2.sh` also wrote `/etc/hgaim/experimental-update.conf` only
when it did not already exist, so a Pi enrolled earlier kept the old `TAG_RE` and
`MODEL_SHA256` permanently, whatever a later release shipped.

## 2. What changed

The target is now resolved from an owner-committed pointer, `deploy/pi/EXPERIMENTAL_RELEASE.json`:

- the updater reads the pointer, requires `channel == "experimental"`, takes `tag` and
  `model.int8_npz_sha256`, and fetches that tag by name;
- the bundle's own `RELEASE.json` must agree with the pointer on both the tag and the model
  hash, and must carry `experimental_approved: true` with `production_approved: false`;
- `rtN` no longer selects anything, so an authorized lineage change in either direction works;
- the enable script migrates a config that still pins `TAG_RE`/`MODEL_SHA256` (keeping a dated
  copy next to it) instead of leaving it in place.

Everything the rollout depends on is unchanged: the `flock` single-deployment guard, deferring
to the production updater, the archive and bundle `SHA256SUMS` checks, the pinned-model check,
the `systemctl cat` drop-in backup, the health check (`--forbid-torch`, RSS limit, framing and
streaming checks), the byte-for-byte rollback and the `pending-switch` recovery marker.

Two tests cover the bug directly, both green in run 51269969912 (341 tests):
`test_updater_follows_the_pointer_pins_model_and_remembers_failure` and
`test_updater_switches_lineage_to_a_lower_rt_number`.

## 3. Install from Termux (one command)

`v11-pi-ml-100k-rsa-experimental-50751981313-rt2` holds the same model bytes as rt1
(`hgai11_int8.npz` sha256 `58b2ca26…b391870`, run 50751981313, SFT step 12,000) repackaged with
the pointer-driven updater. The command reports whether torch is in the venv, downloads the two
scripts, checks them against the pinned hashes below, installs the updater, and runs it once in
the foreground — the installer backs up, switches, health-checks, and rolls back on failure.

```
ssh -t doubleduo@100.77.196.60 'set -e; /home/doubleduo/bot/hgaimeow-v11/.venv/bin/python -c "import importlib.util as u; print(\"torch in venv:\", bool(u.find_spec(\"torch\")))"; T=v11-pi-ml-100k-rsa-experimental-50751981313-rt2; U=https://github.com/doubleduoYT/HGAIMeow/releases/download/$T; d=$(mktemp -d); cd "$d"; curl -fsSLO "$U/enable_experimental_autoupdate_v2.sh"; curl -fsSLO "$U/hgaim-experimental-update.sh"; printf "%s  %s\n%s  %s\n" fed2e4a6dc822cf8c8e295fef18d48966b67475da4cfb89aa6dc6cf08a58d920 enable_experimental_autoupdate_v2.sh 95dce8d4d5cba26b59e84411cc0c3abc84dcac23e7da449349679635d38a65dc hgaim-experimental-update.sh | sha256sum -c -; sudo bash enable_experimental_autoupdate_v2.sh --now'
```

The enable script refuses to do anything unless the Pi already has a recorded, verified
experimental install, no unfinished switch is pending, and `hgaim.service` answers `ping` now.
If it reports no verified install, run the release's `install.sh --experimental` once first.

Expected output: `verified install: <old tag>`, then `pointer authorizes
v11-pi-ml-100k-rsa-experimental-50751981313-rt2 (model 58b2ca26…)`, the health result, and
`current tag` set to rt2. A second run prints `already installed` and changes nothing.

After this the timer checks the pointer every 15 minutes, so the next authorized model lands
without another Termux command.

## 4. What to expect from the model

RSA is the best REL-7 variant on the human-facing axes and still far below the release
criteria. Measured in-run, strict, 1,645 items × 3 modes:

| | RSA 12K | deployed 25K |
|---|---|---|
| Raw | 0.212 | 0.067 |
| Guarded | 0.271 | 0.138 |
| Hybrid | 0.364 | 0.307 |
| Raw greeting | 0.652 | 0.261 |
| persona daily | 0.143 | 0.078 |
| Raw severe repetition | 0.055 | 0.150 |

Arithmetic is not fixed and is not expected to work: RSA shows working on 8–17% of items and
**not one shown step is correct**. Hybrid mode still answers arithmetic from the checked path.
