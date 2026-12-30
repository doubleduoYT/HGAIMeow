# HGAIM REL12A experimental release (RT2 runtime), 2026-12-30

Tag `v11-pi-ml-100k-rel12a-experimental-52474148790-rt2`; previous (rollback target)
`v11-pi-ml-100k-rel11b-experimental-52250445708-rt2` (REL11B, RT2). The REL11B releases (rt1, rt2) stay published.

**Packaging status (2026-12-30): built and verified, not yet published.** Package run 52691310485 passed every check:
- the artifact and model hashes;
- the ARM64 and ARMv7 kernels under qemu;
- regression tests on the real checkpoint;
- serving with the Pi command line (peak RSS 126 MB, health check);
- `meta.step == 6000`.

Its last step, creating the prerelease, was refused by GitHub twice (attempts 1 and 2): `HTTP 403: Resource not
accessible by integration`. The same workflow and actor created the REL11B RT2 release on 2026-12-29. The
workflow's token could not write releases, so a repository setting changed (Settings → Actions → General →
Workflow permissions).

Until the release exists, Pi updaters that follow the pointer log "release … not reachable; later", exit without
change, and keep REL11B RT2 (deploy/pi/hgaim-experimental-update.sh). The Discord bot follows the installed model.
Re-running the failed job publishes the release; the tag does not exist, so the run's refuse-existing-tag check passes.

- **Approval:** the owner asked on 2026-12-30 for this experimental release
  (`reports/v11/experimental/52474148790-REL12A-owner-authorization.json`). This is not a production quality approval:
  `production_approved` and `deploy_allowed` stay false, and the automatic quality gate failed.
- **Model:** REL12A last checkpoint of run 52474148790 (`hgai11_int8.last.npz`, sha256 `efaccdb0…ff076fcff3`;
  artifact 18144937032, archive sha256 `ebba01a9…7802f88`). Best and last are the same step.
- **Steps:** the checkpoint's own counter is 6,000 (this round). Cumulative SFT steps are 32,000
  (REL10B 20,000 + REL11B 6,000 + REL12A 6,000), on the 100,000-step pretrained model.
- **Size:** 26.45M parameters, 32K tokenizer, 8 languages, INT8 on the Raspberry Pi.
- **Runtime:** RT2 (Guarded and Hybrid check replies against the requested language and tone; reports/release/rel12/RT2.md).
  The web chat stays Raw.
- **Procedure:** unchanged from the earlier experimental releases (`package_experimental_rt.yml`, the Pi updater):
  - the artifact and model SHA-256 are verified;
  - the INT8 kernels are cross-compiled for ARM64 and ARMv7 (Cortex-A53) and tested under qemu;
  - regression tests run on the real checkpoint;
  - the Pi command line is served with its memory limits (soft 220 MB, RSS ≤ 300 MB in the health check) and health-checked;
  - on the Pi, a failed install or health check restores the previous configuration.
- **Discord bot:** same as before. The bot runs on the installed runtime under the same base directory.

## Better than REL11B (Raw, same RT2 runtime; reports/release/rel12/RESULTS.md)

| | REL11B | REL12A |
|---|---|---|
| core strict | 0.248 | 0.264 |
| REL-11 set ok | 0.404 | 0.534 |
| new REL-12 set ok | 0.140 | 0.225 |
| plain tone that lasts | 0.281 | 0.406 |
| formal (REL-12 set) | 0.562 | 0.875 |
| ability answers (REL-11 set) | 0.125 | 0.5 |
| projects (REL-11 set) | 0.312 | 0.75 |
| Korean 냥 rate | 0.365 | 0.481 |
| core strict zh-Hans | 0.171 | 0.238 |

## Known limits

| | REL11B | REL12A | note |
|---|---|---|---|
| Japanese (Raw core strict ja) | 0.293 | 0.251 | weaker in spite of more Japanese data |
| Formal tone, REL-10 set | 0.792 | 0.646 | the newer formal requests improved, the older ones did not |
| Multi-turn context (rel9) | 0.192 | 0.115 | remembering earlier turns is weak |
| Arithmetic with new numbers (Raw) | 0.0 | 0.0 | writes the working with wrong digits; Hybrid's calculator answers arithmetic, Raw does not |
| Code run against tests (Raw) | 0.062 | 0.0 | code has the right shape, wrong names or bodies |
| Code correct (rel9) | 0.75 | 0.5 | |
| Korean 냥 rate vs REL10A | REL10A 0.558 | 0.481 | not yet back to REL10A |

The calculator voice is unchanged ("계산하면 42다냥 :3").
