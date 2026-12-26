# HGAI Grow: approved-data export path and training hookup (2026-12-21)

The owner reports that the live website **does hold approved Grow contributions**. This document
does not conclude otherwise. What was checked is the repositories and CI that this agent can see;
the server was not reachable (no SSH, no attached machine), so its state is recorded as *unknown*,
not as *empty*.

## What the repositories show

| place | Grow content |
|---|---|
| `doubleduoYT/HGAIMeow` (`hgai_grow/`, merged to main via PR #20) | backend (intake, consent, screening, moderation, export, withdrawals), contributor page `hgai_grow/web/index.html`, HG Account linking, `scripts/grow_admin.py` |
| `doubleduoYT/hgai` (website, main `25ceff2`) | no Grow code or route (only unrelated asset zips match "grow") |
| other repos visible here (arenasaw, cuneural, higraose) | nothing |
| HGAIMeow workflows | no job reads a Grow export; `merge_extra_sft.py --grow DIR` exists but no workflow passes it |
| HGAIMeow releases / artifacts | no Grow export |

So the live Grow service runs from code or configuration that is not pushed to the website repo
(most likely `hgai_grow` from this repo, run on the server as documented in `reports/v12/HGAI_GROW.md`,
or a separately written site backend). Either way, **approved items have no path into training today**:
every SFT run so far used zero Grow rows. That is a gap in the pipeline, not evidence of no data.

## Documented server layout (from `reports/v12/HGAI_GROW.md`)

```
python -m hgai_grow --db /var/lib/hgai-grow/grow.sqlite --export-dir /var/lib/hgai-grow/exports --host 127.0.0.1 --port 8790
exports: /var/lib/hgai-grow/exports/grow-vNNNN/{sft.jsonl, preferences.jsonl, manifest.json}
```

An export is a new immutable version of the approved, not-yet-exported items. Each manifest carries
the sha256 of its files, the reviewer, consent version, licence per row, and the full list of ids
withdrawn after export (later manifests list earlier withdrawals too).

## Procedure for the owner (read-only first, nothing deployed)

1. **Probe** (read-only, prints counts, paths and unit state only; no submission text, secret values
   or account ids):
   `sudo bash scripts/grow_server_probe.sh [/path/to/grow.sqlite]`
   It finds the Grow unit, port 8790, proxy routes, the database (documented path first, else any
   SQLite file with a `submissions` table), approved counts by language / kind / consent version /
   licence, how many approved items are not yet exported, and every `grow-v*/manifest.json`.
   If the live site uses a different schema, the output shows its tables and columns, and the
   export step below needs an adapter rather than a guess.
2. **Export** (moderator action; since 2026-12-21 the export itself re-screens every approved item
   for personal data, evaluation overlap and a recorded consent version and licence, and lists
   each skipped id with its reason in the manifest; tested by
   `test_export_rescreens_personal_data_and_consent`). Run it only if step 1 shows `approved_not_exported > 0` and the schema is
   this repo's: `python scripts/grow_admin.py --db /var/lib/hgai-grow/grow.sqlite export --out /var/lib/hgai-grow/exports --moderator <name>`
3. **Check before handover**: `python scripts/grow_handover_check.py /var/lib/hgai-grow/exports --json grow_check.json`
   - fails if any `sft.jsonl` differs from its manifest hash, or a row lacks reviewer / consent / licence;
   - drops withdrawn ids exactly as training does;
   - counts rows that overlap evaluation items (EvalGuard: eval sets, release probes, reference answers);
   - fails if personal-data patterns remain (e-mail, phone, card, ids, addresses, handles, long tokens),
     so a person reviews those rows before anything leaves the server;
   - prints counts and hashes only (tested: `TestHandoverCheck` in `test_hgai_grow.py`).
4. **Transfer**: this repository is **public**. Do not commit the export or attach it to a release
   in plain text. Proposed route, to be wired once step 3 passes on real data:
   `tar czf - -C /var/lib/hgai-grow exports | openssl enc -aes-256-cbc -pbkdf2 -salt -out grow-export.tar.gz.enc`
   with the passphrase stored only as a repository secret (`GROW_EXPORT_KEY`); an SFT job then
   decrypts it inside the runner, re-runs `grow_handover_check.py`, and calls
   `merge_extra_sft.py --grow` (which again drops eval overlaps and withdrawn ids).
   The plaintext never enters git history or a public artifact. Withdrawals made after a training
   run are honoured by every later run, because each new export's manifest lists them.

## The last mile, now tested (2026-12-23)

Step 4 above was written but never exercised: no test took an export all the way into an SFT
build. `TestTrainingMerge` in `test_hgai_grow.py` now does, on a store built in a temporary
directory (no server, no real contribution):

| test | what it proves |
|---|---|
| `test_verified_export_reaches_the_training_set` | submit → approve → export → `merge_extra_sft.py --grow --grow-db` puts both rows into train/val as `grow-<id>` groups, with the version hashes recorded in the merge report |
| `test_withdrawn_row_does_not_reach_training` | a contributor withdrawal after export removes the row from the next build |
| `test_edited_export_is_refused_before_training` | one changed character in `sft.jsonl` makes the merge exit 1 before training starts |
| `test_server_disagreeing_with_the_export_is_refused` | if the server's approval record (reviewer, consent, licence, version) no longer matches the export, the merge refuses the handover |

So the only thing still missing is real data from the server: steps 1–3 need the owner, and
the transfer needs the `GROW_EXPORT_KEY` secret. The code path that consumes it is proven.

## Principles kept

- Only rows with explicit consent (`grow-consent-1`), confirmed licence and a named moderator's approval.
- No private conversations: Grow holds only what contributors submitted for training.
- Withdrawn items never reach a later training set.
- Evaluation questions and reference answers stay out (checked at intake, export, handover and merge).
- Grow rows will be a separate, labelled share of an SFT mix and compared against a run without them;
  they are not mixed silently into a release candidate.

## Status

| item | state |
|---|---|
| export code, consent, withdrawal, merge hook | done, tested (21 tests) |
| export → SFT build (`merge_extra_sft.py --grow`) | **verified end to end on a synthetic export** (2026-12-23, see below) |
| server database / export location | **unknown: run step 1** |
| approved items exported | unknown |
| export → training transfer | not wired (needs step 1–3 output and the owner's secret) |
| Grow rows in any trained checkpoint | none so far |
