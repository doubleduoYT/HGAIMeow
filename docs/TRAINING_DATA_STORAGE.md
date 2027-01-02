# Training data storage and exposure (2027-01-01)

**Approved by the owner on 2027-01-01:**
- training data moves to a separate private repository (`HGAIM-TrainingData`);
- public data artifacts and release assets are withdrawn once the private copies have been checked.

**Never deleted:** model weights and releases that are not data.

## 1. Where data could be read, and by whom (this repository is public)

| place | who can read it | data there (2027-01-01) | status |
|---|---|---|---|
| **Release assets** | anyone, without signing in | V12 pretraining corpus `ckpt-archive-pi-ml-data-v12-49777148926`, V12 SFT data `ckpt-archive-pi-ml-sft-data-v12-50010274852`, the earlier corpus `ckpt-archive-pi-ml-data-49260992753` | withdrawn after the private backup and the rollback test (§3) |
| **Workflow artifacts** | any signed-in GitHub user, until they expire | `pi-ml-data-v13-pack` (V13 tokens); raw V13 text `corpus-expansion-*`; `ml-training-data`, `ml-sft-data` (V12; read by the SFT workflows); `nextgen-data` | `corpus-pack-korean` deleted on 2027-01-01 after a dependency check; `corpus-expansion-*` deleted after the private copy passed its checks; the rest after migration (§3) |
| **Actions cache** (`pi-ml-data-v13-52955853575`) | any workflow run on the same branch; a pull request's run, including one from a fork, when the PR targets that branch or the default branch | V13 tokens | **not private**: deleted once the sessions read the private repository (§4) |
| **Workflow logs** | anyone | file lists, checksums, counts; no document text | kept |
| **Repository files** | anyone | no corpus text; `data/corpus/v13/SHA256SUMS` and licenses only | kept |

**Why the cache is not private.** A pull request's workflow runs the workflow files of the pull request itself.
A fork can therefore add a step that restores a cache key and uploads it as an artifact. The guard against this
is GitHub's approval setting for fork workflows, which by default asks only for first-time contributors. That
setting cannot be read from this session, so the owner should check it:
- **Where:** Settings → Actions → General → "Approval for running fork pull request workflows".
- **Recommended:** "all outside collaborators".

**Secrets never reach fork pull requests.** Only `push` and `workflow_dispatch` runs of this repository get them,
and the data workflows start only on push.

## 2. The private repository

**Contents:** the layout and the checks are in the private repository's README. In brief:

| release (private) | contents |
|---|---|
| ckpt-archive-pi-ml-data-v12-49777148926 | V12 pretraining corpus, V12 SFT build, evaluation sets (copied asset by asset) |
| ckpt-archive-pi-ml-sft-data-v12-50010274852 | V12 SFT data |
| ckpt-archive-pi-ml-data-49260992753 | the earlier pi-ml corpus |
| pi-ml-data-v13-52955853575 | V13 (verified pack, as tar parts) |
| corpus-expansion-raw-52933781695 | raw V13 source text (to rebuild V13) |

**Checks:**
- **Copying:** `migrate.yml` in the private repository checks every source against its checksums before
  uploading.
- **Restoring:** `restore_test.yml` downloads every release, checks the parts and every file, then runs
  `scripts/verify_pack.py` on the restored V13 against the restored V12. It runs after every migration and
  monthly.

**Cost:** nothing paid. Release assets are free, and the private repository's workflows use its free Actions
minutes. A full V13 rebuild took about 650 of the 2,000 monthly minutes.

## 3. Order of the migration

1. The owner creates the private repository; this session pushes `MIGRATE.json`, the README and the two
   workflows there.
2. `migrate.yml` copies the data and runs the restore test.
3. The owner creates the read-only token (§5) and stores it in this repository.
4. **Rollback and restore test, in this repository** (`data_restore_test.yml`): with that token, download V12 and
   V13 from the private repository, check `data/corpus/v13/SHA256SUMS`, and resume the 105M checkpoint on each
   for a few steps.
5. Only after steps 2 and 4 pass, delete:
   - the public artifact `pi-ml-data-v13-pack`;
   - the raw V13 text artifacts;
   - the V12 data artifacts, once the SFT workflows read the private copy;
   - the data assets of the three data releases. Model and checkpoint releases stay.
6. Delete the V13 Actions cache once the 105M sessions read the private repository.

**Status (2027-01-02, 07:27 UTC):**
- **Step 1:** done.
- **Step 2:** done.
  - All five releases were copied; migrate run 53123723613 copied the V13 release's last parts.
  - Restore test run 53127628270 downloaded every release again, and every part's and every file's sha256
    matched: 31 + 16 + 24 + 19 + 27 files.
  - verify_pack, run on V13 restored from the private copy against the restored V12, passed every check: ALL OK,
    1,407,324,428 tokens, the V12 part and validation identical, token counts by language matching the metadata.
  - The first run of that check failed before it started: it checked out HGAIMeow's default branch, which has no
    `verify_pack.py`.
- **Steps 3 and 4 passed.** After earlier 404 and 403 responses, round 6 (53265335331) read both
  private releases with TRAINING_DATA_TOKEN. The SFT fetch script verified 31 and 16 files.
  V13 passed all checks against V12 (1,407,324,428 training tokens). Starting from the same 105M
  checkpoint, both two-step sessions reached step 22,906 (93,822,976 tokens).
- **Steps 5 and 6.** Removed nine data assets after comparing their names, sizes and SHA-256 with
  the private copies. The three release records remain empty. Removed artifacts 17013058263,
  17097737116, 18344260613 and 16745012672 and cache 13064091933. API checks returned zero
  matching artifacts, assets and caches. No model weights or checkpoints were removed.
  The private read was verified in the 105M restore sessions using the training script. Session s4
  of run 53148518042 had already loaded its corpus before the permission change. Future sessions
  need the private token because the public fallback is gone.
- **Deleted early.** The raw V13 text artifacts (`corpus-expansion-*` of run 52933781695, eight artifacts, about
  1.08 GB) were deleted after step 2 alone, not after steps 2 and 4 as this list says.
  - Step 4 tests what training reads, and no training path reads these artifacts.
  - Only `corpus_pack.yml`, which has already built V13, used them.
  - Their private copy passed the checks above.
- **Still public:** comparison artifact nextgen-data (17637580418, run 51272375216, expires
  2027-01-22). Its source is backed up as V12 run 49777148926. No identical backup of this
  derived artifact was verified.

## 4. Workflows that need data

| workflow | data | after the migration |
|---|---|---|
| nextgen_pretrain.yml (105M) | V13 (V12 for rollback) | private repository when `TRAINING_DATA_TOKEN` is set (checked every session), else cache/artifact |
| sft_ablation_session.yml (26M SFT experiments; called through sft_ablation_v12, sft_rel_next, sft_rel_v12, pretrain_auto_v12, all with `secrets: inherit`) | `ml-training-data`, `ml-sft-data` artifacts (expire 2027-01-15/16) | **switched:** reads the private releases `ckpt-archive-pi-ml-data-v12-49777148926` and `ckpt-archive-pi-ml-sft-data-v12-50010274852` (`scripts/fetch_private_release.sh`: parts and every file checked) when the token is set and the config names those two runs; else the artifacts. Before the switch, `compare_artifacts.yml` in the private repository found both artifacts identical to the releases (31 and 16 files, every sha256 equal). |
| older experiments: arch_pilot_v12, build_v12_data / build_v12_sft, continue_pi_ml, nextgen_compare, nextgen_sft_compare, pi_ml_pretrain_session(_auto), pi_ml_sft_eval, sft_data_record, tokenizer_study, train_pi_ml_extended | the same V12 artifacts (or `nextgen-data`) | not switched: finished experiments. Once the artifacts expire or are deleted they cannot run unchanged; to run one again, fetch the private releases as sft_ablation_session.yml does. |
| corpus_expansion / corpus_pack / corpus_release / corpus_audit | build new corpora; their artifacts hold text | new data builds run in the private repository (first: the English technical candidate); the public copies are not used for data again |

## 5. Credentials

**One token** for this repository's workflows to read the private repository:
- **Type:** a fine-grained personal access token.
- **Repository access:** only `HGAIM-TrainingData`.
- **Permissions:** Contents read-only. Metadata read-only is added automatically; nothing else.
- **Recommended expiry:** 90 days. The owner reported no expiry before the permission update.
- **Stored as:** the Actions secret `TRAINING_DATA_TOKEN` of this repository.

**Who creates it:** the owner. This session cannot create it and never sees it.

**Handling:**
- It is passed only through the environment of the step that downloads data.
- It is never echoed, and GitHub masks secrets in logs.
- It never reaches fork pull requests.

**The private repository's own workflows** use their automatic `GITHUB_TOKEN`: contents write in that repository
only, no personal token.
