# HGAIM V11 RT3 / RT4 runtime and V12 preparation

Releases: `…-rt3` (commit `84f5e29`, release id 484483679) has the runtime, streaming,
sessions and installer described below. `…-rt4` adds the stricter Hybrid checks of
`8068be7`/`09354d9` (repeated CJK words, foreign-script contamination) and the 384-token
prefix cache; it is built by the same workflow from `deploy/pi/EXPERIMENTAL_RELEASE.json`.
`…-rt4` was published by release workflow run 49757227266 (commit `c477a9d`, release id
484502852): 52 tests OK on the real checkpoint, x86 RSS 143 MB / peak 145 MB, 0 overruns,
0 empty replies, deltas = reply 13/13 per mode. For the Pi, install rt4 (replace `rt3` with
`rt4` in the commands below). A later check (`猫は猫の猫を話して…`: two words taking turns)
is on the branch but in no release yet.

Model in every runtime release here: the owner-authorized experimental pi-ml model
(run 49477336808, artifact 16899812724, `hgai11_int8.npz` sha256
`2480e1b96a3fd9e9878bba166b53880e002ec85be750304ee47495862db8f0af`). It is **not
production-approved**; the automatic quality gate failed and nothing here changes that.

All measurements below come from x86 machines (this container and GitHub runners).
**None was taken on the Raspberry Pi.** Pi numbers quoted from the owner are marked
"server-reported".

## 1. Starting point

| | source |
| --- | --- |
| rt2 deployed; override `/etc/systemd/system/hgaim.service.d/99-hgaim-experimental.conf`; socket 0600 doubleduo:doubleduo; serve flags `--max-seconds 60 --max-new-tokens 256 --request-timeout 90` | server-reported |
| Idle RSS ~109.5 MB, peak ~122.4 MB, start 18–19 s, native kernel works, torch not loaded | server-reported (Pi) |
| 185-token prompt: 28.1 s of prefill, 0 tokens before the deadline | server-reported (Pi) |
| Website sends no session id; Hybrid sends one delta; Raw streams through a local patch | server-reported |
| The local patches (streaming, token callback, 99- drop-in) are not in the repository | verified: not present before `ddbe9af` |

## 2. What changed (repository-verified)

### Prompt processing and deadline (Phase B)
* The prompt is processed in 16-token chunks; the request deadline and a cancel
  callback are checked between chunks, so a slow prefill can no longer run past the
  deadline. Before this change prefill was one uninterruptible call.
* Prefix KV cache: a prompt that starts like a recent one (the system prompt, earlier
  turns) skips those tokens. It is bounded to 384 tokens (about 9.4 MB). Measured on
  x86: a follow-up prompt of 188 tokens reused 185 (prefill 0.014 s instead of 0.10 s).
* Prefill path chosen at load by timing: BLAS on dequantized scratch vs a new native
  kernel `q8_matmul_rows4`, which reuses each int8 weight row for four inputs. The
  result is in `info.prefill`. On x86 the two are within a few percent. On the Pi the
  choice is made there; the 28.1 s figure was not reproduced here.
* `--max-prompt-tokens` (installer: 192) drops the oldest turns first. The question
  itself is kept; an over-long message keeps the system prompt and the most recent text.
* Token budget: `min(requested, 512 − prompt − 1)`.

### Quality controls
New rejections in Hybrid:
* irrelevant arithmetic
* prompt copy
* incomplete sentence after the token limit
* a word or two-character CJK word repeated ("答案:答案:答案…", "猫は猫の猫を…")
* a script the answer language does not use ("日本の라方…")
* a copy of an earlier reply
* empty reply

Generation-side controls:
* 4-gram blocking in serving
* a run of 8 identical tokens ends generation ("repetition")
* at least 2 tokens before EOS on neural routes (no blanket EOS suppression)

A reply cut mid-sentence by the token limit may continue for up to 48 tokens
(bounded) to finish the sentence; otherwise it is cut back to its last complete sentence.

### Streaming and completion (Phases C, D)
* Request: `{"prompt": "...", "mode": "hybrid" | "raw", "stream": true, "session_id": "..."}`
* Response lines: `{"delta": "...", "done": false, "source": "...", "validated": bool, "buffered": bool}` …
  then `{"done": true, "reply": "...", "finish_reason": "...", "route": "...", "mode": "..."}`
* Hybrid (the default) streams only **validated** text: the finished, checked reply,
  sentence by sentence (`buffered: true`). Checking each sentence as it is generated was
  not implemented, because the checks need the whole reply.
* Raw streams tokens as they are generated (`validated: false`). It uses UTF-8-safe
  incremental decoding, so a character is never split.
* No artificial delays.
* The deltas add up exactly to the `reply` in the done line (13/13 in each mode in CI).
* Request ids (`id`, `request_id`, `nonce`, `session_id`, `conversation_id`) are echoed
  on every line.
* `finish_reason` values: `stop`, `length`, `deadline`, `cancelled`, `repetition`,
  `context_full`. A Hybrid reply that fell back from the model also carries
  `fallback_reason` (`deadline`, `validation_failed`, …).
* A client that disconnects cancels generation. It is detected on a failed send and by
  polling the socket for hang-up; the model lock is released.
* Messages of up to 65,536 characters are accepted.
* `hgai11.streaming.split_message(text, 2000)` splits for Discord at paragraph, sentence
  and word boundaries and keeps code fences balanced. The Discord bot itself was not
  modified.

### Sessions (Phase E, "RT4 memory")
* A request **without** a session key is answered with no history. Before, every such
  request shared one `_default` history, so website visitors saw each other's turns.
  Reproduced with the real model: Raw replies copied a previous visitor's answer.
* Keys: `session_id`, `conversation_id`, `chat_id`, `user_id`, `author_id`, `channel_id`, `session`.
* Commands `{"cmd": "new_chat"}` / `{"cmd": "reset"}` clear a session.
* History is bounded to 8 turns, kept in memory only (never written to disk), and expires
  after 30 min idle (`--session-ttl`). At most 64 sessions are kept (`--max-sessions`).
* `--shared-default-session` brings back the old behaviour.
* Concurrency test: 6 clients × 3 rounds in parallel; no session saw another's name.
* One model instance per process, as before.

### Installer (Phase A, H)
* Drop-in **`99-hgaim-experimental.conf`**, the name the live server uses. The rt2
  installer's `90-hgaim-experimental.conf` and the v1 `99-experimental-25k.conf` are
  removed at the switch; all are in the backup and restored byte for byte on rollback.
* Before the restart, systemd's **effective ExecStart** must be the new release. A later
  drop-in that overrides it aborts the install and rolls back.
* After the restart, the install requires all of:
  * a **new MainPID** whose command line runs from the new directory
  * **ping readiness** (polled, not a fixed sleep)
  * the health checks
  * a **streaming** check (deltas add up to the reply, request id echoed)
* An install interrupted after its switch leaves `pending-switch`. The next run restores
  that backup first.
* Lock, busy flag, SHA256SUMS, pinned model hash and versioned directories are unchanged.
* `enable_experimental_autoupdate_v2.sh` now refuses to turn the timer on unless all hold:
  * a verified install is recorded
  * no switch is pending
  * the service is active
  * the socket answers ping

## 3. Tests and CI

| | result |
| --- | --- |
| Local suite (CI list, 14 modules) | 162 tests OK, 5 skipped (real-checkpoint tests) |
| Real checkpoint, local x86 | `test_v11_pi` 23/23 OK |
| Deploy sandbox (fake systemd, real server) | 8/8 OK: switch, exact rollback, reinstall, lock, tamper, socket mode, ExecStart override, interrupted install |
| Release workflow run **49754397796** (commit `84f5e29`), Intel Xeon 6973P-C | 52 tests OK on the real checkpoint (`tests_x86.txt`); ARM aarch64 + armv7 qemu kernel test OK (including rows4) |
| `HGAI v11 tests` workflow | run 49757227274 for `c477a9d` (all runtime, rt3/rt4, deploy and V12 data tests): **success**; runs for `ddbe9af` / `84f5e29` / `8068be7` / `09354d9` were cancelled by newer pushes (concurrency) |

## 4. Measurements (x86, not the Pi)

Release workflow, real model, serve flags as on the Pi (60 s / 256 tokens / 90 s, 192
prompt tokens):

| metric | value |
| --- | --- |
| startup | 0.67 s |
| RSS after the checks / peak | 149.0 MB / 149.0 MB (prefix cache 12.5 MB at that commit; bounded to 9.4 MB since `8068be7`) |
| rule / knowledge answers | 0.001–0.008 s |
| neural answers (Hybrid) | 0.13–1.37 s |
| first Raw token | 0.016–0.18 s |
| deadline overruns / errors / empty replies | 0 / 0 / 0 |
| bench-np int8 native / int8 numpy / fp32 | 85 / 100 / 120 tok/s, RSS 92 / 95 / 166 MB |

## 5. Answer-level evaluation (Phase G), 25k model, x86

`scripts/eval_v12.py` on `data/eval_v12/answers.jsonl`:
* 78 hand-written held-out questions in 8 languages, each asked in a fresh conversation
* added to `protected_texts`, so no training row may overlap them
* all replies are in `reports/v12/eval_answers_25k.json`

| mode | correct (arith/fact/identity) | language consistency | empty |
| --- | --- | --- | --- |
| Hybrid | 0.556 | 0.987 | 0 |
| Raw Neural | 0.074 | 0.936 | 0 |

* INT8 vs FP32 teacher-forced top-1 agreement: **0.9931** (1,872 positions).
* Only 11 of the 78 Hybrid answers came from the model (12 before the latest repetition check), and 1 of them was correct.
* The rest came from rules, knowledge cards and honest fallbacks. The model itself is far
  from the ≥80 % neural-correctness target.
* The calculator and knowledge cards were **not** tuned to this set.

## 6. V12 (Phase F): status

* `build_v12_data.yml`, started by `V12_DATA.json`:
  * rebuilds the corpus with the existing 32K tokenizer (sha256 `1692a103…`, verified)
  * targets token shares ko 22 / en 20 / ja 10 / zh-Hans 12 / zh-Hant 10 / ru 10 / es 8 / pt 8
    (previous: ko 44.2 %, en 3.99 %)
  * new `--budget-mode exact`: the corpus is sized so that every language reaches its share
    instead of being capped
  * writes a report: sources, licenses, filtering/dedup, tokens per language vs targets
* Run **49756897500** was in progress when this report was written. An earlier start
  (49755670205) was cancelled before fetching anything, so that the new evaluation set
  would be excluded.
* Training has **not** been started. The plan, once the data report meets the targets:
  1. Set `CONTINUE_PI_ML.json` to the new data run.
  2. Continue from `ml-continue-pretrain-4` of run 49477336808 (step 25,000), with target
     step 50,000 (204.8M tokens), then 100k / 150k / 200k as evaluation milestones.
  3. Evaluate with `scripts/eval_v12.py` against the 25k baseline above.
* The 25k checkpoint artifact expires on 2027-01-14.
* SFT growth toward 100k examples is not done. The data build raises the open SFT
  sources from scale 0.25 to 0.5; the report gives the resulting count.

## 7. Pi commands (not run from here)

Install rt3 by hand. The updater timer should stay off until this install is verified:

```bash
TAG=v11-pi-ml-25k-experimental-49477336808-rt3
D=$(mktemp -d) && cd "$D"
curl -fLO https://github.com/doubleduoYT/HGAIMeow/releases/download/$TAG/hgaim-experimental.tar.gz
curl -fLO https://github.com/doubleduoYT/HGAIMeow/releases/download/$TAG/SHA256SUMS
sha256sum --ignore-missing -c SHA256SUMS
mkdir b && tar -xzf hgaim-experimental.tar.gz -C b
sudo HGAIM_PINNED_MODEL_SHA256=2480e1b96a3fd9e9878bba166b53880e002ec85be750304ee47495862db8f0af bash b/install.sh --experimental
python3 b/scripts/hgaim_stream_check.py --socket /home/doubleduo/bot/hgaimeow-v10-preview/hgaim.sock > ~/stream_check_rt3.json
```

`hgaim_stream_check.py` must run as the socket owner (`doubleduo`). It only asks
questions; it gives the Pi's first-delta time, total time, empty replies and overruns
per mode.

Rollback:
* A failed health check rolls back automatically.
* By hand, the installer prints the exact command:
  ```bash
  sudo rm /etc/systemd/system/hgaim.service.d/99-hgaim-experimental.conf
  sudo cp -a /var/lib/hgaim-experimental-update/backup-<time>-<tag>/dropins/. /etc/systemd/system/hgaim.service.d/
  sudo systemctl daemon-reload && sudo systemctl restart hgaim.service
  ```
  The backup contains the current hand-made `99-hgaim-experimental.conf`.

Turn the experimental updater timer back on only after the install above succeeded:

```bash
cd "$D"
curl -fLO https://github.com/doubleduoYT/HGAIMeow/releases/download/$TAG/enable_experimental_autoupdate_v2.sh
curl -fLO https://github.com/doubleduoYT/HGAIMeow/releases/download/$TAG/hgaim-experimental-update.sh
sha256sum --ignore-missing -c SHA256SUMS
sudo bash enable_experimental_autoupdate_v2.sh   # refuses unless the install is verified and the server answers
```

Website adapter (not in this repository, not modified):
* To keep a conversation, it should send `session_id` (per browser chat) with
  `"stream": true`.
* Without a session id, every message is answered without context.
* The adapter, router and browser timeouts (120 / 140 / 150 s) are above the 90 s request
  deadline.

## 8. Limitations

* No Pi measurement of the new runtime yet. Unknown on the Pi:
  * whether the native prefill path beats BLAS there
  * whether chunked prefill plus the prefix cache bring a 185-token prompt inside the
    deadline (it will now stop cleanly at the deadline instead of overrunning)
* Hybrid streaming is sentence-buffered after validation, not token-level.
* The model's own answers remain poor (Raw correct 0.074). Runtime work cannot fix that;
  V12 training is the path, and it has not run yet.
* The Hybrid checks reject much but not all nonsense. Several wrong neural answers still
  passed in the evaluation (section 5).
