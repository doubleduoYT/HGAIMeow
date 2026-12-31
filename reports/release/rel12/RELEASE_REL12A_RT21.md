# HGAIM REL12A on the RT2.1 runtime: experimental release, 2026-12-31

**Tags:**
- New: `v11-pi-ml-100k-rel12a-experimental-52474148790-rt3`.
- Previous, and the rollback target: `v11-pi-ml-100k-rel12a-experimental-52474148790-rt2`.

**Tag name.** The tag rule ends in `rtN`, the runtime revision of a release lineage (the updater accepts only
`-rtN`). rt3 is that counter; the runtime itself is called RT2.1. It is not the older runtime tested by
`test_v11_rt3.py`.

**Approval:**
- The owner approved this runtime-only update on 2026-12-31:
  `reports/v11/experimental/52474148790-REL12A-RT21-owner-authorization.json`.
- It is not a production quality approval: `production_approved` and `deploy_allowed` stay false.
- REL14A and REL14K are not deployed.

## Weights: unchanged

- Same REL12A INT8 file as rt2: `hgai11_int8.last.npz` of run 52474148790, sha256
  `efaccdb034ce46054e1d08aa6025745422dbd191db1fbc1f0d6d21ff076fcff3`.
- Artifact 18144937032, archive sha256 `ebba01a9…7802f88`, checkpoint step 6,000.
- The packaging workflow verifies both hashes and refuses any difference. 26.45M parameters, 32K tokenizer,
  8 languages.

## What changed in the runtime (RT2 → RT2.1)

| | RT2 | RT2.1 |
|---|---|---|
| Hybrid calculator | symbols and "a 곱하기 b" | + everyday wording in 8 languages |
| when the operation is not stated ("7이랑 6 계산해 줘") | guessed or passed to the model | asks which operation |
| voice | "계산하면 42다냥 :3" | the same by default |
| voice after a plain-tone request | — | "답은 42야." / "답은 56이야." (particle follows the number) |
| when only the number is asked | — | the bare number, in 8 languages ("只给数字", "Solo el número" …) |
| code, JSON and translation requests | "파이썬으로 3 곱하기 4…" → "계산하면 12다" | never calculated |
| statements ("3시간씩 2번 운동했어") | — | never calculated |
| Raw (web chat) | no calculator | unchanged: no calculator, no tool |
| model-written `<calc>` (Hybrid only) | — | evaluated by a parser of integers and + − × ÷, never as code; ignored inside code blocks; not used for REL12A, which does not write calls |
| short es/pt calculations ("12 por 12") | answered in English | answered in Spanish / Portuguese |
| stop on SIGTERM | default interpreter exit | bounded fast exit (below) |

Examples of the new everyday wording:
- ko: "7하고 6 합치면", "8개씩 7줄"
- ja: "6かける7"
- en: "7 rows of 8"
- ru: "8 рядов по 7"
- zh: "每排8个…共7排"
- es: "12 por 12"
- pt: "12 vezes 12"

Measured on the same REL12A weights, same scorer (reports/release/rel14/TOOL_EXPERIMENT.md):

| | RT2 | RT2.1 |
|---|---|---|
| core Hybrid strict | 0.414 | 0.419 |
| core arithmetic | 0.563 | 0.676 |
| rel13 calculation items | 0.15 | 0.60 |
| core Japanese | 0.346 | 0.382 |

No language and no item kind is lower.

## Checks for this release

1. **Release-check tests:** `test_calc_words.ReleaseMatrix` and `test_calc_words.EngineToolCalls`, through the engine:
   - calculations in 8 languages, cat voice by default, exact-number requests in 8 languages, plain tone (also when
     set in an earlier turn), asking back;
   - no calculator in code, chat, statements or translation requests;
   - Raw untouched.
2. **Real REL12A model through the server (local x86):** every example above was answered as listed; the
   healthcheck with three new calculator expectations passed.
3. **Packaging workflow, unchanged steps:**
   - hashes;
   - ARM64 and ARMv7 kernels cross-compiled for Cortex-A53 and run under qemu;
   - regression tests on the real checkpoint;
   - serving with the Pi command line and memory limits, health check.

   **Added there:**
   - `test_calc_words` and `test_v11_stop` on the real checkpoint;
   - health expectations "8개씩 7줄이면 모두 몇 개야? → 56", "6かける7は？ → 42" and "12 por 12 → 144".
4. **On the Pi** (installer, unchanged except one more health expectation):
   - checksums, memory, staged install;
   - the old process stops before the new one loads;
   - readiness, health, plain-text and streaming framing;
   - automatic rollback on any failure.
5. **HG Bot and BotPro:** these Discord bots talk to the same `hgaim.service` socket. The socket path, mode and owner
   are kept (the installer checks them), so the bots use RT2.1 as soon as the service restarts. Nothing in the
   bots changes.

## Packaging result (run 52917735606, push of commit 8fa3f94)

- **Published** 2026-12-31 06:48:55 UTC as a prerelease:
  https://github.com/doubleduoYT/HGAIMeow/releases/tag/v11-pi-ml-100k-rel12a-experimental-52474148790-rt3
- **Model hash:** `efaccdb0…ff076fcff3`, verified against the authorization and the pointer, the same as rt2.
- **ARM kernels:**
  - ARM64 under qemu: max relative error 2.7e-6, OK.
  - ARMv7 under qemu: OK.
- **Tests:**
  - regression on the real checkpoint: 59 tests OK;
  - runtime checks (`test_calc_words`, `test_v11_stop`): 27 tests OK. The server stopped in 0.50 s after SIGTERM.
- **Serving with the Pi command line:**
  - health check OK, RSS 124 MB (peak 143 MB, limit 300);
  - calculator expectations met: 12*12, 8개씩 7줄, 6かける7, 12 por 12;
  - plain-text and streaming framing OK.
- **Pointer:** `deploy/pi/EXPERIMENTAL_RELEASE.json` names rt3. Pis running `hgaim-experimental-update.timer` install it on
  their next check, with the installer's checks and automatic rollback.

## SIGTERM ran into SIGKILL: investigation

- **The log is not reachable from here.** No Pi is connected to this session.
- **Reproduced locally** with the real REL12A model, x86. The server exited in 0.1–0.5 s, both idle and with a
  streaming request in flight.
- **The code path:**
  - the handler only set a stop flag;
  - the main loop noticed it within 0.5 s;
  - then the normal interpreter exit ran: it freed every object and waited on any non-daemon thread.
- **Likely cause on a Pi 3B under memory pressure:** freeing a model that was partly swapped out pages it back in.
  Together with a request in flight, that can outlast systemd's stop timeout (90 s by default), and systemd then
  sends SIGKILL.
- **Fix (`run_hgai11.py serve`):**
  - on SIGTERM the server logs `signal 15: stopping`, stops accepting, and closes and unlinks the socket;
  - it then leaves with `os._exit` and logs `stopped in N s`, skipping interpreter finalization;
  - a daemon timer forces the exit 8 s after the signal if anything still holds the process;
  - in-flight requests are cut, as SIGKILL would have cut them.

  Locally: stop in 0.02–0.49 s; `test_v11_stop` checks under 10 s, exit code 0 and the socket removed.
- **To confirm on the Pi:**

  ```bash
  journalctl -u hgaim.service | grep -E "stopping|stopped in|still running|SIGKILL|timed out"
  ```

  A "still running 8 s after signal" line would name the case where something else holds the process.

## Rollback

- Automatic during install: any failed check restores the previous drop-in and restarts it.
- Afterwards: the rt2 release stays published. Pointing `deploy/pi/EXPERIMENTAL_RELEASE.json` back to its tag
  reinstalls it through the same updater.

The web chat stays Raw.
