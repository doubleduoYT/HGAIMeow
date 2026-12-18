# Website-side investigation: context fixation and identical replies (separate from language choice)

The language-mixing causes are in `LANGUAGE_MIXING.md`. This page covers the other two
website symptoms: a conversation stuck on an earlier subject ("Afgwv"), and the same reply
coming back for different questions. They can come from two places, and the website code
on the Pi is not in any repository this session can read, so the tools below separate them
on the Pi itself.

| where | how it would cause the symptom | how to tell |
|---|---|---|
| website | one session key for every visitor or tab; the whole transcript pasted into `message`; a reply cache keyed by something other than the message; a retry that resends the previous request | `web_diag.py` (code), `HGAI_REQUEST_AUDIT` (live request shapes) |
| model / runtime | the model copies its previous answer that is in the prompt; an unknown word repeated later mixes earlier subjects | `web_diag.py --probe` (fresh keys, fixed questions), `scripts/repro_session_v12.py` |

## 1. What is deployed: `deploy/pi/web_diag.py` (read-only)

```
python3 deploy/pi/web_diag.py [--root /path/to/website] [--probe]
```

- Finds the website code from the running services (systemd `WorkingDirectory` / `ExecStart` of
  node/python/php services), `/var/www`, `/srv` and any `--root` / `WEB_ROOT`; keeps only files that
  mention HGAIM or the socket (`node_modules`, `.git`, venvs skipped).
- Lists, per file, the lines about: socket, session key, history / transcript building, reply
  caching, mode, interface language, reset, and the memory / API notice text.
- Masks secrets in every snippet (key/token/password assignments, long hex/base64, IP addresses,
  e-mail addresses, URLs, `*.ts.net` / `*.local` names). Read the output before sharing it anyway.
- `--probe`: six fixed questions (no user data) over the socket with a fresh session key per mode
  (hybrid, raw), then the first four again without a key, one request at a time; the test sessions
  are reset afterwards.
- Writes `/tmp/hgaim-webdiag-<time>/web_diag.{txt,json}` and a `.tar.gz` (0600). Changes nothing.

## 2. What the website actually sends: `HGAI_REQUEST_AUDIT` (opt-in, server side)

With `HGAI_REQUEST_AUDIT=/var/lib/hgaim-v11/request_audit.jsonl` in the service environment, every
request adds one line with the request's **shape only**: field names, message length and line count,
how many lines look like `user:` / `assistant:` (a transcript sent as one message), lengths of list
fields (`history`, `messages`), whether a session key was sent and a salted hash of it (all visitors
on one hash = one shared key), mode, language, stream flag, whether the reply equals the previous reply
in the same session or overall, and the reply source and time. No message, reply, key or address is
written; the salt is random per process and never stored; file mode 0600; it stops itself at 5 MB.
Off by default; it ships with the next runtime bundle (see 5), not in the running RT4.

## 3. Local reproduction (25k INT8, this repository's server, 2026-12-18)

`web_diag.py --probe` against `run_hgai11.py serve` with the 25k model:

- **Hybrid, with session**: `Afgwv` → honest "don't know" (fallback); the same unknown word asked
  again at turn 5 produced a neural reply mixing the earlier identity answer
  ("…HG Company에서 일하는 고양이 AI가 덥듀가 더 잘 아닙니다냥"). Without a session the same
  questions were clean. So an unknown word **after** some history is answered by the model with the
  history in the prompt, and the small model mixes earlier subjects.
- **Raw, with session**: "너는 누구야?" got the previous answer word for word
  ("고양이는 상자, 가볍게 좋아해."), `identical_to_previous_turn = 1`; without a session it answered
  the question. `Afgwv` in Raw is echoed. The copy is detected (`copied_history`) and kept out of later
  prompts, but Raw shows it as generated (by design, Raw is not replaced).

These are **model/runtime** causes, reproduced without any website code. Whether the website adds its
own (shared key, transcript in `message`, cache) is what sections 1–2 find out on the Pi.

The SFT ablation (run 50232887045) points the same way: Raw `identical_to_previous` in the repro session
was 0 for the deployed 25k and 1–2 for A–D, so the new SFT data did not cure copying.
`ABLATION_SAMPLES.json` prints the actual turns side by side (`scripts/ablation_samples.py`).

## 4. Optional decoding rule against copying the previous answer (off by default)

`HGAI_HISTORY_COPY_BLOCK=n`: while answering a question that differs from the previous one, the
sampler may not reproduce any n-token run of the previous reply (`NumpyLM.generate(avoid=…)`), the
same mechanism as `no_repeat_ngram`. Every token is still sampled from the model; nothing is replaced
after generation. The same question asked again is exempt (a legitimate repeat stays possible), and
replies already excluded from the prompt are not passed. Measured effect: see the table below; it is
**not** turned on by this work, and Raw results with it on must be labelled as such.

Measured on the deployed 25k INT8 (x86, `scripts/repro_session_v12.py`, a 10-turn conversation
— the probe questions plus four more — 8 seeds, temperature 0.7; 72 turn changes per mode):

| Raw | rule off | `HGAI_HISTORY_COPY_BLOCK=4` |
|---|---|---|
| reply identical to the previous reply (different question) | 8 | **0** |
| reply sharing ≥ 60 % of its words with the previous reply | 15 | 5 |
| Guarded: same abstention sentence twice in a row (expected, not a copy) | 7 | 7 |

What replaced the copies is not better: for "너는 누구야?" after the box question the model now writes
another sentence about boxes ("고양이는 상자를 좋아해냥?"), and in some seeds it copies the reply from
**two** turns back instead (only the last reply is passed). The rule removes the visible symptom, not
the cause: with history in the prompt this model attends to its earlier answers more than to the new
question. **Recommendation: leave it off.** The real fixes are on the model side (training with
conversation-state data and more varied short replies, see the ablation in `INPUT_DATA.md`) and, for
the website, making sure every visitor and every new chat has its own session key, so one bad turn
never sits in another visitor's prompt.

## 5. Applying changes on the Pi

- **Website code** (after reading the diagnosis): `deploy/pi/web_patch.py` applies exact-text
  replacements from a small JSON spec: dry run (diff) by default; `--apply` backs up every changed file
  with a sha256 manifest under `<root>/.hgaim-patch-backup-<time>/`; refuses unless every old text
  occurs exactly the expected number of times; refuses paths outside the root; `--revert` restores
  only files unchanged since the patch. It restarts nothing and never touches Caddy or other services.
  The concrete spec (per-visitor session key, only the new message in `message`, `lang` field, notice
  text from `docs/WEBSITE_NOTICES.md`) is written once the diagnosis shows the real code.
- **Runtime** (audit, copy rule, language fixes, integer/threaded decode): through the existing
  experimental bundle path (`package_experimental_rt.yml` → `install_experimental.sh`), which verifies
  hashes, health-checks on the live socket and restores the previous drop-in exactly on failure. The
  model stays the deployed 25k; new options stay off until set in `/etc/hgaim-v11.conf`.
- Nothing here was run on the Pi by this session.
