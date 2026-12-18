# HGAI Grow — community-assisted training data (backend v1)

Status: implemented and unit-tested in this repository (`hgai_grow/`, `scripts/grow_admin.py`,
`test_hgai_grow.py`). **Not deployed**: no server, Caddy route or website page was changed.
The website front end lives in the separate HGAI repository and is not part of this change.

## Data flow

```
visitor ──POST /grow/v1/submissions──▶ consent + license check ─▶ rate limit ─▶ automatic screen
                                                                   │ hard fail → rejected (auto-screen)
                                                                   ▼
                                                     pending (flags + recommendation)
                                                                   │ named moderator (token → name)
                                                                   ▼
                                             approved / rejected (audit log)
                                                                   │ export (re-checked vs eval sets)
                                                                   ▼
                       grow-vNNNN/{sft.jsonl, preferences.jsonl, manifest.json (sha256)}
                                                                   │
                                                                   ▼
                    periodic continued SFT on CI runners (merged like the personality set)
```

The model is never updated online, and nothing is trained without approval. The Pi only runs the
collector (standard library: sqlite3 + wsgiref; no PyTorch, measured by a test that blocks `torch`).

## What a submission can be

| kind | fields | goes to |
|---|---|---|
| example | prompt, answer, optional context (≤ 8 turns) | sft.jsonl |
| persona | prompt, answer in HGAIM's voice | sft.jsonl (category grow-persona) |
| correction | prompt, model_answer, corrected answer | sft.jsonl + preferences.jsonl (chosen/rejected) |
| comparison | prompt, answer, answer_b, preferred a/b/tie | preferences.jsonl |
| rating | prompt, answer, rating 1–5 | preferences.jsonl |

## Safeguards

- **Consent**: `consent: true` and `consent_version: "grow-consent-1"` and `license_confirmed: true` are required;
  the consent text (ko/en) is served at `/grow/v1/consent`. Contributors get a receipt and can check status or
  withdraw (`DELETE`); withdrawn rows are deleted and left out of later exports.
- **Attribution**: optional display name only when `attribution: true`; names containing personal data are dropped.
- **Privacy**: client addresses are stored only as a salted HMAC (rate limiting); a test checks the raw address
  is not in the database. Rejected outright: e-mail, phone numbers, Korean resident numbers, Luhn-valid card
  numbers, API keys/tokens, private host names (`*.ts.net`, `*.local`, …).
- **Spam / corruption**: repeated characters, control characters, replacement characters (rejected); many links,
  low word diversity (flagged).
- **Poisoning**: prompt-injection phrases (8 languages partly), identity tampering (answers that say HGAIM was
  made by another company) are flagged for moderators.
- **Duplicates**: exact (normalised content hash) → rejected; near duplicates (5-gram Jaccard ≥ 0.8) → flagged.
- **Benchmark contamination**: the same `EvalGuard` as every other training path; an overlap with a held-out
  evaluation question or website reference answer is rejected at intake and re-checked at export.
- **Moderation**: decisions need a moderator identity taken from the bearer token (`HGAI_GROW_ADMIN_TOKENS` =
  `name:sha256(token)` pairs; tokens are never stored in clear), cannot approve a hard-rejected item without an
  edit that passes the checks, and are written to an audit table. CLI for shell access: `scripts/grow_admin.py`.
- **Limits**: 32 KB request body, 4,000 characters per text, 20 submissions/hour and 100/day per client
  (configurable), JSON only, no internal errors leaked.
- **Recommendation, not approval**: the automatic review outputs `reject`, `needs_attention` or `looks_ok`; only a
  moderator approves. No external LLM API is used.

## Running (not done here)

```
HGAI_GROW_SALT=<random> HGAI_GROW_ADMIN_TOKENS="doubdu:<sha256>" \
  python -m hgai_grow --db /var/lib/hgai-grow/grow.sqlite --export-dir /var/lib/hgai-grow/exports \
  --host 127.0.0.1 --port 8790 --trust-proxy --allowed-origin https://<site>
```

Then a reverse-proxy route `/grow/v1/*` → `127.0.0.1:8790` would be added by the owner. Memory: one Python
process with sqlite (no model).

## Open items

- License for published community data: CC BY 4.0 is the default in code and consent text; the owner should confirm.
- Website UI (submission form, correction button on answers, moderation page) in the HGAI repository.
- Merging exports into SFT: done — `scripts/merge_extra_sft.py --grow DIR` loads every export with
  `hgai_grow.dataset.load_sft` (manifest hash, consent/licence/reviewer per row, withdrawn ids dropped
  across versions), then the leak audit runs as for any merge.
- A website on another origin: `--allowed-origin` now also answers the browser's CORS preflight
  (OPTIONS) for that origin only; moderator routes additionally allow `Authorization`.
