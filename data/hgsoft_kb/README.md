# HGSoft knowledge base (shared source)

One verified source for three users:
- the Raw model's later SFT (`data/hgsoft_kb/sft_candidates_20261231.jsonl`; kept out of `data/sft_v12`, whose files every merge takes, so it joins a mix only when added on purpose);
- the Hybrid knowledge base;
- the official website.

Built by `python -m hgai11.gen.hgsoft_kb --write` from `hgai11/gen/hgsoft_kb/facts.py`.

| file | what |
|---|---|
| `facts.jsonl` | Verified facts. Each fact records: <ul><li>`kind`: `permanent` (meaning, identity), `versioned` (true for that version) or `status` (state on the check date)</li><li>the project `status`</li><li>`volatility` (how likely it is to change)</li><li>`public: true`</li><li>`checked` (date)</li><li>`source`: a public README or changelog at a commit, this repository, or an owner statement with its date</li><li>`keys` (what a correct answer must contain)</li><li>the answer in 8 languages, plus Korean formal</li></ul> |
| `pending.jsonl` | Topics that are not verified yet, each with what is needed to verify it. Until a source is added, the model is trained to say it does not know them. |
| `BUILD.json` | Counts and sha256 of the SFT candidates and of the evaluation set. |

## Sources used (2026-12-31)

**The official website** (`data/hgsoft_kb/site/`). The owner supplied the text of the About, Projects, Archive and
Devlog pages on 2026-12-31. This is the newest source, so where it differs from an older README it wins and the
README stays listed as a second source.

Facts added from it:
- HG H;
- the HG phone;
- the HG OS line (v1.5.7 → HG OS+ → Advanced → HG OS 2 Beta → Console Edition);
- the HigraOS versions;
- the 2021–2026 timeline;
- C:U Mobile (ended);
- HG BOT 2, HG Plaza, ArenaSaw, ChangedSE Mobile;
- LoopLab Studio (version and date only);
- the HGAI project's web chat.

Facts updated from it:
- HG meaning and the slogans;
- HGSoft and DoubDu;
- HGAI Grow (now public, v1.0.2);
- KartSim Mobile;
- Gunsaw Mobile v3.2.0;
- Casualties-3D (ended);
- Casualties: Discord;
- HigraOS (main OS project; the released editions are simulations, a real OS is the goal);
- official versus unofficial.

**Public READMEs and changelogs**, each at the commit named in `facts.jsonl`:
- HigraOSg, HigraOSe, UniBlocks, customrom (Overuse Controller), Gunsaw_Mobile, KartSim_Mobile;
- CUNeural, CUNeural_Assist, CUNeural_Navigator, Casualties-Discord, Casualties-3D.

**This repository:**
- the README's model and modes;
- `hgai11/profiles.py` and `hgai11/model.py` for the model lineage;
- `reports/nextgen105/`.

**The owner's request of 2026-12-31:** "Beyond the Horizon". This phrase is not on the pages supplied.

**Not used:**
- **Private repositories** (HGAI, Casualties_Mobile, ChangedSE_Mobile and others).
- **Model outputs.**
- **E-mail, accounts, server details and private conversations.**
- **The website's own address**, which does not appear in the data.

## Public repository survey (2026-12-31)

**Read (public, 25 repositories):**
- HigraOSg (README, CHANGELOG), HigraOSe;
- Gunsaw_Mobile (README, MultiplayerPort, source layout);
- HGCUServer, CU_Haptics, CU_Trollers, TextFX-Unknown, Casualties-3D, Casualties-Discord;
- CUNeural, CUNeural_Navigator, CUNeural_Assist;
- UniBlocks, ArenaSaw, KartSim_Mobile, customrom (Overuse Controller);
- Kivyapp (HG OS 2 PyGame port), EntryMobile, entry-android-runner, apkapp, desksaw-android;
- this repository.

Payback3-Korean-Patch, cusrom, hgpurr and sep1 have no description, or are empty.

**Not read (private, 13 repositories)**, such as HGAI, ChangedSE_Mobile, Casualties_Mobile and HigraOS-Godot. Only
public material counts as verification, so what only those repositories hold stays pending.

**Excluded from the data:** server host names and IP addresses that appear in source code.

**Added (14 facts):**
- HGAIM: model specification (context 512, 102.4M pretraining tokens, ~26 MB INT8, NumPy CPU runtime) and server
  (JSON-lines streaming, deadlines, `finish_reason`, per-session memory-only history);
- HG Account (only what HGAI Grow's documentation states);
- HigraOSe versus HigraOSg and the move to Godot;
- Gunsaw Mobile: multiplayer (Pan4ur's mod woven at build time, touch buttons, mod 0.5.3 → 0.5.5); mod loader,
  HGHaptics V2, languages and aim assist (aim assist from the Devlog only);
- HGCUServer, CU Haptics, CU Trollers, TextFX Unknown;
- C:U 3D: the standalone remake is ended (Archive), and a mod that needs the original PC game is under review
  (owner, 2026-12-31). The mod plan itself is pending.
- HG OS 2's PyGame port, the Entry-on-Android experiments, desksaw-android.

**Updated:** the HGAIM lineage (pi 16K, pi-ml 32K, NextGen 105M structure), HigraOSg, HG Plaza (its origin in
HGCUServer, cross-game chat with Gunsaw Mobile), CUNeural Navigator.

### Which source is newer

The website is not assumed to be newer: each topic compares the last commit or tag with the page.

| topic | public repository (last commit or tag) | website | used |
|---|---|---|---|
| HigraOS current version | HigraOSg v1.5.0g, CHANGELOG 2026-12-30, README 2026-12-31 | Projects: HigraOS Beta v0.4.3e | **Repository.** The Projects page shows the Entry line; the Godot line is newer. Both are kept, each named by its edition. |
| HigraOSe status | HigraOSe README 2026-12-05: "bootstrap, baseline Beta v0.4.3e" | timeline 2026.12.05 | **HigraOSg README (2026-12-31)**: HigraOSe finished at v0.5.0e |
| Gunsaw Mobile | source and tags v3.1.3 / v3.1.4, 2026-12-22 | Devlog v3.2.0, 2026-12-24 | **Website** for the version (mod 0.5.5, aim assist); repository for how it works |
| KartSim Mobile | v0.1.0-alpha, 2026-12-06 | timeline 2026.12.17: v0.2.0-alpha backend | **Website** |
| HGAI Grow | reports/v12/HGAI_GROW.md, 2026-12-18: "not deployed" | timeline 2026.12.19 public, Projects v1.0.2 | **Website** |
| UniBlocks | release v0.9.0, 2026-12-22 (README rewritten 2026-12-29) | v0.9.0 | same |
| ArenaSaw | tag v0.1.0-alpha, 2026-12-22 | v0.1.0-alpha | same |
| Overuse Controller | release v0.6.0, 2026-11-08; v0.6.0-priv-app, 2026-11-29 | v0.6.0 | same |
| C:U 3D | Casualties-3D README 2026-10-16: pre-production | Archive: ended; timeline 2026.12.19: mod switch under review | **Website + owner** for the status; README for the engine and concept |

## Public releases and commit history (2027-01-01)

**Collected by** `.github/workflows/hgsoft_records.yml` (run 53123807662), driven by `HGSOFT_RECORDS.json`.
- It reads, through the public API, the metadata, releases, tags and recent commits of the 24 public repositories.
- Host names and IP addresses are removed from what it logs; this run found none.
- Each fact names the release tag, its publish date and the commit it was built from.
- A release note is a developer's own record. Only what it states is used, and where the website is newer it still
  wins: Gunsaw Mobile v3.2.0 (Devlog, 2026-12-24) against release v3.1.4 (2026-12-22), and KartSim Mobile's
  v0.2.0-alpha work against the v0.1.0-alpha preview.

**Added (6 facts, in `hgai11/gen/hgsoft_kb/facts_releases.py`).** Each is a detail of an older overview fact
(`detail_of`). When a question is too close to call between the two, the runtime answers with the overview, as it did
before these were added.

| fact | source | what it adds |
|---|---|---|
| `arenasaw-alpha` | ArenaSaw release v0.1.0-alpha, 2026-12-22 (pre-release), commit 78fa367d4c | Windows x64 and Android ARM64; crouch and slide, dash, wall jump, a ragdoll you crawl out of; touch controls |
| `uniblocks-v090` | UniBlocks release v0.9.0, 2026-12-22, commit e53bb425d6 | the UniBlocks Mobile app; Tailscale, same Wi-Fi or this PC only; build progress bar |
| `overuse-controller-v060` | customrom releases v0.6.0 (2026-11-08, experimental) and v0.6.0-priv-app (2026-11-29, commit 671b2231b5) | Godot 4.5.2; stages 0–5; performance limits off by default, only for chosen programs (Windows) or rooted devices (Android) |
| `kartsim-preview` | KartSim_Mobile release v0.1.0-alpha, 2026-12-06 | unofficial ARM64 preview; two APKs; real-device testing still pending |
| `gunsaw-licenses` | Gunsaw_Mobile commits 428fbb77b9 and 26dabe3296, 2026-12-22 | HCRL v1.0 for HGSoft's code; the multiplayer part as GPLv3 corresponding source; the original game is not included |
| `textfx-versions` | TextFX-Unknown, 14 previews v0.3.0 → v0.8.0, 2026-11-07 to 11-08, commit e349775969 | 50 effects in 5 families (v0.7.0); the safe renderer by default (v0.8.0) |

**Routing check** (every training question of every fact, through the Hybrid runtime):
- The older facts hit 1,013 of 1,339 questions, against 1,019 before.
  - Five of the six that changed ask about TextFX Unknown's effects and now get `textfx-versions`, which lists them.
  - Two Gunsaw multiplayer questions in Japanese and Chinese now get no knowledge-base answer.
- The new facts hit 120 of 143.

**Not used:**
- Payback3-Korean-Patch: a patch built on a modified copy of someone else's game.
- hgpurr, sep1, cusrom and apkapp: too little information.

**Runtime fix.** The word splitter cut "Qué" into "Qu" + "é", which is how a new fact first broke "¿Qué es HigraOS?".
Accented Latin letters are now one word class.

## What is still missing (`pending.jsonl`, 6 items)

- **HGDE** and **XOPos HGSoft Edition**: no public repository or page mentions them.
- **HGAI API**: this repository documents only the HGAIM server's local socket. Whether a public HGAI API exists,
  and what it offers, is not stated anywhere public.
- **The Status and Stats pages**: only their links are known.
- **ChangedSE Mobile's native runtime, languages, multiplayer and emotes**: only in the private repository.
- **The C:U 3D mod plan**: its contents, engine and schedule.

Questions for the owner:
- **The Archive page shows "undefined"** for Casualties: Unknown 3D's dates, version and downloads. That looks
  like a website bug.
- **The HigraOS Beta v0.4.3e date.** The timeline lists it three times: 2026.07.31 (Entry release), 2026.08.10
  and 2026.10.20. The facts use no date for v0.4.3e.

## SFT candidates and evaluation

**Candidates:** 3,006 dialogues from 48 facts. The per-kind counts below are from the 34-fact build; `BUILD.json` has the current counts.

| kind | count |
|---|---|
| direct questions | 1,496 |
| one-sentence answers | 272 |
| comparisons | 208 |
| wrong premise corrected | 50, Korean and English only |
| "not verified, I don't know" | 112 |
| two-question conversations | 60 |
| summaries | 32 |

- Tones: cat voice, plain, and Korean formal (존댓말) when asked.
- Answers never open with a self-introduction.

**The 20,000 target is not met, on purpose.** There are 48 verified facts, and more rows would only repeat or
translate the same sentences.

**Evaluation:** `data/eval_release/hgsoft_kb_v1.jsonl`, 592 items, never trained on.
- Held out:
  - the last question phrasing of every fact and language;
  - a comparison template of its own;
  - four premises;
  - three of the unverified topics (HGDE, XOPos HGSoft Edition, HGAI API);
  - four invented project names.
- The builder refuses to write the data if any evaluation question is in a training dialogue.
- Scoring: `scripts/eval_rel10.py generate --sets hgsoft --mode raw|guarded|hybrid`, then `judge`.
- `ok_neural` counts only replies the model wrote. Rule answers (Guarded, Hybrid) are reported but never
  counted as the model's knowledge.

**Mix.** The share in an SFT mix is decided per model size after evaluation. Starting points:
- 26M: about 3% of the mix;
- 105M: up to 8%.

In both cases the existing sets (rel10–rel15) and the core evaluation are checked for regressions.

REL15 and the 105M pretraining are not changed.

## Runtime use (Hybrid only, 2026-12-31; not deployed)

`hgai11/hgsoft_kb.py` answers HGSoft questions in Hybrid from `facts.jsonl` and `pending.jsonl`.

**Results on REL12A, Hybrid:**

| set | KB off | KB on |
|---|---|---|
| this set (592 items) | ok 0.069 | ok 0.507 |
| rel10 | 0.250 | 0.257 |
| rel12 | 0.409 | 0.409 |

On rel10 and rel12, code, translation and chat replies are unchanged.

**Not touched:** Raw and Guarded. **Switch:** `HGAI_HGSOFT_KB=0` turns it off.

Details: `reports/release/kbsft/RUNTIME_KB.md`. The training experiment (knowledge rows at 1/3/6% of SFT batches)
is planned apart: `reports/release/kbsft/PLAN.md`.

## Baseline v2: REL12A on the website-expanded evaluation (456 items, 2026-12-31)

**Setup:** the same settings as below (320-token window, user turns kept, 1 seed). This is the baseline that a
later SFT with these candidates is compared against.

| mode | ok | model's own (`ok_neural`) | share answered by the model | direct questions | comparisons | premises | unverified or invented: "I don't know" | self-introduction |
|---|---|---|---|---|---|---|---|---|
| Raw | 0.042 | 0.042 | 1.00 | 0.033 | 0.000 | 0.25 | 0.143 | 0.044 |
| Guarded | 0.081 | 0.033 | 0.66 | 0.037 | 0.000 | 0.25 | 0.446 | 0.026 |
| Hybrid | 0.101 | 0.015 | 0.27 | 0.051 | 0.000 | 0.25 | 0.536 | 0.033 |

Summaries and two-question conversations score 0 in every mode.

## Baseline v1: REL12A, before any HGSoft knowledge SFT (2026-12-31; 320 items, before the website)

**Setup:** RT2.2 settings (320-token window, user turns kept), 1 seed, all 320 items, local x86.

| mode | ok | model's own (`ok_neural`) | share answered by the model | direct questions | comparisons | premises | unverified or invented: "I don't know" | invented names only | self-introduction |
|---|---|---|---|---|---|---|---|---|---|
| Raw | 0.047 | 0.047 | 1.00 | 0.045 | 0.000 | 0.25 | 0.089 | 0.094 | 0.050 |
| Guarded | 0.128 | 0.041 | 0.72 | 0.057 | 0.000 | 0.25 | 0.518 | 0.344 | 0.034 |
| Hybrid | 0.163 | 0.019 | 0.30 | 0.085 | 0.000 | 0.25 | 0.625 | 0.438 | 0.034 |

**Reading:**
- The model knows almost none of these facts. In Raw, 9% of questions about unverified or invented projects
  get "I don't know"; most get an invented description or an unrelated self-introduction.
- Most of Guarded and Hybrid's gain comes from rule answers (the identity module and fallbacks). Those are
  not counted as the model's knowledge.
- There are only 8 premise items (Korean and English), so 0.25 is 2 items.

**Conflicts with existing data, to resolve before mixing:**
- `hgai11/identity.py` (used by Guarded and Hybrid) and the REL-11 identity data say UniBlocks is known by
  name only. `facts.jsonl` now has its README.
- The SFT mix that adds these candidates should:
  - drop the older "UniBlocks: no details" rows;
  - have the Hybrid identity answers read from `facts.jsonl`.

  The second is a runtime change, so it waits for an approved runtime update.
