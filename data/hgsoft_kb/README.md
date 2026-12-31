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

## What is still missing (`pending.jsonl`, 6 items)

- **HGDE**;
- **XOPos HGSoft Edition**;
- **C:U 3D**: the timeline mentions a "C:U 3D mode switch" under review on 2026-12-19, and the Archive lists
  "Casualties: Unknown 3D" as ended. Whether these are the same project is not stated.
- **HG Account** and **HGAI API**;
- **the Status and Stats pages.**

Questions for the owner:
- **The Archive page shows "undefined"** for Casualties: Unknown 3D's dates, version and downloads. That looks
  like a website bug.
- **The HigraOS Beta v0.4.3e date.** The timeline lists it three times: 2026.07.31 (Entry release), 2026.08.10
  and 2026.10.20. The facts use no date for v0.4.3e.

## SFT candidates and evaluation

**Candidates:** 2,230 dialogues from 34 facts.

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

**The 20,000 target is not met, on purpose.** There are 34 verified facts, and more rows would only repeat or
translate the same sentences.

**Evaluation:** `data/eval_release/hgsoft_kb_v1.jsonl`, 456 items, never trained on.
- Held out:
  - the last question phrasing of every fact and language;
  - a comparison template of its own;
  - four premises;
  - three of the unverified topics (HGDE, XOPos HGSoft Edition, HG Account);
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
