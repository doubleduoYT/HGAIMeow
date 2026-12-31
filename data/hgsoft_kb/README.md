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

**Public READMEs and changelogs**, each at the commit named in `facts.jsonl`:
- HigraOSg, HigraOSe, UniBlocks, customrom (Overuse Controller), Gunsaw_Mobile, KartSim_Mobile;
- CUNeural, CUNeural_Assist, CUNeural_Navigator, Casualties-Discord, Casualties-3D.

**This repository:**
- the README's model and modes;
- `hgai11/profiles.py` and `hgai11/model.py` for the model lineage;
- `reports/v12/HGAI_GROW.md`;
- `reports/nextgen105/`.

**The owner's request of 2026-12-31:**
- HG = High Grade, Horizon Gateway;
- the mottos "Beyond the Horizon" and "Explore. Create. Innovate.".

**Not used:**
- **The official website.** Its address in this repository (`hgsoft.tailfbbc9a.ts.net`) answers 404 on the
  standard port. The pages on port 8443 cannot be reached from the build environment. About, Projects,
  Archive and Devlog are therefore not read yet.
- **Private repositories** (HGAI, Casualties_Mobile, ChangedSE_Mobile and others).
- **Model outputs.**
- **E-mail, accounts, server details and private conversations.**

## What is still missing (`pending.jsonl`)

- HG H and the HG phone;
- HG OS, HG OS+, HG OS Advanced, HG OS 2 and Console Edition: order, years and differences;
- HGDE;
- XOPos HGSoft Edition;
- C:U Mobile, C:U 3D, ChangedSE Mobile, ArenaSaw, LoopLab Studio;
- HG BOT 2, HG Plaza (beyond its mention in Gunsaw Mobile), HG Account, HGAI API;
- the Status and Stats pages;
- the 2021–2023 history.

To add them, either:
- save the website's About, Projects, Archive and Devlog pages under `data/hgsoft_kb/site/` (HTML or text); or
- make the pages reachable.

Then each item moves to `facts.py` with its page as the source.

## SFT candidates and evaluation

**Candidates:** 1,726 dialogues.

| kind | count |
|---|---|
| direct questions | 968 |
| one-sentence answers | 176 |
| comparisons | 128 |
| wrong premise corrected | 50, Korean and English only |
| "not verified, I don't know" | 320 |
| two-question conversations | 60 |
| summaries | 24 |

- Tones: cat voice, plain, and Korean formal (존댓말) when asked.
- Answers never open with a self-introduction.

**The 20,000 target is not met, on purpose.** There are 22 verified facts, and more rows would only repeat or
translate the same sentences. The count grows with the verified facts once the website pages are read.

**Evaluation:** `data/eval_release/hgsoft_kb_v1.jsonl`, 320 items, never trained on.
- Held out:
  - the last question phrasing of every fact and language;
  - a comparison template of its own;
  - four premises;
  - three of the unverified topics (HGDE, LoopLab Studio, HG BOT 2);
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

## Baseline: REL12A, before any HGSoft knowledge SFT (2026-12-31)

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
