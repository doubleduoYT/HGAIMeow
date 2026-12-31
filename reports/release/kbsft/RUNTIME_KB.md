# HGSoft knowledge base at run time (Hybrid only): verification, 2026-12-31

**Status:** verified locally, **not deployed**. The deploy decision is the owner's.

## What changed

**Data.** `data/hgsoft_kb/facts.jsonl` holds 48 verified facts and `pending.jsonl` 6 pending topics. They are
built from public sources only (`data/hgsoft_kb/README.md`).
- **Aliases:** the facts carry name aliases (regular expressions).
- **Training phrasings:** each fact has its training phrasings per language. The held-out phrasing of every fact
  is left out, so the evaluation stays held out.

**Matching.** The matching code is `hgai11/hgsoft_kb.py`. A question gets a fact only when all of these hold:
1. **It names an HGSoft entity.** A name in another word does not count ("HG" in "телефон HG").
2. **It asks about the entity.** It has a question form, or is the bare name. A task that only mentions the name
   is excluded: translate, code, story, poem, role-play, or a long pasted text.
3. **The name is not an unknown variant.** "HigraOS X Ultra" and "HG Quantum" get no answer.
4. **One fact clearly wins.** Facts are scored by word rarity (IDF) against the question. The best score must be
   at least 0.35 and 1.3× the runner-up. A question word found in no fact ("주가", "가격", "채용") counts
   against every fact, so "HGSoft 주가는 얼마야?" gets no KB answer.

Pending topics are answered "not verified yet".

**Wiring.**
- `identity_answer(..., kb=True)` is called only by the engine's Hybrid routes: `_identity`, `quick_reply`, and
  `_fast` for a bare name.
- Without `kb=True` the stored answers are unchanged, so the SFT generators that build training data from them
  produce the same files.
- The core identity intents keep their stored answers: who are you, who made you, developer, ability, service,
  unknown project.
- "HGSoft's projects" gets an updated list from the knowledge base.

**Not changed:** Raw and Guarded. Neither calls `identity_answer` nor the knowledge base; a test reads their
source to check this.

**Switch:** `HGAI_HGSOFT_KB=0` turns it off.

## Results (REL12A INT8, Hybrid, local CPU, same seeds; knowledge base on vs off)

**HGSoft knowledge set** (592 items, held-out phrasings, 8 languages):

| metric | KB off | KB on |
|---|---|---|
| ok | 0.069 | **0.507** |
| qa (one fact) | 0.042 | 0.576 |
| compare (two names) | 0.000 | 0.344 |
| unknown and pending topics answered "not verified" | 0.411 | 0.571 |
| invented names answered "unknown" | 0.438 | 0.469 |
| ok from the model alone | 0.012 | 0.010 |

**By language** (KB off → on):

| ko | en | ja | zh-Hans | zh-Hant | ru | es | pt |
|---|---|---|---|---|---|---|---|
| 0.091 → 0.377 | 0.104 → 0.545 | 0.068 → 0.534 | 0.055 → 0.575 | 0.068 → 0.548 | 0.027 → 0.466 | 0.068 → 0.493 | 0.068 → 0.521 |

**General sets** (chat, code, translation, tone, context, identity in 8 languages):

| set | metric | KB off | KB on |
|---|---|---|---|
| rel10 (280 items) | ok | 0.250 | **0.257** |
|  | lang_ok | 0.986 | 0.986 |
|  | code_content | 0.188 | 0.188 |
|  | translate_content | 0.000 | 0.000 |
|  | sound (form) | 0.971 | 0.971 |
|  | identity_content | 0.482 | 0.518 |
| rel12 (171 items) | ok | 0.409 | 0.409 |
|  | lang_ok | 0.988 | 0.988 |
|  | sound | 0.965 | 0.965 |

**Changed replies:**

| set | changed | which items | ok before → after |
|---|---|---|---|
| rel10 | 14 of 280 | all identity | 11 ok → ok, 2 failed → ok, 1 failed → failed |
| rel12 | 8 of 171 | all "projects" | 8 ok → ok |

**Unchanged:** every code, translation, chat, tone, context and arithmetic reply was the same text.

**Routes over the rel9–rel15 sets:** only identity items take a knowledge-base route:
- `hgai-vs-hgaim` 21;
- projects 16;
- `hgsoft-doubdu` 1.

**Story and calculation items:** none route to the knowledge base, so their replies cannot change.

**Unit and suite tests:**
- `test_hgsoft_kb_runtime` covers:
  - fact choice;
  - mentions and tasks not answered;
  - invented variants;
  - the switch;
  - unchanged stored answers;
  - the formal register;
  - Raw and Guarded untouched.
- The full local suite: 557 tests, 2 failures. Both also fail on a clean checkout of the previous commit, from
  local generated files; CI skips both.

## Fixed during verification

1. **First version: general scores fell.** rel10 0.250 → 0.225 and rel12 0.409 → 0.368.
   - The cause was the form check. It counts two adjacent names with a shared prefix ("HGAIM … HGAIMeow",
     "Unity UniBlocks") as a stutter.
   - The `hgai-vs-hgaim` fact and the runtime project list were reworded so no such pair stands next to each
     other. The facts are the same.
2. **Trimming tried and rejected.** Trimming flagged answers to their first sentence fixed the general sets, but
   it cut the HGSoft set to 0.387. Rewording only the two texts the general sets reach keeps both.

## Known limits

- **ko is the weakest language (0.377).**
  - Korean questions are often worded far from the fact texts.
  - "몇 개 언어 할 줄 알아?" without a name gets no answer, because the knowledge base needs a named entity.
- **Two facts sometimes tie** (score ratio under 1.3). The question then gets no KB answer and the model replies.
- **Topic coverage.** "summary" (0.0) and "brand" (0.083) are not covered; the model answers them alone.
- **Wrong fact on the held-out phrasings:**

  | kind | wrong / all |
  |---|---|
  | qa | 18 / 384 |
  | compare | 23 / 128 |

## Deploy

**Not deployed.**
- **Raw web chat:** a deploy would not change it.
- **What would change:** only Hybrid answers to HGSoft questions.
- **To roll back:** set `HGAI_HGSOFT_KB=0`, or redeploy the previous bundle.
- **Already packaged:** `package_experimental_rt.yml` includes the two data files in the bundle.
