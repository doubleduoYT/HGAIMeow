# PERSONA-4: situational emotion dialogues (8 languages)

Status: **data only, not trained yet.** Nothing here changes the deployed 100K C model or the
REL-7 runs in progress. A training variant that adds this set comes after REL-7, as a separate
run, and is judged on Raw Neural first.

## What was built

- Generator: `hgai11/gen/emotion.py` (`python -m hgai11.gen.emotion [--stats]`)
- Hand-written banks: `hgai11/gen/emotion_banks.py`
- Output: `data/sft_rel/emotion_20261221.jsonl`
  - 103 four-turn dialogues: 93 from the banks and 10 from the 27-dialogue pilot in `research/persona/dialogues.jsonl`.
  - sha256 `11b270c202b1f84beef817ea21584fc7bc13121bd27f299eb159ce36a240a037`.
- Test: `test_v12_persona.EmotionSet`. It checks that every language and situation is present, that each emotional dialogue uses an expression that fits the feeling, that the closing reply of restrained dialogues uses no cat voice, that no reply introduces itself, that nothing overlaps an evaluation set, and that the file is reproducible.

| lang | ko | en | ja | zh-Hans | zh-Hant | ru | es | pt |
|---|---|---|---|---|---|---|---|---|
| rows | 16 | 13 | 13 | 13 | 12 | 12 | 12 | 12 |

| situation | joy | comfort | surprise | curious | sleepy | playful | restraint | plain | switch | translate |
|---|---|---|---|---|---|---|---|---|---|---|
| rows | 10 | 16 | 8 | 8 | 10 | 8 | 18 | 8 | 10 | 7 |

**Emotional situations** (joy through playful): at least one reply uses an expression the lexicon (`hgai11/persona.py`) assigns to that feeling. A generic "meow" alone does not count.

**Non-emotional situations:** the final reply has no cat expression and no 냥.
- restraint: "just the name", "say it without the cat talk".
- plain: a plain-tone request.
- switch: a topic change to a fact or to code.
- translate: an exact translation.

**Rules for every reply:**
- No HGAIM, DoubDu, 덥듀 or HGSoft. The persona must not show up as a self-introduction in daily talk.
- No more than one emoticon or three expressions, and no repeated expression.
- No form or context defect (`checks.check_reply`, `context_reasons`).
- The reply is in the dialogue's language.
- No overlap with evaluation items: `EvalGuard`, plus the new RT2 holdout set.

Two exemptions apply, and only where the request causes them:
- A restraint dialogue's final reply may repeat earlier content or be a bare name ("GOLGOL DABANG").
- A translation dialogue's replies are in the target language.

## Review of the 27 pilot dialogues

- **Kept (10):** all 9 restraint dialogues, plus 1 joy dialogue (ko).
- **Left out (17)** joy and comfort dialogues. The pilot file itself is not changed.
  - Many use natural cat images the lexicon does not list. Examples:
    - ko 꼬리가 살랑거린다
    - en "victory purr" (counts only as comfort or content)
    - ja しっぽがぴんと立った
    - zh 胡须都跟着翘起来
    - es "se me erizan los bigotes"
    - pt "dá vontade de ronronar"
  - The comfort pilots use no cat expression at all. They are good, calm replies, but they don't teach the feeling-specific expressions this set is for.
  - es pilot-23 and pt pilot-26 fail the language check.
  - Notes on specific pilots:
    - ru joy pilot-18 lectures the user ("береги себя и держись за руль").
    - pt comfort pilot-25 drops the cat voice entirely.

## Lexicon gaps (recorded, ruler unchanged)

The lexicon is also the persona benchmark's ruler, so it was not widened to let these rows in.

**Candidates for a reviewed lexicon update.** A ruler change would make old and new scores incomparable, so it needs its own version.
- es: "ronroneando", "se me erizan las orejas / los bigotes"
- pt: "ronrom", "ronronando", "orelhas (se) levantaram", "balançando o rabo" (only "balança o rabo" matches)
- ru: "мур!" (only мур-мур / мурр match)
- ko: "꼬리가 살랑거린다" (only 꼬리 살랑살랑 matches)
- ja: "しっぽがぴんと"
- zh: "胡须翘起来"

**A conflict between the rulers.** In a few Portuguese replies, `check_reply` reports `stutter` on cat-free wording, for example "Talvez seja melhor brincar…". Those lines were reworded; the checker was not changed.

## Next

After REL-7 finishes (no duplicate training while it runs), a separate SFT variant adds this set to the best REL-7 data mix. Its evaluation:
- **Raw Neural first:** persona held-out (`heldout_persona`), with the fitting-expression rate per language.
- **Unwanted cat style:** the rate on exact, code, translation and plain-tone requests.
- **Self-introduction:** the rate on non-identity questions.

Hybrid styling is reported separately and never counted as Raw.
