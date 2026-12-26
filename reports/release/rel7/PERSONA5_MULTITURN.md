# Multi-turn persona set (six turns): context carry and topic changes

Generator: `hgai11/gen/persona_multi.py` (+ `hgai11/gen/persona_multi_banks.py`)
File: `data/sft_rel/persona_multi_20261223.jsonl`
sha256: `2cbe42f4a2e2890dddf502046d91d82ae5709b700caa672796d9b89821eddb5d`
Rows: 40 (8 languages x 5 dialogues, 6 turns each)
Status: **data only, not trained yet.** Prepared for the follow-up SFT run. The next-generation
comparison (run 51272375216) and the ARM/quantization run (51272965472) keep the data and the
settings they were started with; nothing here enters them.

## Why this set exists

The deployed experimental model (`v11-pi-ml-100k-rsa-experimental-50751981313-rt2`) fails most
visibly on two things that only show up after several turns:

1. it keeps the cat voice on an answer the user asked plainly for, once the subject changes;
2. it loses the concrete detail from the first turn when the user refers back to it.

Both are invisible in a two-turn set. The existing `emotion_20261221.jsonl` (103 rows, four
turns) covers the feeling itself; this set covers what happens across six.

## Shapes

| situation | rows | the dialogue | what the closing reply must do |
|---|---|---|---|
| `emo_switch` | 16 | reacts to a feeling, then the user asks for a fact or for code | answer only that, with no cat expression and no 냥 |
| `carry` | 8 | a detail in turn 1, referred back to in turn 3 without repeating it | use the detail again, warmth kept |
| `unknown` | 8 | the user presses for a number the assistant cannot know | say so in plain words, with no digit anywhere |
| `switch_back` | 8 | the subject leaves for a plain question and then comes back | pick the first subject up again (the *middle* reply is the one kept plain) |

Facts used after a switch are limited to ones that do not change: the number of months in a
year, the widest ocean, the largest planet, the legs of a spider, the boiling point of water at
sea level, the colours of a rainbow. No dialogue introduces HGAIM or its developer.

## Validation

Every row passes `hgai11.gen.emotion.check` unchanged — fitting expression for the feeling
(`persona.suits`), no excess (`persona.excessive`), no self-introduction, no form or context
defect (`checks.check_reply` + `checks.context_reasons` against the turn's history), each reply
in the dialogue's language, no overlap with either evaluation set (`EvalGuard` over the
persona/eval items and over `holdout_eval`) — plus the rules the six-turn shapes add in
`persona_multi.extra_reason`. `carry` and `switch_back` are checked as their feeling, because
`emotion.check` keys the "no cat style at the end" rule off the situation name and those two
stay warm to the last turn.

Nothing is rewritten: a dialogue that fails is printed and left out. The committed file is the
output of `python -m hgai11.gen.persona_multi`, and `test_v12_persona.MultiTurnSet` regenerates
it to check that the file still matches the generator, that no row leaks into evaluation, that
every `emo_switch` closes plainly and that no `unknown` refusal contains a digit.

Review: AI-reviewed, not approved by a native speaker of every language — same standing as the
emotion set. License: project-original (HGSoft / DoubDu), hand-written with AI-assisted
drafting, no external dataset text.

## Drops seen while writing it, and what they mean

Of the 40 dialogues, 7 failed on the first pass and were rewritten rather than exempted:

| drop | cause |
|---|---|
| `eval_overlap:span` (en, ru, es, pt, zh-Hant) | "how many months in a year" / "boiling point of water" phrasings sit in `holdout_eval`; the facts were swapped for the widest ocean and the legs of a spider |
| `defect:repeated_word` (zh-Hans, zh-Hant) | "一年有12个月，从一月一直数到十二月" repeats 月 three times |
| `defect:language_mismatch` (es) | a short Spanish sentence ending in "100 grados Celsius" is detected as English; lengthening it fixed the detection |
| `defect:stutter` (pt) | **a false positive**; the rule was narrowed on 2026-12-23, see below |

### Validator false positive: `stutter` on Portuguese and Spanish — fixed 2026-12-23

`checks.check_reply` flagged two adjacent words as a stutter when they shared their first three
letters (`hgai11/checks.py`, the `a[:3] == b[:3]` branch). Portuguese "o que **quer**" and
Spanish "lo **que quie**re" tripped it: "que" and "quer" share "que". That rejected a correct
reply, costing Guarded Neural a good answer and lowering the measured form score for pt and es.
The dialogues in this set were reworded around it; the rule itself is now narrowed.

The branch exists for Korean, where one stem is restarted with another ending ("산책하거나
산책하지", "Gunsaw는 Gunsaw를"). It also catches the invented-word loops this model produces in
English ("the symbolic symploy", "typical typically"), so it is kept outside Korean, but there it
now needs two content words of four letters or more: not a stopword of any supported language
(`_STOPWORDS` already lists *que*, *the*, *de*, *la*, *и* …) and not two numbers side by side.

Before / after over every assistant reply this repository stores — 35,425 replies in
`data/**/*.jsonl` and in the recorded evaluation reports:

| | replies flagged `stutter` |
|---|---|
| before | 215 |
| after | 189 |

All 26 that changed are false positives: 21 are two numbers side by side — operands or years
("146 - 144 = 23", "1965-1967", "809 + 807") — and 5 are a three-letter word next to a longer one
("num nums", "dwl dwles"). The pt/es *que* replies are not in the count because this set was
reworded before the rule was fixed. Every invented-word loop stays flagged
("symbolic symploy", "smomaly smogoted", "ednnjbjbj ednjb"). In the REL-7 headline evaluation
(`reports/release/eval_100k_c_raw_utf8on.json`, 1,163 replies) exactly one reply loses the
reason, and it is still rejected for other reasons, so **no gate number moves**.

One consequence is recorded in `test_rel_arith.py`: `data/sft_rel/arith_steps_20261221.jsonl` is
generated by rejection sampling against this validator, so a fresh build no longer reproduces it
byte for byte (252 candidates that were rejected as stutters are now kept, which moves every later
draw). The file is **not** regenerated — REL-6, REL-7 and REL-8 train on those bytes, and REL-8's
comparison against the RSA control depends on the mix being identical. The test now checks the
file against the sha256 in its `.stats.json` and checks the generator's determinism separately.
