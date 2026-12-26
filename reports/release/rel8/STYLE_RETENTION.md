# Keeping the cat voice when the model answers (REL-8 variant RSAEV)

> Results and a correction (the Raw figures below are the 100K C model, not RSA rt2): `../rel9/README.md`.

The deployed experimental model answers in the cat voice on the website only because Hybrid
puts it there. Asked for its own reply, it mostly does not. This is the measurement of why,
and the change staged for the next SFT run.

## What was measured

`reports/release/eval_100k_c_raw_utf8on.json`, the Raw evaluation of the deployed model
(`v11-pi-ml-100k-rsa-experimental-50751981313-rt2`, 1,163 replies), scored with
`hgai11.persona.profile` — a reply "carries the voice" when it has a cat expression or a 냥
ending:

| | replies | carry the voice |
|---|---|---|
| all | 1,163 | **14.7%** |
| en | 153 | 17.0% |
| es | 143 | 11.2% |
| ja | 141 | 11.3% |
| ko | 155 | 11.6% |
| pt | 144 | 9.7% |
| ru | 141 | 17.7% |
| zh-Hans | 143 | 18.2% |
| zh-Hant | 143 | 21.0% |

The same report's held-out personality items say it in the metrics the gate already records:
`warm_expression_rate` 0.336 (the items that ask for warmth), `ko_danyang_end` 0.032,
`any_expression_all` 0.139. And in the other direction, `none_compliance` is 0.583: on the
items that ask for a plain answer, cat style leaks into 42% of the replies. The model has not
learned a voice and a boundary — it has learned neither.

## Why: the training mix carries the voice about as often

Share of assistant replies with a cat expression or 냥, over the sets the REL-7 RSA mix is
built from (the ones kept in the repository):

| set | replies | carry the voice |
|---|---|---|
| `data/sft_v12/persona_20261216.jsonl` | 3,778 | 34.6% |
| `data/sft_rel/release_20261221.jsonl` | 10,484 | 17.4% |
| `data/sft_rel/arith_steps_20261221.jsonl` | 12,000 | 28.0% |
| `data/sft_rel/emotion_20261221.jsonl` | 206 | 23.3% |
| `data/sft_rel/persona_multi_20261223.jsonl` | 120 | 4.2% |

Over the generated bulk (`hgai11.gen.v12`, 16,754 dialogues) the share is 19.1%, and over its
*conversational* rows alone — where the voice belongs — 16.0%. The generators put it there on
purpose at a rate per category (`hgai11/gen/common.py: record(cat_rate=…)`, 0.2–0.6; in
`build.py` the emotion rows pass no `rng` at all, so they carry none). A 26.45M model
reproduces the distribution it was shown: trained on 17–28%, it speaks that way 14.7% of the
time. Nothing is broken; the data asked for this.

## The change: `merge_extra_sft.py --cat-voice RATE`

The restyle runs in the merge step, so no generator and no committed data file changes and
every held-out evaluation item stays byte-identical. For the share given, the cat voice is put
on the eligible replies with `hgai11.gen.common.cat` — the same wording the runtime's own
styler produces, so Raw and Hybrid agree instead of diverging.

A reply is eligible only when all of this holds (`voice_eligible`):

* its category is ordinary conversation — daily, conversation, multiturn, knowledge, identity,
  uncertainty, emotion, context;
* it is **not** from a hand-written set (`rel-*`, `v12-persona`). Those place plain replies
  deliberately — `plain_session` in the release set, the closing turn of `emo_switch` in the
  multi-turn set — and that boundary is the thing they teach;
* it is **not** scored on its form: exact, list, translation, code output, arithmetic. "수박,
  키위, 복숭아냥." is a wrong list and "42냥" a wrong exact value;
* no user turn in the dialogue asks for a plain tone or an exact output
  (`outputmode.plain_request`, `outputmode.exact_kind`).

A reply that already speaks like a cat is skipped (`cat` is idempotent), and one that would come
out overdone (`persona.excessive`) is reverted, so the style never piles up.

Measured on the generated bulk at `--cat-voice 0.85`:

| | all replies | conversational replies |
|---|---|---|
| before | 19.1% | 16.0% |
| after | 30.0% | **63.4%** |

The conversational figure stops at 63% rather than 85% because some eligible replies cannot
take the word and are left alone: a reply that is only a question (English "What would you like
to talk about?"), and bare values that sit in a conversational category ("27."). The overall
figure stays at 30% because arithmetic, exact answers, lists, code and translations — the
majority of the mix — are untouched by design.

### One generator fix this exposed: English could barely be styled

`common.en_cat` refused any reply ending in a question mark, because ", meow?" reads wrong.
Half of the English conversational replies (306 of 643) end in one — they are clarification
questions — so in English the voice could not be kept at all. The word now goes at the end of
the sentence before the question, the way the runtime's own fallback already says it:

```
I'm not sure what you mean. Could you tell me a bit more?
I'm not sure what you mean, meow. Could you tell me a bit more?
```

A reply that is *only* a question stays plain. English retention at rate 0.85 goes from 18.3%
to 26.5% of all its replies with this; without it English would have been the one language the
change could not reach.

## The gate now asks for both directions

`scripts/release_gate.py` had `exact_output_no_cat_style` (no style where it must not be) and
nothing requiring the style where it should be, so a model that dropped the cat entirely scored
perfectly. Two criteria were added, measured on the held-out personality items of the Raw mode:

| criterion | threshold | deployed RSA model |
|---|---|---|
| `raw_cat_voice_kept` | ≥ 0.80 | 0.336 |
| `plain_request_no_cat_style` | ≥ 0.95 | 0.583 |

Both are production criteria; the experimental release on the Pi is unaffected, and
`test_rel_gate.test_voice_must_be_kept_where_it_belongs_and_dropped_where_it_does_not` pins
them against exactly these numbers.

## What this does not answer

That the mix share predicts the model share is an inference from one point (17–28% → 14.7%),
not a trained result. REL-8 variant `RSAEV` is the test: the same data, the same seed, the same
step count and LR as `RSAE`, with `--cat-voice 0.85` as the only difference, so `RSAE` is its
control. The next-generation comparison finished and kept the 26.45M/32K shape
(`reports/release/rel7/NEXTGEN_DECISION.md`), so `SFT_REL8.json` was copied to
`SFT_REL_NEXT.json` and both variants are training as run 51319466761.

Nor does it fix *fitting* expressions: `warm_suits_feeling` is 0.017, meaning the expression
that does appear is rarely the one the feeling calls for. Appending a cat word cannot fix
that — that is what the hand-written `emotion_20261221.jsonl` and `persona_multi_20261223.jsonl`
sets in variant `RSAE` are for.
