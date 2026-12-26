# REL-9: 냥체 in the model's own replies (prepared, not started)

## REL-8 result (run 51319466761, 2026-12-23)

Both variants stopped at the 285-minute limit, **not** at 12,000 steps: RSAE at 3,540, RSAEV at 3,417.
Read from the summary and SFT job logs.

| Raw | RSAE | RSAEV (`--cat-voice 0.85`) | gate |
|---|---|---|---|
| cat voice kept (persona set, 8 languages) | 0.204 | **0.451** | 0.80 |
| all strict | 0.190 | 0.186 | 0.80 |
| greetings | 0.553 | 0.511 | 0.95 |
| severe repetition | 0.046 | 0.078 | < 0.01 |

The voice follows the data. Repetition was higher with it, on one seed and an unfinished plan.

Correction: the Raw figures in `rel8/STYLE_RETENTION.md` (14.7% overall, 11.6% Korean, 0.336) come from
`eval_100k_c_raw_utf8on.json`, whose label is "100k C deployed". They describe the C model, not the RSA rt2 model.

## The added sets were hardly trained

`family_of()` returned `legacy` for every source it did not know: `v12-persona`, `rel-release`, `rel-emotion`,
`rel-persona-multi`, `rel-arith-steps`, `v12-inputs`, `v12-halluc`, `v12-state`. The merge step never updated `mix.json`.
The REL-8 log (`sft mix:`) shows the outcome: 53,748 of 99,530 rows in `legacy`, weight 0.0393, **0.07 expected
epochs over the full 12,000 steps**. The project's own 냥체 data (`train.txt`) was diluted in the same family.

So conclusions about these sets need a second look, including REL-7's "more data is insufficient" and
"arithmetic with the working shown is not learnable": the data was mostly not seen.

Fix: `sft_data.ADDED_MIX` gives each set its share, `merge_extra_sft.py` and `merge_persona_sft.py` rewrite `mix.json`,
and a family without a weight is an error. The shares are a judgement, not a measured optimum. To resume or rebuild
an earlier run, add `--legacy-mix`; the workflow refuses a resume whose mix differs.

## 냥체 on Korean replies (`--ko-nyang`, `hgai11/gen/nyang_ko.py`)

- One sentence per reply, sometimes two in replies of three or more sentences. Endings are conjugated:
  서울이야 → 서울이다냥, 모르겠어 → 모르겠다냥, 말해 줘 → 말해 줘냥, 뭐 했어? → 뭐 했어냥?
- Unchanged: calculations, translations, code, lists, exact answers, and dialogues after the user asks for a plain tone.
- A restyled reply that would equal a protected evaluation answer keeps its original form ("10이야." → "10이다냥."
  did, 6 times; the leak audit is 0 with the check).

Local end-to-end merge without the external datasets (not available there), 77,921 training rows:

| | before | after |
|---|---|---|
| eligible Korean replies with 냥 | 29.5% | 99.5% |
| exempt Korean replies with 냥 | 24.0% | 24.0% (unchanged) |

Correcting the weights alone would *lower* the 냥 share of what the model sees, because the added sets are mostly plain:
the two changes belong together.

The system prompt still says "가끔 '냥'". It is not stored with the checkpoint, so changing it would also change the
prompt of models already deployed. Training and runtime share the same text, so it is left as it is.

## Hybrid

A Korean reply with 야옹 or (갸웃) but no 냥 was delivered without 냥체. It now gets one ending.

## Start

`SFT_REL9.json` trains RSAEVM (weights only, the control) and RSAEVN (weights + 냥체) in parallel. On the development branch
`ccr-f27b1a57-lk8ug6`: copy it over `SFT_REL_NEXT.json`, commit and push. At REL-8 speed 12,000 steps take about 17 hours,
four sessions; each later session needs `sft_resume_run`.

Read first: Raw `cat_voice_kept`, `ko_nyang_rate`, severe repetition, and `plain_request_no_cat_style`.
