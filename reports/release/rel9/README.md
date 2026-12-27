# REL-9: 냥체 in the model's own replies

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

A polite sentence that takes 냥 becomes ~다냥, never ~요냥 (owner's request, 2026-12-26): 태평양이에요 → 태평양이다냥,
쉬세요 → 쉬면 좋겠다냥, 알려 드릴게요 → 알려 주겠다냥; the other 요 sentences of that reply follow in plain speech. Questions
take the plain question form (먹었어요? → 먹었어냥?). Formal sentences follow the same rule: 조지 워싱턴입니다 → 조지 워싱턴이다냥,
and the other 니다 sentences of the reply become 한다체. Hybrid output is rewritten the same way.

Run 51944982029 was stopped in its first session and replaced for this (it trained on "~입니다냥").

## Run (finished: `RESULTS.md`)

- `SFT_REL9.json` = `SFT_REL_NEXT.json`: **RSAEVM** (corrected weights only, the control) and **RSAEVN** (the same merge
  arguments plus `--ko-nyang`). Same pretraining checkpoint (step 100,000), 26,450,304 parameters, 32K tokenizer, 8 languages,
  12,000 steps, learning rate, seed and fp32 arithmetic. Validation sets differ in voice, so validation losses are not
  comparable between the two; compare the evaluations at the same step (`last`).
- Up to six sessions per variant follow each other in one run (`sft_ablation_session.yml`). A checkpoint artifact
  (`ablation-<variant>-s<n><a|b>-unapproved`: model, optimizer, step, RNG, LR plan, best, 3,000-step snapshots) is saved after
  every 140 minutes; the next session resumes the newest. If a whole run dies, put its id in `sft_resume_run`.
- `data_report.json` in every checkpoint artifact: rows, sampling weight and epochs per family (external sets included),
  language shares, leak audit, parameters and vocabulary. A leak, a missing language, a family without weight or
  another vocabulary stops the run before training.

## Evaluation

Best and last of each variant and the **deployed RSA rt2 model** (earlier rounds used the 25k model) on the same items:

- `eval_v12.py`: accuracy, unknown inputs, languages, repetition, persona (Raw, Guarded, Hybrid)
- `eval_rel9.py` (Raw, Hybrid; 88 dialogues, 3 seeds): 냥체 rate, form and nonsense checks, context recall, tone requests, calculation, code,
  translation, and whether HGSoft (company), HGAI (service), HGAIM (cat AI) and DoubDu (developer) are kept apart in 8 languages
- `repro_session_v12.py`: fixation on earlier turns

The form checks do not see fluent nonsense. The deployed model answers "퇴근하고 나니까 아무것도 하기 싫어" with "그럼이 가냥. 와냥?" in
Raw and passes them, so a high 냥 rate alone proves nothing: read the replies.

`compare_deployed.py` marks a candidate that falls behind the deployed model by more than 0.02 on any metric. Nothing in
this run packages, approves or deploys.

Hybrid weaknesses found with the deployed model while writing this set (runtime, not training): fixed fallback replies
("잘 모르겠다냥 …") and calculator replies ("계산하면 42다냥 :3") ignore a request for a plain tone.
