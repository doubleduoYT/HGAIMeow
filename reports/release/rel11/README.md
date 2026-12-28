# REL-11: what the web chat got wrong after REL-10

The web chat answers with the model alone (Raw). After REL10A went up as an experimental release (2026-12-28),
these requests failed there:

| request | Raw reply | the problem |
|---|---|---|
| 냥체로 답해 / 이제부터 냥체로 답해줘 | 明白!有需要隨時叫我喵。 / 好的,接下來我會以正式的語氣為您解答。 | Chinese, and the opposite tone |
| 이제부터 한국어로 답해줘 | 알겠어. 이제부터 평범한 말투로 이야기할게. | a language request taken as a tone request |
| 너는 뭘 할 수 있니? | 나는 HGAIM이야. … | who, not what |
| HGSoft 프로젝트 소개해줘 | …호기심 많은 고양이 AI야. | no projects |
| Casualties: Unknown에 대해 | Casual는 AI 모델이다냥 | a game called an AI model |
| Write a story about you | 先日 a 오늘起き … | word salad |
| 코드 짜봐 / 디스코드 봇 코드 짜봐 | to_fahrenheit / is_even templates | code unrelated to the request |
| 1 더하기 1은 뭐야 / 12 곱하기 12 | 1이야. / 12 ÷ 12 = 2. | wrong arithmetic |

REL-10's data had one way to ask for the cat voice ("이제 냥체 써도 돼") and nothing for the rest.

## Data: hgai11/gen/rel11 (5,030 rows, 8 languages)

cat_on 1,040 · lang 1,040 · ability 400 · projects 560 · game 70 · story 360 · code_ask 280 · code 720 · arith 560.
Hand-written in all 8 languages (hgai11/gen/rel11/bank.py); the REL-10 voice and checks; project facts only from
data/identity/identity.json. Mix preset `rel11`: REL-10 mix with rel10-tone 0.18→0.15, rel10-task 0.10→0.09, and
rel11-tone 0.05, rel11-identity 0.02, rel11-task 0.02, rel11-arith 0.01.

## Evaluation: data/eval_release/rel11_v1.jsonl (104 dialogues)

The failed requests above, in 8 languages, plus a second wording of each. Protected by EvalGuard and by
test_rel11.py (no training turn equal or near-equal to one). Judged by scripts/eval_rel10.py like rel10.

## Training: SFT_REL11.json (= SFT_REL_NEXT.json)

SFT continues from the REL-10 checkpoints (`sft_init_from`): 6,000 steps, lr 1e-4, the REL-10 mix plus the
REL-11 sets. REL11A starts from REL10A (the experimental release), REL11B from REL10B. Same parameters,
tokenizer and languages. Nothing is released or deployed automatically.

## Run 52250445708 (started 2026-12-28)

Real data (sft1 logs, both variants identical): train 128,785 rows; external sampling weight 12.8% (REL-10: 14.9%);
rel11 set 4,925 rows added (246 to val), eval_overlap 0, 105 calculator rows dropped by `--drop-direct-arith`
(carries: taught by the worked sets instead). Mix: rel10-tone 0.15, rel10-task 0.09, rel10-identity 0.04,
rel11-tone 0.05, rel11-identity 0.02, rel11-task 0.02, rel11-arith 0.01. Leak audit 0 for both.

| variant | start | progress | val loss (val now includes the rel11 rows) |
|---|---|---|---|
| REL11A | REL10A step 12,000 (val 1.924) | **6,000 / 6,000 done** (sft1, 11:29 UTC) | 2.214 (step 200) → **1.904** |
| REL11B | REL10B step 20,000 (val 1.775) | 4,151 / 6,000 (sft1) | 2.028 (step 200) → 1.835 |
