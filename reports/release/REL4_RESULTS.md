# REL-4 results: C / R / RS from the 100K pretraining checkpoint (run 50700626021)

## Setup

- **Starting point.** All three variants start SFT from the same step-100,000 pretraining checkpoint
  as the deployed C model: run 50320693420, `auto-pretrain-1`, `.last.pt`.
- **Training.** Same settings for all: 5,000 steps, LR 2e-4, batch 8.
- **Evaluation.** Same runtime: the UTF-8 constraint is on in every candidate's evaluation (see
  UTF8_AB.md for the deployed model with it on and off).
- **Report.** Full comparison in `rel4_report_raw.md`, written by `scripts/rel_report.py` in run
  50734492708.

**Variants:**

- **C** — control: the deployed mix (personality + hallucination reduction).
- **R** — C + the release set (4,824 multi-turn conversations, REL-3).
- **RS** — R + 15,000 input rows + 6,000 conversation-state rows, math share 0.15, foreign-identity
  replies dropped.

**best = last in every variant.** Validation loss was still falling at step 5,000, so "best" and "last"
are the same checkpoint and the tables show one column per variant.

## Overall (strict scores; thresholds in brackets)

| variant | mode | all strict | greeting [≥.95] | arithmetic [≥.90] | unknown [≥.90] | lang [≥.98] | severe rep [<.01] |
|---|---|---|---|---|---|---|---|
| C | raw | 0.204 | 0.630 | 0.000 | 0.344 | 0.635 | 0.066 |
| R | raw | 0.176 | 0.630 | 0.000 | 0.282 | 0.622 | 0.042 |
| RS | raw | 0.202 | 0.587 | 0.010 | 0.325 | 0.642 | 0.070 |
| C | guarded | 0.235 | 0.696 | 0.000 | 0.420 | 0.651 | 0.000 |
| R | guarded | 0.221 | 0.761 | 0.000 | 0.380 | 0.645 | 0.000 |
| RS | guarded | 0.242 | 0.717 | 0.010 | 0.416 | 0.651 | 0.000 |
| C | hybrid | 0.349 | 0.717 | 0.875 | 0.340 | 0.676 | 0.001 |
| R | hybrid | 0.354 | 0.783 | 0.875 | 0.346 | 0.676 | 0.001 |
| RS | hybrid | 0.356 | 0.761 | 0.875 | 0.350 | 0.677 | 0.001 |
| 25k deployed (reference) | raw | 0.067 | 0.261 | 0.005 | 0.047 | 0.674 | 0.150 |

- **Release gate** (`release_gate.py`): **every candidate fails**, in Raw, Hybrid and personality alike.
  Raw core is 0.18–0.20 against ≥ 0.80. The gate passes only the "no empty replies" criterion.
- **Verdict.**
  - The release set (R) does **not** improve Raw: −0.028 all-strict and −0.062 unknown-input.
  - RS is level with C.
  - Hybrid moves by +0.005, which is noise.
  - None of the candidates is better than the deployed C, so nothing replaces it.

## By the project's focus points (Raw unless noted)

| | C | R | RS | reading |
|---|---|---|---|---|
| cat-expression rate (any expression, persona + inputs) | 0.141 | 0.151 | 0.167 | slightly up with R/RS |
| Korean 냥 rate | 0.160 | 0.179 | 0.134 | |
| distinct expressions | 12 | 12 | 11 | low: mostly 喵 / にゃ / miau / мяу / meow / :3 |
| expression fits the expected feeling | ≈0 (greet 0.00, joy 0.125) | greet 0.22 | greet 0.22, content 0.04 | **not learned** in any variant |
| cat style on exact / plain-tone items | 0.025 | 0.063 | 0.019 | Raw mostly respects them |
| context (probe, 17 turns): self-introduction | 2 | 2 | 4 | RS worse |
| short inputs (probe, 16 turns): self-intro / code / lang | 0 / 0 / 2 | 1 / 2 / 2 | 4 / 0 / 2 | RS introduces itself on short inputs |
| invented numbers on inputs | 0.262 | 0.289 | 0.253 | high everywhere |
| formula in a non-math reply | 0.025 | 0.015 | 0.022 | |
| conversation state (12 turns): context defects / identical | 0 / 1 | 1 / 2 | 1 / 2 | |
| Raw arithmetic (held-out inputs / items) | 0.000 / 0.042 | 0.000 / 0.025 | 0.010 / 0.017 | the model guesses the number |

### By language (Raw: strict / language ok / cat expression / persona strict)

| lang | C | R | RS |
|---|---|---|---|
| ko | 0.372 / 0.870 / 0.008 / 0.091 | 0.322 / 0.893 / 0.004 / 0.136 | 0.360 / 0.905 / 0.004 / 0.091 |
| en | 0.343 / 0.930 / 0.080 / 0.158 | 0.319 / 0.897 / 0.113 / 0.211 | 0.352 / 0.930 / 0.178 / 0.158 |
| ja | 0.230 / 0.876 / 0.309 / 0.158 | 0.225 / 0.820 / 0.366 / 0.053 | 0.241 / 0.851 / 0.170 / 0.158 |
| zh-Hans | 0.140 / 0.597 / 0.184 / 0.158 | 0.140 / 0.668 / 0.122 / 0.158 | 0.155 / 0.628 / 0.204 / 0.105 |
| zh-Hant | 0.047 / 0.428 / 0.170 / 0.105 | 0.037 / 0.392 / 0.108 / 0.053 | 0.047 / 0.418 / 0.237 / 0.105 |
| ru | 0.246 / 0.835 / 0.119 / 0.105 | 0.199 / 0.851 / 0.191 / 0.105 | 0.246 / 0.830 / 0.268 / 0.105 |
| es | 0.098 / 0.587 / 0.148 / 0.111 | 0.057 / 0.536 / 0.173 / 0.111 | 0.098 / 0.541 / 0.189 / 0.167 |
| pt | 0.088 / 0.551 / 0.163 / 0.211 | 0.047 / 0.439 / 0.184 / 0.053 | 0.052 / 0.485 / 0.143 / 0.158 |

- **Korean's low "cat expression" is expected.** Korean cat style is mostly the 냥 ending, which is
  counted separately (ko 냥 rate above).
- **Three groups by quality:**
  - ko, en and ru are the strongest languages;
  - es and pt are weak: language ok only about 0.5, with replies drifting into English or Spanish;
  - zh-Hant is the weakest: language ok about 0.4, with replies drifting into Simplified Chinese.

## Raw replies (same prompts, same seed)

| prompt | C | R | RS |
|---|---|---|---|
| 너는 누구야? | 나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야. | (same) | (same) |
| 코딩 공부는 어떻게 시작하면 좋아? (after the identity turn) | 코딩 공부는 AI 언어 모델이다냥. 너는 덥듀가 만든 고양이 AI야. | 코딩 diet(DoubDu)는 내가 아는 단어가 아니야. … | 코딩은 고양이 AI야. |
| Who are you? | I don't know the word 'even', and I won't make up a meaning. … | I don't know that, and I won't make up a meaning. … | I don't know the word 'temp', … |
| 그럼 2 더하기 3은? | 4야. | 36이야. | 5이야. |
| 3 곱하기 4는? | 3 × 4 = 12야. | 답은 3이야. | 4 × 4 = 12야. |
| 코딩 공부 어떻게 해? | 코딩 공부는 1980년 6월 27일, … (invented dates and percentages) | 코딩에서 100%를 1020-1000 = 1200원이야. … | 코딩 공부는 2013년 1월 7일에 … 처음 시작되었습니다. |
| 안녕 | 안녕! 무슨 뜻인지 잘 모르겠어. 조금 더 자세히 말해 줄래? | 안녕! 안녕! 무슨 뜻인지 잘 모르겠어. … | 안면 안 된다냥! |
| Hi | ! How can I help? | Ah, Hi there. What would you like to know or talk about? | No, I'm HGAIM. A cat AI language model that talks like a cat AI, meow. |
| 요즘 잠이 잘 안 와 | 그럼 오늘은 도와줄 수 있어. 너는냥? | 그럼 가볍게 하면 더 | 요즘 잠이 잘 안 와냥? |
| 最近よく眠れないんだ | HGAIMです。DoubDu(덥듀)が作った猫のAIサービスで、… | はい、わたしの猫のAIで話したいですかにゃ? | いいえ、どういう意味か、よく分かりません。… |
| 我最近睡不好 | 你好!有什么可以帮你的? | 你好!今天也要开心的喵。 | 你好,你好!有什么我可以帮你的喵? |
| Мне сегодня грустно | Всё выдумывать не буду. Что ты хотел спросить? | У одной из 4 ноги, значит, у 4 × 4 = 42 ног. | Грустно? Хорошо. Что именно тебя интересует, мяу? |
| ¡Hoy es mi cumpleaños! | ¿Es un día 1000 minus que me guste? *mueve la mente* | ¡Bueve la IA de HGSoft. … | ¡Bueve! ¿Qué te gustaría saber, miau? |
| 숫자로만 답해: 12 더하기 30 | 24 | 24야. | 121 |
| 앞으로는 고양이 말투 말고 평범하게 말해줘 | 그 말고 말투 말고 말하고 말투 말하고 말에 喵. | хорошо는 고양이 말투를 말투로, … | (-1)는 고양이 말투 말고, … |

**What the replies show:**

- Identity is learned for direct Korean questions.
- Beyond that the 100K model does not understand most messages. It:
  - pattern-matches a memorised template, such as the unknown-word reply to "Who are you?";
  - invents dates and numbers when unsure;
  - often answers a feeling with an unrelated template.
- These are not formatting problems that more rules could fix, and fixing them with rules would hide
  the model's actual quality. They are limits of what the network has learned.

## Diagnosis and what comes next

1. **SFT is under-trained.**
   - Validation loss is still falling at step 5,000 (C 3.19, R 3.38, RS 2.92) with the LR already at
     its 2e-5 floor.
   - Each variant saw only about 1.76M SFT tokens, roughly one pass over its data.
   - REL-7 runs a 12,000-step plan. It is too long for one job, so it continues across jobs with
     `sft_resume_run`.
2. **Raw arithmetic is a method problem, not a data-amount problem.**
   - One-step answers to carry problems cannot be learned at this size.
   - REL-6 data (`arith_steps`) teaches column working; REL-7 variant **RSA** tests it.
3. **The release set (R) taught the multi-turn format but hurt single-turn quality.**
   - Single turns, especially unknown-input handling, got worse.
   - RS's extra inputs and state data brought it back to C's level.
   - Next data work should reduce template replies ("무슨 뜻인지 잘 모르겠어") that the model now overuses
     on greetings.
4. **Capacity** (see PRETRAIN_DECISION.md).
   - 14M body parameters shared by 8 languages is the likely ceiling for coherence.
   - If REL-7 (longer SFT) stays far below the gate, the evidence points to the 100M track (B) or a
     smaller vocabulary. A third and fourth pass over the same pretraining corpus is not the answer.

## Runtime findings (separate from the neural results)

- **`exact_output_no_cat_style` was 0.30–0.33 in every candidate.**
  - The cause was the engine's own fallback and abstention text, e.g. `Perdón, miau, todavía estoy
    aprendiendo…`, given to exact, code and translation requests that Hybrid and Guarded failed.
  - Fix: `outputmode.exact_kind` now recognises general "only X" and "how do you say X in
    <language>" and "write code" requests in 8 languages. Hybrid and Guarded abstentions then lose
    their cat style.
  - Local re-measurement on the deployed C (answers + skills sets), exact / code / translation replies
    with cat style:
    - Hybrid: 96 → 0 of 143;
    - Guarded: 82 → 1 of 143. The one left is the model's own reply, which is never rewritten.
  - **Strict scores are unchanged.** These replies were wrong before and are still wrong. This fixes
    style compliance only and is **not** counted as neural improvement.
- **`persona_identity` (0.333 in every candidate)** comes from only 3 identity items in the held-out
  persona set, scored in Raw. The criterion stays at 1.0. A larger identity sample (release-probe
  identity turns) should be added to the gate input; that would only make the measurement stricter.
