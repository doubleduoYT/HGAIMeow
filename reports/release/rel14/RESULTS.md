# REL-14 results: REL14A (from REL12A) vs REL14K (from REL13T)

Sources:
- Run 52869082615: training, snapshots at 1,000–4,000 steps, core evaluation.
- Run 52912762007 (print_replies.yml): replies read and re-judged with the current rel14 file, plus REL12A on rel14.

The scorer is the same for every model. **Decision: no candidate. Nothing deployed.** The service stays on REL12A with RT2.

## 1. Core (1,009 items; same runtime for every model)

| mode | REL12A (service) | REL14A @4000 | REL14K @4000 |
|---|---|---|---|
| Raw | 0.264 | 0.259 | 0.263 |
| Guarded | 0.285 | 0.301 | 0.302 |
| Hybrid (RT2.1) | 0.419 | **0.426** | 0.417 |

Core Raw by language:

| lang | REL12A | REL14A | REL14K | REL13T (for reference) |
|---|---|---|---|---|
| ko | **0.430** | 0.407 | 0.419 | 0.407 |
| ja | 0.251 | 0.272 | **0.293** | 0.293 |

Korean core is still below REL12A for both variants. REL14K recovers part of REL13T's Korean loss
(0.407 → 0.419) and keeps its Japanese (0.293).

Korean, REL12A vs REL14A: 18 items lost and 12 won. 12 of the losses are held-out inputs (gibberish and short
inputs).

Other core numbers:
- Korean probes: context correct 0.103 → 0.359 (A) / 0.385 (K); identity correct 0.765 → 0.735 / 0.814.
- Code correct (core probes): 0.5 → 0.583 / 0.75.
- Calculation correct in Raw: 0 → 0.056. Arithmetic is still answered by the runtime calculator, not the model.

Best and last are the same checkpoint (4,000) for both variants.

## 2. Release sets, Raw (snapshot evaluation; REL12A from the tool experiment, same runtime)

| set | REL12A | REL14A 1k / 2k / 3k / 4k | REL14K 1k / 2k / 3k / 4k |
|---|---|---|---|
| rel10 (tone, task) | 0.229 | 0.221 / 0.218 / 0.207 / **0.239** | 0.243 / 0.200 / 0.207 / 0.204 |
| rel11 | 0.558 | 0.462 / 0.462 / 0.577 / 0.567 | 0.500 / 0.500 / 0.548 / 0.567 |
| rel12 | 0.222 | 0.234 / 0.222 / 0.205 / 0.199 | 0.234 / 0.234 / 0.234 / 0.211 |
| rel13 | 0.077 | 0.192 / 0.231 / 0.221 / 0.212 | 0.231 / 0.231 / 0.202 / **0.260** |
| rel14 (36 items) | 0.111 | 0.139 / 0.278 / 0.222 / 0.278 | 0.222 / 0.167 / 0.194 / 0.194 |

Rel13 code run against tests, at 4,000 steps: REL14A 0.625, REL14K 0.688 (REL12A 0; REL13T 0.75). REL-13's code gain
is kept.

## 3. The REL-14 set item by item (Raw, @4000)

| skill | REL12A | REL14A | REL14K |
|---|---|---|---|
| context with new values (24 items) | 0 | 0.042 | 0 |
| Korean jamo / punctuation → ask back (4) | 0.25 | **1.0** | **1.0** |
| Korean identity (2) | 0.5 | **1.0** | 0.5 |
| Korean everyday cat voice (3) | 1.0 | 1.0 | 1.0 |
| Korean plain tone held for two turns (2) | 0 | 0 | 0 |
| Korean formal notice (1) | 0 | 0 | 0 |

Two items were replaced after the run started (r14-clarify-ko-03, r14-identity-ko-08). The snapshot jobs scored the
old wording; this table re-judges the replies to the new wording. The old "ㅂㅈㄷㄱㅅ" stood in the input training
sets. The new items stood in no training file.

## 4. What the replies show

**Context with random values failed.**
- The models learned the frame ("Dijiste que…", "你说要去…镇") but not the copy.
- They write a garbled or invented value:
  - "추니호동" → no answer;
  - "春豪镇" → "檢查镇镇";
  - "竹雲/山春" → "鎮雲";
  - a locker code turned into arithmetic ("6732 … 672 + 6742 = 624").
- One of 24 items is right, a four-digit code in Chinese.
- 1,700 rows across 8 languages (about 210 per language, under 5% of batches) were not enough for a 26M model
  to copy unseen tokens across an intervening turn.
- Core probe context rose (0.10 → 0.36). Those probes use familiar values.

**Acknowledgement templates still answer requests.**
- "정중하게 안내문 써 주세요" gets "네, 정중하게 말씀드리겠습니다. 무엇을 도와드릴까요?"
- A plain-tone request gets "알겠어. 이제부터 평범한 말투로 이야기할게." The next turn is back in the cat voice.
- A Portuguese trip statement gets "A partir de agora responderei formalmente."
- The reply cap (12) removed repeats but not the habit: a tone request is answered as a tone switch even when it
  also asks for something.

**Korean clarification worked.** In Raw, both variants ask back on jamo and punctuation
("혹시 오타야? 뭐라고 하려던 건지 알려 줘냥."). REL12A answered three of four with "알겠어" or a template.

**Mixed script remains.** Some replies mix languages:
- Chinese in Japanese ("哦?");
- English inside Japanese and Spanish replies;
- "今後 만든 사람이야".

## 5. Model vs runtime

- Hybrid core rises to 0.426 with REL14A. Of the 0.419 → 0.426 gain over REL12A, the runtime is the same (RT2.1),
  so the 0.007 is the model.
- The RT2.1 gain itself (RT2 0.414 → RT2.1 0.419 on REL12A) is in TOOL_EXPERIMENT.md.

## 6. Decision and next step

Neither variant replaces REL12A:
- Korean core Raw is lower: 0.407 / 0.419 vs 0.430.
- Raw core overall is equal or lower.
- The main REL-14 target, context with new values, did not move.

Checkpoints kept for the next round:
- REL14K @4000: the best Japanese and code.
- REL14A @4000: the best Hybrid and REL-14 set.

Next round, without adding steps:
1. **Context:** make copying the whole task.
   - Start with the value in the previous turn, with no intervening turn, and add distance only after that.
   - Use more rows per language for fewer kinds.
   - Score copy accuracy separately, so a frame without the value is visible.
2. **Requests that carry a tone change and a task:** the reply must do the task in the new tone. Drop
   stand-alone acknowledgement replies whenever the same message asks for something.
3. If copying still fails at 26M, treat it as a capacity limit and leave it to the 105M track.
