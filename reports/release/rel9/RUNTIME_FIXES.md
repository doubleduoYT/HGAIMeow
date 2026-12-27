# Runtime fixes after REL-9 (2026-12-27)

Measured with the deployed weights (RSA rt2, int8), old code against new code. No weights changed; not deployed.
The REL-9 candidates were not run with the new code.

## Names and code blocks under no_repeat_ngram (Raw, 264 replies)

| | before | after |
|---|---|---|
| broken names (HGSoj, HGSo Company, ...) | 12 of 87 | 0 of 85 |
| closed code blocks | 1 of 8 | 7 of 8 |
| replies with a loop | 0.0% | 0.0% |

Applies to Raw, Guarded and Hybrid (numpy runtime). Core Raw evaluation: strict score unchanged in all five sets (1,645 prompts).

## Hybrid

The model's own attempts fail the checks for good reason (word salad), so the checks are unchanged. What changed is the sentence
shown instead (`hgai11/fallbacks.py`, Korean and English) and the plain tone (`hgai11/outputmode.py`).

| rel9 set, 3 seeds | before | after |
|---|---|---|
| "잘 모르겠다냥 새로 배우고 싶다냥 :3" in Korean chat | 78 of 96 | 0 of 96 |
| distinct Korean chat replies | 17 | 38 |
| plain-tone requests kept | 0% | 100% |
| code requests without cat style | 25% | 91.7% |
| identity correct | 30.4% | 42.2% |

| core strict, Hybrid | before | after |
|---|---|---|
| answers (78) | 30 | 30 |
| skills (357) | 48 | 49 |
| web (47) | 21 | 21 |
| persona (154) | 17 | 15 |
| inputs (1,009) | 473 | 499 |

Plain-tone requests are recognised from their parts (cat voice + "no", or normal voice + "speak"). The rel9 prompts were read while
writing it, so 100% is optimistic; of 15 other wordings written afterwards 12 were recognised at first, 14 after adding two words.
Persona loses two items to the scorer's expected words ("축하한다냥! 정말 잘됐다냥" for a prize; an honest "잘 모르겠다냥").
Identity improves because unanswered questions naming HGSoft, HGAI, HGAIM or DoubDu now get a fixed true statement, not because the model knows more.

## Not fixed

- The model still knows no more than before: factual questions get an honest "모르겠다냥", not an answer.
- Some word salad still passes the checks ("그럼이 가냥. 와냥?").
- ja, zh, ru, es and pt still have one fixed sentence each.
- The calculator still says "계산하면 42다냥 :3".
