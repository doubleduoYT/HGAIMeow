# HGAIM V12 — website Raw failure baseline (25k model)

Collected 2026-12-16. Everything here is about the owner-authorized **experimental**
25k model (run 49477336808, artifact 16899812724, INT8 npz sha256
`2480e1b96a3fd9e9878bba166b53880e002ec85be750304ee47495862db8f0af`). It is not
production-approved, and nothing in this report approves it.

## Datasets (evaluation only, protected from training)

| file | rows | content |
|---|---|---|
| `data/eval_v12/web_raw_failures_20261216.jsonl` | 30 | website Raw replies reported by the owner: prompt, observed reply, expected answer, language, category, criteria, failure tags |
| `data/eval_v12/web_robustness_20261216.jsonl` | 17 | robustness prompts (fragments, unknown words, clarification, mixed input) |
| `data/eval_v12/heldout_skills.jsonl` | 357 | unseen paraphrases: held-out templates and entities of the V12 skill generator (8 languages) |
| `data/eval_ml/answers.jsonl` (existing) | 78 | earlier 78-item held-out set |

Rules enforced in code (`hgai11/evalguard.py`, `scripts/leak_audit.py`, `hgai11/evalsets.py`):

- the observed (wrong) website replies are stored only as `observed` and are never used as SFT targets;
- evaluation prompts and reference answers are filtered out of SFT and the pretraining corpus:
  exact match (whitespace/case-insensitive), 24-gram span overlap, char-3-gram Jaccard ≥ 0.7
  near duplicates, and reference answers appearing as assistant turns;
- short prompts (2–5 characters, e.g. "너는 누구야?") now match exactly (they used to slip under the
  6-character minimum of the overlap index);
- held-out skill templates and entities are excluded from the generator's training output;
- the data build fails if `leak_audit.py` finds any leak (`build_v12_data.yml`).
- No rule or knowledge card was added or tuned for these prompts.

## Manual vs automatic score (Raw, web 30)

| | strict | partial |
|---|---|---|
| owner's manual score | 1/30 | 4/30 |
| automatic (`hgai11/answerscore.py`, this run) | 1/30 (0.033) | 7/30 (0.233) |

The automatic strict pass is web-06 (the capital of Korea). The automatic partial
score is more lenient: it counts e.g. "물은 0°C에 얼어냥." (right number, broken ending) and lists
with the wrong count as partial. Strict = scorer's strict ∧ right language ∧ no form defect
(`FORM_DEFECTS` in `hgai11/checks.py`); the Hybrid gate's content heuristics are not used for scoring.

## Results — 482 items, x86_64, INT8 numpy runtime, seed 0

Report: `reports/v12/eval_v12_base25k.json` (every reply, reasons, route, seconds).
Timings are x86 timings, **not** Raspberry Pi measurements.

### raw

| set | n | strict | partial | lang_ok | empty | stop | abstain |
|---|---|---|---|---|---|---|---|
| all | 482 | 0.011 | 0.116 | 0.867 | 0 | 1.0 | - |
| answers_78 | 78 | 0.056 | 0.074 | 0.936 | 0 | 1.0 | - |
| heldout_skills | 357 | 0.003 | 0.115 | 0.84 | 0 | 1.0 | - |
| web_regression_30 | 30 | 0.033 | 0.233 | 1.0 | 0 | 1.0 | - |
| web_robustness | 17 | 0.0 | 0.062 | 0.882 | 0 | 1.0 | - |

| lang | n | strict | partial | lang_ok |
|---|---|---|---|---|
| en | 60 | 0.0 | 0.105 | 0.967 |
| es | 53 | 0.02 | 0.12 | 0.849 |
| ja | 53 | 0.0 | 0.1 | 0.906 |
| ko | 107 | 0.019 | 0.155 | 0.925 |
| pt | 52 | 0.0 | 0.061 | 0.615 |
| ru | 53 | 0.0 | 0.04 | 0.849 |
| zh-Hans | 53 | 0.0 | 0.14 | 0.962 |
| zh-Hant | 51 | 0.042 | 0.167 | 0.784 |

### guarded

| set | n | strict | partial | lang_ok | empty | stop | abstain |
|---|---|---|---|---|---|---|---|
| all | 482 | 0.046 | 0.123 | 0.929 | 0 | 1.0 | 0.672 |
| answers_78 | 78 | 0.037 | 0.037 | 0.974 | 0 | 1.0 | 0.564 |
| heldout_skills | 357 | 0.025 | 0.12 | 0.913 | 0 | 1.0 | 0.711 |
| web_regression_30 | 30 | 0.067 | 0.1 | 1.0 | 0 | 1.0 | 0.467 |
| web_robustness | 17 | 0.5 | 0.5 | 0.941 | 0 | 1.0 | 0.706 |

| lang | n | strict | partial | lang_ok |
|---|---|---|---|---|
| en | 60 | 0.018 | 0.14 | 0.983 |
| es | 53 | 0.02 | 0.12 | 0.906 |
| ja | 53 | 0.02 | 0.12 | 1.0 |
| ko | 107 | 0.117 | 0.136 | 0.991 |
| pt | 52 | 0.02 | 0.102 | 0.692 |
| ru | 53 | 0.02 | 0.08 | 1.0 |
| zh-Hans | 53 | 0.02 | 0.12 | 1.0 |
| zh-Hant | 51 | 0.062 | 0.146 | 0.784 |

### hybrid

| set | n | strict | partial | lang_ok | empty | stop | abstain |
|---|---|---|---|---|---|---|---|
| all | 482 | 0.21 | 0.319 | 0.932 | 0 | 1.0 | - |
| answers_78 | 78 | 0.537 | 0.556 | 0.987 | 0 | 1.0 | - |
| heldout_skills | 357 | 0.132 | 0.258 | 0.913 | 0 | 1.0 | - |
| web_regression_30 | 30 | 0.267 | 0.367 | 1.0 | 0 | 1.0 | - |
| web_robustness | 17 | 0.75 | 0.812 | 0.941 | 0 | 1.0 | - |

| lang | n | strict | partial | lang_ok |
|---|---|---|---|---|
| en | 60 | 0.316 | 0.421 | 1.0 |
| es | 53 | 0.06 | 0.18 | 0.887 |
| ja | 53 | 0.04 | 0.14 | 1.0 |
| ko | 107 | 0.359 | 0.495 | 0.991 |
| pt | 52 | 0.102 | 0.184 | 0.692 |
| ru | 53 | 0.2 | 0.28 | 1.0 |
| zh-Hans | 53 | 0.22 | 0.32 | 1.0 |
| zh-Hant | 51 | 0.208 | 0.333 | 0.804 |

| kind | n | raw strict/partial | guarded strict/partial | hybrid strict/partial |
|---|---|---|---|---|
| arith | 71 | 0.014 / 0.099 | 0.014 / 0.028 | 0.549 / 0.662 |
| arith_first | 48 | 0.0 / 0.125 | 0.0 / 0.042 | 0.0 / 0.0 |
| clarify | 19 | 0.0 / 0.0 | 0.474 / 0.474 | 0.947 / 1.0 |
| code | 1 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 1.0 |
| code_exec | 47 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| definition | 3 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| exact | 49 | 0.0 / 0.041 | 0.0 / 0.0 | 0.0 / 0.0 |
| explanation | 2 | 0.0 / 0.0 | 0.0 / 0.0 | 0.5 / 0.5 |
| fact | 82 | 0.037 / 0.061 | 0.037 / 0.037 | 0.134 / 0.134 |
| greeting | 1 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| identity | 28 | 0.036 / 0.179 | 0.036 / 0.071 | 0.679 / 0.75 |
| list | 51 | 0.0 / 0.529 | 0.137 / 0.725 | 0.137 / 0.843 |
| story | 3 | 0.0 / 0.0 | 0.0 / 0.333 | 0.0 / 0.667 |
| topic | 2 | 0.0 / 0.5 | 0.0 / 0.0 | 0.0 / 0.0 |
| translation | 49 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| unknown | 9 | 0.0 / 0.0 | 0.0 / 0.0 | 1.0 / 1.0 |


Guarded Neural (experimental mode added in this change) accepted 147 of the 457 scored replies;
only 5 of those were strictly correct. The form and relevance checks remove broken, repeated,
wrong-language and off-topic text, but they cannot tell a fluent wrong answer from a right one
("고양이 3옷의 다리는 10개다.", "猫是猫咪。"). With this model Guarded mostly abstains (67%), so it
is no improvement in usefulness yet; it is kept as an honest diagnostic mode, not a default.

## Failure patterns of the 25k Raw model

1. **Irrelevant arithmetic and wrong numbers**: "7 × 8 = 12", "1 × 2 = 48. 모두 48개야." — the
   model reproduces the *shape* of the old templated arithmetic SFT (11k hgaim-gen items) without
   computing. `wrong_arithmetic` fires on 138 of 482 Raw replies.
2. **Invented definitions for fragments and unknown words**: "xj39qz은 … 방식이다냥."
3. **Self-referential loops**: "고양이는 동물의 동물이 아니라 동물이 아니라 …", "컴퓨터는 컴퓨터가 …".
4. **Identity confusion**: HGSoft / HGAIM / HGAI / DoubDu mixed together ("HG Company는 HGAIM의 차이를 …").
5. **Date and list boilerplate** in explanations ("1. 물은 1기압에서 120°C에 …") — consistent with
   date-heavy list pages in the pretraining corpus (now filtered: `date_heavy` in `hgai11/dataprep.py`).
6. **Language**: pt 0.615 and zh-Hant 0.784 language consistency (Raw); replies drift to es / zh-Hans.
7. **Exact-output and code instructions are ignored** (0/49 exact, 0/47 executable code).
8. **Translation**: 0/49 in every mode.

## SFT audit of the 25k recipe

- Chat template and loss mask: only assistant content and `<|end|>` are trained; system prompts in
  training match the inference prompts (SYSTEM_ML / SYSTEM_KO/EN). No defect found.
- EOS: every target ends in `<|end|>`; Raw stop rate 1.0 (no runaway replies in this run).
- Truncation: 0 truncated examples; median 160 tokens.
- Size and coverage: 23,902 examples, 11k of them templated hgaim-gen; almost no list-count,
  exact-output, fragment, clarification or grounded-knowledge items → the skills that fail above.
- Leak: short eval prompts reached SFT through the overlap-index minimum length (fixed).
- Training bug: `best_val` carried from the previous validation set blocked updates of
  `hgai11_pretrain.pt` on new data (fixed: data identity is stored and the best value resets).

## What changes next (status)

- V12 SFT generator: 16,775 validated items (arithmetic and code checked by execution), plus the
  previous recipe — **completed** (commit 624954b). Still well below the 100k planning target.
- Rebalanced corpus with the same tokenizer — **running** (data build 49777148926).
- 25k → 50k continuation with `default` (V12 SFT) and `control` (old recipe) variants, both compared
  to this baseline on the same runner — **planned**, starts after the data build passes its audits.
