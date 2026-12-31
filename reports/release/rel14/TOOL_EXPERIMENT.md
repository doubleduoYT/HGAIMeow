# REL13T tool calls and the RT2.1 calculator: what each one does

Runs (tool_experiment.yml, same scorer for every configuration):
- **52866356282**: 10 configurations.
- **52871748478**: RT2.1 after the fixes below; only the 5 configurations those fixes change.

Models:
- REL12A: the service's weights, release `v11-pi-ml-100k-rel12a-experimental-52474148790-rt2`.
- REL13T: run 52694260415, step 6000.

Nothing here is deployed. The service keeps REL12A with RT2.

## 1. Does the model's own `<calc>` run, and is it right?

REL13T, calculation items. "Hybrid, no rule calculator" isolates the model's call: the runtime calculator is
off (`HGAI_CALC_RULES=off`).

| | rel12 set | rel13 set |
|---|---|---|
| tool call rate (items where the model wrote `<calc>`) | 0.125 | 0.175 |
| expression right (the call evaluates to the answer) | 0.333 | 0.714 |
| executed (Hybrid, tools on) | 1.0 | 1.0 |
| executed in Raw / with tools off | 0 / 0 | 0 / 0 |
| final answer right, tools off → on | 0.0 → 0.042 | 0.075 → 0.175 |
| unneeded calls (no calculation asked; rel10 chat, code, translation) | 0 | 0 |

- **REL-11 arithmetic:** 0.188 → 0.438 with tools on (rule calculator off).
- **Raw** never executes a call, as required. REL13T therefore prints `<calc>12*12</calc>` as text in Raw on
  15% of rel13 calculation items. The web chat runs Raw, so this is one more reason REL13T is not deployed.
- **Unneeded calls:** none in everyday chat, code or translation, in any configuration; none executed.
  - The first table counted 4 calls on REL-11 items as unneeded. Those items are arithmetic without an
    "answer" field, so the scorer was wrong; it is fixed.
- **Code requests** never execute a call. `call_allowed`: no digits, or a code / JSON / translation request,
  means no execution. Calls inside ``` blocks are never touched.
- **Safe evaluation:** the call is evaluated by an AST walk over integers and + − × ÷ only
  (`hgai11/tools.evaluate`). The tag pattern admits only digits, operators, brackets and spaces; anything
  else is never run. Covered by `test_calc_words` (engine with a stub model).

**Fixed after the first run (RT2.1, commit f05f281):**
- An executed call was sometimes not the reply. The attempt holding "The answer is 2" was rejected by the
  reply checks; the second try said something unrelated ("A GPU is a processor…"), yet the call still counted
  as executed.
  - Now a reply that is the verified calculator's sentence is sent (the model wrote little besides the call).
  - Calls of attempts that were not sent are recorded apart (`tool_calls_discarded`).
  - Effect on items answered by the tool, right: rel12 0.0 → 0.333 (calculator off) and 0.0 → 0.5 (words).
- "12 por 12" and "12 vezes 12" were answered in English ("The answer is 144, meow").
  - The operation word now names the language (`calc_words.calc_lang`): "El resultado es 144, miau."
  - "12 por 12" alone is read as a calculation; alone, "por" stays too common to mean "times".

## 2. Separating rule, tool and model

Same REL13T weights, rel13 set, share of calculation items answered by each part, and how often it was right:

| configuration | rule | tool | model | other | final answer right |
|---|---|---|---|---|---|
| calculator off, tools off | 0 | 0 | 0.35 (0.214 right) | 0.65 | 0.075 |
| calculator off, tools on | 0 | 0.175 (0.714 right) | 0.275 (0.182) | 0.55 | 0.175 |
| RT2.1 words, tools off | 0.70 (0.857 right) | 0 | 0.10 | 0.20 | 0.60 |
| RT2.1 words, tools on | 0.70 (0.857 right) | 0.075 (0.667 right) | 0.10 | 0.125 | 0.65 |

The rule calculator answers most calculation items. The model's tool calls add a little on top, about +0.05
on rel13 and +0.04 on rel12, from items the rules do not read. Without the rules, tool calls take the model
from 0.075 to 0.175.

## 3. The calculator runtime (RT2 → RT2.1) on the same weights

REL12A weights, Hybrid:

| | RT2 (basic) | RT2.1 (words) |
|---|---|---|
| rel13 final answer (calculation items) | 0.15 | 0.60 |
| rel13 one-digit facts | 0.0 | 0.875 |
| rel12 final answer | 0.25 | 0.292 |
| core strict | 0.414 | 0.419 |
| core arithmetic | 0.563 | 0.676 |

Core strict by language: ko 0.500 → 0.504, ja 0.346 → 0.382; en, zh-Hans, zh-Hant, ru, es and pt unchanged.
Other core kinds are unchanged.

RT2.1 also adds:
- everyday wording in 8 languages ("7하고 6 합치면", "8개씩 7줄", "6かける7", "7 rows of 8", "8 рядов по 7",
  "每排8个…");
- a question back when the operation is not stated ("7이랑 6 계산해 줘" → which operation?);
- the cat voice by default ("계산하면 56다냥 :3"), a plain voice when plain talk was asked ("답은 42야."), and
  the bare number when only the number was asked;
- in Raw, nothing.

The same runtime on REL13T gives the same gains (rel13 0.60 / 0.65).

**Regression check for the REL12A weights with RT2.1: passed.** Core strict is not lower in any language,
and no core kind is lower. Not deployed: the update is reported here first. The service keeps RT2.

## 4. Model vs runtime (same runtime, different weights)

RT2.1 words with tools on: REL12A vs REL13T.

| set | REL12A | REL13T |
|---|---|---|
| rel13 | 0.327 | 0.337 |
| rel12 | 0.404 | 0.398 |
| core strict | 0.419 | 0.409 |

By language:
- REL13T is better in ja (0.393 vs 0.382) and ru (0.508 vs 0.497).
- REL13T is worse in ko (0.484 vs 0.504), zh-Hans (0.326 vs 0.352), zh-Hant (0.241 vs 0.272) and pt (0.290 vs 0.306).

The tool calls do not make up for the Korean loss. REL-14 trains without tool rows and compares a start from
REL12A with a start from REL13T (README.md).
