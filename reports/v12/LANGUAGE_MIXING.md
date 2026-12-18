# Language mixing on the website: causes and fixes (2026-12-18)

Website reports: a Spanish or Portuguese user got English replies, and Korean, Japanese,
Chinese or Russian users got an English reply to a short message ("python3", "C++?",
a typo, random letters). Measured on the deployed 25k model (`hgai11_int8.npz`, RT4
release, unchanged) with the runtime of this branch, Hybrid mode, held-out sets that are
not used for training (`data/eval_v12/`, EvalGuard-protected).

## Causes (each reproduced before the fix)

1. **Short Spanish/Portuguese messages were classified as English.** `route_lang` needs a
   margin of 2 lexicon words over English before it leaves the ko/en path, so 2–4 word
   messages ("estoy agotada", "valeu demais", "150 - 39 dá quanto") never reached es/pt.
   The lexicons also lacked frequent chat words.
2. **Messages with no language of their own defaulted to English.** A program name, a code
   fragment, one unknown token or random letters contain only Latin letters, and anything
   Latin that is not es/pt was English. In a Korean conversation "python3" was answered in
   English. A first message of this kind had no conversation language to fall back on.
3. **Words every language uses decided the language.** "no" is in the Portuguese lexicon,
   so "no way" and "no no no" in an English conversation were answered in Portuguese
   (pre-existing, found while testing this change).
4. **The website does not send its interface language.** Nothing told the runtime that the
   page was in Spanish, so cause 2 could not be resolved for the first message.

Not a cause: the model itself. These are routing decisions taken before generation;
Raw Neural output is evaluated unchanged and no reply is rewritten.

## Fixes (runtime only, no retraining)

| commit | change |
|---|---|
| 28ecb8c | es/pt rule for 2–6 word messages (own words required, more than English and the other language); everyday es/pt vocabulary; server reads `lang` / `locale` / `ui_lang` / `language` (`pt-BR` → pt, `zh-TW` → zh-Hant) and uses it only when the session has no language yet |
| d568536 | the es/pt rule needs its own words to cover half the message ("List 3 animals as a numbered list." had become Portuguese through "as" and "a") |
| 8b721e6, 835eda4 | `no_language()`: 1–3 Latin tokens shaped like code, or one token no lexicon knows, keep the conversation's language (any language, English included); ok/yes/no count for no language in short messages; "no" added to Spanish, "claro" to Portuguese |

The interface hint changes nothing for a message that has a language ("hello there" on a
Japanese page is answered in English). The rules use general vocabulary and code syntax,
not the evaluation items; the categories they address are the ones the website reports.

## Results

Held-out input-understanding set (1,009 items, 8 languages, `data/eval_v12/heldout_inputs.jsonl`),
25k model, Hybrid. Every item is a fresh one-turn conversation, so without a hint there is no
conversation language to keep: the language-less rule cannot act there, and the numbers stay flat.

| runtime | strict | lang_ok | gibberish lang_ok | unknown word lang_ok | code keyword lang_ok | code fragment lang_ok | greeting | arithmetic | empty | severe repetition |
|---|---|---|---|---|---|---|---|---|---|---|
| before (4025262) | 0.351 | 0.643 | 0.500 | 0.868 | 0.125 | 0.125 | 0.652 | 0.750 | 0 | 0 |
| es/pt rule (28ecb8c) | 0.383 | 0.675 | 0.500 | 0.868 | 0.125 | 0.125 | 0.674 | 0.875 | 0 | 0 |
| + coverage rule (d568536) | 0.383 | 0.675 | 0.500 | 0.868 | 0.125 | 0.125 | 0.674 | 0.875 | 0 | 0 |
| + language-less rule (8b721e6) | 0.384 | 0.675 | 0.500 | 0.868 | 0.125 | 0.125 | 0.674 | 0.875 | 0 | 0 |
| 8b721e6 + interface language (`lang` sent) | **0.466** | **0.989** | 1.000 | 1.000 | 1.000 | 0.891 | 0.717 | 0.875 | 0 | 0 |

The same messages in the middle of a conversation (routing decision `query_lang(prompt, prev=item
language)`, no generation): 0.846 before, 0.848 after d568536, **0.991** after 8b721e6 (gibberish
0.75 → 1.00, code keywords 0.38 → 1.00, code fragments 0.28 → 0.89). Remaining misses:
"SELECT name FROM" in every language ("name" is an English word), "nos vemos pronto" (es) and
"me deu vontade de chorar" (pt). They are left as they are rather than fitted.

No regression on the other protected sets (Hybrid, item by item against
`eval_v12_base25k.json` / `eval_persona_base25k.json`):

| set | before strict / lang_ok | after strict / lang_ok |
|---|---|---|
| answers_78 | 0.537 / 0.987 | 0.537 / 1.000 (v12-pt-04 now Portuguese) |
| web_regression_30 | 0.267 / 1.000 | 0.267 / 1.000 |
| web_robustness | 0.750 / 0.941 | 0.750 / 0.941 |
| heldout_skills | 0.132 / 0.913 | 0.132 / 0.913 |
| heldout_persona | 0.092 / 0.908 | 0.091 / 0.929 (one item added by the regenerated set) |

Raw Neural and Guarded, item by item on the same sets with the final code (835eda4): the only
changed item in all three modes is v12-pt-04 ("Quantos dias tem uma semana?"), now answered in
Portuguese (lang_ok false → true); answers_78 lang_ok Raw 0.936 → 0.949, Guarded 0.974 → 0.987;
every other set is identical in strict and lang_ok. Raw output is the model's own text; only the
language it is asked to answer in changed.

Target "language consistency ≥ 98 %": met on the held-out inputs only when the website sends its
interface language (0.989); without it the first message of a session cannot be decided for
language-less input (0.675). Inside a conversation the routing is right 99.1 % of the time.

## Side finding: a checker false positive

`checks.repetition_reasons` flagged "HGAI는 HGSoft의 AI 서비스 이름이다냥. 나 HGAIM은 그 서비스의
고양이 AI고, 이름은 HGAI Meow에서 왔어냥." as `repeated_word`: since "meow" is excluded as a cat sound,
only 6 Latin words remain and "HGAI" twice is 33 %. Guarded mode uses the same check and would have
rejected this correct identity answer. A word now has to occur at least 3 times (8b721e6); the
evaluation of web-28 is back to its baseline result.

## What remains

- The website must send `lang` (or `locale`) with each request for the first-message case
  (`docs/WEBSITE_NOTICES.md`); the website code is not in a repository this session can reach.
- "Diga a capital da China." is still answered in English (only "a" and "da" are known
  Portuguese words); longer es/pt questions route correctly.
- Training data generated after these changes differs slightly (the generators validate reply
  language with the same functions); the running SFT ablation used the earlier files.
