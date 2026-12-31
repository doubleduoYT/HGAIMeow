# HGSoft knowledge SFT: a separate experiment (plan)

**Status:** prepared, not started. The SFT workflow refuses to run while another SFT run is active, and
REL-15 (run 52921565582) is still running. Start: copy `SFT_KB.json` to `SFT_REL_NEXT.json` and commit it
after REL-15 has finished. Nothing is released, approved or deployed by this experiment.

## Question

How much verified HGSoft knowledge can the 26.45M model learn as model knowledge (Raw, no knowledge base),
and what does each share cost the general skills?

## Design

| variant | start | steps | mix | knowledge rows |
|---|---|---|---|---|
| KB0 (control) | REL12A (32,000 SFT steps, deployed experimental) | +1,000 | REL-12 mix | none |
| KB1 | REL12A | +1,000 | REL-12 mix | 1% of the batches |
| KB3 | REL12A | +1,000 | REL-12 mix | 3% |
| KB6 | REL12A | +1,000 | REL-12 mix | 6% |

**Knowledge rows:**
- `data/hgsoft_kb/sft_candidates_20261231.jsonl`, 3,006 dialogues, source `hgsoft-kb`, mix presets `kb1`, `kb3` and `kb6` in `hgai11/sft_data.py`.
- They hold only the verified facts in `data/hgsoft_kb/facts.jsonl`; pending topics are answered "not verified".
- The held-out phrasing of every fact is excluded: the builder refuses to write if a training question equals an evaluation question.

**Control:** KB0 runs the same number of steps without knowledge rows. A regression that KB0 shows as well comes from the extra steps, not from the knowledge rows.

## Measurements

Snapshots at 500 and 1,000 steps, in **Raw**:

| what | set | reading |
|---|---|---|
| knowledge learned | `hgsoft` (592 items, held-out phrasings) | `ok`, `qa`, `compare`, `unknown`, `invented_said_unknown` |
| no invented facts | `hgsoft` unknown + invented names | must not fall below KB0 |
| general skills | `rel10`–`rel15` and core sets (answers, web, skills, persona, inputs) | chat, code, translation, story, arithmetic, multilingual, tone |

**Baseline** (REL12A, before this experiment), `hgsoft` set:

| mode | ok | ok from the model |
|---|---|---|
| Raw (v2, 456 items) | 0.042 | 0.042 |
| Hybrid, knowledge base off (592 items) | 0.069 | 0.012 |
| Hybrid, knowledge base on (592 items) | see `reports/release/kbsft/RUNTIME_KB.md` | rule answers, not model knowledge |

**Decision rule:**
- A share is kept only if its general-skill scores stay within the KB0 noise: per-set `ok` no more than 0.02 below KB0.
- It must also not invent more than KB0.
- Among those, the share with the best Raw `hgsoft` score is chosen.
- If none qualifies, the runtime knowledge base alone stays (Hybrid), and the model is not trained on the knowledge.
