# RT2.2: prompt window and context budget for REL12A (2026-12-31)

**Release:** `v11-pi-ml-100k-rel12a-experimental-52474148790-rt4`.
- Approval: the owner approved the larger prompt window on 2026-12-31. This is an experimental release, not a production quality approval.
- Model: the same REL12A INT8 weights (sha256 `efaccdb0…ff076fcff3`, unchanged from rt2 and rt3).
- Not deployed: REL14A, REL14K and REL15.
- Rollback: rt3 (RT2.1).

## 1. What limited context on the Pi

**Limit 1: the window.** `--max-prompt-tokens 192`.
- The system prompt takes 105–152 of those tokens.
- That leaves 40 (ru) to 87 (zh) tokens for the conversation.

**Limit 2: a hidden cap.** The prompt was limited to `512 − max_new_tokens`. With the Pi's `--max-new-tokens 256`, any
`--max-prompt-tokens` above 256 would silently have been 256.

**Limit 3: context hygiene took the user's words with it.**
- Context hygiene keeps a bad reply out of later prompts: repeated text, an unprompted introduction, garbled output.
- It removed the whole exchange, including the user's message.
- So "My cat is called Mocha" vanished whenever the model's answer to it was bad.

This was the largest cause. On the rel15 evaluation (REL12A, Raw), the asked value was in the prompt:
- **58%** of the time at 320 tokens with old hygiene;
- **100%** at 320 tokens once the user's turns are kept.

## 2. Changes (runtime only)

| option (serve) | installer default | what it does |
|---|---|---|
| `--max-prompt-tokens` | **320** (was 192) | prompt window |
| `--min-reply-tokens` | 128 | dynamic budget. The prompt may use the 512-token context up to this reserve, and the reply gets the rest, up to `--max-new-tokens` (256). Prompt + reply never exceed 512. |
| `--keep-user-turns` | on | A reply kept out of the context keeps the user's turn, joined to their next message. When older turns must go, they still go oldest first, and the current request is always kept whole. |
| `--prefill-seconds` | 12 | The prompt is shortened further (oldest turns first) when its *uncached* part would take longer than 12 s. The speed comes from the server's own load calibration and then its real requests, so a slow Pi limits itself. |
| `--trim-replies` | off | Shortens earlier replies before dropping turns. It never triggered at 320 on the evaluation sets, so it is off. |
| `--system-prompt compact` | off | Shorter system prompts (`langs.SYSTEM_COMPACT`, 47–52 tokens instead of 99–146). They scored lower on these weights (§3), so they are off. They stay available for a model trained with them. |

**Not changed:**
- Raw has no rule-based answer extraction, calculator or tool calls. `test_rt22` checks this.
- Training serialization is unchanged. `encode_dialogue` without the serving options gives the same tokens; this is tested too.

## 3. Measurements

**Setup:** REL12A, Raw, local x86 numpy INT8 runtime, the Pi's serving rules, 2 seeds on rel15 (1 seed on rel10/12/14).

**Context accuracy.** "Value in prompt" means the asked value was still in the model's prompt. "Copy" means the exact value was in the reply.

| window | user turns kept | value in prompt | copy | copy when in prompt | s1 / s2 / s3 / s4 | tone kept over turns | max prompt seen |
|---|---|---|---|---|---|---|---|
| 192 (rt3) | no | 0.293 | 0.039 | 0.133 | .09 / .00 / .05 / .02 | 0.250 | 192 |
| 192 | yes | 0.594 | 0.094 | 0.158 | .19 / .08 / .11 / .00 | 0.417 | 192 |
| 256 | no | 0.555 | 0.066 | 0.120 | .09 / .03 / .06 / .08 | 0.250 | 256 |
| 256 | yes | 0.969 | 0.133 | 0.137 | .19 / .13 / .13 / .09 | 0.417 | 256 |
| 320 | no | 0.582 | 0.070 | 0.121 | .09 / .03 / .06 / .09 | 0.250 | 302 |
| **320** | **yes** | **1.000** | **0.137** | 0.137 | .19 / .13 / .13 / .11 | 0.417 | 302 |
| 384 | yes | 1.000 | 0.137 | 0.137 | same as 320 | 0.417 | 302 |
| 320, compact system | no | 0.586 | 0.070 | 0.120 | | 0.083 | 215 |
| 320, compact, kept, trim | yes | 1.000 | 0.113 | 0.113 | | 0.333 | 215 |

**Reading:**
- Once the value is in the prompt, the model copies it about 14% of the time, whatever the window. That is the model's
  ability (REL-15 trains it); the runtime's part is to keep the value in the prompt.
- The evaluation conversations never needed more than 302 tokens, so 384 measured the same as 320.
- **320 was chosen.** It covers these conversations with room left, and keeps a reply reserve of at least 192.
  - 384 would cut the reserve to 128 and cost more prefill, with no measured gain.
  - 256 already reached 0.969, so 320 is the safer of the two for real four-exchange conversations.
- "Not told" questions are a very small sample (16 items, 2 seeds). They went from 1 right answer to 0 once more of
  the conversation was visible. REL-15 trains these answers.

**No regression on the other sets** (Raw, overall ok):

| set | 192, as in rt3 | 320 + user turns kept | 320 + kept + compact system |
|---|---|---|---|
| rel10 (situational tone, cat chat) | 0.229 | 0.243 | 0.196 |
| rel12 (tone switches, code) | 0.222 | 0.246 | 0.234 |
| rel14 (identity, code, Japanese, asking back) | 0.111 | 0.167 | 0.139 |
| rel10 tone ok / rel14 tone ok | 0.760 / 0.667 | 0.765 / 0.667 | 0.740 / 0.500 |

The compact system prompt lowers tone and identity scores on a model trained with the full one, so it stays off.

**Speed and memory** (`scripts/bench_context.py`; x86 runner, 1 thread, native INT8 kernel; **not a Pi**).

| prompt | cold prefill s | system cached s | earlier turns cached s | 64-token reply s | peak RSS MB |
|---|---|---|---|---|---|
| 192 | 0.30 | 0.16 | 0.07 | 0.81–1.07 | 94.4 |
| 256 | 0.37 | 0.23 | 0.07 | 0.83–1.11 | 97.3 |
| 320 | 0.47 | 0.34 | 0.08 | 0.95–1.26 | 100.2 |
| 384 | 0.57 | 0.43 | 0.08 | 0.85–1.34 | 103.0 |

- Decode speed (about 80 tokens/s here) does not depend on the window.
- 320 instead of 192 costs about 6 MB and, without cache, 0.18 s here.
- In a running conversation, the prefix cache keeps the earlier turns, so the next turn's prefill is about the same at
  any window.

**The Pi is slower by an unmeasured factor.** This session has no access to the device, so two on-device safeguards
cover it:
1. **The prefill cap.** The server measures its own speed and keeps the uncached part of a prompt under 12 s.
2. **The installer's health check** runs a 4-turn conversation that fills the window (`--context-probe-seconds 30`).
   - If the first token comes later than 30 s, the install fails and the Pi rolls back to rt3.
   - The probe's prompt tokens, cached tokens, prefill and first-token times are kept in
     `/var/lib/hgaim-experimental-update/health-<tag>.json`.

To measure the Pi by hand (it loads a second model copy, about 100 MB, and changes no service):

```bash
ssh -t PI_USER@PI_HOST 'B=/home/doubleduo/bot; cd "$B/hgaim-experimental-v11-pi-ml-100k-rel12a-experimental-52474148790-rt4" && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 taskset -c 1-3 "$B/hgaimeow-v11/.venv/bin/python" scripts/bench_context.py --checkpoint hgai11_int8.npz --repeats 1 --lengths 192,320'
```

## 4. Checks in the packaging run

**Before publishing:**
- model hash;
- ARM64/ARMv7 kernels under qemu;
- the regression suite;
- runtime tests on the real checkpoint (`test_calc_words`, `test_v11_stop`, `test_rt22`);
- serving with the Pi command line: health questions, calculator expectations in Korean, Japanese and Spanish, and the
  context probe;
- streaming framing;
- `bench_context.py` (release asset `bench_context_x86.json`).

**On the Pi**, the installer:
- checks hashes, memory and the kernel;
- switches the service with the new flags and checks health, including the context probe;
- rolls back on any failure.

HG Bot and BotPro use the same socket and protocol and need no change.
