# Next-generation direction: the comparison finished, the shape stays

`NEXTGEN_PLAN.md` asked which of three directions the formal model should be built on. Run
`51272375216` finished all three candidates at the full planned step count, so they are compared
at an equal training-text budget of 24.0 MB of UTF-8 text, scored in bits per byte on the same
held-out documents.

## What the run measured

| candidate | params | vocab | steps | full held-out bpb | final val nats/token | bytes/token |
|---|---|---|---|---|---|---|
| `E-gqa7-896x10` (d896 × 10, GQA 14/2) | 105,531,776 | 32K | 1545/1545 | **2.3421** | 6.1828 | 3.8222 |
| `v11-pi-26M` (d384 × 8, MHA) | 26,450,304 | 32K | 1545/1545 | 2.3758 | 6.2721 | 3.8222 |
| `ng-24k-384x10` (d384 × 10, MHA) | 26,918,784 | 24K | 1598/1598 | 2.4074 | 6.1160 | 3.6564 |

Training throughput is not comparable between rows: the three jobs landed on different runner
CPUs and `ng-24k-384x10` ran without bf16.

Runtime, int8 NumPy, one thread, x86, random weights — converted to bytes of output per second,
because a 24K model needs more tokens for the same text:

| candidate | int8 weights | peak RSS | prefill | decode | decode bytes/s |
|---|---|---|---|---|---|
| `E-gqa7-896x10` | 101.1 MB | 162.7 MB | 286.4 tok/s | 23.71 tok/s | **90.6** |
| `v11-pi-26M` | 25.5 MB | 84.1 MB | 987.1 tok/s | 83.89 tok/s | **320.6** |
| `ng-24k-384x10` | 25.9 MB | 85.6 MB | 768.6 tok/s | 82.01 tok/s | 299.9 |

## Option 2 lost on both axes, and said something useful

`ng-24k-384x10` is the only candidate that is worse than the current shape on quality *and*
slower in bytes. It has 25% more non-embedding parameters than `v11-pi-26M` (17.70M vs 14.16M)
and two more layers, and it converted that into a clearly better per-token loss — 6.116 against
6.272 nats. It still lost, because a 24K vocabulary packs 3.6564 bytes into a token where 32K
packs 3.8222, and the 4.3% loss in bytes per token more than ate the depth gain.

So at this scale the vocabulary is worth more than the depth it would pay for. That rules out
shrinking the vocabulary, and it is also the reason this run cannot say whether depth alone
helps: the 24K candidate changed two things at once. A clean depth test would be d384 × 10 on
the unchanged 32K tokenizer, and that is a separate question from the one asked here.

## Option 3 wins quality by 1.4% and cannot be served

`E-gqa7-896x10` is the best model in the table, by 0.0337 bpb — 1.4% — for 4.0x the parameters.
Against that:

* **It does not fit the device.** The Pi has 856 MB of RAM, of which 209 MB is available right
  now with the website, the bots and the account service running; the measured peak RSS is
  162.7 MB on x86 and 167.4 MB for a comparable 100M int8 model under ARMv7
  (`reports_arm/armv7_qemu_100m.json`). It would fit only by displacing the rest of the server,
  and `get_throttled=0x50005` says the board is already under-voltage throttled.
* **It is 3.5x slower per character**, 90.6 bytes/s against 320.6 — before the Pi's A53 cores,
  which are shared with everything else on the box.
* **It costs 2.5x to train**: 21.0 days against 8.5 for 2B tokens on one runner.

A 1.4% improvement in bits per byte does not buy any of that back, and bpb ranks architectures —
it does not predict release quality, where the current line fails by a wide margin for reasons
(arithmetic, persona, the plain-tone boundary) that four times the parameters at this token
budget does not obviously address.

## Decision

**Formal model development continues on option 1: the 26.45M / 32K shape, unchanged.** It is
within 1.4% of a model four times its size at an equal text budget, it is the only candidate
that runs on the hardware the service actually has, and — a head start this comparison does not
capture at all, because every candidate here trained from scratch on 6.3M tokens — it already
has the step-100,000 pretraining checkpoint the deployed model is built on.

The next step for the formal line is therefore SFT, not a new architecture: REL-8 (`RSAE`,
`RSAEV`) as staged in `reports/release/rel8/SFT_REL8.json`, whose documented start condition —
this comparison finishing — is now met.

Nothing here is released, approved or deployed. The experimental Pi release keeps its own
approval state, and the production gate in `RELEASE_CRITERIA.md` is unchanged.
