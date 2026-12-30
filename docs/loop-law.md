# How does the compute-optimal loop count scale?

Registered December 30, 2026, after the [coverage phase](coverage-transfer.md)
closed at Round 80 with all 42 admissions used. Its stop and results remain final.

**H22.** The training compute that is best spent on loops, rather than on more
updates, follows a power law in compute, adjusted for task length and model width:

> log2 L\* = a + b·log2(C / 1 PFLOP) + c·log2(digits / 8) + e·log2(N / N128)

Here L\* is the IsoFLOP-optimal number of loops, C is training FLOPs per run and N
is the parameter count. [Experiment 11](../results/experiment-11/analysis.md) measured
b ≈ 0.483 for one length and one width with two seeds. This phase checks whether
that exponent replicates, whether harder data or more parameters shift it and
whether the joint law predicts configurations that were never fitted.

## Why addition, not a second task

In Round 77's pointer pilots, direct prediction stayed at chance (2.9–5.0% validation
accuracy, looped or untied) while the written path reached 100%. Before this
registration, unregistered development runs (pointer v2, 32 nodes, 16 hops, 2 stored
blocks, 0.41M parameters) reached 92–100% on one hop in the best runs but stayed at chance
(about 3%) for every count from 2 to 16 hops through 60,000 updates, under mixed,
hold-and-ramp and frontier curricula. A law fitted to a learning
floor would measure optimization failure rather than loop allocation. Carry length
gives a controlled difficulty axis that every model in range does learn.

## Registered lines

Every model has two stored blocks with whole-stack loops, four heads, batch 64,
AdamW and the same warm-up and cosine schedule. Only width, operand length and the
loop count change. Lines with the same digit count share a seed panel, so their
data streams are paired.

| Line | Digits | Width | Parameters | Role |
| --- | ---: | ---: | ---: | --- |
| A | 8 | 128 | 400,141 | Replicates Experiment 11 |
| B | 12 | 128 | 400,141 | Task length |
| C | 16 | 128 | 400,141 | Task length |
| D | 8 | 256 | 1,586,701 | Parameters |
| E | 8 | 64 | 101,773 | Parameters |
| F | 16 | 256 | 1,586,701 | Held out (prediction only) |
| G | 12 | 64 | 101,773 | Held out (prediction only) |

Block-steps per run, rounded to multiples of 640 so every loop count gets whole
updates. Estimated training FLOPs match within 0.75% across loop counts:

| Line | 0.1 PF | 0.2 PF | 0.4 PF | 0.8 PF | 1.6 PF |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 47,360 | 94,080 | 188,800 | 377,600 | – |
| B | 32,000 | 64,640 | 128,640 | 257,280 | – |
| C | 24,320 | 48,640 | 97,280 | 193,920 | – |
| D | 12,160 | 24,320 | 48,000 | 96,000 | 192,640 |
| E | 181,760 | 363,520 | 727,680 | – | – |
| F | – | 12,800 | 24,960 | 49,920 | – |
| G | 122,240 | 244,480 | 489,600 | – | – |

## The slice ladder

Each round is one **IsoFLOP slice**: one line at one compute target, loop counts
1, 2, 4 and 8. If the previous slice on that line chose at least four loops, the
window shifts to 2, 4, 8 and 16. The [ladder](../loopbudget/looplaw.py) is breadth-first by compute:
all core lines at 0.1 PF, then 0.2, 0.4 and 0.8, then D at 1.6. That is 20 core
slices, followed by six held-out slices: F at 0.2, G at 0.1, F at 0.4, G at 0.2,
F at 0.8 and G at 0.4. Width 64 stops at 0.4 PF, because 0.8 PF would take about
nine GPU-hours.

Per slice and arm: three fixed learning rates (0.001, 0.003 and 0.006; 0.0005, 0.0015
and 0.003 at width 256), one pilot seed each, chosen by **validation loss**. Three
fresh confirmation seeds then train at the chosen rate. That is 24 runs per slice.
For panel `n` (100 for 8 digits, 101 for 12, 102 for 16), the pilot seed is
`10000 + 10n`, confirmations use offsets 2–4 and the test seed is `30000000 + n`
with 400 examples per carry bucket.

**Estimator.** As in Experiment 11: fit a parabola to the mean log held-out hard
loss against log2(loops). An interior vertex is L\*. Otherwise the slice counts at
its best measured loop count, labeled as an edge or, for a middle count, `no interior fit`.
Loss is the measurement, so
ceilings and floors never skip a slice. A pilot that diverges loses its rate and
is kept as evidence. If every rate diverges for one arm, the slice ends as
`diverged`. A diverged confirmation still stops the round.

## Pre-registered decisions

**H22.1 Replication (line A).** Use the [H16 rule](protocol-11.md): with at least three
compute levels, the pooled slope and every seed slope must be positive, and L\*
must at least double from the smallest to the largest budget. Also report the
mean absolute log2 error of the frozen Experiment 11 law (3.49 loops at 8.14e14
FLOPs, exponent 0.483). The verdict is labeled interim until line A finishes.

**H22.2 Task length (C vs. A).** Mean log2(L\*<sub>C</sub> / L\*<sub>A</sub>) at
shared compute levels. **Supported** if at least +0.5 with the same sign at ≥75% of
levels. **Opposite** if at most −0.5 with that agreement. Otherwise there is no
reliable shift. It needs at least two shared levels and is scored when both lines
finish or the study stops.

**H22.3 Width (D vs. E).** The same rule. A shift of −0.5 or less means extra
parameters **substitute** for loops (supported). +0.5 or more means wider models
want more loops (opposite).

**H22.4 Held-out prediction.** Before each F or G slice, freeze two forecasts
from the scored core slices: the joint law above and a compute-only law. The joint
law needs at least six points spanning two lengths and two widths. **Supported**
if, over at least three held-out slices, the joint law has lower absolute log2
error on at least two thirds of them **and** lower mean error. Forecasts can never
be refitted after the slice starts. Fewer than three scored held-out slices is
unscored.

A positive H22.4 is the claim this repository is after: a law that predicts the
best loop count for a length and width it never saw. A negative result is also
publishable: the Experiment 11 exponent would then be specific to one configuration.

## Guardrails and cost

| Item | Value |
| --- | --- |
| Admissions in this phase | **60** (Rounds 81–140), continuations included |
| End | January 31, 2027, 17:00 Eastern |
| Job window | 8 hours |
| Cost skip | Projected pilots + confirmations > 6 hours |
| Expected GPU time | About 34 hours for the core, 9 for held-out slices |

Measured on the RTX 2070, a petaFLOP costs about 1,650 s at width 64, 610 s at width
128 (475 s at 16 digits) and 317 s at width 256. A projected overrun skips that
slice and retires the larger slices on the same line only. Two consecutive
overruns stop the worker for review. The 26 slices leave 34 admissions for verified
continuations; there is no automatic renewal.

Only a receipt bound to the exact Round 80 stop, its controller and the new
detached code pin opens this phase (`results/campaign/looplaw.json`). The factory
replays every slice on CPU and checks it was the registered next question before
publishing [the report](../results/campaign/loop-law.md) and the README summary.
