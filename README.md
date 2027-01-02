# Looped Compute Budget

**When is reusing Transformer layers worth more than taking additional optimizer steps?**
I train small causal Transformers from scratch on one RTX 2070. The goal is a rule
that predicts which choice wins on a new problem, not just a curve that fits old runs.

[Next study](docs/loop-law.md) · [Latest comparison](#latest-factory-comparison) · [Research log](docs/log.md) · [Run a model](#quick-start)

## Our strongest finding: which examples the model sees matters

Replacing a quarter of random training examples with difficult carry patterns improved
exact-answer accuracy in **all 15 paired tests** at matched compute within each row.

| Addition | Random training | 25% targeted | Gain on hard test cases |
| --- | ---: | ---: | ---: |
| [8 digits](results/campaign/round-44/complete.json) | 59.9% | 100% | +40.1 points |
| [12 digits](results/campaign/round-60/complete.json) | 62.2% | 100% | +37.8 points |
| [16 digits](results/campaign/round-70/complete.json) | 38.7% | 97.7% | +59.0 points |

Five fresh paired seeds per row, separately trained lengths. Learning rates matched
at 12 and 16 digits, not at eight. Weighted like ordinary random 16-digit sums, both
models scored about 99.7%. On the [subset where a carry actually crossed 8–15 columns](docs/coverage-transfer.md#historical-check),
they scored **20.2% vs. 97.1%**. That last breakdown is exploratory.

## What else held up?

- **Loops need enough budget.** On four-digit sums [one pass won at 24k block-steps](docs/experiment-7.md).
  At [96k](docs/experiment-8.md), three beat one **95.4% to 82.1%** across five fresh seeds.
- **Depth helped more consistently than sharing.** In [comparisons that passed the learning check](results/campaign/factory.md),
  recurrent models beat wider, shallower models in 39/40 accuracy pairs, but equally deep
  independent layers in only 26/55. [No loop location consistently won](results/campaign/scale.md).
- **Bigger was not reliably better.** At equal updates, widening a 0.40M model to 6.32M
  parameters cost about 16× the compute and scored 60.2% instead of 84.1%. In a
  [separate fixed-budget sweep](results/experiment-12/analysis.md), eight passes led at 95.3%; sixteen scored 40.7%.
- **Representation matters.** [Written carries or reversed sums](docs/experiment-3.md)
  reached 100% on four digits at 48k block-steps, even on withheld carry patterns.

## Is there a scaling law?

**Not yet.** Across 16× more compute, [one eight-digit study](results/experiment-11/analysis.md)
estimated optimal passes as **L\* ∝ compute<sup>0.483</sup>**. The measured winners were
1, 1, 2, 2, 2 ([exponent 0.30 without interpolation](results/experiment-11/robustness.md)).
With one model size and two seeds, the direction is better supported than the exponent.

![Hard loss and accuracy by loop count and estimated optimal passes at five budgets](results/experiment-11/isoflop.png)

With targeted training, one pass used the least median compute to sustain 95% validation
accuracy at each measured carry length on 12 and 16 digits. Our [registered test](docs/scaling-campaign.md#h20-compute-to-95)
did not establish a special advantage for extra passes on longer carries.

**Coverage did not change the payoff from loops.** Five passes beat three by
[20.9 points with random training](results/campaign/round-56/complete.json) but
[tied near 100% with targeted training](results/campaign/round-48/complete.json).
The [registered test](docs/coverage-transfer.md) of that interaction (H21) was
inconclusive. On pointer chasing, direct prediction stayed at chance (3–5%) while
[writing the path](results/campaign/coverage.md#round-77-32-node-pointer-chasing-untied-looped-and-written-paths) reached 100% in pilots.

**Next: a loop law across compute, data and parameters.** The [loop-law study](docs/loop-law.md)
(H22) measures the IsoFLOP-optimal loop count (1–16) at 0.1–1.6 PFLOPs on 8-, 12- and
16-digit addition and at widths 64, 128 and 256 (0.10M–1.59M parameters). It then
fits one law and must predict two **held-out** length/width pairs better than a
compute-only law. Admissions: 60. End: January 31, 2027.

**Then: faster measurement.** [Experiment 14](docs/protocol-14.md) replays five finished
slices with several runs trained as one stacked model, in full and half precision. It adopts
a faster trainer only if the answers do not change. It runs in a pause between two loop-law
rounds, which then resume unchanged.

**Registered during the loop law: an update gate ([H25](docs/update-gate.md)).** In 9 of
the first 15 slices, one loop won and deeper arms often failed to learn. At fixed
block-steps, L loops get 1/L of the updates. H25 predicts a 50% chance of learning at
about 8,870 · (digits / 8)<sup>0.88</sup> · (N / N128)<sup>0.22</sup> optimizer updates.
The last eight slices, including all six held-out ones, test the frozen forecasts.

## Latest factory comparison

<!-- factory:latest -->
[Round 105](results/campaign/round-105/complete.json) · 16-digit addition, width 256, 0.8 PFLOPs per run, 1/2/4/8 loops, held-out prediction: **no interior fit, L\* = 2.00 loops**.
Held-out hard loss by loops: 1: 1.1076, 2: 1.0210, 4: 1.8490, 8: 1.9421.

H22.1 replication (8 digits, width 128): **supported**. Exponent +1.114 (Experiment 11: +0.483); seed exponents +0.984, +1.075, +0.570. Mean absolute log2 error of the frozen Experiment 11 law: 0.78.
H22.2 task length (16 vs. 8 digits, width 128): **opposite: longer additions need fewer loops**. Mean -1.21 log2 units (0.1: -0.19, 0.2: -0.16, 0.4: -2.18, 0.8: -2.30).
H22.3 width (256 vs. 64, 8 digits): **supported: parameters substitute for loops**. Mean -1.63 log2 units (0.1: -1.40, 0.2: -1.74, 0.4: -1.75).
H22.4 joint law on 20 core slices: log2 L* = +1.75 +0.375 log2(C/1 PF) -0.939 log2(digits/8) -0.485 log2(N/N128). Compute only: exponent +0.254.
H22.4 held-out prediction: **pending**. Joint law closer on 2/5 scored slices; mean absolute log2 error 0.72 vs. 0.42.

[Next slice](results/campaign/loop-law.md#next-decision): 12-digit addition, width 64, 0.4 PFLOPs per run, 1/2/4/8 loops, held-out prediction.
<!-- /factory:latest -->

The [factory](https://agarwal-labs.com/factory) checks completed results against the original
runs before [updating this section](docs/scaling-campaign.md#publishing-the-readme). [Evidence](results/campaign/) ·
[Feedback](https://github.com/sidagarwal-labs/portfolio/issues/177)

## Quick start

From the repository root in PowerShell, run a small CPU training check (not a benchmark):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m loopbudget train --loops 3 --budget 600 --device cpu --output runs\example
```

[Model](loopbudget/model.py) · [Experiment scripts](scripts/) · [CUDA, data and dashboard guide](docs/running.md) · [MIT license](LICENSE)

<details>
<summary>Experiment index and screening tools</summary>

[Protocols](docs/) · [Review of experiments 0–11](docs/research-summary.md) · [Related work](docs/related-work.md)

## Status

| Experiment | Question | Status |
| --- | --- | --- |
| [0. Pilot](docs/experiment-0.md) | Two-digit addition | Complete |
| [1. Matched compute](docs/experiment-1.md) | Loops or updates? | Budget dependent |
| [2. Unseen cascades](docs/experiment-2.md) | Do loops transfer? | No clear benefit |
| [3. Written carries](docs/experiment-3.md) | Explicit or latent steps? | Written carries led |
| [4. Learning onset](docs/experiment-4.md) | When does learning start? | Rate dependent |
| [5. Tuned onset](docs/experiment-5.md) | Does tuning remove the delay? | No |
| [6. More compute](docs/experiment-6.md) | More than 48k block-steps? | Two passes led |
| [7. Fresh seeds](docs/experiment-7.md) | Does the 48k lead hold? | Not confirmed |
| [8. Confirmation](docs/experiment-8.md) | Does the 96k lead hold? | Confirmed |
| [9. Controlled scaling](results/experiment-9/analysis.md) | Width and data diversity | Neither prediction supported |
| [10. Equal updates](results/experiment-10/analysis.md) | Does width help? | Width 128 beat 256 |
| [11. IsoFLOP curves](results/experiment-11/analysis.md) | Optimal loop count | Increasing fitted optimum |
| [12. Broader scaling](results/experiment-12/analysis.md) | Does the trend extend? | Eight passes led at 768k |
| [13. Batch size](results/experiment-13/analysis.md) | Faster at equal draws? | Retained 64 |
| [Rounds 1–5](results/campaign/analysis.md) | Width, depth and updates | Complete |
| [Rounds 6–38](results/campaign/factory.md) | Shared or untied depth? | Mixed |
| [Rounds 39–72](results/campaign/scale.md) | Placement, coverage and compute to 95% | Closed after two time projections |
| [Coverage and transfer](docs/coverage-transfer.md) | Do harder examples change the payoff from loops? | Inconclusive; closed at Round 80 |
| [Loop law](docs/loop-law.md) | How does the optimal loop count scale with compute, length and width? | Registered after Round 80 |
| [Update gate (H25)](docs/update-gate.md) | Do optimizer updates decide when loops can learn? | Forecasts frozen; scored from Round 99 |
| [14. Stacked training](docs/protocol-14.md) | Faster training with the same loop-law answers? | Next, between loop-law rounds |
| [Synthesis](results/scaling/analysis.md) | Cross-experiment patterns | Descriptive |

### Fast feedback, not confirmation

[Screening commands](docs/running.md#screening) use validation data. A slow start is
not a rejection: the [10% screen](results/campaign/review-2026-12-16.md#one-time-forecast-follow-up-failed) missed the
eight-loop winner at the largest budget.

</details>
