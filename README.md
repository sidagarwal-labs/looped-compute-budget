# Looped Compute Budget

**Goal: discover and test a scaling rule for looped Transformers.** Can the length of a
carry chain predict when reusing layers beats taking more optimizer steps at fixed compute?

I train small causal Transformers from scratch on one RTX 2070. Addition lets me compare
**explicit steps** (writing carries as tokens) with **latent steps** (reusing layers).
Hard cases allow carries to travel across several columns. Accuracy requires the entire answer to match.

[Latest factory report](results/campaign/scale.md) · [Research log](docs/log.md) · [Run a model](#quick-start)

**When accuracy saturates:** [compute to 95%](docs/scaling-campaign.md#h20-compute-to-95)
compares 1, 2, 3 and 5 passes on 8-, 12- and 16-digit sums at the same training mix.
It separates possible carry chains from those a carry actually traverses.

## Does the best loop count grow with compute?

On eight-digit addition, **one pass minimized hard-case loss at the two smallest budgets**.
At 192,000 block-steps (layers applied per update × updates), two passes reached **97.6%**
hard-case accuracy versus **70.6%** for one, despite getting half as many optimizer updates.

Across a 16× increase in training compute, the [registered fit](results/experiment-11/analysis.md)
gave **L\* ∝ compute<sup>0.483</sup>**, where L\* is the loss-minimizing number of passes. The fitted
optimum rose from 1 to 3.49. The best **measured** counts were **1, 1, 2, 2, 2**.
Without interpolation the exponent drops to 0.30. With one model size (400,141 parameters) and two seeds, this is a
[candidate relationship](results/experiment-11/robustness.md), not a universal scaling law.

![Hard loss and accuracy by loop count, and fitted optimal passes at five compute budgets](results/experiment-11/isoflop.png)

## What else held up?

- **The budget matters.** On hard four-digit sums, [one pass won at 24,000 block-steps](docs/experiment-7.md).
  At [96,000](docs/experiment-8.md), three passes beat one in all five fresh seed pairs:
  **95.4% vs. 82.1%** (+13.3 points; paired 95% interval +4.2 to +22.4).
- **The answer format matters.** [Writing carries or reversing the sum](docs/experiment-3.md)
  reached **100%** at 48,000 block-steps on four digits, even on carry patterns withheld from training.
- **Depth helped more consistently than weight sharing.** In [comparisons that passed the learning check](results/campaign/factory.md),
  the recurrent model beat a wider, shallower model on hard accuracy in **24/25** eight-digit
  and **15/15** twelve-digit seed pairs. Against eight independent layers at the same depth,
  it won only **18/35** and **8/20**.
- **More loops can hurt.** In a [separate 768,000 block-step sweep](results/experiment-12/analysis.md),
  eight passes led at **95.25%** hard accuracy; sixteen scored **40.67%**.

## Where should the loop go?

[Rounds 39–40](results/campaign/scale.md) used the same five seeds, eight-digit examples,
796,685 parameters and 24,000 updates. Each letter is one stored block; each row applies eight.

| Repeated region | Block order | Hard loss (nats/token) ↓ | Hard accuracy |
| --- | --- | ---: | ---: |
| Late | `ABCDCDCD` | 0.0307 | 92.1% |
| Middle | `ABCBCBCD` | 0.1016 | 83.2% |
| Whole stack | `ABCDABCD` | 0.1341 | 74.7% |
| Early | `ABABABCD` | 0.1352 | 66.7% |

**No reliable winner.** Late reuse had the lowest mean loss, but beat middle in only three
of five pairs. Neither late vs. middle nor whole vs. early met the
[decision rule](docs/scaling-campaign.md#decision-and-measurement). These are arithmetic results, not evidence about language models in general.

## Latest factory comparison

<!-- factory:latest -->
[Round 52](results/campaign/round-52/complete.json) · Compute to 95%: three vs. five middle passes on 16 digits: **inconclusive**.
[C95](results/campaign/scale.md): 3/5 eligible pairs, 1/5 favor more passes, 1/5 favor fewer.
Hard loss (reference vs. candidate): 0.0058 vs. 0.0128 nats/token.

[Next question](results/campaign/scale.md#next-decision): Compute to 95%: one vs. two middle passes on 16 digits.

[Long-carry prediction](docs/scaling-campaign.md#h19-long-carry-prediction): 12 digits untested; 16 digits untested.

[C95, three vs. five passes](docs/scaling-campaign.md#h20-compute-to-95): [8 digits](results/campaign/round-48/complete.json) inconclusive; [12 digits](results/campaign/round-50/complete.json) inconclusive; [16 digits](results/campaign/round-52/complete.json) inconclusive.
<!-- /factory:latest -->

The [factory](https://agarwal-labs.com/factory) checks completed results against the original
runs before [updating this section](docs/scaling-campaign.md#publishing-the-readme). [Study design](docs/scaling-campaign.md#placement-and-scale) ·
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
| [Placement and scale](results/campaign/scale.md) | Where to loop as scale changes? | See verified comparisons |
| [Synthesis](results/scaling/analysis.md) | Cross-experiment patterns | Descriptive |

### Fast feedback, not confirmation

[Screening commands](docs/running.md#screening) use validation data. A slow start is
not a rejection: the [10% screen](results/campaign/review-2026-12-16.md#one-time-forecast-follow-up-failed) missed the
eight-loop winner at the largest budget.

</details>
