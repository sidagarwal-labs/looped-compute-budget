# Experiment 6: at 96,000 block-steps, loops still lead, but 2 loops beat 3

Protocol: [protocol-6.md](protocol-6.md). Results: [analysis](../results/experiment-6/analysis.md),
[test table](../results/experiment-6/test.md), [figure](../results/experiment-6/frontier.png).

**Status:** done (96,000 block-steps, seeds 1-5, test split scored once).

## Setup

Experiment 1's arms and learning rates at twice its largest budget. Everything else as in
Experiment 1 (cosine schedule, batch 64, 400 test problems per cascade).

| Arm | Parameters | Optimizer steps | Rate |
| --- | ---: | ---: | ---: |
| 2x1 | 400,141 | 48,000 | 3e-3 |
| 2x2 | 400,141 | 24,000 | 3e-3 |
| 2x3 | 400,141 | 16,000 | 1e-3 |
| 2x4 | 400,141 | 12,000 | 3e-3 |
| 2x6 | 400,141 | 8,000 | 1e-3 |
| 6x1 | 1,193,229 | 16,000 | 1e-3 |

## Result

**H8 supported, narrowly.** 2x3 minus 2x1 on test cascades 2-3: +6.3 points, 95% interval
[-0.7, +13.4], 4/5 seeds > 0. Per seed: +0.0, +1.4, +12.9, +6.4, +11.0. The rule (mean >= 5
points and > 0 in at least 4 of 5 seeds) is met, but the interval includes 0 and seed 1 is a tie.

**H9 not supported.** The best 2-block loop count at 96,000 is 2, not 3 or more.

Mean test accuracy on cascades 2-3 (%), 12,000-48,000 from Experiment 1:

| Budget | 2x1 | 2x2 | 2x3 | 2x4 | 2x6 | 6x1 | Best 2-block loops |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12,000 | 30.1 | 8.5 | 9.4 | 1.1 | 1.2 | 20.7 | 1 |
| 24,000 | 70.7 | 57.1 | 62.2 | 21.7 | 0.4 | 77.0 | 1 |
| 48,000 | 75.4 | 82.0 | 86.6 | 53.2 | 36.1 | 87.5 | 3 |
| 96,000 | 88.6 | 97.6 | 94.9 | 94.8 | 85.7 | 97.2 | 2 |

- Every arm learned in every seed (final validation cascade 0 >= 90%), as the Experiment 4
  onsets predicted. All arms scored at least 99.9% on test cascade 0.
- 2x3's lead over 2x1 was +11.2 at 48,000 and +6.3 at 96,000 (descriptive; separate runs).
- On cascades 2-4 the gap is +6.5, [-0.2, +13.2], 4/5 seeds. Experiment 1's rules at 96,000:
  H1 supported, H2 supported, H0 rejected.
- Exploratory: 6x1 (3x the parameters, same block applications as 2x3) minus 2x3 was +0.5,
  +4.1 and +2.1 points on cascades 2, 3 and 4, positive in at most 3/5 seeds.

## Rate check at 96,000 (exploratory)

At 48,000, the 2x1 rate that maximized validation (1e-3) removed most of the loop win
([rate check](rate-check.md)). At 96,000 it does not. With Experiment 1's three-rate grid
filled for both arms (seeds 1-5), validation keeps both arms' Experiment 1 rates: 2x1 at 3e-3
(macro 92.5, against 88.5 at 1e-3 and 87.5 at 3e-4) and 2x3 at 1e-3 (95.9, against 95.0 at
3e-3 and 84.5 at 3e-4). So the H8 comparison above is also the rate-checked one. 2x1's
selected rate is the top of the grid.

## Interpretation

Neither reading in the protocol fits cleanly. Steps did not fully substitute for loops: with
twice the compute, 2x1 still trailed 2, 3 and 4 loops on cascades 2-3. But the best loop
count fell from 3 to 2, and 2 to 4 loops ended within 3 points of each other, so more compute
did not favour deeper looping. Read with Experiment 1 and the rate check, the evidence that a
few loops help long carry chains is strongest at the largest budget, and 6 loops never caught
up with 1 loop at any budget.

## Limitations

- Rates were chosen at 24,000 on seed 0 and not re-tuned. 2x2 and 2x4 use 3e-3 and 2x3 uses
  1e-3, so the loop-count ranking is confounded with the rate.
- The 96,000 rate check covers three rates for 2x1 and 2x3 only, selected and scored on the
  same seeds, and 2x1's best rate is the top of the grid. [Experiment 7](experiment-7.md)
  tuned rates on fresh seeds at 24,000 and 48,000 only.
- The H8 interval includes 0, so the 96,000 gap is weaker evidence than the rule alone suggests.
- One task, one width, tiny models.
