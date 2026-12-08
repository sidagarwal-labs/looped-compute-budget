# Experiment 4: loops do not speed up learning per step

Protocol: [protocol-4.md](protocol-4.md). Results: [analysis](../results/experiment-4/analysis.md),
[figure](../results/experiment-4/onset.png), [test table](../results/experiment-4/test.md).

**Status:** done (rates 1e-3 and 3e-3, seeds 1-5). The exploratory Experiment 1 check in the
analysis uses the finished Experiment 1 runs.

## Setup

Every arm trains for 6,000 optimizer steps at a constant rate after a 300-step warmup, and is
validated every 100 steps. Onset is the first checkpoint with cascade-0 accuracy >= 90%.
Per seed, b is the slope of log(onset steps) on log(loops) for 2 blocks × 1-6 loops.

## Result

**H6 supported.** b = +0.14, 95% interval [-0.19, +0.47], 5 seeds, no censored runs.
More loops did not cut the steps needed to start learning. The interval excludes -0.3 and
the compute-invariant value -1.

| Arm | Median onset (steps) | Median onset (block-steps) | Onset per seed |
| --- | ---: | ---: | --- |
| 2x1 | 2,300 | 4,600 | 1,600, 2,700, 2,300, 2,300, 5,000 |
| 2x2 | 2,100 | 8,400 | 2,500, 1,600, 1,600, 2,300, 2,100 |
| 2x3 | 2,800 | 16,800 | 4,500, 1,800, 3,100, 2,600, 2,800 |
| 2x4 | 2,400 | 19,200 | 2,700, 1,800, 2,400, 2,400, 2,500 |
| 2x6 | 3,600 | 43,200 | 3,600, 1,800, 4,500, 2,900, 5,000 |
| 6x1 (untied) | 1,800 | 10,800 | 1,800, 1,400, 1,900, 1,500, 1,800 |

- The compute needed to start learning grew about 9x from 1 to 6 loops (4,600 to 43,200 block-steps).
- Per-seed slopes: +0.44, -0.20, +0.37, +0.11, -0.04. Seed noise is large; 2x1 seed 5 took 5,000 steps.
- Untied depth behaves differently: 6x1 reached onset before 2x3 in all 5 seeds (same block applications, 3x the parameters).

![Onset steps against loops, and mean cascade-0 validation accuracy](../results/experiment-4/onset.png)

## What loops buy when compute is free (secondary)

At equal steps, looped arms use L times the compute. Test accuracy, mean over cascades 2-4,
gap against 2x1, paired by seed (rule: mean >= 5 points and > 0 in at least 4 of 5 seeds):

| Comparison | Gap (points) | Seeds > 0 | Verdict |
| --- | ---: | ---: | --- |
| 2x2 - 2x1 | +5.3 | 4/5 | supported |
| 2x3 - 2x1 | +13.8 | 5/5 | supported |
| 2x4 - 2x1 | +9.4 | 4/5 | supported |
| 2x6 - 2x1 | +8.8 | 3/5 | not supported |
| 6x1 - 2x3 | -12.9 | 0/5 | baseline better |

Untied 6x1 learns earliest but is worse than 2x3 on long cascades (cascade 3: 50.8% against
63.1%).

## Rate 3e-3 (secondary)

A constant 3e-3 slowed onset for every arm, and 13 of 30 runs never reached it:

| Arm | Seeds reaching | Median onset (steps) | Onset per seed |
| --- | ---: | ---: | --- |
| 2x1 | 3/5 | 5,900 | 5,900, never, 2,600, 2,300, never |
| 2x2 | 3/5 | 4,000 | never, 2,800, 4,000, 3,300, never |
| 2x3 | 4/5 | 3,500 | 3,300, 3,000, 5,100, 3,500, never |
| 2x4 | 4/5 | 4,900 | 3,700, 3,900, 4,900, 5,700, never |
| 2x6 | 2/5 | never | 3,600, never, never, 3,800, never |
| 6x1 (untied) | 1/5 | never | 3,400, never, never, never, never |

- Slope b = +0.10, 95% interval [-0.30, +0.49]: inconclusive. Two 2x1 runs never reached
  onset, which rules out "supported" under the protocol.
- Untied depth is the most sensitive to the rate. 6x1 reached onset in 1 of 5 seeds, against
  4 of 5 for 2x3.
- At equal steps, 2x4 and 2x6 beat 2x1 on cascades 2-4 (+15.8 points, 5/5 seeds; +19.1, 4/5).
  2x2 and 2x3 did not pass the rule. All accuracies are low at this rate: 2x1 averages
  72.8% on cascade 0.

## Interpretation

In this setting, loops buy accuracy per step, not speed of learning. A 2xL model with a budget
of C block-steps gets C / (2L) steps, so if onset needs about T steps regardless of L, it
cannot start learning until C >= 2 L T. That predicts one loop wins at small budgets and
loops can only win once the budget covers their delayed onset. [Experiment 1](experiment-1.md)
fits this pattern: 1 loop was best at 12,000 and 24,000 block-steps and 3 loops at 48,000. The onset
steps above predicted which Experiment 1 arms had learned in 16 of 18 cases. That check was
exploratory, so the link is consistent but not confirmed.

## Limitations

- Two rates, a constant schedule (Experiment 1 uses cosine), 100-step resolution.
  Every arm shares the rate; [Experiment 5](experiment-5.md) gave each arm its best rate and
  found the same slope.
- Exploratory: the first checkpoint at >= 5% cascade-0 accuracy also comes no earlier with
  more loops (median 1,300, 1,500, 2,200, 2,100, 3,400 steps for 1, 2, 3, 4, 6 loops).
- Cascade 4 has a single answer (`09999~`), so collapsed models can score there.
- One task, one width, tiny models.
