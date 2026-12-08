# Experiment 4: loops do not speed up learning per step

Protocol: [protocol-4.md](protocol-4.md). Results: [analysis](../results/experiment-4/analysis.md),
[figure](../results/experiment-4/onset.png), [test table](../results/experiment-4/test.md).

**Status:** primary stage done (rate 1e-3, seeds 1-5). The rate 3e-3 stage is running; this
page will be updated when it finishes.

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

## Interpretation

In this setting, loops buy accuracy per step, not speed of learning. A 2xL model with a budget
of C block-steps gets C / (2L) steps, so if onset needs about T steps regardless of L, it
cannot start learning until C >= 2 L T. That predicts one loop wins at small budgets and
loops can only win once the budget covers their delayed onset. Experiment 1 tests matched
compute directly; this prediction is untested.

## Limitations

- One rate so far, a constant schedule (Experiment 1 uses cosine), 100-step resolution.
  Every arm shares the rate; [Experiment 5](protocol-5.md) gives each arm its best rate.
- Exploratory: the first checkpoint at >= 5% cascade-0 accuracy also comes no earlier with
  more loops (median 1,300, 1,500, 2,200, 2,100, 3,400 steps for 1, 2, 3, 4, 6 loops).
- Cascade 4 has a single answer (`09999~`), so collapsed models can score there.
- One task, one width, tiny models.
