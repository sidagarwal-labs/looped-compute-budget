# Experiment 2: loops did not help on unseen carry cascades

Protocol: [protocol-2.md](protocol-2.md). Results: [analysis](../results/experiment-2/analysis.md),
[test table](../results/experiment-2/test.md), [exploratory](../results/experiment-2/exploratory.md),
[Experiment 1 exploratory](../results/experiment-1/exploratory.md).

**Status:** done (48,000 block-steps, seeds 1-5, test split scored once).

## Setup

As [Experiment 1](experiment-1.md) at 48,000 block-steps, but training never shows a problem
with cascade >= 2. Arms 2x1, 2x3, 2x6 (shared blocks) and 6x1 (untied), each at its
Experiment 1 rate.

## Result

**H3 not supported.** D = -2.2 points, 95% interval [-25.7, +21.2], D > 0 in 3 of 5 seeds
(per seed: +9.3, +9.8, +8.8, -34.2, -4.8). 2x1 and 2x3 were both 100% on cascade 0 in every
seed, so the test is informative.

Mean test accuracy (%):

| Arm | Cascade 0 | 1 | 2 (unseen) | 3 (unseen) | 4 (unseen) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2x1 | 100.0 | 99.8 | 69.6 | 41.3 | 37.4 |
| 2x3 | 100.0 | 99.8 | 74.6 | 38.9 | 28.1 |
| 2x6 | 62.0 | 56.1 | 26.8 | 12.6 | 2.3 |
| 6x1 (untied) | 100.0 | 99.9 | 66.2 | 46.1 | 31.9 |

- **H2 analogue not supported:** the best loop count by cascade was 1, 3, 3, 1, 1.
- **H0 analogue rejected, at the threshold:** 2x3 beat 2x1 on cascade 2 by exactly 5.0
  points (4/5 seeds). On cascades 3 and 4 it was behind (-2.4 and -9.25).
- Seed noise is large. In seed 4, 2x1 scored 91% on cascade 2 and 2x3 scored 67%.
- 2x6 had not learned reliably (cascade 0 per seed: 1.8%, 99.8%, 74.5%, 34.0%, 100%).
- Untied 6x1 against 2x3: D = +0.9, 3/5 seeds.

## Cost of holding out long cascades (exploratory)

Experiment 1 accuracy minus Experiment 2 accuracy, same arm and seed, mean (points):

| Arm | Cascade 2 | 3 | 4 |
| --- | ---: | ---: | ---: |
| 2x1 | +21.4 | +18.5 | -2.8 |
| 2x3 | +21.9 | +37.7 | +47.9 |
| 2x6 | +19.9 | +12.9 | +20.3 |
| 6x1 | +29.9 | +32.8 | +45.5 |

Holding out long cascades cost 2x3 more than 2x1 on cascades 3-4. The 21-point loop
advantage on cascades 2-4 in Experiment 1 at this budget disappeared when those cascades
were removed from training.

## Test-time loops (exploratory)

Running a trained model with more loops than it was trained with did not help. Every 2-block
arm in Experiments 1 and 2 with mean cascade-0 accuracy above 5% scored best on cascade 0 at
exactly its training loop count, and worse with more loops. Example, 2x3 at 48,000
(cascade 0 / cascades 2-4, %):

| Test loops | 1 | 2 | 3 | 4 | 6 | 8 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Experiment 1 | 0.3 / 1.4 | 69.3 / 51.6 | **100.0 / 83.0** | 90.0 / 80.8 | 28.8 / 46.3 | 3.7 / 9.8 | 0.1 / 0.9 |
| Experiment 2 | 0.1 / 0.1 | 42.4 / 29.1 | **100.0 / 47.2** | 82.5 / 40.5 | 19.1 / 17.0 | 5.3 / 6.4 | 0.8 / 1.3 |

## Ripple (exploratory)

Splitting cascades 2-3 by ripple (how far a carry actually travels) shows no consistent
pattern. The 2x3 - 2x1 gap on cascade 3 with a 3-column ripple (94 problems) was -16.6 points
(2/5 seeds > 0) in Experiment 1 and +13.2 (4/5) in Experiment 2.

## Interpretation

At 48,000 block-steps, looping did not help the model extrapolate to carry chains it never saw.
Together with Experiment 1, the loop advantage here is in learning long chains from data, not
in generalizing beyond them. The models also learn a fixed loop count: they do not use extra
test-time loops to compute further.

## Limitations

- One budget, at which 2x6 had not reliably learned. A larger budget could change the result
  ([Experiment 6](protocol-6.md) tests 96,000 with all cascades in training).
- No input injection or training for variable depth, which looped models usually need to
  benefit from extra test-time loops.
- Cascade 4 has a single answer (`09999~`), never seen in training.
- One task, one width, tiny models.
