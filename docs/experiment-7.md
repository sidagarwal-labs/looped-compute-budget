# Experiment 7: with tuned rates on fresh seeds, the 48,000 loop win is gone

Protocol: [protocol-7.md](protocol-7.md). Results: [analysis](../results/experiment-7/analysis.md).

**Status:** done (rates selected on seeds 1-5, decided on fresh seeds 6-10, test split scored once).

## Setup

2x1 against 2x3 (400,141 parameters each) at 24,000 and 48,000 block-steps. Each arm's rate
was selected separately at each budget on a five-rate grid (3e-4, 5e-4, 1e-3, 2e-3, 3e-3) by
final validation macro accuracy over seeds 1-5. The selected rates were then trained on seeds
6-10 (new weights, new training data) and scored on the test split, 400 problems per cascade.
Everything else as in Experiment 1 (cosine schedule, batch 64, width 128).

## Rate selection

Every arm selected **1e-3** at both budgets. Selecting on validation cascades 2-3 instead of
macro picks the same rates, and no grid-edge extension was needed.

| Budget | Arm | 3e-4 | 5e-4 | 1e-3 | 2e-3 | 3e-3 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 2x1 | 72.3 | 79.2 | **82.4** | 76.7 | 77.8 |
| 24,000 | 2x3 | 22.6 | 35.5 | **74.7** | 22.1 | 60.7 |
| 48,000 | 2x1 | 80.3 | 83.7 | **86.2** | 79.8 | 76.8 |
| 48,000 | 2x3 | 59.4 | 79.7 | **89.5** | 83.6 | 86.8 |

Validation macro accuracy (%), mean of seeds 1-5. Experiment 1 had used 3e-3 for 2x1.

## Result

**H10 not supported.** At 48,000, 2x3 minus 2x1 on test cascades 2-3: **-0.2 points, 95%
interval [-21.4, +20.9], 2/5 seeds > 0**. Per seed: -5.8, -2.8, -24.1, +20.4, +11.0.

**H11: 1 loop better.** At 24,000: **-45.9 points, [-82.5, -9.2], 0/5 seeds > 0**. Per seed:
-57.1, -33.9, -62.0, -75.9, -0.5.

Test accuracy (%), seeds 6-10, rate 1e-3:

| Budget | Arm | Cascade 0 | 1 | 2 | 3 | 4 | 2-3 | Seeds that learned |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 2x1 | 100.0 | 98.8 | 88.2 | 62.4 | 46.9 | 75.3 | 5/5 |
| 24,000 | 2x3 | 40.4 | 37.9 | 30.5 | 28.4 | 34.7 | 29.4 | 2/5 |
| 48,000 | 2x1 | 100.0 | 99.9 | 96.5 | 67.2 | 46.9 | 81.8 | 5/5 |
| 48,000 | 2x3 | 100.0 | 98.7 | 89.2 | 74.0 | 65.3 | 81.6 | 5/5 |

"Learned" means final validation cascade-0 accuracy >= 90%.

- At 48,000 the arms tie on the primary metric but differ by cascade: 2x3 is 7.3 points lower
  on cascade 2 and 6.8 and 18.4 points higher on cascades 3 and 4 (descriptive). On cascades
  2-4 the gap is +6.0, [-23.5, +35.5], 3/5 seeds: not supported.
- At Experiment 1's rates and seeds 1-5 the 48,000 gap was +11.2, [-3.9, +26.3], 4/5
  (supported). With tuned rates on fresh seeds it is -0.2.
- At 24,000, 2x3 learned in 2 of 5 fresh seeds (it learned in all of seeds 1-5). The 24,000
  verdict is mostly about whether 2x3 learned at all.
- Recomputed from the raw `eval-test.json` and `metrics.json` files with a separate script;
  all selections, gaps, intervals and verdicts match.

## Learning onset by seed (exploratory, post hoc)

Initial weights depend only on the seed (both arms have the same parameters), and so does the
stream of training batches. So seed s starts 2x1 and 2x3 from the same weights and data. Step
of the first validation with cascade-0 accuracy >= 90% (validation every tenth of the run):

| Seed | 2x1 24,000 | 2x1 48,000 | 2x3 24,000 | 2x3 48,000 |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 4,800 | 4,800 | never | 4,000 |
| 7 | 4,800 | 4,800 | 3,600 | 3,200 |
| 8 | 6,000 | 7,200 | never | 5,600 |
| 9 | 3,600 | 4,800 | never | 4,000 |
| 10 | 1,200 | 2,400 | 2,000 | 1,600 |

- At 24,000, 2x3 gets 4,000 optimizer steps. The three seeds that never learned there (6, 8,
  9) are the three whose 2x3 onset at 48,000 came at 4,000 steps or later; seeds 7 and 10
  came earlier and learned at 24,000. This is the [Experiment 4](experiment-4.md) onset
  account: a 2xL model with C block-steps gets C / (2L) steps and cannot learn before about T
  steps, whatever L is.
- Median onset was later for seeds 6-10 than for seeds 1-5 in every arm (2x1: 4,800 against
  2,400 steps at both budgets; 2x3 at 48,000: 4,000 against 3,200; 2x3 at 24,000: seeds 1-5
  all by 2,400). Because seeds are shared across arms, this is one seed draw, not four
  independent ones.

## Interpretation

The protocol's reading for "H10 not supported" applies: Experiment 1's 48,000 loop win was
mostly rate tuning. With each arm at its own best rate, 3 loops and 1 loop tie on cascades 2-3
at 48,000, and at 24,000 1 loop is much better because 3 loops often have not started
learning. Experiment 1's own verdict stands under its protocol; it does not hold up once both
arms are tuned.

## Limitations

- Five seeds per arm and wide intervals: the 48,000 data do not exclude a gap of about 20
  points either way.
- One task, one width, one schedule. Grid points are 1.5 to 3 times apart.
- The onset section was examined after the result was known.
- Experiment 7 ran its runs one at a time while sharing the GPU with other experiments; this
  changes wall time only (see the [log](log.md), "Parallel training jobs").

## Deviations

None.
