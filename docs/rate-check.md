# Rate check: are the 48,000 and 96,000 loop wins tuning effects?

Exploratory, not pre-registered as an experiment. The rule below was written in the
[log](log.md) before the grid runs started. Results: [`results/rate-check/analysis.md`](../results/rate-check/analysis.md).

## Why

Experiment 1 chose each arm's rate on seed 0 at 24,000 block-steps and used it at every
budget: 3e-3 for 2x1, 1e-3 for 2x3. At 48,000, 2x3 beat 2x1 on test cascades 2-3 by +11.2
points (4/5 seeds). If 3e-3 was simply too high for 2x1 at 48,000, that win is a tuning effect.

## Rule (stated before the grid runs)

- Fill Experiment 1's grid (3e-4, 1e-3, 3e-3) at 48,000 for 2x1 and 2x3, seeds 1-5.
- Each arm takes the rate with the highest mean final validation macro accuracy over seeds 1-5
  (Experiment 1's metric; ties go to the lower rate).
- Readout: 2x3 minus 2x1 on test cascades 2-3, paired by seed. Experiment 1's rule: mean >= 5
  points and > 0 in at least 4 of 5 seeds.

## Result at 48,000

| Arm | Rate | Validation macro | Test cascade 0 | Test cascades 2-3 |
| --- | ---: | ---: | ---: | ---: |
| 2x1 | 3e-4 | 80.3 | 100.0 | 78.5 |
| 2x1 | **1e-3** | 86.2 | 100.0 | 83.5 |
| 2x1 | 3e-3 (Experiment 1) | 76.8 | 100.0 | 75.4 |
| 2x3 | 3e-4 | 59.4 | 79.2 | 53.6 |
| 2x3 | **1e-3** (Experiment 1) | 89.5 | 100.0 | 86.6 |
| 2x3 | 3e-3 | 86.8 | 100.0 | 82.7 |

Bold: selected. Mean over seeds 1-5, %.

- **At the selected rates (1e-3 for both), 2x3 leads by +3.1 points, 95% interval [-11.6, +17.8],
  3/5 seeds > 0.** Per seed: +18.0, +5.5, -11.4, -6.0, +9.5. The rule is not met.
- At Experiment 1's rates the lead was +11.2 [-3.9, +26.3], 4/5 seeds. Moving 2x1 from 3e-3
  to 1e-3 accounts for 8.1 of the 11.2 points.
- Validation and test rank the rates the same way for both arms.
- 2x3 is more sensitive to the rate: its cascade 2-3 accuracy spans 53.6-86.6 across the grid,
  against 75.4-83.5 for 2x1. At 3e-4, 2x3 seed 1 never learned (0.2% on cascade 0).

## Result at 96,000

The same rule, stated in the [log](log.md) before these runs: the rest of the grid (2x1 at
3e-4, 2x3 at 3e-4 and 3e-3, seeds 1-5) was trained at 96,000 and test-scored.

| Arm | Rate | Validation macro | Test cascade 0 | Test cascades 2-3 |
| --- | ---: | ---: | ---: | ---: |
| 2x1 | 3e-4 | 87.5 | 100.0 | 85.6 |
| 2x1 | 1e-3 | 88.5 | 100.0 | 86.8 |
| 2x1 | **3e-3** (Experiment 1) | 92.5 | 100.0 | 88.6 |
| 2x3 | 3e-4 | 84.5 | 99.8 | 85.3 |
| 2x3 | **1e-3** (Experiment 1) | 95.9 | 100.0 | 94.9 |
| 2x3 | 3e-3 | 95.0 | 100.0 | 94.7 |

- **Both arms keep Experiment 1's rates, so the tuned gap is [Experiment 6](experiment-6.md)'s
  H8 gap: +6.3 points, 95% interval [-0.7, +13.4], 4/5 seeds > 0.** Per seed: +0.0, +1.4,
  +12.9, +6.4, +11.0. The rule is met, but the interval includes 0.
- 2x3 at 1e-3 or 3e-3 (94.7-94.9 on test cascades 2-3) is above every 2x1 rate (85.6-88.6).
- 2x1's selected rate is the top of the grid; a higher rate was not run.

## Reading

Experiment 1's verdict stands under its protocol, but its 48,000 loop win does not survive
tuning both arms. With each arm at its best grid rate, 3 loops and 1 loop are within noise on
cascades 2-3. [Experiment 7](experiment-7.md) retested this on fresh seeds with a finer grid
and found the same: -0.2 points, 95% interval [-21.4, +20.9], 2/5 seeds.

At 96,000 the loop lead survives the same tuning: both arms keep Experiment 1's rates and 2x3
leads by +6.3 points (4/5 seeds), though the interval includes 0. So once both arms are tuned,
3 loops do not beat 1 at 48,000 but lead modestly at 96,000. The 96,000 result is selected and
scored on the same seeds; a test on fresh seeds would decide it.

## Limitations

- Rates are selected and scored on the same seeds, which favours the selected cells.
- Three rates, a factor of 3 apart; only 2x1 and 2x3. At 96,000, 2x1's selected rate is the
  top of the grid.
