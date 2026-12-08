# Experiment 5: tuning the rate per loop count does not remove the onset delay

Protocol: [protocol-5.md](protocol-5.md). Results: [analysis](../results/experiment-5/analysis.md),
[figure](../results/experiment-5/onset.png).

**Status:** done (rates 2.5e-4 to 3e-3, seeds 1-5).

## Setup

As in [Experiment 4](experiment-4.md): 2 blocks × 1-6 loops, at most 6,000 optimizer steps at a
constant rate after warmup, validated every 100 steps. Onset is the first checkpoint with
cascade-0 accuracy >= 90%. Each arm uses the rate with the lowest median onset over seeds 1-5.
3 loops selected the lowest grid rate (5e-4), so the grid-edge rule added 2.5e-4 for that arm.
That rate was slower (median 4,400 steps, 4/5 seeds), and 5e-4 stayed selected.

## Result

**H7 supported.** b = +0.14, 95% interval [-0.19, +0.47], 5 seeds, no censored runs at the
selected rates. With each loop count at its best rate, more loops still did not cut the steps
needed to start learning.

| Arm | Selected rate | Median onset (steps) | Median onset (block-steps) | Onset per seed |
| --- | ---: | ---: | ---: | --- |
| 2x1 | 1e-3 | 2,300 | 4,600 | 1,600, 2,700, 2,300, 2,300, 5,000 |
| 2x2 | 1e-3 | 2,100 | 8,400 | 2,500, 1,600, 1,600, 2,300, 2,100 |
| 2x3 | 5e-4 | 2,500 | 15,000 | 3,800, 2,300, 2,400, 3,100, 2,500 |
| 2x4 | 1e-3 | 2,400 | 19,200 | 2,700, 1,800, 2,400, 2,400, 2,500 |
| 2x6 | 2e-3 | 3,000 | 36,000 | 2,700, 2,800, 3,800, 5,100, 3,000 |

- Per-seed slopes: +0.31, +0.01, +0.28, +0.36, -0.26.
- The compute needed to start learning grew 7.8x from 1 to 6 loops (4,600 to 36,000 block-steps).
  Fixed steps (b = 0) would give 6x.
- 3e-3 was the slowest of the four main rates for every loop count.

Median onset (steps) by rate, with seeds reaching onset:

| Loops | 2.5e-4 | 5e-4 | 1e-3 | 2e-3 | 3e-3 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | | 3,100 (5/5) | **2,300 (5/5)** | 2,800 (5/5) | 5,900 (3/5) |
| 2 | | 2,300 (5/5) | **2,100 (5/5)** | 3,200 (5/5) | 4,000 (3/5) |
| 3 | 4,400 (4/5) | **2,500 (5/5)** | 2,800 (5/5) | 3,100 (5/5) | 3,500 (4/5) |
| 4 | | 3,500 (5/5) | **2,400 (5/5)** | 3,800 (5/5) | 4,900 (4/5) |
| 6 | | 3,400 (5/5) | 3,600 (5/5) | **3,000 (5/5)** | never (2/5) |

![Onset by rate, and block-steps to onset at each arm's best rate](../results/experiment-5/onset.png)

## Secondary and exploratory

- Selected rates (1e-3, 1e-3, 5e-4, 1e-3, 2e-3) show no consistent trend with loops. The fitted
  slope of log(rate) on log(loops) is +0.26; the grid is coarse, so this is descriptive only.
- Oracle slope (fastest rate for each run separately): b = +0.05, 95% interval [-0.25, +0.35].
  It is lower than H7, as the protocol expected from selection bias, and still above -0.3.

## Interpretation

The onset delay at matched compute is not caused by a rate shared across loop counts. Within
this grid, the compute needed to start learning grows roughly in proportion to the loop count
(1.8x, 3.3x, 4.2x and 7.8x for 2, 3, 4 and 6 loops), so a looped model needs a larger budget
before it can compete
([Experiment 1](experiment-1.md)).

## Limitations

- Not independent of Experiment 4: 3 of 5 arms selected 1e-3, so their onsets are the
  Experiment 4 runs.
- The best and second-best rates differ by 200-1,100 steps of median onset, while onsets across
  seeds at a selected rate span 900-3,400 steps. The rate is chosen on the seeds it is scored on.
- Constant schedule only. Experiment 1 uses cosine decay and picked its rates by final accuracy
  on one seed, so these onset-best rates do not carry over to it directly.
- One task, one width, tiny models.
