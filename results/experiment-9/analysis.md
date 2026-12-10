# Experiment 9: width, loops, compute and data diversity

Source commit: `f8dd103781853d614f8dd9da1b82d5c39c49d6eb`. Test seed: 20261210; 400 problems per cascade. Confirmation seeds: [201, 202, 203, 204, 205].

Primary accuracy is the unweighted mean over test cascades [2, 3, 4, 5, 6, 7]; the all-9s final bucket is excluded. These are arithmetic exact-match scores, not general LLM reasoning.

## Pre-registered comparisons

- H13: three loops minus one, wider model / high compute: +6.2 points, 95% interval [-39.0, +51.5], 2/5 seeds > 0. Verdict: **not supported**.
  - Per seed: seed 201: +36.9, seed 202: +45.8, seed 203: -0.7, seed 204: -5.8, seed 205: -44.8
  - **Learning-limited:** fewer than 4/5 seeds in at least one arm reached final validation cascade-0 >= 90%; do not call this a reasoning-specific advantage.
- H14: large pool minus small pool, wider model / three loops / high compute: +0.5 points, 95% interval [-6.8, +7.9], 4/5 seeds > 0. Verdict: **not supported**.
  - Per seed: seed 201: +1.8, seed 202: +7.7, seed 203: +0.2, seed 204: +1.7, seed 205: -8.8

## All cells (means over confirmation seeds)

| Cell | Parameters | Planned steps | Planned draws | LR | Primary accuracy (%) | 95% t-interval | Learned seeds | Rate at edge |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| w128-l1-C96000-p0 | 400,141 | 48,000 | 3,072,000 | 0.006 | 67.71 | [52.39, 83.02] | 5/5 | True |
| w128-l3-C96000-p0 | 400,141 | 16,043 | 1,026,752 | 0.001 | 49.17 | [38.27, 60.08] | 5/5 | False |
| w256-l1-C96000-p0 | 1,586,701 | 12,231 | 782,784 | 0.001 | 14.95 | [-0.97, 30.87] | 3/5 | False |
| w256-l3-C96000-p0 | 1,586,701 | 4,082 | 261,248 | 0.0003 | 6.42 | [-11.02, 23.85] | 1/5 | False |
| w128-l1-C192000-p0 | 400,141 | 96,000 | 6,144,000 | 0.006 | 55.51 | [36.46, 74.55] | 5/5 | True |
| w128-l3-C192000-p0 | 400,141 | 32,087 | 2,053,568 | 0.003 | 84.61 | [66.67, 102.55] | 5/5 | False |
| w256-l1-C192000-p0 | 1,586,701 | 24,463 | 1,565,632 | 0.001 | 31.68 | [-5.51, 68.88] | 3/5 | False |
| w256-l3-C192000-p0 | 1,586,701 | 8,165 | 522,560 | 0.0003 | 37.93 | [25.69, 50.18] | 5/5 | False |
| w256-l3-C192000-p32768 | 1,586,701 | 8,165 | 522,560 | 0.0003 | 33.90 | [25.14, 42.66] | 5/5 | False |
| w256-l3-C192000-p262144 | 1,586,701 | 8,165 | 522,560 | 0.0003 | 34.42 | [20.34, 48.51] | 5/5 | False |

## Descriptive loop gaps (not additional confirmatory tests)

- Width 128, reference budget 96,000: -18.53 points [-42.45, +5.38]; 1/5 positive seeds.
- Width 128, reference budget 192,000: +29.10 points [+1.23, +56.97]; 5/5 positive seeds.
- Width 256, reference budget 96,000: -8.53 points [-25.98, +8.92]; 1/5 positive seeds.
- Width 256, reference budget 192,000: +6.25 points [-38.97, +51.47]; 2/5 positive seeds.

## Interpretation limits

- FLOPs are estimated matmul training FLOPs, not measured hardware operations; larger models and more loops receive fewer optimizer updates and example draws.
- The pool comparison holds updates and compute fixed; it changes unique-pair availability and rare-example coverage, with nested pools within each seed.
- The online pool reference is reused from the main grid, not a replication.
- Intervals measure training-seed variability conditional on one test sample, are unadjusted for multiplicity, and are not the decision rule.
- Two widths, two budgets and two loop counts cannot establish a scaling law or an optimal depth. Negative and learning-limited results are retained.
- Diverged confirmations, scored zero: none.

![Scaling and data diversity](test.png)
