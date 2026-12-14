# Experiment 11: post hoc robustness checks

**Exploratory.** These checks were chosen after the registered analysis ([analysis.md](analysis.md)) had been read. They use the same test results and the same optimum rule (quadratic in log2 loops, grid edge otherwise), and only ask whether the registered exponent depends on one rate, one budget or the edge values.

## Optimal loop count at each fixed learning rate

No rate selection: each cell is the mean over both seeds of log test hard loss at one grid rate.

| Rate | 24,000 | 48,000 | 96,000 | 192,000 | 384,000 | Exponent |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.001 | 1.00 (edge) | 1.00 (edge) | 1.90 | 2.29 | 8.00 (edge) | +0.720 |
| 0.003 | 1.00 (edge) | 1.00 (edge) | 1.50 | 2.88 | 2.96 | +0.466 |
| 0.006 | 1.00 (edge) | 1.00 (edge) | 1.46 | 1.99 | 2.92 | +0.409 |

## Exponent under alternative fits

| Fit | Exponent |
| --- | ---: |
| Registered: all five budgets, selected rates | +0.483 |
| Budgets with an interior optimum only (96,000-384,000) | +0.610 |
| Without the 24,000 budget | +0.605 |
| Without the 48,000 budget | +0.449 |
| Without the 96,000 budget | +0.483 |
| Without the 192,000 budget | +0.481 |
| Without the 384,000 budget | +0.426 |

## How much of the growth comes from interpolation

The registered optimum is the vertex of a quadratic through all four loop counts. Below, the best measured loop count (no fit) and the vertex of a parabola through only the best measured count and its two neighbours, at the selected rates.

| Series | Optimum | 24,000 | 48,000 | 96,000 | 192,000 | 384,000 | Exponent |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both seeds | best measured | 1.00 | 1.00 | 2.00 | 2.00 | 2.00 | +0.300 |
| Both seeds | local parabola | 1.00 | 1.00 | 1.55 | 2.04 | 2.71 | +0.390 |
| Seed 501 | best measured | 1.00 | 1.00 | 1.00 | 2.00 | 8.00 | +0.700 |
| Seed 501 | local parabola | 1.00 | 1.00 | 1.00 | 1.69 | 8.00 | +0.676 |
| Seed 502 | best measured | 1.00 | 1.00 | 2.00 | 2.00 | 4.00 | +0.500 |
| Seed 502 | local parabola | 1.00 | 1.00 | 2.02 | 2.21 | 3.36 | +0.464 |

## How the optimum splits compute

Block-steps = 2 x loops x updates, so the two exponents below sum to one.

| Block-steps | L* | Updates at L* |
| ---: | ---: | ---: |
| 24,000 | 1.00 | 12,000 |
| 48,000 | 1.00 | 24,000 |
| 96,000 | 1.50 | 32,004 |
| 192,000 | 2.34 | 41,090 |
| 384,000 | 3.49 | 54,969 |

L* ~ compute^0.483; updates at L* ~ compute^0.517.

## Equal optimizer updates, different loop counts

Cells on the same lattice column: same updates and batch, so the same number of training examples; more loops cost proportionally more compute. Each cell uses its own selected rate. Geometric-mean hard loss / mean hard accuracy (%).

| Updates | 1 loop | 2 loops | 4 loops | 8 loops |
| ---: | --- | --- | --- | --- |
| 3,000 |  |  | 1.496 / 0.1 | 1.585 / 0.0 |
| 6,000 |  | 0.682 / 16.4 | 0.692 / 14.2 | 1.430 / 0.0 |
| 12,000 | 0.169 / 47.1 | 0.418 / 27.0 | 0.266 / 48.1 | 0.226 / 55.1 |
| 24,000 | 0.132 / 57.1 | 0.106 / 58.3 | 0.052 / 74.8 | 0.023 / 86.5 |
| 48,000 | 0.121 / 67.1 | 0.004 / 97.6 | 0.010 / 87.7 |  |
| 96,000 | 0.072 / 70.6 | 0.008 / 97.3 |  |  |
