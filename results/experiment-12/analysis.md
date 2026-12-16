# Experiment 12: staged multidimensional scaling

Source: `9c86663950396dac6ff8cbd55e9b9d49123447ce`. Test seed 20261214; confirmation seeds [701, 702, 703, 704, 705]. 17/17 cells scored.

Rates are selected on separate training seeds using validation loss. Hard metrics average cascades 2 through digits-1; common accuracy uses cascades [2, 3, 4, 5, 6, 7]. Lengths are distinct tasks, not one scaling curve.

| Cell | Parameters | Digits | Blocks x loops | Updates | FLOPs | Hard loss | Hard accuracy % | Common accuracy % | Learned | Rate | Edge |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| baseline | 400,141 | 8 | 2 x 2 | 48,000 | 4.06e+14 | 0.0734 | 84.10 | 84.10 | 5/5 | 0.003 | False |
| width-256 | 1,586,701 | 8 | 2 x 2 | 48,000 | 1.59e+15 | 0.1672 | 57.50 | 57.50 | 5/5 | 0.00015 | True |
| width-512 | 6,319,117 | 8 | 2 x 2 | 48,000 | 6.32e+15 | 0.1485 | 60.15 | 60.15 | 5/5 | 0.00015 | True |
| blocks-4 | 796,685 | 8 | 4 x 2 | 48,000 | 8.11e+14 | 0.0761 | 83.29 | 83.29 | 5/5 | 0.006 | True |
| blocks-8 | 1,589,773 | 8 | 8 x 2 | 48,000 | 1.62e+15 | 0.0615 | 85.38 | 85.38 | 5/5 | 0.0003 | False |
| digits-12 | 400,141 | 12 | 2 x 2 | 48,000 | 5.95e+14 | 0.3809 | 41.81 | 56.93 | 4/5 | 0.006 | False |
| digits-16 | 400,141 | 16 | 2 x 2 | 48,000 | 7.9e+14 | 0.4900 | 21.59 | 34.02 | 3/5 | 0.003 | False |
| pool-262144 | 400,141 | 8 | 2 x 2 | 48,000 | 4.06e+14 | 0.1283 | 71.76 | 71.76 | 5/5 | 0.003 | False |
| pool-1048576 | 400,141 | 8 | 2 x 2 | 48,000 | 4.06e+14 | 0.1559 | 76.65 | 76.65 | 5/5 | 0.003 | False |
| budget-bridge | 400,141 | 8 | 2 x 2 | 96,000 | 8.12e+14 | 0.1074 | 80.03 | 80.03 | 5/5 | 0.003 | False |
| high-loops-1 | 400,141 | 8 | 2 x 1 | 384,000 | 1.63e+15 | 0.1510 | 56.02 | 56.02 | 5/5 | 0.0005 | True |
| high-loops-2 | 400,141 | 8 | 2 x 2 | 192,000 | 1.62e+15 | 0.0693 | 82.88 | 82.88 | 5/5 | 0.006 | False |
| high-loops-3 | 400,141 | 8 | 2 x 3 | 128,000 | 1.62e+15 | 0.1816 | 68.02 | 68.02 | 5/5 | 0.003 | False |
| high-loops-4 | 400,141 | 8 | 2 x 4 | 96,000 | 1.62e+15 | 0.0756 | 86.92 | 86.92 | 5/5 | 0.0005 | True |
| high-loops-6 | 400,141 | 8 | 2 x 6 | 64,000 | 1.62e+15 | 0.0705 | 80.02 | 80.02 | 5/5 | 0.0005 | True |
| high-loops-8 | 400,141 | 8 | 2 x 8 | 48,000 | 1.62e+15 | 0.0191 | 95.25 | 95.25 | 5/5 | 0.0005 | True |
| high-loops-16 | 400,141 | 8 | 2 x 16 | 24,000 | 1.62e+15 | 0.4942 | 40.67 | 40.67 | 4/5 | 0.006 | False |

## Pre-specified descriptive contrasts

Candidate minus baseline; 95% paired-seed t intervals are unadjusted, not significance decisions. No exponent or universal law is fitted.

- width-512 minus baseline: -23.95 points [-47.65, -0.25], 1/5 positive; learning-limited: False.
- blocks-8 minus baseline: +1.28 points [-9.73, +12.30], 2/5 positive; learning-limited: False.
- pool-1048576 minus pool-262144: +4.89 points [-24.95, +34.74], 3/5 positive; learning-limited: False.
- high-loops-2 minus baseline: -1.22 points [-27.75, +25.32], 3/5 positive; learning-limited: False.
- high-loops-4 minus high-loops-2: +4.03 points [-27.88, +35.95], 3/5 positive; learning-limited: False.

## Largest-budget measured optimum

- Lowest mean hard loss: 8 loops.
- Highest mean hard accuracy: 8 loops.
- These are measured grid winners, not interpolated optima or a fitted exponent.

## Limits

- Capacity, length and pool cells match updates and example draws, not FLOPs.
- The high-budget loop sweep matches block-steps; its estimated FLOPs differ slightly.
- More data draws are not measured unique online examples. Fixed pools record entries visited.
- Shared baselines are reused, not independent replications. Historical seeds are not pooled.
- The grid changes one dimension at a time; it does not test all combinations or interactions.
- Loss and accuracy need not rank cells identically. Floor/ceiling cells and learning failures remain visible.

![Scaling panels](scaling.png)
