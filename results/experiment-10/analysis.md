# Experiment 10: width at equal optimizer updates

Source commit: `e4f7b81be0191037ca60f9e2fc4f8dca2a5c2455`. Test seed: 20261211; 400 problems per cascade. Confirmation seeds: [401, 402, 403, 404, 405].

Both widths received exactly 48,000 optimizer updates, 3,072,000 example draws, one loop and one training schedule. The wider model therefore uses more estimated training FLOPs. Primary accuracy is the unweighted mean over test cascades [2, 3, 4, 5, 6, 7]; cascade 8 is excluded.

## Pre-registered comparison

- H15: width 256 minus width 128: -17.42 points, 95% interval [-40.63, +5.78], 1/5 positive seeds. Verdict: **baseline better**.

## Cell results

| Width | Parameters | Updates | Example draws | LR | Primary accuracy (%) | 95% t-interval | Learned seeds | Rate at edge |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 128 | 400,141 | 48,000 | 3,072,000 | 0.003 | 65.12 | [37.06, 93.17] | 5/5 | False |
| 256 | 1,586,701 | 48,000 | 3,072,000 | 0.001 | 47.69 | [38.44, 56.94] | 5/5 | False |

## Per-seed differences

- Seed 401: -5.25 points.
- Seed 402: -41.04 points.
- Seed 403: -26.50 points.
- Seed 404: +6.96 points.
- Seed 405: -21.29 points.

## Interpretation limits

- This is an equal-update/data-draw comparison, not a compute-matched comparison; the wider model costs more estimated FLOPs.
- The result covers two widths, one loop count, one task and one budget; it cannot establish a scaling law or optimal model size.
- Intervals reflect training-seed variability conditional on one test sample and are descriptive, unadjusted intervals.

![Equal-update width comparison](test.png)
