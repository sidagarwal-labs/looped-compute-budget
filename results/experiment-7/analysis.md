# Experiment 7: 2x3 versus 2x1 with tuned rates on fresh seeds

Each arm's rate is selected per budget on seeds 1-5 (final validation macro accuracy, five-rate grid); the selected rates are trained on seeds 6-10 and scored on the test split (400 problems per cascade). Gaps are 2x3 minus 2x1, paired by seed (docs/protocol-7.md).

## Rate selection (seeds 1-5, validation, %), selected rate in bold

| Budget | Arm | Rate | Validation macro | Validation 2-3 | Seeds |
| ---: | --- | ---: | ---: | ---: | ---: |
| 24,000 | 2x1 | 0.0003 | 72.3 | 62.5 | 5 |
| 24,000 | 2x1 | 0.0005 | 79.2 | 75.0 | 5 |
| 24,000 | 2x1 | **0.001** | 82.4 | 77.8 | 5 |
| 24,000 | 2x1 | 0.002 | 76.7 | 71.8 | 5 |
| 24,000 | 2x1 | 0.003 | 77.8 | 72.0 | 5 |
| 24,000 | 2x3 | 0.0003 | 22.6 | 16.5 | 5 |
| 24,000 | 2x3 | 0.0005 | 35.5 | 29.1 | 5 |
| 24,000 | 2x3 | **0.001** | 74.7 | 63.5 | 5 |
| 24,000 | 2x3 | 0.002 | 22.1 | 19.6 | 5 |
| 24,000 | 2x3 | 0.003 | 60.7 | 56.5 | 5 |
| 48,000 | 2x1 | 0.0003 | 80.3 | 78.8 | 5 |
| 48,000 | 2x1 | 0.0005 | 83.7 | 83.3 | 5 |
| 48,000 | 2x1 | **0.001** | 86.2 | 84.0 | 5 |
| 48,000 | 2x1 | 0.002 | 79.8 | 80.2 | 5 |
| 48,000 | 2x1 | 0.003 | 76.8 | 74.7 | 5 |
| 48,000 | 2x3 | 0.0003 | 59.4 | 53.3 | 5 |
| 48,000 | 2x3 | 0.0005 | 79.7 | 76.5 | 5 |
| 48,000 | 2x3 | **0.001** | 89.5 | 86.5 | 5 |
| 48,000 | 2x3 | 0.002 | 83.6 | 83.3 | 5 |
| 48,000 | 2x3 | 0.003 | 86.8 | 84.0 | 5 |

Grid edge extension: none.

## Decision rules (seeds 6-10, test cascades 2-3)

- H10, 48,000 (2x1 0.001, 2x3 0.001): -0.2 points, 95% interval [-21.4, +20.9], 2/5 seeds > 0. Verdict: **not supported**.
  - Per seed: seed 6: -5.8, seed 7: -2.8, seed 8: -24.1, seed 9: +20.4, seed 10: +11.0
- H11, 24,000 (2x1 0.001, 2x3 0.001): -45.9 points, 95% interval [-82.5, -9.2], 0/5 seeds > 0. Verdict: **baseline better**.
  - Per seed: seed 6: -57.1, seed 7: -33.9, seed 8: -62.0, seed 9: -75.9, seed 10: -0.5

## Test accuracy at the selected rates (seeds 6-10, %)

| Budget | Arm | Rate | Test 0 | Test 1 | Test 2 | Test 3 | Test 4 | Test 2-3 | Seeds with final validation cascade-0 >= 90% |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 2x1 | 0.001 | 100.0 | 98.8 | 88.2 | 62.4 | 46.9 | 75.3 | 5/5 |
| 24,000 | 2x3 | 0.001 | 40.4 | 37.9 | 30.5 | 28.4 | 34.7 | 29.4 | 2/5 |
| 48,000 | 2x1 | 0.001 | 100.0 | 99.9 | 96.5 | 67.2 | 46.9 | 81.8 | 5/5 |
| 48,000 | 2x3 | 0.001 | 100.0 | 98.7 | 89.2 | 74.0 | 65.3 | 81.6 | 5/5 |

## Secondary

### Cascades 2-4 (seeds 6-10)

- 24,000: -34.6 points, 95% interval [-77.0, +7.7], 1/5 seeds > 0. Verdict: **baseline better**.
  - Per seed: seed 6: -46.4, seed 7: -39.4, seed 8: -38.4, seed 9: -70.7, seed 10: +21.8
- 48,000: +6.0 points, 95% interval [-23.5, +35.5], 3/5 seeds > 0. Verdict: **not supported**.
  - Per seed: seed 6: -9.1, seed 7: +11.5, seed 8: -25.0, seed 9: +36.8, seed 10: +15.7

### Experiment 1's rates and seeds (1-5), cascades 2-3, for reference

- 24,000 (2x1 3e-3, 2x3 1e-3): -8.6 points, 95% interval [-26.1, +9.0], 1/5 seeds > 0. Verdict: **baseline better**.
  - Per seed: seed 1: -15.6, seed 2: -10.5, seed 3: -18.5, seed 4: -14.4, seed 5: +16.2
- 48,000 (2x1 3e-3, 2x3 1e-3): +11.2 points, 95% interval [-3.9, +26.3], 4/5 seeds > 0. Verdict: **supported**.
  - Per seed: seed 1: +31.1, seed 2: +12.1, seed 3: +6.5, seed 4: -1.4, seed 5: +7.6

### Selecting on validation cascades 2-3 instead of macro

- 2x1 at 24,000: macro picks 0.001, cascades 2-3 pick 0.001 (same)
- 2x3 at 24,000: macro picks 0.001, cascades 2-3 pick 0.001 (same)
- 2x1 at 48,000: macro picks 0.001, cascades 2-3 pick 0.001 (same)
- 2x3 at 48,000: macro picks 0.001, cascades 2-3 pick 0.001 (same)
