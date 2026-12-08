# Rate check: 2x1 and 2x3 at each arm's best rate

Exploratory. Experiment 1's rate grid (3e-4, 1e-3, 3e-3) for 2x1 and 2x3; each arm takes the rate with the highest mean final validation macro accuracy over seeds 1-5 (ties to the lower rate). Gaps are 2x3 minus 2x1 on test cascades 2-3, paired by seed; rule: mean >= 5 points and > 0 in at least 4 of 5 seeds (docs/rate-check.md).

## Accuracy by rate (%), selected rate in bold

| Budget | Arm | Rate | Validation macro | Validation 2-3 | Test 0 | Test 2-3 | Test 2-4 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 48,000 | 2x1 | 0.0003 | 80.3 | 78.8 | 100.0 | 78.5 | 67.0 |
| 48,000 | 2x1 | **0.001** | 86.2 | 84.0 | 100.0 | 83.5 | 76.1 |
| 48,000 | 2x1 | 0.003 | 76.8 | 74.7 | 100.0 | 75.4 | 61.8 |
| 48,000 | 2x3 | 0.0003 | 59.4 | 53.3 | 79.2 | 53.6 | 47.2 |
| 48,000 | 2x3 | **0.001** | 89.5 | 86.5 | 100.0 | 86.6 | 83.0 |
| 48,000 | 2x3 | 0.003 | 86.8 | 84.0 | 100.0 | 82.7 | 77.1 |
| 96,000 | 2x1 | 0.0003 | 87.5 | 86.0 | 100.0 | 85.6 | 78.6 |
| 96,000 | 2x1 | 0.001 | 88.5 | 87.5 | 100.0 | 86.8 | 80.6 |
| 96,000 | 2x1 | **0.003** | 92.5 | 89.2 | 100.0 | 88.6 | 87.2 |
| 96,000 | 2x3 | 0.0003 | 84.5 | 85.2 | 99.8 | 85.3 | 75.0 |
| 96,000 | 2x3 | **0.001** | 95.9 | 95.0 | 100.0 | 94.9 | 93.7 |
| 96,000 | 2x3 | 0.003 | 95.0 | 95.0 | 100.0 | 94.7 | 91.5 |

## 2x3 minus 2x1, test cascades 2-3

- 48,000, Experiment 1 rates (2x1 0.003, 2x3 0.001): +11.2 points, 95% interval [-3.9, +26.3], 4/5 seeds > 0. Verdict: **supported**.
  - Per seed: seed 1: +31.1, seed 2: +12.1, seed 3: +6.5, seed 4: -1.4, seed 5: +7.6
- 48,000, selected rates (2x1 0.001, 2x3 0.001): +3.1 points, 95% interval [-11.6, +17.8], 3/5 seeds > 0. Verdict: **not supported**.
  - Per seed: seed 1: +18.0, seed 2: +5.5, seed 3: -11.4, seed 4: -6.0, seed 5: +9.5
- 96,000, Experiment 1 rates (2x1 0.003, 2x3 0.001): +6.3 points, 95% interval [-0.7, +13.4], 4/5 seeds > 0. Verdict: **supported**.
  - Per seed: seed 1: +0.0, seed 2: +1.4, seed 3: +12.9, seed 4: +6.4, seed 5: +11.0
- 96,000, selected rates (2x1 0.003, 2x3 0.001): +6.3 points, 95% interval [-0.7, +13.4], 4/5 seeds > 0. Verdict: **supported**.
  - Per seed: seed 1: +0.0, seed 2: +1.4, seed 3: +12.9, seed 4: +6.4, seed 5: +11.0
