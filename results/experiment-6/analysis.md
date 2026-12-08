# Experiment 6: loops versus steps at 96,000 block-steps

Experiment 1's arms and learning rates at 96,000 block-steps, seeds 1-5, cosine schedule, test split (400 problems per cascade). Budgets 12,000-48,000 are the Experiment 1 runs. Primary metric: mean test accuracy on cascades 2 and 3 (docs/protocol-6.md).

## H8: 2x3 minus 2x1 at 96,000, cascades 2-3

- H8: +6.3 points, 95% interval [-0.7, +13.4], 4/5 seeds > 0. Verdict: **supported**.
  - Per seed: seed 1: +0.0, seed 2: +1.4, seed 3: +12.9, seed 4: +6.4, seed 5: +11.0

## H9: best 2-block loop count (mean accuracy on cascades 2-3, %)

| Budget | 2x1 | 2x2 | 2x3 | 2x4 | 2x6 | 6x1 | Best 2-block loops |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12,000 | 30.1 | 8.5 | 9.4 | 1.1 | 1.2 | 20.7 | 1 |
| 24,000 | 70.7 | 57.1 | 62.2 | 21.7 | 0.4 | 77.0 | 1 |
| 48,000 | 75.4 | 82.0 | 86.6 | 53.2 | 36.1 | 87.5 | 3 |
| 96,000 | 88.6 | 97.6 | 94.9 | 94.8 | 85.7 | 97.2 | 2 |

- H9: best loop count at 96,000 is 2. Verdict: **not supported** (supported if >= 3).

## Secondary

### 2x3 minus 2x1 on cascades 2-4 and at 48,000

- Cascades 2-4 at 96,000: +6.5 points, 95% interval [-0.2, +13.2], 4/5 seeds > 0. Verdict: **supported**.
  - Per seed: seed 1: -1.0, seed 2: +3.1, seed 3: +9.2, seed 4: +12.3, seed 5: +8.9
- Cascades 2-3 at 48,000 (Experiment 1): +11.2 points, 95% interval [-3.9, +26.3], 4/5 seeds > 0. Verdict: **supported**.
  - Per seed: seed 1: +31.1, seed 2: +12.1, seed 3: +6.5, seed 4: -1.4, seed 5: +7.6

### Mean accuracy on cascades 2-4 (%)

| Budget | 2x1 | 2x2 | 2x3 | 2x4 | 2x6 | 6x1 | Best 2-block loops |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12,000 | 29.1 | 11.2 | 16.1 | 5.5 | 8.0 | 24.1 | 1 |
| 24,000 | 62.4 | 51.4 | 57.6 | 16.5 | 13.3 | 71.8 | 1 |
| 48,000 | 61.8 | 73.6 | 83.0 | 44.8 | 31.6 | 84.2 | 3 |
| 96,000 | 87.2 | 92.0 | 93.7 | 92.1 | 81.6 | 95.9 | 3 |

### Learning, against Experiment 4's onset steps

| Arm | LR | Steps | Experiment 4 median onset | Predicted | Seeds with final validation cascade-0 >= 90% |
| --- | ---: | ---: | ---: | --- | ---: |
| 2x1 | 0.003 | 48,000 | 5,900 | learns | 5/5 |
| 2x2 | 0.003 | 24,000 | 4,000 | learns | 5/5 |
| 2x3 | 0.001 | 16,000 | 2,800 | learns | 5/5 |
| 2x4 | 0.003 | 12,000 | 4,900 | learns | 5/5 |
| 2x6 | 0.001 | 8,000 | 3,600 | learns | 5/5 |
| 6x1 | 0.001 | 16,000 | 1,800 | learns | 5/5 |

### Experiment 1's rules at 96,000

| Budget | H1: mean D | Seeds with D > 0 | H1 | Best loops by cascade | H2 | H0 |
| ---: | ---: | ---: | --- | --- | --- | --- |
| 96,000 | +6.5 | 4/5 | supported | 0: 1, 1: 2, 2: 2, 3: 2, 4: 3 | supported | rejected |

### Budget 96,000

Mean accuracy (%) by cascade length:

| Arm | cascade 0 | cascade 1 | cascade 2 | cascade 3 | cascade 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2x1 | 100.0 | 99.6 | 96.8 | 80.5 | 84.3 |
| 2x2 | 100.0 | 100.0 | 99.6 | 95.7 | 80.9 |
| 2x3 | 100.0 | 100.0 | 99.4 | 90.5 | 91.2 |
| 2x4 | 99.9 | 100.0 | 96.8 | 92.8 | 86.5 |
| 2x6 | 100.0 | 100.0 | 96.8 | 74.5 | 73.5 |
| 6x1 | 100.0 | 100.0 | 99.8 | 94.5 | 93.4 |

H1 per seed, D (points): seed 1: -1.0, seed 2: +3.1, seed 3: +9.2, seed 4: +12.3, seed 5: +8.9
- H0 counterexample: 2x2 beats 2x1 at cascade 3 by +15.2 points (4 seeds agree).
- H0 counterexample: 2x3 beats 2x1 at cascade 3 by +10.0 points (4 seeds agree).
- H0 counterexample: 2x3 beats 2x1 at cascade 4 by +6.9 points (4 seeds agree).
- Exploratory, 6x1 minus 2x3 (points): cascade 0: +0.0 (0/5 seeds > 0), cascade 1: +0.0 (0/5 seeds > 0), cascade 2: +0.5 (3/5 seeds > 0), cascade 3: +4.1 (3/5 seeds > 0), cascade 4: +2.1 (2/5 seeds > 0)
