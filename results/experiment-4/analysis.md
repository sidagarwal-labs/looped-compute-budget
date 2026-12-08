# Experiment 4: learning onset versus loops

Every arm trains for 6,000 optimizer steps at a constant learning rate after warmup, validated every 100 steps. Onset = first validation checkpoint with accuracy >= 90% on one cascade. Slope b fitted per seed: log(onset steps) on log(loops), 2 blocks, loops 1-6; never reached counts as 6,000. H6 supported if the 95% interval of b lies above -0.3, rejected if it lies below -0.7 (docs/protocol-4.md).

| Rule | Measure | LR | Mean slope b | 95% interval | Seeds | Never reached (by loops) | Shape | Verdict |
| --- | --- | ---: | ---: | --- | ---: | --- | --- | --- |
| H6 | cascade 0 >= 90% | 0.001 | +0.14 | [-0.19, +0.47] | 5 | none | between bands | supported |
| secondary | cascade 1 >= 90% | 0.001 | -0.03 | [-0.31, +0.26] | 5 | 1: 2 | between bands | inconclusive |
| secondary | cascade 2 >= 90% | 0.001 | -0.06 | [-0.20, +0.09] | 5 | 1: 5, 2: 2, 3: 2, 4: 1, 6: 2 | step-invariant | inconclusive |
| secondary | cascade 3 >= 90% | 0.001 | -0.00 | [-0.01, +0.00] | 5 | 1: 5, 2: 5, 3: 4, 4: 5, 6: 4 | step-invariant | inconclusive |
| secondary | cascade 4 >= 90% | 0.001 | -0.36 | [-0.85, +0.14] | 5 | 1: 5, 2: 5, 3: 2 | between bands | inconclusive |
| secondary | cascade 0 >= 90% | 0.003 | +0.10 | [-0.30, +0.49] | 5 | 1: 2, 2: 2, 3: 1, 4: 1, 6: 3 | between bands | inconclusive |
| secondary | cascade 1 >= 90% | 0.003 | -0.03 | [-0.26, +0.19] | 5 | 1: 4, 2: 4, 3: 2, 4: 2, 6: 3 | step-invariant | inconclusive |
| secondary | cascade 2 >= 90% | 0.003 | -0.02 | [-0.09, +0.04] | 5 | 1: 5, 2: 5, 3: 5, 4: 5, 6: 4 | step-invariant | inconclusive |
| secondary | cascade 3 >= 90% | 0.003 | -0.02 | [-0.09, +0.04] | 5 | 1: 5, 2: 5, 3: 5, 4: 5, 6: 4 | step-invariant | inconclusive |
| secondary | cascade 4 >= 90% | 0.003 | +0.02 | [-0.27, +0.31] | 5 | 1: 4, 2: 3, 3: 5, 4: 4, 6: 2 | between bands | inconclusive |

- H6 slope per seed: seed 1: +0.44, seed 2: -0.20, seed 3: +0.37, seed 4: +0.11, seed 5: -0.04

## Cascade-0 onset, lr 0.001

| Arm | Seeds reaching | Median steps | Median block-steps | Steps per seed |
| --- | ---: | ---: | ---: | --- |
| 2x1 | 5/5 | 2,300 | 4,600 | 1,600, 2,700, 2,300, 2,300, 5,000 |
| 2x2 | 5/5 | 2,100 | 8,400 | 2,500, 1,600, 1,600, 2,300, 2,100 |
| 2x3 | 5/5 | 2,800 | 16,800 | 4,500, 1,800, 3,100, 2,600, 2,800 |
| 2x4 | 5/5 | 2,400 | 19,200 | 2,700, 1,800, 2,400, 2,400, 2,500 |
| 2x6 | 5/5 | 3,600 | 43,200 | 3,600, 1,800, 4,500, 2,900, 5,000 |
| 6x1 | 5/5 | 1,800 | 10,800 | 1,800, 1,400, 1,900, 1,500, 1,800 |

## Cascade-0 onset, lr 0.003

| Arm | Seeds reaching | Median steps | Median block-steps | Steps per seed |
| --- | ---: | ---: | ---: | --- |
| 2x1 | 3/5 | 5,900 | 11,800 | 5,900, never, 2,600, 2,300, never |
| 2x2 | 3/5 | 4,000 | 16,000 | never, 2,800, 4,000, 3,300, never |
| 2x3 | 4/5 | 3,500 | 21,000 | 3,300, 3,000, 5,100, 3,500, never |
| 2x4 | 4/5 | 4,900 | 39,200 | 3,700, 3,900, 4,900, 5,700, never |
| 2x6 | 2/5 | >6,000 | >72,000 | 3,600, never, never, 3,800, never |
| 6x1 | 1/5 | >6,000 | >36,000 | 3,400, never, never, never, never |

## Untied depth (secondary)

- lr 0.001, steps to cascade-0 onset, 6x1 / 2x3 per seed: seed 1: 1,800 / 4,500, seed 2: 1,400 / 1,800, seed 3: 1,900 / 3,100, seed 4: 1,500 / 2,600, seed 5: 1,800 / 2,800
- lr 0.003, steps to cascade-0 onset, 6x1 / 2x3 per seed: seed 1: 3,400 / 3,300, seed 2: never / 3,000, seed 3: never / 5,100, seed 4: never / 3,500, seed 5: never / never

## Equal optimizer steps, test split (secondary)

Same rule as protocol-3: mean gap >= 5 points and > 0 in at least 4 of 5 seeds. Looped arms use more compute here.

| LR | Candidate - baseline | Gap, cascades 2-4 | Seeds > 0 | Gap, cascade 0 | Verdict |
| ---: | --- | ---: | ---: | ---: | --- |
| 0.001 | 2x2 - 2x1 | +5.3 | 4/5 | +1.6 | supported |
| 0.001 | 2x3 - 2x1 | +13.8 | 5/5 | -1.3 | supported |
| 0.001 | 2x4 - 2x1 | +9.4 | 4/5 | -0.1 | supported |
| 0.001 | 2x6 - 2x1 | +8.8 | 3/5 | +1.6 | not supported |
| 0.001 | 6x1 - 2x3 | -12.9 | 0/5 | +3.4 | baseline better |
| 0.003 | 2x2 - 2x1 | -6.9 | 3/5 | -12.3 | not supported |
| 0.003 | 2x3 - 2x1 | +4.7 | 4/5 | +7.2 | not supported |
| 0.003 | 2x4 - 2x1 | +15.8 | 5/5 | +4.0 | supported |
| 0.003 | 2x6 - 2x1 | +19.1 | 4/5 | -8.0 | supported |
| 0.003 | 6x1 - 2x3 | -14.1 | 2/5 | -31.3 | not supported |

Mean test accuracy (%), lr 0.001:

| Arm | Seeds | cascade 0 | cascade 1 | cascade 2 | cascade 3 | cascade 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2x1 | 5 | 97.0 | 88.2 | 65.5 | 49.9 | 61.5 |
| 2x2 | 5 | 98.7 | 95.8 | 82.6 | 54.1 | 56.0 |
| 2x3 | 5 | 95.7 | 95.9 | 83.7 | 63.1 | 71.6 |
| 2x4 | 5 | 96.8 | 95.8 | 83.8 | 59.2 | 62.2 |
| 2x6 | 5 | 98.7 | 96.2 | 80.5 | 65.2 | 57.7 |
| 6x1 | 5 | 99.0 | 98.2 | 81.4 | 50.8 | 47.6 |

Mean test accuracy (%), lr 0.003:

| Arm | Seeds | cascade 0 | cascade 1 | cascade 2 | cascade 3 | cascade 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2x1 | 5 | 72.8 | 62.4 | 45.2 | 30.6 | 26.0 |
| 2x2 | 5 | 60.5 | 52.4 | 37.9 | 20.9 | 22.3 |
| 2x3 | 5 | 80.0 | 75.7 | 55.4 | 32.4 | 28.1 |
| 2x4 | 5 | 76.8 | 71.2 | 55.1 | 43.4 | 50.9 |
| 2x6 | 5 | 64.8 | 61.5 | 57.1 | 51.8 | 50.4 |
| 6x1 | 5 | 48.6 | 47.2 | 33.7 | 21.6 | 18.4 |

## Exploratory: Experiment 1 runs predicted from onset steps

Experiment 1 uses a cosine schedule, so this is a rough check.

| Exp 1 arm | Budget | LR | Steps | Exp 4 median onset at that LR | Predicted | Exp 1 seeds with final cascade-0 >= 90% |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 2x1 | 12,000 | 0.003 | 6,000 | 5,900 | learns | 1/5 |
| 2x2 | 12,000 | 0.003 | 3,000 | 4,000 | not yet | 1/5 |
| 2x3 | 12,000 | 0.001 | 2,000 | 2,800 | not yet | 1/5 |
| 2x4 | 12,000 | 0.003 | 1,500 | 4,900 | not yet | 0/5 |
| 2x6 | 12,000 | 0.001 | 1,000 | 3,600 | not yet | 0/5 |
| 6x1 | 12,000 | 0.001 | 2,000 | 1,800 | learns | 1/5 |
| 2x1 | 24,000 | 0.003 | 12,000 | 5,900 | learns | 5/5 |
| 2x2 | 24,000 | 0.003 | 6,000 | 4,000 | learns | 5/5 |
| 2x3 | 24,000 | 0.001 | 4,000 | 2,800 | learns | 5/5 |
| 2x4 | 24,000 | 0.003 | 3,000 | 4,900 | not yet | 1/5 |
| 2x6 | 24,000 | 0.001 | 2,000 | 3,600 | not yet | 0/5 |
| 6x1 | 24,000 | 0.001 | 4,000 | 1,800 | learns | 5/5 |
| 2x1 | 48,000 | 0.003 | 24,000 | 5,900 | learns | 5/5 |
| 2x2 | 48,000 | 0.003 | 12,000 | 4,000 | learns | 5/5 |
| 2x3 | 48,000 | 0.001 | 8,000 | 2,800 | learns | 5/5 |
| 2x4 | 48,000 | 0.003 | 6,000 | 4,900 | learns | 3/5 |
| 2x6 | 48,000 | 0.001 | 4,000 | 3,600 | learns | 3/5 |
| 6x1 | 48,000 | 0.001 | 8,000 | 1,800 | learns | 5/5 |
