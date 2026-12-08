# Experiment 4: learning onset versus loops

Every arm trains for 6,000 optimizer steps at a constant learning rate after warmup, validated every 100 steps. Onset = first validation checkpoint with accuracy >= 90% on one cascade. Slope b fitted per seed: log(onset steps) on log(loops), 2 blocks, loops 1-6; never reached counts as 6,000. H6 supported if the 95% interval of b lies above -0.3, rejected if it lies below -0.7 (docs/protocol-4.md).

| Rule | Measure | LR | Mean slope b | 95% interval | Seeds | Never reached (by loops) | Shape | Verdict |
| --- | --- | ---: | ---: | --- | ---: | --- | --- | --- |
| H6 | cascade 0 >= 90% | 0.001 | +0.14 | [-0.19, +0.47] | 5 | none | between bands | supported |
| secondary | cascade 1 >= 90% | 0.001 | -0.03 | [-0.31, +0.26] | 5 | 1: 2 | between bands | inconclusive |
| secondary | cascade 2 >= 90% | 0.001 | -0.06 | [-0.20, +0.09] | 5 | 1: 5, 2: 2, 3: 2, 4: 1, 6: 2 | step-invariant | inconclusive |
| secondary | cascade 3 >= 90% | 0.001 | -0.00 | [-0.01, +0.00] | 5 | 1: 5, 2: 5, 3: 4, 4: 5, 6: 4 | step-invariant | inconclusive |
| secondary | cascade 4 >= 90% | 0.001 | -0.36 | [-0.85, +0.14] | 5 | 1: 5, 2: 5, 3: 2 | between bands | inconclusive |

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

## Untied depth (secondary)

- lr 0.001, steps to cascade-0 onset, 6x1 / 2x3 per seed: seed 1: 1,800 / 4,500, seed 2: 1,400 / 1,800, seed 3: 1,900 / 3,100, seed 4: 1,500 / 2,600, seed 5: 1,800 / 2,800

## Equal optimizer steps, test split (secondary)

Same rule as protocol-3: mean gap >= 5 points and > 0 in at least 4 of 5 seeds. Looped arms use more compute here.

| LR | Candidate - baseline | Gap, cascades 2-4 | Seeds > 0 | Gap, cascade 0 | Verdict |
| ---: | --- | ---: | ---: | ---: | --- |
| 0.001 | 2x2 - 2x1 | +5.3 | 4/5 | +1.6 | supported |
| 0.001 | 2x3 - 2x1 | +13.8 | 5/5 | -1.3 | supported |
| 0.001 | 2x4 - 2x1 | +9.4 | 4/5 | -0.1 | supported |
| 0.001 | 2x6 - 2x1 | +8.8 | 3/5 | +1.6 | not supported |
| 0.001 | 6x1 - 2x3 | -12.9 | 0/5 | +3.4 | baseline better |

Mean test accuracy (%), lr 0.001:

| Arm | Seeds | cascade 0 | cascade 1 | cascade 2 | cascade 3 | cascade 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2x1 | 5 | 97.0 | 88.2 | 65.5 | 49.9 | 61.5 |
| 2x2 | 5 | 98.7 | 95.8 | 82.6 | 54.1 | 56.0 |
| 2x3 | 5 | 95.7 | 95.9 | 83.7 | 63.1 | 71.6 |
| 2x4 | 5 | 96.8 | 95.8 | 83.8 | 59.2 | 62.2 |
| 2x6 | 5 | 98.7 | 96.2 | 80.5 | 65.2 | 57.7 |
| 6x1 | 5 | 99.0 | 98.2 | 81.4 | 50.8 | 47.6 |

## Exploratory: Experiment 1 runs predicted from onset steps

Experiment 1 uses a cosine schedule, so this is a rough check.

| Exp 1 arm | Budget | LR | Steps | Exp 4 median onset at that LR | Predicted | Exp 1 seeds with final cascade-0 >= 90% |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 2x3 | 12,000 | 0.001 | 2,000 | 2,800 | not yet | 1/3 |
| 2x6 | 12,000 | 0.001 | 1,000 | 3,600 | not yet | 0/2 |
| 6x1 | 12,000 | 0.001 | 2,000 | 1,800 | learns | 0/2 |
| 2x3 | 24,000 | 0.001 | 4,000 | 2,800 | learns | 2/2 |
| 2x6 | 24,000 | 0.001 | 2,000 | 3,600 | not yet | 0/2 |
| 6x1 | 24,000 | 0.001 | 4,000 | 1,800 | learns | 2/2 |
| 2x3 | 48,000 | 0.001 | 8,000 | 2,800 | learns | 2/2 |
| 2x6 | 48,000 | 0.001 | 4,000 | 3,600 | learns | 2/2 |
| 6x1 | 48,000 | 0.001 | 8,000 | 1,800 | learns | 2/2 |
