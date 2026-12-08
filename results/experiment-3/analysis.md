# Experiment 3: test results

Strict scoring: the whole output must be right, written carries included. Gap = candidate minus baseline, mean accuracy over cascades 2-4, paired by seed. Rule: supported if the mean gap is >= 5 points and positive in at least 4 of 5 seeds (docs/protocol-3.md).

| Rule | Regime | Budget | Candidate - baseline | Gap, cascades 2-4 | Seeds > 0 | Gap, cascade 0 | Verdict |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| H4 | seen | 48,000 | carries 2x1 - plain 2x3 | +17.0 | 4/5 | +0.0 | supported |
| secondary | seen | 48,000 | carries 2x1 - plain 2x1 | +38.2 | 5/5 | +0.1 | supported |
| secondary | seen | 48,000 | reversed 2x1 - plain 2x3 | +17.0 | 4/5 | +0.0 | supported |
| secondary | seen | 48,000 | reversed 2x1 - plain 2x1 | +38.2 | 5/5 | +0.1 | supported |
| secondary | seen | 48,000 | carries 2x1 - reversed 2x1 | +0.0 | 0/5 | +0.0 | uninformative |
| H5 | unseen | 48,000 | carries 2x1 - plain 2x3 | +52.8 | 5/5 | +0.0 | supported |
| secondary | unseen | 48,000 | carries 2x1 - plain 2x1 | +50.6 | 5/5 | +0.0 | supported |
| secondary | unseen | 48,000 | reversed 2x1 - plain 2x3 | +52.8 | 5/5 | +0.0 | supported |
| secondary | unseen | 48,000 | reversed 2x1 - plain 2x1 | +50.6 | 5/5 | +0.0 | supported |
| secondary | unseen | 48,000 | carries 2x1 - reversed 2x1 | +0.0 | 0/5 | +0.0 | uninformative |
| secondary | seen | 24,000 | carries 2x1 - plain 2x3 | +42.4 | 5/5 | +0.0 | supported |
| secondary | seen | 24,000 | carries 2x1 - plain 2x1 | +37.6 | 5/5 | +0.3 | supported |
| secondary | seen | 24,000 | reversed 2x1 - plain 2x3 | +42.4 | 5/5 | +0.0 | supported |
| secondary | seen | 24,000 | reversed 2x1 - plain 2x1 | +37.6 | 5/5 | +0.3 | supported |
| secondary | seen | 24,000 | carries 2x1 - reversed 2x1 | +0.0 | 0/5 | +0.0 | uninformative |
| secondary | seen | 12,000 | carries 2x1 - plain 2x3 | +83.9 | 5/5 | +81.8 | supported |
| secondary | seen | 12,000 | carries 2x1 - plain 2x1 | +70.9 | 5/5 | +56.2 | supported |
| secondary | seen | 12,000 | reversed 2x1 - plain 2x3 | +83.9 | 5/5 | +81.8 | supported |
| secondary | seen | 12,000 | reversed 2x1 - plain 2x1 | +70.9 | 5/5 | +56.1 | supported |
| secondary | seen | 12,000 | carries 2x1 - reversed 2x1 | +0.0 | 0/5 | +0.1 | uninformative |

- H4 per seed: seed 1: +0.0, seed 2: +22.0, seed 3: +13.9, seed 4: +27.5, seed 5: +21.4
- H5 per seed: seed 1: +55.6, seed 2: +43.2, seed 3: +55.8, seed 4: +54.8, seed 5: +54.8

## Seen cascades, 48,000 block-steps

Mean accuracy (%) over seeds:

| Arm | Seeds | cascade 0 | cascade 1 | cascade 2 | cascade 3 | cascade 4 | cascades 2-4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| plain 2x1 | 5 | 100.0 | 99.5 | 91.0 | 59.8 | 34.5 | 61.8 |
| plain 2x3 | 5 | 100.0 | 100.0 | 96.5 | 76.6 | 76.0 | 83.0 |
| reversed 2x1 | 5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| carries 2x1 | 5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

## Unseen cascades, 48,000 block-steps

Mean accuracy (%) over seeds:

| Arm | Seeds | cascade 0 | cascade 1 | cascade 2 | cascade 3 | cascade 4 | cascades 2-4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| plain 2x1 | 5 | 100.0 | 99.8 | 69.6 | 41.3 | 37.4 | 49.4 |
| plain 2x3 | 5 | 100.0 | 99.8 | 74.6 | 38.9 | 28.1 | 47.2 |
| reversed 2x1 | 5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| carries 2x1 | 5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

## Seen cascades, 24,000 block-steps

Mean accuracy (%) over seeds:

| Arm | Seeds | cascade 0 | cascade 1 | cascade 2 | cascade 3 | cascade 4 | cascades 2-4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| plain 2x1 | 5 | 99.7 | 98.7 | 83.2 | 58.2 | 45.8 | 62.4 |
| plain 2x3 | 5 | 100.0 | 95.0 | 74.8 | 49.6 | 48.5 | 57.6 |
| reversed 2x1 | 5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| carries 2x1 | 5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

## Seen cascades, 12,000 block-steps

Mean accuracy (%) over seeds:

| Arm | Seeds | cascade 0 | cascade 1 | cascade 2 | cascade 3 | cascade 4 | cascades 2-4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| plain 2x1 | 5 | 43.8 | 40.4 | 34.7 | 25.4 | 27.2 | 29.1 |
| plain 2x3 | 5 | 18.1 | 14.8 | 10.7 | 8.2 | 29.5 | 16.1 |
| reversed 2x1 | 5 | 99.9 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| carries 2x1 | 5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
