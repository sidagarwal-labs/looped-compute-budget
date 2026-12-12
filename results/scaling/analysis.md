# Cross-experiment synthesis (descriptive)

One row per finished run, scored on the test split at its trained loop count. Primary accuracy is the unweighted mean over cascades 2-3 (4-digit) or 2-7 (8-digit). Cells are identical configurations; mean (seeds), `*` = not every seed reached validation cascade-0 >= 90%. Nothing is pooled across tasks, schedules, rates, or numerics, and no curve is fitted.

## Coverage

| Experiment | Design | Runs | Cells |
| --- | --- | --- | --- |
| 1 | 4-digit; loops x blocks at 12k-48k block-steps; per-arm rates | 90 | 18 |
| 2 | 4-digit; trained on cascades 0-1 only | 20 | 4 |
| 3 | 4-digit; written carries and reversed answers | 40 | 8 |
| 4 | 4-digit; equal 6,000 updates; constant rate | 60 | 12 |
| 6 | 4-digit; 96k block-steps | 30 | 6 |
| 7 | 4-digit; rate-tuned 2x3 vs 2x1 at 24k and 48k | 20 | 4 |
| 8 | 4-digit; tuned 3 vs 1 loops at 96k | 10 | 2 |
| 9 | 8-digit; width x loops at matched FLOPs, data pools | 50 | 10 |
| 10 | 8-digit; width 128 vs 256 at equal 48,000 updates | 10 | 2 |

## 4-digit loops at matched block-steps (cosine schedule)

Block-steps = updates x stored blocks x loops, so more loops means fewer updates.

| Block-steps | Stored | Rate | 1 loop | 2 loops | 3 loops | 4 loops | 6 loops |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12,000 | 2 blocks | 0.001 | - | - | 9.4* (5) | - | 1.2* (5) |
| 12,000 | 2 blocks | 0.003 | 30.1* (5) | 8.5* (5) | - | 1.1* (5) | - |
| 12,000 | 6 blocks | 0.001 | 20.7* (5) | - | - | - | - |
| 24,000 | 2 blocks | 0.001 | 75.3 (5) | - | 45.8* (10) | - | 0.4* (5) |
| 24,000 | 2 blocks | 0.003 | 70.7 (5) | 57.1 (5) | - | 21.7* (5) | - |
| 24,000 | 6 blocks | 0.001 | 77.0 (5) | - | - | - | - |
| 48,000 | 2 blocks | 0.001 | 81.8 (5) | - | 84.1 (10) | - | 36.1* (5) |
| 48,000 | 2 blocks | 0.003 | 75.4 (5) | 82.0 (5) | - | 53.2* (5) | - |
| 48,000 | 6 blocks | 0.001 | 87.5 (5) | - | - | - | - |
| 96,000 | 2 blocks | 0.001 | - | - | 95.2 (10) | - | 85.7 (5) |
| 96,000 | 2 blocks | 0.003 | 88.6 (5) | 97.6 (5) | - | 94.8 (5) | - |
| 96,000 | 2 blocks | 0.006 | 82.1 (5) | - | - | - | - |
| 96,000 | 6 blocks | 0.001 | 97.2 (5) | - | - | - | - |

## 4-digit loops at equal updates (Experiment 4: 6,000 updates, constant rate)

| Stored | Rate | 1 loop | 2 loops | 3 loops | 4 loops | 6 loops |
| --- | --- | --- | --- | --- | --- | --- |
| 2 blocks | 0.001 | 57.7 (5) | 68.4 (5) | 73.4* (5) | 71.5 (5) | 72.9 (5) |
| 2 blocks | 0.003 | 37.9* (5) | 29.4* (5) | 43.9* (5) | 49.2* (5) | 54.5* (5) |
| 6 blocks | 0.001 | 66.1 (5) | - | - | - | - |
| 6 blocks | 0.003 | 27.6* (5) | - | - | - | - |

## 8-digit cells (online data, cosine schedule)

| Width | Loops | Updates | FLOPs | Rate | Learned | Primary % | Experiment |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 3 | 4,082 | 2.03e+14 | 0.0003 | 1/5 | 6.4 (sd 14.0) | 9 |
| 256 | 1 | 12,231 | 2.03e+14 | 0.001 | 3/5 | 14.9 (sd 12.8) | 9 |
| 128 | 3 | 16,043 | 2.03e+14 | 0.001 | 5/5 | 49.2 (sd 8.8) | 9 |
| 128 | 1 | 48,000 | 2.03e+14 | 0.003 | 5/5 | 65.1 (sd 22.6) | 10 |
| 128 | 1 | 48,000 | 2.03e+14 | 0.006 | 5/5 | 67.7 (sd 12.3) | 9 |
| 256 | 3 | 8,165 | 4.07e+14 | 0.0003 | 5/5 | 37.9 (sd 9.9) | 9 |
| 256 | 1 | 24,463 | 4.07e+14 | 0.001 | 3/5 | 31.7 (sd 30.0) | 9 |
| 128 | 3 | 32,087 | 4.07e+14 | 0.003 | 5/5 | 84.6 (sd 14.5) | 9 |
| 128 | 1 | 96,000 | 4.07e+14 | 0.006 | 5/5 | 55.5 (sd 15.3) | 9 |
| 256 | 1 | 48,000 | 7.98e+14 | 0.001 | 5/5 | 47.7 (sd 7.5) | 10 |

## Learning against optimizer updates

Runs whose final validation cascade-0 accuracy reached 90%, by number of updates (cosine schedule; observational, rates and loops are mixed).

| Runs | <4k | 4k to <8k | 8k to <16k | 16k to <32k | >=32k |
| --- | --- | --- | --- | --- | --- |
| 4-digit, 1 loop | 1/5 | 6/10 | 15/15 | 15/15 | 10/10 |
| 4-digit, 2+ loops | 3/30 | 18/25 | 25/25 | 15/15 | - |
| 8-digit, 1 loop | - | - | 3/5 | 3/5 | 20/20 |
| 8-digit, 2+ loops | - | 1/5 | 5/5 | 5/5 | 5/5 |

## Weight sharing at depth 6 (4-digit, rate 0.001, equal FLOPs and updates)

| Block-steps | 2 blocks x 3 loops | 6 blocks x 1 loop | Untied minus shared |
| --- | --- | --- | --- |
| 12,000 | 9.4* (5) | 20.7* (5) | +11.3 |
| 24,000 | 45.8* (10) | 77.0 (5) | +31.1 |
| 48,000 | 84.1 (10) | 87.5 (5) | +3.4 |
| 96,000 | 95.2 (10) | 97.2 (5) | +2.0 |

## Answer format (4-digit, 2 blocks x 1 loop)

| Training | Format | FLOPs | Rate | Primary % |
| --- | --- | --- | --- | --- |
| trained on all cascades, cascades 2-3 | plain | 1.39e+13 | 0.003 | 30.1* (5) |
| trained on all cascades, cascades 2-3 | plain | 2.78e+13 | 0.001 | 75.3 (5) |
| trained on all cascades, cascades 2-3 | plain | 2.78e+13 | 0.003 | 70.7 (5) |
| trained on all cascades, cascades 2-3 | plain | 5.56e+13 | 0.001 | 81.8 (5) |
| trained on all cascades, cascades 2-3 | plain | 5.56e+13 | 0.003 | 75.4 (5) |
| trained on all cascades, cascades 2-3 | plain | 1.11e+14 | 0.003 | 88.6 (5) |
| trained on all cascades, cascades 2-3 | plain | 1.11e+14 | 0.006 | 82.1 (5) |
| trained on all cascades, cascades 2-3 | carries | 1.4e+13 | 0.0003 | 100.0 (5) |
| trained on all cascades, cascades 2-3 | carries | 2.8e+13 | 0.0003 | 100.0 (5) |
| trained on all cascades, cascades 2-3 | carries | 5.6e+13 | 0.0003 | 100.0 (5) |
| trained on all cascades, cascades 2-3 | reversed | 1.39e+13 | 0.0003 | 100.0 (5) |
| trained on all cascades, cascades 2-3 | reversed | 2.78e+13 | 0.0003 | 100.0 (5) |
| trained on all cascades, cascades 2-3 | reversed | 5.56e+13 | 0.0003 | 100.0 (5) |
| trained on cascades 0-1, unseen 2-3 | plain | 5.56e+13 | 0.003 | 55.5 (5) |
| trained on cascades 0-1, unseen 2-3 | carries | 5.6e+13 | 0.0003 | 100.0 (5) |
| trained on cascades 0-1, unseen 2-3 | reversed | 5.56e+13 | 0.0003 | 100.0 (5) |

## Limits

- Seeds, rate-selection protocols, task length, and (Experiment 4) schedule differ between experiments; cells from different experiments are comparable only where the configuration is identical.
- Several cells sit on the edge of their rate grid or have unlearned seeds, so differences between cells can be optimization effects rather than capacity effects.
- Two widths, at most five loop counts, and one task per digit count cannot identify a scaling exponent; none is fitted or claimed.
