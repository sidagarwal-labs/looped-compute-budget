# Experiment 8: fresh-seed confirmation at 96,000 block-steps

Rates are selected on validation seeds 1-5; selected arms are trained on fresh seeds 11-15 and test-scored at evaluation seed 20261209 (400 problems per cascade). The test seed changes examples inside the existing hash-based test split; 18/800 primary-bucket examples overlap the previously used test sample. (docs/protocol-8.md).

## Rate selection (seeds 1-5, validation, %)

| Arm | Rate | Validation macro | Validation 2-3 | Seeds |
| --- | ---: | ---: | ---: | ---: |
| 2x1 | 0.0003 | 87.5 | 86.0 | 5 |
| 2x1 | 0.001 | 88.5 | 87.5 | 5 |
| 2x1 | 0.003 | 92.5 | 89.2 | 5 |
| 2x1 | **0.006** | 92.9 | 90.8 | 5 |
| 2x3 | 0.0003 | 84.5 | 85.2 | 5 |
| 2x3 | **0.001** | 95.9 | 95.0 | 5 |
| 2x3 | 0.003 | 95.0 | 95.0 | 5 |

## H12: 2x3 minus 2x1, test cascades 2-3 (seeds 11-15)

- 96,000 (2x1 0.006, 2x3 0.001): +13.3 points, 95% interval [+4.2, +22.4], 5/5 seeds > 0. Verdict: **supported**.
  - Per seed: seed 11: +8.9, seed 12: +2.8, seed 13: +16.4, seed 14: +17.8, seed 15: +20.8

## Test accuracy by cascade at selected rates (%)

| Arm | Rate | Cascade 0 | Cascade 1 | Cascade 2 | Cascade 3 | Cascade 4 | Cascades 2-3 | Learned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2x1 | 0.006 | 100.0 | 100.0 | 94.1 | 70.1 | 67.7 | 82.1 | 5/5 |
| 2x3 | 0.001 | 100.0 | 100.0 | 99.5 | 91.3 | 68.8 | 95.4 | 5/5 |

## Limitations

- One task, one width and one compute budget.
- The test seed is new, but the test split has been used before; cascades 2-3 share 18 of 800 examples with the previous sample.
- The selected edge extension is tested once and remains a grid-edge limitation.
