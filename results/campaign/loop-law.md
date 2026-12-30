# Loop-law study (H22)

[Protocol](../../docs/loop-law.md) / [Registration](looplaw.json) / [Previous phase](coverage.md) / [Feedback](https://github.com/sidagarwal-labs/portfolio/issues/177)

1 of 60 starts used, including continuations. Each round is one IsoFLOP slice: loop counts at matched training FLOPs. L* is the vertex of a quadratic through mean log held-out hard loss against log2 loops; edges count at the best measured loop count.

## Pre-registered decisions

H22.1 replication: pending (1 of 3 required compute levels).
H22.2 task length (16 vs. 8 digits, width 128): **pending**. No shared compute levels yet.
H22.3 width (256 vs. 64, 8 digits): **pending**. No shared compute levels yet.
H22.4 joint law: pending (needs six scored core slices across lengths and widths).

## Slices

| Round | Line | Digits | Width | PFLOPs | Loops | L* | Verdict |
| ---: | :---: | ---: | ---: | ---: | :--- | ---: | :--- |
| 81 | A | 8 | 128 | 0.1 | 1/2/4/8 | 1.14 | interior |

## Round 81: 8-digit addition, width 128, 0.1 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 1 of 26: 8-digit addition, width 128, 0.1 PFLOPs per run, 1/2/4/8 loops.

**interior**: L* = 1.14 at 0.100 PFLOPs (per-seed 1.00, 2.09, 1.91).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.006 | 23,680 | 0.29689 | 42.50% | 3/3 | 93.8 |
| 2 | 0.003 | 11,840 | 0.49561 | 21.90% | 2/3 | 75.2 |
| 4 | 0.001 | 5,920 | 0.44242 | 29.81% | 2/3 | 64.4 |
| 8 | 0.003 | 2,960 | 1.54116 | 0.07% | 0/3 | 61.7 |

[Plan](round-81/plan.json) / [Pilots](round-81/selection.json) / [Per-seed evidence](round-81/complete.json)

## Next decision

IsoFLOP slice 2 of 26: 12-digit addition, width 128, 0.1 PFLOPs per run, 1/2/4/8 loops.
